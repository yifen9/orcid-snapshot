use crate::io::{Log, write_json};
use crate::{pack_aln, pack_ext};
use anyhow::{Context, Result, bail};
use arrow_schema::Schema;
use parquet::arrow::ArrowSchemaConverter;
use parquet::basic::{Compression, Encoding, Type, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterPropertiesBuilder};
use serde_json::{Value, json};
use std::fs::File;
use std::path::{Path, PathBuf};

pub use crate::mention::mix;

pub const SHARDS: usize = 1 << 3;
pub const SAMPLE_BITS: u32 = 6;
pub const GROUP: usize = 1 << 24;
pub const PAGE: usize = 1 << 26;
pub const DROP: f32 = 1.0 / 65536.0;
pub const BOUND: f64 = 1.0 / 32768.0;
pub const SUM: f64 = 1.0 / 4096.0;

pub const PRIVATE: [&str; 11] = [
    "given_names",
    "family_name",
    "credit_name",
    "other_names",
    "biography",
    "emails",
    "email",
    "urls",
    "url_name",
    "verification_date",
    "primary",
];

pub const EXT: &str = "ext";
pub const PARTS: [&str; 7] = [EXT, "org", "place", "topic", "role", "forms", "union"];

pub use crate::evidence::decode as unpack_orcid;

pub fn pack_orcid(s: &str) -> Option<u64> {
    if s.ends_with('x') {
        None
    } else {
        crate::evidence::encode(s)
    }
}

pub fn code(text: &str) -> Result<u64> {
    crate::evidence::encode(text).with_context(|| format!("malformed ORCID iD {text}"))
}

pub fn shard(code: u64) -> usize {
    (mix(code) & (SHARDS as u64 - 1)) as usize
}

pub fn in_sample(code: u64) -> bool {
    mix(code) >> (64 - SAMPLE_BITS) == 0
}

pub fn r14(x: f64) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x as f32;
    }
    let b = x.to_bits();
    let lsb = (b >> 38) & 1;
    f64::from_bits((b + (1u64 << 37) - 1 + lsb) & !((1u64 << 38) - 1)) as f32
}

pub fn rest(sum: f64) -> f32 {
    (1.0 - sum).max(0.0) as f32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enc {
    Dict,
    Plain,
    Bss,
    Delta,
    DeltaLen,
    DeltaBytes,
    Rle,
}

impl Enc {
    pub fn name(self) -> &'static str {
        match self {
            Enc::Dict => "RLE_DICTIONARY (fallback PLAIN)",
            Enc::Plain => "PLAIN",
            Enc::Bss => "BYTE_STREAM_SPLIT",
            Enc::Delta => "DELTA_BINARY_PACKED",
            Enc::DeltaLen => "DELTA_LENGTH_BYTE_ARRAY",
            Enc::DeltaBytes => "DELTA_BYTE_ARRAY",
            Enc::Rle => "RLE",
        }
    }

    fn parquet(self) -> Encoding {
        match self {
            Enc::Dict | Enc::Plain => Encoding::PLAIN,
            Enc::Bss => Encoding::BYTE_STREAM_SPLIT,
            Enc::Delta => Encoding::DELTA_BINARY_PACKED,
            Enc::DeltaLen => Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Enc::DeltaBytes => Encoding::DELTA_BYTE_ARRAY,
            Enc::Rle => Encoding::RLE,
        }
    }
}

pub fn layout(group: usize, page: usize) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_max_row_group_row_count(Some(group))
        .set_data_page_row_count_limit(group)
        .set_data_page_size_limit(page)
        .set_dictionary_page_size_limit(PAGE)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
}

pub fn properties(
    schema: &Schema,
    group: usize,
    page: usize,
    spec: impl Fn(&str) -> Result<(Enc, i32)>,
) -> Result<WriterProperties> {
    let descr = ArrowSchemaConverter::new().convert(schema)?;
    let mut b = layout(group, page);
    for leaf in descr.columns() {
        let path = leaf.path().clone();
        let (enc, level) = spec(&path.parts()[0])?;
        if enc == Enc::Bss && !matches!(leaf.physical_type(), Type::FLOAT | Type::DOUBLE) {
            bail!("BYTE_STREAM_SPLIT is kept to floating-point columns, not {path}");
        }
        b = b.set_column_compression(path.clone(), Compression::ZSTD(ZstdLevel::try_new(level)?));
        b = match enc {
            Enc::Dict => b.set_column_dictionary_enabled(path, true),
            e => b
                .set_column_dictionary_enabled(path.clone(), false)
                .set_column_encoding(path, e.parquet()),
        };
    }
    Ok(b.build())
}

pub fn temporary(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    path.with_file_name(name)
}

pub fn commit(file: File, temporary: &Path, path: &Path) -> Result<()> {
    file.sync_all()?;
    drop(file);
    std::fs::rename(temporary, path).with_context(|| format!("renaming to {}", path.display()))
}

pub fn portable(raw: &[u8], roots: &[PathBuf]) -> Vec<u8> {
    let mut pairs: Vec<(Vec<u8>, Vec<u8>)> = roots
        .iter()
        .filter_map(|r| {
            let name = r.file_name()?;
            Some((
                [b"\"", r.as_os_str().as_encoded_bytes()].concat(),
                [b"\"", name.as_encoded_bytes()].concat(),
            ))
        })
        .collect();
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        match pairs.iter().find(|(from, _)| raw[i..].starts_with(from)) {
            Some((from, to)) => {
                out.extend_from_slice(to);
                i += from.len();
            }
            None => {
                out.push(raw[i]);
                i += 1;
            }
        }
    }
    out
}

pub fn portable_rule(roots: &[PathBuf]) -> String {
    let names: Vec<String> = roots
        .iter()
        .filter_map(|r| r.file_name())
        .map(|n| format!("'{}'", n.to_string_lossy()))
        .collect();
    format!(
        "a string that starts with the absolute path of one of the build machine's data directories ({}) has that path replaced by the directory's name, so it reads as a path relative to the place that holds those directories; no other byte differs from the source file, and the absolute paths are not part of the release",
        names.join(", ")
    )
}

pub fn local(raw: &[u8], roots: &[PathBuf]) -> bool {
    let home = std::env::var_os("HOME").map(|h| h.into_encoded_bytes());
    let named = roots
        .iter()
        .map(|r| r.as_os_str().as_encoded_bytes())
        .chain(home.as_deref())
        .filter(|p| !p.is_empty())
        .any(|p| raw.windows(p.len()).any(|w| w == p));
    named || raw.windows(2).any(|w| w == b"\"/")
}

pub fn side(out: &Path) -> PathBuf {
    let mut name = out.file_name().unwrap_or_default().to_os_string();
    name.push(".pack");
    out.with_file_name(name)
}

pub fn peak() -> String {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .map(|l| format!("peak resident {}", l.trim_start_matches("VmHWM:").trim()))
        .unwrap_or_default()
}

pub struct Run {
    pub release: String,
    pub version: String,
    pub source: PathBuf,
    pub align: PathBuf,
    pub union: PathBuf,
    pub roots: Vec<PathBuf>,
    pub out: PathBuf,
    pub parts: Vec<String>,
    pub sample: bool,
}

impl Run {
    fn chosen(&self) -> Result<(bool, Option<Vec<String>>)> {
        for p in &self.parts {
            if !PARTS.contains(&p.as_str()) {
                bail!("unknown part {p}; parts are {}", PARTS.join(", "));
            }
        }
        if self.parts.is_empty() {
            return Ok((true, Some(Vec::new())));
        }
        let aln: Vec<String> = self.parts.iter().filter(|p| *p != EXT).cloned().collect();
        Ok((
            self.parts.iter().any(|p| p == EXT),
            (!aln.is_empty()).then_some(aln),
        ))
    }

    fn ext(&self) -> pack_ext::Options {
        pack_ext::Options {
            source: self.source.clone(),
            roots: self.roots.clone(),
            out: self.out.clone(),
            spill: side(&self.out).join("spill"),
            sharded: vec!["works".to_owned()],
            sample: self.sample,
        }
    }

    fn aln(&self, parts: Vec<String>) -> pack_aln::Options {
        pack_aln::Options {
            align: self.align.clone(),
            union: self.union.clone(),
            roots: self.roots.clone(),
            out: self.out.clone(),
            parts,
            sample: self.sample,
        }
    }
}

pub fn package(r: &Run) -> Result<()> {
    let log = Log::open(&side(&r.out).join("package.log"))?;
    let (ext, aln) = r.chosen()?;
    if ext {
        let o = r.ext();
        pack_ext::pack(&o, &log)?;
        if o.spill.exists() {
            std::fs::remove_dir_all(&o.spill)?;
        }
    }
    if let Some(parts) = aln {
        pack_aln::pack(&r.aln(parts), &log)?;
    }
    schema(r)?;
    log.line(&peak());
    Ok(())
}

pub fn verify(r: &Run) -> Result<()> {
    let log = Log::open(&side(&r.out).join("verify.log"))?;
    let (ext, aln) = r.chosen()?;
    let mut failed = 0u64;
    if ext {
        let o = r.ext();
        let report = pack_ext::verify(&o, &log)?;
        write_json(&side(&r.out).join("verify-ext.json"), &report)?;
        if report["ok"] != json!(true) {
            failed += 1;
            log.line("extraction part failed");
        }
    }
    if let Some(parts) = aln {
        failed += pack_aln::verify(&r.aln(parts), &log)?;
    }
    if !r.out.join("schema.json").exists() {
        failed += 1;
        log.line("schema.json missing");
    }
    log.line(&peak());
    if failed > 0 {
        bail!("{failed} comparisons failed");
    }
    Ok(())
}

fn schema(r: &Run) -> Result<()> {
    let mut files = Vec::new();
    for e in std::fs::read_dir(&r.out)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name != "schema.json" && !name.ends_with(".tmp") {
            files.push((name, e.metadata()?.len()));
        }
    }
    files.sort();
    write_json(
        &r.out.join("schema.json"),
        &json!({
            "release": r.release,
            "version": r.version,
            "tool": format!("orcid-snapshot package {}", env!("GIT_REV")),
            "sample": if r.sample {
                json!(format!("persons whose ORCID code c has splitmix64(c) >> {} = 0 (1 in {}), with every row keyed by them; in the extraction part the dictionaries and url templates are built from the sample and the copied files describe the whole extraction; in the alignment part role_forms, role_form_values, role_membership, role_clusters, the models, work_topics and the union summary are whole, while ror, role_bin_vectors and union_works hold only what the sampled persons use", 64 - SAMPLE_BITS, 1u64 << SAMPLE_BITS))
            } else {
                Value::Null
            },
            "functions": {
                "decode_orcid": "an ORCID iD dddd-dddd-dddd-dddC is stored as the u64 code = D * 16 + k, where D is the first 15 digits read as one decimal number and k is the check character (0 to 9, X as 10); ORCID code, oid and every stored orcid column mean this number; to decode a code: D = code // 16 written as 15 decimal digits with leading zeros, k = code % 16, orcid = D[0:4] + '-' + D[4:8] + '-' + D[8:12] + '-' + D[12:15] + ('X' if k == 10 else str(k))",
                "splitmix64": "z = x + 0x9E3779B97F4A7C15; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) * 0x94D049BB133111EB; z ^ (z >> 31), all modulo 2^64",
                "shard": format!("shard(code) = splitmix64(code) & {}", SHARDS - 1),
                "round14": "every floating-point column of the alignment part is rounded to nearest, ties to even, at 14 explicit mantissa bits and stored as float32: with b the float64 bits of the source value, b' = (b + 2^37 - 1 + ((b >> 38) & 1)) & ~(2^38 - 1), stored value float32(float64 from bits b'); zero stays zero, |stored - source| <= 2^-15 |source| for every value of magnitude at least 2^-135; the extraction part has no floating-point columns",
            },
            "layout": "every parquet file: zstd level and encoding per column as listed, dictionary encoding only where listed (falling back to PLAIN past a 64 MiB dictionary page), row groups and data pages of up to 2^24 rows unless a table lists other limits, data pages up to 64 MiB unless listed, no statistics, no offset index, no Arrow schema metadata; BYTE_STREAM_SPLIT is used on floating-point columns only, since some readers do not accept it on integers",
            "extraction": pack_ext::fragment(&r.ext())?,
            "alignment": pack_aln::fragment(&r.aln(Vec::new()))?,
            "files": files.iter().map(|(f, b)| json!({"file": f, "bytes": b})).collect::<Vec<_>>(),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shipped_json_names_each_data_root_by_its_directory_and_holds_no_local_path() {
        let roots = [
            PathBuf::from("/d/data/orcid"),
            PathBuf::from("/d/data/openalex"),
        ];
        let raw = br#"{"out": "/d/data/orcid/2026-10", "topics": "/d/data/openalex/2026-10-14/topics.parquet", "note": "a/b"}"#;
        let shipped = portable(raw, &roots);
        assert_eq!(
            String::from_utf8_lossy(&shipped),
            r#"{"out": "orcid/2026-10", "topics": "openalex/2026-10-14/topics.parquet", "note": "a/b"}"#
        );
        assert!(local(raw, &roots));
        assert!(!local(&shipped, &roots));
        assert!(local(br#"{"x": "/elsewhere/file"}"#, &roots));
        assert!(local(br#"{"x": "reading /d/data/orcid/2026-10"}"#, &roots));
    }
}
