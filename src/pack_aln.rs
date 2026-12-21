mod forms;
mod org;
#[cfg(test)]
mod tests;
mod topic;
mod union;

use crate::evidence::encode;
use crate::io::{Log, write_bytes, write_json};
use crate::mention::mix;
use anyhow::{Context, Result, bail};
use arrow_array::types::{Float32Type, Float64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, PrimitiveArray, RecordBatch, StringArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use arrow_select::concat::{concat, concat_batches};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::arrow_writer::{
    ArrowColumnChunk, ArrowRowGroupWriterFactory, ArrowWriterOptions, compute_leaves,
};
use parquet::arrow::{ArrowSchemaConverter, ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterPropertiesBuilder};
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const SHARDS: usize = 8;
pub const DROP: f32 = 1.0 / 65536.0;
pub const BOUND: f64 = 1.0 / 32768.0;
pub const SUM: f64 = 1.0 / 4096.0;
pub const GROUP: usize = 1 << 24;
pub const PAGE: usize = 1 << 26;
pub const HUGE_GROUP: usize = 1 << 26;
pub const HUGE_PAGE: usize = 1 << 28;
pub const NONE: u64 = u64::MAX;
pub const SAMPLE_BITS: u32 = 6;

#[derive(Clone, Debug)]
pub struct Options {
    pub align: PathBuf,
    pub union: PathBuf,
    pub out: PathBuf,
    pub parts: Vec<String>,
    pub log: PathBuf,
    pub sample: bool,
}

const ALIGN_PERSON: [&str; 6] = [
    "org_mentions",
    "org_candidates",
    "place_mentions",
    "place_candidates",
    "topic_mentions",
    "topic_candidates",
];
const ALIGN_DIRS: [&str; 2] = ["role_mentions", "role_bins"];
const ALIGN_LINKS: [&str; 7] = [
    "role_forms.parquet",
    "role_membership.parquet",
    "role_clusters.parquet",
    "org_model.json",
    "place_model.json",
    "role_model.json",
    "topic_model.json",
];
const UNION_DIRS: [&str; 4] = [
    "person_works_union",
    "person_years",
    "person_year_topics",
    "person_first_year",
];
const UNION_LINKS: [&str; 3] = ["work_topics", "summary.json", "evidence.log"];
const PRIVATE: [&str; 9] = [
    "given_names",
    "family_name",
    "credit_name",
    "other_names",
    "emails",
    "urls",
    "biography",
    "source_name",
    "assertion_origin_name",
];

pub fn sampled_code(code: u64) -> bool {
    mix(code) >> (64 - SAMPLE_BITS) == 0
}

fn link(from: &Path, to: &Path) -> Result<()> {
    if to.symlink_metadata().is_ok() {
        return Ok(());
    }
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::os::unix::fs::symlink(from, to)
        .with_context(|| format!("linking {} to {}", to.display(), from.display()))
}

fn sample_file(files: &[PathBuf], dst: &Path, log: &Log) -> Result<()> {
    if dst.exists() {
        return Ok(());
    }
    let first = files.first().context("no source files")?;
    let schema = ParquetRecordBatchReaderBuilder::try_new(File::open(first)?)?
        .schema()
        .clone();
    let names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
    let cols: Vec<&str> = names.iter().map(|x| x.as_str()).collect();
    let parent = dst.parent().context("no parent")?;
    std::fs::create_dir_all(parent)?;
    let mut name = dst.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    let temporary = dst.with_file_name(name);
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
        .build();
    let mut writer = ArrowWriter::try_new(
        BufWriter::with_capacity(1 << 24, File::create(&temporary)?),
        schema,
        Some(props),
    )?;
    let mut rows = 0usize;
    scan(
        files,
        &cols,
        |b| {
            let c = codes(&b)?;
            filter(
                &b,
                &BooleanArray::from(c.iter().map(|&x| sampled_code(x)).collect::<Vec<bool>>()),
            )
        },
        |b| {
            rows += b.num_rows();
            Ok(writer.write(&b)?)
        },
    )?;
    let file = writer
        .into_inner()?
        .into_inner()
        .map_err(|e| e.into_error())?;
    file.sync_all()?;
    std::fs::rename(&temporary, dst)?;
    log.line(&format!("sampled {rows} rows into {}", dst.display()));
    Ok(())
}

pub fn source(o: &Options, log: &Log) -> Result<Options> {
    if !o.sample {
        return Ok(o.clone());
    }
    let root = side(&o.out).join("source");
    let (align, union) = (root.join("align"), root.join("union"));
    for t in ALIGN_PERSON {
        let name = format!("{t}.parquet");
        sample_file(&[o.align.join(&name)], &align.join(&name), log)?;
    }
    for t in ALIGN_DIRS {
        sample_file(
            &parts(&o.align.join(t))?,
            &align.join(t).join("sample.parquet"),
            log,
        )?;
    }
    for t in UNION_DIRS {
        sample_file(
            &parts(&o.union.join(t))?,
            &union.join(t).join("sample.parquet"),
            log,
        )?;
    }
    for l in ALIGN_LINKS {
        link(&o.align.join(l), &align.join(l))?;
    }
    for l in UNION_LINKS {
        link(&o.union.join(l), &union.join(l))?;
    }
    Ok(Options {
        align,
        union,
        ..o.clone()
    })
}

pub const PARTS: [&str; 6] = ["org", "place", "topic", "role", "forms", "union"];

pub fn side(out: &Path) -> PathBuf {
    let mut name = out.file_name().unwrap_or_default().to_os_string();
    name.push(".aln");
    out.with_file_name(name)
}

fn chosen(o: &Options) -> Result<Vec<&'static str>> {
    if o.parts.is_empty() {
        return Ok(PARTS.to_vec());
    }
    o.parts
        .iter()
        .map(|p| {
            PARTS
                .iter()
                .find(|x| **x == p.as_str())
                .copied()
                .with_context(|| format!("unknown part {p}; parts are {}", PARTS.join(", ")))
        })
        .collect()
}

pub fn pack(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let o = &source(o, &log)?;
    for part in chosen(o)? {
        let marker = side(&o.out).join(format!("schema-{part}.json"));
        if marker.exists() {
            log.line(&format!("{part} already packed"));
            continue;
        }
        log.line(&format!("pack {part}"));
        let doc = match part {
            "org" => org::pack_org(o, &log)?,
            "place" => org::pack_place(o, &log)?,
            "topic" => topic::pack_topic(o, &log)?,
            "role" => topic::pack_role(o, &log)?,
            "forms" => forms::pack(o, &log)?,
            _ => union::pack(o, &log)?,
        };
        write_json(&marker, &doc)?;
        clean(o, part)?;
        log.line(&format!("packed {part}"));
    }
    merge_schema(o)?;
    log.line(&peak());
    Ok(())
}

fn peak() -> String {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .map(|l| format!("peak resident {}", l.trim_start_matches("VmHWM:").trim()))
        .unwrap_or_default()
}

fn clean(o: &Options, part: &str) -> Result<()> {
    let dir = parts_dir(o);
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(&dir)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if TABLES_OF
            .iter()
            .filter(|(p, _)| *p == part)
            .any(|(_, t)| name.starts_with(&format!("{t}-")))
        {
            std::fs::remove_file(&path)?;
        }
    }
    Ok(())
}

const TABLES_OF: [(&str, &str); 15] = [
    ("org", "org"),
    ("org", "org_mentions"),
    ("org", "org_candidates"),
    ("place", "place"),
    ("place", "place_mentions"),
    ("place", "place_candidates"),
    ("topic", "topic"),
    ("role", "role"),
    ("role", "role_mentions"),
    ("role", "role_bins"),
    ("role", "role_bin_vectors"),
    ("union", "union"),
    ("union", "person_works_union"),
    ("union", "person_years"),
    ("union", "person_first_year"),
];

fn privacy(o: &Options) -> Result<Report> {
    let mut r = Report::new("privacy");
    for entry in std::fs::read_dir(&o.out)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "parquet") {
            let meta = ParquetMetaDataReader::new().parse_and_finish(&File::open(&path)?)?;
            let schema = meta.file_metadata().schema_descr();
            let clean = schema
                .columns()
                .iter()
                .all(|c| !PRIVATE.contains(&c.path().parts()[0].as_str()));
            r.fact(
                &format!(
                    "no_private_columns_in_{}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                ),
                clean,
            );
        }
    }
    Ok(r)
}

pub fn covered(rep: &mut Report, files: &[PathBuf], handled: &[&str]) -> Result<()> {
    let first = files.first().context("no source files")?;
    let meta = ParquetMetaDataReader::new().parse_and_finish(&File::open(first)?)?;
    let mut names: Vec<String> = meta
        .file_metadata()
        .schema_descr()
        .root_schema()
        .get_fields()
        .iter()
        .map(|f| f.name().to_string())
        .collect();
    names.sort();
    let mut want: Vec<String> = handled.iter().map(|x| x.to_string()).collect();
    want.sort();
    rep.fact("every_source_column_decoded", names == want);
    Ok(())
}

pub fn verify(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let o = &source(o, &log)?;
    let mut failed = 0u64;
    let p = privacy(o)?;
    failed += p.failures();
    log.line(&p.line());
    write_json(&side(&o.out).join("verify-privacy.json"), &p.json())?;
    for part in chosen(o)? {
        log.line(&format!("verify {part}"));
        let reports = match part {
            "org" => org::verify_org(o, &log)?,
            "place" => org::verify_place(o, &log)?,
            "topic" => topic::verify_topic(o, &log)?,
            "role" => topic::verify_role(o, &log)?,
            "forms" => forms::verify(o, &log)?,
            _ => union::verify(o, &log)?,
        };
        for r in &reports {
            failed += r.failures();
            log.line(&r.line());
        }
        let value: Vec<Value> = reports.iter().map(Report::json).collect();
        write_json(&side(&o.out).join(format!("verify-{part}.json")), &value)?;
    }
    log.line(&peak());
    if failed > 0 {
        bail!("{failed} comparisons failed");
    }
    Ok(())
}

fn merge_schema(o: &Options) -> Result<()> {
    let dir = side(&o.out);
    let mut tables = Vec::new();
    for part in PARTS {
        let path = dir.join(format!("schema-{part}.json"));
        if path.exists() {
            let v: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            if let Some(list) = v.as_array() {
                tables.extend(list.iter().cloned());
            }
        }
    }
    write_json(
        &o.out.join("schema-aln.json"),
        &json!({
            "conventions": conventions(o.sample),
            "tables": tables,
        }),
    )
}

fn conventions(sample: bool) -> Value {
    json!({
        "sample": if sample { "persons with splitmix64(orcid code) >> 58 == 0 (1/64); role_forms, role_membership, role_clusters, the models, work_topics and the union text are whole" } else { "none" },
        "orcid_code": "an ORCID iD dddd-dddd-dddd-dddc is stored as the u64 (the 15 digits read as one decimal number) * 16 + c, with check character X as 10; decode with digits = zfill(code // 16, 15), check = 'X' if code % 16 == 10 else str(code % 16), iD = digits[0:4]-digits[4:8]-digits[8:12]-digits[12:15]+check",
        "shard": "shard(code) = splitmix64(code) & 7 with splitmix64(x): z = x + 0x9E3779B97F4A7C15; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) * 0x94D049BB133111EB; z ^ (z >> 31), all mod 2^64",
        "order": "every person-keyed table is ordered by shard 0..7 and, within a shard, by the row order of its source unless its keys note says otherwise; a table split into files name-<shard>.parquet holds one shard per file, a single-file table holds the shards one after another, each shard starting a new row group (rows_per_shard gives the counts); tables that share an alignment are aligned row by row and therefore shard by shard",
        "rounding": "every floating-point column is rounded to nearest, ties to even, at 14 explicit mantissa bits and stored as float32: with b the float64 bits of the source value, b' = (b + 2^37 - 1 + ((b >> 38) & 1)) & ~(2^38 - 1), stored value float32(float64 from bits b'); zero stays zero, |stored - source| <= 2^-15 |source| for every value of magnitude at least 2^-135",
        "remainder": "the other mass of a distribution (p_other columns, the topic_id null row of topic_candidates) is recomputed after rounding as max(1 - sum of the other rounded members of that distribution in float64, 0), stored as float32 without further rounding; the distribution then sums to 1 within float32 precision, except where the rounded members alone already exceed 1 (a member within 2^-16 of 1 rounds to 1), where the remainder is 0 and the sum is at most 1 + 2^-15; distributions without an other member (topic fields, role vectors, role_forms and role_membership p, weights) are the rounded members alone",
        "candidate_drop": "org and place candidate rows whose p, p_internal, p_masked and p_masked_internal are all below 2^-16 (null counts as below) are dropped; their mass enters the mention's p_other, p_other_internal, p_other_masked and p_other_masked_internal through the remainder rule; n_candidates keeps the source count and n_kept counts the stored rows",
        "labelled": "a mention is labelled when own_trust is not null; masked columns are null in the source exactly for unlabelled mentions, and for labelled mentions a stored null means equal to the named reference column",
        "tables": crate::mention::TABLES,
        "sections": crate::mention::SECTIONS,
        "name_kinds": crate::ror::KINDS,
        "measures": crate::role::MEASURES,
        "measures_by_section": crate::mention::SECTIONS.iter().enumerate().map(|(s, name)| {
            (name.to_string(), json!(measures(s as u8).iter().map(|&m| crate::role::MEASURES[m]).collect::<Vec<_>>()))
        }).collect::<serde_json::Map<String, Value>>(),
    })
}

pub fn measures(section: u8) -> Vec<usize> {
    (0..crate::role::MEASURES.len())
        .filter(|&m| crate::role::applies(section, m))
        .collect()
}

pub fn shard(code: u64) -> usize {
    (mix(code) & (SHARDS as u64 - 1)) as usize
}

pub fn code(text: &str) -> Result<u64> {
    encode(text).with_context(|| format!("malformed ORCID iD {text}"))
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

pub fn kept(p: [Option<f32>; 4]) -> bool {
    p.iter().any(|x| x.is_some_and(|v| v >= DROP))
}

pub fn index(list: &[&str], text: &str) -> Result<u8> {
    list.iter()
        .position(|x| *x == text)
        .map(|i| i as u8)
        .with_context(|| format!("unknown value {text}"))
}

#[derive(Clone, Copy, Debug)]
pub enum Enc {
    Plain,
    Bss,
    Delta,
    Dict,
    Dba,
}

impl Enc {
    fn name(self) -> &'static str {
        match self {
            Enc::Plain => "PLAIN",
            Enc::Bss => "BYTE_STREAM_SPLIT",
            Enc::Delta => "DELTA_BINARY_PACKED",
            Enc::Dict => "RLE_DICTIONARY",
            Enc::Dba => "DELTA_BYTE_ARRAY",
        }
    }

    fn parquet(self) -> Encoding {
        match self {
            Enc::Plain | Enc::Dict => Encoding::PLAIN,
            Enc::Bss => Encoding::BYTE_STREAM_SPLIT,
            Enc::Delta => Encoding::DELTA_BINARY_PACKED,
            Enc::Dba => Encoding::DELTA_BYTE_ARRAY,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Col {
    pub name: String,
    pub dt: DataType,
    pub enc: Enc,
    pub level: i32,
    pub rule: String,
}

pub fn col(name: &str, dt: DataType, enc: Enc, level: i32, rule: &str) -> Col {
    Col {
        name: name.to_string(),
        dt,
        enc,
        level,
        rule: rule.to_string(),
    }
}

pub fn names(cols: &[Col]) -> Vec<String> {
    cols.iter().map(|c| c.name.clone()).collect()
}

pub fn relist(a: &ArrayRef) -> Result<ArrayRef> {
    let l = a
        .as_any()
        .downcast_ref::<arrow_array::ListArray>()
        .context("not a list")?;
    let f = Arc::new(Field::new("element", l.value_type(), false));
    Ok(Arc::new(arrow_array::ListArray::try_new(
        f,
        l.offsets().clone(),
        l.values().clone(),
        l.nulls().cloned(),
    )?))
}

pub fn list_u32() -> DataType {
    DataType::List(Arc::new(Field::new("element", DataType::UInt32, false)))
}

pub fn list_str() -> DataType {
    DataType::List(Arc::new(Field::new("element", DataType::Utf8, false)))
}

#[derive(Clone, Copy)]
pub struct Layout {
    pub group: usize,
    pub page: usize,
}

pub const BIG: Layout = Layout {
    group: GROUP,
    page: PAGE,
};
pub const HUGE: Layout = Layout {
    group: HUGE_GROUP,
    page: HUGE_PAGE,
};

fn base(layout: Layout) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_max_row_group_row_count(Some(layout.group))
        .set_data_page_row_count_limit(layout.group)
        .set_data_page_size_limit(layout.page)
        .set_dictionary_page_size_limit(PAGE)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
}

pub struct Sink {
    path: PathBuf,
    temporary: PathBuf,
    fields: Vec<Arc<Field>>,
    writer: Option<SerializedFileWriter<BufWriter<File>>>,
    factory: ArrowRowGroupWriterFactory,
    pending: Vec<Vec<ArrayRef>>,
    pending_rows: usize,
    group: usize,
    groups: usize,
    rows: u64,
}

impl Sink {
    pub fn new(path: &Path, cols: &[Col], layout: Layout) -> Result<Self> {
        let parent = path
            .parent()
            .with_context(|| format!("{} has no parent", path.display()))?;
        std::fs::create_dir_all(parent)?;
        let fields: Vec<Arc<Field>> = cols
            .iter()
            .map(|c| Arc::new(Field::new(&c.name, c.dt.clone(), true)))
            .collect();
        let schema: SchemaRef = Arc::new(Schema::new(fields.clone()));
        let descriptor = ArrowSchemaConverter::new().convert(&schema)?;
        let mut props = base(layout);
        for leaf in descriptor.columns() {
            let path = leaf.path().clone();
            let top = path.parts()[0].clone();
            let c = cols
                .iter()
                .find(|c| c.name == top)
                .with_context(|| format!("no column {top}"))?;
            props = props.set_column_compression(
                path.clone(),
                Compression::ZSTD(ZstdLevel::try_new(c.level)?),
            );
            props = match c.enc {
                Enc::Dict => props.set_column_dictionary_enabled(path, true),
                e => props
                    .set_column_dictionary_enabled(path.clone(), false)
                    .set_column_encoding(path, e.parquet()),
            };
        }
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(".tmp");
        let temporary = path.with_file_name(name);
        let file = File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        let writer = ArrowWriter::try_new_with_options(
            BufWriter::with_capacity(1 << 24, file),
            schema,
            ArrowWriterOptions::new()
                .with_properties(props.build())
                .with_skip_arrow_metadata(true),
        )?;
        let (writer, factory) = writer.into_serialized_writer()?;
        Ok(Self {
            path: path.to_path_buf(),
            temporary,
            pending: vec![Vec::new(); fields.len()],
            fields,
            writer: Some(writer),
            factory,
            pending_rows: 0,
            group: layout.group,
            groups: 0,
            rows: 0,
        })
    }

    pub fn push(&mut self, arrays: Vec<ArrayRef>) -> Result<()> {
        if arrays.len() != self.fields.len() {
            bail!(
                "{} takes {} columns",
                self.path.display(),
                self.fields.len()
            );
        }
        let n = arrays[0].len();
        for (a, f) in arrays.iter().zip(&self.fields) {
            if a.len() != n || a.data_type() != f.data_type() {
                bail!(
                    "{}: column {} has {} rows of {}",
                    self.path.display(),
                    f.name(),
                    a.len(),
                    a.data_type()
                );
            }
        }
        for (p, a) in self.pending.iter_mut().zip(arrays) {
            p.push(a);
        }
        self.pending_rows += n;
        self.rows += n as u64;
        if self.pending_rows >= self.group {
            self.flush(false)?;
        }
        Ok(())
    }

    fn flush(&mut self, last: bool) -> Result<()> {
        if self.pending_rows == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = std::mem::take(&mut self.pending)
            .into_iter()
            .map(|parts| {
                if let [one] = parts.as_slice() {
                    return Ok(one.clone());
                }
                let refs: Vec<&dyn Array> = parts.iter().map(|a| a.as_ref()).collect();
                concat(&refs)
            })
            .collect::<Result<_, _>>()?;
        let n = self.pending_rows;
        let chunks = if last {
            n.div_ceil(self.group)
        } else {
            n / self.group
        };
        let mut jobs = Vec::new();
        for j in 0..chunks {
            let off = j * self.group;
            let len = self.group.min(n - off);
            let writers = self.factory.create_column_writers(self.groups + j)?;
            for (i, w) in writers.into_iter().enumerate() {
                jobs.push((j, i, w, cols[i].slice(off, len)));
            }
        }
        let fields = &self.fields;
        let done: Vec<(usize, ArrowColumnChunk)> = jobs
            .into_par_iter()
            .map(|(j, i, mut w, a)| -> Result<(usize, ArrowColumnChunk)> {
                for leaf in compute_leaves(&fields[i], &a)? {
                    w.write(&leaf)?;
                }
                Ok((j, w.close()?))
            })
            .collect::<Result<_>>()?;
        let writer = self.writer.as_mut().context("sink closed")?;
        let mut it = done.into_iter().peekable();
        for j in 0..chunks {
            let mut rg = writer.next_row_group()?;
            while let Some((_, c)) = it.next_if(|x| x.0 == j) {
                c.append_to_row_group(&mut rg)?;
            }
            rg.close()?;
        }
        let used = chunks * self.group;
        let left = n.saturating_sub(used);
        self.pending = cols
            .iter()
            .map(|c| {
                if left == 0 {
                    Vec::new()
                } else {
                    vec![c.slice(used, left)]
                }
            })
            .collect();
        self.pending_rows = left;
        self.groups += chunks;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Written> {
        self.flush(true)?;
        let writer = self.writer.take().context("sink closed")?;
        let file = writer
            .into_inner()?
            .into_inner()
            .map_err(|e| e.into_error())?;
        file.sync_all()?;
        std::fs::rename(&self.temporary, &self.path)
            .with_context(|| format!("renaming to {}", self.path.display()))?;
        let bytes = std::fs::metadata(&self.path)?.len();
        Ok(Written {
            file: self
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            rows: self.rows,
            bytes,
            shards: Vec::new(),
            encodings: BTreeMap::new(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Written {
    pub file: String,
    pub rows: u64,
    pub bytes: u64,
    pub shards: Vec<u64>,
    pub encodings: BTreeMap<String, Vec<String>>,
}

pub fn doc(
    name: &str,
    source: &str,
    files: &[Written],
    cols: &[Col],
    layout: Layout,
    keys: &str,
    extra: Value,
) -> Value {
    let rows: u64 = files.iter().map(|w| w.rows).sum();
    let bytes: u64 = files.iter().map(|w| w.bytes).sum();
    let per_shard: Vec<u64> = if files.len() == SHARDS {
        files.iter().map(|w| w.rows).collect()
    } else {
        files.first().map(|w| w.shards.clone()).unwrap_or_default()
    };
    json!({
        "table": name,
        "source": source,
        "files": files.iter().map(|w| json!({"file": w.file, "rows": w.rows, "bytes": w.bytes})).collect::<Vec<_>>(),
        "rows": rows,
        "bytes": bytes,
        "rows_per_shard": per_shard,
        "layout": {"row_group_rows": layout.group, "data_page_rows": layout.group, "data_page_bytes": layout.page, "dictionary_page_bytes": PAGE, "statistics": false},
        "keys": keys,
        "columns": cols.iter().map(|c| json!({
            "name": c.name,
            "type": c.dt.to_string(),
            "encoding": c.enc.name(),
            "parquet_encodings": files.first().map(|w| w.encodings.iter().filter(|(k, _)| k.split('.').next() == Some(c.name.as_str())).flat_map(|(_, v)| v.clone()).collect::<Vec<_>>()).unwrap_or_default(),
            "zstd": c.level,
            "decode": c.rule,
        })).collect::<Vec<_>>(),
        "notes": extra,
    })
}

pub fn shard_path(out: &Path, name: &str, s: usize) -> PathBuf {
    out.join(format!("{name}-{s}.parquet"))
}

pub fn file_path(out: &Path, name: &str) -> PathBuf {
    out.join(format!("{name}.parquet"))
}

struct Unit {
    path: PathBuf,
    meta: ArrowReaderMetadata,
    group: usize,
}

fn units(files: &[PathBuf]) -> Result<Vec<Unit>> {
    let mut out = Vec::new();
    for f in files {
        let file = File::open(f).with_context(|| format!("opening {}", f.display()))?;
        let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())?;
        for group in 0..meta.metadata().num_row_groups() {
            out.push(Unit {
                path: f.clone(),
                meta: meta.clone(),
                group,
            });
        }
    }
    Ok(out)
}

fn read_unit(u: &Unit, cols: &[&str]) -> Result<RecordBatch> {
    let file = File::open(&u.path)?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, u.meta.clone());
    let schema = builder.schema().clone();
    let roots: Vec<usize> = cols
        .iter()
        .map(|c| {
            schema
                .index_of(c)
                .with_context(|| format!("{} has no column {c}", u.path.display()))
        })
        .collect::<Result<_>>()?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots.iter().copied());
    let rows = builder.metadata().row_group(u.group).num_rows() as usize;
    let reader = builder
        .with_projection(mask)
        .with_row_groups(vec![u.group])
        .with_batch_size(rows.max(1))
        .build()?;
    let projected = arrow_array::RecordBatchReader::schema(&reader);
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>()?;
    let batch = concat_batches(&projected, &batches)?;
    let order: Vec<usize> = cols
        .iter()
        .map(|c| batch.schema().index_of(c))
        .collect::<Result<_, _>>()?;
    Ok(batch.project(&order)?)
}

pub fn scan<T: Send>(
    files: &[PathBuf],
    cols: &[&str],
    map: impl Fn(RecordBatch) -> Result<T> + Sync,
    mut each: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let all = units(files)?;
    for window in all.chunks(rayon::current_num_threads() * 2) {
        let out: Vec<Result<T>> = window
            .par_iter()
            .map(|u| {
                read_unit(u, cols)
                    .and_then(&map)
                    .with_context(|| format!("{} row group {}", u.path.display(), u.group))
            })
            .collect();
        for t in out {
            each(t?)?;
        }
    }
    Ok(())
}

pub fn parts(dir: &Path) -> Result<Vec<PathBuf>> {
    crate::table::parts(dir)
}

pub fn codes(batch: &RecordBatch) -> Result<Vec<u64>> {
    let a = str_col(batch, "orcid")?;
    (0..a.len()).map(|i| code(a.value(i))).collect()
}

pub fn in_shard(codes: &[u64], s: usize) -> BooleanArray {
    BooleanArray::from(codes.iter().map(|&c| shard(c) == s).collect::<Vec<bool>>())
}

pub fn filter(batch: &RecordBatch, mask: &BooleanArray) -> Result<RecordBatch> {
    Ok(arrow_select::filter::filter_record_batch(batch, mask)?)
}

pub fn load_shard(files: &[PathBuf], cols: &[&str], s: usize) -> Result<RecordBatch> {
    let mut parts = Vec::new();
    let mut schema = None;
    scan(
        files,
        cols,
        |b| {
            let c = codes(&b)?;
            filter(&b, &in_shard(&c, s))
        },
        |b| {
            schema.get_or_insert_with(|| b.schema());
            parts.push(b);
            Ok(())
        },
    )?;
    let schema = schema.context("no rows read")?;
    Ok(concat_batches(&schema, &parts)?)
}

pub fn load_all(files: &[PathBuf], cols: &[&str]) -> Result<RecordBatch> {
    let mut parts = Vec::new();
    let mut schema = None;
    scan(files, cols, Ok, |b| {
        schema.get_or_insert_with(|| b.schema());
        parts.push(b);
        Ok(())
    })?;
    let schema = schema.context("no rows read")?;
    Ok(concat_batches(&schema, &parts)?)
}

pub fn any_col<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    b.column_by_name(name)
        .with_context(|| format!("missing column {name}"))
}

pub fn str_col<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    any_col(b, name)?
        .as_any()
        .downcast_ref::<StringArray>()
        .with_context(|| format!("column {name} is not text"))
}

pub fn prim<'a, T: arrow_array::ArrowPrimitiveType>(
    b: &'a RecordBatch,
    name: &str,
) -> Result<&'a PrimitiveArray<T>> {
    any_col(b, name)?
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .with_context(|| format!("column {name} is not {}", T::DATA_TYPE))
}

pub fn bools<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray> {
    any_col(b, name)?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .with_context(|| format!("column {name} is not boolean"))
}

pub fn opt<T: arrow_array::ArrowPrimitiveType>(
    a: &PrimitiveArray<T>,
    i: usize,
) -> Option<T::Native> {
    a.is_valid(i).then(|| a.value(i))
}

pub fn opt_str(a: &StringArray, i: usize) -> Option<&str> {
    a.is_valid(i).then(|| a.value(i))
}

pub fn f32a(v: Vec<Option<f32>>) -> ArrayRef {
    Arc::new(PrimitiveArray::<Float32Type>::from(v))
}

pub fn f32v(v: Vec<f32>) -> ArrayRef {
    Arc::new(PrimitiveArray::<Float32Type>::from(v))
}

pub fn u8a(v: Vec<Option<u8>>) -> ArrayRef {
    Arc::new(UInt8Array::from(v))
}

pub fn u16a(v: Vec<Option<u16>>) -> ArrayRef {
    Arc::new(UInt16Array::from(v))
}

pub fn u32a(v: Vec<Option<u32>>) -> ArrayRef {
    Arc::new(UInt32Array::from(v))
}

pub fn u64a(v: Vec<Option<u64>>) -> ArrayRef {
    Arc::new(UInt64Array::from(v))
}

pub fn boola(v: Vec<Option<bool>>) -> ArrayRef {
    Arc::new(BooleanArray::from(v))
}

pub fn f32s_of(a: &ArrayRef) -> Result<Vec<Option<f64>>> {
    if let Some(x) = a.as_any().downcast_ref::<PrimitiveArray<Float32Type>>() {
        return Ok(x.iter().map(|v| v.map(f64::from)).collect());
    }
    if let Some(x) = a.as_any().downcast_ref::<PrimitiveArray<Float64Type>>() {
        return Ok(x.iter().collect());
    }
    bail!("not a float column: {}", a.data_type())
}

pub fn round_col(a: &ArrayRef) -> Result<ArrayRef> {
    Ok(f32a(f32s_of(a)?.into_iter().map(|v| v.map(r14)).collect()))
}

pub struct Reader {
    units: Vec<Unit>,
    next: usize,
    cols: Vec<String>,
    buffer: Vec<RecordBatch>,
    buffered: usize,
    schema: Option<SchemaRef>,
}

impl Reader {
    pub fn new<S: AsRef<str>>(files: Vec<PathBuf>, cols: &[S]) -> Result<Self> {
        Ok(Self {
            units: units(&files)?,
            next: 0,
            cols: cols.iter().map(|c| c.as_ref().to_string()).collect(),
            buffer: Vec::new(),
            buffered: 0,
            schema: None,
        })
    }

    pub fn take(&mut self, n: usize) -> Result<RecordBatch> {
        let cols: Vec<&str> = self.cols.iter().map(|c| c.as_str()).collect();
        while self.buffered < n {
            let u = self
                .units
                .get(self.next)
                .with_context(|| format!("package ends {} rows early", n - self.buffered))?;
            let b = read_unit(u, &cols)?;
            self.next += 1;
            self.schema.get_or_insert_with(|| b.schema());
            self.buffered += b.num_rows();
            self.buffer.push(b);
        }
        if self.schema.is_none() {
            let u = self.units.first().context("empty package")?;
            self.schema = Some(read_unit(u, &cols)?.schema());
        }
        let schema = self.schema.clone().context("empty package")?;
        let all = concat_batches(&schema, &self.buffer)?;
        let out = all.slice(0, n);
        let left = all.num_rows() - n;
        self.buffer = if left > 0 {
            vec![all.slice(n, left)]
        } else {
            Vec::new()
        };
        self.buffered = left;
        Ok(out)
    }

    pub fn done(&self) -> bool {
        self.buffered == 0 && self.next == self.units.len()
    }
}

pub fn parts_dir(o: &Options) -> PathBuf {
    side(&o.out).join("parts")
}

pub struct Table {
    pub name: &'static str,
    pub cols: Vec<Col>,
    pub layout: Layout,
    pub sharded: bool,
}

impl Table {
    pub fn new(name: &'static str, cols: Vec<Col>, layout: Layout, sharded: bool) -> Self {
        Self {
            name,
            cols,
            layout,
            sharded,
        }
    }

    pub fn shard_file(&self, o: &Options, s: usize) -> PathBuf {
        if self.sharded {
            shard_path(&o.out, self.name, s)
        } else {
            parts_dir(o).join(format!("{}-{s}.parquet", self.name))
        }
    }

    pub fn sink(&self, o: &Options, s: usize) -> Result<Sink> {
        Sink::new(&self.shard_file(o, s), &self.cols, self.layout)
    }

    pub fn finals(&self, o: &Options) -> Vec<PathBuf> {
        if self.sharded {
            (0..SHARDS)
                .map(|s| shard_path(&o.out, self.name, s))
                .collect()
        } else {
            vec![file_path(&o.out, self.name)]
        }
    }

    pub fn names(&self) -> Vec<String> {
        names(&self.cols)
    }
}

pub fn rows_note(ws: &[(&Table, &Written)]) -> Value {
    Value::Object(
        ws.iter()
            .map(|(t, w)| (t.name.to_string(), json!(w.rows)))
            .collect(),
    )
}

pub fn shards(
    o: &Options,
    log: &Log,
    part: &str,
    mut work: impl FnMut(usize) -> Result<Value>,
    mut skip: impl FnMut(usize) -> Result<()>,
) -> Result<Vec<Value>> {
    let mut notes = Vec::with_capacity(SHARDS);
    for s in 0..SHARDS {
        let mark = parts_dir(o).join(format!("{part}-{s}.json"));
        if mark.exists() {
            log.line(&format!("{part} shard {s} already packed"));
            skip(s)?;
            notes.push(serde_json::from_slice(&std::fs::read(&mark)?)?);
            continue;
        }
        let v = work(s)?;
        write_json(&mark, &v)?;
        notes.push(v);
    }
    Ok(notes)
}

fn footer(path: &Path) -> Result<parquet::file::metadata::ParquetMetaData> {
    Ok(ParquetMetaDataReader::new().parse_and_finish(
        &File::open(path).with_context(|| format!("opening {}", path.display()))?,
    )?)
}

pub fn footer_rows(path: &Path) -> Result<u64> {
    Ok(footer(path)?.file_metadata().num_rows() as u64)
}

pub fn written(path: &Path) -> Result<Written> {
    let meta = footer(path)?;
    let mut encodings: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rg in meta.row_groups() {
        for c in rg.columns() {
            let e = encodings.entry(c.column_path().string()).or_default();
            for x in c.encodings() {
                let name = format!("{x:?}");
                if !e.contains(&name) {
                    e.push(name);
                }
            }
        }
    }
    Ok(Written {
        file: path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        rows: meta.file_metadata().num_rows() as u64,
        bytes: std::fs::metadata(path)?.len(),
        shards: Vec::new(),
        encodings,
    })
}

pub fn concat_files(inputs: &[PathBuf], dst: &Path, layout: Layout) -> Result<()> {
    let opened: Vec<(File, parquet::file::metadata::ParquetMetaData)> = inputs
        .iter()
        .map(|p| {
            let f = File::open(p).with_context(|| format!("opening {}", p.display()))?;
            let m = ParquetMetaDataReader::new().parse_and_finish(&f)?;
            Ok((f, m))
        })
        .collect::<Result<_>>()?;
    let first = &opened.first().context("nothing to concatenate")?.1;
    let schema = first.file_metadata().schema_descr().root_schema_ptr();
    let mut name = dst.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    let temporary = dst.with_file_name(name);
    let file =
        File::create(&temporary).with_context(|| format!("creating {}", temporary.display()))?;
    let mut writer = SerializedFileWriter::new(
        BufWriter::with_capacity(1 << 24, file),
        schema,
        Arc::new(base(layout).build()),
    )?;
    for ((f, meta), path) in opened.iter().zip(inputs) {
        if meta.file_metadata().schema_descr().root_schema()
            != first.file_metadata().schema_descr().root_schema()
        {
            bail!("{} has another schema", path.display());
        }
        for rg in meta.row_groups() {
            let mut out = writer.next_row_group()?;
            for c in rg.columns() {
                out.append_column(
                    f,
                    ColumnCloseResult {
                        bytes_written: c.compressed_size() as u64,
                        rows_written: rg.num_rows() as u64,
                        metadata: c.clone(),
                        bloom_filter: None,
                        column_index: None,
                        offset_index: None,
                    },
                )?;
            }
            out.close()?;
        }
    }
    let file = writer
        .into_inner()?
        .into_inner()
        .map_err(|e| e.into_error())?;
    file.sync_all()?;
    std::fs::rename(&temporary, dst).with_context(|| format!("renaming to {}", dst.display()))
}

pub fn assemble(o: &Options, log: &Log, t: &Table, notes: &[Value]) -> Result<Vec<Written>> {
    let per_shard: Vec<u64> = notes
        .iter()
        .map(|n| n["rows"][t.name].as_u64().unwrap_or(0))
        .collect();
    if t.sharded {
        return t.finals(o).iter().map(|p| written(p)).collect();
    }
    let dst = file_path(&o.out, t.name);
    if !dst.exists() {
        let inputs: Vec<PathBuf> = (0..SHARDS).map(|s| t.shard_file(o, s)).collect();
        concat_files(&inputs, &dst, t.layout)?;
        log.line(&format!("assembled {}", dst.display()));
    }
    let mut w = written(&dst)?;
    if w.rows != per_shard.iter().sum::<u64>() {
        bail!(
            "{} has {} rows against shard notes {per_shard:?}",
            dst.display(),
            w.rows
        );
    }
    w.shards = per_shard;
    Ok(vec![w])
}

pub fn note_sum(notes: &[Value], key: &str) -> u64 {
    notes.iter().map(|n| n[key].as_u64().unwrap_or(0)).sum()
}

#[derive(Clone, Debug, Default)]
pub struct Check {
    pub kind: &'static str,
    pub values: u64,
    pub failures: u64,
    pub max: f64,
}

pub const EQUAL: &str = "equal";
pub const ROUNDED: &str = "relative error <= 2^-15";
pub const SUMS: &str = "|sum - 1| <= 2^-12";
pub const ABS: &str = "absolute difference <= 2^-12";

#[derive(Clone, Copy, Debug, Default)]
pub struct Acc {
    pub values: u64,
    pub failures: u64,
    pub max: f64,
}

impl Acc {
    pub fn fail(&mut self) {
        self.values += 1;
        self.failures += 1;
    }

    pub fn eq<T: PartialEq>(&mut self, a: T, b: T) {
        self.values += 1;
        self.failures += u64::from(a != b);
    }

    pub fn rel(&mut self, x: Option<f64>, y: Option<f64>) {
        self.values += 1;
        match (x, y) {
            (Some(x), Some(y)) => {
                let e = (x - y).abs();
                let rel = if y == 0.0 {
                    if x == 0.0 { 0.0 } else { f64::INFINITY }
                } else {
                    e / y.abs()
                };
                self.max = self.max.max(rel);
                self.failures += u64::from(rel.is_nan() || rel > BOUND);
            }
            (None, None) => {}
            _ => self.failures += 1,
        }
    }

    pub fn dev(&mut self, d: f64, tol: f64) {
        self.values += 1;
        let d = d.abs();
        self.max = self.max.max(d);
        self.failures += u64::from(d.is_nan() || d > tol);
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub table: String,
    pub dropped: u64,
    pub source_rows: u64,
    pub package_rows: u64,
    pub source_bytes: u64,
    pub package_bytes: u64,
    pub checks: BTreeMap<String, Check>,
}

impl Report {
    pub fn new(table: &str) -> Self {
        Self {
            table: table.to_string(),
            ..Self::default()
        }
    }

    fn entry(&mut self, name: &str, kind: &'static str) -> &mut Check {
        let c = self.checks.entry(name.to_string()).or_default();
        c.kind = kind;
        c
    }

    pub fn put(&mut self, name: &str, kind: &'static str, a: Acc) {
        let c = self.entry(name, kind);
        c.values += a.values;
        c.failures += a.failures;
        c.max = c.max.max(a.max);
    }

    pub fn exact<T: PartialEq>(
        &mut self,
        name: &str,
        a: impl IntoIterator<Item = T>,
        b: impl IntoIterator<Item = T>,
    ) {
        let mut a = a.into_iter();
        let mut b = b.into_iter();
        let mut acc = Acc::default();
        loop {
            match (a.next(), b.next()) {
                (None, None) => break,
                (Some(x), Some(y)) => acc.eq(x, y),
                _ => acc.fail(),
            }
        }
        self.put(name, EQUAL, acc);
    }

    pub fn rounded(
        &mut self,
        name: &str,
        dec: impl IntoIterator<Item = Option<f64>>,
        src: impl IntoIterator<Item = Option<f64>>,
    ) {
        let mut a = dec.into_iter();
        let mut b = src.into_iter();
        let mut acc = Acc::default();
        loop {
            match (a.next(), b.next()) {
                (None, None) => break,
                (Some(x), Some(y)) => acc.rel(x, y),
                _ => acc.fail(),
            }
        }
        self.put(name, ROUNDED, acc);
    }

    pub fn within(
        &mut self,
        name: &str,
        kind: &'static str,
        devs: impl IntoIterator<Item = f64>,
        tol: f64,
    ) {
        let mut acc = Acc::default();
        for d in devs {
            acc.dev(d, tol);
        }
        self.put(name, kind, acc);
    }

    pub fn fact(&mut self, name: &str, ok: bool) {
        let c = self.entry(name, "holds");
        c.values += 1;
        c.failures += u64::from(!ok);
    }

    pub fn count(&mut self, name: &str, n: u64) {
        let c = self.entry(name, "count");
        c.values += n;
    }

    pub fn failures(&self) -> u64 {
        self.checks.values().map(|c| c.failures).sum::<u64>()
            + u64::from(self.source_rows != self.package_rows + self.dropped)
    }

    pub fn line(&self) -> String {
        let bad: Vec<String> = self
            .checks
            .iter()
            .filter(|(_, c)| c.failures > 0)
            .map(|(n, c)| format!("{n} {}/{}", c.failures, c.values))
            .collect();
        format!(
            "{}: source {} rows {} bytes, package {} rows {} bytes, {} rows dropped by rule, {} checks, {}",
            self.table,
            self.source_rows,
            self.source_bytes,
            self.package_rows,
            self.package_bytes,
            self.dropped,
            self.checks.len(),
            if bad.is_empty() && self.source_rows == self.package_rows + self.dropped {
                "all pass".to_string()
            } else {
                format!("failing: {}", bad.join(", "))
            }
        )
    }

    pub fn json(&self) -> Value {
        json!({
            "table": self.table,
            "source_rows": self.source_rows,
            "package_rows": self.package_rows,
            "source_bytes": self.source_bytes,
            "package_bytes": self.package_bytes,
            "dropped_rows": self.dropped,
            "ratio": if self.source_bytes > 0 { self.package_bytes as f64 / self.source_bytes as f64 } else { 0.0 },
            "pass": self.failures() == 0,
            "checks": self.checks.iter().map(|(n, c)| (n.clone(), json!({"kind": c.kind, "values": c.values, "failures": c.failures, "max": c.max}))).collect::<serde_json::Map<String, Value>>(),
        })
    }
}

pub fn bytes_of(files: &[PathBuf]) -> u64 {
    files
        .iter()
        .filter_map(|f| std::fs::metadata(f).ok())
        .map(|m| m.len())
        .sum()
}

pub fn copy_zstd(src: &Path, dst: &Path, level: i32) -> Result<u64> {
    let raw = std::fs::read(src).with_context(|| format!("reading {}", src.display()))?;
    let packed = zstd::bulk::compress(&raw, level)?;
    write_bytes(dst, &packed)?;
    Ok(packed.len() as u64)
}
