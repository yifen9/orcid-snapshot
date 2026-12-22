mod forms;
mod org;
#[cfg(test)]
mod tests;
mod topic;
mod union;

use crate::io::{Log, write_bytes, write_json};
use anyhow::{Context, Result, bail};
use arrow_array::types::{Float32Type, Float64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, PrimitiveArray, RecordBatch, StringArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use arrow_select::concat::{concat, concat_batches};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::arrow_writer::{
    ArrowColumnChunk, ArrowRowGroupWriterFactory, ArrowWriterOptions, compute_leaves,
};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use crate::pack::{
    BOUND, DROP, Enc, GROUP, PAGE, SHARDS, SUM, code, in_sample, r14, rest, shard, side,
};
pub const HUGE_GROUP: usize = 1 << 26;
pub const HUGE_PAGE: usize = 1 << 28;
pub const NONE: u64 = u64::MAX;

#[derive(Clone, Debug)]
pub struct Options {
    pub align: PathBuf,
    pub union: PathBuf,
    pub roots: Vec<PathBuf>,
    pub out: PathBuf,
    pub parts: Vec<String>,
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
const UNION_LINKS: [&str; 2] = ["work_topics", "summary.json"];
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
const SOURCE_NAMES: [&str; 2] = ["source_name", "assertion_origin_name"];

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
    let temporary = crate::pack::temporary(dst);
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
                &BooleanArray::from(c.iter().map(|&x| in_sample(x)).collect::<Vec<bool>>()),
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
    crate::pack::commit(file, &temporary, dst)?;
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

pub fn pack(o: &Options, log: &Log) -> Result<()> {
    let o = &source(o, log)?;
    for part in chosen(o)? {
        let marker = side(&o.out).join(format!("schema-{part}.json"));
        if marker.exists() {
            log.line(&format!("{part} already packed"));
            continue;
        }
        log.line(&format!("pack {part}"));
        let doc = match part {
            "org" => org::pack_org(o, log)?,
            "place" => org::pack_place(o, log)?,
            "topic" => topic::pack_topic(o, log)?,
            "role" => topic::pack_role(o, log)?,
            "forms" => forms::pack(o, log)?,
            _ => union::pack(o, log)?,
        };
        write_json(&marker, &doc)?;
        clean(o, part)?;
        log.line(&format!("packed {part}"));
    }
    Ok(())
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
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let ext = crate::pack_ext::owns(&name);
            let meta = ParquetMetaDataReader::new().parse_and_finish(&File::open(&path)?)?;
            let schema = meta.file_metadata().schema_descr();
            let clean = schema.columns().iter().all(|c| {
                let top = c.path().parts()[0].as_str();
                !PRIVATE.contains(&top) || (ext && SOURCE_NAMES.contains(&top))
            });
            r.fact(&format!("no_private_columns_in_{name}"), clean);
        } else if path.is_file() {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let raw = std::fs::read(&path)?;
            let text = if path.extension().is_some_and(|e| e == "zst") {
                zstd::stream::decode_all(raw.as_slice())?
            } else {
                raw
            };
            r.fact(
                &format!("no_local_path_in_{name}"),
                !crate::pack::local(&text, &o.roots),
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

pub fn verify(o: &Options, log: &Log) -> Result<u64> {
    let o = &source(o, log)?;
    let mut failed = 0u64;
    let p = privacy(o)?;
    failed += p.failures();
    log.line(&p.line());
    write_json(&side(&o.out).join("verify-privacy.json"), &p.json())?;
    for part in chosen(o)? {
        log.line(&format!("verify {part}"));
        let reports = match part {
            "org" => org::verify_org(o, log)?,
            "place" => org::verify_place(o, log)?,
            "topic" => topic::verify_topic(o, log)?,
            "role" => topic::verify_role(o, log)?,
            "forms" => forms::verify(o, log)?,
            _ => union::verify(o, log)?,
        };
        for r in &reports {
            failed += r.failures();
            log.line(&r.line());
        }
        let value: Vec<Value> = reports.iter().map(Report::json).collect();
        write_json(&side(&o.out).join(format!("verify-{part}.json")), &value)?;
    }
    Ok(failed)
}

pub fn fragment(o: &Options) -> Result<Value> {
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
    if tables.is_empty() {
        return Ok(Value::Null);
    }
    Ok(json!({
        "conventions": conventions(),
        "tables": tables,
    }))
}

fn conventions() -> Value {
    json!({
        "orcid_code": "ORCID iDs are stored as codes, decoded with decode_orcid",
        "order": "every person-keyed table is ordered by shard 0..7 and, within a shard, by the row order of its source (a source of several files read in file-name order, then row order) unless the table's notes.order says otherwise; a table split into files name-<shard>.parquet holds one shard per file, a single-file table holds the shards one after another, each shard starting a new row group and continuing in further row groups when it has more rows than the row-group limit (rows_per_shard gives the counts, so a shard is the run of row groups that adds up to its count); tables that share an alignment are aligned row by row and therefore shard by shard",
        "rounding": "every floating-point column is rounded with round14",
        "remainder": "the other mass of a distribution (p_other columns, the topic_id null row of topic_candidates) is recomputed after rounding as max(1 - sum of the other rounded members of that distribution in float64, 0), stored as float32 without further rounding; for org and place the sum takes the mention's stored candidate values in row order and then the none value, for topic_candidates the segment's other rows in row order; the distribution then sums to 1 within float32 precision, except where the rounded members alone already exceed 1 (a member within 2^-16 of 1 rounds to 1), where the remainder is 0 and the sum is at most 1 + 2^-15; distributions without an other member (topic fields, role vectors, role_forms and role_membership p, weights) are the rounded members alone; a recomputed remainder is not the rounded source remainder: it differs from the source's by the rounding of the members (at most 2^-15 times their sum), by the mass of the dropped candidate rows where rows are dropped, and by the source's own float32 closure error",
        "candidate_drop": "org and place candidate rows whose p, p_internal, p_masked and p_masked_internal are all below 2^-16 (null counts as below) are dropped; the test uses the source values before rounding, so a value just below 2^-16 that would round to 2^-16 is still below; their mass enters the mention's p_other, p_other_internal, p_other_masked and p_other_masked_internal through the remainder rule; n_candidates keeps the source count and n_kept counts the stored rows",
        "labelled": "a mention is labelled when the own_trust of its own table is not null: org_mentions.own_trust decides for org_mentions rows and their org_candidates rows, place_mentions.own_trust for place_mentions rows and their place_candidates rows, and the two can differ; masked columns are null in the source exactly for unlabelled mentions, and for labelled mentions a stored null means equal to the named reference column",
        "sources": "a table's source names the pipeline output it was packed from: paths starting with align/ lie in the ORCID release directory, paths starting with union/ in its OpenAlex evidence directory; these outputs are not part of the release, and a decoded table is defined by its column names and values, not by the source's column order, float width or nullability flags",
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

pub fn kept(p: [Option<f32>; 4]) -> bool {
    p.iter().any(|x| x.is_some_and(|v| v >= DROP))
}

pub fn index(list: &[&str], text: &str) -> Result<u8> {
    list.iter()
        .position(|x| *x == text)
        .map(|i| i as u8)
        .with_context(|| format!("unknown value {text}"))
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
        let props = crate::pack::properties(&schema, layout.group, layout.page, |top| {
            cols.iter()
                .find(|c| c.name == top)
                .map(|c| (c.enc, c.level))
                .with_context(|| format!("no column {top}"))
        })?;
        let temporary = crate::pack::temporary(path);
        let file = File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        let writer = ArrowWriter::try_new_with_options(
            BufWriter::with_capacity(1 << 24, file),
            schema,
            ArrowWriterOptions::new()
                .with_properties(props)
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
        crate::pack::commit(file, &self.temporary, &self.path)?;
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

pub const BATCH: usize = 1 << 16;

pub fn front(
    buffer: &mut VecDeque<RecordBatch>,
    buffered: &mut usize,
    n: usize,
) -> Vec<RecordBatch> {
    let mut need = n.min(*buffered);
    let mut parts = Vec::new();
    while need > 0 {
        let Some(b) = buffer.pop_front() else {
            break;
        };
        if b.num_rows() <= need {
            need -= b.num_rows();
            *buffered -= b.num_rows();
            parts.push(b);
        } else {
            parts.push(b.slice(0, need));
            buffer.push_front(b.slice(need, b.num_rows() - need));
            *buffered -= need;
            need = 0;
        }
    }
    parts
}

fn open_unit(u: &Unit, cols: &[String]) -> Result<(ParquetRecordBatchReader, Vec<usize>)> {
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
    let reader = builder
        .with_projection(mask)
        .with_row_groups(vec![u.group])
        .with_batch_size(BATCH)
        .build()?;
    let projected = arrow_array::RecordBatchReader::schema(&reader);
    let order = cols
        .iter()
        .map(|c| projected.index_of(c))
        .collect::<Result<_, _>>()?;
    Ok((reader, order))
}

pub struct Reader {
    units: Vec<Unit>,
    next: usize,
    cols: Vec<String>,
    live: Option<(ParquetRecordBatchReader, Vec<usize>)>,
    buffer: VecDeque<RecordBatch>,
    buffered: usize,
    schema: Option<SchemaRef>,
}

impl Reader {
    pub fn new<S: AsRef<str>>(files: Vec<PathBuf>, cols: &[S]) -> Result<Self> {
        Ok(Self {
            units: units(&files)?,
            next: 0,
            cols: cols.iter().map(|c| c.as_ref().to_string()).collect(),
            live: None,
            buffer: VecDeque::new(),
            buffered: 0,
            schema: None,
        })
    }

    fn pull(&mut self) -> Result<bool> {
        loop {
            if let Some((reader, order)) = &mut self.live {
                if let Some(b) = reader.next() {
                    let b = b?.project(order)?;
                    self.schema.get_or_insert_with(|| b.schema());
                    self.buffered += b.num_rows();
                    self.buffer.push_back(b);
                    return Ok(true);
                }
                self.live = None;
            }
            let Some(u) = self.units.get(self.next) else {
                return Ok(false);
            };
            self.live = Some(open_unit(u, &self.cols)?);
            self.next += 1;
        }
    }

    fn schema(&mut self) -> Result<SchemaRef> {
        if let Some(s) = &self.schema {
            return Ok(s.clone());
        }
        let u = self.units.first().context("empty package")?;
        let (reader, order) = open_unit(u, &self.cols)?;
        let s = Arc::new(arrow_array::RecordBatchReader::schema(&reader).project(&order)?);
        self.schema = Some(s.clone());
        Ok(s)
    }

    pub fn take_some(&mut self, n: usize) -> Result<RecordBatch> {
        while self.buffered < n && self.pull()? {}
        let parts = front(&mut self.buffer, &mut self.buffered, n);
        let schema = self.schema()?;
        Ok(concat_batches(&schema, &parts)?)
    }

    pub fn take(&mut self, n: usize) -> Result<RecordBatch> {
        let b = self.take_some(n)?;
        if b.num_rows() < n {
            bail!("package ends {} rows early", n - b.num_rows());
        }
        Ok(b)
    }

    pub fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if self.buffer.is_empty() && !self.pull()? {
            return Ok(None);
        }
        let b = self.buffer.pop_front();
        if let Some(b) = &b {
            self.buffered -= b.num_rows();
        }
        Ok(b)
    }

    pub fn done(&mut self) -> Result<bool> {
        while self.buffered == 0 && self.pull()? {}
        Ok(self.buffered == 0)
    }
}

type Map<'a, T> = Box<dyn Fn(RecordBatch) -> Result<T> + Sync + 'a>;

pub struct Pull<'a, T> {
    units: Vec<Unit>,
    next: usize,
    cols: Vec<String>,
    map: Map<'a, T>,
    queue: VecDeque<T>,
}

impl<'a, T: Send> Pull<'a, T> {
    pub fn new(
        files: &[PathBuf],
        cols: &[&str],
        map: impl Fn(RecordBatch) -> Result<T> + Sync + 'a,
    ) -> Result<Self> {
        Ok(Self {
            units: units(files)?,
            next: 0,
            cols: cols.iter().map(|c| c.to_string()).collect(),
            map: Box::new(map),
            queue: VecDeque::new(),
        })
    }

    pub fn next(&mut self) -> Result<Option<T>> {
        if self.queue.is_empty() && self.next < self.units.len() {
            let end = (self.next + rayon::current_num_threads() * 2).min(self.units.len());
            let cols: Vec<&str> = self.cols.iter().map(|c| c.as_str()).collect();
            let map = &self.map;
            let out: Vec<Result<T>> = self.units[self.next..end]
                .par_iter()
                .map(|u| {
                    read_unit(u, &cols)
                        .and_then(&**map)
                        .with_context(|| format!("{} row group {}", u.path.display(), u.group))
                })
                .collect();
            self.next = end;
            for t in out {
                self.queue.push_back(t?);
            }
        }
        Ok(self.queue.pop_front())
    }
}

pub struct Rows<'a> {
    pull: Pull<'a, RecordBatch>,
    buffer: VecDeque<RecordBatch>,
    buffered: usize,
    schema: Option<SchemaRef>,
}

impl<'a> Rows<'a> {
    pub fn shard(files: &[PathBuf], cols: &[&str], s: usize) -> Result<Self> {
        Ok(Self {
            pull: Pull::new(files, cols, move |b| {
                let c = codes(&b)?;
                filter(&b, &in_shard(&c, s))
            })?,
            buffer: VecDeque::new(),
            buffered: 0,
            schema: None,
        })
    }

    fn pull(&mut self) -> Result<bool> {
        let Some(b) = self.pull.next()? else {
            return Ok(false);
        };
        self.schema.get_or_insert_with(|| b.schema());
        self.buffered += b.num_rows();
        self.buffer.push_back(b);
        Ok(true)
    }

    pub fn take_some(&mut self, n: usize) -> Result<RecordBatch> {
        while self.buffered < n && self.pull()? {}
        if self.schema.is_none() {
            self.pull()?;
        }
        let schema = self.schema.clone().context("no rows read")?;
        let parts = front(&mut self.buffer, &mut self.buffered, n);
        Ok(concat_batches(&schema, &parts)?)
    }

    pub fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if self.buffer.is_empty() && !self.pull()? {
            return Ok(None);
        }
        let b = self.buffer.pop_front();
        if let Some(b) = &b {
            self.buffered -= b.num_rows();
        }
        Ok(b)
    }

    pub fn rest(&mut self) -> Result<u64> {
        let mut n = self.buffered as u64;
        self.buffer.clear();
        self.buffered = 0;
        while let Some(b) = self.pull.next()? {
            n += b.num_rows() as u64;
        }
        Ok(n)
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
    let temporary = crate::pack::temporary(dst);
    let file =
        File::create(&temporary).with_context(|| format!("creating {}", temporary.display()))?;
    let mut writer = SerializedFileWriter::new(
        BufWriter::with_capacity(1 << 24, file),
        schema,
        Arc::new(crate::pack::layout(layout.group, layout.page).build()),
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
    crate::pack::commit(file, &temporary, dst)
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

pub fn portable(o: &Options, src: &Path) -> Result<Vec<u8>> {
    let raw = std::fs::read(src).with_context(|| format!("reading {}", src.display()))?;
    Ok(crate::pack::portable(&raw, &o.roots))
}

pub fn copy_zstd(o: &Options, src: &Path, dst: &Path, level: i32) -> Result<u64> {
    let raw = portable(o, src)?;
    let packed = zstd::bulk::compress(&raw, level)?;
    write_bytes(dst, &packed)?;
    Ok(packed.len() as u64)
}
