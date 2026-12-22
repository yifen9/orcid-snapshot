mod codec;
mod dict;
mod schema;
mod spec;
mod transform;
mod verify;
mod write;

#[cfg(test)]
mod tests;

use crate::io::{Log, write_bytes};
use anyhow::{Context, Result, bail};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt16Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use arrow_select::filter::filter_record_batch;
use arrow_select::take::take_record_batch;
use codec::{
    Templates, Tpl, de_list, decode_elem, digest, encode_elem, pack_orcid, ser_list, shard_of,
};
use dict::{DictBuilder, Lookup, Sealed, TemplateCounter};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use transform::{Cols, Ctx, GroupSide, PersonSide, Side, read_enc_elems, read_raw_elems};
use write::{
    Sink, Spill, parquet_batches, read_parquet, read_schema, read_spill, rows_of, sorted_by_key,
    spec as col_spec, write_schema,
};

pub const BUCKETS: usize = 1 << 4;
pub const VERIFY_BUCKETS: usize = 1 << 6;
pub use crate::pack::{SHARDS, in_sample};
const EMIT: usize = 1 << 16;
const TITLE_GROUPS: usize = 1 << 2;

pub const SOURCES: [&str; 12] = [
    "persons",
    "containers",
    "works",
    "affiliations",
    "fundings",
    "peer_reviews",
    "research_resources",
    "person_addresses",
    "person_external_ids",
    "person_keywords",
    "groups",
    "unavailable",
];

pub const COPIED: [&str; 3] = ["errors.parquet", "audit.json", "extract-summary.json"];

const TEMPLATES: &str = "ext_url_templates";
const TITLES: &str = "work_titles";
const JOURNALS: &str = "journal_titles";
const LISTS: &str = "work_external_ids";
pub const DICTIONARIES: [&str; 4] = [TEMPLATES, TITLES, JOURNALS, LISTS];

pub struct Options {
    pub source: PathBuf,
    pub roots: Vec<PathBuf>,
    pub out: PathBuf,
    pub spill: PathBuf,
    pub sharded: Vec<String>,
    pub sample: bool,
}

impl Options {
    pub fn shards(&self, table: &str) -> usize {
        let table = if table == "containers" {
            "persons"
        } else {
            table
        };
        if self.sharded.iter().any(|s| s == table) {
            SHARDS
        } else {
            1
        }
    }

    pub fn file(&self, table: &str, shard: usize) -> String {
        if self.shards(table) == 1 {
            format!("{table}.parquet")
        } else {
            format!("{table}-{shard}.parquet")
        }
    }

    pub fn files(&self, table: &str) -> Vec<String> {
        (0..self.shards(table))
            .map(|s| self.file(table, s))
            .collect()
    }

    fn done(&self, table: &str) -> bool {
        self.files(table).iter().all(|f| self.out.join(f).exists())
    }

    fn encoded(&self) -> PathBuf {
        self.spill.join("encoded")
    }

    fn marker(&self, table: &str) -> PathBuf {
        self.encoded().join(format!("{table}.schema.arrow"))
    }
}

pub fn owns(file: &str) -> bool {
    let stem = file.strip_suffix(".parquet").unwrap_or(file);
    let table = match stem.rsplit_once('-') {
        Some((t, k)) if k.parse::<usize>().is_ok() => t,
        _ => stem,
    };
    SOURCES.contains(&table) || DICTIONARIES.contains(&table) || COPIED.contains(&file)
}

pub fn blocks(source: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(source.join("persons"))? {
        let name = e?.file_name().to_string_lossy().into_owned();
        if let Some(stem) = name.strip_suffix(".parquet") {
            out.push(stem.to_owned());
        }
    }
    out.sort_by_key(|s| {
        let (dir, k) = s.split_once('-').unwrap_or((s.as_str(), "0"));
        (dir.to_owned(), k.parse::<u64>().unwrap_or(0))
    });
    if out.is_empty() {
        bail!("no blocks under {}", source.display());
    }
    Ok(out)
}

pub fn bucket(cuts: &[u64], oid: u64) -> usize {
    cuts.partition_point(|&c| c <= oid)
}

pub fn cuts_of(mut oids: Vec<u64>, buckets: usize) -> Vec<u64> {
    oids.par_sort_unstable();
    (1..buckets)
        .filter_map(|k| oids.get(k * oids.len() / buckets).copied())
        .collect()
}

pub fn source_file(o: &Options, table: &str, block: &str) -> PathBuf {
    o.source.join(table).join(format!("{block}.parquet"))
}

pub fn read_source(
    o: &Options,
    table: &str,
    block: &str,
    columns: Option<&[&str]>,
) -> Result<RecordBatch> {
    let path = source_file(o, table, block);
    if !o.sample {
        return read_parquet(&path, columns);
    }
    let wanted: Option<Vec<&str>> = columns.map(|c| {
        let mut v = c.to_vec();
        if !v.contains(&"orcid") {
            v.push("orcid");
        }
        v
    });
    let b = read_parquet(&path, wanted.as_deref())?;
    let orcid = b
        .column_by_name("orcid")
        .with_context(|| format!("{table} without orcid"))?
        .as_string::<i32>();
    let keep = BooleanArray::from_iter(
        orcid
            .iter()
            .map(|v| Some(v.and_then(pack_orcid).is_some_and(in_sample))),
    );
    Ok(filter_record_batch(&b, &keep)?)
}

fn elems_of(b: &RecordBatch) -> Result<Vec<codec::Elem>> {
    Ok(read_raw_elems(
        b.column_by_name("external_ids")
            .context("missing external_ids")?,
    )?
    .into_iter()
    .flatten()
    .flatten()
    .collect())
}

pub struct Dicts {
    pub templates: Templates,
    pub titles: Option<Lookup>,
    pub journals: Option<Lookup>,
    pub lists: Option<Lookup>,
}

fn dict_path(o: &Options, name: &str) -> PathBuf {
    o.out.join(format!("{name}.parquet"))
}

fn strings_batch(name: &str, values: &[String]) -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Utf8, true)]));
    Ok(RecordBatch::try_new(
        schema,
        vec![Arc::new(StringArray::from_iter_values(values)) as ArrayRef],
    )?)
}

fn text_dictionary(
    o: &Options,
    builder: Sealed,
    name: &str,
    column: &str,
    together: usize,
    log: &Log,
) -> Result<Lookup> {
    let started = Instant::now();
    let specs = vec![col_spec(column, "A22")];
    let schema = Arc::new(Schema::new(vec![Field::new(column, DataType::Utf8, true)]));
    let mut sink = Sink::create(&dict_path(o, name), schema, &specs, together)?;
    let mut buf: Vec<String> = Vec::with_capacity(EMIT);
    let lookup = builder.finish(|b| {
        buf.push(String::from_utf8(b.to_vec())?);
        if buf.len() == EMIT {
            sink.push(strings_batch(column, &buf)?)?;
            buf.clear();
        }
        Ok(())
    })?;
    if !buf.is_empty() {
        sink.push(strings_batch(column, &buf)?)?;
    }
    let (rows, bytes) = sink.finish()?;
    log.line(&format!(
        "{name}.parquet: {rows} rows, {bytes} bytes, {:.0}s",
        started.elapsed().as_secs_f64()
    ));
    Ok(lookup)
}

fn list_batch(rows: &[Option<Vec<codec::Enc>>]) -> Result<RecordBatch> {
    let a = transform::enc_list_array(rows)?;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "external_ids",
        a.data_type().clone(),
        true,
    )]));
    Ok(RecordBatch::try_new(schema, vec![a])?)
}

fn list_dictionary(
    o: &Options,
    builder: Sealed,
    templates: &Templates,
    log: &Log,
) -> Result<Lookup> {
    let started = Instant::now();
    let specs = vec![col_spec("external_ids", "D22")];
    let schema = list_batch(&[])?.schema();
    let mut sink = Sink::create(&dict_path(o, LISTS), schema, &specs, 1)?;
    let mut buf: Vec<Option<Vec<codec::Enc>>> = Vec::with_capacity(EMIT);
    let lookup = builder.finish(|b| {
        let elems = de_list(b).context("unreadable list record")?;
        buf.push(Some(
            elems.iter().map(|e| encode_elem(e, templates)).collect(),
        ));
        if buf.len() == EMIT {
            sink.push(list_batch(&buf)?)?;
            buf.clear();
        }
        Ok(())
    })?;
    if !buf.is_empty() {
        sink.push(list_batch(&buf)?)?;
    }
    let (rows, bytes) = sink.finish()?;
    log.line(&format!(
        "{LISTS}.parquet: {rows} rows, {bytes} bytes, {:.0}s",
        started.elapsed().as_secs_f64()
    ));
    Ok(lookup)
}

fn template_batch(list: &[Tpl]) -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("tid", DataType::UInt16, true),
        Field::new("mode", DataType::Utf8, true),
        Field::new("pre", DataType::Utf8, true),
        Field::new("suf", DataType::Utf8, true),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt16Array::from_iter_values(
                (1..=list.len()).map(|i| i as u16),
            )),
            Arc::new(StringArray::from_iter_values(
                list.iter().map(|t| char::from(t.mode).to_string()),
            )),
            Arc::new(StringArray::from_iter_values(
                list.iter().map(|t| t.pre.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                list.iter().map(|t| t.suf.as_str()),
            )),
        ],
    )?)
}

pub fn load_templates(o: &Options) -> Result<Templates> {
    let b = read_parquet(&dict_path(o, TEMPLATES), None)?;
    let tid = b.column(0).as_primitive::<UInt16Type>();
    let mode = b.column(1).as_string::<i32>();
    let pre = b.column(2).as_string::<i32>();
    let suf = b.column(3).as_string::<i32>();
    let mut list = Vec::with_capacity(b.num_rows());
    for i in 0..b.num_rows() {
        if usize::from(tid.value(i)) != i + 1 {
            bail!("template ids are not 1..n");
        }
        list.push(Tpl {
            mode: mode.value(i).as_bytes()[0],
            pre: pre.value(i).to_owned(),
            suf: suf.value(i).to_owned(),
        });
    }
    Ok(Templates::new(list))
}

fn text_lookup(o: &Options, name: &str) -> Result<Lookup> {
    let mut digests = Vec::new();
    for b in parquet_batches(&dict_path(o, name))? {
        let b = b?;
        let a = b.column(0).as_string::<i32>();
        digests.par_extend(
            (0..a.len())
                .into_par_iter()
                .map(|i| digest(a.value(i).as_bytes())),
        );
    }
    Ok(Lookup::from_digests(digests))
}

fn list_lookup(o: &Options, templates: &Templates) -> Result<Lookup> {
    let mut digests = Vec::new();
    for b in parquet_batches(&dict_path(o, LISTS))? {
        let rows = read_enc_elems(b?.column(0))?;
        digests.par_extend(rows.par_iter().map(|r| {
            let raw: Vec<codec::Elem> = r
                .iter()
                .flatten()
                .map(|e| decode_elem(e, templates))
                .collect();
            digest(&ser_list(&raw))
        }));
    }
    Ok(Lookup::from_digests(digests))
}

fn builder(o: &Options, name: &str) -> Result<Option<DictBuilder>> {
    if dict_path(o, name).exists() {
        return Ok(None);
    }
    Ok(Some(DictBuilder::new(
        &o.spill.join(format!("dict-{name}")),
    )?))
}

fn texts(b: &RecordBatch, name: &str) -> Result<Vec<Vec<u8>>> {
    Ok(b.column_by_name(name)
        .with_context(|| format!("missing column {name}"))?
        .as_string::<i32>()
        .iter()
        .flatten()
        .map(|s| s.as_bytes().to_vec())
        .collect())
}

pub fn phase_dicts(o: &Options, blocks: &[String], lookups: bool, log: &Log) -> Result<Dicts> {
    let started = Instant::now();
    let count = !dict_path(o, TEMPLATES).exists();
    let titles = builder(o, TITLES)?;
    let journals = builder(o, JOURNALS)?;
    let lists = builder(o, LISTS)?;
    let counter = TemplateCounter::default();
    if count || titles.is_some() || journals.is_some() || lists.is_some() {
        let mut columns = Vec::new();
        if titles.is_some() {
            columns.push("title");
        }
        if journals.is_some() {
            columns.push("journal_title");
        }
        if count || lists.is_some() {
            columns.push("external_ids");
        }
        blocks.par_iter().try_for_each(|b| -> Result<()> {
            let works = read_source(o, "works", b, Some(&columns))?;
            if let Some(d) = &titles {
                d.add(texts(&works, "title")?)?;
            }
            if let Some(d) = &journals {
                d.add(texts(&works, "journal_title")?)?;
            }
            if count || lists.is_some() {
                let rows = read_raw_elems(
                    works
                        .column_by_name("external_ids")
                        .context("missing external_ids")?,
                )?;
                if let Some(d) = &lists {
                    d.add(rows.iter().flatten().map(|l| ser_list(l)).collect())?;
                }
                if count {
                    counter.add(&rows.into_iter().flatten().flatten().collect::<Vec<_>>())?;
                    for t in [
                        "affiliations",
                        "fundings",
                        "peer_reviews",
                        "research_resources",
                    ] {
                        counter.add(&elems_of(&read_source(o, t, b, Some(&["external_ids"]))?)?)?;
                    }
                }
            }
            Ok(())
        })?;
        log.line(&format!(
            "dictionary pass over {} blocks in {:.0}s",
            blocks.len(),
            started.elapsed().as_secs_f64()
        ));
    }
    if count {
        let (list, distinct, total) = counter.finish()?;
        log.line(&format!(
            "url templates: {} kept of {distinct} distinct over {total} templated urls",
            list.len()
        ));
        write::write_one(
            &dict_path(o, TEMPLATES),
            template_batch(&list)?,
            &spec::dictionary_specs()[3].1,
            1,
        )?;
    }
    let templates = load_templates(o)?;
    let titles = titles.map(DictBuilder::seal).transpose()?;
    let journals = journals.map(DictBuilder::seal).transpose()?;
    let lists = lists.map(DictBuilder::seal).transpose()?;
    let titles = match titles {
        Some(d) => Some(text_dictionary(o, d, TITLES, "title", TITLE_GROUPS, log)?),
        None if lookups => Some(text_lookup(o, TITLES)?),
        None => None,
    };
    let journals = match journals {
        Some(d) => Some(text_dictionary(o, d, JOURNALS, "journal_title", 1, log)?),
        None if lookups => Some(text_lookup(o, JOURNALS)?),
        None => None,
    };
    let lists = match lists {
        Some(d) => Some(list_dictionary(o, d, &templates, log)?),
        None if lookups => Some(list_lookup(o, &templates)?),
        None => None,
    };
    Ok(Dicts {
        templates,
        titles: titles.filter(|_| lookups),
        journals: journals.filter(|_| lookups),
        lists: lists.filter(|_| lookups),
    })
}

pub fn read_block(
    o: &Options,
    b: &str,
    tables: &BTreeSet<&'static str>,
) -> Result<BTreeMap<&'static str, RecordBatch>> {
    tables
        .iter()
        .map(|t| Ok((*t, read_source(o, t, b, None)?)))
        .collect()
}

pub fn person_side(src: &BTreeMap<&str, RecordBatch>) -> Result<PersonSide> {
    let mut side = PersonSide::default();
    transform::add_containers(&mut side, &Cols::from_batch(&src["containers"]))?;
    for t in &spec::MEMBER_TABLES[..8] {
        transform::add_maxima(&mut side, t, &Cols::from_batch(&src[t]))?;
    }
    Ok(side)
}

pub fn group_side(src: &BTreeMap<&str, RecordBatch>) -> Result<GroupSide> {
    let mut side = GroupSide::default();
    for t in &spec::MEMBER_TABLES[..5] {
        transform::add_members(&mut side, t, &Cols::from_batch(&src[t]))?;
    }
    Ok(side)
}

pub fn with_keys(batch: &RecordBatch, oids: &[u64], block: usize) -> Result<RecordBatch> {
    let seq: Vec<u64> = (0..batch.num_rows() as u64)
        .map(|i| ((block as u64) << 32) | i)
        .collect();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    let mut arrays = batch.columns().to_vec();
    if batch.column_by_name("oid").is_none() {
        fields.push(Field::new("oid", DataType::UInt64, true));
        arrays.push(Arc::new(UInt64Array::from(oids.to_vec())));
    }
    fields.push(Field::new("seq", DataType::UInt64, true));
    arrays.push(Arc::new(UInt64Array::from(seq)));
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?)
}

pub fn route(
    batch: &RecordBatch,
    oids: &[u64],
    shards: usize,
    cuts: &[u64],
    spills: &[Spill],
) -> Result<()> {
    let buckets = cuts.len() + 1;
    if batch.num_rows() == 0 {
        return Ok(());
    }
    let target: Vec<usize> = oids
        .iter()
        .map(|&o| shard_of(o, shards) * buckets + bucket(cuts, o))
        .collect();
    let mut order: Vec<u32> = (0..target.len() as u32).collect();
    order.sort_by_key(|&i| target[i as usize]);
    let sorted = take_record_batch(batch, &UInt32Array::from(order.clone()))?;
    let mut start = 0;
    while start < order.len() {
        let t = target[order[start] as usize];
        let mut end = start;
        while end < order.len() && target[order[end] as usize] == t {
            end += 1;
        }
        spills[t].write(&sorted.slice(start, end - start))?;
        start = end;
    }
    Ok(())
}

pub fn oids_of(batch: &RecordBatch) -> Result<Vec<u64>> {
    if let Some(a) = batch.column_by_name("oid") {
        return Ok(a.as_primitive::<UInt64Type>().values().to_vec());
    }
    batch
        .column_by_name("orcid")
        .context("no orcid column")?
        .as_string::<i32>()
        .iter()
        .map(|v| {
            v.and_then(pack_orcid)
                .with_context(|| format!("malformed orcid {v:?}"))
        })
        .collect()
}

pub fn spill_set(dir: &Path, name: &str, shards: usize, buckets: usize) -> Vec<Spill> {
    (0..shards * buckets)
        .map(|k| Spill::new(dir.join(format!("{name}-{}-{}.arrow", k / buckets, k % buckets))))
        .collect()
}

pub fn clear(spills: &[Spill]) -> Result<()> {
    for s in spills {
        if s.path().exists() {
            std::fs::remove_file(s.path())?;
        }
    }
    Ok(())
}

fn drop_column(batch: &RecordBatch, name: &str) -> Result<RecordBatch> {
    let keep: Vec<usize> = (0..batch.num_columns())
        .filter(|&i| batch.schema().field(i).name() != name)
        .collect();
    Ok(batch.project(&keep)?)
}

pub fn sorted_spill(path: &Path) -> Result<Option<RecordBatch>> {
    let Some(b) = read_spill(path)? else {
        return Ok(None);
    };
    let oid = b
        .column_by_name("oid")
        .context("spill without oid")?
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    let seq = b
        .column_by_name("seq")
        .context("spill without seq")?
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    let key: Vec<(u64, u64)> = oid.into_iter().zip(seq).collect();
    let sorted = sorted_by_key(&b, &key)?;
    Ok(Some(drop_column(&sorted, "seq")?))
}

fn person_cuts(o: &Options, blocks: &[String], buckets: usize) -> Result<Vec<u64>> {
    let oids = blocks
        .par_iter()
        .map(|b| oids_of(&read_source(o, "persons", b, Some(&["orcid"]))?))
        .collect::<Result<Vec<_>>>()?;
    Ok(cuts_of(oids.concat(), buckets))
}

fn sides_of(tables: &[&spec::Table]) -> BTreeSet<&'static str> {
    let mut needed: BTreeSet<&'static str> = tables.iter().map(|t| t.name).collect();
    if needed.contains("persons") {
        needed.insert("containers");
        needed.extend(&spec::MEMBER_TABLES[..8]);
    }
    if needed.contains("groups") {
        needed.extend(&spec::MEMBER_TABLES[..5]);
    }
    needed
}

fn phase_encode(
    o: &Options,
    blocks: &[String],
    tables: &[&spec::Table],
    dicts: &Dicts,
    log: &Log,
) -> Result<()> {
    let started = Instant::now();
    let cuts = person_cuts(o, blocks, BUCKETS)?;
    let ctx = Ctx {
        templates: &dicts.templates,
        titles: dicts.titles.as_ref(),
        journals: dicts.journals.as_ref(),
        lists: dicts.lists.as_ref(),
    };
    let dir = o.encoded();
    let spills: Vec<Vec<Spill>> = tables
        .iter()
        .map(|t| spill_set(&dir, t.name, o.shards(t.name), BUCKETS))
        .collect();
    for s in &spills {
        clear(s)?;
    }
    let schemas: Vec<Mutex<Option<SchemaRef>>> = tables.iter().map(|_| Mutex::new(None)).collect();
    let needed = sides_of(tables);
    blocks
        .par_iter()
        .enumerate()
        .try_for_each(|(bi, b)| -> Result<()> {
            let src = read_block(o, b, &needed)?;
            let persons = if needed.contains("containers") {
                Side::Persons(person_side(&src)?)
            } else {
                Side::None
            };
            let groups = if tables.iter().any(|t| t.name == "groups") {
                Side::Groups(group_side(&src)?)
            } else {
                Side::None
            };
            for (k, t) in tables.iter().enumerate() {
                let side = match t.name {
                    "persons" => &persons,
                    "groups" => &groups,
                    _ => &Side::None,
                };
                let enc = transform::encode(t, &src[t.name], &ctx, side)
                    .with_context(|| format!("encoding {} block {b}", t.name))?;
                let oids = oids_of(&enc)?;
                let keyed = with_keys(&enc, &oids, bi)?;
                {
                    let mut s = schemas[k]
                        .lock()
                        .map_err(|_| anyhow::anyhow!("lock poisoned"))?;
                    if s.is_none() {
                        *s = Some(enc.schema());
                    }
                }
                route(&keyed, &oids, o.shards(t.name), &cuts, &spills[k])?;
            }
            Ok(())
        })?;
    for s in spills.iter().flatten() {
        s.close()?;
    }
    for (k, t) in tables.iter().enumerate() {
        let schema = schemas[k]
            .lock()
            .map_err(|_| anyhow::anyhow!("lock poisoned"))?
            .clone()
            .with_context(|| format!("{} produced no schema", t.name))?;
        write_schema(&o.marker(t.name), &schema)?;
    }
    log.line(&format!(
        "encoded and spilled {} in {:.0}s",
        tables.iter().map(|t| t.name).collect::<Vec<_>>().join(", "),
        started.elapsed().as_secs_f64()
    ));
    Ok(())
}

fn write_shard(o: &Options, t: &spec::Table, shard: usize, log: &Log) -> Result<()> {
    let started = Instant::now();
    let schema = read_schema(&o.marker(t.name))?;
    let specs: Vec<write::Spec> = schema.fields().iter().map(|f| t.code(f.name())).collect();
    let name = o.file(t.name, shard);
    let spills = spill_set(&o.encoded(), t.name, o.shards(t.name), BUCKETS);
    let mine = &spills[shard * BUCKETS..(shard + 1) * BUCKETS];
    let mut sink = Sink::create(&o.out.join(&name), schema, &specs, 1)?;
    for s in mine {
        if let Some(b) = sorted_spill(s.path())? {
            sink.push(b)?;
        }
    }
    let (rows, bytes) = sink.finish()?;
    clear(mine)?;
    log.line(&format!(
        "{name}: {rows} rows, {bytes} bytes, {:.0}s",
        started.elapsed().as_secs_f64()
    ));
    Ok(())
}

fn file_entry(o: &Options, name: &str) -> Result<Value> {
    let path = o.out.join(name);
    let bytes = std::fs::metadata(&path)
        .with_context(|| format!("missing {name}"))?
        .len();
    if name.ends_with(".parquet") {
        Ok(json!({"file": name, "rows": rows_of(&path)?, "bytes": bytes}))
    } else {
        Ok(json!({"file": name, "bytes": bytes}))
    }
}

pub fn pack(o: &Options, log: &Log) -> Result<()> {
    let started = Instant::now();
    let blocks = blocks(&o.source)?;
    let tables = spec::tables();
    std::fs::create_dir_all(&o.out)?;
    std::fs::create_dir_all(&o.spill)?;
    log.line(&format!(
        "{} blocks{}",
        blocks.len(),
        if o.sample { ", 1/64 person sample" } else { "" }
    ));
    let open: Vec<&spec::Table> = tables.iter().filter(|t| !o.done(t.name)).collect();
    let encode: Vec<&spec::Table> = open
        .iter()
        .copied()
        .filter(|t| !o.marker(t.name).exists())
        .collect();
    let lookups = encode.iter().any(|t| t.name == "works");
    let dicts = phase_dicts(o, &blocks, lookups, log)?;
    if !encode.is_empty() {
        phase_encode(o, &blocks, &encode, &dicts, log)?;
    }
    drop(dicts);
    for t in &open {
        for s in 0..o.shards(t.name) {
            if o.out.join(o.file(t.name, s)).exists() {
                let spills = spill_set(&o.encoded(), t.name, o.shards(t.name), BUCKETS);
                clear(&spills[s * BUCKETS..(s + 1) * BUCKETS])?;
            } else {
                write_shard(o, t, s, log)?;
            }
        }
    }
    for f in COPIED {
        let path = o.out.join(f);
        if !path.exists() {
            write_bytes(&path, &copied(o, f)?)?;
        }
    }
    if o.encoded().exists() {
        std::fs::remove_dir_all(o.encoded())?;
    }
    log.line(&format!(
        "packed in {:.0}s",
        started.elapsed().as_secs_f64()
    ));
    Ok(())
}

pub fn copied(o: &Options, file: &str) -> Result<Vec<u8>> {
    let path = o.source.join(file);
    let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    Ok(if file.ends_with(".json") {
        crate::pack::portable(&raw, &o.roots)
    } else {
        raw
    })
}

pub fn fragment(o: &Options) -> Result<Value> {
    let tables = spec::tables();
    let complete = tables.iter().all(|t| o.done(t.name))
        && DICTIONARIES
            .iter()
            .all(|d| o.out.join(format!("{d}.parquet")).exists())
        && COPIED.iter().all(|f| o.out.join(f).exists());
    if !complete {
        return Ok(Value::Null);
    }
    let mut files = Vec::new();
    for d in DICTIONARIES {
        files.push(file_entry(o, &format!("{d}.parquet"))?);
    }
    for t in &tables {
        for (s, name) in o.files(t.name).iter().enumerate() {
            let mut e = file_entry(o, name)?;
            e["table"] = json!(t.name);
            e["shard"] = json!(s);
            files.push(e);
        }
    }
    for f in COPIED {
        files.push(file_entry(o, f)?);
    }
    schema::fragment(o, &tables, &files)
}

pub fn verify(o: &Options, log: &Log) -> Result<Value> {
    let report = verify::run(o, log)?;
    if o.spill.exists() {
        std::fs::remove_dir_all(&o.spill)?;
    }
    Ok(report)
}
