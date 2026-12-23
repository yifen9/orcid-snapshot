use crate::io::Log;
use crate::mention::TABLES;
use crate::table::{Writer, lists, parts, scan, strs, text_at, texts, u32s, u64s, values};
use anyhow::{Context, Result, bail};
use arrow_array::types::UInt32Type;
use arrow_array::{Array, RecordBatch, StringArray, StructArray};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

const SEPARATOR: &str = ", ";
const ORG: [&str; 4] = ["org_name", "org_city", "org_region", "org_country"];
const HOST: [&str; 4] = ["name", "city", "region", "country"];
const LISTS: [Option<&str>; 4] = [None, None, None, Some("hosts")];
const BUCKETS: usize = 256;
const FILES: usize = 256;
const BATCH: usize = 1 << 16;
const BUFFER: usize = 1 << 16;

pub struct Options {
    pub snapshot: PathBuf,
    pub ror: PathBuf,
    pub out: PathBuf,
    pub log: PathBuf,
}

pub type Countries = HashMap<String, String>;
type Counts = HashMap<String, u64>;

pub fn countries(ror: &Path) -> Result<Countries> {
    let mut out = Countries::new();
    scan(
        &ror.join("ror_locations.parquet"),
        &["country_code", "country_name"],
        |b| {
            let code = texts(b, "country_code")?;
            let name = texts(b, "country_name")?;
            for r in 0..b.num_rows() {
                let (Some(c), Some(n)) = (text_at(code, r), text_at(name, r)) else {
                    continue;
                };
                let e = out.entry(c.to_owned()).or_insert_with(|| n.to_owned());
                if n < e.as_str() {
                    *e = n.to_owned();
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

pub fn text(parts: [Option<&str>; 4], countries: &Countries) -> String {
    let [name, city, region, code] = parts;
    let country = code.map(|c| countries.get(c).map_or(c, String::as_str));
    [name, city, region, country]
        .into_iter()
        .flatten()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join(SEPARATOR)
}

pub struct Index {
    countries: Countries,
    ids: HashMap<String, u32>,
}

impl Index {
    pub fn load(path: &Path, ror: &Path) -> Result<Self> {
        let mut ids: HashMap<String, u32> = HashMap::new();
        scan(path, &["id", "text"], |b| {
            let id = values::<UInt32Type>(b, "id")?;
            let text = texts(b, "text")?;
            for r in 0..b.num_rows() {
                let next = u32::try_from(ids.len()).context("more than 2^32 texts")?;
                if id.value(r) != next || ids.insert(text.value(r).to_owned(), next).is_some() {
                    bail!(
                        "row {next} of {} is not a new text with id {next}",
                        path.display()
                    );
                }
            }
            Ok(())
        })?;
        Ok(Self {
            countries: countries(ror)?,
            ids,
        })
    }

    pub fn count(&self) -> usize {
        self.ids.len()
    }

    pub fn id(&self, parts: [Option<&str>; 4]) -> Result<u32> {
        let t = text(parts, &self.countries);
        self.ids
            .get(&t)
            .copied()
            .with_context(|| format!("the mention text {t:?} has no row in texts.parquet"))
    }
}

fn columns(arrays: [&StringArray; 4], row: usize) -> [Option<&str>; 4] {
    arrays.map(|a| text_at(a, row))
}

fn struct_texts<'a>(s: &'a StructArray) -> Result<[&'a StringArray; 4]> {
    let field = |n: &str| -> Result<&'a StringArray> {
        s.column_by_name(n)
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .with_context(|| format!("field {n} missing or not text"))
    };
    Ok([
        field(HOST[0])?,
        field(HOST[1])?,
        field(HOST[2])?,
        field(HOST[3])?,
    ])
}

fn batch_texts(
    b: &RecordBatch,
    list: Option<&str>,
    countries: &Countries,
    out: &mut Counts,
) -> Result<()> {
    let mut add = |t: String| *out.entry(t).or_insert(0) += 1;
    match list {
        None => {
            let arrays = [
                texts(b, ORG[0])?,
                texts(b, ORG[1])?,
                texts(b, ORG[2])?,
                texts(b, ORG[3])?,
            ];
            for r in 0..b.num_rows() {
                add(text(columns(arrays, r), countries));
            }
        }
        Some(name) => {
            let items = lists(b, name)?;
            for r in 0..b.num_rows() {
                if items.is_null(r) {
                    continue;
                }
                let inner = items.value(r);
                let s = inner
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .with_context(|| format!("{name} items are not structs"))?;
                let arrays = struct_texts(s)?;
                for k in 0..s.len() {
                    add(text(columns(arrays, k), countries));
                }
            }
        }
    }
    Ok(())
}

fn file_texts(path: &Path, list: Option<&str>, countries: &Countries) -> Result<Counts> {
    let mut out = Counts::new();
    let wanted: Vec<&str> = list.map_or(ORG.to_vec(), |l| vec![l]);
    scan(path, &wanted, |b| batch_texts(b, list, countries, &mut out))?;
    Ok(out)
}

fn bucket(text: &str) -> usize {
    let mut h = DefaultHasher::new();
    text.hash(&mut h);
    (h.finish() % BUCKETS as u64) as usize
}

fn put(w: &mut impl Write, text: &str, count: u64) -> Result<()> {
    let len = u32::try_from(text.len()).context("text longer than 4 GiB")?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(text.as_bytes())?;
    w.write_all(&count.to_le_bytes())?;
    Ok(())
}

fn get(r: &mut impl Read) -> Result<Option<(String, u64)>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let mut bytes = vec![0u8; u32::from_le_bytes(len) as usize];
    r.read_exact(&mut bytes)?;
    let mut count = [0u8; 8];
    r.read_exact(&mut count)?;
    Ok(Some((String::from_utf8(bytes)?, u64::from_le_bytes(count))))
}

fn spill_path(dir: &Path, kind: &str, b: usize) -> PathBuf {
    dir.join(format!("{kind}-{b:03}"))
}

fn spill(o: &Options, countries: &Countries, dir: &Path, log: &Log) -> Result<[u64; 4]> {
    let mut writers = (0..BUCKETS)
        .map(|b| {
            let path = spill_path(dir, "spill", b);
            File::create(&path)
                .map(|f| BufWriter::with_capacity(BUFFER, f))
                .with_context(|| format!("creating {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut mentions = [0u64; 4];
    for (t, table) in TABLES.iter().enumerate() {
        let files = parts(&o.snapshot.join(table))?;
        for chunk in files.chunks(FILES) {
            let merged = chunk
                .par_iter()
                .map(|p| file_texts(p, LISTS[t], countries))
                .try_reduce(Counts::new, |mut a, b| {
                    for (k, v) in b {
                        *a.entry(k).or_insert(0) += v;
                    }
                    Ok(a)
                })?;
            for (k, v) in merged {
                mentions[t] += v;
                put(&mut writers[bucket(&k)], &k, v)?;
            }
        }
        log.line(&format!("{table}: {} mentions", mentions[t]));
    }
    for w in writers {
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    }
    Ok(mentions)
}

fn sort_bucket(dir: &Path, b: usize) -> Result<usize> {
    let from = spill_path(dir, "spill", b);
    let mut counts = Counts::new();
    let mut r = BufReader::with_capacity(BUFFER, File::open(&from)?);
    while let Some((k, v)) = get(&mut r)? {
        *counts.entry(k).or_insert(0) += v;
    }
    let mut sorted: Vec<(String, u64)> = counts.into_iter().collect();
    sorted.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut w = BufWriter::with_capacity(BUFFER, File::create(spill_path(dir, "run", b))?);
    for (k, v) in &sorted {
        put(&mut w, k, *v)?;
    }
    w.flush()?;
    std::fs::remove_file(&from)?;
    Ok(sorted.len())
}

struct Batch {
    ids: Vec<u32>,
    texts: Vec<String>,
    mentions: Vec<u64>,
}

impl Batch {
    fn new() -> Self {
        Self {
            ids: Vec::with_capacity(BATCH),
            texts: Vec::with_capacity(BATCH),
            mentions: Vec::with_capacity(BATCH),
        }
    }

    fn flush(&mut self, w: &mut Writer) -> Result<()> {
        let b = std::mem::replace(self, Self::new());
        w.push(vec![
            u32s("id", b.ids),
            strs("text", b.texts),
            u64s("mentions", b.mentions),
        ])
    }
}

fn merge(dir: &Path, out: &Path) -> Result<(u64, u64)> {
    let mut runs = (0..BUCKETS)
        .map(|b| File::open(spill_path(dir, "run", b)).map(|f| BufReader::with_capacity(BUFFER, f)))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut heap = BinaryHeap::new();
    for (b, r) in runs.iter_mut().enumerate() {
        if let Some((k, v)) = get(r)? {
            heap.push(Reverse((k, v, b)));
        }
    }
    let mut writer = Writer::new(out);
    let mut batch = Batch::new();
    let mut last: Option<String> = None;
    let (mut rows, mut total) = (0u64, 0u64);
    while let Some(Reverse((k, v, b))) = heap.pop() {
        if last.as_ref().is_some_and(|l| l.as_bytes() >= k.as_bytes()) {
            bail!("texts out of order or repeated at {k:?}");
        }
        if let Some(next) = get(&mut runs[b])? {
            heap.push(Reverse((next.0, next.1, b)));
        }
        batch
            .ids
            .push(u32::try_from(rows).context("more than 2^32 texts")?);
        batch.texts.push(k.clone());
        batch.mentions.push(v);
        rows += 1;
        total += v;
        last = Some(k);
        if batch.ids.len() == BATCH {
            batch.flush(&mut writer)?;
        }
    }
    if !batch.ids.is_empty() {
        batch.flush(&mut writer)?;
    }
    writer.finish()?;
    Ok((rows, total))
}

pub fn run(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let countries = countries(&o.ror)?;
    log.line(&format!("ror: {} country names", countries.len()));
    let parent = o
        .out
        .parent()
        .with_context(|| format!("{} has no parent", o.out.display()))?;
    let dir = parent.join(".texts-spill");
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    let mentions = spill(o, &countries, &dir, &log)?;
    let distinct: usize = (0..BUCKETS)
        .into_par_iter()
        .map(|b| sort_bucket(&dir, b))
        .sum::<Result<usize>>()?;
    let (rows, total) = merge(&dir, &o.out)?;
    std::fs::remove_dir_all(&dir)?;
    if rows != distinct as u64 || total != mentions.iter().sum::<u64>() {
        bail!("wrote {rows} texts over {total} mentions from {distinct} texts over {mentions:?}");
    }
    log.line(&format!(
        "{}: {rows} texts over {total} mentions",
        o.out.display()
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mention;
    use crate::ror::Ror;
    use arrow_array::{ArrayRef, ListArray, UInt16Array, UInt32Array, UInt64Array};
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field, Fields};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::sync::Arc;

    const ORCID: &str = "0000-0002-1825-0097";

    fn names() -> Countries {
        [("US", "United States"), ("DE", "Germany")]
            .into_iter()
            .map(|(a, b)| (a.to_owned(), b.to_owned()))
            .collect()
    }

    #[test]
    fn a_text_joins_the_parts_that_are_present_with_the_ror_country_name_or_the_code_as_written() {
        let c = names();
        assert_eq!(
            text([Some("MIT"), Some("Cambridge"), Some("MA"), Some("US")], &c),
            "MIT, Cambridge, MA, United States"
        );
        assert_eq!(
            text([Some("TU Berlin"), None, Some(""), Some("DE")], &c),
            "TU Berlin, Germany"
        );
        assert_eq!(text([Some("Uni"), None, None, Some("us")], &c), "Uni, us");
        assert_eq!(text([Some("Uni"), Some(" "), None, None], &c), "Uni,  ");
        assert_eq!(text([None, None, None, Some("XK")], &c), "XK");
        assert_eq!(text([None, None, None, None], &c), "");
    }

    fn strings(values: &[Option<&str>]) -> ArrayRef {
        Arc::new(StringArray::from(values.to_vec()))
    }

    fn write(path: &Path, columns: Vec<(&str, ArrayRef)>) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut w =
            parquet::arrow::ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None)
                .unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    fn person(n: usize) -> Vec<(&'static str, ArrayRef)> {
        vec![
            ("orcid", strings(&vec![Some(ORCID); n])),
            (
                "put_code",
                Arc::new(UInt64Array::from_iter_values(1..=n as u64)),
            ),
        ]
    }

    fn years(names: &[&'static str], n: usize) -> Vec<(&'static str, ArrayRef)> {
        names
            .iter()
            .map(|d| (*d, Arc::new(UInt16Array::from(vec![None; n])) as ArrayRef))
            .collect()
    }

    fn org(path: &Path, table: usize, rows: &[[Option<&str>; 4]]) {
        let n = rows.len();
        let mut columns = person(n);
        if table == 0 {
            columns.push(("section", strings(&vec![Some("employment"); n])));
        }
        for (k, name) in ORG.iter().enumerate() {
            columns.push((
                name,
                strings(&rows.iter().map(|r| r[k]).collect::<Vec<_>>()),
            ));
        }
        columns.push(("disambiguated_id", strings(&vec![None; n])));
        columns.push(("disambiguation_source", strings(&vec![None; n])));
        let dates: &[&str] = if table == 2 {
            &["completion_year"]
        } else {
            &["start_year", "end_year"]
        };
        columns.extend(years(dates, n));
        write(path, columns);
    }

    fn hosts(path: &Path, rows: &[Option<Vec<[Option<&str>; 4]>>]) {
        let flat: Vec<&[Option<&str>; 4]> = rows.iter().flatten().flatten().collect();
        let names = [
            HOST[0],
            HOST[1],
            HOST[2],
            HOST[3],
            "disambiguated_id",
            "disambiguation_source",
        ];
        let fields: Fields = names
            .iter()
            .map(|n| Field::new(*n, DataType::Utf8, true))
            .collect();
        let children = (0..names.len())
            .map(|k| {
                strings(
                    &flat
                        .iter()
                        .map(|r| r.get(k).copied().flatten())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let items = StructArray::new(fields.clone(), children, None);
        let lengths = rows.iter().map(|r| r.as_ref().map_or(0, Vec::len));
        let valid = rows.iter().map(Option::is_some).collect::<Vec<_>>();
        let list = ListArray::new(
            Arc::new(Field::new("item", DataType::Struct(fields), true)),
            OffsetBuffer::from_lengths(lengths),
            Arc::new(items),
            Some(valid.into()),
        );
        let mut columns = person(rows.len());
        columns.push(("hosts", Arc::new(list) as ArrayRef));
        columns.extend(years(&["start_year", "end_year"], rows.len()));
        write(path, columns);
    }

    fn snapshot(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let root = dir.join("2026-10");
        let ror = dir.join("ror");
        write(
            &ror.join("ror_locations.parquet"),
            vec![
                (
                    "country_code",
                    strings(&[Some("US"), Some("US"), Some("DE"), None]),
                ),
                (
                    "country_name",
                    strings(&[
                        Some("United States of America"),
                        Some("United States"),
                        Some("Germany"),
                        Some("Nowhere"),
                    ]),
                ),
            ],
        );
        let mit = [Some("MIT"), Some("Cambridge"), None, Some("US")];
        let tub = [Some("TU Berlin"), None, None, Some("DE")];
        let zed = [Some("Zed"), None, None, Some("ZZ")];
        org(&root.join("affiliations/a.parquet"), 0, &[mit, tub]);
        org(&root.join("affiliations/b.parquet"), 0, &[mit]);
        org(&root.join("fundings/a.parquet"), 1, &[zed, mit]);
        org(&root.join("peer_reviews/a.parquet"), 2, &[[None; 4]]);
        hosts(
            &root.join("research_resources/a.parquet"),
            &[Some(vec![tub, mit]), None, Some(vec![])],
        );
        let out = root.join("matcher/texts.parquet");
        run(&Options {
            snapshot: root.clone(),
            ror: ror.clone(),
            out: out.clone(),
            log: dir.join("log"),
        })
        .unwrap();
        (root, ror, out)
    }

    #[test]
    fn matcher_texts_lists_every_distinct_text_of_every_table_once_in_byte_order_with_its_mention_count()
     {
        let dir = tempfile::tempdir().unwrap();
        let (root, _, out) = snapshot(dir.path());
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&out).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let mut got = Vec::new();
        for b in reader {
            let b = b.unwrap();
            let id = b.column(0).as_any().downcast_ref::<UInt32Array>().unwrap();
            let t = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            let m = b.column(2).as_any().downcast_ref::<UInt64Array>().unwrap();
            for r in 0..b.num_rows() {
                got.push((id.value(r), t.value(r).to_owned(), m.value(r)));
            }
        }
        let want = [
            "",
            "MIT, Cambridge, United States",
            "TU Berlin, Germany",
            "Zed, ZZ",
        ];
        let counts = [1, 4, 2, 1];
        assert_eq!(
            got,
            (0..4)
                .map(|k| (k as u32, want[k].to_owned(), counts[k]))
                .collect::<Vec<_>>()
        );
        assert!(!root.join("matcher/.texts-spill").exists());
    }

    #[test]
    fn the_mention_loader_gives_every_mention_of_every_table_and_every_host_the_id_that_matcher_texts_wrote()
     {
        let dir = tempfile::tempdir().unwrap();
        let (root, ror, out) = snapshot(dir.path());
        let index = Index::load(&out, &ror).unwrap();
        let ms = mention::load(&root, &Ror::default(), Some(&index), |_| {}).unwrap();
        let got: Vec<(u8, u32)> = ms.rows.iter().map(|m| (m.table, m.text)).collect();
        assert_eq!(
            got,
            [
                (0, 1),
                (0, 2),
                (0, 1),
                (1, 3),
                (1, 1),
                (2, 0),
                (3, 2),
                (3, 1)
            ]
        );
    }
}
