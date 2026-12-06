use crate::evidence::{
    NONE, People, Primary, Topics, decode, encode, read_all, work_topics, write_topics,
};
use crate::io::write_json;
use crate::table::{
    self, f64s, flags, lists, opt_u8s, opt_u16s, parts, scan, strs, text_at, texts, u16s, u32s,
    u64s, values,
};
use anyhow::{Context, Result, bail};
use arrow_array::types::{UInt8Type, UInt16Type, UInt64Type};
use arrow_array::{Array, StringArray, StructArray};
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const ALIGNED: [&str; 4] = ["index", "authorships", "references", "topics"];
const SPILL: &str = ".spill";
const ROW_BYTES: usize = 25;
const OPENALEX: u8 = 1;
const ORCID_DOI: u8 = 2;
const UNKNOWN_RANK: u16 = u16::MAX;
const UNKNOWN_POSITION: u8 = u8::MAX;
const RELATIONSHIPS: usize = 8;
const DOI_TYPE: &str = "doi";
const NULL: &str = "(null)";

pub struct Options {
    pub snapshot: PathBuf,
    pub works: PathBuf,
    pub out: PathBuf,
    pub buckets: u32,
}

pub fn normalise(raw: &str) -> Option<String> {
    let lower = raw.trim().to_lowercase();
    let mut s = lower.as_str();
    for prefix in ["https://", "http://"] {
        s = s.strip_prefix(prefix).unwrap_or(s);
    }
    for prefix in ["www.", "dx."] {
        s = s.strip_prefix(prefix).unwrap_or(s);
    }
    s = s.strip_prefix("doi.org/").unwrap_or(s);
    s = s.strip_prefix("doi:").unwrap_or(s).trim();
    (!s.is_empty()).then(|| s.to_owned())
}

fn key(raw: &str) -> Option<u128> {
    let doi = normalise(raw)?;
    let digest = Sha256::digest(doi.as_bytes());
    let mut head = [0u8; 16];
    head.copy_from_slice(&digest[..16]);
    Some(u128::from_be_bytes(head))
}

#[derive(Default, Clone, Copy, Serialize)]
struct LinkStats {
    rows: u64,
    malformed_orcids: u64,
    doi_ids: u64,
    from_normalized: u64,
    from_value: u64,
    empty: u64,
}

struct Dois {
    keys: Vec<u128>,
    starts: Vec<u32>,
    entries: Vec<u64>,
    relationships: Vec<String>,
    stats: LinkStats,
}

type Piece = (Vec<[u64; 3]>, Vec<Option<String>>, LinkStats);

fn doi_piece(path: &Path) -> Result<Piece> {
    let mut out = Vec::new();
    let mut names: Vec<Option<String>> = Vec::new();
    let mut stats = LinkStats::default();
    scan(path, &["orcid", "external_ids"], |b| {
        let orcid = texts(b, "orcid")?;
        let ids = lists(b, "external_ids")?;
        let items = ids
            .values()
            .as_any()
            .downcast_ref::<StructArray>()
            .context("external_ids items are not structs")?;
        let field = |n: &str| -> Result<&StringArray> {
            items
                .column_by_name(n)
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .with_context(|| format!("external_ids.{n} missing"))
        };
        let (kind, value, normalized, relationship) = (
            field("type")?,
            field("value")?,
            field("normalized")?,
            field("relationship")?,
        );
        let offsets = ids.value_offsets();
        for r in 0..b.num_rows() {
            stats.rows += 1;
            if ids.is_null(r) {
                continue;
            }
            let (lo, hi) = (offsets[r] as usize, offsets[r + 1] as usize);
            if !(lo..hi).any(|k| text_at(kind, k).is_some_and(|t| t.eq_ignore_ascii_case(DOI_TYPE)))
            {
                continue;
            }
            let Some(code) = encode(orcid.value(r)) else {
                stats.malformed_orcids += 1;
                continue;
            };
            for k in lo..hi {
                if !text_at(kind, k).is_some_and(|t| t.eq_ignore_ascii_case(DOI_TYPE)) {
                    continue;
                }
                stats.doi_ids += 1;
                let raw = match text_at(normalized, k).filter(|v| !v.trim().is_empty()) {
                    Some(v) => {
                        stats.from_normalized += 1;
                        Some(v)
                    }
                    None => {
                        stats.from_value += 1;
                        text_at(value, k)
                    }
                };
                let Some(h) = raw.and_then(key) else {
                    stats.empty += 1;
                    continue;
                };
                let rel = text_at(relationship, k).map(str::to_owned);
                let local = match names.iter().position(|n| *n == rel) {
                    Some(p) => p,
                    None => {
                        names.push(rel);
                        names.len() - 1
                    }
                };
                out.push([(h >> 64) as u64, h as u64, (code << 8) | local as u64]);
            }
        }
        Ok(())
    })?;
    Ok((out, names, stats))
}

impl Dois {
    fn load(files: &[PathBuf]) -> Result<Self> {
        let pieces: Vec<Piece> = files
            .par_iter()
            .map(|p| doi_piece(p))
            .collect::<Result<_>>()?;
        let mut names: Vec<Option<String>> = Vec::new();
        let mut stats = LinkStats::default();
        let mut all: Vec<[u64; 3]> = Vec::with_capacity(pieces.iter().map(|p| p.0.len()).sum());
        for (rows, local, s) in pieces {
            let remap: Vec<u64> = local
                .iter()
                .map(|n| {
                    let p = match names.iter().position(|x| x == n) {
                        Some(p) => p,
                        None => {
                            names.push(n.clone());
                            names.len() - 1
                        }
                    };
                    if p >= RELATIONSHIPS {
                        bail!("more than {RELATIONSHIPS} DOI relationship values");
                    }
                    Ok(1u64 << p)
                })
                .collect::<Result<_>>()?;
            all.extend(
                rows.into_iter()
                    .map(|[a, b, c]| [a, b, (c >> 8 << 8) | remap[(c & 0xff) as usize]]),
            );
            stats.rows += s.rows;
            stats.malformed_orcids += s.malformed_orcids;
            stats.doi_ids += s.doi_ids;
            stats.from_normalized += s.from_normalized;
            stats.from_value += s.from_value;
            stats.empty += s.empty;
        }
        all.par_sort_unstable();
        let mut keys = Vec::new();
        let mut starts = Vec::new();
        let mut entries: Vec<u64> = Vec::new();
        for run in all.chunk_by(|a, b| a[0] == b[0] && a[1] == b[1]) {
            keys.push((u128::from(run[0][0]) << 64) | u128::from(run[0][1]));
            starts.push(u32::try_from(entries.len()).context("too many DOI links")?);
            for same in run.chunk_by(|a, b| a[2] >> 8 == b[2] >> 8) {
                let mask = same.iter().fold(0u64, |m, x| m | (x[2] & 0xff));
                entries.push((same[0][2] >> 8 << 8) | mask);
            }
        }
        starts.push(u32::try_from(entries.len()).context("too many DOI links")?);
        Ok(Self {
            keys,
            starts,
            entries,
            relationships: names
                .into_iter()
                .map(|n| n.unwrap_or_else(|| NULL.to_owned()))
                .collect(),
            stats,
        })
    }

    fn find(&self, key: u128) -> Option<(usize, &[u64])> {
        let k = self.keys.binary_search(&key).ok()?;
        Some((
            k,
            &self.entries[self.starts[k] as usize..self.starts[k + 1] as usize],
        ))
    }

    fn codes(&self) -> Vec<u64> {
        let mut codes: Vec<u64> = self.entries.iter().map(|e| e >> 8).collect();
        codes.par_sort_unstable();
        codes.dedup();
        codes
    }

    fn mask_name(&self, mask: u8) -> String {
        if mask == 0 {
            return "-".to_owned();
        }
        self.relationships
            .iter()
            .enumerate()
            .filter(|(k, _)| mask & (1 << k) != 0)
            .map(|(_, n)| n.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    person: u32,
    year: u16,
    work: u64,
    kind: u8,
    n: u16,
    rank: u16,
    position: u8,
    slot: u32,
    route: u8,
}

impl Row {
    fn bytes(&self) -> [u8; ROW_BYTES] {
        let mut out = [0u8; ROW_BYTES];
        out[0..4].copy_from_slice(&self.person.to_le_bytes());
        out[4..6].copy_from_slice(&self.year.to_le_bytes());
        out[6..14].copy_from_slice(&self.work.to_le_bytes());
        out[14] = self.kind;
        out[15..17].copy_from_slice(&self.n.to_le_bytes());
        out[17..19].copy_from_slice(&self.rank.to_le_bytes());
        out[19] = self.position;
        out[20..24].copy_from_slice(&self.slot.to_le_bytes());
        out[24] = self.route;
        out
    }

    fn from(b: &[u8; ROW_BYTES]) -> Self {
        let u16_at = |k: usize| u16::from_le_bytes([b[k], b[k + 1]]);
        let u32_at = |k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
        let mut work = [0u8; 8];
        work.copy_from_slice(&b[6..14]);
        Self {
            person: u32_at(0),
            year: u16_at(4),
            work: u64::from_le_bytes(work),
            kind: b[14],
            n: u16_at(15),
            rank: u16_at(17),
            position: b[19],
            slot: u32_at(20),
            route: b[24],
        }
    }

    fn attributed(&self) -> bool {
        self.position != UNKNOWN_POSITION
    }
}

#[derive(Default, Clone, Serialize)]
struct PartStats {
    index_works: u64,
    first_year: u16,
    last_year: u16,
    index_dois: u64,
    index_works_matched: u64,
    pairs_openalex_only: u64,
    pairs_orcid_doi_only: u64,
    pairs_both: u64,
    works_openalex: u64,
    works_union: u64,
    works_gained: u64,
    works_gained_with_topics: u64,
    work_topics_openalex: u64,
    work_topics_gained: u64,
    pairs_without_authorships: u64,
    references: u64,
    references_with_primary: u64,
}

struct PartOut {
    kinds: Vec<String>,
    rows: Vec<(u64, Row)>,
    matched: Vec<u32>,
    masks: BTreeMap<(u8, u8), u64>,
    topics: Topics,
    stats: PartStats,
}

struct Sources<'a> {
    root: &'a Path,
    out: &'a Path,
    people: &'a People,
    primary: &'a Primary,
    dois: &'a Dois,
}

fn part(c: &Sources, name: &OsString) -> Result<PartOut> {
    let path = |t: &str| c.root.join(t).join(name);
    let mut stats = PartStats {
        first_year: u16::MAX,
        ..PartStats::default()
    };
    let mut kinds: Vec<String> = Vec::new();
    let mut index: HashMap<u64, (u16, u8)> = HashMap::new();
    let mut links: Vec<(u64, u64, u8)> = Vec::new();
    let mut matched: Vec<u32> = Vec::new();
    scan(
        &path("index"),
        &["work_id", "year", "work_type", "doi"],
        |b| {
            let work = values::<UInt64Type>(b, "work_id")?;
            let year = values::<UInt16Type>(b, "year")?;
            let kind = texts(b, "work_type")?;
            let doi = texts(b, "doi")?;
            for r in 0..b.num_rows() {
                let k = kind.value(r);
                let code = match kinds.iter().position(|x| x == k) {
                    Some(p) => p,
                    None => {
                        kinds.push(k.to_owned());
                        kinds.len() - 1
                    }
                };
                let code = u8::try_from(code).context("too many work types")?;
                let (w, y) = (work.value(r), year.value(r));
                if index.insert(w, (y, code)).is_some() {
                    bail!("work W{w} repeats in the index");
                }
                stats.first_year = stats.first_year.min(y);
                stats.last_year = stats.last_year.max(y);
                let Some(h) = text_at(doi, r).and_then(key) else {
                    continue;
                };
                stats.index_dois += 1;
                if let Some((k, entries)) = c.dois.find(h) {
                    stats.index_works_matched += 1;
                    matched.push(k as u32);
                    for e in entries {
                        links.push((e >> 8, w, *e as u8));
                    }
                }
            }
            Ok(())
        },
    )?;
    stats.index_works = index.len() as u64;
    links.sort_unstable();
    let mut doi_pairs: Vec<(u64, u64, u8)> = Vec::with_capacity(links.len());
    for run in links.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        doi_pairs.push((run[0].0, run[0].1, run.iter().fold(0, |m, x| m | x.2)));
    }
    drop(links);

    let mut listed: HashMap<u64, u32> = HashMap::new();
    let mut hits: Vec<(u64, u64, u16, u8)> = Vec::new();
    scan(
        &path("authorships"),
        &["work_id", "rank", "author_id", "position"],
        |b| {
            let work = values::<UInt64Type>(b, "work_id")?;
            let rank = values::<UInt16Type>(b, "rank")?;
            let author = values::<UInt64Type>(b, "author_id")?;
            let position = values::<UInt8Type>(b, "position")?;
            for r in 0..b.num_rows() {
                let w = work.value(r);
                *listed.entry(w).or_default() += 1;
                if author.is_valid(r)
                    && let Some(person) = c.people.get(author.value(r))
                {
                    hits.push((
                        c.people.codes[person as usize],
                        w,
                        rank.value(r),
                        position.value(r),
                    ));
                }
            }
            Ok(())
        },
    )?;
    hits.sort_unstable();
    hits.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

    let mut merged: Vec<(u64, u64, u16, u8, u8, u8)> =
        Vec::with_capacity(hits.len() + doi_pairs.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < hits.len() || j < doi_pairs.len() {
        let h = hits.get(i).map(|h| (h.0, h.1));
        let d = doi_pairs.get(j).map(|d| (d.0, d.1));
        match (h, d) {
            (Some(a), Some(b)) if a == b => {
                let x = hits[i];
                merged.push((x.0, x.1, x.2, x.3, OPENALEX | ORCID_DOI, doi_pairs[j].2));
                i += 1;
                j += 1;
            }
            (Some(a), b) if b.is_none_or(|b| a < b) => {
                let x = hits[i];
                merged.push((x.0, x.1, x.2, x.3, OPENALEX, 0));
                i += 1;
            }
            _ => {
                let x = doi_pairs[j];
                merged.push((x.0, x.1, UNKNOWN_RANK, UNKNOWN_POSITION, ORCID_DOI, x.2));
                j += 1;
            }
        }
    }
    let mut masks: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    for m in &merged {
        match m.4 {
            OPENALEX => stats.pairs_openalex_only += 1,
            ORCID_DOI => stats.pairs_orcid_doi_only += 1,
            _ => stats.pairs_both += 1,
        }
        if m.5 != 0 {
            *masks.entry((m.4, m.5)).or_default() += 1;
        }
    }

    let mut openalex: Vec<u64> = hits.iter().map(|h| h.1).collect();
    openalex.sort_unstable();
    openalex.dedup();
    let mut distinct: Vec<u64> = merged.iter().map(|m| m.1).collect();
    distinct.sort_unstable();
    distinct.dedup();
    stats.works_openalex = openalex.len() as u64;
    stats.works_union = distinct.len() as u64;
    stats.works_gained = stats.works_union - stats.works_openalex;
    let found = work_topics(&path("references"), &distinct, c.primary)?;
    stats.references = found.references;
    stats.references_with_primary = found.with_primary;
    let gained = found.topics.subset(|w| openalex.binary_search(&w).is_err());
    stats.works_gained_with_topics = gained.works.len() as u64;
    stats.work_topics_gained = write_topics(&c.out.join("work_topics").join(name), &gained)?;
    stats.work_topics_openalex = (found.topics.topics.len() - gained.topics.len()) as u64;
    drop(gained);

    let mut rows = Vec::with_capacity(merged.len());
    for &(code, work, rank, position, route, _) in &merged {
        let Some(&(year, kind)) = index.get(&work) else {
            bail!("work W{work} is missing from the index");
        };
        let n = listed.get(&work).copied().unwrap_or(0);
        if n == 0 {
            stats.pairs_without_authorships += 1;
        }
        let n = u16::try_from(n).with_context(|| format!("work W{work} lists too many authors"))?;
        let k = distinct.binary_search(&work).unwrap_or_default();
        rows.push((
            code,
            Row {
                person: 0,
                year,
                work,
                kind,
                n,
                rank,
                position,
                slot: found.slots[k],
                route,
            },
        ));
    }
    Ok(PartOut {
        kinds,
        rows,
        matched,
        masks,
        topics: found.topics,
        stats,
    })
}

struct Spill {
    dir: PathBuf,
    per: u32,
    files: Vec<BufWriter<File>>,
}

impl Spill {
    fn create(dir: &Path, buckets: u32, persons: usize) -> Result<Self> {
        if dir.exists() {
            std::fs::remove_dir_all(dir).with_context(|| format!("clearing {}", dir.display()))?;
        }
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let per = u32::try_from(persons.div_ceil(buckets as usize).max(1))?;
        let files = (0..buckets)
            .map(|b| {
                let path = dir.join(format!("rows-{b:04}"));
                let file =
                    File::create(&path).with_context(|| format!("creating {}", path.display()))?;
                Ok(BufWriter::with_capacity(1 << 16, file))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            dir: dir.to_path_buf(),
            per,
            files,
        })
    }

    fn finish(self) -> Result<(PathBuf, u32)> {
        for w in self.files {
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        }
        Ok((self.dir, self.per))
    }
}

#[derive(Default, Clone, Copy)]
struct BucketStats {
    person_works_union: u64,
    person_year_topics: u64,
    person_years: u64,
    person_first_year: u64,
    persons_openalex: u64,
    persons_gained: u64,
    persons_with_topics: u64,
    persons_with_topics_openalex: u64,
}

struct Shared<'a> {
    spill: &'a Path,
    per: u32,
    out: &'a Path,
    codes: &'a [u64],
    topics: &'a Topics,
    kinds: &'a [String],
    first_year: u16,
}

#[derive(Default)]
struct Years {
    person: Vec<u32>,
    year: Vec<u16>,
    works: Vec<u32>,
    share: Vec<f64>,
    single: Vec<u32>,
    first: Vec<u32>,
    last: Vec<u32>,
    attributed: Vec<u32>,
    topic_works: Vec<u32>,
    topic_share: Vec<f64>,
}

fn bucket(b: u32, s: &Shared) -> Result<BucketStats> {
    let mut stats = BucketStats::default();
    let bytes = read_all(&s.spill.join(format!("rows-{b:04}")))?;
    let mut rows: Vec<Row> = bytes
        .as_chunks::<ROW_BYTES>()
        .0
        .iter()
        .map(Row::from)
        .collect();
    drop(bytes);
    rows.sort_unstable();
    let low = (b * s.per) as usize;
    let high = (low + s.per as usize).min(s.codes.len());
    let orcids: Vec<String> = s.codes[low.min(high)..high]
        .iter()
        .map(|&c| decode(c))
        .collect();
    let orcid = |person: u32| orcids[person as usize - low].as_str();

    let mut pyt: (Vec<u32>, Vec<u16>, Vec<u16>, Vec<f64>) = Default::default();
    let mut py = Years::default();
    let mut pfy: (Vec<u32>, Vec<u16>, Vec<bool>) = Default::default();
    for person_run in rows.chunk_by(|a, c| a.person == c.person) {
        let person = person_run[0].person;
        let any_openalex = person_run.iter().any(|r| r.route & OPENALEX != 0);
        stats.persons_openalex += u64::from(any_openalex);
        stats.persons_gained += u64::from(!any_openalex);
        let topics_openalex = person_run
            .iter()
            .any(|r| r.route & OPENALEX != 0 && r.slot != NONE);
        stats.persons_with_topics_openalex += u64::from(topics_openalex);
        let mut any_topic = false;
        pfy.0.push(person);
        pfy.1.push(person_run[0].year);
        pfy.2.push(person_run[0].year == s.first_year);
        for year_run in person_run.chunk_by(|a, c| a.year == c.year) {
            let year = year_run[0].year;
            let (mut works, mut single, mut first, mut last, mut attributed, mut topic_works) =
                (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
            let (mut share_sum, mut topic_share) = (0f64, 0f64);
            let mut mass: BTreeMap<u16, f64> = BTreeMap::new();
            for w in year_run {
                let share = 1.0 / f64::from(w.n.max(1));
                works += 1;
                share_sum += share;
                if w.attributed() {
                    attributed += 1;
                    if w.n == 1 {
                        single += 1;
                    } else if w.position == 0 {
                        first += 1;
                    } else if w.position == 2 {
                        last += 1;
                    }
                }
                if w.slot != NONE {
                    topic_works += 1;
                    topic_share += share;
                    s.topics.spread(w.slot, share, &mut mass);
                }
            }
            let total: f64 = mass.values().sum();
            for (t, m) in &mass {
                pyt.0.push(person);
                pyt.1.push(year);
                pyt.2.push(*t);
                pyt.3.push(m / total);
            }
            any_topic |= !mass.is_empty();
            py.person.push(person);
            py.year.push(year);
            py.works.push(works);
            py.share.push(share_sum);
            py.single.push(single);
            py.first.push(first);
            py.last.push(last);
            py.attributed.push(attributed);
            py.topic_works.push(topic_works);
            py.topic_share.push(topic_share);
        }
        stats.persons_with_topics += u64::from(any_topic);
    }

    let file = format!("{b:04}.parquet");
    stats.person_works_union = table::write(
        &s.out.join("person_works_union").join(&file),
        vec![
            strs("orcid", rows.iter().map(|w| orcid(w.person))),
            u64s("work_id", rows.iter().map(|w| w.work).collect()),
            u16s("year", rows.iter().map(|w| w.year).collect()),
            strs(
                "work_type",
                rows.iter().map(|w| s.kinds[usize::from(w.kind)].as_str()),
            ),
            u16s("n_authors", rows.iter().map(|w| w.n).collect()),
            opt_u16s(
                "rank",
                rows.iter()
                    .map(|w| w.attributed().then_some(w.rank))
                    .collect(),
            ),
            opt_u8s(
                "position",
                rows.iter()
                    .map(|w| w.attributed().then_some(w.position))
                    .collect(),
            ),
            flags(
                "openalex",
                rows.iter().map(|w| w.route & OPENALEX != 0).collect(),
            ),
            flags(
                "orcid_doi",
                rows.iter().map(|w| w.route & ORCID_DOI != 0).collect(),
            ),
        ],
    )?;
    stats.person_year_topics = table::write(
        &s.out.join("person_year_topics").join(&file),
        vec![
            strs("orcid", pyt.0.iter().map(|&p| orcid(p))),
            u16s("year", pyt.1),
            u16s("topic_id", pyt.2),
            f64s("weight", pyt.3),
        ],
    )?;
    stats.person_years = table::write(
        &s.out.join("person_years").join(&file),
        vec![
            strs("orcid", py.person.iter().map(|&p| orcid(p))),
            u16s("year", py.year),
            u32s("works", py.works),
            f64s("share_sum", py.share),
            u32s("single_author_works", py.single),
            u32s("first_author_works", py.first),
            u32s("last_author_works", py.last),
            u32s("attributed_works", py.attributed),
            u32s("topic_works", py.topic_works),
            f64s("topic_share_sum", py.topic_share),
        ],
    )?;
    stats.person_first_year = table::write(
        &s.out.join("person_first_year").join(&file),
        vec![
            strs("orcid", pfy.0.iter().map(|&p| orcid(p))),
            u16s("first_year", pfy.1),
            flags("censored", pfy.2),
        ],
    )?;
    Ok(stats)
}

#[derive(Serialize)]
struct TableInput {
    table: String,
    files: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Relationship {
    route: String,
    relationships: String,
    pairs: u64,
}

#[derive(Serialize)]
struct Persons {
    openalex_authors: u64,
    orcid_with_doi: u64,
    union: u64,
    openalex: u64,
    gained: u64,
    with_topics: u64,
    with_topics_openalex: u64,
}

#[derive(Serialize)]
struct Summary {
    snapshot: String,
    works: String,
    inputs: Vec<TableInput>,
    snapshot_years: [u16; 2],
    buckets: u32,
    links: LinkStats,
    distinct_orcid_dois: u64,
    orcid_doi_links: u64,
    orcid_dois_matched: u64,
    orcid_doi_links_matched: u64,
    parts: PartStats,
    persons: Persons,
    relationships: Vec<Relationship>,
    rows: BTreeMap<String, u64>,
    work_types: Vec<String>,
    seconds: f64,
}

fn inputs(lists: &[(&str, &[PathBuf])]) -> Result<Vec<TableInput>> {
    lists
        .iter()
        .map(|(t, list)| {
            let mut bytes = 0;
            for p in *list {
                bytes += std::fs::metadata(p)?.len();
            }
            Ok(TableInput {
                table: (*t).to_owned(),
                files: list.len() as u64,
                bytes,
            })
        })
        .collect()
}

fn add(t: &mut PartStats, s: &PartStats) {
    t.index_works += s.index_works;
    t.first_year = t.first_year.min(s.first_year);
    t.last_year = t.last_year.max(s.last_year);
    t.index_dois += s.index_dois;
    t.index_works_matched += s.index_works_matched;
    t.pairs_openalex_only += s.pairs_openalex_only;
    t.pairs_orcid_doi_only += s.pairs_orcid_doi_only;
    t.pairs_both += s.pairs_both;
    t.works_openalex += s.works_openalex;
    t.works_union += s.works_union;
    t.works_gained += s.works_gained;
    t.works_gained_with_topics += s.works_gained_with_topics;
    t.work_topics_openalex += s.work_topics_openalex;
    t.work_topics_gained += s.work_topics_gained;
    t.pairs_without_authorships += s.pairs_without_authorships;
    t.references += s.references;
    t.references_with_primary += s.references_with_primary;
}

pub fn run(options: &Options) -> Result<()> {
    let clock = Instant::now();
    let log = |text: std::fmt::Arguments| {
        eprintln!("[{:>8.1}s] {text}", clock.elapsed().as_secs_f64());
    };
    let root = &options.snapshot;
    let out = &options.out;
    let lists: Vec<Vec<PathBuf>> = ALIGNED
        .iter()
        .map(|t| parts(&root.join(t)))
        .collect::<Result<_>>()?;
    let names: Vec<OsString> = lists[0]
        .iter()
        .map(|p| p.file_name().unwrap_or_default().to_os_string())
        .collect();
    for (t, list) in ALIGNED.iter().zip(&lists) {
        if list.len() != names.len()
            || list
                .iter()
                .zip(&names)
                .any(|(p, n)| p.file_name() != Some(n.as_os_str()))
        {
            bail!("the part files of {t} differ from those of index");
        }
    }
    let author_parts = parts(&root.join("authors"))?;
    let work_parts = parts(&options.works)?;
    let mut tables: Vec<(&str, &[PathBuf])> = ALIGNED
        .iter()
        .zip(&lists)
        .map(|(t, l)| (*t, l.as_slice()))
        .collect();
    tables.push(("authors", &author_parts));
    tables.push(("orcid_works", &work_parts));
    let inputs = inputs(&tables)?;

    let dois = Dois::load(&work_parts)?;
    let distinct_dois = dois.keys.len() as u64;
    let doi_links = dois.entries.len() as u64;
    log(format_args!(
        "doi ids={} distinct dois={} (orcid, doi) links={} relationships={:?}",
        dois.stats.doi_ids, distinct_dois, doi_links, dois.relationships
    ));
    let people = People::load(&author_parts)?;
    let mut codes = dois.codes();
    let orcid_with_doi = codes.len() as u64;
    codes.extend_from_slice(&people.codes);
    codes.par_sort_unstable();
    codes.dedup();
    if codes.len() > NONE as usize {
        bail!("too many ORCID iDs");
    }
    log(format_args!(
        "openalex persons={} orcid persons with doi={} union={}",
        people.codes.len(),
        orcid_with_doi,
        codes.len()
    ));
    let primary = Primary::load(&lists[3])?;
    log(format_args!("primary topics={}", primary.len()));

    let context = Sources {
        root,
        out,
        people: &people,
        primary: &primary,
        dois: &dois,
    };
    let mut spill = Spill::create(&out.join(SPILL), options.buckets, codes.len())?;
    let mut store = Topics::default();
    let mut kinds: Vec<String> = Vec::new();
    let mut matched = vec![false; dois.keys.len()];
    let mut masks: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    let mut totals = PartStats {
        first_year: u16::MAX,
        ..PartStats::default()
    };
    let step = 2 * rayon::current_num_threads();
    for first in (0..names.len()).step_by(step) {
        let done: Vec<PartOut> = (first..(first + step).min(names.len()))
            .into_par_iter()
            .map(|k| part(&context, &names[k]))
            .collect::<Result<_>>()?;
        for p in done {
            let remap: Vec<u8> = p
                .kinds
                .iter()
                .map(|k| match kinds.iter().position(|x| x == k) {
                    Some(c) => u8::try_from(c).context("too many work types"),
                    None => {
                        kinds.push(k.clone());
                        u8::try_from(kinds.len() - 1).context("too many work types")
                    }
                })
                .collect::<Result<_>>()?;
            let base = store.append(p.topics)?;
            for (code, row) in &p.rows {
                let mut row = *row;
                row.person = codes.binary_search(code).unwrap_or_default() as u32;
                row.kind = remap[usize::from(row.kind)];
                if row.slot != NONE {
                    row.slot += base;
                }
                let b = (row.person / spill.per) as usize;
                spill.files[b].write_all(&row.bytes())?;
            }
            for k in p.matched {
                matched[k as usize] = true;
            }
            for (k, v) in p.masks {
                *masks.entry(k).or_default() += v;
            }
            add(&mut totals, &p.stats);
        }
        log(format_args!(
            "parts {}/{} pairs openalex={} doi={} both={} work_topics={}",
            (first + step).min(names.len()),
            names.len(),
            totals.pairs_openalex_only,
            totals.pairs_orcid_doi_only,
            totals.pairs_both,
            store.topics.len()
        ));
    }
    let dois_matched = matched.iter().filter(|&&m| m).count() as u64;
    let links_matched = matched
        .iter()
        .enumerate()
        .filter(|(_, m)| **m)
        .map(|(k, _)| u64::from(dois.starts[k + 1] - dois.starts[k]))
        .sum();
    drop(matched);
    let relationships = masks
        .iter()
        .map(|(&(route, mask), &pairs)| Relationship {
            route: if route == ORCID_DOI {
                "orcid_doi".to_owned()
            } else {
                "both".to_owned()
            },
            relationships: dois.mask_name(mask),
            pairs,
        })
        .collect();
    let links = dois.stats;
    let relationship_names = dois.relationships.clone();
    drop(dois);
    drop(primary);
    store.shrink();
    let (spill_dir, per) = spill.finish()?;
    let shared = Shared {
        spill: &spill_dir,
        per,
        out,
        codes: &codes,
        topics: &store,
        kinds: &kinds,
        first_year: totals.first_year,
    };
    let stats: Vec<BucketStats> = (0..options.buckets)
        .into_par_iter()
        .map(|b| bucket(b, &shared))
        .collect::<Result<_>>()?;
    std::fs::remove_dir_all(&spill_dir)
        .with_context(|| format!("removing {}", spill_dir.display()))?;
    let sum = |f: fn(&BucketStats) -> u64| stats.iter().map(f).sum::<u64>();
    let mut rows = BTreeMap::new();
    rows.insert(
        "person_works_union".to_owned(),
        sum(|s| s.person_works_union),
    );
    rows.insert(
        "person_year_topics".to_owned(),
        sum(|s| s.person_year_topics),
    );
    rows.insert("person_years".to_owned(), sum(|s| s.person_years));
    rows.insert("person_first_year".to_owned(), sum(|s| s.person_first_year));
    rows.insert("work_topics".to_owned(), totals.work_topics_gained);
    log(format_args!(
        "rows {rows:?} relationships {relationship_names:?}"
    ));
    write_json(
        &out.join("summary.json"),
        &Summary {
            snapshot: root.display().to_string(),
            works: options.works.display().to_string(),
            inputs,
            snapshot_years: [totals.first_year, totals.last_year],
            buckets: options.buckets,
            links,
            distinct_orcid_dois: distinct_dois,
            orcid_doi_links: doi_links,
            orcid_dois_matched: dois_matched,
            orcid_doi_links_matched: links_matched,
            persons: Persons {
                openalex_authors: people.codes.len() as u64,
                orcid_with_doi,
                union: sum(|s| s.person_first_year),
                openalex: sum(|s| s.persons_openalex),
                gained: sum(|s| s.persons_gained),
                with_topics: sum(|s| s.persons_with_topics),
                with_topics_openalex: sum(|s| s.persons_with_topics_openalex),
            },
            parts: totals,
            relationships,
            rows,
            work_types: kinds,
            seconds: clock.elapsed().as_secs_f64(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::tests::{read, snapshot};
    use crate::table::Column;
    use arrow_array::{ArrayRef, ListArray};
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field, Fields};
    use std::sync::Arc;

    type Id<'a> = (&'a str, Option<&'a str>, Option<&'a str>, Option<&'a str>);

    fn external_ids(rows: &[Vec<Id>]) -> Column {
        let all: Vec<&Id> = rows.iter().flatten().collect();
        let fields = Fields::from(vec![
            Field::new("type", DataType::Utf8, true),
            Field::new("value", DataType::Utf8, true),
            Field::new("normalized", DataType::Utf8, true),
            Field::new("relationship", DataType::Utf8, true),
        ]);
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter(all.iter().map(|x| Some(x.0)))),
            Arc::new(StringArray::from_iter(all.iter().map(|x| x.1))),
            Arc::new(StringArray::from_iter(all.iter().map(|x| x.2))),
            Arc::new(StringArray::from_iter(all.iter().map(|x| x.3))),
        ];
        let items = StructArray::new(fields.clone(), arrays, None);
        let item = Arc::new(Field::new("item", DataType::Struct(fields), false));
        let mut offsets = vec![0i32];
        for r in rows {
            offsets.push(offsets.last().copied().unwrap_or_default() + r.len() as i32);
        }
        let list = ListArray::new(
            item.clone(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(items),
            None,
        );
        (
            Field::new("external_ids", DataType::List(item), true),
            Arc::new(list),
        )
    }

    #[test]
    fn dois_normalise_to_bare_lowercase() {
        for raw in [
            "10.1/AbC",
            " https://doi.org/10.1/abc",
            "http://dx.doi.org/10.1/ABC",
            "https://www.doi.org/10.1/abc",
            "doi:10.1/abc",
            "DOI: 10.1/abc",
        ] {
            assert_eq!(normalise(raw).as_deref(), Some("10.1/abc"), "{raw}");
        }
        assert_eq!(normalise("  "), None);
        assert_eq!(normalise("https://doi.org/"), None);
    }

    #[test]
    fn union_tables_from_a_tiny_snapshot() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("snap");
        snapshot(&root)?;
        let (a, b, c) = (
            "0000-0001-5109-370X",
            "0000-0002-1825-0097",
            "0000-0003-1415-9269",
        );
        let works = dir.path().join("works");
        let rows: Vec<Vec<Id>> = vec![
            vec![
                ("doi", Some("https://doi.org/10.1/C"), None, Some("self")),
                ("isbn", Some("123"), Some("123"), Some("self")),
            ],
            vec![("doi", Some("10.1/A"), Some("10.1/a"), Some("self"))],
            vec![("DOI", Some("doi:10.1/E"), None, None)],
            vec![
                ("doi", Some("x"), Some("10.1/a"), Some("part-of")),
                (
                    "doi",
                    Some("HTTP://DX.DOI.ORG/10.1/F"),
                    Some(" "),
                    Some("self"),
                ),
            ],
            vec![("doi", Some(" "), None, Some("self"))],
            vec![("doi", Some("10.1/a"), None, None)],
            vec![],
        ];
        table::write(
            &works.join("000.parquet"),
            vec![
                strs("orcid", [a, b, b, c, c, "bad", b]),
                external_ids(&rows),
            ],
        )?;
        let out = dir.path().join("out");
        run(&Options {
            snapshot: root,
            works,
            out: out.clone(),
            buckets: 2,
        })?;
        assert_eq!(
            read(
                &out.join("person_works_union"),
                &[
                    "orcid",
                    "work_id",
                    "year",
                    "n_authors",
                    "rank",
                    "position",
                    "openalex",
                    "orcid_doi"
                ]
            )?,
            [
                format!("{a}|102|1990|1|0|0|true|true"),
                format!("{a}|101|2000|1024|1022|1|true|false"),
                format!("{a}|103|2001|3|2|2|true|false"),
                format!("{b}|200|1995|0|-|-|false|true"),
                format!("{b}|100|2000|2|0|0|true|true"),
                format!("{b}|101|2000|1024|0|0|true|false"),
                format!("{b}|103|2001|3|0|0|true|false"),
                format!("{c}|201|1995|0|-|-|false|true"),
                format!("{c}|100|2000|2|-|-|false|true"),
            ]
        );
        assert_eq!(
            read(
                &out.join("work_topics"),
                &["work_id", "topic_id", "count", "total"]
            )?,
            ["201|10001|1|1"]
        );
        let share_100 = 0.5;
        let share_101 = 1.0 / 1024.0;
        let t1 = share_100 * 2.0 / 3.0 + share_101;
        let t2 = share_100 / 3.0;
        assert_eq!(
            read(
                &out.join("person_year_topics"),
                &["orcid", "year", "topic_id", "weight"]
            )?,
            [
                format!("{a}|2000|10001|1.000000"),
                format!("{b}|2000|10001|{:.6}", t1 / (t1 + t2)),
                format!("{b}|2000|10002|{:.6}", t2 / (t1 + t2)),
                format!("{c}|1995|10001|1.000000"),
                format!("{c}|2000|10001|{:.6}", 2.0 / 3.0),
                format!("{c}|2000|10002|{:.6}", 1.0 / 3.0),
            ]
        );
        assert_eq!(
            read(
                &out.join("person_years"),
                &[
                    "orcid",
                    "year",
                    "works",
                    "share_sum",
                    "single_author_works",
                    "first_author_works",
                    "last_author_works",
                    "attributed_works",
                    "topic_works"
                ]
            )?,
            [
                format!("{a}|1990|1|1.000000|1|0|0|1|0"),
                format!("{a}|2000|1|{share_101:.6}|0|0|0|1|1"),
                format!("{a}|2001|1|{:.6}|0|0|1|1|0", 1.0 / 3.0),
                format!("{b}|1995|1|1.000000|0|0|0|0|0"),
                format!("{b}|2000|2|{:.6}|0|2|0|2|2", share_100 + share_101),
                format!("{b}|2001|1|{:.6}|0|1|0|1|0", 1.0 / 3.0),
                format!("{c}|1995|1|1.000000|0|0|0|0|1"),
                format!("{c}|2000|1|0.500000|0|0|0|0|1"),
            ]
        );
        assert_eq!(
            read(
                &out.join("person_first_year"),
                &["orcid", "first_year", "censored"]
            )?,
            [
                format!("{a}|1990|true"),
                format!("{b}|1995|false"),
                format!("{c}|1995|false"),
            ]
        );
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("summary.json"))?)?;
        assert_eq!(summary["links"]["doi_ids"], 6);
        assert_eq!(summary["links"]["from_normalized"], 2);
        assert_eq!(summary["links"]["empty"], 1);
        assert_eq!(summary["links"]["malformed_orcids"], 1);
        assert_eq!(summary["distinct_orcid_dois"], 4);
        assert_eq!(summary["orcid_doi_links"], 5);
        assert_eq!(summary["orcid_doi_links_matched"], 5);
        assert_eq!(summary["parts"]["index_dois"], 4);
        assert_eq!(summary["parts"]["pairs_openalex_only"], 4);
        assert_eq!(summary["parts"]["pairs_both"], 2);
        assert_eq!(summary["parts"]["pairs_orcid_doi_only"], 3);
        assert_eq!(summary["parts"]["pairs_without_authorships"], 2);
        assert_eq!(summary["parts"]["works_gained"], 2);
        assert_eq!(summary["parts"]["work_topics_openalex"], 3);
        assert_eq!(summary["persons"]["gained"], 1);
        assert_eq!(summary["persons"]["union"], 3);
        assert!(!out.join(SPILL).exists());
        Ok(())
    }
}
