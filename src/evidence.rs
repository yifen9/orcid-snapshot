use crate::io::write_json;
use crate::refdata::Input;
use crate::table::{
    self, f64s, flags, opt_strs, parts, scan, strs, text_at, texts, u8s, u16s, u32s, u64s, values,
};
use anyhow::{Context, Result, bail};
use arrow_array::Array;
use arrow_array::types::{UInt8Type, UInt16Type, UInt64Type};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const ALIGNED: [&str; 5] = ["index", "authorships", "works", "references", "topics"];
pub(crate) const NONE: u32 = u32::MAX;
const SHIFT: u32 = 8;
const SPILL: &str = ".spill";
const WORK_BYTES: usize = 24;
const SLOT_BYTES: usize = 20;
const ROR_PREFIX: &str = "https://ror.org/";

pub struct Options {
    pub snapshot: PathBuf,
    pub out: PathBuf,
    pub buckets: u32,
}

pub fn encode(raw: &str) -> Option<u64> {
    let bytes = raw.as_bytes();
    if bytes.len() != 19 {
        return None;
    }
    let mut digits = 0u64;
    let mut check = 0u64;
    for (k, &c) in bytes.iter().enumerate() {
        if k % 5 == 4 {
            if c != b'-' {
                return None;
            }
        } else if k == 18 {
            check = match c {
                b'0'..=b'9' => u64::from(c - b'0'),
                b'X' | b'x' => 10,
                _ => return None,
            };
        } else if c.is_ascii_digit() {
            digits = digits * 10 + u64::from(c - b'0');
        } else {
            return None;
        }
    }
    Some(digits * 16 + check)
}

pub fn decode(code: u64) -> String {
    let digits = format!("{:015}", code / 16);
    let check = match code % 16 {
        10 => 'X',
        c => char::from(b'0' + c as u8),
    };
    format!(
        "{}-{}-{}-{}{check}",
        &digits[0..4],
        &digits[4..8],
        &digits[8..12],
        &digits[12..15]
    )
}

pub(crate) struct People {
    pub(crate) codes: Vec<u64>,
    authors: Vec<(u64, u32)>,
    rows: u64,
    malformed: u64,
}

impl People {
    pub(crate) fn load(parts: &[PathBuf]) -> Result<Self> {
        let pieces: Vec<(Vec<(u64, u64)>, u64)> = parts
            .par_iter()
            .map(|path| {
                let mut found = Vec::new();
                let mut malformed = 0u64;
                scan(path, &["id", "orcid_id"], |b| {
                    let id = values::<UInt64Type>(b, "id")?;
                    let orcid = texts(b, "orcid_id")?;
                    for r in 0..b.num_rows() {
                        if let Some(raw) = text_at(orcid, r) {
                            match encode(raw) {
                                Some(code) => found.push((id.value(r), code)),
                                None => malformed += 1,
                            }
                        }
                    }
                    Ok(())
                })?;
                Ok((found, malformed))
            })
            .collect::<Result<_>>()?;
        let malformed = pieces.iter().map(|p| p.1).sum();
        let mut pairs: Vec<(u64, u64)> = pieces.into_iter().flat_map(|p| p.0).collect();
        pairs.par_sort_unstable();
        if pairs.windows(2).any(|w| w[0].0 == w[1].0) {
            bail!("an author id repeats in the authors table");
        }
        let mut codes: Vec<u64> = pairs.iter().map(|p| p.1).collect();
        codes.par_sort_unstable();
        codes.dedup();
        if codes.len() > NONE as usize {
            bail!("too many ORCID iDs");
        }
        let authors = pairs
            .iter()
            .map(|&(author, code)| {
                let person = codes.binary_search(&code).unwrap_or_default() as u32;
                (author, person)
            })
            .collect();
        Ok(Self {
            rows: pairs.len() as u64,
            codes,
            authors,
            malformed,
        })
    }

    pub(crate) fn get(&self, author: u64) -> Option<u32> {
        self.authors
            .binary_search_by_key(&author, |a| a.0)
            .ok()
            .map(|k| self.authors[k].1)
    }
}

pub struct Primary {
    buckets: Vec<u32>,
    entries: Vec<[u8; 3]>,
}

impl Primary {
    pub(crate) fn load(parts: &[PathBuf]) -> Result<Self> {
        let pieces: Vec<Vec<u64>> = parts
            .par_iter()
            .map(|path| {
                let mut out = Vec::new();
                scan(path, &["work_id", "rank", "topic_id"], |b| {
                    let work = values::<UInt64Type>(b, "work_id")?;
                    let rank = values::<UInt8Type>(b, "rank")?;
                    let topic = values::<UInt16Type>(b, "topic_id")?;
                    for r in 0..b.num_rows() {
                        if rank.value(r) == 0 {
                            out.push((work.value(r) << 16) | u64::from(topic.value(r)));
                        }
                    }
                    Ok(())
                })?;
                Ok(out)
            })
            .collect::<Result<_>>()?;
        let mut packed = Vec::with_capacity(pieces.iter().map(Vec::len).sum());
        for piece in pieces {
            packed.extend(piece);
        }
        Self::build(packed)
    }

    fn build(mut packed: Vec<u64>) -> Result<Self> {
        packed.par_sort_unstable();
        if let Some(pair) = packed.windows(2).find(|w| w[0] >> 16 == w[1] >> 16) {
            bail!("work W{} has two primary topics", pair[0] >> 16);
        }
        if packed.len() > u32::MAX as usize {
            bail!("too many works with a primary topic");
        }
        let count = packed
            .last()
            .map_or(0, |&v| (v >> 16 >> SHIFT) as usize + 1);
        let mut buckets = vec![0u32; count + 1];
        for &v in &packed {
            buckets[(v >> 16 >> SHIFT) as usize + 1] += 1;
        }
        for k in 0..count {
            buckets[k + 1] += buckets[k];
        }
        let entries = packed
            .iter()
            .map(|&v| {
                let [a, b] = (v as u16).to_le_bytes();
                [(v >> 16) as u8, a, b]
            })
            .collect();
        Ok(Self { buckets, entries })
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, work: u64) -> Option<u16> {
        let bucket = (work >> SHIFT) as usize;
        let (&lo, &hi) = (self.buckets.get(bucket)?, self.buckets.get(bucket + 1)?);
        let low = work as u8;
        self.entries[lo as usize..hi as usize]
            .iter()
            .find(|e| e[0] == low)
            .map(|e| u16::from_le_bytes([e[1], e[2]]))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PersonWork {
    person: u32,
    year: u16,
    work: u64,
    kind: u8,
    n: u16,
    rank: u16,
    position: u8,
    slot: u32,
}

impl PersonWork {
    fn bytes(&self) -> [u8; WORK_BYTES] {
        let mut out = [0u8; WORK_BYTES];
        out[0..4].copy_from_slice(&self.person.to_le_bytes());
        out[4..6].copy_from_slice(&self.year.to_le_bytes());
        out[6..14].copy_from_slice(&self.work.to_le_bytes());
        out[14] = self.kind;
        out[15..17].copy_from_slice(&self.n.to_le_bytes());
        out[17..19].copy_from_slice(&self.rank.to_le_bytes());
        out[19] = self.position;
        out[20..24].copy_from_slice(&self.slot.to_le_bytes());
        out
    }

    fn from(b: &[u8; WORK_BYTES]) -> Self {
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
        }
    }
}

type Slot = (u32, u64, u64);

type InstRows<'a> = (
    Vec<u32>,
    Vec<u16>,
    Vec<u64>,
    Vec<Option<&'a str>>,
    Vec<f64>,
    Vec<u32>,
);

fn slot_bytes(s: &Slot) -> [u8; SLOT_BYTES] {
    let mut out = [0u8; SLOT_BYTES];
    out[0..4].copy_from_slice(&s.0.to_le_bytes());
    out[4..12].copy_from_slice(&s.1.to_le_bytes());
    out[12..20].copy_from_slice(&s.2.to_le_bytes());
    out
}

fn slot_from(b: &[u8; SLOT_BYTES]) -> Slot {
    let mut person = [0u8; 4];
    let mut work = [0u8; 8];
    let mut inst = [0u8; 8];
    person.copy_from_slice(&b[0..4]);
    work.copy_from_slice(&b[4..12]);
    inst.copy_from_slice(&b[12..20]);
    (
        u32::from_le_bytes(person),
        u64::from_le_bytes(work),
        u64::from_le_bytes(inst),
    )
}

#[derive(Default)]
pub(crate) struct Topics {
    pub(crate) works: Vec<u64>,
    pub(crate) totals: Vec<u32>,
    pub(crate) starts: Vec<u32>,
    pub(crate) topics: Vec<u16>,
    pub(crate) counts: Vec<u32>,
}

impl Topics {
    pub(crate) fn get(&self, slot: u32) -> (u32, &[u16], &[u32]) {
        let k = slot as usize;
        let lo = self.starts[k] as usize;
        let hi = self
            .starts
            .get(k + 1)
            .map_or(self.topics.len(), |&s| s as usize);
        (self.totals[k], &self.topics[lo..hi], &self.counts[lo..hi])
    }

    pub(crate) fn spread(&self, slot: u32, share: f64, mass: &mut BTreeMap<u16, f64>) {
        let (total, list, counts) = self.get(slot);
        for (t, c) in list.iter().zip(counts) {
            *mass.entry(*t).or_default() += share * f64::from(*c) / f64::from(total);
        }
    }

    pub(crate) fn subset(&self, keep: impl Fn(u64) -> bool) -> Topics {
        let mut out = Topics::default();
        for (k, &work) in self.works.iter().enumerate() {
            if !keep(work) {
                continue;
            }
            let (total, list, counts) = self.get(k as u32);
            out.works.push(work);
            out.totals.push(total);
            out.starts.push(out.topics.len() as u32);
            out.topics.extend_from_slice(list);
            out.counts.extend_from_slice(counts);
        }
        out
    }

    pub(crate) fn shrink(&mut self) {
        self.totals.shrink_to_fit();
        self.starts.shrink_to_fit();
        self.topics.shrink_to_fit();
        self.counts.shrink_to_fit();
    }

    pub(crate) fn append(&mut self, other: Topics) -> Result<u32> {
        let base = u32::try_from(self.totals.len())?;
        let offset = u32::try_from(self.topics.len())?;
        if self.topics.len() + other.topics.len() > NONE as usize {
            bail!("too many work topic rows");
        }
        self.totals.extend(other.totals);
        self.starts.extend(other.starts.iter().map(|s| s + offset));
        self.topics.extend(other.topics);
        self.counts.extend(other.counts);
        Ok(base)
    }
}

#[derive(Default, Clone, Copy)]
struct PartStats {
    index_works: u64,
    first_year: u16,
    last_year: u16,
    person_works: u64,
    works: u64,
    orphan_slots: u64,
    slots: u64,
    references: u64,
    references_with_primary: u64,
}

struct PartOut {
    kinds: Vec<String>,
    works: Vec<PersonWork>,
    slots: Vec<Slot>,
    topics: Topics,
    stats: PartStats,
}

pub(crate) struct Found {
    pub(crate) topics: Topics,
    pub(crate) slots: Vec<u32>,
    pub(crate) references: u64,
    pub(crate) with_primary: u64,
}

pub(crate) fn work_topics(path: &Path, distinct: &[u64], primary: &Primary) -> Result<Found> {
    let local: HashMap<u64, u32> = distinct
        .iter()
        .enumerate()
        .map(|(k, &w)| (w, k as u32))
        .collect();
    let mut references = 0u64;
    let mut packed: Vec<u64> = Vec::new();
    let mut last = (u64::MAX, None);
    scan(path, &["work_id", "referenced_work_id"], |b| {
        let citing = values::<UInt64Type>(b, "work_id")?;
        let cited = values::<UInt64Type>(b, "referenced_work_id")?;
        for r in 0..b.num_rows() {
            let id = citing.value(r);
            if id != last.0 {
                last = (id, local.get(&id).copied());
            }
            let Some(k) = last.1 else { continue };
            references += 1;
            if let Some(topic) = primary.get(cited.value(r)) {
                packed.push((u64::from(k) << 16) | u64::from(topic));
            }
        }
        Ok(())
    })?;
    packed.sort_unstable();
    let mut topics = Topics::default();
    let mut slots = vec![NONE; distinct.len()];
    for run in packed.chunk_by(|a, b| a >> 16 == b >> 16) {
        let k = (run[0] >> 16) as usize;
        slots[k] = topics.works.len() as u32;
        topics.works.push(distinct[k]);
        topics.starts.push(topics.topics.len() as u32);
        topics.totals.push(run.len() as u32);
        for same in run.chunk_by(|a, b| a == b) {
            topics.topics.push(same[0] as u16);
            topics.counts.push(same.len() as u32);
        }
    }
    Ok(Found {
        topics,
        slots,
        references,
        with_primary: packed.len() as u64,
    })
}

fn part(
    root: &Path,
    name: &OsString,
    out: &Path,
    people: &People,
    primary: &Primary,
) -> Result<PartOut> {
    let path = |t: &str| root.join(t).join(name);
    let mut stats = PartStats {
        first_year: u16::MAX,
        ..PartStats::default()
    };
    let mut kinds: Vec<String> = Vec::new();
    let mut index: HashMap<u64, (u16, u8)> = HashMap::new();
    scan(&path("index"), &["work_id", "year", "work_type"], |b| {
        let work = values::<UInt64Type>(b, "work_id")?;
        let year = values::<UInt16Type>(b, "year")?;
        let kind = texts(b, "work_type")?;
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
            let y = year.value(r);
            if index.insert(work.value(r), (y, code)).is_some() {
                bail!("work W{} repeats in the index", work.value(r));
            }
            stats.first_year = stats.first_year.min(y);
            stats.last_year = stats.last_year.max(y);
        }
        Ok(())
    })?;
    stats.index_works = index.len() as u64;

    let mut listed: HashMap<u64, u32> = HashMap::new();
    let mut hits: Vec<(u32, u64, u16, u8)> = Vec::new();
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
                    && let Some(person) = people.get(author.value(r))
                {
                    hits.push((person, w, rank.value(r), position.value(r)));
                }
            }
            Ok(())
        },
    )?;
    hits.sort_unstable();
    hits.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

    let mut slots: Vec<Slot> = Vec::new();
    scan(
        &path("works"),
        &["work_id", "author_id", "institution_id"],
        |b| {
            let work = values::<UInt64Type>(b, "work_id")?;
            let author = values::<UInt64Type>(b, "author_id")?;
            let inst = values::<UInt64Type>(b, "institution_id")?;
            for r in 0..b.num_rows() {
                if let Some(person) = people.get(author.value(r)) {
                    slots.push((person, work.value(r), inst.value(r)));
                }
            }
            Ok(())
        },
    )?;
    slots.sort_unstable();
    slots.dedup();
    let before = slots.len();
    slots.retain(|s| {
        hits.binary_search_by(|h| (h.0, h.1).cmp(&(s.0, s.1)))
            .is_ok()
    });
    stats.orphan_slots = (before - slots.len()) as u64;
    stats.slots = slots.len() as u64;

    let mut distinct: Vec<u64> = hits.iter().map(|h| h.1).collect();
    distinct.sort_unstable();
    distinct.dedup();
    stats.works = distinct.len() as u64;
    let found = work_topics(&path("references"), &distinct, primary)?;
    stats.references = found.references;
    stats.references_with_primary = found.with_primary;
    let (topics, topic_slot) = (found.topics, found.slots);
    let local: HashMap<u64, u32> = distinct
        .iter()
        .enumerate()
        .map(|(k, &w)| (w, k as u32))
        .collect();
    write_topics(&out.join("work_topics").join(name), &topics)?;

    let mut works = Vec::with_capacity(hits.len());
    for &(person, work, rank, position) in &hits {
        let Some(&(year, kind)) = index.get(&work) else {
            bail!("work W{work} of the authorships is missing from the index");
        };
        let n = u16::try_from(listed[&work])
            .with_context(|| format!("work W{work} lists too many authors"))?;
        works.push(PersonWork {
            person,
            year,
            work,
            kind,
            n,
            rank,
            position,
            slot: topic_slot[local[&work] as usize],
        });
    }
    stats.person_works = works.len() as u64;
    Ok(PartOut {
        kinds,
        works,
        slots,
        topics,
        stats,
    })
}

pub(crate) fn write_topics(path: &Path, topics: &Topics) -> Result<u64> {
    let mut work = Vec::with_capacity(topics.topics.len());
    let mut total = Vec::with_capacity(topics.topics.len());
    for k in 0..topics.works.len() {
        let (t, list, _) = topics.get(k as u32);
        for _ in list {
            work.push(topics.works[k]);
            total.push(t);
        }
    }
    table::write(
        path,
        vec![
            u64s("work_id", work),
            u16s("topic_id", topics.topics.clone()),
            u32s("count", topics.counts.clone()),
            u32s("total", total),
        ],
    )
}

struct Spill {
    dir: PathBuf,
    per: u32,
    works: Vec<BufWriter<File>>,
    slots: Vec<BufWriter<File>>,
}

impl Spill {
    fn create(dir: &Path, buckets: u32, persons: usize) -> Result<Self> {
        if dir.exists() {
            std::fs::remove_dir_all(dir).with_context(|| format!("clearing {}", dir.display()))?;
        }
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let per = u32::try_from(persons.div_ceil(buckets as usize).max(1))?;
        let open = |kind: &str, b: u32| -> Result<BufWriter<File>> {
            let path = dir.join(format!("{kind}-{b:04}"));
            let file =
                File::create(&path).with_context(|| format!("creating {}", path.display()))?;
            Ok(BufWriter::with_capacity(1 << 16, file))
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            per,
            works: (0..buckets)
                .map(|b| open("works", b))
                .collect::<Result<_>>()?,
            slots: (0..buckets)
                .map(|b| open("slots", b))
                .collect::<Result<_>>()?,
        })
    }

    fn bucket(&self, person: u32) -> usize {
        (person / self.per) as usize
    }

    fn finish(self) -> Result<(PathBuf, u32)> {
        for w in self.works.into_iter().chain(self.slots) {
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        }
        Ok((self.dir, self.per))
    }
}

pub(crate) fn read_all(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[derive(Default, Clone, Copy)]
struct BucketStats {
    person_works: u64,
    person_year_topics: u64,
    person_year_institutions: u64,
    person_years: u64,
    person_first_year: u64,
    persons_with_topics: u64,
    persons_with_institutions: u64,
    slots_without_lookup: u64,
}

struct Shared<'a> {
    spill: &'a Path,
    per: u32,
    out: &'a Path,
    people: &'a People,
    topics: &'a Topics,
    kinds: &'a [String],
    rors: &'a HashMap<u64, Option<String>>,
    first_year: u16,
}

fn bucket(b: u32, s: &Shared) -> Result<BucketStats> {
    let mut stats = BucketStats::default();
    let bytes = read_all(&s.spill.join(format!("works-{b:04}")))?;
    let mut works: Vec<PersonWork> = bytes
        .as_chunks::<WORK_BYTES>()
        .0
        .iter()
        .map(PersonWork::from)
        .collect();
    drop(bytes);
    works.sort_unstable();
    let bytes = read_all(&s.spill.join(format!("slots-{b:04}")))?;
    let mut slots: Vec<Slot> = bytes
        .as_chunks::<SLOT_BYTES>()
        .0
        .iter()
        .map(slot_from)
        .collect();
    drop(bytes);
    slots.sort_unstable();

    let low = (b * s.per) as usize;
    let high = (low + s.per as usize).min(s.people.codes.len());
    let orcids: Vec<String> = s.people.codes[low.min(high)..high]
        .iter()
        .map(|&c| decode(c))
        .collect();
    let orcid = |person: u32| orcids[person as usize - low].as_str();

    let mut pyt: (Vec<u32>, Vec<u16>, Vec<u16>, Vec<f64>) = Default::default();
    let mut pyi: InstRows = Default::default();
    let mut py: Years = Years::default();
    let mut pfy: (Vec<u32>, Vec<u16>, Vec<bool>) = Default::default();

    let mut j = 0usize;
    for person_run in works.chunk_by(|a, c| a.person == c.person) {
        let person = person_run[0].person;
        while j < slots.len() && slots[j].0 < person {
            j += 1;
        }
        let start = j;
        while j < slots.len() && slots[j].0 == person {
            j += 1;
        }
        let own = &slots[start..j];
        let (mut any_topic, mut any_inst) = (false, false);
        pfy.0.push(person);
        pfy.1.push(person_run[0].year);
        pfy.2.push(person_run[0].year == s.first_year);
        for year_run in person_run.chunk_by(|a, c| a.year == c.year) {
            let year = year_run[0].year;
            let mut row = YearRow::default();
            let mut topic_mass: BTreeMap<u16, f64> = BTreeMap::new();
            let mut inst_mass: BTreeMap<u64, (f64, u32)> = BTreeMap::new();
            for w in year_run {
                let share = 1.0 / f64::from(w.n);
                row.works += 1;
                row.share += share;
                if w.n == 1 {
                    row.single += 1;
                } else if w.position == 0 {
                    row.first += 1;
                } else if w.position == 2 {
                    row.last += 1;
                }
                if w.slot != NONE {
                    row.topic_works += 1;
                    row.topic_share += share;
                    s.topics.spread(w.slot, share, &mut topic_mass);
                }
                let lo = own.partition_point(|x| x.1 < w.work);
                let hi = own.partition_point(|x| x.1 <= w.work);
                if hi > lo {
                    row.inst_works += 1;
                    row.inst_share += share;
                    let split = share / (hi - lo) as f64;
                    for x in &own[lo..hi] {
                        let e = inst_mass.entry(x.2).or_default();
                        e.0 += split;
                        e.1 += 1;
                    }
                }
            }
            let topic_sum: f64 = topic_mass.values().sum();
            for (t, m) in &topic_mass {
                pyt.0.push(person);
                pyt.1.push(year);
                pyt.2.push(*t);
                pyt.3.push(m / topic_sum);
            }
            let inst_sum: f64 = inst_mass.values().map(|v| v.0).sum();
            for (i, (m, n)) in &inst_mass {
                let ror = match s.rors.get(i) {
                    Some(r) => r.as_deref(),
                    None => {
                        stats.slots_without_lookup += 1;
                        None
                    }
                };
                pyi.0.push(person);
                pyi.1.push(year);
                pyi.2.push(*i);
                pyi.3.push(ror);
                pyi.4.push(m / inst_sum);
                pyi.5.push(*n);
            }
            any_topic |= !topic_mass.is_empty();
            any_inst |= !inst_mass.is_empty();
            py.push(person, year, &row);
        }
        stats.persons_with_topics += u64::from(any_topic);
        stats.persons_with_institutions += u64::from(any_inst);
    }

    let file = format!("{b:04}.parquet");
    stats.person_works = table::write(
        &s.out.join("person_works").join(&file),
        vec![
            strs("orcid", works.iter().map(|w| orcid(w.person))),
            u64s("work_id", works.iter().map(|w| w.work).collect()),
            u16s("year", works.iter().map(|w| w.year).collect()),
            strs(
                "work_type",
                works.iter().map(|w| s.kinds[usize::from(w.kind)].as_str()),
            ),
            u16s("n_authors", works.iter().map(|w| w.n).collect()),
            u16s("rank", works.iter().map(|w| w.rank).collect()),
            u8s("position", works.iter().map(|w| w.position).collect()),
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
    stats.person_year_institutions = table::write(
        &s.out.join("person_year_institutions").join(&file),
        vec![
            strs("orcid", pyi.0.iter().map(|&p| orcid(p))),
            u16s("year", pyi.1),
            u64s("institution_id", pyi.2),
            opt_strs("ror", pyi.3),
            f64s("weight", pyi.4),
            u32s("works", pyi.5),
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
            u32s("topic_works", py.topic_works),
            u32s("institution_works", py.inst_works),
            f64s("topic_share_sum", py.topic_share),
            f64s("institution_share_sum", py.inst_share),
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

#[derive(Default)]
struct YearRow {
    works: u32,
    share: f64,
    single: u32,
    first: u32,
    last: u32,
    topic_works: u32,
    inst_works: u32,
    topic_share: f64,
    inst_share: f64,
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
    topic_works: Vec<u32>,
    inst_works: Vec<u32>,
    topic_share: Vec<f64>,
    inst_share: Vec<f64>,
}

impl Years {
    fn push(&mut self, person: u32, year: u16, r: &YearRow) {
        self.person.push(person);
        self.year.push(year);
        self.works.push(r.works);
        self.share.push(r.share);
        self.single.push(r.single);
        self.first.push(r.first);
        self.last.push(r.last);
        self.topic_works.push(r.topic_works);
        self.inst_works.push(r.inst_works);
        self.topic_share.push(r.topic_share);
        self.inst_share.push(r.inst_share);
    }
}

fn institutions(path: &Path) -> Result<HashMap<u64, Option<String>>> {
    let mut out = HashMap::new();
    scan(path, &["id", "ror"], |b| {
        let id = values::<UInt64Type>(b, "id")?;
        let ror = texts(b, "ror")?;
        for r in 0..b.num_rows() {
            let value = text_at(ror, r)
                .filter(|v| !v.is_empty())
                .map(|v| v.strip_prefix(ROR_PREFIX).unwrap_or(v).to_owned());
            out.insert(id.value(r), value);
        }
        Ok(())
    })?;
    Ok(out)
}

#[derive(Serialize)]
struct TableInput {
    table: String,
    files: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Coverage {
    authors_with_orcid: u64,
    malformed_orcids: u64,
    persons: u64,
    persons_with_works: u64,
    persons_with_topics: u64,
    persons_with_institutions: u64,
    works: u64,
    works_with_topics: u64,
    index_works: u64,
    works_with_primary_topic: u64,
    references_of_person_works: u64,
    references_with_primary_topic: u64,
    institution_slots: u64,
    institution_slots_without_authorship: u64,
    institutions_missing_from_lookup: u64,
}

#[derive(Serialize)]
struct Summary {
    snapshot: String,
    inputs: Vec<TableInput>,
    institutions: Input,
    snapshot_years: [u16; 2],
    buckets: u32,
    rows: BTreeMap<String, u64>,
    coverage: Coverage,
    work_types: Vec<String>,
    seconds: f64,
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
    let mut inputs = Vec::new();
    for (t, list) in ALIGNED
        .iter()
        .zip(&lists)
        .chain([(&"authors", &author_parts)])
    {
        let mut bytes = 0;
        for p in list {
            bytes += std::fs::metadata(p)?.len();
        }
        inputs.push(TableInput {
            table: (*t).to_owned(),
            files: list.len() as u64,
            bytes,
        });
    }
    let institutions_path = root.join("institutions.parquet");

    let people = People::load(&author_parts)?;
    log(format_args!(
        "authors with orcid={} persons={} malformed={}",
        people.rows,
        people.codes.len(),
        people.malformed
    ));
    let mut rows = BTreeMap::new();
    let mut pairs: Vec<(u32, u64)> = people.authors.iter().map(|&(a, p)| (p, a)).collect();
    pairs.par_sort_unstable();
    rows.insert(
        "person_authors".to_owned(),
        table::write(
            &out.join("person_authors.parquet"),
            vec![
                strs(
                    "orcid",
                    pairs.iter().map(|p| decode(people.codes[p.0 as usize])),
                ),
                u64s("author_id", pairs.iter().map(|p| p.1).collect()),
            ],
        )?,
    );
    drop(pairs);

    let primary = Primary::load(&lists[4])?;
    log(format_args!("primary topics={}", primary.len()));
    let rors = institutions(&institutions_path)?;

    let mut spill = Spill::create(&out.join(SPILL), options.buckets, people.codes.len())?;
    let mut store = Topics::default();
    let mut kinds: Vec<String> = Vec::new();
    let mut totals = PartStats {
        first_year: u16::MAX,
        ..PartStats::default()
    };
    let step = 2 * rayon::current_num_threads();
    for first in (0..names.len()).step_by(step) {
        let done: Vec<PartOut> = (first..(first + step).min(names.len()))
            .into_par_iter()
            .map(|k| part(root, &names[k], out, &people, &primary))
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
            for w in &p.works {
                let mut w = *w;
                w.kind = remap[usize::from(w.kind)];
                if w.slot != NONE {
                    w.slot += base;
                }
                let b = spill.bucket(w.person);
                spill.works[b].write_all(&w.bytes())?;
            }
            for s in &p.slots {
                let b = spill.bucket(s.0);
                spill.slots[b].write_all(&slot_bytes(s))?;
            }
            let s = p.stats;
            totals.index_works += s.index_works;
            totals.first_year = totals.first_year.min(s.first_year);
            totals.last_year = totals.last_year.max(s.last_year);
            totals.person_works += s.person_works;
            totals.works += s.works;
            totals.orphan_slots += s.orphan_slots;
            totals.slots += s.slots;
            totals.references += s.references;
            totals.references_with_primary += s.references_with_primary;
        }
        log(format_args!(
            "parts {}/{} person_works={} work_topics={}",
            (first + step).min(names.len()),
            names.len(),
            totals.person_works,
            store.topics.len()
        ));
    }
    let primary_count = primary.len() as u64;
    drop(primary);
    store.shrink();
    let (spill_dir, per) = spill.finish()?;
    let shared = Shared {
        spill: &spill_dir,
        per,
        out,
        people: &people,
        topics: &store,
        kinds: &kinds,
        rors: &rors,
        first_year: totals.first_year,
    };
    let stats: Vec<BucketStats> = (0..options.buckets)
        .into_par_iter()
        .map(|b| bucket(b, &shared))
        .collect::<Result<_>>()?;
    std::fs::remove_dir_all(&spill_dir)
        .with_context(|| format!("removing {}", spill_dir.display()))?;
    let sum = |f: fn(&BucketStats) -> u64| stats.iter().map(f).sum::<u64>();
    rows.insert("person_works".to_owned(), sum(|s| s.person_works));
    rows.insert(
        "person_year_topics".to_owned(),
        sum(|s| s.person_year_topics),
    );
    rows.insert(
        "person_year_institutions".to_owned(),
        sum(|s| s.person_year_institutions),
    );
    rows.insert("person_years".to_owned(), sum(|s| s.person_years));
    rows.insert("person_first_year".to_owned(), sum(|s| s.person_first_year));
    rows.insert("work_topics".to_owned(), store.topics.len() as u64);
    log(format_args!("rows {rows:?}"));
    let coverage = Coverage {
        authors_with_orcid: people.rows,
        malformed_orcids: people.malformed,
        persons: people.codes.len() as u64,
        persons_with_works: sum(|s| s.person_first_year),
        persons_with_topics: sum(|s| s.persons_with_topics),
        persons_with_institutions: sum(|s| s.persons_with_institutions),
        works: totals.works,
        works_with_topics: store.totals.len() as u64,
        index_works: totals.index_works,
        works_with_primary_topic: primary_count,
        references_of_person_works: totals.references,
        references_with_primary_topic: totals.references_with_primary,
        institution_slots: totals.slots,
        institution_slots_without_authorship: totals.orphan_slots,
        institutions_missing_from_lookup: sum(|s| s.slots_without_lookup),
    };
    write_json(
        &out.join("summary.json"),
        &Summary {
            snapshot: root.display().to_string(),
            inputs,
            institutions: Input::of(&institutions_path)?,
            snapshot_years: [totals.first_year, totals.last_year],
            buckets: options.buckets,
            rows,
            coverage,
            work_types: kinds,
            seconds: clock.elapsed().as_secs_f64(),
        },
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::table::Column;
    use arrow_array::types::{Float64Type, UInt32Type};
    use arrow_array::{ArrayRef, PrimitiveArray};
    use arrow_schema::{DataType, Field};
    use std::sync::Arc;

    fn nullable_u64(name: &str, v: Vec<Option<u64>>) -> Column {
        (
            Field::new(name, DataType::UInt64, true),
            Arc::new(PrimitiveArray::<UInt64Type>::from(v)) as ArrayRef,
        )
    }

    #[test]
    fn orcid_codes_round_trip_and_sort() {
        let ids = [
            "0000-0002-1825-0097",
            "0000-0001-5109-370X",
            "0009-0007-6299-2008",
        ];
        let mut codes: Vec<u64> = ids.iter().map(|i| encode(i).unwrap_or_default()).collect();
        for (i, c) in ids.iter().zip(&codes) {
            assert_eq!(decode(*c), *i);
        }
        assert_eq!(encode("0000-0001-5109-370x"), encode("0000-0001-5109-370X"));
        assert_eq!(encode("0000-0001-7221-230"), None);
        assert_eq!(encode("0000-0001-7221-23A0"), None);
        codes.sort_unstable();
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        assert_eq!(codes.iter().map(|c| decode(*c)).collect::<Vec<_>>(), sorted);
    }

    #[test]
    fn primary_lookup_matches_pairs() -> Result<()> {
        let primary = Primary::build(vec![
            (5 << 16) | 10001,
            (300 << 16) | 10002,
            (301 << 16) | 10003,
        ])?;
        assert_eq!(primary.get(5), Some(10001));
        assert_eq!(primary.get(300), Some(10002));
        assert_eq!(primary.get(301), Some(10003));
        assert_eq!(primary.get(6), None);
        assert_eq!(primary.get(1 << 20), None);
        assert!(Primary::build(vec![(5 << 16) | 1, (5 << 16) | 2]).is_err());
        Ok(())
    }

    pub(crate) fn snapshot(root: &Path) -> Result<()> {
        let name = "2020-01-01-part_0000.parquet";
        let w = |t: &str| root.join(t).join(name);
        table::write(
            &root.join("authors").join("a.parquet"),
            vec![
                u64s("id", vec![1, 2, 3, 4, 5]),
                opt_strs(
                    "orcid_id",
                    vec![
                        Some("0000-0002-1825-0097"),
                        Some("0000-0002-1825-0097"),
                        Some("0000-0001-5109-370X"),
                        None,
                        Some("0000-0001-7221-230"),
                    ],
                ),
            ],
        )?;
        table::write(
            &w("index"),
            vec![
                u64s("work_id", vec![100, 101, 102, 103, 200, 201, 202]),
                u16s("year", vec![2000, 2000, 1990, 2001, 1995, 1995, 1995]),
                strs(
                    "work_type",
                    [
                        "article", "article", "book", "article", "article", "article", "article",
                    ],
                ),
                opt_strs(
                    "doi",
                    vec![
                        Some("10.1/a"),
                        None,
                        Some("10.1/c"),
                        None,
                        Some("10.1/e"),
                        Some("10.1/f"),
                        Some(""),
                    ],
                ),
            ],
        )?;
        let mut work = vec![100, 100, 101];
        let mut rank: Vec<u16> = vec![0, 1, 0];
        let mut author = vec![Some(1), Some(9), Some(2)];
        let mut position = vec![0u8, 2, 0];
        for r in 0..1023u16 {
            work.push(101);
            rank.push(r + 1);
            author.push(if r == 1021 { Some(3) } else { None });
            position.push(if r == 1022 { 2 } else { 1 });
        }
        work.extend([102, 103, 103, 103]);
        rank.extend([0, 0, 1, 2]);
        author.extend([Some(3), Some(2), Some(1), Some(3)]);
        position.extend([0, 0, 1, 2]);
        table::write(
            &w("authorships"),
            vec![
                u64s("work_id", work),
                u16s("rank", rank),
                nullable_u64("author_id", author),
                u8s("position", position),
            ],
        )?;
        table::write(
            &w("works"),
            vec![
                u64s("work_id", vec![100, 100, 101, 101, 103]),
                u64s("author_id", vec![1, 1, 2, 3, 3]),
                u64s("institution_id", vec![50, 51, 50, 52, 99]),
            ],
        )?;
        table::write(
            &w("references"),
            vec![
                u64s("work_id", vec![100, 100, 100, 100, 101, 102, 201]),
                u64s(
                    "referenced_work_id",
                    vec![200, 201, 202, 999, 200, 999, 200],
                ),
            ],
        )?;
        table::write(
            &w("topics"),
            vec![
                u64s("work_id", vec![200, 200, 201, 202]),
                u8s("rank", vec![0, 1, 0, 0]),
                u16s("topic_id", vec![10001, 10009, 10002, 10001]),
                f64s("score", vec![0.9, 0.1, 1.0, 1.0]),
            ],
        )?;
        table::write(
            &root.join("institutions.parquet"),
            vec![
                u64s("id", vec![50, 51, 52]),
                opt_strs(
                    "ror",
                    vec![
                        Some("https://ror.org/05trd4x28"),
                        None,
                        Some("https://ror.org/03yrrjy16"),
                    ],
                ),
            ],
        )?;
        Ok(())
    }

    pub(crate) fn read(path: &Path, cols: &[&str]) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for file in parts(path)? {
            scan(&file, cols, |b| {
                for r in 0..b.num_rows() {
                    let mut cells = Vec::new();
                    for c in cols {
                        let col = b.column_by_name(c).with_context(|| c.to_string())?;
                        let cell = match col.data_type() {
                            _ if col.is_null(r) => "-".to_owned(),
                            DataType::Utf8 => texts(b, c)?.value(r).to_owned(),
                            DataType::UInt8 => values::<UInt8Type>(b, c)?.value(r).to_string(),
                            DataType::UInt16 => values::<UInt16Type>(b, c)?.value(r).to_string(),
                            DataType::UInt32 => values::<UInt32Type>(b, c)?.value(r).to_string(),
                            DataType::UInt64 => values::<UInt64Type>(b, c)?.value(r).to_string(),
                            DataType::Float64 => {
                                format!("{:.6}", values::<Float64Type>(b, c)?.value(r))
                            }
                            DataType::Boolean => col
                                .as_any()
                                .downcast_ref::<arrow_array::BooleanArray>()
                                .map(|a| a.value(r).to_string())
                                .unwrap_or_default(),
                            other => bail!("unexpected {other}"),
                        };
                        cells.push(cell);
                    }
                    out.push(cells.join("|"));
                }
                Ok(())
            })?;
        }
        Ok(out)
    }

    #[test]
    fn evidence_tables_from_a_tiny_snapshot() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("snap");
        snapshot(&root)?;
        let out = dir.path().join("out");
        run(&Options {
            snapshot: root.clone(),
            out: out.clone(),
            buckets: 2,
        })?;
        let a = "0000-0001-5109-370X";
        let b = "0000-0002-1825-0097";
        assert_eq!(
            read(&out, &["orcid", "author_id"])?,
            [format!("{a}|3"), format!("{b}|1"), format!("{b}|2")]
        );
        assert_eq!(
            read(
                &out.join("person_works"),
                &[
                    "orcid",
                    "work_id",
                    "year",
                    "work_type",
                    "n_authors",
                    "rank",
                    "position"
                ]
            )?,
            [
                format!("{a}|102|1990|book|1|0|0"),
                format!("{a}|101|2000|article|1024|1022|1"),
                format!("{a}|103|2001|article|3|2|2"),
                format!("{b}|100|2000|article|2|0|0"),
                format!("{b}|101|2000|article|1024|0|0"),
                format!("{b}|103|2001|article|3|0|0"),
            ]
        );
        assert_eq!(
            read(
                &out.join("work_topics"),
                &["work_id", "topic_id", "count", "total"]
            )?,
            ["100|10001|2|3", "100|10002|1|3", "101|10001|1|1"]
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
            ]
        );
        let i50 = share_100 / 2.0 + share_101;
        let i51 = share_100 / 2.0;
        assert_eq!(
            read(
                &out.join("person_year_institutions"),
                &["orcid", "year", "institution_id", "ror", "weight", "works"]
            )?,
            [
                format!("{a}|2000|52|03yrrjy16|1.000000|1"),
                format!("{a}|2001|99|-|1.000000|1"),
                format!("{b}|2000|50|05trd4x28|{:.6}|2", i50 / (i50 + i51)),
                format!("{b}|2000|51|-|{:.6}|1", i51 / (i50 + i51)),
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
                    "topic_works",
                    "institution_works"
                ]
            )?,
            [
                format!("{a}|1990|1|1.000000|1|0|0|0|0"),
                format!("{a}|2000|1|{:.6}|0|0|0|1|1", share_101),
                format!("{a}|2001|1|{:.6}|0|0|1|0|1", 1.0 / 3.0),
                format!("{b}|2000|2|{:.6}|0|2|0|2|2", share_100 + share_101),
                format!("{b}|2001|1|{:.6}|0|1|0|0|0", 1.0 / 3.0),
            ]
        );
        assert_eq!(
            read(
                &out.join("person_first_year"),
                &["orcid", "first_year", "censored"]
            )?,
            [format!("{a}|1990|true"), format!("{b}|2000|false")]
        );
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("summary.json"))?)?;
        assert_eq!(summary["coverage"]["malformed_orcids"], 1);
        assert_eq!(summary["coverage"]["persons_with_topics"], 2);
        assert_eq!(summary["coverage"]["works_with_topics"], 2);
        assert_eq!(summary["coverage"]["institutions_missing_from_lookup"], 1);
        assert_eq!(summary["snapshot_years"][0], 1990);
        assert!(!out.join(SPILL).exists());

        let first: Vec<Vec<u8>> = [
            "person_works/0000.parquet",
            "person_year_topics/0001.parquet",
            "work_topics/2020-01-01-part_0000.parquet",
        ]
        .iter()
        .map(|p| std::fs::read(out.join(p)))
        .collect::<std::io::Result<_>>()?;
        run(&Options {
            snapshot: root,
            out: out.clone(),
            buckets: 2,
        })?;
        let second: Vec<Vec<u8>> = [
            "person_works/0000.parquet",
            "person_year_topics/0001.parquet",
            "work_topics/2020-01-01-part_0000.parquet",
        ]
        .iter()
        .map(|p| std::fs::read(out.join(p)))
        .collect::<std::io::Result<_>>()?;
        assert_eq!(first, second);
        Ok(())
    }
}
