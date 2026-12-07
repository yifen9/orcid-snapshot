use crate::evidence::{decode, encode, read_all};
use crate::io::{Log, write_json};
use crate::logit::{Calibration, minimise};
use crate::mention::{SECTIONS, fold, holdout, mix};
use crate::table::{
    Column, Writer, f32s, flags, opt_u16s, opt_u64s, parts, scan, strs, text_at, texts, u8s, u16s,
    u32s, values,
};
use anyhow::{Context, Result, bail};
use arrow_array::types::{Float32Type, Float64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, Float32Array};
use arrow_schema::{DataType, Field};
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const KEEP: usize = 16;
const LABEL_TOPICS: usize = 1024;
const PARTITIONS: usize = 64;
const FOLDS: usize = 4;
const ALL: u8 = 15;
const MODELS: usize = 5;
const LAMBDA: f64 = 1.0 / 65536.0;
const OMIT: f32 = 1.0 / 65536.0;
const KAPPA_LOG2: f64 = 16.0;
const GOLDEN_STEPS: usize = 64;
const ITERATIONS: usize = 1024;
const SLICE: usize = 1 << 12;
const PROBES: usize = 4;
const EXAMPLES: usize = 16;
const SALT_SAMPLE: u64 = 1;
const SALT_HALF: u64 = 2;
const TYPE_SHIFT: u32 = 30;
const ID_MASK: u32 = (1 << TYPE_SHIFT) - 1;
const DEPT: u32 = 0;
const ROLE: u32 = 1 << TYPE_SHIFT;
const ORG: u32 = 2 << TYPE_SHIFT;
const NONE: u32 = u32::MAX;
const NO_PUT: u64 = u64::MAX;
const REC: usize = 11;
const SOURCES: usize = 5;
const DIM: usize = 14;
const SPILL: &str = "part";

pub const E_WORKS: u16 = 1;
pub const E_DEPT: u16 = 2;
pub const E_DEPT_NB: u16 = 4;
pub const E_ROLE: u16 = 8;
pub const E_ROLE_NB: u16 = 16;
pub const E_ORG: u16 = 32;
pub const E_UNDATED: u16 = 64;
pub const E_HIDDEN: u16 = 128;

const SOURCE_FLAGS: [u16; SOURCES] = [E_DEPT, E_DEPT_NB, E_ROLE, E_ROLE_NB, E_ORG];
const TYPE_NAMES: [&str; 3] = ["department", "role", "organisation"];
const PREDICTORS: [&str; 6] = [
    "prior_vs_works",
    "text_vs_works",
    "full_vs_works",
    "text_vs_half_b",
    "works_half_a_vs_half_b",
    "full_half_a_vs_half_b",
];

pub struct Options {
    pub affiliations: PathBuf,
    pub union: PathBuf,
    pub topics: PathBuf,
    pub fields: PathBuf,
    pub embed: PathBuf,
    pub org: PathBuf,
    pub out: PathBuf,
    pub spill: PathBuf,
    pub hide: Option<PathBuf>,
    pub release: u16,
    pub sample_shift: u32,
    pub log: PathBuf,
}

pub fn weight_names() -> Vec<&'static str> {
    vec![
        "department_bias",
        "department_log_labelled",
        "department_neighbours_bias",
        "department_neighbours_log_labelled",
        "department_neighbours_cosine",
        "role_bias",
        "role_log_labelled",
        "role_neighbours_bias",
        "role_neighbours_log_labelled",
        "role_neighbours_cosine",
        "organisation_bias",
        "organisation_log_labelled",
        "organisation_link_mass",
        "prior_bias",
    ]
}

struct Meta {
    index: Vec<u16>,
    ids: Vec<u16>,
    field: Vec<u8>,
    sub: Vec<u16>,
    field_ids: Vec<u64>,
    field_names: Vec<String>,
    field_size: Vec<f64>,
    sub_size: Vec<f64>,
}

impl Meta {
    fn load(topics: &Path, fields: &Path) -> Result<Self> {
        let mut names: Vec<(u64, String)> = Vec::new();
        scan(fields, &["id", "display_name"], |b| {
            let id = values::<UInt64Type>(b, "id")?;
            let name = texts(b, "display_name")?;
            for r in 0..b.num_rows() {
                names.push((id.value(r), text_at(name, r).unwrap_or("").to_owned()));
            }
            Ok(())
        })?;
        names.sort();
        let mut rows: Vec<(u64, u64, u64)> = Vec::new();
        scan(topics, &["id", "subfield_id", "field_id"], |b| {
            let id = values::<UInt64Type>(b, "id")?;
            let sub = values::<UInt64Type>(b, "subfield_id")?;
            let field = values::<UInt64Type>(b, "field_id")?;
            for r in 0..b.num_rows() {
                rows.push((id.value(r), sub.value(r), field.value(r)));
            }
            Ok(())
        })?;
        rows.sort();
        let mut subs: Vec<u64> = rows.iter().map(|r| r.1).collect();
        subs.sort();
        subs.dedup();
        let mut index = vec![u16::MAX; 1 << 16];
        let mut meta = Meta {
            index: Vec::new(),
            ids: Vec::new(),
            field: Vec::new(),
            sub: Vec::new(),
            field_ids: names.iter().map(|n| n.0).collect(),
            field_names: names.iter().map(|n| n.1.clone()).collect(),
            field_size: vec![0.0; names.len()],
            sub_size: vec![0.0; subs.len()],
        };
        for (k, &(id, sub, field)) in rows.iter().enumerate() {
            let Ok(id16) = u16::try_from(id) else {
                bail!("topic id {id} does not fit 16 bits");
            };
            let f = meta
                .field_ids
                .binary_search(&field)
                .map_err(|_| anyhow::anyhow!("topic {id} has unknown field {field}"))?;
            let s = subs.binary_search(&sub).unwrap_or_default();
            index[id16 as usize] = u16::try_from(k)?;
            meta.ids.push(id16);
            meta.field.push(u8::try_from(f)?);
            meta.sub.push(u16::try_from(s)?);
            meta.field_size[f] += 1.0;
            meta.sub_size[s] += 1.0;
        }
        meta.index = index;
        Ok(meta)
    }

    fn topics(&self) -> usize {
        self.ids.len()
    }

    fn fields(&self) -> usize {
        self.field_ids.len()
    }
}

#[derive(Clone, Copy, Default)]
struct M {
    code: u64,
    put: u64,
    dept: u32,
    role: u32,
    org: u32,
    norg: u16,
    start: u16,
    end: u16,
    section: u8,
    undated: bool,
}

impl M {
    fn hash(&self, salt: u64) -> u64 {
        mix(mix(self.code ^ salt) ^ self.put.rotate_left(17) ^ u64::from(self.section))
    }

    fn model(&self) -> usize {
        if holdout(self.code) {
            FOLDS
        } else {
            fold(self.code)
        }
    }

    fn mask(&self) -> u8 {
        if holdout(self.code) {
            ALL
        } else {
            ALL & !(1 << fold(self.code))
        }
    }
}

#[derive(Default)]
struct LoadStats {
    rows: u64,
    odd: u64,
    odd_examples: Vec<String>,
    section_unknown: u64,
    dept_text: u64,
    dept_unmapped: u64,
    dept_examples: Vec<String>,
    role_text: u64,
    role_unmapped: u64,
    role_examples: Vec<String>,
    reversed: u64,
    undated: u64,
}

impl LoadStats {
    fn merge(&mut self, o: LoadStats) {
        self.rows += o.rows;
        self.odd += o.odd;
        self.section_unknown += o.section_unknown;
        self.dept_text += o.dept_text;
        self.dept_unmapped += o.dept_unmapped;
        self.role_text += o.role_text;
        self.role_unmapped += o.role_unmapped;
        self.reversed += o.reversed;
        self.undated += o.undated;
        for (a, b) in [
            (&mut self.odd_examples, o.odd_examples),
            (&mut self.dept_examples, o.dept_examples),
            (&mut self.role_examples, o.role_examples),
        ] {
            a.extend(b);
            a.truncate(EXAMPLES);
        }
    }
}

struct Maps {
    dept: HashMap<String, u32>,
    role: Vec<HashMap<String, u32>>,
}

impl Maps {
    fn load(embed: &Path) -> Result<Self> {
        let mut dept = HashMap::new();
        scan(
            &embed.join("inputs").join("department_map.parquet"),
            &["raw", "department_id"],
            |b| {
                let raw = texts(b, "raw")?;
                let id = values::<UInt32Type>(b, "department_id")?;
                for r in 0..b.num_rows() {
                    dept.insert(raw.value(r).to_owned(), id.value(r));
                }
                Ok(())
            },
        )?;
        let mut role: Vec<HashMap<String, u32>> = vec![HashMap::new(); SECTIONS.len()];
        scan(
            &embed.join("inputs").join("role_title_map.parquet"),
            &["raw", "section", "role_id"],
            |b| {
                let raw = texts(b, "raw")?;
                let section = texts(b, "section")?;
                let id = values::<UInt32Type>(b, "role_id")?;
                for r in 0..b.num_rows() {
                    if let Some(s) = SECTIONS.iter().position(|x| *x == section.value(r)) {
                        role[s].insert(raw.value(r).to_owned(), id.value(r));
                    }
                }
                Ok(())
            },
        )?;
        Ok(Maps { dept, role })
    }

    fn sizes(&self) -> (usize, usize) {
        let d = self.dept.values().max().map_or(0, |&x| x as usize + 1);
        let r = self
            .role
            .iter()
            .flat_map(|m| m.values())
            .max()
            .map_or(0, |&x| x as usize + 1);
        (d, r)
    }
}

fn read_affiliations(path: &Path, maps: &Maps, release: u16) -> Result<(Vec<M>, LoadStats)> {
    let mut out = Vec::new();
    let mut st = LoadStats::default();
    scan(
        path,
        &[
            "orcid",
            "section",
            "put_code",
            "department",
            "role_title",
            "start_year",
            "end_year",
        ],
        |b| {
            let orcid = texts(b, "orcid")?;
            let section = texts(b, "section")?;
            let put = values::<UInt64Type>(b, "put_code")?;
            let dept = texts(b, "department")?;
            let role = texts(b, "role_title")?;
            let sy = values::<UInt16Type>(b, "start_year")?;
            let ey = values::<UInt16Type>(b, "end_year")?;
            for r in 0..b.num_rows() {
                st.rows += 1;
                let raw = orcid.value(r);
                let Some(code) = encode(raw) else {
                    st.odd += 1;
                    if st.odd_examples.len() < EXAMPLES {
                        st.odd_examples.push(raw.to_owned());
                    }
                    continue;
                };
                let Some(s) = SECTIONS.iter().position(|x| *x == section.value(r)) else {
                    st.section_unknown += 1;
                    continue;
                };
                let put = if put.is_valid(r) {
                    put.value(r)
                } else {
                    NO_PUT
                };
                let mut d = NONE;
                if let Some(text) = text_at(dept, r) {
                    st.dept_text += 1;
                    match maps.dept.get(text) {
                        Some(&id) => d = id,
                        None => {
                            st.dept_unmapped += 1;
                            if st.dept_examples.len() < EXAMPLES {
                                st.dept_examples.push(format!("{raw} {put} {text:?}"));
                            }
                        }
                    }
                }
                let mut ro = NONE;
                if let Some(text) = text_at(role, r) {
                    st.role_text += 1;
                    match maps.role[s].get(text) {
                        Some(&id) => ro = id,
                        None => {
                            st.role_unmapped += 1;
                            if st.role_examples.len() < EXAMPLES {
                                st.role_examples.push(format!("{raw} {put} {text:?}"));
                            }
                        }
                    }
                }
                let undated = !sy.is_valid(r);
                let end = if ey.is_valid(r) { ey.value(r) } else { release };
                let (start, end) = if undated {
                    st.undated += 1;
                    (0, u16::MAX)
                } else {
                    let s0 = sy.value(r);
                    if s0 > end {
                        st.reversed += 1;
                    }
                    (s0.min(end), s0.max(end))
                };
                out.push(M {
                    code,
                    put,
                    dept: d,
                    role: ro,
                    org: 0,
                    norg: 0,
                    start,
                    end,
                    section: s as u8,
                    undated,
                });
            }
            Ok(())
        },
    )?;
    Ok((out, st))
}

struct Cands {
    ror: Vec<u32>,
    p: Vec<f32>,
    pi: Vec<f32>,
    names: Vec<String>,
    rows: u64,
    kept: u64,
    without_mention: u64,
}

type CandRow = (u32, u32, f32, f32);

fn load_cands(path: &Path, ms: &mut [M]) -> Result<Cands> {
    let mut names: Vec<String> = Vec::new();
    let mut index: HashMap<String, u32> = HashMap::new();
    let mut rows: Vec<CandRow> = Vec::new();
    let mut total = 0u64;
    let mut without = 0u64;
    scan(
        path,
        &["orcid", "put_code", "table", "ror", "p", "p_internal"],
        |b| {
            let orcid = texts(b, "orcid")?;
            let put = values::<UInt64Type>(b, "put_code")?;
            let table = texts(b, "table")?;
            let ror = texts(b, "ror")?;
            let p = values::<Float32Type>(b, "p")?;
            let pi = values::<Float32Type>(b, "p_internal")?;
            for r in 0..b.num_rows() {
                if table.value(r) != "affiliations" {
                    continue;
                }
                total += 1;
                let (pr, pir) = (p.value(r), pi.value(r));
                if pr < OMIT && pir < OMIT {
                    continue;
                }
                let Some(code) = encode(orcid.value(r)) else {
                    without += 1;
                    continue;
                };
                let put = if put.is_valid(r) {
                    put.value(r)
                } else {
                    NO_PUT
                };
                let k = ms.partition_point(|m| (m.code, m.put) < (code, put));
                if k >= ms.len() || (ms[k].code, ms[k].put) != (code, put) {
                    without += 1;
                    continue;
                }
                let name = ror.value(r);
                let id = match index.get(name) {
                    Some(&id) => id,
                    None => {
                        let id = names.len() as u32;
                        names.push(name.to_owned());
                        index.insert(name.to_owned(), id);
                        id
                    }
                };
                let kept = |x: f32| if x >= OMIT { x } else { 0.0 };
                rows.push((k as u32, id, kept(pr), kept(pir)));
            }
            Ok(())
        },
    )?;
    let mut order: Vec<u32> = (0..names.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| names[a as usize].cmp(&names[b as usize]));
    let mut canonical = vec![0u32; names.len()];
    for (j, &id) in order.iter().enumerate() {
        canonical[id as usize] = j as u32;
    }
    let names: Vec<String> = order
        .iter()
        .map(|&id| std::mem::take(&mut names[id as usize]))
        .collect();
    for r in rows.iter_mut() {
        r.1 = canonical[r.1 as usize];
    }
    rows.par_sort_unstable_by_key(|r| (r.0, r.1));
    let mut c = Cands {
        ror: Vec::with_capacity(rows.len()),
        p: Vec::with_capacity(rows.len()),
        pi: Vec::with_capacity(rows.len()),
        names,
        rows: total,
        kept: rows.len() as u64,
        without_mention: without,
    };
    for (k, r) in rows.iter().enumerate() {
        let m = &mut ms[r.0 as usize];
        if m.norg == 0 {
            m.org = k as u32;
        }
        m.norg += 1;
        c.ror.push(r.1);
        c.p.push(r.2);
        c.pi.push(r.3);
    }
    Ok(c)
}

struct Neighbours {
    start: Vec<u64>,
    id: Vec<u32>,
    cos: Vec<f32>,
}

impl Neighbours {
    fn load(path: &Path, key: &str, other: &str) -> Result<Self> {
        let mut rows: Vec<(u32, u8, u32, f32)> = Vec::new();
        scan(path, &[key, "rank", other, "cosine"], |b| {
            let k = values::<UInt32Type>(b, key)?;
            let rank = values::<UInt8Type>(b, "rank")?;
            let o = values::<UInt32Type>(b, other)?;
            let cos = values::<Float32Type>(b, "cosine")?;
            for r in 0..b.num_rows() {
                if k.is_valid(r) && o.is_valid(r) && cos.is_valid(r) {
                    rows.push((k.value(r), rank.value(r), o.value(r), cos.value(r)));
                }
            }
            Ok(())
        })?;
        rows.par_sort_unstable_by_key(|r| (r.0, r.1, r.2));
        let n = rows.last().map_or(0, |r| r.0 as usize + 1);
        let mut start = vec![0u64; n + 1];
        for r in &rows {
            start[r.0 as usize + 1] += 1;
        }
        let mut run = 0;
        for x in start.iter_mut() {
            run += *x;
            *x = run;
        }
        Ok(Neighbours {
            start,
            id: rows.iter().map(|r| r.2).collect(),
            cos: rows.iter().map(|r| r.3).collect(),
        })
    }

    fn of(&self, id: u32) -> std::ops::Range<usize> {
        let i = id as usize;
        if i + 1 >= self.start.len() {
            return 0..0;
        }
        self.start[i] as usize..self.start[i + 1] as usize
    }
}

#[derive(Clone, Copy)]
struct Row {
    code: u64,
    year: u16,
    topic: u16,
    w: f64,
}

#[derive(Default)]
struct Works {
    rows: Vec<Row>,
    years: Vec<(u64, u16, u32)>,
    unknown_topics: u64,
    unencodable: u64,
    hidden: u64,
}

fn load_works(union: &Path, name: &OsString, meta: &Meta, hide: &HashSet<u64>) -> Result<Works> {
    let mut w = Works::default();
    let topics = union.join("person_year_topics").join(name);
    if topics.exists() {
        scan(&topics, &["orcid", "year", "topic_id", "weight"], |b| {
            let orcid = texts(b, "orcid")?;
            let year = values::<UInt16Type>(b, "year")?;
            let topic = values::<UInt16Type>(b, "topic_id")?;
            let weight = values::<Float64Type>(b, "weight")?;
            for r in 0..b.num_rows() {
                let Some(code) = encode(orcid.value(r)) else {
                    w.unencodable += 1;
                    continue;
                };
                if hide.contains(&code) {
                    w.hidden += 1;
                    continue;
                }
                let t = meta.index[topic.value(r) as usize];
                if t == u16::MAX {
                    w.unknown_topics += 1;
                    continue;
                }
                w.rows.push(Row {
                    code,
                    year: year.value(r),
                    topic: t,
                    w: weight.value(r),
                });
            }
            Ok(())
        })?;
    }
    let years = union.join("person_years").join(name);
    if years.exists() {
        scan(&years, &["orcid", "year", "works"], |b| {
            let orcid = texts(b, "orcid")?;
            let year = values::<UInt16Type>(b, "year")?;
            let works = values::<UInt32Type>(b, "works")?;
            for r in 0..b.num_rows() {
                let Some(code) = encode(orcid.value(r)) else {
                    continue;
                };
                if hide.contains(&code) {
                    continue;
                }
                w.years.push((code, year.value(r), works.value(r)));
            }
            Ok(())
        })?;
    }
    w.rows
        .sort_unstable_by_key(|r| (r.code, r.year, r.topic, r.w.to_bits()));
    w.years.sort_unstable();
    Ok(w)
}

#[derive(Default)]
struct Theta {
    topic: Vec<u16>,
    y: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    n: u32,
    na: u32,
    nb: u32,
    works: u32,
}

struct ThetaScratch {
    y: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    on: Vec<bool>,
    touched: Vec<u16>,
}

fn half(code: u64, year: u16) -> bool {
    mix(code ^ (u64::from(year) << 48) ^ SALT_HALF) & 1 == 0
}

impl ThetaScratch {
    fn new(t: usize) -> Self {
        ThetaScratch {
            y: vec![0.0; t],
            a: vec![0.0; t],
            b: vec![0.0; t],
            on: vec![false; t],
            touched: Vec::new(),
        }
    }

    fn theta(&mut self, works: &Works, m: &M, out: &mut Theta) {
        out.topic.clear();
        out.y.clear();
        out.a.clear();
        out.b.clear();
        out.n = 0;
        out.na = 0;
        out.nb = 0;
        out.works = 0;
        let inside = |y: u16| m.undated || (y >= m.start && y <= m.end);
        let lo = works.years.partition_point(|r| r.0 < m.code);
        for r in works.years[lo..].iter().take_while(|r| r.0 == m.code) {
            if inside(r.1) {
                out.works += r.2;
            }
        }
        let lo = works.rows.partition_point(|r| r.code < m.code);
        let mut last = None;
        let mut in_a = false;
        for r in works.rows[lo..].iter().take_while(|r| r.code == m.code) {
            if !inside(r.year) {
                continue;
            }
            if last != Some(r.year) {
                last = Some(r.year);
                out.n += 1;
                in_a = half(m.code, r.year);
                if in_a {
                    out.na += 1;
                } else {
                    out.nb += 1;
                }
            }
            let t = r.topic as usize;
            if !self.on[t] {
                self.on[t] = true;
                self.touched.push(r.topic);
            }
            self.y[t] += r.w;
            if in_a {
                self.a[t] += r.w;
            } else {
                self.b[t] += r.w;
            }
        }
        self.touched.sort_unstable();
        let (sy, sa, sb) = self.touched.iter().fold((0.0, 0.0, 0.0), |s, &t| {
            let t = t as usize;
            (s.0 + self.y[t], s.1 + self.a[t], s.2 + self.b[t])
        });
        for &t in &self.touched {
            let i = t as usize;
            out.topic.push(t);
            out.y.push(if sy > 0.0 { self.y[i] / sy } else { 0.0 });
            out.a.push(if sa > 0.0 { self.a[i] / sa } else { 0.0 });
            out.b.push(if sb > 0.0 { self.b[i] / sb } else { 0.0 });
            self.y[i] = 0.0;
            self.a[i] = 0.0;
            self.b[i] = 0.0;
            self.on[i] = false;
        }
        self.touched.clear();
    }
}

#[derive(Default)]
struct Samples {
    mention: Vec<u32>,
    na: Vec<u32>,
    nb: Vec<u32>,
    start: Vec<u64>,
    topic: Vec<u16>,
    y: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Samples {
    fn new() -> Self {
        Samples {
            start: vec![0],
            ..Samples::default()
        }
    }

    fn push(&mut self, mention: usize, th: &Theta) {
        self.mention.push(mention as u32);
        self.na.push(th.na);
        self.nb.push(th.nb);
        self.topic.extend(&th.topic);
        self.y.extend(th.y.iter().map(|&x| x as f32));
        self.a.extend(th.a.iter().map(|&x| x as f32));
        self.b.extend(th.b.iter().map(|&x| x as f32));
        self.start.push(self.topic.len() as u64);
    }

    fn append(&mut self, o: Samples) {
        let base = self.topic.len() as u64;
        self.mention.extend(o.mention);
        self.na.extend(o.na);
        self.nb.extend(o.nb);
        self.topic.extend(o.topic);
        self.y.extend(o.y);
        self.a.extend(o.a);
        self.b.extend(o.b);
        self.start.extend(o.start[1..].iter().map(|x| x + base));
    }

    fn len(&self) -> usize {
        self.mention.len()
    }
}

struct Chunk {
    name: Option<OsString>,
    lo: usize,
    hi: usize,
}

fn chunks(union: &Path, ms: &[M]) -> Result<Vec<Chunk>> {
    let mut ends: Vec<(u64, OsString)> = Vec::new();
    for file in parts(&union.join("person_first_year"))? {
        let mut max = None;
        scan(&file, &["orcid"], |b| {
            let orcid = texts(b, "orcid")?;
            for r in 0..b.num_rows() {
                if let Some(c) = encode(orcid.value(r)) {
                    max = max.max(Some(c));
                }
            }
            Ok(())
        })?;
        if let (Some(max), Some(name)) = (max, file.file_name()) {
            ends.push((max, name.to_owned()));
        }
    }
    ends.sort();
    let mut out = Vec::new();
    let mut lo = 0;
    for (max, name) in ends {
        let hi = ms.partition_point(|m| m.code <= max);
        out.push(Chunk {
            name: Some(name),
            lo,
            hi,
        });
        lo = hi;
    }
    out.push(Chunk {
        name: None,
        lo,
        hi: ms.len(),
    });
    Ok(out)
}

struct Base<'a> {
    ms: &'a [M],
    cands: &'a Cands,
    meta: &'a Meta,
    union: &'a Path,
    hide: &'a HashSet<u64>,
    sample_mask: u64,
}

impl Base<'_> {
    fn works(&self, c: &Chunk) -> Result<Works> {
        match &c.name {
            Some(name) => load_works(self.union, name, self.meta, self.hide),
            None => Ok(Works::default()),
        }
    }
}

#[derive(Default)]
struct Pass1Stats {
    with_works: u64,
    holdout_with_works: u64,
    records: u64,
    unknown_topics: u64,
    unencodable: u64,
    hidden_rows: u64,
}

struct P1 {
    parts: Vec<Vec<u8>>,
    prior: Vec<f64>,
    labelled: [u64; FOLDS],
    samples: Samples,
    stats: Pass1Stats,
}

fn pass1(base: &Base, c: &Chunk) -> Result<P1> {
    let t = base.meta.topics();
    let works = base.works(c)?;
    let mut scratch = ThetaScratch::new(t);
    let mut th = Theta::default();
    let mut recs: Vec<(u32, u8, u16, f32)> = Vec::new();
    let mut out = P1 {
        parts: vec![Vec::new(); PARTITIONS],
        prior: vec![0.0; FOLDS * t],
        labelled: [0; FOLDS],
        samples: Samples::new(),
        stats: Pass1Stats {
            unknown_topics: works.unknown_topics,
            unencodable: works.unencodable,
            hidden_rows: works.hidden,
            ..Pass1Stats::default()
        },
    };
    for (i, m) in base.ms[c.lo..c.hi].iter().enumerate() {
        scratch.theta(&works, m, &mut th);
        if th.n == 0 {
            continue;
        }
        out.stats.with_works += 1;
        if holdout(m.code) {
            out.stats.holdout_with_works += 1;
            continue;
        }
        let f = fold(m.code);
        out.labelled[f] += 1;
        for (&tp, &y) in th.topic.iter().zip(&th.y) {
            out.prior[f * t + tp as usize] += y;
        }
        if m.hash(SALT_SAMPLE) & base.sample_mask == 0 {
            out.samples.push(c.lo + i, &th);
        }
        let mut emit = |key: u32, w: f64| {
            for (&tp, &y) in th.topic.iter().zip(&th.y) {
                recs.push((key, f as u8, tp, (w * y) as f32));
            }
        };
        if m.dept != NONE {
            emit(DEPT | m.dept, 1.0);
        }
        if m.role != NONE {
            emit(ROLE | m.role, 1.0);
        }
        let o = m.org as usize;
        for k in o..o + m.norg as usize {
            let p = f64::from(base.cands.p[k]);
            if p > 0.0 {
                emit(ORG | base.cands.ror[k], p);
            }
        }
    }
    recs.sort_by_key(|r| (r.0, r.1, r.2));
    let mut i = 0;
    while i < recs.len() {
        let (k, f, tp) = (recs[i].0, recs[i].1, recs[i].2);
        let mut s = 0.0f64;
        while i < recs.len() && (recs[i].0, recs[i].1, recs[i].2) == (k, f, tp) {
            s += f64::from(recs[i].3);
            i += 1;
        }
        let part = &mut out.parts[(mix(u64::from(k)) % PARTITIONS as u64) as usize];
        part.extend_from_slice(&k.to_le_bytes());
        part.push(f);
        part.extend_from_slice(&tp.to_le_bytes());
        part.extend_from_slice(&(s as f32).to_le_bytes());
        out.stats.records += 1;
    }
    Ok(out)
}

#[derive(Default)]
struct Part {
    key: Vec<u32>,
    fold: Vec<u8>,
    n: Vec<f32>,
    kept: Vec<f32>,
    start: Vec<u64>,
    topic: Vec<u16>,
    mass: Vec<f32>,
}

impl Part {
    fn shrink(&mut self) {
        self.key.shrink_to_fit();
        self.fold.shrink_to_fit();
        self.n.shrink_to_fit();
        self.kept.shrink_to_fit();
        self.start.shrink_to_fit();
        self.topic.shrink_to_fit();
        self.mass.shrink_to_fit();
    }
}

struct Labels {
    first: Vec<Vec<u32>>,
    parts: Vec<Part>,
}

const LOCAL_BITS: u32 = 26;

#[derive(Clone)]
struct Probe {
    key: u32,
    total: f64,
    n: [f64; FOLDS],
    fields: Vec<Vec<f64>>,
}

#[derive(Default)]
struct LabelStats {
    records: u64,
    entries: [u64; 3],
    keys: [u64; 3],
    truncated: [u64; 3],
    mass: [f64; 3],
    kept: [f64; 3],
    probes: Vec<Vec<Probe>>,
}

impl Labels {
    fn new(sizes: [usize; 3]) -> Self {
        Labels {
            first: sizes.iter().map(|&n| vec![NONE; n]).collect(),
            parts: Vec::new(),
        }
    }

    fn entries(&self, key: u32) -> Option<(&Part, std::ops::Range<usize>)> {
        let ty = (key >> TYPE_SHIFT) as usize;
        let id = (key & ID_MASK) as usize;
        let &e = self.first.get(ty).and_then(|v| v.get(id))?;
        if e == NONE {
            return None;
        }
        let part = &self.parts[(e >> LOCAL_BITS) as usize];
        let e = (e & ((1 << LOCAL_BITS) - 1)) as usize;
        let mut end = e;
        while end < part.key.len() && part.key[end] == key {
            end += 1;
        }
        Some((part, e..end))
    }

    fn n_of(&self, key: u32, mask: u8) -> f64 {
        let Some((part, range)) = self.entries(key) else {
            return 0.0;
        };
        range
            .filter(|&e| mask & (1 << part.fold[e]) != 0)
            .map(|e| f64::from(part.n[e]))
            .sum()
    }

    fn add(&self, acc: &mut Acc, key: u32, mask: u8, w: f64) -> (f64, f64) {
        let mut n = 0.0;
        let mut kept = 0.0;
        let Some((part, range)) = self.entries(key) else {
            return (0.0, 0.0);
        };
        for e in range {
            if mask & (1 << part.fold[e]) == 0 {
                continue;
            }
            n += f64::from(part.n[e]);
            kept += f64::from(part.kept[e]);
            if w > 0.0 {
                for z in part.start[e] as usize..part.start[e + 1] as usize {
                    acc.put(part.topic[z], w * f64::from(part.mass[z]));
                }
            }
        }
        (n, kept)
    }

    fn stored_topics(&self) -> usize {
        self.parts.iter().map(|p| p.topic.len()).sum()
    }

    fn entry_count(&self) -> usize {
        self.parts.iter().map(|p| p.key.len()).sum()
    }

    fn push_key(
        &mut self,
        key: u32,
        recs: &[(u32, u8, u16, f32)],
        meta: &Meta,
        st: &mut LabelStats,
    ) -> Result<()> {
        let ty = (key >> TYPE_SHIFT) as usize;
        let id = (key & ID_MASK) as usize;
        if self.first[ty].len() <= id {
            self.first[ty].resize(id + 1, NONE);
        }
        let p = self.parts.len() - 1;
        let part = &mut self.parts[p];
        if part.key.len() >= 1 << LOCAL_BITS {
            bail!("label partition {p} exceeds {} entries", 1u64 << LOCAL_BITS);
        }
        self.first[ty][id] = ((p as u32) << LOCAL_BITS) | part.key.len() as u32;
        st.keys[ty] += 1;
        let mut probe = Probe {
            key,
            total: 0.0,
            n: [0.0; FOLDS],
            fields: vec![vec![0.0; meta.fields()]; FOLDS],
        };
        let mut i = 0;
        while i < recs.len() {
            let f = recs[i].1;
            let mut sums: Vec<(u16, f64)> = Vec::new();
            while i < recs.len() && recs[i].1 == f {
                let tp = recs[i].2;
                let mut s = 0.0;
                while i < recs.len() && recs[i].1 == f && recs[i].2 == tp {
                    s += f64::from(recs[i].3);
                    i += 1;
                }
                sums.push((tp, s));
            }
            let n: f64 = sums.iter().map(|x| x.1).sum();
            for &(tp, s) in &sums {
                probe.fields[f as usize][meta.field[tp as usize] as usize] += s;
            }
            probe.n[f as usize] = n;
            probe.total += n;
            if sums.len() > LABEL_TOPICS {
                st.truncated[ty] += 1;
                sums.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                sums.truncate(LABEL_TOPICS);
                sums.sort_by_key(|x| x.0);
            }
            let kept: f64 = sums.iter().map(|x| x.1).sum();
            st.entries[ty] += 1;
            st.mass[ty] += n;
            st.kept[ty] += kept;
            part.key.push(key);
            part.fold.push(f);
            part.n.push(n as f32);
            part.kept.push(kept as f32);
            for (tp, s) in sums {
                part.topic.push(tp);
                part.mass.push(s as f32);
            }
            part.start.push(part.topic.len() as u64);
        }
        let list = &mut st.probes[ty];
        list.push(probe);
        list.sort_by(|a, b| b.total.total_cmp(&a.total).then(a.key.cmp(&b.key)));
        list.truncate(PROBES);
        Ok(())
    }
}

fn finalize(dir: &Path, sizes: [usize; 3], meta: &Meta) -> Result<(Labels, LabelStats)> {
    let mut labels = Labels::new(sizes);
    let mut st = LabelStats {
        probes: vec![Vec::new(); 3],
        ..LabelStats::default()
    };
    for p in 0..PARTITIONS {
        let bytes = read_all(&dir.join(format!("{SPILL}-{p:02}")))?;
        let mut recs: Vec<(u32, u8, u16, f32)> = bytes
            .as_chunks::<REC>()
            .0
            .iter()
            .map(|b| {
                (
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    b[4],
                    u16::from_le_bytes([b[5], b[6]]),
                    f32::from_le_bytes([b[7], b[8], b[9], b[10]]),
                )
            })
            .collect();
        drop(bytes);
        st.records += recs.len() as u64;
        recs.par_sort_by_key(|r| (r.0, r.1, r.2));
        labels.parts.push(Part {
            start: vec![0],
            ..Part::default()
        });
        let mut i = 0;
        while i < recs.len() {
            let key = recs[i].0;
            let mut j = i;
            while j < recs.len() && recs[j].0 == key {
                j += 1;
            }
            labels.push_key(key, &recs[i..j], meta, &mut st)?;
            i = j;
        }
        drop(recs);
        if let Some(part) = labels.parts.last_mut() {
            part.shrink();
        }
    }
    Ok((labels, st))
}

struct Prior {
    p: Vec<f64>,
    field: Vec<f64>,
    sub: Vec<f64>,
    top: Vec<u16>,
}

fn priors(sums: &[f64], counts: &[u64; FOLDS], meta: &Meta) -> Vec<Prior> {
    let t = meta.topics();
    (0..=ALL)
        .map(|mask| {
            let mut p = vec![0.0; t];
            let mut z = 0.0;
            for (f, row) in sums.chunks(t).enumerate() {
                if mask & (1 << f) != 0 {
                    z += counts[f] as f64;
                    for (a, b) in p.iter_mut().zip(row) {
                        *a += b;
                    }
                }
            }
            let total: f64 = p.iter().sum();
            if total > 0.0 && z > 0.0 {
                for x in p.iter_mut() {
                    *x /= total;
                }
            } else {
                p.iter_mut().for_each(|x| *x = 1.0 / t as f64);
            }
            let mut field = vec![0.0; meta.fields()];
            let mut sub = vec![0.0; meta.sub_size.len()];
            for (k, &x) in p.iter().enumerate() {
                field[meta.field[k] as usize] += x;
                sub[meta.sub[k] as usize] += x;
            }
            let mut order: Vec<u16> = (0..t as u16).collect();
            order.sort_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]).then(a.cmp(&b)));
            order.truncate(KEEP);
            Prior {
                p,
                field,
                sub,
                top: order,
            }
        })
        .collect()
}

struct Acc {
    dense: Vec<f64>,
    on: Vec<bool>,
    touched: Vec<u16>,
    n: f64,
    kept: f64,
    count: f64,
    extra: f64,
}

impl Acc {
    fn new(t: usize) -> Self {
        Acc {
            dense: vec![0.0; t],
            on: vec![false; t],
            touched: Vec::new(),
            n: 0.0,
            kept: 0.0,
            count: 0.0,
            extra: 0.0,
        }
    }

    fn clear(&mut self) {
        for &t in &self.touched {
            self.dense[t as usize] = 0.0;
            self.on[t as usize] = false;
        }
        self.touched.clear();
        self.n = 0.0;
        self.kept = 0.0;
        self.count = 0.0;
        self.extra = 0.0;
    }

    fn put(&mut self, t: u16, v: f64) {
        let i = t as usize;
        if !self.on[i] {
            self.on[i] = true;
            self.touched.push(t);
        }
        self.dense[i] += v;
    }

    fn mu(&self, t: usize, prior: &[f64]) -> f64 {
        (self.dense[t] + (self.n - self.kept) * prior[t]) / self.n
    }
}

struct Text<'a> {
    ms: &'a [M],
    cands: &'a Cands,
    labels: &'a Labels,
    dept_nb: &'a Neighbours,
    role_nb: &'a Neighbours,
    priors: &'a [Prior],
    meta: &'a Meta,
}

type Phi = [f64; 8];

impl Text<'_> {
    fn neighbours(&self, nb: &Neighbours, ty: u32, id: u32, mask: u8, acc: &mut Acc) {
        let mut cosn = 0.0;
        for k in nb.of(id) {
            let c = f64::from(nb.cos[k]).max(0.0);
            if c <= 0.0 {
                continue;
            }
            let (n, kept) = self.labels.add(acc, ty | nb.id[k], mask, c);
            acc.n += c * n;
            acc.kept += c * kept;
            cosn += c * c * n;
        }
        acc.count = acc.n;
        acc.extra = if acc.n > 0.0 { cosn / acc.n } else { 0.0 };
    }

    fn gather(&self, m: &M, mask: u8, acc: &mut [Acc]) -> (u8, Phi) {
        for a in acc.iter_mut() {
            a.clear();
        }
        if m.dept != NONE {
            let (n, kept) = self.labels.add(&mut acc[0], DEPT | m.dept, mask, 1.0);
            acc[0].n = n;
            acc[0].kept = kept;
            acc[0].count = n;
            self.neighbours(self.dept_nb, DEPT, m.dept, mask, &mut acc[1]);
        }
        if m.role != NONE {
            let (n, kept) = self.labels.add(&mut acc[2], ROLE | m.role, mask, 1.0);
            acc[2].n = n;
            acc[2].kept = kept;
            acc[2].count = n;
            self.neighbours(self.role_nb, ROLE, m.role, mask, &mut acc[3]);
        }
        let o = m.org as usize..m.org as usize + m.norg as usize;
        let mut z = 0.0;
        let ns: Vec<f64> = o
            .clone()
            .map(|k| self.labels.n_of(ORG | self.cands.ror[k], mask))
            .collect();
        for (k, &n) in o.clone().zip(&ns) {
            let pi = f64::from(self.cands.pi[k]);
            if n > 0.0 && pi > 0.0 {
                z += pi;
            }
        }
        if z > 0.0 {
            let a = &mut acc[4];
            for (k, &n) in o.zip(&ns) {
                let pi = f64::from(self.cands.pi[k]);
                if n > 0.0 && pi > 0.0 {
                    let w = pi / (z * n);
                    let (_, kept) = self.labels.add(a, ORG | self.cands.ror[k], mask, w);
                    a.n += pi / z;
                    a.kept += w * kept;
                    a.count += pi / z * n;
                }
            }
            a.extra = z;
        }
        let mut present = 0u8;
        for (s, a) in acc.iter().enumerate() {
            if a.n > 0.0 {
                present |= 1 << s;
            }
        }
        let l = |a: &Acc| (1.0 + a.count).ln();
        (
            present,
            [
                l(&acc[0]),
                l(&acc[1]),
                acc[1].extra,
                l(&acc[2]),
                l(&acc[3]),
                acc[3].extra,
                l(&acc[4]),
                acc[4].extra,
            ],
        )
    }
}

fn mixture(w: &[f64], present: u8, phi: &Phi) -> [f64; 7] {
    let eta = [
        w[0] + w[1] * phi[0],
        w[2] + w[3] * phi[1] + w[4] * phi[2],
        w[5] + w[6] * phi[3],
        w[7] + w[8] * phi[4] + w[9] * phi[5],
        w[10] + w[11] * phi[6] + w[12] * phi[7],
        w[13],
        0.0,
    ];
    let mut m = f64::NEG_INFINITY;
    for (s, &e) in eta.iter().enumerate() {
        if s >= SOURCES || present & (1 << s) != 0 {
            m = m.max(e);
        }
    }
    let mut pi = [0.0; 7];
    let mut z = 0.0;
    for (s, (p, &e)) in pi.iter_mut().zip(&eta).enumerate() {
        if s >= SOURCES || present & (1 << s) != 0 {
            *p = (e - m).exp();
            z += *p;
        }
    }
    for p in pi.iter_mut() {
        *p /= z;
    }
    pi
}

fn chain(ge: &[f64; 6], phi: &Phi, g: &mut [f64]) {
    g[0] += ge[0];
    g[1] += ge[0] * phi[0];
    g[2] += ge[1];
    g[3] += ge[1] * phi[1];
    g[4] += ge[1] * phi[2];
    g[5] += ge[2];
    g[6] += ge[2] * phi[3];
    g[7] += ge[3];
    g[8] += ge[3] * phi[4];
    g[9] += ge[3] * phi[5];
    g[10] += ge[4];
    g[11] += ge[4] * phi[6];
    g[12] += ge[4] * phi[7];
    g[13] += ge[5];
}

struct SampleRow {
    start: usize,
    end: usize,
    present: u8,
    phi: Phi,
    na: u32,
}

#[derive(Default)]
struct Matrix {
    rows: Vec<SampleRow>,
    ent: Vec<[f32; 9]>,
    uniform: f64,
}

fn text_loss(mx: &Matrix, w: &[f64]) -> (f64, Vec<f64>) {
    let n = mx.rows.len();
    let parts: Vec<(f64, Vec<f64>)> = (0..n.div_ceil(SLICE))
        .into_par_iter()
        .map(|c| {
            let mut g = vec![0.0; DIM];
            let mut loss = 0.0;
            for r in &mx.rows[c * SLICE..((c + 1) * SLICE).min(n)] {
                let pi = mixture(w, r.present, &r.phi);
                let mut big_r = [0.0; 6];
                let mut total = 0.0;
                for e in &mx.ent[r.start..r.end] {
                    let y = f64::from(e[0]);
                    let mut q = pi[6] * mx.uniform;
                    for (p, &mu) in pi.iter().zip(&e[1..7]) {
                        q += p * f64::from(mu);
                    }
                    loss -= y * q.max(f64::MIN_POSITIVE).ln();
                    total += y;
                    for (rr, &mu) in big_r.iter_mut().zip(&e[1..7]) {
                        *rr += y * f64::from(mu) / q;
                    }
                }
                let mut ge = [0.0; 6];
                for ((g, p), rr) in ge.iter_mut().zip(&pi).zip(&big_r) {
                    *g = p * (total - rr);
                }
                chain(&ge, &r.phi, &mut g);
            }
            (loss, g)
        })
        .collect();
    let mut loss = 0.0;
    let mut grad = vec![0.0; DIM];
    for (l, g) in parts {
        loss += l;
        for (a, b) in grad.iter_mut().zip(g) {
            *a += b;
        }
    }
    let scale = 1.0 / n.max(1) as f64;
    let mut total = loss * scale;
    for (g, x) in grad.iter_mut().zip(w) {
        *g = *g * scale + LAMBDA * x;
        total += 0.5 * LAMBDA * x * x;
    }
    (total, grad)
}

fn text_q(mx: &Matrix, w: &[f64]) -> Vec<f64> {
    let mut q = vec![0.0; mx.ent.len()];
    for r in &mx.rows {
        let pi = mixture(w, r.present, &r.phi);
        for (e, qq) in mx.ent[r.start..r.end].iter().zip(&mut q[r.start..r.end]) {
            let mut v = pi[6] * mx.uniform;
            for (p, &mu) in pi.iter().zip(&e[1..7]) {
                v += p * f64::from(mu);
            }
            *qq = v;
        }
    }
    q
}

fn kappa_loss(mx: &Matrix, q: &[f64], kappa: f64) -> (f64, usize) {
    let n = mx.rows.len();
    let parts: Vec<(f64, usize)> = (0..n.div_ceil(SLICE))
        .into_par_iter()
        .map(|c| {
            let mut loss = 0.0;
            let mut count = 0;
            for r in &mx.rows[c * SLICE..((c + 1) * SLICE).min(n)] {
                if r.na == 0 {
                    continue;
                }
                let na = f64::from(r.na);
                let mut any = false;
                for (e, &qq) in mx.ent[r.start..r.end].iter().zip(&q[r.start..r.end]) {
                    let b = f64::from(e[8]);
                    if b > 0.0 {
                        any = true;
                        let a = f64::from(e[7]);
                        let p = (kappa * qq + na * a) / (kappa + na);
                        loss -= b * p.max(f64::MIN_POSITIVE).ln();
                    }
                }
                count += usize::from(any);
            }
            (loss, count)
        })
        .collect();
    let (loss, count) = parts
        .into_iter()
        .fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    (loss / count.max(1) as f64, count)
}

fn fit_kappa(mx: &Matrix, q: &[f64]) -> (f64, f64, usize) {
    let (_, count) = kappa_loss(mx, q, 1.0);
    if count == 0 {
        return (1.0, 0.0, 0);
    }
    let f = |u: f64| kappa_loss(mx, q, u.exp2()).0;
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (-KAPPA_LOG2, KAPPA_LOG2);
    let mut c = b - ratio * (b - a);
    let mut d = a + ratio * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..GOLDEN_STEPS {
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - ratio * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + ratio * (b - a);
            fd = f(d);
        }
    }
    let u = (a + b) / 2.0;
    (u.exp2(), f(u), count)
}

struct Model {
    w: Vec<f64>,
    kappa: f64,
    loss: f64,
    iterations: usize,
    stop: &'static str,
    samples: usize,
    kappa_loss: f64,
    kappa_samples: usize,
}

fn sample_mask(model: usize, code: u64) -> u8 {
    let g = fold(code);
    let own = ALL & !(1 << g);
    if model < FOLDS {
        own & !(1 << model)
    } else {
        own
    }
}

fn build_matrix(text: &Text, samples: &Samples, model: usize) -> Matrix {
    let t = text.meta.topics();
    let chosen: Vec<usize> = (0..samples.len())
        .filter(|&s| model == FOLDS || fold(text.ms[samples.mention[s] as usize].code) != model)
        .collect();
    let parts: Vec<(Vec<SampleRow>, Vec<[f32; 9]>)> = chosen
        .par_chunks(SLICE)
        .map(|slice| {
            let mut acc: Vec<Acc> = (0..SOURCES).map(|_| Acc::new(t)).collect();
            let mut rows = Vec::with_capacity(slice.len());
            let mut ent = Vec::new();
            for &s in slice {
                let m = &text.ms[samples.mention[s] as usize];
                let mask = sample_mask(model, m.code);
                let (present, phi) = text.gather(m, mask, &mut acc);
                let prior = &text.priors[mask as usize].p;
                let start = ent.len();
                for z in samples.start[s] as usize..samples.start[s + 1] as usize {
                    let tp = samples.topic[z] as usize;
                    let mut e = [0.0f32; 9];
                    e[0] = samples.y[z];
                    for (k, a) in acc.iter().enumerate() {
                        if present & (1 << k) != 0 {
                            e[1 + k] = a.mu(tp, prior) as f32;
                        }
                    }
                    e[6] = prior[tp] as f32;
                    e[7] = samples.a[z];
                    e[8] = samples.b[z];
                    ent.push(e);
                }
                rows.push(SampleRow {
                    start,
                    end: ent.len(),
                    present,
                    phi,
                    na: if samples.nb[s] > 0 { samples.na[s] } else { 0 },
                });
            }
            (rows, ent)
        })
        .collect();
    let mut mx = Matrix {
        uniform: 1.0 / t as f64,
        ..Matrix::default()
    };
    for (rows, ent) in parts {
        let base = mx.ent.len();
        mx.ent.extend(ent);
        mx.rows.extend(rows.into_iter().map(|mut r| {
            r.start += base;
            r.end += base;
            r
        }));
    }
    mx
}

fn fit_model(mx: &Matrix) -> Model {
    let (w, loss, iterations, stop) = minimise(DIM, ITERATIONS, |w| text_loss(mx, w));
    let q = text_q(mx, &w);
    let (kappa, kappa_loss, kappa_samples) = fit_kappa(mx, &q);
    Model {
        w,
        kappa,
        loss,
        iterations,
        stop,
        samples: mx.rows.len(),
        kappa_loss,
        kappa_samples,
    }
}

struct Dist {
    sp: Vec<f64>,
    on: Vec<bool>,
    touched: Vec<u16>,
    beta: f64,
    gamma: f64,
}

impl Dist {
    fn new(t: usize) -> Self {
        Dist {
            sp: vec![0.0; t],
            on: vec![false; t],
            touched: Vec::new(),
            beta: 0.0,
            gamma: 0.0,
        }
    }

    fn clear(&mut self) {
        for &t in &self.touched {
            self.sp[t as usize] = 0.0;
            self.on[t as usize] = false;
        }
        self.touched.clear();
        self.beta = 0.0;
        self.gamma = 0.0;
    }

    fn put(&mut self, t: u16, v: f64) {
        let i = t as usize;
        if !self.on[i] {
            self.on[i] = true;
            self.touched.push(t);
        }
        self.sp[i] += v;
    }

    fn value(&self, t: usize, prior: &Prior) -> f64 {
        self.sp[t] + self.beta * prior.p[t] + self.gamma
    }

    fn fields(&self, prior: &Prior, meta: &Meta) -> Vec<f64> {
        let mut f: Vec<f64> = prior
            .field
            .iter()
            .zip(&meta.field_size)
            .map(|(p, s)| self.beta * p + self.gamma * s)
            .collect();
        for &t in &self.touched {
            f[meta.field[t as usize] as usize] += self.sp[t as usize];
        }
        f
    }

    fn subs(&self, prior: &Prior, meta: &Meta) -> Vec<f64> {
        let mut f: Vec<f64> = prior
            .sub
            .iter()
            .zip(&meta.sub_size)
            .map(|(p, s)| self.beta * p + self.gamma * s)
            .collect();
        for &t in &self.touched {
            f[meta.sub[t as usize] as usize] += self.sp[t as usize];
        }
        f
    }

    fn top(&self, prior: &Prior, k: usize) -> Vec<(u16, f64)> {
        let mut c: Vec<u16> = self.touched.clone();
        if self.beta > 0.0 || self.gamma > 0.0 {
            c.extend(&prior.top);
        }
        c.sort_unstable();
        c.dedup();
        let mut v: Vec<(u16, f64)> = c
            .into_iter()
            .map(|t| (t, self.value(t as usize, prior)))
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(k);
        v
    }

    fn blend(&mut self, text: &Dist, kappa: f64, n: f64, topic: &[u16], y: &[f64]) {
        self.clear();
        let r = kappa / (kappa + n);
        self.beta = r * text.beta;
        self.gamma = r * text.gamma;
        for &t in &text.touched {
            self.put(t, r * text.sp[t as usize]);
        }
        for (&t, &v) in topic.iter().zip(y) {
            self.put(t, (1.0 - r) * v);
        }
    }

    fn sparse(&mut self, topic: &[u16], y: &[f64]) {
        self.clear();
        for (&t, &v) in topic.iter().zip(y) {
            self.put(t, v);
        }
    }
}

fn candidate_rows(
    full: &[(u16, f64)],
    internal: &[(u16, f64)],
) -> (Vec<(u16, f64, f64)>, f64, f64) {
    let mut rows: Vec<(u16, f64, f64)> = full.iter().map(|&(t, v)| (t, v, 0.0)).collect();
    for &(t, v) in internal {
        match rows.iter_mut().find(|r| r.0 == t) {
            Some(r) => r.2 = v,
            None => rows.push((t, 0.0, v)),
        }
    }
    rows.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(b.2.total_cmp(&a.2))
            .then(a.0.cmp(&b.0))
    });
    let rest = |v: &[(u16, f64)]| 1.0 - v.iter().map(|x| x.1).sum::<f64>();
    (rows, rest(full), rest(internal))
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (k, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = k;
        }
    }
    best
}

#[derive(Clone, Default)]
struct Score {
    n: u64,
    ce_topic: f64,
    ce_sub: f64,
    ce_field: f64,
    hit_topic: u64,
    hit_sub: u64,
    hit_field: u64,
    cal: Calibration,
}

impl Score {
    fn add(&mut self, d: &Dist, prior: &Prior, meta: &Meta, topic: &[u16], y: &[f64]) {
        self.n += 1;
        let mut yf = vec![0.0; meta.fields()];
        let mut ys = vec![0.0; meta.sub_size.len()];
        let mut best = (0u16, f64::NEG_INFINITY);
        for (&t, &v) in topic.iter().zip(y) {
            yf[meta.field[t as usize] as usize] += v;
            ys[meta.sub[t as usize] as usize] += v;
            if v > best.1 {
                best = (t, v);
            }
            self.ce_topic -= v * d.value(t as usize, prior).max(f64::MIN_POSITIVE).ln();
        }
        let pf = d.fields(prior, meta);
        let ps = d.subs(prior, meta);
        for (a, b) in yf.iter().zip(&pf) {
            if *a > 0.0 {
                self.ce_field -= a * b.max(f64::MIN_POSITIVE).ln();
            }
        }
        for (a, b) in ys.iter().zip(&ps) {
            if *a > 0.0 {
                self.ce_sub -= a * b.max(f64::MIN_POSITIVE).ln();
            }
        }
        let top = d.top(prior, 1);
        self.hit_topic += u64::from(top.first().is_some_and(|x| x.0 == best.0));
        self.hit_sub += u64::from(argmax(&ps) == argmax(&ys));
        let tf = argmax(&yf);
        let pt = argmax(&pf);
        self.hit_field += u64::from(pt == tf);
        self.cal.add(pf[pt], pt == tf, pf[tf], 1.0);
    }

    fn merge(&mut self, o: &Score) {
        self.n += o.n;
        self.ce_topic += o.ce_topic;
        self.ce_sub += o.ce_sub;
        self.ce_field += o.ce_field;
        self.hit_topic += o.hit_topic;
        self.hit_sub += o.hit_sub;
        self.hit_field += o.hit_field;
        self.cal.merge(&o.cal);
    }

    fn json(&self, ce: bool) -> Value {
        let n = self.n.max(1) as f64;
        let mut cal = self.cal.json(true);
        if let Some(o) = cal.as_object_mut() {
            o.remove("log_loss");
            o.remove("accuracy");
            o.remove("n");
            o.remove("weight");
        }
        json!({
            "n": self.n,
            "cross_entropy": if ce {
                json!({
                    "topic": self.ce_topic / n,
                    "subfield": self.ce_sub / n,
                    "field": self.ce_field / n,
                })
            } else {
                json!("undefined: the predictor gives zero probability to topics outside its own works")
            },
            "accuracy": {
                "field": self.hit_field as f64 / n,
                "subfield": self.hit_sub as f64 / n,
                "topic": self.hit_topic as f64 / n,
            },
            "top_field": cal,
        })
    }
}

#[derive(Default)]
struct Out {
    orcid: Vec<String>,
    put: Vec<Option<u64>>,
    section: Vec<&'static str>,
    fold: Vec<u8>,
    holdout: Vec<bool>,
    start: Vec<Option<u16>>,
    end: Vec<Option<u16>>,
    undated: Vec<bool>,
    n_eff: Vec<u16>,
    works: Vec<u32>,
    evidence: Vec<u16>,
    fields: Vec<f32>,
    fields_internal: Vec<f32>,
    c_mention: Vec<u32>,
    c_rank: Vec<u8>,
    c_topic: Vec<Option<u16>>,
    c_p: Vec<f32>,
    c_pi: Vec<f32>,
    scores: Vec<Score>,
    with_works: u64,
    sources: [u64; SOURCES],
}

struct Score2<'a> {
    text: Text<'a>,
    models: &'a [Model],
    base: &'a Base<'a>,
}

fn pass2(s: &Score2, c: &Chunk) -> Result<Out> {
    let meta = s.text.meta;
    let t = meta.topics();
    let works = s.base.works(c)?;
    let mut scratch = ThetaScratch::new(t);
    let mut th = Theta::default();
    let mut acc: Vec<Acc> = (0..SOURCES).map(|_| Acc::new(t)).collect();
    let mut text = Dist::new(t);
    let mut full = Dist::new(t);
    let mut other = Dist::new(t);
    let mut out = Out {
        scores: vec![Score::default(); PREDICTORS.len()],
        ..Out::default()
    };
    for m in &s.base.ms[c.lo..c.hi] {
        let model = &s.models[m.model()];
        let mask = m.mask();
        let prior = &s.text.priors[mask as usize];
        let (present, phi) = s.text.gather(m, mask, &mut acc);
        let pi = mixture(&model.w, present, &phi);
        text.clear();
        text.beta = pi[5];
        text.gamma = pi[6] / t as f64;
        let mut evidence = 0u16;
        for (k, a) in acc.iter().enumerate() {
            if present & (1 << k) == 0 {
                continue;
            }
            evidence |= SOURCE_FLAGS[k];
            out.sources[k] += 1;
            let w = pi[k] / a.n;
            for &tp in &a.touched {
                text.put(tp, w * a.dense[tp as usize]);
            }
            text.beta += pi[k] * (a.n - a.kept) / a.n;
        }
        scratch.theta(&works, m, &mut th);
        let has = th.n > 0;
        if has {
            evidence |= E_WORKS;
            out.with_works += 1;
            full.blend(&text, model.kappa, f64::from(th.n), &th.topic, &th.y);
        }
        if m.undated {
            evidence |= E_UNDATED;
        }
        if s.base.hide.contains(&m.code) {
            evidence |= E_HIDDEN;
        }
        let fi = text.fields(prior, meta);
        let ff = if has {
            full.fields(prior, meta)
        } else {
            fi.clone()
        };
        let ti = text.top(prior, KEEP);
        let tf = if has {
            full.top(prior, KEEP)
        } else {
            ti.clone()
        };
        let (rows, rf, ri) = candidate_rows(&tf, &ti);
        let k = out.orcid.len() as u32;
        for (r, &(tp, vf, vi)) in rows.iter().enumerate() {
            out.c_mention.push(k);
            out.c_rank.push(r as u8 + 1);
            out.c_topic.push(Some(meta.ids[tp as usize]));
            out.c_p.push(vf as f32);
            out.c_pi.push(vi as f32);
        }
        out.c_mention.push(k);
        out.c_rank.push(rows.len() as u8 + 1);
        out.c_topic.push(None);
        out.c_p.push(rf as f32);
        out.c_pi.push(ri as f32);
        out.orcid.push(decode(m.code));
        out.put.push((m.put != NO_PUT).then_some(m.put));
        out.section.push(SECTIONS[m.section as usize]);
        out.fold.push(fold(m.code) as u8);
        out.holdout.push(holdout(m.code));
        out.start.push((!m.undated).then_some(m.start));
        out.end.push((!m.undated).then_some(m.end));
        out.undated.push(m.undated);
        out.n_eff.push(u16::try_from(th.n).unwrap_or(u16::MAX));
        out.works.push(th.works);
        out.evidence.push(evidence);
        out.fields.extend(ff.iter().map(|&x| x as f32));
        out.fields_internal.extend(fi.iter().map(|&x| x as f32));
        if has && holdout(m.code) {
            other.clear();
            other.beta = 1.0;
            out.scores[0].add(&other, prior, meta, &th.topic, &th.y);
            out.scores[1].add(&text, prior, meta, &th.topic, &th.y);
            out.scores[2].add(&full, prior, meta, &th.topic, &th.y);
            if th.na > 0 && th.nb > 0 {
                out.scores[3].add(&text, prior, meta, &th.topic, &th.b);
                other.sparse(&th.topic, &th.a);
                out.scores[4].add(&other, prior, meta, &th.topic, &th.b);
                other.blend(&text, model.kappa, f64::from(th.na), &th.topic, &th.a);
                out.scores[5].add(&other, prior, meta, &th.topic, &th.b);
            }
        }
    }
    Ok(out)
}

fn lists(name: &str, width: usize, values: Vec<f32>) -> Column {
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let array = FixedSizeListArray::new(
        item.clone(),
        width as i32,
        Arc::new(Float32Array::from(values)),
        None,
    );
    (
        Field::new(name, DataType::FixedSizeList(item, width as i32), false),
        Arc::new(array),
    )
}

fn write_out(o: Out, width: usize, mentions: &mut Writer, cands: &mut Writer) -> Result<()> {
    if o.orcid.is_empty() {
        return Ok(());
    }
    let orcid: Vec<&str> = o
        .c_mention
        .iter()
        .map(|&k| o.orcid[k as usize].as_str())
        .collect();
    let put: Vec<Option<u64>> = o.c_mention.iter().map(|&k| o.put[k as usize]).collect();
    let section: Vec<&str> = o.c_mention.iter().map(|&k| o.section[k as usize]).collect();
    cands.push(vec![
        strs("orcid", orcid),
        opt_u64s("put_code", put),
        strs("section", section),
        u8s("rank", o.c_rank),
        opt_u16s("topic_id", o.c_topic),
        f32s("p", o.c_p),
        f32s("p_internal", o.c_pi),
    ])?;
    mentions.push(vec![
        strs("orcid", &o.orcid),
        opt_u64s("put_code", o.put),
        strs("section", o.section),
        u8s("fold", o.fold),
        flags("holdout", o.holdout),
        opt_u16s("window_start", o.start),
        opt_u16s("window_end", o.end),
        flags("undated", o.undated),
        u16s("n_eff", o.n_eff),
        u32s("works", o.works),
        u16s("evidence", o.evidence),
        lists("fields", width, o.fields),
        lists("fields_internal", width, o.fields_internal),
    ])?;
    Ok(())
}

fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

fn read_hide(path: &Option<PathBuf>) -> Result<HashSet<u64>> {
    let mut out = HashSet::new();
    if let Some(p) = path {
        let text =
            std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            match encode(line) {
                Some(c) => {
                    out.insert(c);
                }
                None => bail!("{line} in {} is not an ORCID iD", p.display()),
            }
        }
    }
    Ok(out)
}

fn probe_json(st: &LabelStats, labels: &Labels) -> Value {
    let mut v = serde_json::Map::new();
    for (ty, list) in st.probes.iter().enumerate() {
        let items: Vec<Value> = list
            .iter()
            .map(|p| {
                json!({
                    "id": p.key & ID_MASK,
                    "labelled": p.total,
                    "labelled_by_fold": p.n,
                    "field_mass_by_fold": p.fields,
                    "stored_topics_by_fold": labels.entries(p.key).map(|(part, range)| range.map(|e| json!({
                        "fold": part.fold[e],
                        "topics": part.start[e + 1] - part.start[e],
                        "kept_mass": part.kept[e],
                    })).collect::<Vec<_>>()).unwrap_or_default(),
                })
            })
            .collect();
        v.insert(TYPE_NAMES[ty].to_owned(), Value::Array(items));
    }
    Value::Object(v)
}

pub fn run(options: &Options) -> Result<()> {
    let log = Log::open(&options.log)?;
    let begin = Instant::now();
    let mut timings = serde_json::Map::new();
    let mut lap = Instant::now();
    let mut mark = |name: &str, log: &Log| {
        timings.insert(name.to_owned(), json!(lap.elapsed().as_secs_f64()));
        log.line(&format!(
            "{name} done in {:.1}s",
            lap.elapsed().as_secs_f64()
        ));
        lap = Instant::now();
    };
    let hide = read_hide(&options.hide)?;
    let org_mentions = options.org.join("org_mentions.parquet");
    let org_candidates = options.org.join("org_candidates.parquet");
    let sha_mentions = sha256(&org_mentions)?;
    let sha_candidates = sha256(&org_candidates)?;
    log.line(&format!(
        "org snapshot sha256 mentions {sha_mentions} candidates {sha_candidates}"
    ));
    let meta = Meta::load(&options.topics, &options.fields)?;
    let t = meta.topics();
    let width = meta.fields();
    log.line(&format!("{t} topics in {width} fields"));
    let maps = Maps::load(&options.embed)?;
    let (n_dept, n_role) = maps.sizes();
    let files = parts(&options.affiliations)?;
    let loaded: Vec<(Vec<M>, LoadStats)> = files
        .par_iter()
        .map(|p| read_affiliations(p, &maps, options.release))
        .collect::<Result<_>>()?;
    drop(maps);
    let mut load = LoadStats::default();
    let mut ms: Vec<M> = Vec::new();
    for (m, s) in loaded {
        ms.extend(m);
        load.merge(s);
    }
    ms.par_sort_unstable_by_key(|m| (m.code, m.put, m.section));
    let duplicates = ms
        .windows(2)
        .filter(|w| (w[0].code, w[0].put, w[0].section) == (w[1].code, w[1].put, w[1].section))
        .count();
    log.line(&format!("{} mentions from {} files", ms.len(), files.len()));
    mark("load_affiliations", &log);
    let cands = load_cands(&org_candidates, &mut ms)?;
    log.line(&format!(
        "{} candidate rows kept of {} for affiliations, {} without a mention",
        cands.kept, cands.rows, cands.without_mention
    ));
    mark("load_candidates", &log);
    let chunks = chunks(&options.union, &ms)?;
    let base = Base {
        ms: &ms,
        cands: &cands,
        meta: &meta,
        union: &options.union,
        hide: &hide,
        sample_mask: (1u64 << options.sample_shift) - 1,
    };
    if options.spill.exists() {
        std::fs::remove_dir_all(&options.spill)?;
    }
    std::fs::create_dir_all(&options.spill)?;
    let mut writers: Vec<BufWriter<File>> = (0..PARTITIONS)
        .map(|p| {
            let path = options.spill.join(format!("{SPILL}-{p:02}"));
            Ok(BufWriter::with_capacity(
                1 << 16,
                File::create(&path).with_context(|| format!("creating {}", path.display()))?,
            ))
        })
        .collect::<Result<_>>()?;
    let threads = rayon::current_num_threads().max(1);
    let mut prior_sums = vec![0.0; FOLDS * t];
    let mut labelled = [0u64; FOLDS];
    let mut samples = Samples::new();
    let mut p1 = Pass1Stats::default();
    for (g, group) in chunks.chunks(threads).enumerate() {
        let res: Vec<P1> = group
            .par_iter()
            .map(|c| pass1(&base, c))
            .collect::<Result<_>>()?;
        for r in res {
            for (w, bytes) in writers.iter_mut().zip(&r.parts) {
                w.write_all(bytes)?;
            }
            for (a, b) in prior_sums.iter_mut().zip(&r.prior) {
                *a += b;
            }
            for (a, b) in labelled.iter_mut().zip(r.labelled) {
                *a += b;
            }
            samples.append(r.samples);
            p1.with_works += r.stats.with_works;
            p1.holdout_with_works += r.stats.holdout_with_works;
            p1.records += r.stats.records;
            p1.unknown_topics += r.stats.unknown_topics;
            p1.unencodable += r.stats.unencodable;
            p1.hidden_rows += r.stats.hidden_rows;
        }
        log.line(&format!(
            "labels: {} of {} chunks, {} mentions with works, {} records",
            ((g + 1) * threads).min(chunks.len()),
            chunks.len(),
            p1.with_works,
            p1.records
        ));
    }
    for w in writers {
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    }
    mark("pass_labels", &log);
    let (labels, lst) = finalize(&options.spill, [n_dept, n_role, cands.names.len()], &meta)?;
    std::fs::remove_dir_all(&options.spill)?;
    log.line(&format!(
        "{} label entries, {} stored topics",
        labels.entry_count(),
        labels.stored_topics()
    ));
    mark("finalize_labels", &log);
    let dept_nb = Neighbours::load(
        &options
            .embed
            .join("outputs")
            .join("full")
            .join("department_neighbours.parquet"),
        "department_id",
        "neighbour_department_id",
    )?;
    let role_nb = Neighbours::load(
        &options
            .embed
            .join("outputs")
            .join("full")
            .join("role_neighbours.parquet"),
        "role_id",
        "neighbour_role_id",
    )?;
    mark("load_neighbours", &log);
    let priors = priors(&prior_sums, &labelled, &meta);
    let text = Text {
        ms: &ms,
        cands: &cands,
        labels: &labels,
        dept_nb: &dept_nb,
        role_nb: &role_nb,
        priors: &priors,
        meta: &meta,
    };
    let mut models = Vec::with_capacity(MODELS);
    for model in 0..MODELS {
        let mx = build_matrix(&text, &samples, model);
        let fit = fit_model(&mx);
        log.line(&format!(
            "model {model}: {} samples, loss {:.6}, {} iterations stopped by {}, kappa {:.6} from {} samples",
            fit.samples, fit.loss, fit.iterations, fit.stop, fit.kappa, fit.kappa_samples
        ));
        models.push(fit);
    }
    let fit_samples = samples.len();
    let sample_holdout = samples
        .mention
        .iter()
        .filter(|&&k| holdout(ms[k as usize].code))
        .count();
    drop(samples);
    mark("fit", &log);
    let score = Score2 {
        text,
        models: &models,
        base: &base,
    };
    let mut mentions = Writer::new(&options.out.join("topic_mentions.parquet"));
    let mut cand_out = Writer::new(&options.out.join("topic_candidates.parquet"));
    let mut scores = vec![Score::default(); PREDICTORS.len()];
    let mut with_works = 0u64;
    let mut sources = [0u64; SOURCES];
    let mut rows = 0u64;
    for (g, group) in chunks.chunks(threads).enumerate() {
        let res: Vec<Out> = group
            .par_iter()
            .map(|c| pass2(&score, c))
            .collect::<Result<_>>()?;
        for o in res {
            for (a, b) in scores.iter_mut().zip(&o.scores) {
                a.merge(b);
            }
            with_works += o.with_works;
            for (a, b) in sources.iter_mut().zip(o.sources) {
                *a += b;
            }
            rows += o.c_mention.len() as u64;
            write_out(o, width, &mut mentions, &mut cand_out)?;
        }
        log.line(&format!(
            "scored {} of {} chunks",
            ((g + 1) * threads).min(chunks.len()),
            chunks.len()
        ));
    }
    let n_mentions = mentions.finish()?;
    let n_cands = cand_out.finish()?;
    mark("pass_score", &log);
    let names = weight_names();
    let model_json: Vec<Value> = models
        .iter()
        .enumerate()
        .map(|(k, m)| {
            json!({
                "model": if k < FOLDS { format!("fold {k}") } else { "held-out persons".to_owned() },
                "scores": if k < FOLDS { format!("mentions of persons in fold {k}") } else { "mentions of held-out persons".to_owned() },
                "label_folds": if k < FOLDS { (0..FOLDS).filter(|&f| f != k).collect::<Vec<_>>() } else { (0..FOLDS).collect() },
                "weights": names.iter().zip(&m.w).map(|(n, w)| (n.to_string(), json!(w))).collect::<serde_json::Map<_, _>>(),
                "kappa": m.kappa,
                "text_fit": {"samples": m.samples, "loss": m.loss, "iterations": m.iterations, "stopped_by": m.stop},
                "kappa_fit": {"samples": m.kappa_samples, "loss": m.kappa_loss},
            })
        })
        .collect();
    let metrics: serde_json::Map<String, Value> = PREDICTORS
        .iter()
        .zip(&scores)
        .map(|(n, s)| (n.to_string(), s.json(*n != "works_half_a_vs_half_b")))
        .collect();
    let by_type = |v: &[f64; 3]| -> Value {
        Value::Object(
            TYPE_NAMES
                .iter()
                .zip(v)
                .map(|(n, x)| (n.to_string(), json!(x)))
                .collect(),
        )
    };
    let scheme = json!({
        "unit": "every affiliation mention in the seven sections; window from start to end year, an open end is the release year, a mention without a start year is undated and uses the person's whole record",
        "works": "theta_works is the mean of the person's per-year topic weights from the DOI-linked union over the active years inside the window; n_eff counts those years and works counts the union works in the window",
        "labels": format!("for each canonical department form, role form within its section and organisation, the per-fold sum of theta_works over labelled mentions of non-held-out persons; an organisation label is weighted by the org model's candidate probability p; each label keeps its {LABEL_TOPICS} heaviest topics per fold and the rest of its mass follows the prior"),
        "neighbours": "a form's neighbour source pools the labels of its 16 embedding neighbours, each weighted by its cosine",
        "organisation": "the mention's own organisation evidence is the org model's internal candidate distribution p_internal, so it never depends on the person's OpenAlex works; organisation rows are read in ROR id order and each model's masses below 2^-16 count as 0, so neither the full model's values on the mention's own rows nor the file's row order reach its internal outputs",
        "text": format!("theta_text mixes the department, department neighbour, role, role neighbour and organisation label distributions, the prior and a uniform distribution; mixture weights are a softmax of linear functions of each source's log labelled count and cosine or link mass, fitted by minimising cross-entropy against theta_works with L-BFGS for at most {ITERATIONS} iterations; text_fit.stopped_by names the gradient or improvement tolerance, a failed line search or the cap"),
        "full": "full = (kappa * theta_text + n_eff * theta_works) / (kappa + n_eff); kappa minimises the cross-entropy of one half of a training mention's active years given the other half",
        "internal": "internal = theta_text; it uses only other persons' works, through models, labels and priors that never include the person's fold",
        "folds": "4 folds by splitmix64(orcid code) & 3; held-out persons have (splitmix64(orcid code) >> 8) & 15 == 0 and enter no label, prior, fit or kappa",
        "nesting": "the model scoring fold f is fitted on training mentions of folds g != f with labels and priors from folds other than f and g; the held-out model is fitted on all folds with labels from folds other than the sample's own and scores with all four folds",
        "sample": format!("training mentions with works whose key hash has its low {} bits zero", options.sample_shift),
        "candidates": format!("each model keeps its own {KEEP} most probable topics; topic_candidates holds the union ranked by p then p_internal, a topic outside a model's own {KEEP} has p 0 for that model, then one row with topic_id null carrying each model's own remaining mass, so the internal rows and residual never depend on the person's works"),
        "halves": "split-half metrics assign each active year to half a or b by a hash of (orcid, year)",
    });
    let label_json = json!({
        "spill_records": lst.records,
        "keys": by_type(&lst.keys.map(|x| x as f64)),
        "entries": by_type(&lst.entries.map(|x| x as f64)),
        "truncated_entries": by_type(&lst.truncated.map(|x| x as f64)),
        "kept_mass_share": by_type(&[0, 1, 2].map(|k| lst.kept[k] / lst.mass[k].max(f64::MIN_POSITIVE))),
        "stored_topics": labels.stored_topics(),
        "labelled_mentions_by_fold": labelled,
        "probes": probe_json(&lst, &labels),
    });
    let sources_json: serde_json::Map<String, Value> = [
        "department",
        "department_neighbours",
        "role",
        "role_neighbours",
        "organisation",
    ]
    .iter()
    .zip(sources)
    .map(|(f, n)| (f.to_string(), json!(n)))
    .collect();
    let counts = json!({
        "mentions": ms.len(),
        "mention_rows_written": n_mentions,
        "candidate_rows_written": n_cands,
        "candidate_rows": rows,
        "mentions_with_works": with_works,
        "mentions_with_works_pass_labels": p1.with_works,
        "held_out_mentions_with_works": p1.holdout_with_works,
        "mentions_by_source": sources_json,
        "fit_samples": fit_samples,
        "fit_samples_held_out": sample_holdout,
        "chunks": chunks.len(),
        "hidden_persons": hide.len(),
        "hidden_rows": p1.hidden_rows,
        "org_candidate_rows": cands.rows,
        "org_candidate_rows_kept": cands.kept,
        "rors": cands.names.len(),
        "departments": n_dept,
        "roles": n_role,
    });
    let evidence_bits = json!({
        "works": E_WORKS, "department": E_DEPT, "department_neighbours": E_DEPT_NB,
        "role": E_ROLE, "role_neighbours": E_ROLE_NB, "organisation": E_ORG,
        "undated": E_UNDATED, "hidden": E_HIDDEN,
    });
    let residuals = json!({
        "affiliation_rows": load.rows,
        "orcids_not_encodable": {"n": load.odd, "examples": load.odd_examples},
        "sections_unknown": load.section_unknown,
        "departments_not_in_map": {"n": load.dept_unmapped, "of": load.dept_text, "examples": load.dept_examples},
        "roles_not_in_map": {"n": load.role_unmapped, "of": load.role_text, "examples": load.role_examples},
        "windows_reversed": load.reversed,
        "undated_mentions": load.undated,
        "duplicate_keys": duplicates,
        "candidate_rows_without_mention": cands.without_mention,
        "union_rows_with_unknown_topic": p1.unknown_topics,
        "union_rows_not_encodable": p1.unencodable,
    });
    let inputs = json!({
        "affiliations": options.affiliations,
        "union": options.union,
        "topics": options.topics,
        "fields": options.fields,
        "embed": options.embed,
        "org_mentions": {"path": org_mentions, "sha256": sha_mentions},
        "org_candidates": {"path": org_candidates, "sha256": sha_candidates},
        "hide": options.hide,
    });
    let constants = json!({
        "keep": KEEP, "label_topics": LABEL_TOPICS, "partitions": PARTITIONS, "iterations": ITERATIONS,
        "lambda": LAMBDA, "omit_candidates_below": OMIT, "kappa_log2_range": KAPPA_LOG2,
    });
    let field_list: Vec<Value> = meta
        .field_ids
        .iter()
        .zip(&meta.field_names)
        .map(|(i, n)| json!({"id": i, "name": n}))
        .collect();
    let model = json!({
        "release": options.release,
        "fields": field_list,
        "topics": t,
        "subfields": meta.sub_size.len(),
        "scheme": scheme,
        "weights": names,
        "models": model_json,
        "metrics": {
            "population": "mentions of held-out persons with works in the window",
            "predictors": metrics,
        },
        "labels": label_json,
        "counts": counts,
        "evidence_bits": evidence_bits,
        "residuals": residuals,
        "inputs": inputs,
        "constants": constants,
        "timings": timings,
        "seconds": begin.elapsed().as_secs_f64(),
    });
    write_json(&options.out.join("topic_model.json"), &model)?;
    log.line(&format!(
        "wrote {n_mentions} mentions and {n_cands} candidate rows in {:.1}s",
        begin.elapsed().as_secs_f64()
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{f64s, opt_strs, u64s, write};
    use arrow_array::RecordBatch;

    fn matrix() -> Matrix {
        let mut mx = Matrix {
            uniform: 1.0 / 4.0,
            ..Matrix::default()
        };
        let rows: [(u8, Phi, [[f32; 9]; 2]); 3] = [
            (
                0b11111,
                [0.5, 1.0, 0.25, 2.0, 0.75, 0.5, 1.5, 0.875],
                [
                    [0.75, 0.5, 0.25, 0.75, 0.125, 0.5, 0.25, 0.5, 1.0],
                    [0.25, 0.25, 0.5, 0.125, 0.5, 0.25, 0.25, 0.5, 0.0],
                ],
            ),
            (
                0b00101,
                [1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
                [
                    [0.5, 0.75, 0.0, 0.25, 0.0, 0.0, 0.5, 1.0, 0.5],
                    [0.5, 0.125, 0.0, 0.5, 0.0, 0.0, 0.25, 0.0, 0.5],
                ],
            ),
            (
                0,
                [0.0; 8],
                [
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.125, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0],
                ],
            ),
        ];
        for (present, phi, ent) in rows {
            let start = mx.ent.len();
            mx.ent.extend(ent);
            mx.rows.push(SampleRow {
                start,
                end: mx.ent.len(),
                present,
                phi,
                na: 2,
            });
        }
        mx
    }

    #[test]
    fn the_mixture_gradient_matches_finite_differences() {
        let mx = matrix();
        let w: Vec<f64> = (0..DIM).map(|k| (k as f64 - 6.0) / 8.0).collect();
        let (_, g) = text_loss(&mx, &w);
        for k in 0..DIM {
            let h = 1.0 / 65536.0;
            let mut up = w.clone();
            up[k] += h;
            let mut down = w.clone();
            down[k] -= h;
            let numeric = (text_loss(&mx, &up).0 - text_loss(&mx, &down).0) / (2.0 * h);
            assert!((numeric - g[k]).abs() < 1e-6, "{k}: {numeric} vs {}", g[k]);
        }
    }

    #[test]
    fn the_mixture_weights_sum_to_one_over_present_sources_only() {
        let w: Vec<f64> = (0..DIM).map(|k| k as f64 / 4.0).collect();
        let pi = mixture(&w, 0b00100, &[1.0; 8]);
        assert!((pi.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(pi[0], 0.0);
        assert_eq!(pi[1], 0.0);
        assert!(pi[2] > 0.0 && pi[5] > 0.0 && pi[6] > 0.0);
    }

    #[test]
    fn kappa_grows_when_the_text_predicts_the_other_half_and_shrinks_when_works_do() {
        let mut mx = Matrix {
            uniform: 0.5,
            ..Matrix::default()
        };
        for _ in 0..4 {
            let start = mx.ent.len();
            mx.ent.push([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
            mx.ent.push([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
            mx.rows.push(SampleRow {
                start,
                end: mx.ent.len(),
                present: 0,
                phi: [0.0; 8],
                na: 1,
            });
        }
        let text_right = [
            0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375,
        ];
        let (k_text, _, n) = fit_kappa(&mx, &text_right);
        assert_eq!(n, 4);
        assert!(k_text > 1024.0, "{k_text}");
        for e in mx.ent.iter_mut() {
            e[7] = e[8];
        }
        let (k_works, _, _) = fit_kappa(&mx, &[0.5; 8]);
        assert!(k_works < 1.0 / 1024.0, "{k_works}");
    }

    fn spread(d: &mut Dist, topics: std::ops::Range<u16>, mass: f64, t: usize) {
        d.clear();
        let z: f64 = topics.clone().map(|k| f64::from(k + 1)).sum();
        for k in topics {
            d.put(k, mass * f64::from(k + 1) / z);
        }
        d.beta = (1.0 - mass) / 2.0;
        d.gamma = (1.0 - mass) / 2.0 / t as f64;
    }

    #[test]
    fn each_model_lists_its_own_top_topics_and_the_internal_rows_ignore_full() {
        let t = 64;
        let prior = Prior {
            p: vec![1.0 / t as f64; t],
            field: vec![1.0],
            sub: vec![1.0],
            top: (0..KEEP as u16).collect(),
        };
        let mut internal = Dist::new(t);
        spread(&mut internal, 32..56, 0.5, t);
        let mut seen: Vec<(Vec<(u16, f32)>, f32)> = Vec::new();
        for (topics, mass) in [(8..40, 0.75), (0..20, 0.875)] {
            let mut full = Dist::new(t);
            spread(&mut full, topics, mass, t);
            let (rows, rf, ri) =
                candidate_rows(&full.top(&prior, KEEP), &internal.top(&prior, KEEP));
            assert!(rows.iter().any(|r| r.1 > 0.0 && r.2 == 0.0));
            assert!(rows.iter().any(|r| r.1 == 0.0 && r.2 > 0.0));
            assert!(
                rows.windows(2)
                    .all(|w| w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].2 >= w[1].2))
            );
            for (d, col, rest) in [(&full, 1, rf), (&internal, 2, ri)] {
                let own: Vec<(u16, f64)> = rows
                    .iter()
                    .map(|r| (r.0, if col == 1 { r.1 } else { r.2 }))
                    .filter(|r| r.1 > 0.0)
                    .collect();
                assert_eq!(own.len(), KEEP);
                let outside: f64 = (0..t as u16)
                    .filter(|k| own.iter().all(|r| r.0 != *k))
                    .map(|k| d.value(k as usize, &prior))
                    .sum();
                assert!((rest - outside).abs() < 1e-12, "{rest} {outside}");
                assert!((own.iter().map(|r| r.1).sum::<f64>() + rest - 1.0).abs() < 1e-12);
            }
            let mut mine: Vec<(u16, f32)> = rows
                .iter()
                .filter(|r| r.2 > 0.0)
                .map(|r| (r.0, r.2 as f32))
                .collect();
            mine.sort_by_key(|r| r.0);
            seen.push((mine, ri as f32));
        }
        assert_eq!(seen[0], seen[1]);
    }

    #[test]
    fn the_minimiser_reports_whether_its_tolerance_or_its_cap_stopped_it() {
        let bowl = |w: &[f64]| {
            let f: f64 = w
                .iter()
                .enumerate()
                .map(|(k, x)| (k + 1) as f64 * (x - 1.0).powi(2))
                .sum();
            let g: Vec<f64> = w
                .iter()
                .enumerate()
                .map(|(k, x)| 2.0 * (k + 1) as f64 * (x - 1.0))
                .collect();
            (f, g)
        };
        let (w, _, iterations, stop) = minimise(4, ITERATIONS, bowl);
        assert!(stop == "gradient" || stop == "improvement", "{stop}");
        assert!(iterations < ITERATIONS);
        assert!(w.iter().all(|x| (x - 1.0).abs() < 1.0 / 1024.0));
        let (_, _, iterations, stop) = minimise(4, 1, bowl);
        assert_eq!((iterations, stop), (1, "cap"));
    }

    fn person(k: usize) -> (u64, String) {
        let code = (k as u64 + 1) * 16;
        (code, decode(code))
    }

    struct Fixture {
        persons: Vec<(String, usize, bool)>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Org {
        One,
        Four,
        Reversed,
        HeldOutFull,
    }

    fn org_rows(kind: usize, org: Org, held_out: bool) -> Vec<(&'static str, f32, f32)> {
        let (own, other) = if kind == 0 {
            ("r0", "r1")
        } else {
            ("r1", "r0")
        };
        if org == Org::One {
            return vec![(own, 1.0, 0.75)];
        }
        let mut rows: Vec<(&'static str, f32, f32)> = vec![
            (own, 0.5, 0.6),
            (other, 0.3, 0.3),
            ("r2", 0.15, 0.1),
            ("r3", 0.05, 1.0 / 1_048_576.0),
        ];
        if org == Org::HeldOutFull && held_out {
            for (r, p) in rows.iter_mut().zip([0.05, 0.15, 0.3, 0.0]) {
                r.1 = p;
            }
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        rows
    }

    fn fixture(root: &Path, swap_held_out: bool, org: Org) -> Result<Fixture> {
        let mut held = Vec::new();
        let mut rest = Vec::new();
        for k in 0..65536 {
            let (code, text) = person(k);
            if holdout(code) {
                if held.len() < 8 {
                    held.push(text);
                }
            } else if rest.len() < 120 {
                rest.push(text);
            }
            if held.len() == 8 && rest.len() == 120 {
                break;
            }
        }
        let mut persons: Vec<(String, usize, bool)> = Vec::new();
        for (j, o) in held.iter().enumerate() {
            persons.push((o.clone(), j % 2, true));
        }
        for (j, o) in rest.iter().enumerate() {
            persons.push((o.clone(), j % 2, j < 88));
        }
        persons.sort();
        write(
            &root.join("topics.parquet"),
            vec![
                u64s("id", vec![10001, 10002, 10003, 10004]),
                u64s("subfield_id", vec![1101, 1102, 1203, 1204]),
                u64s("field_id", vec![11, 11, 12, 12]),
            ],
        )?;
        write(
            &root.join("fields.parquet"),
            vec![u64s("id", vec![11, 12]), strs("display_name", ["A", "B"])],
        )?;
        let embed = root.join("embed");
        write(
            &embed.join("inputs").join("department_map.parquet"),
            vec![
                strs("raw", ["Physics", " physics ", "Chemistry"]),
                u32s("department_id", vec![0, 0, 1]),
            ],
        )?;
        write(
            &embed.join("inputs").join("role_title_map.parquet"),
            vec![
                strs("raw", ["Professor", "PhD"]),
                strs("section", ["employment", "education"]),
                u32s("role_id", vec![0, 1]),
            ],
        )?;
        write(
            &embed
                .join("outputs")
                .join("full")
                .join("department_neighbours.parquet"),
            vec![
                u32s("department_id", vec![0, 1]),
                u8s("rank", vec![1, 1]),
                u32s("neighbour_department_id", vec![1, 0]),
                f32s("cosine", vec![0.5, 0.5]),
            ],
        )?;
        write(
            &embed
                .join("outputs")
                .join("full")
                .join("role_neighbours.parquet"),
            vec![
                u32s("role_id", vec![0]),
                u8s("rank", vec![1]),
                u32s("neighbour_role_id", vec![1]),
                f32s("cosine", vec![0.75]),
            ],
        )?;
        let mut a_orcid = Vec::new();
        let mut a_section = Vec::new();
        let mut a_put = Vec::new();
        let mut a_dept = Vec::new();
        let mut a_role = Vec::new();
        let mut a_start = Vec::new();
        let mut a_end = Vec::new();
        let mut c_orcid = Vec::new();
        let mut c_put = Vec::new();
        let mut c_ror = Vec::new();
        let mut c_rank = Vec::new();
        let mut c_p = Vec::new();
        let mut c_pi = Vec::new();
        let mut y_orcid = Vec::new();
        let mut y_year = Vec::new();
        let mut y_topic = Vec::new();
        let mut y_weight = Vec::new();
        let mut w_orcid = Vec::new();
        let mut w_year = Vec::new();
        let mut f_orcid = Vec::new();
        for (j, (o, kind, works)) in persons.iter().enumerate() {
            let put = 1000 + 2 * j as u64;
            a_orcid.push(o.clone());
            a_section.push("employment");
            a_put.push(put);
            a_dept.push(Some(if *kind == 0 {
                if j % 3 == 0 { " physics " } else { "Physics" }
            } else {
                "Chemistry"
            }));
            a_role.push(Some("Professor"));
            a_start.push(Some(2009u16));
            a_end.push(None);
            let held_out = holdout(encode(o).unwrap_or_default());
            for (r, (ror, p, pi)) in org_rows(*kind, org, held_out).into_iter().enumerate() {
                c_orcid.push(o.clone());
                c_put.push(put);
                c_ror.push(ror);
                c_rank.push(r as u8 + 1);
                c_p.push(p);
                c_pi.push(pi);
            }
            a_orcid.push(o.clone());
            a_section.push("education");
            a_put.push(put + 1);
            a_dept.push(None);
            a_role.push(Some("PhD"));
            a_start.push(None);
            a_end.push(Some(2008u16));
            if !works {
                continue;
            }
            let code = encode(o).unwrap_or_default();
            let flip = swap_held_out && holdout(code);
            let base = if (*kind == 0) != flip {
                10001u16
            } else {
                10003
            };
            f_orcid.push(o.clone());
            for year in [2010u16, 2011, 2012] {
                for (t, w) in [(base, 0.75), (base + 1, 0.25)] {
                    y_orcid.push(o.clone());
                    y_year.push(year);
                    y_topic.push(t);
                    y_weight.push(w);
                }
                w_orcid.push(o.clone());
                w_year.push(year);
            }
        }
        let n = a_orcid.len();
        write(
            &root.join("affiliations").join("000-1.parquet"),
            vec![
                strs("orcid", &a_orcid),
                strs("section", a_section),
                u64s("put_code", a_put),
                opt_strs("department", a_dept),
                opt_strs("role_title", a_role),
                opt_u16s("start_year", a_start),
                opt_u16s("end_year", a_end),
            ],
        )?;
        let m = c_orcid.len();
        if org == Org::Reversed {
            c_orcid.reverse();
            c_put.reverse();
            c_ror.reverse();
            c_rank.reverse();
            c_p.reverse();
            c_pi.reverse();
        }
        write(
            &root.join("org").join("org_candidates.parquet"),
            vec![
                strs("orcid", &c_orcid),
                u64s("put_code", c_put),
                strs("table", vec!["affiliations"; m]),
                u8s("rank", c_rank),
                strs("ror", c_ror),
                f32s("p", c_p),
                f32s("p_internal", c_pi),
            ],
        )?;
        write(
            &root.join("org").join("org_mentions.parquet"),
            vec![strs("orcid", &c_orcid)],
        )?;
        let union = root.join("union");
        write(
            &union.join("person_first_year").join("0000.parquet"),
            vec![strs("orcid", &f_orcid)],
        )?;
        let years = y_year.len();
        write(
            &union.join("person_year_topics").join("0000.parquet"),
            vec![
                strs("orcid", &y_orcid),
                u16s("year", y_year),
                u16s("topic_id", y_topic),
                f64s("weight", y_weight),
            ],
        )?;
        write(
            &union.join("person_years").join("0000.parquet"),
            vec![
                strs("orcid", &w_orcid),
                u16s("year", w_year),
                u32s("works", vec![2; w_orcid.len()]),
            ],
        )?;
        assert!(n > 0 && years > 0);
        Ok(Fixture { persons })
    }

    fn options(root: &Path, out: &str, hide: Option<PathBuf>) -> Options {
        Options {
            affiliations: root.join("affiliations"),
            union: root.join("union"),
            topics: root.join("topics.parquet"),
            fields: root.join("fields.parquet"),
            embed: root.join("embed"),
            org: root.join("org"),
            out: root.join(out),
            spill: root.join(out).join(".spill"),
            hide,
            release: 2026,
            sample_shift: 0,
            log: root.join(out).join("log"),
        }
    }

    fn floats(b: &RecordBatch, name: &str, r: usize) -> Result<Vec<f32>> {
        let list = b
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<FixedSizeListArray>())
            .context("not a fixed-size list")?;
        let inner = list.value(r);
        let f = inner
            .as_any()
            .downcast_ref::<Float32Array>()
            .context("not floats")?;
        Ok(f.values().to_vec())
    }

    type Mention = (String, u64, u16, u8, bool, Vec<f32>, Vec<f32>);

    fn mentions(dir: &Path) -> Result<Vec<Mention>> {
        let mut out = Vec::new();
        scan(
            &dir.join("topic_mentions.parquet"),
            &[
                "orcid",
                "put_code",
                "n_eff",
                "fold",
                "holdout",
                "fields",
                "fields_internal",
            ],
            |b| {
                let o = texts(b, "orcid")?;
                let p = values::<UInt64Type>(b, "put_code")?;
                let n = values::<UInt16Type>(b, "n_eff")?;
                let f = values::<UInt8Type>(b, "fold")?;
                let h = b
                    .column_by_name("holdout")
                    .and_then(|c| c.as_any().downcast_ref::<arrow_array::BooleanArray>())
                    .context("holdout")?;
                for r in 0..b.num_rows() {
                    out.push((
                        o.value(r).to_owned(),
                        p.value(r),
                        n.value(r),
                        f.value(r),
                        h.value(r),
                        floats(b, "fields", r)?,
                        floats(b, "fields_internal", r)?,
                    ));
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    type Candidate = (String, u64, u8, Option<u16>, f32, f32);

    fn candidates(dir: &Path) -> Result<Vec<Candidate>> {
        let mut out = Vec::new();
        scan(
            &dir.join("topic_candidates.parquet"),
            &["orcid", "put_code", "rank", "topic_id", "p", "p_internal"],
            |b| {
                let o = texts(b, "orcid")?;
                let p = values::<UInt64Type>(b, "put_code")?;
                let k = values::<UInt8Type>(b, "rank")?;
                let t = values::<UInt16Type>(b, "topic_id")?;
                let pf = values::<Float32Type>(b, "p")?;
                let pi = values::<Float32Type>(b, "p_internal")?;
                for r in 0..b.num_rows() {
                    out.push((
                        o.value(r).to_owned(),
                        p.value(r),
                        k.value(r),
                        t.is_valid(r).then(|| t.value(r)),
                        pf.value(r),
                        pi.value(r),
                    ));
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    #[test]
    fn topic_tables_from_a_tiny_release_sum_to_one_and_keep_the_internal_model_blind() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let fx = fixture(root, false, Org::One)?;
        run(&options(root, "out", None))?;
        let out = root.join("out");
        assert!(!out.join(".spill").exists());
        let ms = mentions(&out)?;
        assert_eq!(ms.len(), 2 * fx.persons.len());
        for m in &ms {
            assert_eq!(m.5.len(), 2);
            assert!((m.5.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!((m.6.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
        let cs = candidates(&out)?;
        let mut sums: HashMap<(String, u64), (f64, f64, usize)> = HashMap::new();
        for c in &cs {
            let e = sums.entry((c.0.clone(), c.1)).or_default();
            e.0 += f64::from(c.4);
            e.1 += f64::from(c.5);
            e.2 += usize::from(c.3.is_none());
        }
        assert_eq!(sums.len(), ms.len());
        for v in sums.values() {
            assert!((v.0 - 1.0).abs() < 1e-5 && (v.1 - 1.0).abs() < 1e-5);
            assert_eq!(v.2, 1);
        }
        let kind: HashMap<&str, usize> = fx.persons.iter().map(|p| (p.0.as_str(), p.1)).collect();
        for m in ms.iter().filter(|m| m.2 == 0 && m.1 % 2 == 0) {
            let k = kind[m.0.as_str()];
            assert!(m.6[k] > m.6[1 - k], "{m:?}");
        }
        let model: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("topic_model.json"))?)?;
        assert_eq!(model["counts"]["fit_samples_held_out"], 0);
        assert_eq!(model["residuals"]["departments_not_in_map"]["n"], 0);
        assert!(model["metrics"]["predictors"]["text_vs_works"]["n"].as_u64() > Some(0));

        let hide: Vec<String> = fx
            .persons
            .iter()
            .filter(|p| p.2 && !holdout(encode(&p.0).unwrap_or_default()))
            .filter(|p| fold(encode(&p.0).unwrap_or_default()) == 0)
            .map(|p| p.0.clone())
            .collect();
        assert!(!hide.is_empty());
        let list = root.join("hide.txt");
        std::fs::write(&list, hide.join("\n"))?;
        run(&options(root, "hidden", Some(list)))?;
        let hidden = root.join("hidden");
        let hs = mentions(&hidden)?;
        let hidden_set: HashSet<&str> = hide.iter().map(String::as_str).collect();
        let mut compared = 0;
        for (a, b) in ms.iter().zip(&hs) {
            assert_eq!((&a.0, a.1), (&b.0, b.1));
            if a.3 == 0 && !a.4 {
                assert_eq!(a.6, b.6, "{a:?}");
                compared += usize::from(hidden_set.contains(a.0.as_str()));
            }
            if hidden_set.contains(a.0.as_str()) {
                assert_eq!(b.2, 0);
            }
        }
        assert!(compared > 0);
        let hc = candidates(&hidden)?;
        let fold0: HashSet<&str> = ms
            .iter()
            .filter(|m| m.3 == 0 && !m.4)
            .map(|m| m.0.as_str())
            .collect();
        let internal = |v: &[Candidate]| -> Vec<(String, u64, Option<u16>, f32)> {
            let mut x: Vec<_> = v
                .iter()
                .filter(|c| fold0.contains(c.0.as_str()) && (c.5 > 0.0 || c.3.is_none()))
                .map(|c| (c.0.clone(), c.1, c.3, c.5))
                .collect();
            x.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
            x
        };
        let (ia, ib) = (internal(&cs), internal(&hc));
        assert!(!ia.is_empty());
        assert_eq!(ia, ib);

        let swapped = tempfile::tempdir()?;
        fixture(swapped.path(), true, Org::One)?;
        run(&options(swapped.path(), "out", None))?;
        let ss = mentions(&swapped.path().join("out"))?;
        for (a, b) in ms.iter().zip(&ss) {
            if !a.4 {
                assert_eq!(a, b);
            }
        }
        let held: Vec<_> = ms.iter().zip(&ss).filter(|(a, _)| a.4 && a.2 > 0).collect();
        assert!(!held.is_empty());
        assert!(held.iter().any(|(a, b)| a.5 != b.5));
        Ok(())
    }
    type Internal = (
        Vec<(String, u64, Vec<f32>)>,
        Vec<(String, u64, Option<u16>, f32)>,
    );

    fn internal_outputs(dir: &Path) -> Result<Internal> {
        let ms: Vec<(String, u64, Vec<f32>)> = mentions(dir)?
            .into_iter()
            .map(|m| (m.0, m.1, m.6))
            .collect();
        let mut cs: Vec<(String, u64, Option<u16>, f32)> = candidates(dir)?
            .into_iter()
            .filter(|c| c.5 > 0.0 || c.3.is_none())
            .map(|c| (c.0, c.1, c.3, c.5))
            .collect();
        cs.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
        Ok((ms, cs))
    }

    #[test]
    fn internal_topic_outputs_are_bit_identical_under_a_permutation_of_organisation_rows_and_a_change_of_the_full_model_values()
    -> Result<()> {
        let mut seen: Vec<Internal> = Vec::new();
        for org in [Org::Four, Org::Reversed, Org::HeldOutFull] {
            let dir = tempfile::tempdir()?;
            let fx = fixture(dir.path(), false, org)?;
            assert!(
                fx.persons
                    .iter()
                    .any(|p| holdout(encode(&p.0).unwrap_or_default()))
            );
            run(&options(dir.path(), "out", None))?;
            seen.push(internal_outputs(&dir.path().join("out"))?);
        }
        assert!(!seen[0].0.is_empty() && !seen[0].1.is_empty());
        assert!(
            seen[0]
                .0
                .iter()
                .all(|m| (m.2.iter().sum::<f32>() - 1.0).abs() < 1e-5)
        );
        for other in &seen[1..] {
            assert_eq!(other.0.len(), seen[0].0.len());
            for (a, b) in seen[0].0.iter().zip(&other.0) {
                assert_eq!(a.0, b.0);
                assert_eq!(a.1, b.1);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                assert_eq!(bits(&a.2), bits(&b.2), "{a:?} {b:?}");
            }
            assert_eq!(other.1.len(), seen[0].1.len());
            for (a, b) in seen[0].1.iter().zip(&other.1) {
                assert_eq!((&a.0, a.1, a.2), (&b.0, b.1, b.2));
                assert_eq!(a.3.to_bits(), b.3.to_bits(), "{a:?} {b:?}");
            }
        }
        Ok(())
    }
}
