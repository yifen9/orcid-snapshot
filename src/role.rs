use crate::evidence::{decode, encode};
use crate::io::{Log, write_json};
use crate::mention::{NO_PUT, NO_YEAR, SECTIONS, fold, holdout, mix};
use crate::table::{
    Column, Writer, f64s, flags, opt_f64s, opt_flags, opt_i32s, opt_strs, opt_u16s, opt_u32s,
    opt_u64s, parts, scan, str_lists, strs, text_at, texts, u8s, u32s, values,
};
use anyhow::{Context, Result, bail};
use arrow_array::types::{Float32Type, Float64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type};
use arrow_array::{Array, BooleanArray, RecordBatch};
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const MEASURES: [&str; 6] = [
    "career_age",
    "first_author_share",
    "last_author_share",
    "output_per_year",
    "active_years",
    "education_gap",
];
pub const M: usize = 6;
pub const AGE: usize = 0;
pub const FIRST: usize = 1;
pub const LAST: usize = 2;
pub const OUTPUT: usize = 3;
pub const ACTIVE: usize = 4;
pub const GAP: usize = 5;
pub const COMMON: usize = 5;
pub const BINS: usize = 8;
pub const D: usize = COMMON * BINS;
pub const FOLDS: usize = 4;
pub const VARIANTS: usize = FOLDS + 1;
pub const ALL: u8 = 15;
pub const HELD: u8 = 4;
pub const NONE: u8 = u8::MAX;
pub const NO_FORM: u32 = u32::MAX;
pub const NEIGHBOURS: usize = 16;
pub const CLUSTERS: usize = 16;
pub const MIN_LABELLED: u32 = 16;
pub const PARTS: usize = 256;
pub const RESCORE: usize = 1024;
const NO_SLOT: u32 = u32::MAX;
const CELL: usize = FOLDS * M * BINS;
const LOW: i32 = -4;
const HIGH: i32 = 12;
const ROUNDS: usize = 16;
const ITERATIONS: usize = 256;
const SEED: u64 = 1;
const CHUNK: usize = 1 << 12;
const BLOCK: usize = 1 << 16;
const BATCH: usize = 1 << 12;
const RELIABILITY: usize = 16;
const EDUCATION: u8 = 1;
const QUALIFICATION: u8 = 2;
const SALT_RESCORE: u64 = 1 << 4;

const SPAN_LABELS: [&str; BINS] = ["<0", "0", "1", "2-3", "4-7", "8-15", "16-31", ">=32"];
const SHARE_LABELS: [&str; BINS] = [
    "[0,1/8)",
    "[1/8,1/4)",
    "[1/4,3/8)",
    "[3/8,1/2)",
    "[1/2,5/8)",
    "[5/8,3/4)",
    "[3/4,7/8)",
    "[7/8,1]",
];
const OUTPUT_LABELS: [&str; BINS] = [
    "0",
    "(0,1/8]",
    "(1/8,1/4]",
    "(1/4,1/2]",
    "(1/2,1]",
    "(1,2]",
    "(2,4]",
    ">4",
];

pub struct Options {
    pub snapshot: PathBuf,
    pub union: PathBuf,
    pub embed: PathBuf,
    pub out: PathBuf,
    pub release: u16,
    pub release_name: String,
    pub log: PathBuf,
    pub clusters: usize,
    pub min_labelled: u32,
    pub parts: usize,
    pub rescore: usize,
}

pub fn labels(m: usize) -> [&'static str; BINS] {
    match m {
        FIRST | LAST => SHARE_LABELS,
        OUTPUT => OUTPUT_LABELS,
        _ => SPAN_LABELS,
    }
}

pub fn span(x: i32) -> u8 {
    match x {
        ..0 => 0,
        0 => 1,
        1 => 2,
        2..4 => 3,
        4..8 => 4,
        8..16 => 5,
        16..32 => 6,
        _ => 7,
    }
}

pub fn share_bin(part: u32, whole: u32) -> u8 {
    ((8 * u64::from(part)) / u64::from(whole.max(1))).min(7) as u8
}

pub fn output_bin(x: f64) -> u8 {
    if x <= 0.0 {
        return 0;
    }
    let mut edge = 1.0 / 8.0;
    let mut b = 1;
    while b < 7 && x > edge {
        edge *= 2.0;
        b += 1;
    }
    b
}

pub fn has_gap(section: u8) -> bool {
    section == EDUCATION || section == QUALIFICATION
}

pub fn applies(section: u8, m: usize) -> bool {
    m != GAP || has_gap(section)
}

pub fn group_of(orcid: u64) -> u8 {
    if holdout(orcid) {
        HELD
    } else {
        fold(orcid) as u8
    }
}

pub fn mask_of(variant: usize) -> u8 {
    if variant >= FOLDS {
        ALL
    } else {
        ALL ^ (1 << variant)
    }
}

pub fn variant_of(group: u8) -> usize {
    usize::from(group.min(HELD))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Year {
    pub year: u16,
    pub share: f64,
    pub multi: u32,
    pub first: u32,
    pub last: u32,
}

pub struct Person<'a> {
    pub first_year: u16,
    pub censored: bool,
    pub years: &'a [Year],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obs {
    pub first_year: u16,
    pub censored: bool,
    pub active: u16,
    pub age: i16,
    pub gap: i16,
    pub multi: u32,
    pub first: u32,
    pub last: u32,
    pub share: f64,
    pub bins: [u8; M],
}

impl Default for Obs {
    fn default() -> Self {
        Self {
            first_year: NO_YEAR,
            censored: false,
            active: 0,
            age: 0,
            gap: 0,
            multi: 0,
            first: 0,
            last: 0,
            share: 0.0,
            bins: [NONE; M],
        }
    }
}

fn small(x: i32) -> i16 {
    x.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

pub fn measure(section: u8, start: u16, end: u16, release: u16, person: &Person) -> Obs {
    let mut o = Obs {
        first_year: person.first_year,
        censored: person.censored,
        ..Obs::default()
    };
    if has_gap(section) && end != NO_YEAR {
        let gap = i32::from(person.first_year) - i32::from(end);
        o.gap = small(gap);
        o.bins[GAP] = span(gap);
    }
    if start == NO_YEAR {
        return o;
    }
    let stop = if end == NO_YEAR { release } else { end };
    let (lo, hi) = (start.min(stop), start.max(stop));
    let from = person.years.partition_point(|y| y.year < lo);
    for y in person.years[from..].iter().take_while(|y| y.year <= hi) {
        o.active = o.active.saturating_add(1);
        o.share += y.share;
        o.multi += y.multi;
        o.first += y.first;
        o.last += y.last;
    }
    if o.active == 0 {
        return o;
    }
    let age = i32::from(lo) - i32::from(person.first_year);
    o.age = small(age);
    o.bins[AGE] = span(age);
    o.bins[OUTPUT] = output_bin(o.share / f64::from(o.active));
    o.bins[ACTIVE] = span(i32::from(o.active));
    if o.multi > 0 {
        o.bins[FIRST] = share_bin(o.first, o.multi);
        o.bins[LAST] = share_bin(o.last, o.multi);
    }
    o
}

pub struct Graph {
    pub titled: usize,
    pub section: Vec<u8>,
    pub text: Vec<String>,
    pub neighbours: Vec<(u32, f32)>,
}

impl Graph {
    pub fn new(titles: Vec<(u8, String)>, neighbours: Vec<(u32, f32)>) -> Self {
        let titled = titles.len();
        let mut section: Vec<u8> = titles.iter().map(|t| t.0).collect();
        section.extend(0..SECTIONS.len() as u8);
        Self {
            titled,
            section,
            text: titles.into_iter().map(|t| t.1).collect(),
            neighbours,
        }
    }

    pub fn untitled(&self, section: u8) -> u32 {
        (self.titled + usize::from(section)) as u32
    }

    pub fn forms(&self) -> usize {
        self.section.len()
    }

    pub fn near(&self, form: u32) -> &[(u32, f32)] {
        let s = form as usize * NEIGHBOURS;
        self.neighbours.get(s..s + NEIGHBOURS).unwrap_or(&[])
    }

    pub fn role_id(&self, form: u32) -> Option<u32> {
        ((form as usize) < self.titled).then_some(form)
    }
}

fn at(fold: usize, m: usize, b: usize) -> usize {
    (fold * M + m) * BINS + b
}

#[derive(Clone, Debug, PartialEq)]
pub struct Counts {
    pub slot: Vec<u32>,
    pub forms: Vec<u32>,
    pub cells: Vec<[u32; CELL]>,
    pub labelled: Vec<u32>,
    pub margin: Vec<[u64; CELL]>,
    pub margs: Vec<[f64; BINS]>,
}

impl Counts {
    pub fn build(forms: &[u32], groups: &[u8], bins: &[[u8; M]], section: &[u8]) -> Self {
        let n = section.len();
        let mut used = vec![false; n];
        let rows = || {
            forms
                .iter()
                .zip(groups)
                .zip(bins)
                .filter(|((_, g), b)| **g < HELD && b.iter().any(|&x| x != NONE))
        };
        for ((&f, _), _) in rows() {
            used[f as usize] = true;
        }
        let mut slot = vec![NO_SLOT; n];
        let mut list = Vec::new();
        for (f, _) in used.iter().enumerate().filter(|(_, u)| **u) {
            slot[f] = list.len() as u32;
            list.push(f as u32);
        }
        let mut cells = vec![[0u32; CELL]; list.len()];
        let mut labelled = vec![0u32; n];
        let mut margin = vec![[0u64; CELL]; SECTIONS.len()];
        for ((&f, &g), b) in rows() {
            let cell = &mut cells[slot[f as usize] as usize];
            let s = usize::from(section[f as usize]);
            if b[ACTIVE] != NONE {
                labelled[f as usize] += 1;
            }
            for (m, &x) in b.iter().enumerate().filter(|(_, x)| **x != NONE) {
                let k = at(usize::from(g), m, usize::from(x));
                cell[k] += 1;
                margin[s][k] += 1;
            }
        }
        let mut margs = Vec::with_capacity(SECTIONS.len() * 16 * M);
        for counts in &margin {
            let as_f64 = counts.map(|x| x as f64);
            for mask in 0..16u8 {
                for m in 0..M {
                    let raw = Self::fold_sum(&as_f64, m, mask);
                    let total: f64 = raw.iter().sum::<f64>() + BINS as f64;
                    margs.push(raw.map(|x| (x + 1.0) / total));
                }
            }
        }
        Self {
            slot,
            forms: list,
            cells,
            labelled,
            margin,
            margs,
        }
    }

    fn fold_sum<T: Copy + Into<f64>>(cell: &[T; CELL], m: usize, mask: u8) -> [f64; BINS] {
        let mut out = [0.0; BINS];
        for fold in (0..FOLDS).filter(|f| mask & (1 << f) != 0) {
            for (b, x) in out.iter_mut().enumerate() {
                *x += cell[at(fold, m, b)].into();
            }
        }
        out
    }

    pub fn sum(&self, form: u32, m: usize, mask: u8) -> Option<[f64; BINS]> {
        let s = *self.slot.get(form as usize)?;
        (s != NO_SLOT).then(|| Self::fold_sum(&self.cells[s as usize], m, mask))
    }

    pub fn marginal(&self, section: u8, m: usize, mask: u8) -> [f64; BINS] {
        self.margs[(usize::from(section) * 16 + usize::from(mask)) * M + m]
    }

    pub fn near(&self, graph: &Graph, form: u32, m: usize, mask: u8) -> ([f64; BINS], f64) {
        let mut g = [0.0; BINS];
        let mut c = 0.0;
        for &(j, cos) in graph.near(form).iter().filter(|x| x.0 != NO_FORM) {
            let Some(h) = self.sum(j, m, mask) else {
                continue;
            };
            let t: f64 = h.iter().sum();
            if t > 0.0 {
                let w = f64::from(cos);
                for (x, y) in g.iter_mut().zip(h) {
                    *x += w * y / t;
                }
                c += w;
            }
        }
        (g, c)
    }
}

pub fn blend(
    n: &[f64; BINS],
    g: &[f64; BINS],
    c: f64,
    marg: &[f64; BINS],
    w: f64,
    v: f64,
) -> [f64; BINS] {
    let total: f64 = n.iter().sum();
    let mut p = [0.0; BINS];
    for (b, x) in p.iter_mut().enumerate() {
        let q = (g[b] + v * marg[b]) / (c + v);
        *x = (n[b] + w * q) / (total + w);
    }
    p
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Param {
    pub w: i32,
    pub v: i32,
    pub ll: f64,
    pub targets: u64,
    pub rounds: usize,
}

pub fn power(e: i32) -> f64 {
    2f64.powi(e)
}

pub struct Model {
    pub counts: Counts,
    pub params: [[Param; M]; VARIANTS],
}

impl Model {
    pub fn predict_all(&self, graph: &Graph, form: u32, variant: usize) -> [[f64; BINS]; M] {
        let mask = mask_of(variant);
        let section = graph.section[form as usize];
        let mut out = [[0.0; BINS]; M];
        for (m, p) in out.iter_mut().enumerate() {
            let n = self.counts.sum(form, m, mask).unwrap_or([0.0; BINS]);
            let (g, c) = self.counts.near(graph, form, m, mask);
            let marg = self.counts.marginal(section, m, mask);
            let param = &self.params[variant][m];
            *p = blend(&n, &g, c, &marg, power(param.w), power(param.v));
        }
        out
    }
}

struct Cell {
    target: [u32; BINS],
    n: [f64; BINS],
    total: f64,
    g: [f64; BINS],
    c: f64,
    marg: usize,
}

fn objective(cells: &[Cell], margs: &[[f64; BINS]], w: f64, v: f64) -> f64 {
    let sums: Vec<f64> = cells
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut s = 0.0;
            for cell in chunk {
                let marg = &margs[cell.marg];
                for (b, &t) in cell.target.iter().enumerate().filter(|(_, t)| **t > 0) {
                    let q = (cell.g[b] + v * marg[b]) / (cell.c + v);
                    let p = (cell.n[b] + w * q) / (cell.total + w);
                    s += f64::from(t) * p.ln();
                }
            }
            s
        })
        .collect();
    sums.iter().sum()
}

fn best(grid: impl Fn(i32) -> f64) -> (i32, f64) {
    let mut top = (LOW, f64::NEG_INFINITY);
    for e in LOW..=HIGH {
        let ll = grid(e);
        if ll > top.1 {
            top = (e, ll);
        }
    }
    top
}

pub fn fit(counts: &Counts, graph: &Graph, m: usize, variant: usize) -> Param {
    let outer = mask_of(variant);
    let sections = SECTIONS.len();
    let margs: Vec<[f64; BINS]> = (0..sections * 16)
        .map(|k| counts.marginal((k / 16) as u8, m, (k % 16) as u8))
        .collect();
    let cells: Vec<Cell> = counts
        .forms
        .par_iter()
        .zip(counts.cells.par_iter())
        .flat_map_iter(|(&f, cell)| {
            (0..FOLDS)
                .filter(move |j| outer & (1 << j) != 0)
                .filter_map(move |j| {
                    let mut target = [0u32; BINS];
                    for (b, t) in target.iter_mut().enumerate() {
                        *t = cell[at(j, m, b)];
                    }
                    if target.iter().all(|&t| t == 0) {
                        return None;
                    }
                    let inner = outer & !(1 << j);
                    let n = Counts::fold_sum(cell, m, inner);
                    let (g, c) = counts.near(graph, f, m, inner);
                    Some(Cell {
                        target,
                        n,
                        total: n.iter().sum(),
                        g,
                        c,
                        marg: usize::from(graph.section[f as usize]) * 16 + usize::from(inner),
                    })
                })
        })
        .collect();
    let targets: u64 = cells
        .iter()
        .map(|c| c.target.iter().map(|&t| u64::from(t)).sum::<u64>())
        .sum();
    if targets == 0 {
        return Param::default();
    }
    let (mut w, mut v) = (0, 0);
    let mut rounds = 0;
    let ll = loop {
        rounds += 1;
        let before = (w, v);
        w = best(|e| objective(&cells, &margs, power(e), power(v))).0;
        let (e, ll) = best(|e| objective(&cells, &margs, power(w), power(e)));
        v = e;
        if (w, v) == before || rounds == ROUNDS {
            break ll;
        }
    };
    Param {
        w,
        v,
        ll: ll / targets as f64,
        targets,
        rounds,
    }
}

pub fn fit_model(counts: Counts, graph: &Graph, variants: &[usize]) -> Model {
    let mut params = [[Param::default(); M]; VARIANTS];
    for &variant in variants {
        for (m, p) in params[variant].iter_mut().enumerate() {
            *p = fit(&counts, graph, m, variant);
        }
    }
    Model { counts, params }
}

fn dist(a: &[f64; D], b: &[f64; D]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn nearest(p: &[f64; D], centroids: &[[f64; D]]) -> u8 {
    let mut top = (0, f64::INFINITY);
    for (k, c) in centroids.iter().enumerate() {
        let d = dist(p, c);
        if d < top.1 {
            top = (k, d);
        }
    }
    top.0 as u8
}

pub struct Clusters {
    pub centroids: Vec<[f64; D]>,
    pub assign: Vec<u8>,
    pub temperature: f64,
    pub iterations: usize,
}

fn uniform(t: u64) -> f64 {
    (mix(SEED.wrapping_add(t)) >> 11) as f64 / (1u64 << 53) as f64
}

pub fn kmeans(points: &[[f64; D]], k: usize) -> Result<Clusters> {
    if points.len() < k || k == 0 || k > usize::from(u8::MAX) {
        bail!("{} points cannot form {k} clusters", points.len());
    }
    let first = (mix(SEED) % points.len() as u64) as usize;
    let mut centroids = vec![points[first]];
    let mut d: Vec<f64> = points.par_iter().map(|p| dist(p, &points[first])).collect();
    for t in 1..k {
        let total: f64 = d.iter().sum();
        let target = uniform(t as u64) * total;
        let mut acc = 0.0;
        let mut pick = points.len() - 1;
        for (i, x) in d.iter().enumerate() {
            acc += x;
            if acc > target {
                pick = i;
                break;
            }
        }
        let c = points[pick];
        centroids.push(c);
        d.par_iter_mut()
            .zip(points.par_iter())
            .for_each(|(x, p)| *x = x.min(dist(p, &c)));
    }
    let mut assign: Vec<u8> = points.par_iter().map(|p| nearest(p, &centroids)).collect();
    let mut iterations = 0;
    while iterations < ITERATIONS {
        iterations += 1;
        let mut sums = vec![[0.0; D]; k];
        let mut sizes = vec![0u64; k];
        for (p, &a) in points.iter().zip(&assign) {
            let s = &mut sums[usize::from(a)];
            for (x, y) in s.iter_mut().zip(p) {
                *x += y;
            }
            sizes[usize::from(a)] += 1;
        }
        for ((c, s), &n) in centroids.iter_mut().zip(&sums).zip(&sizes) {
            if n > 0 {
                *c = s.map(|x| x / n as f64);
            }
        }
        let next: Vec<u8> = points.par_iter().map(|p| nearest(p, &centroids)).collect();
        if next == assign {
            break;
        }
        assign = next;
    }
    let total: f64 = points
        .iter()
        .zip(&assign)
        .map(|(p, &a)| dist(p, &centroids[usize::from(a)]))
        .sum();
    Ok(Clusters {
        centroids,
        assign,
        temperature: total / points.len() as f64,
        iterations,
    })
}

pub fn membership(point: &[f64; D], centroids: &[[f64; D]], temperature: f64) -> Vec<f64> {
    let d: Vec<f64> = centroids.iter().map(|c| dist(point, c)).collect();
    let low = d.iter().copied().fold(f64::INFINITY, f64::min);
    let t = temperature.max(f64::MIN_POSITIVE);
    let e: Vec<f64> = d.iter().map(|x| (-(x - low) / t).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

pub fn profile(p: &[[f64; BINS]; M]) -> [f64; D] {
    let mut out = [0.0; D];
    for (m, row) in p.iter().take(COMMON).enumerate() {
        out[m * BINS..(m + 1) * BINS].copy_from_slice(row);
    }
    out
}

pub fn cluster(
    model: &Model,
    graph: &Graph,
    k: usize,
    min_labelled: u32,
) -> Result<(Vec<u32>, Clusters)> {
    let members: Vec<u32> = (0..graph.forms() as u32)
        .filter(|&f| model.counts.labelled[f as usize] >= min_labelled)
        .collect();
    let points: Vec<[f64; D]> = members
        .par_iter()
        .map(|&f| profile(&model.predict_all(graph, f, FOLDS)))
        .collect();
    Ok((members, kmeans(&points, k)?))
}

#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub orcid: u64,
    pub put_code: u64,
    pub form: u32,
    pub section: u8,
    pub start: u16,
    pub end: u16,
}

fn section_index(name: &str) -> Result<u8> {
    SECTIONS
        .iter()
        .position(|x| *x == name)
        .map(|p| p as u8)
        .with_context(|| format!("unknown section {name}"))
}

fn year_at(a: &arrow_array::PrimitiveArray<UInt16Type>, r: usize) -> u16 {
    if a.is_valid(r) { a.value(r) } else { NO_YEAR }
}

fn bools<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray> {
    batch
        .column_by_name(name)
        .with_context(|| format!("missing column {name}"))?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .with_context(|| format!("column {name} is not boolean"))
}

pub fn load_graph(embed: &Path) -> Result<(Graph, Vec<HashMap<String, u32>>)> {
    let mut titles: Vec<(u32, u8, String)> = Vec::new();
    scan(
        &embed.join("inputs/role_titles.parquet"),
        &["id", "section", "text"],
        |b| {
            let id = values::<UInt32Type>(b, "id")?;
            let section = texts(b, "section")?;
            let text = texts(b, "text")?;
            for r in 0..b.num_rows() {
                titles.push((
                    id.value(r),
                    section_index(text_at(section, r).unwrap_or(""))?,
                    text_at(text, r).unwrap_or("").to_owned(),
                ));
            }
            Ok(())
        },
    )?;
    titles.sort_unstable_by_key(|t| t.0);
    if let Some((k, t)) = titles.iter().enumerate().find(|(k, t)| t.0 as usize != *k) {
        bail!("role ids are not dense: position {k} holds {}", t.0);
    }
    let titled = titles.len();
    let mut maps: Vec<HashMap<String, u32>> = vec![HashMap::new(); SECTIONS.len()];
    scan(
        &embed.join("inputs/role_title_map.parquet"),
        &["raw", "section", "role_id"],
        |b| {
            let raw = texts(b, "raw")?;
            let section = texts(b, "section")?;
            let id = values::<UInt32Type>(b, "role_id")?;
            for r in 0..b.num_rows() {
                let s = section_index(text_at(section, r).unwrap_or(""))?;
                let i = id.value(r);
                if i as usize >= titled || titles[i as usize].1 != s {
                    bail!("role_title_map row {r} points to role {i} outside its section");
                }
                maps[usize::from(s)].insert(text_at(raw, r).unwrap_or("").to_owned(), i);
            }
            Ok(())
        },
    )?;
    let mut neighbours = vec![(NO_FORM, 0f32); titled * NEIGHBOURS];
    scan(
        &embed.join("outputs/full/role_neighbours.parquet"),
        &["role_id", "rank", "neighbour_role_id", "cosine"],
        |b| {
            let id = values::<UInt32Type>(b, "role_id")?;
            let rank = values::<UInt8Type>(b, "rank")?;
            let other = values::<UInt32Type>(b, "neighbour_role_id")?;
            let cos = values::<Float32Type>(b, "cosine")?;
            for r in 0..b.num_rows() {
                let (i, k, j) = (
                    id.value(r) as usize,
                    usize::from(rank.value(r)),
                    other.value(r),
                );
                if i >= titled || j as usize >= titled || k == 0 || k > NEIGHBOURS {
                    bail!("neighbour row {r} is out of range");
                }
                neighbours[i * NEIGHBOURS + k - 1] = (j, cos.value(r));
            }
            Ok(())
        },
    )?;
    let graph = Graph::new(titles.into_iter().map(|t| (t.1, t.2)).collect(), neighbours);
    Ok((graph, maps))
}

#[derive(Default)]
struct Loaded {
    rows: Vec<Row>,
    odd: Vec<(usize, String)>,
    untitled: u64,
    unmapped: u64,
}

fn read_affiliations(path: &Path, maps: &[HashMap<String, u32>], graph: &Graph) -> Result<Loaded> {
    let mut out = Loaded::default();
    scan(
        path,
        &[
            "orcid",
            "section",
            "put_code",
            "role_title",
            "start_year",
            "end_year",
        ],
        |b| {
            let orcid = texts(b, "orcid")?;
            let section = texts(b, "section")?;
            let put = values::<UInt64Type>(b, "put_code")?;
            let title = texts(b, "role_title")?;
            let start = values::<UInt16Type>(b, "start_year")?;
            let end = values::<UInt16Type>(b, "end_year")?;
            for r in 0..b.num_rows() {
                let s = section_index(text_at(section, r).unwrap_or(""))?;
                let form = match text_at(title, r) {
                    None => {
                        out.untitled += 1;
                        graph.untitled(s)
                    }
                    Some(t) => match maps[usize::from(s)].get(t) {
                        Some(&id) => id,
                        None => {
                            out.unmapped += 1;
                            graph.untitled(s)
                        }
                    },
                };
                let raw = text_at(orcid, r).unwrap_or("");
                let code = match encode(raw) {
                    Some(c) => c,
                    None => {
                        out.odd.push((out.rows.len(), raw.to_owned()));
                        u64::MAX
                    }
                };
                out.rows.push(Row {
                    orcid: code,
                    put_code: if put.is_valid(r) {
                        put.value(r)
                    } else {
                        NO_PUT
                    },
                    form,
                    section: s,
                    start: year_at(start, r),
                    end: year_at(end, r),
                });
            }
            Ok(())
        },
    )?;
    Ok(out)
}

pub struct Rows {
    pub rows: Vec<Row>,
    pub odd: Vec<String>,
    pub untitled: u64,
    pub unmapped: u64,
}

impl Rows {
    pub fn orcid_text(&self, code: u64) -> String {
        match u64::MAX.checked_sub(code) {
            Some(k) if (k as usize) < self.odd.len() => self.odd[k as usize].clone(),
            _ => decode(code),
        }
    }
}

pub fn load_rows(dir: &Path, maps: &[HashMap<String, u32>], graph: &Graph) -> Result<Rows> {
    let files = parts(dir)?;
    let loaded: Vec<Loaded> = files
        .par_iter()
        .map(|p| read_affiliations(p, maps, graph))
        .collect::<Result<_>>()?;
    let mut rows = Vec::new();
    let mut odd_index: HashMap<String, u64> = HashMap::new();
    let mut odd: Vec<String> = Vec::new();
    let (mut untitled, mut unmapped) = (0, 0);
    for mut l in loaded {
        for (k, text) in l.odd {
            let next = odd.len() as u64;
            let code = *odd_index.entry(text.clone()).or_insert_with(|| {
                odd.push(text);
                next
            });
            l.rows[k].orcid = u64::MAX - code;
        }
        untitled += l.untitled;
        unmapped += l.unmapped;
        rows.append(&mut l.rows);
    }
    rows.par_sort_unstable_by_key(|r| (r.orcid, r.section, r.put_code, r.form, r.start, r.end));
    Ok(Rows {
        rows,
        odd,
        untitled,
        unmapped,
    })
}

#[derive(Default)]
pub struct Matched {
    pub persons: u64,
    pub persons_with_rows: u64,
}

fn read_bucket(
    first_path: &Path,
    years_path: &Path,
    rows: &[Row],
    release: u16,
) -> Result<(Vec<(u32, Obs)>, Matched)> {
    let mut first: Vec<(u64, u16, bool)> = Vec::new();
    scan(first_path, &["orcid", "first_year", "censored"], |b| {
        let orcid = texts(b, "orcid")?;
        let year = values::<UInt16Type>(b, "first_year")?;
        let censored = bools(b, "censored")?;
        for r in 0..b.num_rows() {
            if let Some(code) = text_at(orcid, r).and_then(encode) {
                first.push((code, year.value(r), censored.value(r)));
            }
        }
        Ok(())
    })?;
    first.sort_unstable_by_key(|x| x.0);
    let mut years: Vec<(u64, Year)> = Vec::new();
    scan(
        years_path,
        &[
            "orcid",
            "year",
            "share_sum",
            "single_author_works",
            "first_author_works",
            "last_author_works",
            "attributed_works",
        ],
        |b| {
            let orcid = texts(b, "orcid")?;
            let year = values::<UInt16Type>(b, "year")?;
            let share = values::<Float64Type>(b, "share_sum")?;
            let single = values::<UInt32Type>(b, "single_author_works")?;
            let firsts = values::<UInt32Type>(b, "first_author_works")?;
            let lasts = values::<UInt32Type>(b, "last_author_works")?;
            let attributed = values::<UInt32Type>(b, "attributed_works")?;
            for r in 0..b.num_rows() {
                if let Some(code) = text_at(orcid, r).and_then(encode) {
                    years.push((
                        code,
                        Year {
                            year: year.value(r),
                            share: share.value(r),
                            multi: attributed.value(r).saturating_sub(single.value(r)),
                            first: firsts.value(r),
                            last: lasts.value(r),
                        },
                    ));
                }
            }
            Ok(())
        },
    )?;
    years.sort_unstable_by_key(|x| (x.0, x.1.year));
    let mut out = Vec::new();
    let mut matched = Matched::default();
    for run in years.chunk_by(|a, b| a.0 == b.0) {
        let code = run[0].0;
        let Ok(k) = first.binary_search_by_key(&code, |x| x.0) else {
            bail!("person {} has years but no first year", decode(code));
        };
        matched.persons += 1;
        let lo = rows.partition_point(|r| r.orcid < code);
        let hi = rows.partition_point(|r| r.orcid <= code);
        if lo == hi {
            continue;
        }
        matched.persons_with_rows += 1;
        let ys: Vec<Year> = run.iter().map(|x| x.1).collect();
        let person = Person {
            first_year: first[k].1,
            censored: first[k].2,
            years: &ys,
        };
        for (i, r) in rows.iter().enumerate().take(hi).skip(lo) {
            out.push((
                i as u32,
                measure(r.section, r.start, r.end, release, &person),
            ));
        }
    }
    Ok((out, matched))
}

pub fn measure_rows(rows: &[Row], union: &Path, release: u16) -> Result<(Vec<Obs>, Matched)> {
    let firsts = parts(&union.join("person_first_year"))?;
    let years = parts(&union.join("person_years"))?;
    let names = |v: &[PathBuf]| -> Vec<Option<std::ffi::OsString>> {
        v.iter()
            .map(|p| p.file_name().map(|n| n.to_owned()))
            .collect()
    };
    if names(&firsts) != names(&years) {
        bail!("person_first_year and person_years have different parts");
    }
    let pieces: Vec<(Vec<(u32, Obs)>, Matched)> = firsts
        .par_iter()
        .zip(years.par_iter())
        .map(|(f, y)| read_bucket(f, y, rows, release))
        .collect::<Result<_>>()?;
    let mut obs = vec![Obs::default(); rows.len()];
    let mut matched = Matched::default();
    for (piece, m) in pieces {
        matched.persons += m.persons;
        matched.persons_with_rows += m.persons_with_rows;
        for (i, o) in piece {
            obs[i as usize] = o;
        }
    }
    Ok((obs, matched))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn argmax(p: &[f64]) -> usize {
    let mut top = (0, f64::NEG_INFINITY);
    for (k, &x) in p.iter().enumerate() {
        if x > top.1 {
            top = (k, x);
        }
    }
    top.0
}

#[derive(Clone, Copy, Default)]
struct Score {
    n: u64,
    ll: f64,
    hits: u64,
    ll_base: f64,
    hits_base: u64,
}

impl Score {
    fn add(&mut self, o: &Score) {
        self.n += o.n;
        self.ll += o.ll;
        self.hits += o.hits;
        self.ll_base += o.ll_base;
        self.hits_base += o.hits_base;
    }

    fn json(&self) -> Value {
        let n = self.n.max(1) as f64;
        json!({
            "mentions": self.n,
            "log_loss": -self.ll / n,
            "accuracy": self.hits as f64 / n,
            "section_marginal_log_loss": -self.ll_base / n,
            "section_marginal_accuracy": self.hits_base as f64 / n,
        })
    }
}

#[derive(Default)]
struct PartStats {
    rows: u64,
    bin_rows: u64,
    full_dev: f64,
    internal_dev: f64,
    all: [Score; M],
    titled: [Score; M],
    reliability: [[f64; 3]; RELIABILITY],
    measured: [[u64; 3]; M],
    censored_age: u64,
}

impl PartStats {
    fn merge(&mut self, o: &PartStats) {
        self.rows += o.rows;
        self.bin_rows += o.bin_rows;
        self.full_dev = self.full_dev.max(o.full_dev);
        self.internal_dev = self.internal_dev.max(o.internal_dev);
        for m in 0..M {
            self.all[m].add(&o.all[m]);
            self.titled[m].add(&o.titled[m]);
            for k in 0..3 {
                self.measured[m][k] += o.measured[m][k];
            }
        }
        for (a, b) in self.reliability.iter_mut().zip(&o.reliability) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        self.censored_age += o.censored_age;
    }
}

struct Ctx<'a> {
    rows: &'a Rows,
    obs: &'a [Obs],
    groups: &'a [u8],
    graph: &'a Graph,
    model: &'a Model,
}

fn opt_ratio(part: u32, whole: u32, ok: bool) -> Option<f64> {
    ok.then(|| f64::from(part) / f64::from(whole))
}

fn mention_columns(ctx: &Ctx, lo: usize, hi: usize) -> Vec<Column> {
    let rows = &ctx.rows.rows[lo..hi];
    let obs = &ctx.obs[lo..hi];
    let window = |o: &Obs| o.bins[ACTIVE] != NONE;
    let person = |o: &Obs| o.first_year != NO_YEAR;
    vec![
        strs("orcid", rows.iter().map(|r| ctx.rows.orcid_text(r.orcid))),
        opt_u64s(
            "put_code",
            rows.iter()
                .map(|r| (r.put_code != NO_PUT).then_some(r.put_code))
                .collect(),
        ),
        strs(
            "section",
            rows.iter().map(|r| SECTIONS[usize::from(r.section)]),
        ),
        opt_u32s(
            "role_id",
            rows.iter().map(|r| ctx.graph.role_id(r.form)).collect(),
        ),
        u8s("fold", rows.iter().map(|r| fold(r.orcid) as u8).collect()),
        flags(
            "holdout",
            ctx.groups[lo..hi].iter().map(|&g| g == HELD).collect(),
        ),
        opt_u16s(
            "start_year",
            rows.iter()
                .map(|r| (r.start != NO_YEAR).then_some(r.start))
                .collect(),
        ),
        opt_u16s(
            "end_year",
            rows.iter()
                .map(|r| (r.end != NO_YEAR).then_some(r.end))
                .collect(),
        ),
        opt_u16s(
            "first_year",
            obs.iter()
                .map(|o| person(o).then_some(o.first_year))
                .collect(),
        ),
        opt_flags(
            "censored",
            obs.iter()
                .map(|o| person(o).then_some(o.censored))
                .collect(),
        ),
        opt_u16s(
            "active_years",
            obs.iter().map(|o| window(o).then_some(o.active)).collect(),
        ),
        opt_i32s(
            "career_age",
            obs.iter()
                .map(|o| window(o).then_some(i32::from(o.age)))
                .collect(),
        ),
        opt_u32s(
            "multi_author_works",
            obs.iter().map(|o| window(o).then_some(o.multi)).collect(),
        ),
        opt_f64s(
            "first_author_share",
            obs.iter()
                .map(|o| opt_ratio(o.first, o.multi, o.bins[FIRST] != NONE))
                .collect(),
        ),
        opt_f64s(
            "last_author_share",
            obs.iter()
                .map(|o| opt_ratio(o.last, o.multi, o.bins[LAST] != NONE))
                .collect(),
        ),
        opt_f64s(
            "output_per_year",
            obs.iter()
                .map(|o| window(o).then(|| o.share / f64::from(o.active)))
                .collect(),
        ),
        opt_i32s(
            "education_gap",
            obs.iter()
                .map(|o| (o.bins[GAP] != NONE).then_some(i32::from(o.gap)))
                .collect(),
        ),
    ]
}

#[derive(Default)]
struct BinColumns {
    orcid: Vec<String>,
    put: Vec<Option<u64>>,
    section: Vec<&'static str>,
    measure: Vec<&'static str>,
    bin: Vec<u8>,
    measured: Vec<bool>,
    p: Vec<f64>,
    internal: Vec<f64>,
}

impl BinColumns {
    fn take(&mut self) -> Vec<Column> {
        let b = std::mem::take(self);
        vec![
            strs("orcid", b.orcid),
            opt_u64s("put_code", b.put),
            strs("section", b.section),
            strs("measure", b.measure),
            u8s("bin", b.bin),
            flags("measured", b.measured),
            f64s("p", b.p),
            f64s("p_internal", b.internal),
        ]
    }
}

fn write_part(ctx: &Ctx, out: &Path, part: usize, lo: usize, hi: usize) -> Result<PartStats> {
    let file = format!("{part:04}.parquet");
    let mut stats = PartStats::default();
    let mut mentions = Writer::new(&out.join("role_mentions").join(&file));
    let mut bins = Writer::new(&out.join("role_bins").join(&file));
    let mut cols = BinColumns::default();
    let mut start = lo;
    while start < hi {
        let stop = (start + BATCH).min(hi);
        mentions.push(mention_columns(ctx, start, stop))?;
        for i in start..stop {
            let r = &ctx.rows.rows[i];
            let o = &ctx.obs[i];
            let group = ctx.groups[i];
            let internal = ctx.model.predict_all(ctx.graph, r.form, variant_of(group));
            let orcid = ctx.rows.orcid_text(r.orcid);
            let put = (r.put_code != NO_PUT).then_some(r.put_code);
            stats.rows += 1;
            if o.bins[AGE] != NONE && o.censored {
                stats.censored_age += 1;
            }
            for (m, pi) in internal.iter().enumerate() {
                if !applies(r.section, m) {
                    continue;
                }
                let measured = o.bins[m];
                let k = if group == HELD { 2 } else { 1 };
                if measured != NONE {
                    stats.measured[m][0] += 1;
                    stats.measured[m][k] += 1;
                }
                let full: [f64; BINS] = if measured == NONE {
                    *pi
                } else {
                    std::array::from_fn(|b| if b == usize::from(measured) { 1.0 } else { 0.0 })
                };
                stats.full_dev = stats.full_dev.max((full.iter().sum::<f64>() - 1.0).abs());
                stats.internal_dev = stats.internal_dev.max((pi.iter().sum::<f64>() - 1.0).abs());
                if group == HELD && measured != NONE {
                    let truth = usize::from(measured);
                    let base = ctx.model.counts.marginal(r.section, m, ALL);
                    let s = Score {
                        n: 1,
                        ll: pi[truth].ln(),
                        hits: u64::from(argmax(pi) == truth),
                        ll_base: base[truth].ln(),
                        hits_base: u64::from(argmax(&base) == truth),
                    };
                    stats.all[m].add(&s);
                    if ctx.graph.role_id(r.form).is_some() {
                        stats.titled[m].add(&s);
                    }
                    if m == AGE {
                        for (b, &p) in pi.iter().enumerate() {
                            let k = ((p * RELIABILITY as f64) as usize).min(RELIABILITY - 1);
                            stats.reliability[k][0] += 1.0;
                            stats.reliability[k][1] += p;
                            stats.reliability[k][2] += f64::from(u8::from(b == truth));
                        }
                    }
                }
                for b in 0..BINS {
                    cols.orcid.push(orcid.clone());
                    cols.put.push(put);
                    cols.section.push(SECTIONS[usize::from(r.section)]);
                    cols.measure.push(MEASURES[m]);
                    cols.bin.push(b as u8);
                    cols.measured.push(measured != NONE);
                    cols.p.push(full[b]);
                    cols.internal.push(pi[b]);
                }
            }
        }
        stats.bin_rows += cols.bin.len() as u64;
        bins.push(cols.take())?;
        start = stop;
    }
    if lo == hi {
        mentions.push(mention_columns(ctx, lo, hi))?;
        bins.push(cols.take())?;
    }
    mentions.finish()?;
    bins.finish()?;
    Ok(stats)
}

struct FormPass {
    assigned: Vec<u8>,
    soft: Vec<f64>,
    profile_dev: f64,
    membership_dev: f64,
}

fn write_forms(
    model: &Model,
    graph: &Graph,
    clusters: &Clusters,
    mentions: &[u32],
    out: &Path,
) -> Result<FormPass> {
    let k = clusters.centroids.len();
    let mut forms = Writer::new(&out.join("role_forms.parquet"));
    let mut member = Writer::new(&out.join("role_membership.parquet"));
    let mut pass = FormPass {
        assigned: Vec::with_capacity(graph.forms()),
        soft: vec![0.0; k],
        profile_dev: 0.0,
        membership_dev: 0.0,
    };
    let total = graph.forms();
    let mut lo = 0;
    while lo < total {
        let hi = (lo + BLOCK).min(total);
        let block: Vec<([[f64; BINS]; M], Vec<f64>)> = (lo..hi)
            .into_par_iter()
            .map(|f| {
                let p = model.predict_all(graph, f as u32, FOLDS);
                let mem = membership(&profile(&p), &clusters.centroids, clusters.temperature);
                (p, mem)
            })
            .collect();
        let mut form_ids: Vec<Option<u32>> = Vec::new();
        let mut form_sections: Vec<&str> = Vec::new();
        let mut form_texts: Vec<Option<&str>> = Vec::new();
        let mut form_mentions: Vec<u32> = Vec::new();
        let mut form_labelled: Vec<u32> = Vec::new();
        let mut form_measures: Vec<&str> = Vec::new();
        let mut form_bins: Vec<u8> = Vec::new();
        let mut form_counts: Vec<u32> = Vec::new();
        let mut form_p: Vec<f64> = Vec::new();
        let mut member_ids: Vec<Option<u32>> = Vec::new();
        let mut member_sections: Vec<&str> = Vec::new();
        let mut member_clusters: Vec<u8> = Vec::new();
        let mut member_p: Vec<f64> = Vec::new();
        for (f, (p, mem)) in (lo..hi).zip(&block) {
            let form = f as u32;
            let section = graph.section[f];
            let id = graph.role_id(form);
            let text = id.map(|i| graph.text[i as usize].as_str());
            for (m, pm) in p.iter().enumerate().filter(|(m, _)| applies(section, *m)) {
                let n = model.counts.sum(form, m, ALL).unwrap_or([0.0; BINS]);
                pass.profile_dev = pass.profile_dev.max((pm.iter().sum::<f64>() - 1.0).abs());
                for b in 0..BINS {
                    form_ids.push(id);
                    form_sections.push(SECTIONS[usize::from(section)]);
                    form_texts.push(text);
                    form_mentions.push(mentions[f]);
                    form_labelled.push(model.counts.labelled[f]);
                    form_measures.push(MEASURES[m]);
                    form_bins.push(b as u8);
                    form_counts.push(n[b] as u32);
                    form_p.push(pm[b]);
                }
            }
            pass.membership_dev = pass
                .membership_dev
                .max((mem.iter().sum::<f64>() - 1.0).abs());
            for (c, &q) in mem.iter().enumerate() {
                member_ids.push(id);
                member_sections.push(SECTIONS[usize::from(section)]);
                member_clusters.push(c as u8);
                member_p.push(q);
                pass.soft[c] += q * f64::from(mentions[f]);
            }
            pass.assigned.push(argmax(mem) as u8);
        }
        forms.push(vec![
            opt_u32s("role_id", form_ids),
            strs("section", form_sections),
            opt_strs("text", form_texts),
            u32s("mentions", form_mentions),
            u32s("labelled", form_labelled),
            strs("measure", form_measures),
            u8s("bin", form_bins),
            u32s("count", form_counts),
            f64s("p", form_p),
        ])?;
        member.push(vec![
            opt_u32s("role_id", member_ids),
            strs("section", member_sections),
            u8s("cluster", member_clusters),
            f64s("p", member_p),
        ])?;
        lo = hi;
    }
    forms.finish()?;
    member.finish()?;
    Ok(pass)
}

fn names(graph: &Graph, assigned: &[u8], training: &[u32], k: usize) -> Vec<Vec<String>> {
    let mut ranked: Vec<Vec<(u32, u32)>> = vec![Vec::new(); k];
    for f in 0..graph.titled {
        ranked[usize::from(assigned[f])].push((training[f], f as u32));
    }
    ranked
        .into_iter()
        .map(|mut list| {
            list.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            list.iter()
                .take(4)
                .map(|&(_, f)| {
                    format!(
                        "{}: {}",
                        SECTIONS[usize::from(graph.section[f as usize])],
                        graph.text[f as usize]
                    )
                })
                .collect()
        })
        .collect()
}

pub fn wipe(bins: &[[u8; M]], hide: impl Fn(usize) -> bool + Sync) -> Vec<[u8; M]> {
    bins.par_iter()
        .enumerate()
        .map(|(i, b)| if hide(i) { [NONE; M] } else { *b })
        .collect()
}

pub fn fingerprint(model: &Model, clusters: &Clusters) -> String {
    let mut h = Sha256::new();
    for (f, cell) in model.counts.forms.iter().zip(&model.counts.cells) {
        h.update(f.to_le_bytes());
        for x in cell {
            h.update(x.to_le_bytes());
        }
    }
    for x in &model.counts.labelled {
        h.update(x.to_le_bytes());
    }
    for cell in &model.counts.margin {
        for x in cell {
            h.update(x.to_le_bytes());
        }
    }
    for row in &model.params {
        for p in row {
            h.update(p.w.to_le_bytes());
            h.update(p.v.to_le_bytes());
            h.update(p.ll.to_bits().to_le_bytes());
        }
    }
    for c in &clusters.centroids {
        for x in c {
            h.update(x.to_bits().to_le_bytes());
        }
    }
    h.update(clusters.temperature.to_bits().to_le_bytes());
    format!("{:x}", h.finalize())
}

pub struct Rescore {
    pub mentions: usize,
    pub persons: usize,
    pub max_internal_diff: f64,
    pub changed_internal: usize,
    pub changed_full: usize,
}

pub fn rescore(
    rows: &[Row],
    groups: &[u8],
    bins: &[[u8; M]],
    graph: &Graph,
    model: &Model,
    per_fold: usize,
) -> Vec<Rescore> {
    let forms: Vec<u32> = rows.iter().map(|r| r.form).collect();
    (0..FOLDS)
        .map(|k| {
            let mut pool: Vec<(u64, usize)> = rows
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    usize::from(groups[*i]) == k && bins[*i].iter().any(|&b| b != NONE)
                })
                .map(|(i, r)| (mix(r.orcid ^ SALT_RESCORE) ^ mix(r.put_code), i))
                .collect();
            pool.sort_unstable();
            pool.truncate(per_fold);
            let mut persons: Vec<u64> = pool.iter().map(|&(_, i)| rows[i].orcid).collect();
            persons.sort_unstable();
            persons.dedup();
            let hidden = wipe(bins, |i| persons.binary_search(&rows[i].orcid).is_ok());
            let counts = Counts::build(&forms, groups, &hidden, &graph.section);
            let again = fit_model(counts, graph, &[k]);
            let mut out = Rescore {
                mentions: pool.len(),
                persons: persons.len(),
                max_internal_diff: 0.0,
                changed_internal: 0,
                changed_full: 0,
            };
            for &(_, i) in &pool {
                let a = model.predict_all(graph, rows[i].form, k);
                let b = again.predict_all(graph, rows[i].form, k);
                let mut diff = 0.0f64;
                for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                    diff = diff.max((x - y).abs());
                }
                out.max_internal_diff = out.max_internal_diff.max(diff);
                out.changed_internal += usize::from(diff > 0.0);
                out.changed_full += usize::from(bins[i] != hidden[i]);
            }
            out
        })
        .collect()
}

pub fn run(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let clock = Instant::now();
    let mut timings: Vec<(String, f64)> = Vec::new();
    let mut t = Instant::now();
    let mut lap = |name: &str, t: &mut Instant| {
        timings.push((name.to_owned(), t.elapsed().as_secs_f64()));
        *t = Instant::now();
    };
    let inputs = json!({
        "role_titles": {"path": o.embed.join("inputs/role_titles.parquet"), "sha256": sha256_file(&o.embed.join("inputs/role_titles.parquet"))?},
        "role_title_map": {"path": o.embed.join("inputs/role_title_map.parquet"), "sha256": sha256_file(&o.embed.join("inputs/role_title_map.parquet"))?},
        "role_neighbours": {"path": o.embed.join("outputs/full/role_neighbours.parquet"), "sha256": sha256_file(&o.embed.join("outputs/full/role_neighbours.parquet"))?},
        "union_summary": {"path": o.union.join("summary.json"), "sha256": sha256_file(&o.union.join("summary.json")).ok()},
        "affiliations": o.snapshot.join("affiliations"),
        "union": o.union,
    });
    let (graph, maps) = load_graph(&o.embed)?;
    log.line(&format!("role forms: {} titled", graph.titled));
    let rows = load_rows(&o.snapshot.join("affiliations"), &maps, &graph)?;
    drop(maps);
    log.line(&format!(
        "mentions: {}, untitled {}, unmapped titles {}, odd orcids {}",
        rows.rows.len(),
        rows.untitled,
        rows.unmapped,
        rows.odd.len()
    ));
    lap("load", &mut t);
    let (obs, matched) = measure_rows(&rows.rows, &o.union, o.release)?;
    log.line(&format!(
        "persons with works {}, with mentions {}",
        matched.persons, matched.persons_with_rows
    ));
    lap("measure", &mut t);
    let forms: Vec<u32> = rows.rows.iter().map(|r| r.form).collect();
    let groups: Vec<u8> = rows.rows.iter().map(|r| group_of(r.orcid)).collect();
    let bins: Vec<[u8; M]> = obs.iter().map(|x| x.bins).collect();
    let all_variants: Vec<usize> = (0..VARIANTS).collect();
    let counts = Counts::build(&forms, &groups, &bins, &graph.section);
    log.line(&format!(
        "counts: {} forms with measured mentions",
        counts.forms.len()
    ));
    let model = fit_model(counts, &graph, &all_variants);
    for (v, row) in model.params.iter().enumerate() {
        for (m, p) in row.iter().enumerate() {
            log.line(&format!(
                "variant {v} {}: w 2^{} v 2^{} ll {:.6} targets {} rounds {}",
                MEASURES[m], p.w, p.v, p.ll, p.targets, p.rounds
            ));
        }
    }
    lap("fit", &mut t);
    let (members, clusters) = cluster(&model, &graph, o.clusters, o.min_labelled)?;
    log.line(&format!(
        "clusters: {} forms, {} iterations, temperature {:.6}",
        members.len(),
        clusters.iterations,
        clusters.temperature
    ));
    let print = fingerprint(&model, &clusters);
    lap("cluster", &mut t);
    let wiped = wipe(&bins, |i| groups[i] == HELD);
    let held_counts = Counts::build(&forms, &groups, &wiped, &graph.section);
    let held_model = fit_model(held_counts, &graph, &all_variants);
    let (held_members, held_clusters) = cluster(&held_model, &graph, o.clusters, o.min_labelled)?;
    let held_print = fingerprint(&held_model, &held_clusters);
    let mut held_persons: Vec<u64> = rows
        .rows
        .iter()
        .filter(|r| group_of(r.orcid) == HELD)
        .map(|r| r.orcid)
        .collect();
    held_persons.dedup();
    let held_persons = held_persons.len();
    let r2 = json!({
        "rule": "counts, shrinkage weights, centroids and temperature rebuilt after wiping every held-out mention's measurements",
        "fingerprint": print,
        "fingerprint_without_held_out": held_print,
        "identical": print == held_print && members == held_members,
        "held_out_mentions": groups.iter().filter(|&&g| g == HELD).count(),
        "held_out_persons": held_persons,
    });
    drop(held_model);
    drop(held_clusters);
    log.line(&format!("r2: {r2}"));
    lap("r2", &mut t);
    let per_fold = o.rescore / FOLDS;
    let r3: Vec<Rescore> = rescore(&rows.rows, &groups, &bins, &graph, &model, per_fold);
    let r3_json: Vec<Value> = r3
        .iter()
        .enumerate()
        .map(|(k, r)| {
            json!({
                "fold": k,
                "mentions": r.mentions,
                "persons": r.persons,
                "max_internal_abs_diff": r.max_internal_diff,
                "mentions_with_changed_internal": r.changed_internal,
                "mentions_with_changed_full": r.changed_full,
            })
        })
        .collect();
    log.line(&format!("r3: {}", Value::Array(r3_json.clone())));
    lap("r3", &mut t);
    let mut mention_counts = vec![0u32; graph.forms()];
    let mut training = vec![0u32; graph.forms()];
    for (r, &g) in rows.rows.iter().zip(&groups) {
        mention_counts[r.form as usize] += 1;
        if g < HELD {
            training[r.form as usize] += 1;
        }
    }
    let pass = write_forms(&model, &graph, &clusters, &mention_counts, &o.out)?;
    lap("forms", &mut t);
    let k = clusters.centroids.len();
    let titles = names(&graph, &pass.assigned, &training, k);
    let mut clustered = vec![0u32; k];
    for &a in &clusters.assign {
        clustered[usize::from(a)] += 1;
    }
    let mut assigned = vec![0u32; k];
    for &a in &pass.assigned {
        assigned[usize::from(a)] += 1;
    }
    let mut cluster_ids: Vec<u8> = Vec::new();
    let mut cluster_names: Vec<String> = Vec::new();
    let mut cluster_titles: Vec<Vec<String>> = Vec::new();
    let mut cluster_forms: Vec<u32> = Vec::new();
    let mut cluster_assigned: Vec<u32> = Vec::new();
    let mut cluster_mentions: Vec<f64> = Vec::new();
    let mut centroid_measures: Vec<&str> = Vec::new();
    let mut centroid_bins: Vec<u8> = Vec::new();
    let mut centroid_values: Vec<f64> = Vec::new();
    for (c, centroid) in clusters.centroids.iter().enumerate() {
        for (d, &x) in centroid.iter().enumerate() {
            cluster_ids.push(c as u8);
            cluster_names.push(titles[c].join(" | "));
            cluster_titles.push(titles[c].clone());
            cluster_forms.push(clustered[c]);
            cluster_assigned.push(assigned[c]);
            cluster_mentions.push(pass.soft[c]);
            centroid_measures.push(MEASURES[d / BINS]);
            centroid_bins.push((d % BINS) as u8);
            centroid_values.push(x);
        }
    }
    let mut cw = Writer::new(&o.out.join("role_clusters.parquet"));
    cw.push(vec![
        u8s("cluster", cluster_ids),
        strs("name", cluster_names),
        str_lists("titles", &cluster_titles),
        u32s("forms_clustered", cluster_forms),
        u32s("forms_assigned", cluster_assigned),
        f64s("mentions", cluster_mentions),
        strs("measure", centroid_measures),
        u8s("bin", centroid_bins),
        f64s("centroid", centroid_values),
    ])?;
    cw.finish()?;
    lap("clusters_write", &mut t);
    let ctx = Ctx {
        rows: &rows,
        obs: &obs,
        groups: &groups,
        graph: &graph,
        model: &model,
    };
    let n = rows.rows.len();
    let parts_n = o.parts.max(1);
    let stats: Vec<PartStats> = (0..parts_n)
        .into_par_iter()
        .map(|p| write_part(&ctx, &o.out, p, p * n / parts_n, (p + 1) * n / parts_n))
        .collect::<Result<_>>()?;
    let mut total = PartStats::default();
    for s in &stats {
        total.merge(s);
    }
    log.line(&format!(
        "mentions written: {}, bin rows {}",
        total.rows, total.bin_rows
    ));
    lap("mentions_write", &mut t);
    let mut residuals: Vec<Value> = Vec::new();
    let mut shrinkage = serde_json::Map::new();
    for (v, row) in model.params.iter().enumerate() {
        let name = if v == FOLDS {
            "all".to_owned()
        } else {
            format!("without_fold_{v}")
        };
        let mut per = serde_json::Map::new();
        for (m, p) in row.iter().enumerate() {
            if p.targets > 0 && (p.w == LOW || p.w == HIGH || p.v == LOW || p.v == HIGH) {
                residuals.push(json!({"kind": "shrinkage at grid edge", "variant": name, "measure": MEASURES[m], "w_exponent": p.w, "v_exponent": p.v}));
            }
            per.insert(
                MEASURES[m].to_owned(),
                json!({"w": power(p.w), "v": power(p.v), "w_exponent": p.w, "v_exponent": p.v, "log_likelihood_per_target": p.ll, "targets": p.targets, "rounds": p.rounds}),
            );
        }
        shrinkage.insert(name, Value::Object(per));
    }
    for (k, r) in r3.iter().enumerate() {
        if r.changed_internal > 0 {
            residuals.push(json!({"kind": "internal changed when own works hidden", "fold": k, "mentions": r.changed_internal}));
        }
    }
    let reliability: Vec<Value> = total
        .reliability
        .iter()
        .enumerate()
        .map(|(k, r)| {
            json!({
                "bucket": format!("[{k}/16,{}/16)", k + 1),
                "pairs": r[0],
                "mean_predicted": r[1] / r[0].max(1.0),
                "observed": r[2] / r[0].max(1.0),
            })
        })
        .collect();
    let r4: serde_json::Map<String, Value> = MEASURES
        .iter()
        .enumerate()
        .map(|(m, name)| {
            (
                (*name).to_owned(),
                json!({"all": total.all[m].json(), "titled": total.titled[m].json()}),
            )
        })
        .collect();
    let measured: serde_json::Map<String, Value> = (0..M)
        .map(|m| {
            (
                MEASURES[m].to_owned(),
                json!({"all": total.measured[m][0], "training": total.measured[m][1], "held_out": total.measured[m][2]}),
            )
        })
        .collect();
    let mut sections = vec![0u64; SECTIONS.len()];
    for r in &rows.rows {
        sections[usize::from(r.section)] += 1;
    }
    let cluster_json: Vec<Value> = (0..k)
        .map(|c| {
            json!({
                "cluster": c,
                "name": titles[c].join(" | "),
                "titles": titles[c],
                "forms_clustered": clustered[c],
                "forms_assigned": assigned[c],
                "mentions": pass.soft[c],
            })
        })
        .collect();
    let bins_json: serde_json::Map<String, Value> = (0..M)
        .map(|m| (MEASURES[m].to_owned(), json!(labels(m))))
        .collect();
    let summary = json!({
        "release": o.release_name,
        "inputs": inputs,
        "definitions": {
            "unit": "affiliation mention (orcid, put_code, section) in all seven sections",
            "window": "start year to end year, open end = release year; window measures need a start year and at least one union work year inside the window",
            "career_age": "window start minus the person's first union work year; censored when that first year is the snapshot's first year",
            "author_shares": "first and last author works over attributed works with two or more authors inside the window",
            "output_per_year": "sum of 1/max(n_authors,1) inside the window over active years",
            "active_years": "union work years inside the window",
            "education_gap": "first union work year minus end year, education and qualification mentions with an end year and a person with union works",
            "profile": "p = (n + w q) / (N + w), q = (sum cosine * neighbour histogram + v * section marginal) / (sum cosine + v), section marginal add-one smoothed",
            "cross_fitting": "training persons use counts, marginals and weights fitted without their own fold; held-out persons use all four training folds",
            "full": "measured bin as a point mass when measured, else the internal prediction",
            "internal": "role form prediction only",
            "bins": bins_json,
        },
        "constants": {
            "folds": FOLDS, "held_out": "1/16 of persons", "neighbours": NEIGHBOURS, "grid_exponents": [LOW, HIGH],
            "clusters": o.clusters, "min_labelled": o.min_labelled, "seed": SEED, "rescore": o.rescore, "parts": parts_n,
        },
        "counts": {
            "mentions": rows.rows.len(),
            "sections": SECTIONS.iter().zip(&sections).map(|(s, n)| (s.to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
            "untitled": rows.untitled,
            "unmapped_titles": rows.unmapped,
            "odd_orcids": rows.odd.len(),
            "role_forms_titled": graph.titled,
            "role_forms_with_measured_mentions": model.counts.forms.len(),
            "persons_with_works": matched.persons,
            "persons_with_works_and_mentions": matched.persons_with_rows,
            "measured": measured,
            "measured_career_age_censored": total.censored_age,
            "bin_rows": total.bin_rows,
        },
        "shrinkage": shrinkage,
        "clusters": cluster_json,
        "kmeans": {"forms": members.len(), "iterations": clusters.iterations, "temperature": clusters.temperature},
        "criteria": {
            "r1": {
                "max_abs_sum_deviation_full": total.full_dev,
                "max_abs_sum_deviation_internal": total.internal_dev,
                "max_abs_sum_deviation_role_forms": pass.profile_dev,
                "max_abs_sum_deviation_membership": pass.membership_dev,
            },
            "r2": r2,
            "r3": r3_json,
            "r4": {"held_out": r4, "career_age_reliability": reliability},
        },
        "residuals": residuals,
        "timings": timings.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
        "seconds": clock.elapsed().as_secs_f64(),
    });
    write_json(&o.out.join("role_model.json"), &summary)?;
    log.line("done");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{self, f32s, u16s};

    const TITLES: [(u8, &str); 6] = [
        (0, "Professor"),
        (0, "Full Professor"),
        (0, "Postdoc"),
        (0, "PhD Student"),
        (1, "PhD"),
        (1, "Master"),
    ];
    const LINKS: [(usize, u32, f32); 7] = [
        (0, 1, 0.875),
        (1, 0, 0.875),
        (2, 3, 0.5),
        (3, 2, 0.5),
        (4, 5, 0.625),
        (5, 4, 0.625),
        (0, 2, 0.375),
    ];

    fn graph() -> Graph {
        let mut neighbours = vec![(NO_FORM, 0f32); TITLES.len() * NEIGHBOURS];
        let mut used = [0usize; TITLES.len()];
        for &(a, b, c) in &LINKS {
            neighbours[a * NEIGHBOURS + used[a]] = (b, c);
            used[a] += 1;
        }
        Graph::new(
            TITLES.iter().map(|&(s, t)| (s, t.to_owned())).collect(),
            neighbours,
        )
    }

    struct Data {
        orcids: Vec<u64>,
        forms: Vec<u32>,
        groups: Vec<u8>,
        bins: Vec<[u8; M]>,
    }

    fn synthetic(g: &Graph, persons: u64) -> Data {
        let mut d = Data {
            orcids: Vec::new(),
            forms: Vec::new(),
            groups: Vec::new(),
            bins: Vec::new(),
        };
        for p in 1..=persons {
            let orcid = p * 16;
            for k in 0..3u64 {
                let h = mix(p * 8 + k);
                let form = (h % 7) as u32;
                let section = g.section[form as usize];
                let senior = form < 2;
                let mut b = [NONE; M];
                if h & (3 << 8) != 0 {
                    let base = if senior { 5 } else { 2 };
                    b[AGE] = base + ((h >> 16) % 3) as u8;
                    b[FIRST] = ((h >> 20) % 8) as u8;
                    b[LAST] = if senior { 6 } else { ((h >> 24) % 4) as u8 };
                    b[OUTPUT] = ((h >> 28) % 8) as u8;
                    b[ACTIVE] = 2 + ((h >> 32) % 4) as u8;
                }
                if has_gap(section) && h & (1 << 40) != 0 {
                    b[GAP] = ((h >> 44) % 8) as u8;
                }
                d.orcids.push(orcid);
                d.forms.push(form);
                d.groups.push(group_of(orcid));
                d.bins.push(b);
            }
        }
        d
    }

    fn all_variants() -> Vec<usize> {
        (0..VARIANTS).collect()
    }

    #[test]
    fn career_age_bins_follow_power_of_two_edges() {
        let cases = [
            (-3, 0),
            (-1, 0),
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 3),
            (4, 4),
            (7, 4),
            (8, 5),
            (15, 5),
            (16, 6),
            (31, 6),
            (32, 7),
            (90, 7),
        ];
        for (x, b) in cases {
            assert_eq!(span(x), b, "{x}");
        }
    }

    #[test]
    fn output_and_share_bins_use_power_of_two_edges() {
        let cases = [
            (0.0, 0),
            (0.125, 1),
            (0.13, 2),
            (0.25, 2),
            (0.5, 3),
            (1.0, 4),
            (2.0, 5),
            (4.0, 6),
            (4.5, 7),
        ];
        for (x, b) in cases {
            assert_eq!(output_bin(x), b, "{x}");
        }
        assert_eq!(share_bin(0, 3), 0);
        assert_eq!(share_bin(1, 8), 1);
        assert_eq!(share_bin(6, 8), 6);
        assert_eq!(share_bin(7, 8), 7);
        assert_eq!(share_bin(3, 3), 7);
    }

    fn person_years() -> Vec<Year> {
        vec![
            Year {
                year: 2000,
                share: 1.0,
                multi: 2,
                first: 1,
                last: 0,
            },
            Year {
                year: 2005,
                share: 0.5,
                multi: 1,
                first: 0,
                last: 1,
            },
            Year {
                year: 2010,
                share: 3.0,
                multi: 4,
                first: 0,
                last: 4,
            },
        ]
    }

    #[test]
    fn window_measures_count_only_years_inside_the_window() {
        let years = person_years();
        let p = Person {
            first_year: 2000,
            censored: false,
            years: &years,
        };
        let o = measure(0, 2004, 2006, 2026, &p);
        assert_eq!((o.active, o.age, o.multi, o.first, o.last), (1, 4, 1, 0, 1));
        assert_eq!(o.bins, [4, 0, 7, 3, 2, NONE]);
        let open = measure(0, 2004, NO_YEAR, 2026, &p);
        assert_eq!(open.active, 2);
        assert_eq!(open.bins[OUTPUT], output_bin(3.5 / 2.0));
        assert_eq!(open.bins[LAST], share_bin(5, 5));
        let undated = measure(0, NO_YEAR, 2020, 2026, &p);
        assert_eq!(undated.bins, [NONE; M]);
        let empty = measure(0, 2001, 2003, 2026, &p);
        assert_eq!(empty.bins, [NONE; M]);
        let before = measure(0, 1998, 2001, 2026, &p);
        assert_eq!(before.bins[AGE], 0);
    }

    #[test]
    fn education_gap_is_first_work_year_minus_end_year_even_without_works_in_the_window() {
        let years = person_years();
        let p = Person {
            first_year: 2000,
            censored: true,
            years: &years,
        };
        let o = measure(EDUCATION, 1993, 1997, 2026, &p);
        assert_eq!((o.gap, o.bins[GAP], o.bins[AGE]), (3, 3, NONE));
        assert!(o.censored);
        let open = measure(QUALIFICATION, 1993, NO_YEAR, 2026, &p);
        assert_eq!(open.bins[GAP], NONE);
        let employment = measure(0, 1993, 1997, 2026, &p);
        assert_eq!(employment.bins[GAP], NONE);
    }

    #[test]
    fn held_out_persons_never_enter_counts_weights_or_centroids() {
        let g = graph();
        let d = synthetic(&g, 512);
        let held = d
            .groups
            .iter()
            .zip(&d.bins)
            .filter(|(g, b)| **g == HELD && b.iter().any(|&x| x != NONE))
            .count();
        assert!(held > 0);
        let model = fit_model(
            Counts::build(&d.forms, &d.groups, &d.bins, &g.section),
            &g,
            &all_variants(),
        );
        let scrambled: Vec<[u8; M]> = d
            .bins
            .iter()
            .zip(&d.groups)
            .map(|(b, &grp)| if grp == HELD { [0; M] } else { *b })
            .collect();
        let other = fit_model(
            Counts::build(&d.forms, &d.groups, &scrambled, &g.section),
            &g,
            &all_variants(),
        );
        assert_eq!(model.counts, other.counts);
        assert_eq!(model.params, other.params);
        let a = cluster(&model, &g, 2, 1).unwrap().1;
        let b = cluster(&other, &g, 2, 1).unwrap().1;
        assert_eq!(fingerprint(&model, &a), fingerprint(&other, &b));
    }

    #[test]
    fn internal_predictions_ignore_the_persons_own_works() {
        let g = graph();
        let d = synthetic(&g, 512);
        let model = fit_model(
            Counts::build(&d.forms, &d.groups, &d.bins, &g.section),
            &g,
            &all_variants(),
        );
        let mut checked = 0;
        for i in (0..d.orcids.len()).filter(|&i| d.groups[i] < HELD && d.bins[i][AGE] != NONE) {
            let person = d.orcids[i];
            let hidden = wipe(&d.bins, |k| d.orcids[k] == person);
            let k = usize::from(d.groups[i]);
            let again = fit_model(
                Counts::build(&d.forms, &d.groups, &hidden, &g.section),
                &g,
                &[k],
            );
            assert_eq!(
                model.predict_all(&g, d.forms[i], k),
                again.predict_all(&g, d.forms[i], k)
            );
            assert_ne!(model.counts, again.counts);
            checked += 1;
            if checked == 8 {
                break;
            }
        }
        assert_eq!(checked, 8);
    }

    #[test]
    fn every_predicted_distribution_sums_to_one() {
        let g = graph();
        let d = synthetic(&g, 256);
        let model = fit_model(
            Counts::build(&d.forms, &d.groups, &d.bins, &g.section),
            &g,
            &all_variants(),
        );
        for f in 0..g.forms() as u32 {
            for v in 0..VARIANTS {
                for p in model.predict_all(&g, f, v) {
                    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                    assert!(p.iter().all(|&x| x > 0.0));
                }
            }
        }
    }

    #[test]
    fn fitted_shrinkage_scores_held_back_folds_at_least_as_well_as_the_start() {
        let g = graph();
        let d = synthetic(&g, 512);
        let counts = Counts::build(&d.forms, &d.groups, &d.bins, &g.section);
        let fitted = fit(&counts, &g, AGE, FOLDS);
        assert!(fitted.targets > 0);
        let mut model = Model {
            counts,
            params: [[Param::default(); M]; VARIANTS],
        };
        let mut score = |p: Param| -> f64 {
            for row in model.params.iter_mut().take(FOLDS) {
                row[AGE] = p;
            }
            (0..d.forms.len())
                .filter(|&i| d.groups[i] < HELD && d.bins[i][AGE] != NONE)
                .map(|i| {
                    model.predict_all(&g, d.forms[i], usize::from(d.groups[i]))[AGE]
                        [usize::from(d.bins[i][AGE])]
                    .ln()
                })
                .sum()
        };
        let at_fit = score(fitted);
        let at_start = score(Param::default());
        assert!((at_fit - fitted.ll * fitted.targets as f64).abs() < 1e-9);
        assert!(at_fit >= at_start);
    }

    #[test]
    fn kmeans_recovers_two_separated_groups_with_a_fixed_seed() {
        let mut points = Vec::new();
        for k in 0..16 {
            let mut p = [0.0; D];
            let side = k % 2;
            p[side] = 1.0 + (k as f64) / 64.0;
            points.push(p);
        }
        let a = kmeans(&points, 2).unwrap();
        let b = kmeans(&points, 2).unwrap();
        assert_eq!(a.assign, b.assign);
        for (k, &x) in a.assign.iter().enumerate() {
            assert_eq!(x, a.assign[k % 2]);
        }
        assert_ne!(a.assign[0], a.assign[1]);
        assert!(a.temperature > 0.0);
    }

    #[test]
    fn membership_is_a_distribution_that_favours_the_nearest_centroid() {
        let mut c0 = [0.0; D];
        c0[0] = 1.0;
        let mut c1 = [0.0; D];
        c1[1] = 1.0;
        let mut p = [0.0; D];
        p[0] = 0.75;
        p[1] = 0.25;
        let m = membership(&p, &[c0, c1], 0.5);
        assert!((m.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(m[0] > m[1]);
    }

    fn write_release(root: &Path) -> Result<Options> {
        let embed = root.join("embed");
        table::write(
            &embed.join("inputs/role_titles.parquet"),
            vec![
                u32s("id", (0..TITLES.len() as u32).collect()),
                strs("section", TITLES.iter().map(|t| SECTIONS[usize::from(t.0)])),
                strs("canonical", TITLES.iter().map(|t| t.1.to_lowercase())),
                strs("text", TITLES.iter().map(|t| t.1)),
            ],
        )?;
        table::write(
            &embed.join("inputs/role_title_map.parquet"),
            vec![
                strs("raw", TITLES.iter().map(|t| t.1).chain(["Professor "])),
                strs(
                    "section",
                    TITLES
                        .iter()
                        .map(|t| SECTIONS[usize::from(t.0)])
                        .chain(["employment"]),
                ),
                u32s("role_id", (0..TITLES.len() as u32).chain([0]).collect()),
            ],
        )?;
        table::write(
            &embed.join("outputs/full/role_neighbours.parquet"),
            vec![
                u32s("role_id", LINKS.iter().map(|l| l.0 as u32).collect()),
                u8s("rank", vec![1, 1, 1, 1, 1, 1, 2]),
                u32s("neighbour_role_id", LINKS.iter().map(|l| l.1).collect()),
                f32s("cosine", LINKS.iter().map(|l| l.2).collect()),
            ],
        )?;
        let mut aff_orcid: Vec<String> = Vec::new();
        let mut aff_section: Vec<&str> = Vec::new();
        let mut aff_put: Vec<Option<u64>> = Vec::new();
        let mut aff_title: Vec<Option<&str>> = Vec::new();
        let mut aff_start: Vec<Option<u16>> = Vec::new();
        let mut aff_end: Vec<Option<u16>> = Vec::new();
        let raw = [
            "Professor",
            "Professor ",
            "Full Professor",
            "Postdoc",
            "PhD Student",
            "Lecturer",
        ];
        let mut first_orcid: Vec<String> = Vec::new();
        let mut first_year: Vec<u16> = Vec::new();
        let mut first_censored: Vec<bool> = Vec::new();
        let mut year_orcid: Vec<String> = Vec::new();
        let mut year_year: Vec<u16> = Vec::new();
        let mut year_works: Vec<u32> = Vec::new();
        let mut year_share: Vec<f64> = Vec::new();
        let mut year_single: Vec<u32> = Vec::new();
        let mut year_first: Vec<u32> = Vec::new();
        let mut year_last: Vec<u32> = Vec::new();
        let mut year_attributed: Vec<u32> = Vec::new();
        for p in 1..=256u64 {
            let orcid = decode(p * 16);
            let h = mix(p);
            let k = (h % 7) as usize;
            aff_orcid.push(orcid.clone());
            aff_section.push("employment");
            aff_put.push(Some(2 * p));
            aff_title.push(raw.get(k).copied());
            aff_start.push(Some(2000 + (p % 16) as u16));
            aff_end.push((p % 3 == 0).then_some(2020));
            aff_orcid.push(orcid.clone());
            aff_section.push("education");
            aff_put.push((p % 5 != 0).then_some(2 * p + 1));
            aff_title.push(Some(if p % 2 == 0 { "PhD" } else { "Master" }));
            aff_start.push(None);
            aff_end.push(Some(1995 + (p % 8) as u16));
            if p % 4 == 0 {
                continue;
            }
            let start = 1990 + (p % 16) as u16;
            first_orcid.push(orcid.clone());
            first_year.push(start);
            first_censored.push(start == 1990);
            for y in 0..(1 + (h >> 8) % 24) as u16 {
                let n = 1 + ((h >> y) % 4) as u32;
                year_orcid.push(orcid.clone());
                year_year.push(start + y);
                year_works.push(n);
                year_share.push(f64::from(n) / 2.0);
                year_single.push(1);
                year_first.push(n / 2);
                year_last.push(u32::from(k < 2) * (n - 1));
                year_attributed.push(n);
            }
        }
        table::write(
            &root.join("release/affiliations/000-1.parquet"),
            vec![
                strs("orcid", aff_orcid),
                strs("section", aff_section),
                opt_u64s("put_code", aff_put),
                opt_strs("role_title", aff_title),
                opt_u16s("start_year", aff_start),
                opt_u16s("end_year", aff_end),
            ],
        )?;
        let union = root.join("union");
        table::write(
            &union.join("person_first_year/0000.parquet"),
            vec![
                strs("orcid", first_orcid),
                u16s("first_year", first_year),
                flags("censored", first_censored),
            ],
        )?;
        table::write(
            &union.join("person_years/0000.parquet"),
            vec![
                strs("orcid", year_orcid),
                u16s("year", year_year),
                u32s("works", year_works),
                f64s("share_sum", year_share),
                u32s("single_author_works", year_single),
                u32s("first_author_works", year_first),
                u32s("last_author_works", year_last),
                u32s("attributed_works", year_attributed),
            ],
        )?;
        Ok(Options {
            snapshot: root.join("release"),
            union,
            embed,
            out: root.join("release/align"),
            release: 2026,
            release_name: "2026-10".to_owned(),
            log: root.join("log/align-role.log"),
            clusters: 2,
            min_labelled: 1,
            parts: 2,
            rescore: 8,
        })
    }

    #[test]
    fn align_role_writes_every_table_from_a_tiny_release() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let o = write_release(dir.path())?;
        run(&o)?;
        let summary: Value =
            serde_json::from_str(&std::fs::read_to_string(o.out.join("role_model.json"))?)?;
        let c = &summary["criteria"];
        for k in [
            "max_abs_sum_deviation_full",
            "max_abs_sum_deviation_internal",
            "max_abs_sum_deviation_role_forms",
            "max_abs_sum_deviation_membership",
        ] {
            assert!(c["r1"][k].as_f64().unwrap() < 1e-12, "{k}");
        }
        assert_eq!(c["r2"]["identical"], true);
        for fold in c["r3"].as_array().unwrap() {
            assert_eq!(fold["max_internal_abs_diff"], 0.0);
        }
        assert_eq!(summary["counts"]["mentions"], 512);
        let kinds: Vec<u64> = (1..=256u64).map(|p| mix(p) % 7).collect();
        assert_eq!(
            summary["counts"]["unmapped_titles"],
            kinds.iter().filter(|&&k| k == 5).count()
        );
        assert_eq!(
            summary["counts"]["untitled"],
            kinds.iter().filter(|&&k| k == 6).count()
        );
        let mut bin_rows = 0;
        for part in parts(&o.out.join("role_bins"))? {
            scan(&part, &["p"], |b| {
                bin_rows += b.num_rows();
                Ok(())
            })?;
        }
        assert_eq!(bin_rows as u64, (256 * 5 + 256 * 6) * 8);
        let mut mentions = 0;
        for part in parts(&o.out.join("role_mentions"))? {
            scan(&part, &["orcid"], |b| {
                mentions += b.num_rows();
                Ok(())
            })?;
        }
        assert_eq!(mentions, 512);
        for name in ["role_forms", "role_membership", "role_clusters"] {
            assert!(o.out.join(format!("{name}.parquet")).exists());
        }
        Ok(())
    }
}
