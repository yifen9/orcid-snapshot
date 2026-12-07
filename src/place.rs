use crate::align::{
    CHECK, Coverage, FLOOR, KNOCKOUT, SAMPLE, SEED, metric_keys, select, source_name, without,
};
use crate::geo::{COLLOQUIAL, Gazetteer, HISTORIC, MAIN, PREFERRED, SHORT};
use crate::io::{Log, write_json};
use crate::logit::{self, Groups};
use crate::mention::{
    self, GROUPS, Mention, Mentions, NO_HOST, NO_PUT, NO_SECTION, SECTIONS, TABLES, calibration,
    excluded, fold, holdout, key_hash,
};
use crate::mlp::{Scored, Scorer, Set, Work, one_hot, softmax, temperature};
use crate::oa::{self, Oa};
use crate::ror::{Ror, country_text};
use crate::table::{
    Writer, f32s, flags, opt_f32s, opt_strs, opt_u16s, opt_u32s, opt_u64s, scan, strs, text_at,
    texts, u8s, u32s, values,
};
use anyhow::{Result, bail};
use arrow_array::Array;
use arrow_array::types::{Float32Type, UInt8Type, UInt16Type, UInt64Type};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

const KEEP: usize = 16;
const CHUNK: usize = 1 << 20;
const EPOCHS: usize = 8;
const SALT_SAMPLE: u64 = 8;
const SALT_KNOCK: u64 = 16;
const SALT_PRIOR: u64 = 32;
const SALT_CALIB: u64 = 64;
const SALT_CHECK: u64 = 128;

const P_FLAGS: usize = 0;
const P_NAMED: usize = 5;
const P_NAMES: usize = 6;
const P_CLASS_A: usize = 7;
const P_POP: usize = 8;
const P_PRIOR: usize = 9;
const P_LOGPRIOR: usize = 10;
const P_PRIOR_N: usize = 11;
const P_OA: usize = 12;
const P_LOGOA: usize = 13;
const P_HAS_OA: usize = 14;
const P_REGION: usize = 15;
const P_REGION_STATED: usize = 16;
const P_AGREE: usize = 17;
pub const DC: usize = 18;

const Q_COUNT: usize = 0;
const Q_NAMES: usize = 1;
const Q_PRIOR_N: usize = 2;
const Q_OA: usize = 3;
const Q_AGREE: usize = 4;
const Q_GROUP: usize = 5;
pub const DM: usize = Q_GROUP + GROUPS;

pub const E_NAMES: u16 = 1;
pub const E_ORG: u16 = 2;
pub const E_PRIOR: u16 = 4;
pub const E_OA: u16 = 8;
pub const E_TRUNCATED: u16 = 16;
pub const E_REGION: u16 = 32;
pub const E_OWN: u16 = 64;

pub fn candidate_inputs() -> Vec<String> {
    [
        "name_main",
        "name_preferred",
        "name_historic",
        "name_colloquial",
        "name_short",
        "named",
        "log_name_candidates",
        "feature_class_a",
        "log_population_over_16",
        "city_prior_share",
        "log_smoothed_city_prior_share",
        "log_city_prior_n",
        "oa_share",
        "log_oa_share",
        "oa_present",
        "region_matches_admin1",
        "region_stated",
        "org_agreement_masked",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

pub fn mention_inputs() -> Vec<String> {
    let mut n: Vec<String> = [
        "log_candidates",
        "log_name_candidates",
        "log_city_prior_n",
        "oa_present",
        "max_org_agreement_masked",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    n.extend((0..GROUPS).map(Mention::group_name));
    n
}

pub struct Options {
    pub snapshot: PathBuf,
    pub ror: PathBuf,
    pub geonames: PathBuf,
    pub evidence: PathBuf,
    pub institutions: PathBuf,
    pub out: PathBuf,
    pub release: u16,
    pub release_name: String,
    pub residuals: Vec<String>,
    pub log: PathBuf,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrgEntry {
    pub ror: u32,
    pub p: [f32; 2],
    pub pm: [f32; 2],
}

#[derive(Default)]
pub struct OrgPost {
    pub idx: Vec<u32>,
    pub start: Vec<u64>,
    pub entries: Vec<OrgEntry>,
}

impl OrgPost {
    pub fn of(&self, m: usize) -> &[OrgEntry] {
        match self.idx.binary_search(&(m as u32)) {
            Ok(k) => &self.entries[self.start[k] as usize..self.start[k + 1] as usize],
            Err(_) => &[],
        }
    }

    fn push(&mut self, m: usize, list: &[OrgEntry]) {
        if self.start.is_empty() {
            self.start.push(0);
        }
        self.idx.push(m as u32);
        self.entries.extend_from_slice(list);
        self.start.push(self.entries.len() as u64);
    }
}

pub struct OrgMeta {
    pub counts: Vec<u8>,
    pub rho: Vec<[f32; 2]>,
}

fn read_meta(dir: &Path, ms: &Mentions) -> Result<OrgMeta> {
    let mut meta = OrgMeta {
        counts: Vec::with_capacity(ms.rows.len()),
        rho: Vec::with_capacity(ms.rows.len()),
    };
    let mut bad = 0u64;
    scan(
        &dir.join("org_mentions.parquet"),
        &[
            "orcid",
            "put_code",
            "host_index",
            "n_candidates",
            "own_reliability",
            "own_reliability_internal",
        ],
        |b| {
            let orcid = texts(b, "orcid")?;
            let put = values::<UInt64Type>(b, "put_code")?;
            let host = values::<UInt16Type>(b, "host_index")?;
            let n = values::<UInt8Type>(b, "n_candidates")?;
            let r0 = values::<Float32Type>(b, "own_reliability")?;
            let r1 = values::<Float32Type>(b, "own_reliability_internal")?;
            for r in 0..b.num_rows() {
                let k = meta.counts.len();
                let Some(m) = ms.rows.get(k) else {
                    bail!("org_mentions has more rows than the mentions");
                };
                let p = if put.is_valid(r) {
                    put.value(r)
                } else {
                    NO_PUT
                };
                let h = if host.is_valid(r) {
                    host.value(r)
                } else {
                    NO_HOST
                };
                if p != m.put_code || h != m.host || orcid.value(r) != ms.orcid_text(m.orcid) {
                    bad += 1;
                }
                meta.counts.push(n.value(r));
                let get = |a: &arrow_array::PrimitiveArray<Float32Type>| {
                    if a.is_valid(r) { a.value(r) } else { 0.0 }
                };
                meta.rho.push([get(r0), get(r1)]);
            }
            Ok(())
        },
    )?;
    if meta.counts.len() != ms.rows.len() || bad > 0 {
        bail!(
            "org_mentions does not line up with the mentions ({} rows, {bad} mismatches)",
            meta.counts.len()
        );
    }
    Ok(meta)
}

fn stream(
    dir: &Path,
    counts: &[u8],
    ror: &Ror,
    mut each: impl FnMut(Range<usize>, &OrgPost) -> Result<()>,
) -> Result<()> {
    let n = counts.len();
    let need = |a: usize, b: usize| -> usize { counts[a..b].iter().map(|&c| usize::from(c)).sum() };
    let mut begin = 0;
    let mut end = CHUNK.min(n);
    let mut want = need(begin, end);
    let mut entries: Vec<OrgEntry> = Vec::new();
    let mut flush = |entries: &mut Vec<OrgEntry>,
                     begin: &mut usize,
                     end: &mut usize,
                     want: &mut usize|
     -> Result<()> {
        while *begin < n && entries.len() == *want {
            let mut post = OrgPost {
                idx: (*begin as u32..*end as u32).collect(),
                start: Vec::with_capacity(*end - *begin + 1),
                entries: std::mem::take(entries),
            };
            let mut acc = 0u64;
            post.start.push(0);
            for &c in &counts[*begin..*end] {
                acc += u64::from(c);
                post.start.push(acc);
            }
            each(*begin..*end, &post)?;
            *begin = *end;
            *end = (*begin + CHUNK).min(n);
            *want = need(*begin, *end);
        }
        Ok(())
    };
    flush(&mut entries, &mut begin, &mut end, &mut want)?;
    scan(
        &dir.join("org_candidates.parquet"),
        &["ror", "p", "p_internal", "p_masked", "p_masked_internal"],
        |b| {
            let id = texts(b, "ror")?;
            let p = values::<Float32Type>(b, "p")?;
            let pi = values::<Float32Type>(b, "p_internal")?;
            let pm = values::<Float32Type>(b, "p_masked")?;
            let pmi = values::<Float32Type>(b, "p_masked_internal")?;
            let batch: Vec<OrgEntry> = (0..b.num_rows())
                .into_par_iter()
                .map(|r| {
                    let full = [p.value(r), pi.value(r)];
                    let masked = [
                        if pm.is_valid(r) { pm.value(r) } else { full[0] },
                        if pmi.is_valid(r) {
                            pmi.value(r)
                        } else {
                            full[1]
                        },
                    ];
                    OrgEntry {
                        ror: ror.index(id.value(r)).unwrap_or(u32::MAX),
                        p: full,
                        pm: masked,
                    }
                })
                .collect();
            for e in batch {
                if begin >= n {
                    bail!("org_candidates has more rows than org_mentions announces");
                }
                entries.push(e);
                flush(&mut entries, &mut begin, &mut end, &mut want)?;
            }
            Ok(())
        },
    )?;
    flush(&mut entries, &mut begin, &mut end, &mut want)?;
    if begin < n {
        bail!("org_candidates ended before every mention was covered");
    }
    Ok(())
}

#[derive(Default)]
pub struct Prior {
    pub index: HashMap<u64, (u64, u64)>,
    pub entries: Vec<(u32, [f32; 8])>,
    pub excluded_contributors: u64,
}

fn prior_key(city: u32, cc: u16) -> u64 {
    (u64::from(city) << 16) | u64::from(cc)
}

type PriorTuple = (u64, u32, u8, f32, f32, u64);

fn prior_tuples(
    ms: &Mentions,
    ror: &Ror,
    gaz: &Gazetteer,
    range: Range<usize>,
    org: &OrgPost,
) -> Vec<PriorTuple> {
    range
        .into_par_iter()
        .flat_map_iter(|i| {
            let m = &ms.rows[i];
            let mut out = Vec::new();
            if m.city == 0 || excluded(m.orcid) {
                return out;
            }
            let k = fold(m.orcid) as u8;
            for e in org.of(i) {
                if e.ror == u32::MAX {
                    continue;
                }
                for &g in &ror.locations[e.ror as usize] {
                    if gaz.names_of(g).binary_search(&m.city).is_ok()
                        && let Some(place) = gaz.index(g)
                    {
                        out.push((
                            prior_key(m.city, m.country),
                            place as u32,
                            k,
                            e.p[0],
                            e.p[1],
                            m.orcid,
                        ));
                    }
                }
            }
            out
        })
        .collect()
}

impl Prior {
    pub fn from_tuples(mut tuples: Vec<PriorTuple>) -> Self {
        tuples.par_sort_unstable_by(|a, b| {
            (a.0, a.1, a.2, a.5)
                .cmp(&(b.0, b.1, b.2, b.5))
                .then(a.3.total_cmp(&b.3))
                .then(a.4.total_cmp(&b.4))
        });
        let mut prior = Prior {
            excluded_contributors: tuples.iter().filter(|t| excluded(t.5)).count() as u64,
            ..Prior::default()
        };
        let mut prev: Option<(u64, u32)> = None;
        for &(key, place, k, p, pi, _) in &tuples {
            if prev != Some((key, place)) {
                let pos = prior.entries.len() as u64;
                prior
                    .index
                    .entry(key)
                    .and_modify(|e| e.1 = pos + 1)
                    .or_insert((pos, pos + 1));
                prior.entries.push((place, [0.0; 8]));
                prev = Some((key, place));
            }
            if let Some(last) = prior.entries.last_mut() {
                last.1[k as usize] += p;
                last.1[4 + k as usize] += pi;
            }
        }
        prior
    }

    pub fn of(
        &self,
        city: u32,
        cc: u16,
        exclude: Option<usize>,
    ) -> ([f32; 2], Vec<(u32, [f32; 2])>) {
        let Some(&(a, b)) = self.index.get(&prior_key(city, cc)) else {
            return ([0.0; 2], Vec::new());
        };
        let sum = |c: &[f32; 8], v: usize| -> f32 {
            (0..4)
                .filter(|k| Some(*k) != exclude)
                .map(|k| c[4 * v + k])
                .sum()
        };
        let list: Vec<(u32, [f32; 2])> = self.entries[a as usize..b as usize]
            .iter()
            .map(|(p, c)| (*p, [sum(c, 0), sum(c, 1)]))
            .collect();
        let n = [0, 1].map(|v| list.iter().map(|x| x.1[v]).sum::<f32>());
        let shares = list
            .into_iter()
            .map(|(p, c)| {
                (
                    p,
                    [0, 1].map(|v| if n[v] > 0.0 { c[v] / n[v] } else { 0.0 }),
                )
            })
            .collect();
        (n, shares)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PCand {
    pub place: u32,
    pub flags: u8,
    pub named: bool,
    pub agree: f32,
    pub agree_m: f32,
    pub oa: f32,
    pub prior: f32,
    pub region: bool,
    pub src: bool,
    pub keep: bool,
    pub own: bool,
}

#[derive(Clone, Debug, Default)]
pub struct PBuilt {
    pub cands: Vec<PCand>,
    pub names: usize,
    pub prior_n: f32,
    pub has_oa: bool,
    pub truncated: bool,
}

#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub mentions: &'a Mentions,
    pub ror: &'a Ror,
    pub gaz: &'a Gazetteer,
    pub org: &'a OrgPost,
    pub oa: &'a Oa,
    pub prior: &'a Prior,
    pub rho: &'a [[f32; 2]],
}

fn slot(cands: &mut Vec<PCand>, place: u32) -> &mut PCand {
    let pos = match cands.iter().position(|c| c.place == place) {
        Some(p) => p,
        None => {
            cands.push(PCand {
                place,
                ..PCand::default()
            });
            cands.len() - 1
        }
    };
    &mut cands[pos]
}

fn pop(gaz: &Gazetteer, place: u32) -> f32 {
    (1.0 + gaz.population[place as usize].max(0) as f32).ln() / 16.0
}

impl Ctx<'_> {
    pub fn target(&self, m: &Mention) -> Option<u32> {
        let label = self.mentions.label(m);
        if label.len() != 1 || m.city == 0 {
            return None;
        }
        let locs = &self.ror.locations[label[0] as usize];
        match locs.as_slice() {
            [g] if self.gaz.names_of(*g).binary_search(&m.city).is_ok() => {
                self.gaz.index(*g).map(|p| p as u32)
            }
            _ => None,
        }
    }

    pub fn build(&self, idx: usize, v: usize, with_own: bool, drop: Option<u32>) -> PBuilt {
        let m = &self.mentions.rows[idx];
        let mut b = PBuilt::default();
        let mut cands: Vec<PCand> = Vec::new();
        if m.city == 0 {
            return b;
        }
        let gone = |p: u32| Some(p) == drop;
        if m.country != 0 {
            let list: Vec<(u32, u8)> = self
                .gaz
                .candidates(m.city, m.country)
                .iter()
                .copied()
                .filter(|x| !gone(x.0))
                .collect();
            b.names = list.len();
            for (p, f) in list {
                let c = slot(&mut cands, p);
                c.flags = f;
                c.named = true;
                c.src = true;
            }
        }
        for e in self.org.of(idx) {
            if e.ror == u32::MAX {
                continue;
            }
            let locs = &self.ror.locations[e.ror as usize];
            let share = 1.0 / locs.len().max(1) as f32;
            for &g in locs {
                if let Some(place) = self.gaz.index(g)
                    && !gone(place as u32)
                {
                    let c = slot(&mut cands, place as u32);
                    c.agree += e.p[v] * share;
                    c.agree_m += e.pm[v] * share;
                    c.src |= e.pm[v] > 0.0;
                }
            }
        }
        let exclude = (!excluded(m.orcid)).then(|| fold(m.orcid));
        let (n, shares) = self.prior.of(m.city, m.country, exclude);
        let (n, shares) = without(
            n[v],
            shares.into_iter().map(|(p, s)| (p, s[v])).collect(),
            drop,
        );
        b.prior_n = n;
        for (p, s) in shares {
            if let Some(c) = cands.iter_mut().find(|c| c.place == p) {
                c.prior = s;
            }
        }
        if v == 0 && m.table == 0 {
            b.has_oa = self.oa.active[idx] > 0;
            for &(g, s) in self.oa.of(idx) {
                if let Some(place) = self.gaz.index(g)
                    && !gone(place as u32)
                    && let Some(c) = cands.iter_mut().find(|c| c.place == place as u32)
                {
                    c.oa = s;
                }
            }
        }
        let gaz = self.gaz;
        let score = |c: &PCand| -> f32 {
            f32::from(u8::from(c.named))
                + c.agree_m
                + c.prior
                + if v == 0 { c.oa } else { 0.0 }
                + pop(gaz, c.place)
        };
        let mut order: Vec<usize> = (0..cands.len()).filter(|&k| cands[k].src).collect();
        order.sort_by(|&a, &x| {
            score(&cands[x])
                .total_cmp(&score(&cands[a]))
                .then(cands[a].place.cmp(&cands[x].place))
        });
        b.truncated = order.len() > KEEP;
        for &k in order.iter().take(KEEP) {
            cands[k].keep = true;
        }
        if with_own {
            for &t in self.mentions.label(m) {
                for &g in &self.ror.locations[t as usize] {
                    if let Some(place) = self.gaz.index(g) {
                        slot(&mut cands, place as u32).own = true;
                    }
                }
            }
        }
        cands.retain(|c| c.keep || c.own);
        cands.sort_by_key(|c| c.place);
        if m.region != 0 {
            for c in cands.iter_mut() {
                let admin = self.gaz.admin1[c.place as usize];
                c.region = self
                    .gaz
                    .admin_names_of(admin)
                    .binary_search(&m.region)
                    .is_ok();
            }
        }
        b.cands = cands;
        b
    }
}

pub fn features(
    b: &PBuilt,
    m: &Mention,
    gaz: &Gazetteer,
    internal: bool,
    rows: &mut Vec<f32>,
) -> [f32; DM] {
    rows.clear();
    let oa = !internal && b.has_oa;
    let n = b.prior_n;
    for c in &b.cands {
        let mut x = [0.0f32; DC];
        for (k, bit) in [MAIN, PREFERRED, HISTORIC, COLLOQUIAL, SHORT]
            .iter()
            .enumerate()
        {
            if c.flags & bit != 0 {
                x[P_FLAGS + k] = 1.0;
            }
        }
        if c.named {
            x[P_NAMED] = 1.0;
            x[P_NAMES] = (b.names as f32).ln();
        }
        let p = c.place as usize;
        x[P_CLASS_A] = f32::from(gaz.class[p]);
        x[P_POP] = pop(gaz, c.place);
        x[P_PRIOR] = c.prior;
        x[P_LOGPRIOR] = ((c.prior * n + 1.0) / (n + 1.0)).ln();
        x[P_PRIOR_N] = (1.0 + n).ln();
        if oa {
            x[P_OA] = c.oa;
            x[P_LOGOA] = (c.oa + FLOOR).ln();
            x[P_HAS_OA] = 1.0;
        }
        x[P_REGION] = f32::from(u8::from(c.region));
        x[P_REGION_STATED] = f32::from(u8::from(m.region != 0));
        x[P_AGREE] = c.agree_m;
        rows.extend_from_slice(&x);
    }
    let mut k = 0usize;
    let mut best = 0.0f32;
    for c in b.cands.iter().filter(|c| c.keep) {
        k += 1;
        best = best.max(c.agree_m);
    }
    let mut y = [0.0f32; DM];
    y[Q_COUNT] = (1.0 + k as f32).ln();
    y[Q_NAMES] = (1.0 + b.names as f32).ln();
    y[Q_PRIOR_N] = (1.0 + n).ln();
    if oa {
        y[Q_OA] = 1.0;
    }
    y[Q_AGREE] = best;
    y[Q_GROUP + m.group()] = 1.0;
    y
}

pub fn agreement(b: &PBuilt) -> Vec<f64> {
    let mut a: Vec<f64> = b.cands.iter().map(|c| f64::from(c.agree)).collect();
    let s: f64 = a.iter().sum();
    let scale = if s > 1.0 { 1.0 / s } else { 1.0 };
    for x in a.iter_mut() {
        *x *= scale;
    }
    a.push((1.0 - s * scale).max(0.0));
    a.push(0.0);
    a
}

#[derive(Clone)]
pub struct Model {
    pub scorer: Scorer,
    pub rho: f64,
    pub shift: [f64; GROUPS],
    pub internal: bool,
}

pub struct Post {
    pub p: Vec<f64>,
    pub masked: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn posterior(
    b: &PBuilt,
    m: &Mention,
    gaz: &Gazetteer,
    model: &Model,
    shifted: bool,
    evidence: bool,
    w: &mut Work,
    rows: &mut Vec<f32>,
) -> Post {
    let ment = features(b, m, gaz, model.internal, rows);
    let t = model.scorer.temperature;
    let u: Vec<f64> = model
        .scorer
        .scores(rows, &ment, w)
        .into_iter()
        .map(|x| x / t)
        .collect();
    let k = b.cands.len();
    let mut masked = u.clone();
    for (j, c) in b.cands.iter().enumerate() {
        if !c.keep {
            masked[j] = f64::NEG_INFINITY;
        }
    }
    softmax(&mut masked);
    let mut p = u;
    if shifted {
        p[k] += model.shift[m.group()];
    }
    softmax(&mut p);
    if evidence {
        logit::evidence_posterior(&mut p, &agreement(b), model.rho);
    }
    Post { p, masked }
}

fn training_set(ctx: &Ctx, sample: &[u32], v: usize) -> (Set, usize, usize) {
    let rows = &ctx.mentions.rows;
    let parts: Vec<(Set, usize, usize)> = sample
        .par_chunks(1 << 12)
        .map(|chunk| {
            let mut s = Set::new(DC, DM);
            let mut feats = Vec::new();
            let mut knocked = 0;
            let mut other = 0;
            for &i in chunk {
                let m = &rows[i as usize];
                let Some(truth) = ctx.target(m) else {
                    continue;
                };
                let knock = key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT);
                let b = ctx.build(i as usize, v, false, knock.then_some(truth));
                let ment = features(&b, m, ctx.gaz, v == 1, &mut feats);
                let k = b.cands.len();
                let t = if knock {
                    k
                } else {
                    b.cands
                        .iter()
                        .position(|c| c.place == truth)
                        .unwrap_or(k + 1)
                };
                knocked += usize::from(knock);
                other += usize::from(t == k + 1);
                s.push(&feats, &ment, &one_hot(k + 2, t), ctx.rho[i as usize][v]);
            }
            (s, knocked, other)
        })
        .collect();
    let mut set = Set::new(DC, DM);
    let mut knocked = 0;
    let mut other = 0;
    for (s, k, o) in parts {
        set.append(s);
        knocked += k;
        other += o;
    }
    (set, knocked, other)
}

struct Fitted {
    model: Model,
    losses: Vec<f64>,
    samples: usize,
    options: usize,
    knocked: usize,
    other: usize,
    prior: f64,
    shares: [f64; GROUPS],
    nll: (f64, f64),
    calibration_n: usize,
}

fn fit(
    ctx: &Ctx,
    sample: &[u32],
    calib: &[u32],
    unlabelled: &[u32],
    v: usize,
    log: &Log,
) -> Fitted {
    let rows = &ctx.mentions.rows;
    let (set, knocked, other) = training_set(ctx, sample, v);
    let mut model = Model {
        scorer: Scorer::new(DC, DM, SEED),
        rho: 0.0,
        shift: [0.0; GROUPS],
        internal: v == 1,
    };
    model.scorer.standardise(&set);
    let losses = model.scorer.fit(&set, EPOCHS, SEED);
    let (samples, options) = (set.len(), set.options());
    drop(set);
    log.line(&format!(
        "place {} model: {samples} samples, {options} options, {knocked} knocked out, {other} unlisted, losses {losses:?}",
        if v == 1 { "internal" } else { "full" },
    ));
    let items: Vec<Scored> = calib
        .par_chunks(1 << 12)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            let mut feats = Vec::new();
            chunk
                .iter()
                .filter_map(|&i| {
                    let m = &rows[i as usize];
                    let truth = ctx.target(m)?;
                    let b = ctx.build(i as usize, v, false, None);
                    let ment = features(&b, m, ctx.gaz, v == 1, &mut feats);
                    let k = b.cands.len();
                    Some(Scored {
                        u: model.scorer.scores(&feats, &ment, &mut w),
                        target: b
                            .cands
                            .iter()
                            .position(|c| c.place == truth)
                            .unwrap_or(k + 1),
                        weight: f64::from(ctx.rho[i as usize][v]),
                    })
                })
                .collect::<Vec<Scored>>()
        })
        .collect();
    let t = temperature(&items);
    let nll = (crate::mlp::nll(&items, 1.0), crate::mlp::nll(&items, t));
    model.scorer.temperature = t;
    let evidence: Vec<(f64, f64)> = sample
        .par_chunks(1 << 12)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            let mut feats = Vec::new();
            chunk
                .iter()
                .filter(|&&i| {
                    let m = &rows[i as usize];
                    ctx.target(m).is_some() && !key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT)
                })
                .map(|&i| {
                    let m = &rows[i as usize];
                    let b = ctx.build(i as usize, v, false, None);
                    let post = posterior(&b, m, ctx.gaz, &model, false, false, &mut w, &mut feats);
                    let a = agreement(&b);
                    let dot: f64 = post.masked.iter().zip(&a).map(|(x, y)| x * y).sum();
                    (dot, 1.0 / post.masked.len() as f64)
                })
                .collect::<Vec<(f64, f64)>>()
        })
        .collect();
    model.rho = logit::em_reliability(&evidence);
    let prior = knocked as f64 / samples.max(1) as f64;
    let p: Vec<(usize, f64)> = unlabelled
        .par_chunks(1 << 12)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            let mut feats = Vec::new();
            chunk
                .iter()
                .map(|&i| {
                    let m = &rows[i as usize];
                    let b = ctx.build(i as usize, v, false, None);
                    let post = posterior(&b, m, ctx.gaz, &model, false, false, &mut w, &mut feats);
                    (m.group(), post.masked[b.cands.len()])
                })
                .collect::<Vec<(usize, f64)>>()
        })
        .collect();
    let mut shares = [0.0; GROUPS];
    for (g, (share, slot)) in shares.iter_mut().zip(model.shift.iter_mut()).enumerate() {
        let list: Vec<f64> = p.iter().filter(|x| x.0 == g).map(|x| x.1).collect();
        if !list.is_empty() {
            let (pi, shift) = logit::em_prior(&list, prior);
            *share = pi;
            *slot = shift;
        }
    }
    log.line(&format!(
        "temperature {t:.4}, calibration log loss {:.5} -> {:.5}, org agreement rho {:.4}, none prior {prior:.4} -> {shares:?}",
        nll.0, nll.1, model.rho
    ));
    Fitted {
        model,
        losses,
        samples,
        options,
        knocked,
        other,
        prior,
        shares,
        nll,
        calibration_n: items.len(),
    }
}

#[derive(Clone, Default)]
struct Eval {
    weighted: [Groups; 2],
    picked: [Groups; 2],
}

fn evaluate(ctx: &Ctx, models: &[Model; 2], held: &[u32]) -> Eval {
    let rows = &ctx.mentions.rows;
    held.par_chunks(1 << 12)
        .map(|chunk| {
            let mut e = Eval::default();
            let mut w = Work::default();
            let mut feats = Vec::new();
            for &i in chunk {
                let m = &rows[i as usize];
                let Some(truth) = ctx.target(m) else {
                    continue;
                };
                let keys = metric_keys(m);
                for (v, model) in models.iter().enumerate() {
                    let b = ctx.build(i as usize, v, false, None);
                    let post = posterior(&b, m, ctx.gaz, model, false, false, &mut w, &mut feats);
                    let k = b.cands.len();
                    let pos = b.cands.iter().position(|c| c.place == truth);
                    let p_truth = pos.map_or(post.masked[k + 1], |j| post.masked[j]);
                    let (top, p_top) = post
                        .masked
                        .iter()
                        .enumerate()
                        .fold((0, -1.0), |a, (j, &x)| if x > a.1 { (j, x) } else { a });
                    let correct = pos == Some(top);
                    let weight = f64::from(ctx.rho[i as usize][v]);
                    e.weighted[v].add(&keys, p_top, correct, p_truth, weight);
                    if m.source == 0 {
                        e.picked[v].add(&keys, p_top, correct, p_truth, 1.0);
                    }
                }
            }
            e
        })
        .collect::<Vec<Eval>>()
        .into_iter()
        .fold(Eval::default(), |a, b| {
            let [a0, a1] = a.weighted;
            let [b0, b1] = b.weighted;
            let [c0, c1] = a.picked;
            let [d0, d1] = b.picked;
            Eval {
                weighted: [a0.merge(b0), a1.merge(b1)],
                picked: [c0.merge(d0), c1.merge(d1)],
            }
        })
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PCandOut {
    pub place: u32,
    pub p: [f32; 2],
    pub pm: [Option<f32>; 2],
    pub sel: [bool; 2],
    pub own: bool,
    pub flags: u8,
    pub named: bool,
    pub agree: [f32; 2],
    pub agree_m: [f32; 2],
    pub prior: f32,
    pub oa: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Out {
    pub cands: Vec<PCandOut>,
    pub p_none: [f32; 2],
    pub p_other: [f32; 2],
    pub pm_none: [Option<f32>; 2],
    pub pm_other: [Option<f32>; 2],
    pub top: Option<(u32, f32)>,
    pub flags: u16,
    pub eligible: bool,
    pub deviation: f64,
}

pub fn infer(ctx: &Ctx, models: &[Model; 2], idx: usize) -> Option<Out> {
    let m = &ctx.mentions.rows[idx];
    if m.city == 0 {
        return None;
    }
    let eligible = ctx.target(m).is_some();
    let labelled = !ctx.mentions.label(m).is_empty();
    let mut w = Work::default();
    let mut feats = Vec::new();
    let mut out = Out {
        eligible,
        ..Out::default()
    };
    let mut flags = 0u16;
    for (v, model) in models.iter().enumerate() {
        let b = ctx.build(idx, v, true, None);
        let post = posterior(
            &b, m, ctx.gaz, model, !eligible, labelled, &mut w, &mut feats,
        );
        let k = b.cands.len();
        out.deviation = out.deviation.max((post.p.iter().sum::<f64>() - 1.0).abs());
        if labelled {
            out.deviation = out
                .deviation
                .max((post.masked.iter().sum::<f64>() - 1.0).abs());
            out.pm_none[v] = Some(post.masked[k] as f32);
            out.pm_other[v] = Some(post.masked[k + 1] as f32);
        }
        out.p_none[v] = post.p[k] as f32;
        out.p_other[v] = post.p[k + 1] as f32;
        for (j, c) in b.cands.iter().enumerate() {
            let pos = match out.cands.iter().position(|x| x.place == c.place) {
                Some(q) => q,
                None => {
                    out.cands.push(PCandOut {
                        place: c.place,
                        flags: c.flags,
                        named: c.named,
                        prior: c.prior,
                        oa: c.oa,
                        ..PCandOut::default()
                    });
                    out.cands.len() - 1
                }
            };
            let e = &mut out.cands[pos];
            e.p[v] = post.p[j] as f32;
            e.sel[v] = true;
            e.own |= c.own;
            e.agree[v] = c.agree;
            e.agree_m[v] = c.agree_m;
            if labelled {
                e.pm[v] = Some(post.masked[j] as f32);
            }
        }
        if b.names > 0 {
            flags |= E_NAMES;
        }
        if b.cands.iter().any(|c| c.agree > 0.0) {
            flags |= E_ORG;
        }
        if b.prior_n > 0.0 {
            flags |= E_PRIOR;
        }
        if b.has_oa {
            flags |= E_OA;
        }
        if b.truncated {
            flags |= E_TRUNCATED;
        }
        if b.cands.iter().any(|c| c.region) {
            flags |= E_REGION;
        }
    }
    if labelled {
        flags |= E_OWN;
        for c in out.cands.iter_mut() {
            for v in 0..2 {
                if !c.sel[v] {
                    c.pm[v] = Some(0.0);
                }
            }
        }
    }
    out.cands.sort_by(|a, x| {
        x.p[0]
            .total_cmp(&a.p[0])
            .then(x.p[1].total_cmp(&a.p[1]))
            .then(a.place.cmp(&x.place))
    });
    out.flags = flags;
    out.top = out
        .cands
        .first()
        .filter(|c| c.p[0] > 0.0)
        .map(|c| (ctx.gaz.ids[c.place as usize], c.p[0]));
    Some(out)
}

fn internal_part(o: &Out) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    let mut list: Vec<&PCandOut> = o.cands.iter().filter(|c| c.sel[1]).collect();
    list.sort_by_key(|c| c.place);
    for c in list {
        v.push(u64::from(c.place));
        v.push(u64::from(c.p[1].to_bits()));
        v.push(c.pm[1].map_or(u64::MAX, |x| u64::from(x.to_bits())));
    }
    for x in [o.p_none[1], o.p_other[1]] {
        v.push(u64::from(x.to_bits()));
    }
    for x in [o.pm_none[1], o.pm_other[1]] {
        v.push(x.map_or(u64::MAX, |y| u64::from(y.to_bits())));
    }
    v
}

fn write_chunk(ctx: &Ctx, items: &[(usize, Out)], mw: &mut Writer, cw: &mut Writer) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let ms = ctx.mentions;
    let rows: Vec<&Mention> = items.iter().map(|(i, _)| &ms.rows[*i]).collect();
    let outs: Vec<&Out> = items.iter().map(|(_, o)| o).collect();
    let orcids: Vec<String> = rows.iter().map(|m| ms.orcid_text(m.orcid)).collect();
    let puts: Vec<Option<u64>> = rows
        .iter()
        .map(|m| (m.put_code != NO_PUT).then_some(m.put_code))
        .collect();
    let hosts: Vec<Option<u16>> = rows
        .iter()
        .map(|m| (m.host != NO_HOST).then_some(m.host))
        .collect();
    mw.push(vec![
        strs("orcid", &orcids),
        opt_u64s("put_code", puts.clone()),
        opt_u16s("host_index", hosts.clone()),
        strs("table", rows.iter().map(|m| TABLES[m.table as usize])),
        opt_strs(
            "section",
            rows.iter()
                .map(|m| (m.section != NO_SECTION).then(|| SECTIONS[m.section as usize])),
        ),
        strs("city_norm", rows.iter().map(|m| ms.strings.text(m.city))),
        strs(
            "region_norm",
            rows.iter().map(|m| ms.strings.text(m.region)),
        ),
        opt_strs("country", rows.iter().map(|m| country_text(m.country))),
        strs(
            "disambiguation_source",
            rows.iter().map(|m| source_name(m.source)),
        ),
        flags("eligible", outs.iter().map(|o| o.eligible).collect()),
        opt_f32s(
            "own_reliability",
            items
                .iter()
                .map(|(i, _)| (!ms.label(&ms.rows[*i]).is_empty()).then(|| ctx.rho[*i][0]))
                .collect(),
        ),
        opt_f32s(
            "own_reliability_internal",
            items
                .iter()
                .map(|(i, _)| (!ms.label(&ms.rows[*i]).is_empty()).then(|| ctx.rho[*i][1]))
                .collect(),
        ),
        u8s("fold", rows.iter().map(|m| fold(m.orcid) as u8).collect()),
        flags("holdout", rows.iter().map(|m| holdout(m.orcid)).collect()),
        flags(
            "calibration",
            rows.iter().map(|m| calibration(m.orcid)).collect(),
        ),
        u8s(
            "n_candidates",
            outs.iter().map(|o| o.cands.len() as u8).collect(),
        ),
        opt_u32s(
            "top_geonameid",
            outs.iter().map(|o| o.top.map(|t| t.0)).collect(),
        ),
        f32s(
            "p_top",
            outs.iter().map(|o| o.top.map_or(0.0, |t| t.1)).collect(),
        ),
        f32s("p_none", outs.iter().map(|o| o.p_none[0]).collect()),
        f32s("p_other", outs.iter().map(|o| o.p_other[0]).collect()),
        f32s(
            "p_none_internal",
            outs.iter().map(|o| o.p_none[1]).collect(),
        ),
        f32s(
            "p_other_internal",
            outs.iter().map(|o| o.p_other[1]).collect(),
        ),
        opt_f32s("p_none_masked", outs.iter().map(|o| o.pm_none[0]).collect()),
        opt_f32s(
            "p_other_masked",
            outs.iter().map(|o| o.pm_other[0]).collect(),
        ),
        opt_f32s(
            "p_none_masked_internal",
            outs.iter().map(|o| o.pm_none[1]).collect(),
        ),
        opt_f32s(
            "p_other_masked_internal",
            outs.iter().map(|o| o.pm_other[1]).collect(),
        ),
        crate::table::u16s("evidence", outs.iter().map(|o| o.flags).collect()),
    ])?;
    let total: usize = outs.iter().map(|o| o.cands.len()).sum();
    if total == 0 {
        return Ok(());
    }
    let mut c_orcid = Vec::with_capacity(total);
    let mut c_put = Vec::with_capacity(total);
    let mut c_host = Vec::with_capacity(total);
    let mut c_table = Vec::with_capacity(total);
    let mut rank = Vec::with_capacity(total);
    let mut geo = Vec::with_capacity(total);
    let mut p = Vec::with_capacity(total);
    let mut pi = Vec::with_capacity(total);
    let mut pm = Vec::with_capacity(total);
    let mut pmi = Vec::with_capacity(total);
    let mut own = Vec::with_capacity(total);
    let mut fl = Vec::with_capacity(total);
    let mut named = Vec::with_capacity(total);
    let mut agree = Vec::with_capacity(total);
    let mut agree_i = Vec::with_capacity(total);
    let mut agree_m = Vec::with_capacity(total);
    let mut agree_mi = Vec::with_capacity(total);
    let mut prior = Vec::with_capacity(total);
    let mut oa = Vec::with_capacity(total);
    for (k, o) in outs.iter().enumerate() {
        for (r, c) in o.cands.iter().enumerate() {
            c_orcid.push(orcids[k].as_str());
            c_put.push(puts[k]);
            c_host.push(hosts[k]);
            c_table.push(TABLES[rows[k].table as usize]);
            rank.push(r as u8 + 1);
            geo.push(ctx.gaz.ids[c.place as usize]);
            p.push(c.p[0]);
            pi.push(c.p[1]);
            pm.push(c.pm[0]);
            pmi.push(c.pm[1]);
            own.push(c.own);
            fl.push(c.flags);
            named.push(c.named);
            agree.push(c.agree[0]);
            agree_i.push(c.agree[1]);
            agree_m.push(c.agree_m[0]);
            agree_mi.push(c.agree_m[1]);
            prior.push(c.prior);
            oa.push(c.oa);
        }
    }
    cw.push(vec![
        strs("orcid", c_orcid),
        opt_u64s("put_code", c_put),
        opt_u16s("host_index", c_host),
        strs("table", c_table),
        u8s("rank", rank),
        u32s("geonameid", geo),
        f32s("p", p),
        f32s("p_internal", pi),
        opt_f32s("p_masked", pm),
        opt_f32s("p_masked_internal", pmi),
        flags("own", own),
        u8s("name_flags", fl),
        flags("named", named),
        f32s("org_agreement", agree),
        f32s("org_agreement_internal", agree_i),
        f32s("org_agreement_masked", agree_m),
        f32s("org_agreement_masked_internal", agree_mi),
        f32s("prior_share", prior),
        f32s("oa_share", oa),
    ])?;
    Ok(())
}

fn institution_cities(path: &Path) -> Result<HashMap<u64, u32>> {
    let mut out = HashMap::new();
    if !path.exists() {
        return Ok(out);
    }
    scan(path, &["id", "geonames_city_id"], |b| {
        let id = values::<UInt64Type>(b, "id")?;
        let city = texts(b, "geonames_city_id")?;
        for r in 0..b.num_rows() {
            if let Some(g) = text_at(city, r).and_then(|s| s.trim().parse::<u32>().ok()) {
                out.insert(id.value(r), g);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

fn model_json(f: &Fitted) -> Value {
    let mut shares = serde_json::Map::new();
    for g in 0..GROUPS {
        shares.insert(
            Mention::group_name(g),
            json!({"none_share": f.shares[g], "logit_shift": f.model.shift[g]}),
        );
    }
    json!({
        "scorer": f.model.scorer.json(),
        "candidate_inputs": candidate_inputs(),
        "mention_inputs": mention_inputs(),
        "outputs": ["candidate score", "none score", "other score"],
        "temperature": f.model.scorer.temperature,
        "calibration_log_loss": {"before": f.nll.0, "after": f.nll.1, "n": f.calibration_n},
        "epoch_losses": f.losses,
        "org_agreement_rho": f.model.rho,
        "training_none_prior": f.prior,
        "unlabelled_none_prior": shares,
        "samples": f.samples,
        "options": f.options,
        "knocked_out": f.knocked,
        "truth_unlisted": f.other,
    })
}

pub fn run(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let clock = Instant::now();
    let mut timings: BTreeMap<String, f64> = BTreeMap::new();
    let mut t = Instant::now();
    let mut lap = |name: &str, t: &mut Instant| {
        timings.insert(name.to_owned(), t.elapsed().as_secs_f64());
        *t = Instant::now();
    };
    let ror = Ror::load(&o.ror)?;
    let mentions = mention::load(&o.snapshot, &ror, &HashMap::new(), |s| log.line(s))?;
    log.line(&format!("mentions: {}", mentions.rows.len()));
    lap("load_mentions", &mut t);
    let meta = read_meta(&o.out, &mentions)?;
    let keep: HashSet<u32> = ror.locations.iter().flatten().copied().collect();
    let gaz = Gazetteer::load(&o.geonames, &mentions.strings, &|g| keep.contains(&g), true)?;
    log.line(&format!(
        "gazetteer: {} places, {} name keys",
        gaz.ids.len(),
        gaz.by_string.len()
    ));
    let cities = institution_cities(&o.institutions)?;
    let map = |inst: u64, _r: Option<&str>| -> Vec<u32> {
        cities.get(&inst).map(|&g| vec![g]).unwrap_or_default()
    };
    let oa = oa::load(
        &o.evidence,
        &mentions.rows,
        &|m: &Mention| m.table == 0 && m.city != 0,
        o.release,
        &map,
    )?;
    log.line(&format!("openalex city entries: {}", oa.entries.len()));
    let rows = &mentions.rows;
    let empty_org = OrgPost::default();
    let empty_prior = Prior::default();
    let probe = Ctx {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        org: &empty_org,
        oa: &oa,
        prior: &empty_prior,
        rho: &meta.rho,
    };
    let eligible: Vec<bool> = rows.par_iter().map(|m| probe.target(m).is_some()).collect();
    let pick = |f: &(dyn Fn(usize, &Mention) -> bool + Sync), salt: u64| -> (usize, Vec<u32>) {
        let pool: Vec<(u64, u32)> = rows
            .par_iter()
            .enumerate()
            .filter(|(k, m)| f(*k, m))
            .map(|(k, m)| (key_hash(m, salt), k as u32))
            .collect();
        (pool.len(), select(pool, SAMPLE))
    };
    let (pool_size, sample) = pick(&|k, m| eligible[k] && !excluded(m.orcid), SALT_SAMPLE);
    let (un_size, unlabelled) = pick(
        &|k, m| m.city != 0 && !eligible[k] && !excluded(m.orcid),
        SALT_PRIOR,
    );
    let (calib_size, calib) = pick(&|k, m| eligible[k] && calibration(m.orcid), SALT_CALIB);
    let held: Vec<u32> = rows
        .par_iter()
        .enumerate()
        .filter(|(k, m)| eligible[*k] && holdout(m.orcid))
        .map(|(k, _)| k as u32)
        .collect();
    let check: Vec<u32> = {
        let pool: Vec<(u64, u32)> = rows
            .par_iter()
            .enumerate()
            .filter(|(k, m)| m.city != 0 && oa.active[*k] > 0)
            .map(|(k, m)| (key_hash(m, SALT_CHECK), k as u32))
            .collect();
        select(pool, CHECK)
    };
    let mut need: Vec<u32> = sample
        .iter()
        .chain(&unlabelled)
        .chain(&calib)
        .chain(&held)
        .chain(&check)
        .copied()
        .collect();
    need.par_sort_unstable();
    need.dedup();
    log.line(&format!(
        "eligible pool {pool_size}, sample {}; unlabelled pool {un_size}, sample {}; calibration pool {calib_size}, sample {}; held out {}; mentions needing org posteriors {}",
        sample.len(),
        unlabelled.len(),
        calib.len(),
        held.len(),
        need.len()
    ));
    let mut tuples: Vec<PriorTuple> = Vec::new();
    let mut org = OrgPost::default();
    let mut org_rows = 0u64;
    stream(&o.out, &meta.counts, &ror, |range, post| {
        org_rows += post.entries.len() as u64;
        tuples.extend(prior_tuples(&mentions, &ror, &gaz, range.clone(), post));
        let a = need.partition_point(|&x| (x as usize) < range.start);
        let b = need.partition_point(|&x| (x as usize) < range.end);
        for &i in &need[a..b] {
            org.push(i as usize, post.of(i as usize));
        }
        Ok(())
    })?;
    let prior = Prior::from_tuples(tuples);
    log.line(&format!(
        "org candidates: {org_rows}, kept for samples {}; city prior: {} keys, {} entries",
        org.entries.len(),
        prior.index.len(),
        prior.entries.len()
    ));
    lap("load_evidence", &mut t);
    let ctx = Ctx {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        org: &org,
        oa: &oa,
        prior: &prior,
        rho: &meta.rho,
    };
    let fitted: Vec<Fitted> = (0..2)
        .map(|v| fit(&ctx, &sample, &calib, &unlabelled, v, &log))
        .collect();
    lap("fit", &mut t);
    let models: [Model; 2] = [fitted[0].model.clone(), fitted[1].model.clone()];
    let eval = evaluate(&ctx, &models, &held);
    log.line(&format!(
        "held out (reliability-weighted): full acc {:.4} ece {:.4}; internal acc {:.4} ece {:.4}",
        eval.weighted[0].all.accuracy(),
        eval.weighted[0].all.ece(),
        eval.weighted[1].all.accuracy(),
        eval.weighted[1].all.ece(),
    ));
    let (same, full_changed) = {
        let empty = Oa::empty(rows.len());
        let hidden = Ctx { oa: &empty, ..ctx };
        check
            .par_iter()
            .map(|&i| {
                let a = infer(&ctx, &models, i as usize);
                let b = infer(&hidden, &models, i as usize);
                (
                    usize::from(a.as_ref().map(internal_part) == b.as_ref().map(internal_part)),
                    usize::from(a != b),
                )
            })
            .reduce(|| (0, 0), |x, y| (x.0 + y.0, x.1 + y.1))
    };
    let c3 = json!({
        "mentions": check.len(),
        "internal_identical": same,
        "full_changed": full_changed,
        "passed": same == check.len(),
    });
    log.line(&format!("openalex check: {c3}"));
    lap("evaluate", &mut t);
    let base = Ctx {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        org: &empty_org,
        oa: &oa,
        prior: &prior,
        rho: &meta.rho,
    };
    drop(org);
    let mut mw = Writer::new(&o.out.join("place_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("place_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut coverage_internal = Coverage::default();
    let mut deviation = 0.0f64;
    stream(&o.out, &meta.counts, &ror, |range, post| {
        let chunk = Ctx { org: post, ..base };
        let items: Vec<(usize, Out)> = range
            .into_par_iter()
            .filter_map(|i| infer(&chunk, &models, i).map(|o| (i, o)))
            .collect();
        for (i, out) in &items {
            let m = &rows[*i];
            coverage.add(m, out.eligible, out.top.map_or(0.0, |x| x.1), out.p_none[0]);
            let ti = out.cands.iter().map(|c| c.p[1]).fold(0.0f32, f32::max);
            coverage_internal.add(m, out.eligible, ti, out.p_none[1]);
            deviation = deviation.max(out.deviation);
        }
        write_chunk(&chunk, &items, &mut mw, &mut cw)
    })?;
    let mention_rows = mw.finish()?;
    let candidate_rows = cw.finish()?;
    lap("infer_write", &mut t);
    let kinds = ["by_group", "by_source"];
    let c2 = crate::align::exclusion_counts(
        rows,
        &[
            ("training_sample", sample.as_slice()),
            ("unlabelled_sample", unlabelled.as_slice()),
        ],
    );
    write_json(
        &o.out.join("place_model.json"),
        &json!({
            "release": o.release_name,
            "open_end_year": o.release,
            "scheme": {
                "target": "the own id resolves to one active ROR record with a single location whose GeoNames names include the stated city; the label is weighted by the id's learned reliability from the organisation model (full or internal)",
                "scorer": format!("each place gets a score from an MLP with two hidden layers of {} relu units over generic inputs (candidate_inputs); none and other get scores from an MLP with two hidden layers of {} units over mention-level summaries; listwise softmax, Adam with a fixed seed, {EPOCHS} epochs", crate::mlp::HIDDEN, crate::mlp::SMALL),
                "org_agreement": "the scorer sees the organisation agreement of the masked organisation posterior (p_masked where the mention has an own id, p otherwise), for the full and the internal organisation output respectively; at inference a mention with an own id also takes the unmasked agreement as evidence with a reliability fitted by EM on the training sample",
                "folds": "the city-string prior is cross-fitted like the form share: a contributing mention uses only the other folds",
                "holdout": "same held-out and calibration persons as the organisation model; both are left out of the city-string prior and every fit; the calibration fold fits one temperature per model",
                "knockout": format!("1/{KNOCKOUT} of training mentions lose their true place and target none; a truth that retrieval misses targets other"),
                "prior_shift": "EM on mentions that are not eligible re-estimates the none prior per table and section after the temperature",
                "keep": format!("each model keeps at most {KEEP} places by named + masked agreement + prior + OpenAlex share (full) + log population / 16, then adds the places of the own id's records at inference; the internal model draws only on GeoNames names and internal organisation probabilities, without OpenAlex; place_candidates holds the union, a place outside a model's set has p 0 there"),
                "masked_columns": "p_masked and the masked none and other columns are the scorer's posteriors without the own-id evidence, for mentions with an own id",
            },
            "sizes": {
                "mentions": mention_rows,
                "candidates": candidate_rows,
                "org_candidates_read": org_rows,
                "eligible_pool": pool_size,
                "unlabelled_pool": un_size,
                "calibration_pool": calib_size,
                "training_sample": sample.len(),
                "unlabelled_sample": unlabelled.len(),
                "calibration_sample": calib.len(),
                "held_out": held.len(),
            },
            "full": model_json(&fitted[0]),
            "internal": model_json(&fitted[1]),
            "metrics": {
                "held_out_full": eval.weighted[0].json(&kinds),
                "held_out_internal": eval.weighted[1].json(&kinds),
                "held_out_ror_picked_full": eval.picked[0].json(&kinds),
                "held_out_ror_picked_internal": eval.picked[1].json(&kinds),
                "coverage_full": coverage.json(),
                "coverage_internal": coverage_internal.json(),
            },
            "checks": {
                "c1_max_abs_sum_minus_one": deviation,
                "c2_excluded_persons": c2,
                "c2_city_prior_excluded_contributors": prior.excluded_contributors,
                "c3_openalex_hidden": c3,
            },
            "residuals": o.residuals,
            "timings": timings,
            "seconds": clock.elapsed().as_secs_f64(),
        }),
    )?;
    log.line(&format!(
        "done: {mention_rows} place mentions, {candidate_rows} candidates"
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn place_probabilities_sum_to_one_with_and_without_shift_and_evidence() {
        let gaz = Gazetteer {
            ids: vec![10, 20],
            country: vec![1, 1],
            admin1: vec![0, 0],
            class: vec![0, 1],
            population: vec![1000, 10],
            ..Gazetteer::default()
        };
        let b = PBuilt {
            cands: vec![
                PCand {
                    place: 0,
                    flags: MAIN,
                    named: true,
                    agree: 0.75,
                    agree_m: 0.5,
                    keep: true,
                    ..PCand::default()
                },
                PCand {
                    place: 1,
                    named: true,
                    agree: 0.5,
                    agree_m: 0.25,
                    own: true,
                    ..PCand::default()
                },
            ],
            names: 2,
            ..PBuilt::default()
        };
        let m = Mention {
            city: 1,
            ..Mention::default()
        };
        let a = agreement(&b);
        assert!((a.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let mut scorer = Scorer::new(DC, DM, 3);
        for (k, p) in scorer.cand.params.iter_mut().enumerate() {
            *p += (k % 7) as f32 / 64.0;
        }
        let model = Model {
            scorer,
            rho: 0.75,
            shift: [0.25; GROUPS],
            internal: false,
        };
        let mut w = Work::default();
        let mut feats = Vec::new();
        for shifted in [false, true] {
            for evidence in [false, true] {
                let post = posterior(&b, &m, &gaz, &model, shifted, evidence, &mut w, &mut feats);
                assert_eq!(post.p.len(), 4);
                assert!((post.p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
                assert!((post.masked.iter().sum::<f64>() - 1.0).abs() < 1e-9);
                assert_eq!(post.masked[1], 0.0);
            }
        }
    }

    #[test]
    fn streamed_org_posteriors_line_up_with_mentions() {
        let mut post = OrgPost::default();
        post.push(3, &[OrgEntry::default(); 2]);
        post.push(7, &[]);
        post.push(
            9,
            &[OrgEntry {
                ror: 5,
                ..OrgEntry::default()
            }],
        );
        assert_eq!(post.of(3).len(), 2);
        assert!(post.of(7).is_empty());
        assert!(post.of(8).is_empty());
        assert_eq!(post.of(9)[0].ror, 5);
    }
}
