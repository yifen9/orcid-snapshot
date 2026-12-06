use crate::align::{
    Coverage, KNOCKOUT, SAMPLE, TOP_COUNTRIES, distinct, metric_keys, select, source_name,
};
use crate::geo::{COLLOQUIAL, Gazetteer, HISTORIC, MAIN, PREFERRED, SHORT};
use crate::io::{Log, write_json};
use crate::logit::{self, Data, Fit, Groups, Sparse, softmax};
use crate::mention::{
    self, GROUPS, Mention, Mentions, NO_HOST, NO_PUT, NO_SECTION, SECTIONS, TABLES, fold, holdout,
    key_hash,
};
use crate::oa::{self, Oa};
use crate::ror::{Ror, country_text};
use crate::table::{
    Writer, f32s, flags, opt_strs, opt_u16s, opt_u32s, opt_u64s, scan, strs, text_at, texts, u8s,
    u32s, values,
};
use anyhow::{Result, bail};
use arrow_array::Array;
use arrow_array::types::{Float32Type, UInt8Type, UInt16Type, UInt64Type};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const KEEP: usize = 16;
const CHUNK: usize = 1 << 20;
const LAMBDA: f64 = 1.0 / 65536.0;
const FLOOR: f32 = 1.0 / 64.0;
const SALT_SAMPLE: u64 = 8;
const SALT_KNOCK: u64 = 16;
const SALT_PRIOR: u64 = 32;

const P_FLAGS: usize = 0;
const P_NAMED: usize = 5;
const P_NAMES: usize = 6;
const P_CLASS_A: usize = 7;
const P_POP: usize = 8;
const P_PRIOR: usize = 9;
const P_LOGPRIOR: usize = 10;
const P_UNSEEN: usize = 11;
const P_OA: usize = 12;
const P_LOGOA: usize = 13;
const P_REGION: usize = 14;
const P_REGION_MISS: usize = 15;
const P_NONE: usize = 16;
const P_NONE_NAMED: usize = P_NONE + GROUPS;
const P_NONE_PRIOR: usize = P_NONE_NAMED + 1;
const P_NONE_OA: usize = P_NONE_PRIOR + 1;
pub const DIM: usize = P_NONE_OA + 1;

pub const E_NAMES: u16 = 1;
pub const E_ORG: u16 = 2;
pub const E_PRIOR: u16 = 4;
pub const E_OA: u16 = 8;
pub const E_TRUNCATED: u16 = 16;
pub const E_REGION: u16 = 32;

pub fn feature_names() -> Vec<String> {
    let mut n: Vec<String> = [
        "name_main",
        "name_preferred",
        "name_historic",
        "name_colloquial",
        "name_short",
        "named",
        "log_name_candidates",
        "class_a",
        "log_population_over_16",
        "prior_share",
        "log_prior_share",
        "prior_unseen_x_log_n",
        "oa_share",
        "log_oa_share",
        "region_matches_admin1",
        "region_stated_no_match",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for g in 0..GROUPS {
        n.push(format!("none_{}", Mention::group_name(g)));
    }
    n.extend(
        ["none_named", "none_log_prior_n", "none_oa_present"]
            .iter()
            .map(|s| s.to_string()),
    );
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
    pub log: PathBuf,
}

#[derive(Default)]
pub struct OrgPost {
    pub start: Vec<u64>,
    pub entries: Vec<(u32, f32, f32)>,
}

impl OrgPost {
    pub fn of(&self, m: usize) -> &[(u32, f32, f32)] {
        &self.entries[self.start[m] as usize..self.start[m + 1] as usize]
    }
}

fn read_org(dir: &Path, ms: &Mentions, ror: &Ror) -> Result<OrgPost> {
    let mut counts: Vec<u8> = Vec::with_capacity(ms.rows.len());
    let mut bad = 0u64;
    scan(
        &dir.join("org_mentions.parquet"),
        &["orcid", "put_code", "host_index", "n_candidates"],
        |b| {
            let orcid = texts(b, "orcid")?;
            let put = values::<UInt64Type>(b, "put_code")?;
            let host = values::<UInt16Type>(b, "host_index")?;
            let n = values::<UInt8Type>(b, "n_candidates")?;
            for r in 0..b.num_rows() {
                let k = counts.len();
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
                counts.push(n.value(r));
            }
            Ok(())
        },
    )?;
    if counts.len() != ms.rows.len() || bad > 0 {
        bail!(
            "org_mentions does not line up with the mentions ({} rows, {bad} mismatches)",
            counts.len()
        );
    }
    let mut post = OrgPost {
        start: Vec::with_capacity(counts.len() + 1),
        entries: Vec::new(),
    };
    let mut acc = 0u64;
    post.start.push(0);
    for c in &counts {
        acc += u64::from(*c);
        post.start.push(acc);
    }
    post.entries.reserve(acc as usize);
    scan(
        &dir.join("org_candidates.parquet"),
        &["ror", "p", "p_internal"],
        |b| {
            let id = texts(b, "ror")?;
            let p = values::<Float32Type>(b, "p")?;
            let pi = values::<Float32Type>(b, "p_internal")?;
            for r in 0..b.num_rows() {
                let idx = ror.index(id.value(r)).unwrap_or(u32::MAX);
                post.entries.push((idx, p.value(r), pi.value(r)));
            }
            Ok(())
        },
    )?;
    if post.entries.len() as u64 != acc {
        bail!("org_candidates does not line up with org_mentions");
    }
    Ok(post)
}

#[derive(Default)]
pub struct Prior {
    pub index: HashMap<u64, (u64, u64)>,
    pub entries: Vec<(u32, [f32; 8])>,
}

fn prior_key(city: u32, cc: u16) -> u64 {
    (u64::from(city) << 16) | u64::from(cc)
}

impl Prior {
    pub fn build(ctx: &Ctx) -> Self {
        let rows = &ctx.mentions.rows;
        let mut tuples: Vec<(u64, u32, u8, f32, f32)> = (0..rows.len())
            .into_par_iter()
            .flat_map_iter(|i| {
                let m = &rows[i];
                let mut out = Vec::new();
                if m.city == 0 || holdout(m.orcid) {
                    return out;
                }
                let k = fold(m.orcid) as u8;
                for &(r, p, pi) in ctx.org.of(i) {
                    if r == u32::MAX {
                        continue;
                    }
                    for &g in &ctx.ror.locations[r as usize] {
                        if ctx.gaz.names_of(g).binary_search(&m.city).is_ok()
                            && let Some(place) = ctx.gaz.index(g)
                        {
                            out.push((prior_key(m.city, m.country), place as u32, k, p, pi));
                        }
                    }
                }
                out
            })
            .collect();
        tuples.par_sort_unstable_by(|a, b| {
            (a.0, a.1, a.2)
                .cmp(&(b.0, b.1, b.2))
                .then(a.3.total_cmp(&b.3))
                .then(a.4.total_cmp(&b.4))
        });
        let mut prior = Prior::default();
        let mut prev: Option<(u64, u32)> = None;
        for &(key, place, k, p, pi) in &tuples {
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

#[derive(Clone, Debug, Default)]
pub struct PCand {
    pub place: u32,
    pub flags: u8,
    pub named: bool,
    pub agree: [f32; 2],
    pub oa: f32,
    pub prior: [f32; 2],
    pub region: bool,
    pub src: [bool; 2],
    pub sel: [bool; 2],
}

#[derive(Clone, Debug, Default)]
pub struct PBuilt {
    pub cands: Vec<PCand>,
    pub names: usize,
    pub prior_n: [f32; 2],
    pub has_oa: bool,
    pub truncated: bool,
}

pub struct Ctx<'a> {
    pub mentions: &'a Mentions,
    pub ror: &'a Ror,
    pub gaz: &'a Gazetteer,
    pub org: &'a OrgPost,
    pub oa: &'a Oa,
    pub prior: &'a Prior,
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

    pub fn build(&self, idx: usize) -> PBuilt {
        let m = &self.mentions.rows[idx];
        let mut b = PBuilt::default();
        let mut cands: Vec<PCand> = Vec::new();
        if m.city == 0 {
            return b;
        }
        if m.country != 0 {
            let list = self.gaz.candidates(m.city, m.country);
            b.names = list.len();
            for &(p, f) in list {
                let c = slot(&mut cands, p);
                c.flags = f;
                c.named = true;
                c.src = [true; 2];
            }
        }
        for &(r, p, pi) in self.org.of(idx) {
            if r == u32::MAX {
                continue;
            }
            let locs = &self.ror.locations[r as usize];
            let share = 1.0 / locs.len().max(1) as f32;
            for &g in locs {
                if let Some(place) = self.gaz.index(g) {
                    let c = slot(&mut cands, place as u32);
                    c.agree[0] += p * share;
                    c.agree[1] += pi * share;
                    c.src[0] |= p > 0.0;
                    c.src[1] |= pi > 0.0;
                }
            }
        }
        let exclude = (!holdout(m.orcid)).then(|| fold(m.orcid));
        let (n, shares) = self.prior.of(m.city, m.country, exclude);
        b.prior_n = n;
        for (p, s) in shares {
            if let Some(c) = cands.iter_mut().find(|c| c.place == p) {
                c.prior = s;
            }
        }
        if m.table == 0 {
            b.has_oa = self.oa.active[idx] > 0;
            for &(g, s) in self.oa.of(idx) {
                if let Some(place) = self.gaz.index(g)
                    && let Some(c) = cands.iter_mut().find(|c| c.place == place as u32)
                {
                    c.oa = s;
                }
            }
        }
        let gaz = self.gaz;
        let pop = |c: &PCand| (1.0 + gaz.population[c.place as usize].max(0) as f32).ln() / 16.0;
        let named = |c: &PCand| f32::from(u8::from(c.named));
        let mut cut = false;
        for v in 0..2 {
            let score = |c: &PCand| -> f32 {
                named(c) + c.agree[v] + c.prior[v] + if v == 0 { c.oa } else { 0.0 } + pop(c)
            };
            let mut order: Vec<usize> = (0..cands.len()).filter(|&k| cands[k].src[v]).collect();
            order.sort_by(|&a, &x| {
                score(&cands[x])
                    .total_cmp(&score(&cands[a]))
                    .then(cands[a].place.cmp(&cands[x].place))
            });
            cut |= order.len() > KEEP;
            for &k in order.iter().take(KEEP) {
                cands[k].sel[v] = true;
            }
        }
        b.truncated = cut;
        cands.retain(|c| c.sel[0] || c.sel[1]);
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

pub fn options(b: &PBuilt, m: &Mention, gaz: &Gazetteer, internal: bool) -> Vec<Sparse> {
    let v = usize::from(internal);
    let g = m.group();
    let mut out: Vec<Sparse> = Vec::with_capacity(b.cands.len() + 1);
    let ln_n = (1.0 + b.prior_n[v]).ln();
    for c in b.cands.iter().filter(|c| c.sel[v]) {
        let mut x: Sparse = Vec::with_capacity(16);
        let f = |i: usize, v: f32| (i as u16, v);
        for (k, bit) in [MAIN, PREFERRED, HISTORIC, COLLOQUIAL, SHORT]
            .iter()
            .enumerate()
        {
            if c.flags & bit != 0 {
                x.push(f(P_FLAGS + k, 1.0));
            }
        }
        if c.named {
            x.push(f(P_NAMED, 1.0));
            x.push(f(P_NAMES, (b.names as f32).ln()));
        }
        let p = c.place as usize;
        if gaz.class[p] == 1 {
            x.push(f(P_CLASS_A, 1.0));
        }
        x.push(f(
            P_POP,
            (1.0 + gaz.population[p].max(0) as f32).ln() / 16.0,
        ));
        if b.prior_n[v] > 0.0 {
            x.push(f(P_PRIOR, c.prior[v]));
            x.push(f(P_LOGPRIOR, (c.prior[v] + FLOOR).ln()));
            if c.prior[v] == 0.0 {
                x.push(f(P_UNSEEN, ln_n));
            }
        }
        if !internal && b.has_oa {
            x.push(f(P_OA, c.oa));
            x.push(f(P_LOGOA, (c.oa + FLOOR).ln()));
        }
        if c.region {
            x.push(f(P_REGION, 1.0));
        } else if m.region != 0 {
            x.push(f(P_REGION_MISS, 1.0));
        }
        out.push(x);
    }
    let mut none: Sparse = vec![((P_NONE + g) as u16, 1.0), (P_NONE_PRIOR as u16, ln_n)];
    if b.names > 0 {
        none.push((P_NONE_NAMED as u16, 1.0));
    }
    if !internal && b.has_oa {
        none.push((P_NONE_OA as u16, 1.0));
    }
    out.push(none);
    out
}

pub fn agreement(b: &PBuilt, internal: bool) -> Vec<f64> {
    let v = usize::from(internal);
    let mut a: Vec<f64> = b
        .cands
        .iter()
        .filter(|c| c.sel[v])
        .map(|c| f64::from(c.agree[v]))
        .collect();
    let s: f64 = a.iter().sum();
    let scale = if s > 1.0 { 1.0 / s } else { 1.0 };
    for x in a.iter_mut() {
        *x *= scale;
    }
    a.push((1.0 - s * scale).max(0.0));
    a
}

pub struct Model {
    pub weights: Vec<f64>,
    pub rho: f64,
    pub shift: [f64; GROUPS],
}

pub fn posterior(
    b: &PBuilt,
    m: &Mention,
    gaz: &Gazetteer,
    model: &Model,
    internal: bool,
    labelled: bool,
    with_org: bool,
) -> Vec<f64> {
    let opts = options(b, m, gaz, internal);
    let mut u = crate::align::utilities(&opts, &model.weights);
    if !labelled {
        let k = u.len() - 1;
        u[k] += model.shift[m.group()];
    }
    softmax(&mut u);
    if with_org {
        logit::evidence_posterior(&mut u, &agreement(b, internal), model.rho);
    }
    u
}

pub fn selected(b: &PBuilt, internal: bool) -> Vec<usize> {
    let v = usize::from(internal);
    (0..b.cands.len()).filter(|&k| b.cands[k].sel[v]).collect()
}

pub fn training_target(b: &mut PBuilt, truth: u32, knock: bool, internal: bool) -> usize {
    if knock {
        b.cands.retain(|c| c.place != truth);
    }
    let listed = selected(b, internal);
    if knock {
        return listed.len();
    }
    listed
        .iter()
        .position(|&k| b.cands[k].place == truth)
        .unwrap_or(listed.len())
}

struct Trained {
    fit: Fit,
    rho: f64,
    prior: f64,
    shift: [f64; GROUPS],
    shares: [f64; GROUPS],
    unlisted: usize,
}

fn train(ctx: &Ctx, sample: &[u32], internal: bool, log: &Log) -> Trained {
    let rows = &ctx.mentions.rows;
    let parts: Vec<(Data, usize, usize)> = sample
        .par_chunks(1 << 16)
        .map(|chunk| {
            let mut d = Data::new();
            let mut knocked = 0;
            let mut unlisted = 0;
            for &i in chunk {
                let m = &rows[i as usize];
                let Some(truth) = ctx.target(m) else {
                    continue;
                };
                let knock = key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT);
                let mut b = ctx.build(i as usize);
                let t = training_target(&mut b, truth, knock, internal);
                if !knock && t == selected(&b, internal).len() {
                    unlisted += 1;
                }
                knocked += usize::from(knock);
                d.push(&options(&b, m, ctx.gaz, internal), t);
            }
            (d, knocked, unlisted)
        })
        .collect();
    let mut data = Data::new();
    let mut knocked = 0;
    let mut unlisted = 0;
    for (d, k, u) in parts {
        data.append(d);
        knocked += k;
        unlisted += u;
    }
    log.line(&format!(
        "place {} model: {} samples, {} options, {knocked} knocked out, {unlisted} unlisted",
        if internal { "internal" } else { "full" },
        data.len(),
        data.options()
    ));
    let fit = logit::fit(&data, DIM, LAMBDA);
    log.line(&format!(
        "fit: loss {:.5} after {} iterations",
        fit.loss, fit.iterations
    ));
    let used: Vec<u32> = sample
        .iter()
        .copied()
        .filter(|&i| ctx.target(&rows[i as usize]).is_some())
        .collect();
    let evidence: Vec<(f64, f64)> = (0..data.len())
        .into_par_iter()
        .filter(|&s| !key_hash(&rows[used[s] as usize], SALT_KNOCK).is_multiple_of(KNOCKOUT))
        .map(|s| {
            let p = data.probabilities(s, &fit.weights);
            let b = ctx.build(used[s] as usize);
            let a = agreement(&b, internal);
            let dot: f64 = p.iter().zip(&a).map(|(x, y)| x * y).sum();
            (dot, 1.0 / p.len() as f64)
        })
        .collect();
    let rho = logit::em_reliability(&evidence);
    Trained {
        fit,
        rho,
        prior: knocked as f64 / data.len().max(1) as f64,
        shift: [0.0; GROUPS],
        shares: [0.0; GROUPS],
        unlisted,
    }
}

fn reestimate_prior(ctx: &Ctx, unlabelled: &[u32], t: &mut Trained, internal: bool) {
    let rows = &ctx.mentions.rows;
    let model = Model {
        weights: t.fit.weights.clone(),
        rho: t.rho,
        shift: [0.0; GROUPS],
    };
    let p: Vec<(usize, f64)> = unlabelled
        .par_iter()
        .map(|&i| {
            let m = &rows[i as usize];
            let b = ctx.build(i as usize);
            let post = posterior(&b, m, ctx.gaz, &model, internal, true, false);
            (m.group(), post[post.len() - 1])
        })
        .collect();
    for g in 0..GROUPS {
        let list: Vec<f64> = p.iter().filter(|x| x.0 == g).map(|x| x.1).collect();
        if list.is_empty() {
            continue;
        }
        let (pi, shift) = logit::em_prior(&list, t.prior);
        t.shares[g] = pi;
        t.shift[g] = shift;
    }
}

#[derive(Clone, Default)]
struct Eval {
    full: Groups,
    internal: Groups,
}

fn evaluate(ctx: &Ctx, models: &[Model; 2], held: &[u32]) -> Eval {
    let rows = &ctx.mentions.rows;
    held.par_chunks(1 << 12)
        .map(|chunk| {
            let mut e = Eval::default();
            for &i in chunk {
                let m = &rows[i as usize];
                let Some(truth) = ctx.target(m) else {
                    continue;
                };
                let keys = metric_keys(m);
                let b = ctx.build(i as usize);
                for (v, model) in models.iter().enumerate() {
                    let pos = selected(&b, v == 1)
                        .iter()
                        .position(|&k| b.cands[k].place == truth);
                    let p = posterior(&b, m, ctx.gaz, model, v == 1, true, false);
                    let p_truth = pos.map_or(0.0, |j| p[j]);
                    let (top, p_top) = p
                        .iter()
                        .enumerate()
                        .fold((0, -1.0), |a, (j, &x)| if x > a.1 { (j, x) } else { a });
                    let g = if v == 0 { &mut e.full } else { &mut e.internal };
                    g.add(&keys, p_top, pos == Some(top), p_truth);
                }
            }
            e
        })
        .reduce(Eval::default, |a, b| Eval {
            full: a.full.merge(b.full),
            internal: a.internal.merge(b.internal),
        })
}

type Row = (u32, f32, f32, u8, bool, f32, f32, f32, f32);

struct Out {
    cands: Vec<Row>,
    p_none: [f32; 2],
    top: Option<(u32, f32)>,
    flags: u16,
    eligible: bool,
}

fn infer(ctx: &Ctx, models: &[Model; 2], idx: usize) -> Option<Out> {
    let m = &ctx.mentions.rows[idx];
    if m.city == 0 {
        return None;
    }
    let eligible = ctx.target(m).is_some();
    let b = ctx.build(idx);
    let full = posterior(&b, m, ctx.gaz, &models[0], false, eligible, true);
    let internal = posterior(&b, m, ctx.gaz, &models[1], true, eligible, true);
    let mut p = [vec![0.0f32; b.cands.len()], vec![0.0f32; b.cands.len()]];
    for (v, post) in [&full, &internal].iter().enumerate() {
        for (j, &c) in selected(&b, v == 1).iter().enumerate() {
            p[v][c] = post[j] as f32;
        }
    }
    let mut cands: Vec<_> = b
        .cands
        .iter()
        .enumerate()
        .map(|(j, c)| {
            (
                ctx.gaz.ids[c.place as usize],
                p[0][j],
                p[1][j],
                c.flags,
                c.named,
                c.agree[0],
                c.agree[1],
                c.prior[0],
                c.oa,
            )
        })
        .collect();
    cands.sort_by(|a, x| {
        x.1.total_cmp(&a.1)
            .then(x.2.total_cmp(&a.2))
            .then(a.0.cmp(&x.0))
    });
    let mut flags = 0u16;
    if b.names > 0 {
        flags |= E_NAMES;
    }
    if b.cands.iter().any(|c| c.agree[0] > 0.0) {
        flags |= E_ORG;
    }
    if b.prior_n[0] > 0.0 {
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
    Some(Out {
        top: cands.first().filter(|c| c.1 > 0.0).map(|c| (c.0, c.1)),
        cands,
        p_none: [
            full[full.len() - 1] as f32,
            internal[internal.len() - 1] as f32,
        ],
        flags,
        eligible,
    })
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
        u8s("fold", rows.iter().map(|m| fold(m.orcid) as u8).collect()),
        flags("holdout", rows.iter().map(|m| holdout(m.orcid)).collect()),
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
        f32s(
            "p_none_internal",
            outs.iter().map(|o| o.p_none[1]).collect(),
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
    let mut fl = Vec::with_capacity(total);
    let mut named = Vec::with_capacity(total);
    let mut agree = Vec::with_capacity(total);
    let mut agree_i = Vec::with_capacity(total);
    let mut prior = Vec::with_capacity(total);
    let mut oa = Vec::with_capacity(total);
    for (k, o) in outs.iter().enumerate() {
        for (r, c) in o.cands.iter().enumerate() {
            c_orcid.push(orcids[k].as_str());
            c_put.push(puts[k]);
            c_host.push(hosts[k]);
            c_table.push(TABLES[rows[k].table as usize]);
            rank.push(r as u8 + 1);
            geo.push(c.0);
            p.push(c.1);
            pi.push(c.2);
            fl.push(c.3);
            named.push(c.4);
            agree.push(c.5);
            agree_i.push(c.6);
            prior.push(c.7);
            oa.push(c.8);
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
        u8s("name_flags", fl),
        flags("named", named),
        f32s("org_agreement", agree),
        f32s("org_agreement_internal", agree_i),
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
    let mentions = mention::load(&o.snapshot, &ror, |s| log.line(s))?;
    log.line(&format!("mentions: {}", mentions.rows.len()));
    lap("load_mentions", &mut t);
    let org = read_org(&o.out, &mentions, &ror)?;
    log.line(&format!("org candidates: {}", org.entries.len()));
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
    let empty = Prior::default();
    let pre = Ctx {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        org: &org,
        oa: &oa,
        prior: &empty,
    };
    let prior = Prior::build(&pre);
    log.line(&format!(
        "city prior: {} keys, {} entries",
        prior.index.len(),
        prior.entries.len()
    ));
    lap("load_evidence", &mut t);
    let ctx = Ctx {
        prior: &prior,
        ..pre
    };
    let rows = &mentions.rows;
    let eligible: Vec<bool> = rows.par_iter().map(|m| ctx.target(m).is_some()).collect();
    let pool: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(k, m)| eligible[*k] && !holdout(m.orcid))
        .map(|(k, m)| (key_hash(m, SALT_SAMPLE), k as u32))
        .collect();
    let pool_size = pool.len();
    let sample = select(pool, SAMPLE);
    let un_pool: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(k, m)| m.city != 0 && !eligible[*k] && !holdout(m.orcid))
        .map(|(k, m)| (key_hash(m, SALT_PRIOR), k as u32))
        .collect();
    let un_size = un_pool.len();
    let unlabelled = select(un_pool, SAMPLE);
    let held: Vec<u32> = rows
        .par_iter()
        .enumerate()
        .filter(|(k, m)| eligible[*k] && holdout(m.orcid))
        .map(|(k, _)| k as u32)
        .collect();
    log.line(&format!(
        "eligible pool {pool_size}, unlabelled pool {un_size}, held out {}",
        held.len()
    ));
    let mut trained = Vec::new();
    for internal in [false, true] {
        let mut tr = train(&ctx, &sample, internal, &log);
        reestimate_prior(&ctx, &unlabelled, &mut tr, internal);
        log.line(&format!(
            "rho {:.4}, none prior {:.4} -> {:?}",
            tr.rho, tr.prior, tr.shares
        ));
        trained.push(tr);
    }
    lap("fit", &mut t);
    let models: [Model; 2] = [0, 1].map(|k| Model {
        weights: trained[k].fit.weights.clone(),
        rho: trained[k].rho,
        shift: trained[k].shift,
    });
    let eval = evaluate(&ctx, &models, &held);
    let held_distinct = distinct(&held, |i| {
        let m = &rows[i as usize];
        (m.orcid, m.form, m.city)
    });
    let eval_distinct = evaluate(&ctx, &models, &held_distinct);
    log.line(&format!(
        "held out: full acc {:.4} ece {:.4}; internal acc {:.4} ece {:.4}",
        eval.full.all.correct as f64 / eval.full.all.n.max(1) as f64,
        eval.full.all.ece(),
        eval.internal.all.correct as f64 / eval.internal.all.n.max(1) as f64,
        eval.internal.all.ece(),
    ));
    lap("evaluate", &mut t);
    let mut mw = Writer::new(&o.out.join("place_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("place_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut coverage_internal = Coverage::default();
    for start in (0..rows.len()).step_by(CHUNK) {
        let range = start..(start + CHUNK).min(rows.len());
        let items: Vec<(usize, Out)> = range
            .into_par_iter()
            .filter_map(|i| infer(&ctx, &models, i).map(|o| (i, o)))
            .collect();
        for (i, out) in &items {
            let m = &rows[*i];
            coverage.add(m, out.eligible, out.top.map_or(0.0, |x| x.1), out.p_none[0]);
            let ti = out.cands.iter().map(|c| c.2).fold(0.0f32, f32::max);
            coverage_internal.add(m, out.eligible, ti, out.p_none[1]);
        }
        write_chunk(&ctx, &items, &mut mw, &mut cw)?;
    }
    let mention_rows = mw.finish()?;
    let candidate_rows = cw.finish()?;
    lap("infer_write", &mut t);
    let names = feature_names();
    let model_json = |k: usize| -> Value {
        let tr = &trained[k];
        let mut w = serde_json::Map::new();
        for (n, v) in names.iter().zip(&tr.fit.weights) {
            w.insert(n.clone(), json!(v));
        }
        let mut shares = serde_json::Map::new();
        for g in 0..GROUPS {
            shares.insert(
                Mention::group_name(g),
                json!({"none_share": tr.shares[g], "logit_shift": tr.shift[g]}),
            );
        }
        json!({
            "weights": w,
            "org_rho": tr.rho,
            "training_none_prior": tr.prior,
            "unlabelled_none_prior": shares,
            "loss": tr.fit.loss,
            "iterations": tr.fit.iterations,
            "samples": tr.fit.samples,
            "options": tr.fit.options,
            "target_unlisted": tr.unlisted,
        })
    };
    let kinds = ["by_group", "by_source", "by_country"];
    write_json(
        &o.out.join("place_model.json"),
        &json!({
            "release": o.release_name,
            "open_end_year": o.release,
            "scheme": {
                "target": "own id resolves to one trusted active ROR record with a single location whose GeoNames names include the stated city",
                "folds": "city-string prior is cross-fitted like the form share: a non-held-out mention uses only the other folds",
                "holdout": "same persons as the organisation model; their mentions are left out of the city-string prior",
                "knockout": format!("1/{KNOCKOUT}"),
                "keep": format!("each model keeps at most {KEEP} named places; the internal model draws only on GeoNames names and organisation candidates with internal probability, without OpenAlex scores; place_candidates holds the union, a place outside a model's set has p 0 there"),
                "lambda": LAMBDA,
            },
            "sizes": {
                "mentions": mention_rows,
                "candidates": candidate_rows,
                "eligible_pool": pool_size,
                "unlabelled_pool": un_size,
                "training_sample": sample.len(),
                "unlabelled_sample": unlabelled.len(),
                "held_out": held.len(),
                "held_out_distinct": held_distinct.len(),
            },
            "full": model_json(0),
            "internal": model_json(1),
            "metrics": {
                "held_out_full": eval.full.json(&kinds, TOP_COUNTRIES),
                "held_out_internal": eval.internal.json(&kinds, TOP_COUNTRIES),
                "held_out_distinct_full": eval_distinct.full.json(&kinds, TOP_COUNTRIES),
                "held_out_distinct_internal": eval_distinct.internal.json(&kinds, TOP_COUNTRIES),
                "ringgold_truth_full": eval.full.by.get(&(1, "RINGGOLD".to_owned())).map(|c| c.json(true)),
                "ringgold_truth_internal": eval.internal.by.get(&(1, "RINGGOLD".to_owned())).map(|c| c.json(true)),
                "coverage_full": coverage.json(),
                "coverage_internal": coverage_internal.json(),
            },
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
    fn place_knockout_targets_none_and_probabilities_sum_to_one() {
        let gaz = Gazetteer {
            ids: vec![10, 20],
            country: vec![1, 1],
            admin1: vec![0, 0],
            class: vec![0, 1],
            population: vec![1000, 10],
            ..Gazetteer::default()
        };
        let mut b = PBuilt {
            cands: vec![
                PCand {
                    place: 0,
                    flags: MAIN,
                    named: true,
                    agree: [0.75, 0.5],
                    sel: [true; 2],
                    ..PCand::default()
                },
                PCand {
                    place: 1,
                    named: true,
                    agree: [0.5, 0.25],
                    sel: [true, false],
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
        let a = agreement(&b, false);
        assert!((a.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let model = Model {
            weights: vec![0.5; DIM],
            rho: 0.75,
            shift: [0.25; GROUPS],
        };
        for internal in [false, true] {
            for labelled in [false, true] {
                let p = posterior(&b, &m, &gaz, &model, internal, labelled, true);
                assert_eq!(p.len(), if internal { 2 } else { 3 });
                assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            }
        }
        let t = training_target(&mut b, 0, true, false);
        assert_eq!(t, 1);
        assert!(b.cands.iter().all(|c| c.place != 0));
    }
}
