use crate::agg::{Agg, NONE, OTHER, Posts, Source, floor_into_other};
use crate::logit::{self, Groups};
use crate::mention::{GROUPS, Mention, Mentions, calibration, excluded, fold, holdout, key_hash};
use crate::mlp::{Layout, Net, Scored, Set, Work, nll, ordered_sum, softmax, temperature};
use crate::ror::SOURCES;
use crate::trust::{self, Decoys, Item, Trust};
use anyhow::Result;
use rayon::prelude::*;
use serde_json::{Value, json};

pub const ROUNDS: usize = 4;
pub const EPOCHS: usize = 2;
pub const SAMPLE: usize = 1 << 20;
pub const PER_ID: usize = 1 << 8;
pub const STRATUM: usize = 1 << 16;
pub const KNOCK: u64 = 8;
pub const DROP: u64 = 2;
pub const STRATA: usize = GROUPS;
pub const SEED: u64 = 1 << 32;
pub const CHUNK: usize = 1 << 20;
pub const CHECK: usize = 1 << 10;
pub const LIST: usize = 16;
pub const SALT_SAMPLE: u64 = 1;
pub const SALT_KNOCK: u64 = 2;
pub const SALT_PRIOR: u64 = 4;
pub const SALT_RHO: u64 = 8;
pub const SALT_CALIB: u64 = 16;
pub const SALT_CHECK: u64 = 32;
pub const SALT_DROP: u64 = 64;
pub const SALT_DECOY: u64 = 128;
pub const SALT_NEAR: u64 = 256;
const LOWEST: usize = 32;
const LOWEST_MIN: u32 = 16;
const BINS: usize = 16;

pub struct Built<H, R> {
    pub opts: Vec<u32>,
    pub head: H,
    pub rows: Vec<R>,
    pub truncated: bool,
}

impl<H, R> Built<H, R> {
    pub fn k(&self) -> usize {
        self.opts.len()
    }
}

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub aggs: &'a [Agg],
    pub knock: &'a [u32],
    pub lenient: bool,
}

impl<'a> Inputs<'a> {
    pub fn plain(aggs: &'a [Agg]) -> Self {
        Inputs {
            aggs,
            knock: &[],
            lenient: false,
        }
    }
}

pub trait Pass: Sync {
    type Head: Copy + Send + Sync + Default;
    type Row: Copy + Send + Sync + Default;
    fn mentions(&self) -> &Mentions;
    fn active(&self, i: usize) -> bool;
    fn label(&self, i: usize) -> Vec<(u32, f64)>;
    fn keys(&self) -> usize;
    fn key(&self, a: usize, i: usize) -> u32;
    fn key_count(&self, a: usize) -> usize;
    fn build(&self, i: usize, v: usize, inputs: Inputs) -> Built<Self::Head, Self::Row>;
    fn width(&self, v: usize) -> usize;
    fn expand(&self, v: usize, head: &Self::Head, row: &Self::Row, out: &mut [f32]);
    fn inputs(&self, v: usize) -> Vec<String>;
}

pub struct At<'a, P: Pass> {
    pub pass: &'a P,
    pub v: usize,
}

impl<P: Pass> Layout for At<'_, P> {
    type Head = P::Head;
    type Row = P::Row;
    fn expand(&self, head: &P::Head, row: &P::Row, out: &mut [f32]) {
        self.pass.expand(self.v, head, row, out);
    }
}

#[derive(Clone)]
pub struct Model {
    pub net: Net,
    pub shift: [f64; STRATA],
    pub pi: [f64; STRATA],
    pub pi0: f64,
    pub trust: Trust,
}

pub fn masked_id(m: &Mention, label: &[(u32, f64)]) -> u32 {
    if label.is_empty() { 0 } else { m.own }
}

pub fn stratum(m: &Mention) -> usize {
    m.group()
}

pub fn theta<P: Pass>(
    pass: &P,
    v: usize,
    model: &Model,
    b: &Built<P::Head, P::Row>,
    s: Option<usize>,
    w: &mut Work,
) -> Vec<f64> {
    let at = At { pass, v };
    let mut u = model.net.scores(&at, &b.head, &b.rows, w);
    let t = model.net.temperature;
    for x in u.iter_mut() {
        *x /= t;
    }
    if let Some(s) = s {
        u[b.k()] += model.shift[s];
    }
    softmax(&mut u);
    u
}

pub fn evidence<H, R>(b: &Built<H, R>, p: &[f64], label: &[(u32, f64)]) -> (f64, f64) {
    let k = b.k();
    let mut used = vec![false; k + 2];
    let mut e = 0.0;
    let mut unlisted = false;
    for &(t, _) in label {
        match b.opts.binary_search(&t) {
            Ok(j) => {
                if !used[j] {
                    used[j] = true;
                    e += p[j];
                }
            }
            Err(_) => unlisted = true,
        }
    }
    if unlisted {
        used[k + 1] = true;
        e += p[k + 1];
    }
    let star = p
        .iter()
        .zip(&used)
        .filter(|x| !*x.1)
        .map(|x| *x.0)
        .fold(0.0, f64::max);
    (e.min(1.0), star)
}

pub fn statistic<H, R>(b: &Built<H, R>, p: &[f64], label: &[(u32, f64)]) -> (f64, f64) {
    let k = b.k();
    let mut used = vec![false; k + 2];
    let mut e = 0.0;
    for &(t, _) in label {
        if let Ok(j) = b.opts.binary_search(&t)
            && !used[j]
        {
            used[j] = true;
            e += p[j];
        }
    }
    let star = p
        .iter()
        .zip(&used)
        .filter(|x| !*x.1)
        .map(|x| *x.0)
        .fold(0.0, f64::max);
    (e.min(1.0), star)
}

pub fn near_label<H, R>(b: &Built<H, R>, label: &[(u32, f64)], h: u64) -> Option<Vec<(u32, f64)>> {
    let free: Vec<u32> = b
        .opts
        .iter()
        .copied()
        .filter(|&o| !label.iter().any(|x| x.0 == o))
        .collect();
    if free.is_empty() {
        return None;
    }
    Some(vec![(free[(h % free.len() as u64) as usize], 1.0)])
}

pub fn target<H, R>(b: &Built<H, R>, label: &[(u32, f64)]) -> Vec<f32> {
    let k = b.k();
    let mut q = vec![0.0f64; k + 2];
    for &(t, x) in label {
        q[b.opts.binary_search(&t).unwrap_or(k + 1)] += x;
    }
    q.into_iter().map(|x| x as f32).collect()
}

pub fn none_target(k: usize) -> Vec<f32> {
    let mut q = vec![0.0f32; k + 2];
    q[k] = 1.0;
    q
}

pub fn mixed<H, R>(
    b: &Built<H, R>,
    p: &[f64],
    label: &[(u32, f64)],
    w: f64,
) -> (Vec<f64>, Vec<(u32, f64)>) {
    let mut out: Vec<f64> = p.iter().map(|x| (1.0 - w) * x).collect();
    let mut extra: Vec<(u32, f64)> = Vec::new();
    for &(t, x) in label {
        match b.opts.binary_search(&t) {
            Ok(j) => out[j] += w * x,
            Err(_) => match extra.iter_mut().find(|e| e.0 == t) {
                Some(e) => e.1 += w * x,
                None => extra.push((t, w * x)),
            },
        }
    }
    extra.sort_by_key(|e| e.0);
    (out, extra)
}

pub fn first_order<H, R>(
    b: &Built<H, R>,
    p: &[f64],
    label: &[(u32, f64)],
    w1: f64,
) -> Vec<(u32, f32)> {
    let k = b.k();
    let mut list: Vec<(u32, f64)> = b
        .opts
        .iter()
        .enumerate()
        .map(|(j, &o)| (o, (1.0 - w1) * p[j]))
        .collect();
    list.push((NONE, (1.0 - w1) * p[k]));
    list.push((OTHER, (1.0 - w1) * p[k + 1]));
    for &(t, x) in label {
        match list.iter_mut().find(|e| e.0 == t) {
            Some(e) => e.1 += w1 * x,
            None => list.push((t, w1 * x)),
        }
    }
    list.retain(|x| x.1 > 0.0);
    floor_into_other(&mut list);
    list.into_iter().map(|(o, x)| (o, x as f32)).collect()
}

pub fn select(eligible: Vec<(u64, u32)>, limit: usize) -> Vec<u32> {
    let mut e = eligible;
    if e.len() > limit {
        e.select_nth_unstable(limit);
        e.truncate(limit);
    }
    let mut out: Vec<u32> = e.into_iter().map(|x| x.1).collect();
    out.sort_unstable();
    out
}

pub struct Units {
    pub train: Vec<u32>,
    pub pool: Vec<u32>,
    pub calib: Vec<u32>,
    pub strata: Vec<Vec<u32>>,
    pub held: Vec<u32>,
    pub labelled_mentions: usize,
    pub units: usize,
    pub train_pool: usize,
    pub calib_pool: usize,
    pub rho_pool: usize,
    pub strata_pool: Vec<usize>,
}

pub struct Trusted {
    pub reps: Vec<u32>,
    pub pool: Vec<u32>,
    pub held: Vec<u32>,
    pub labelled_mentions: usize,
    pub rho_pool: usize,
}

pub fn trusted(rows: &[Mention], labelled: &[bool]) -> Trusted {
    let mut idx: Vec<u32> = (0..rows.len() as u32)
        .filter(|&i| labelled[i as usize])
        .collect();
    let labelled_mentions = idx.len();
    let unit_key = |i: u32| {
        let m = &rows[i as usize];
        (
            m.orcid,
            m.table,
            m.section,
            m.form,
            m.city,
            m.own,
            key_hash(m, SALT_SAMPLE),
            i,
        )
    };
    idx.par_sort_unstable_by_key(|&i| unit_key(i));
    let mut reps: Vec<u32> = Vec::new();
    let mut prev: Option<(u64, u8, u8, u32, u32, u32)> = None;
    for &i in &idx {
        let k = unit_key(i);
        let head = (k.0, k.1, k.2, k.3, k.4, k.5);
        if prev != Some(head) {
            reps.push(i);
            prev = Some(head);
        }
    }
    drop(idx);
    reps.par_sort_unstable();
    let mut by_own: Vec<(u32, u64, u32)> = reps
        .par_iter()
        .filter(|&&i| !excluded(rows[i as usize].orcid))
        .map(|&i| {
            let m = &rows[i as usize];
            (m.own, key_hash(m, SALT_RHO), i)
        })
        .collect();
    let rho_pool = by_own.len();
    by_own.par_sort_unstable();
    let mut pool: Vec<u32> = Vec::new();
    let mut a = 0;
    while a < by_own.len() {
        let mut b = a;
        while b < by_own.len() && by_own[b].0 == by_own[a].0 {
            b += 1;
        }
        pool.extend(by_own[a..b.min(a + PER_ID)].iter().map(|x| x.2));
        a = b;
    }
    drop(by_own);
    pool.par_sort_unstable();
    let held: Vec<u32> = (0..rows.len() as u32)
        .into_par_iter()
        .filter(|&i| labelled[i as usize] && holdout(rows[i as usize].orcid))
        .collect();
    Trusted {
        reps,
        pool,
        held,
        labelled_mentions,
        rho_pool,
    }
}

pub fn units<P: Pass>(pass: &P) -> Units {
    let rows = &pass.mentions().rows;
    let labelled: Vec<bool> = (0..rows.len())
        .into_par_iter()
        .map(|i| pass.active(i) && !pass.label(i).is_empty())
        .collect();
    let t = trusted(rows, &labelled);
    let pick = |f: &(dyn Fn(&Mention) -> bool + Sync), salt: u64| -> (usize, Vec<u32>) {
        let pool: Vec<(u64, u32)> = t
            .reps
            .par_iter()
            .filter(|&&i| f(&rows[i as usize]))
            .map(|&i| (key_hash(&rows[i as usize], salt), i))
            .collect();
        (pool.len(), select(pool, SAMPLE))
    };
    let (train_pool, train) = pick(&|m| !excluded(m.orcid), SALT_SAMPLE);
    let (calib_pool, calib) = pick(&|m| calibration(m.orcid), SALT_CALIB);
    let mut strata = Vec::with_capacity(STRATA);
    let mut strata_pool = Vec::with_capacity(STRATA);
    for s in 0..STRATA {
        let list: Vec<(u64, u32)> = (0..rows.len())
            .into_par_iter()
            .filter(|&i| {
                let m = &rows[i];
                pass.active(i) && !excluded(m.orcid) && stratum(m) == s
            })
            .map(|i| (key_hash(&rows[i], SALT_PRIOR), i as u32))
            .collect();
        strata_pool.push(list.len());
        strata.push(select(list, STRATUM));
    }
    Units {
        train,
        units: t.reps.len(),
        pool: t.pool,
        calib,
        strata,
        held: t.held,
        labelled_mentions: t.labelled_mentions,
        train_pool,
        calib_pool,
        rho_pool: t.rho_pool,
        strata_pool,
    }
}

pub struct Cells {
    pub items: Vec<Item>,
    pub first: Vec<Item>,
    pub decoys: Vec<u16>,
    pub first_decoys: Vec<u16>,
    pub near: Vec<u16>,
    pub first_near: Vec<u16>,
}

impl Cells {
    pub fn decoys(&self) -> Decoys<'_> {
        Decoys {
            unrelated: &self.decoys,
            near: &self.near,
        }
    }

    pub fn first_decoys(&self) -> Decoys<'_> {
        Decoys {
            unrelated: &self.first_decoys,
            near: &self.first_near,
        }
    }
}

type CellRow = (Item, Item, u16, u16, Option<u16>, Option<u16>);

pub fn decoy_labels(
    rows: &[Mention],
    pool: &[u32],
    label: impl Fn(usize) -> Vec<(u32, f64)> + Sync,
) -> Vec<Vec<(u32, f64)>> {
    let labels: Vec<Vec<(u32, f64)>> = pool.par_iter().map(|&i| label(i as usize)).collect();
    let mut order: Vec<(u64, u32)> = pool
        .iter()
        .enumerate()
        .map(|(j, &i)| (key_hash(&rows[i as usize], SALT_DECOY), j as u32))
        .collect();
    order.par_sort_unstable();
    let n = order.len();
    let mut out = vec![Vec::new(); n];
    for (k, &(_, j)) in order.iter().enumerate() {
        let own = &labels[j as usize];
        let mut step = 1;
        while step < n && labels[order[(k + step) % n].1 as usize] == *own {
            step += 1;
        }
        out[j as usize] = labels[order[(k + step) % n].1 as usize].clone();
    }
    out
}

fn cells<P: Pass>(
    pass: &P,
    v: usize,
    model: &Model,
    list: &[u32],
    decoys: &[Vec<(u32, f64)>],
    aggs: &[Agg],
    meta: &[(u8, u32)],
) -> Cells {
    let rows = &pass.mentions().rows;
    let near_cell = |b: &Built<_, _>, p: &[f64], label: &[(u32, f64)], h: u64| -> Option<u16> {
        near_label(b, label, h).map(|n| {
            let (e, o) = statistic(b, p, &n);
            trust::cell(e, o)
        })
    };
    let all: Vec<CellRow> = list
        .par_chunks(1 << 10)
        .zip(decoys.par_chunks(1 << 10))
        .flat_map_iter(|(chunk, ds)| {
            let mut w = Work::default();
            chunk
                .iter()
                .zip(ds)
                .map(|(&i, decoy)| {
                    let i = i as usize;
                    let m = &rows[i];
                    let label = pass.label(i);
                    let s = stratum(m);
                    let b = pass.build(i, v, Inputs::plain(aggs));
                    let p = theta(pass, v, model, &b, Some(s), &mut w);
                    let (e, o) = statistic(&b, &p, &label);
                    let (de, dout) = statistic(&b, &p, decoy);
                    let h = key_hash(m, SALT_NEAR);
                    let nc = near_cell(&b, &p, &label, h);
                    let (c, dc, nc1) = if aggs.is_empty() {
                        (trust::cell(e, o), trust::cell(de, dout), nc)
                    } else {
                        let b1 = pass.build(i, v, Inputs::plain(&[]));
                        let p1 = theta(pass, v, model, &b1, Some(s), &mut w);
                        let (e1, o1) = statistic(&b1, &p1, &label);
                        let (d1, do1) = statistic(&b1, &p1, decoy);
                        (
                            trust::cell(e1, o1),
                            trust::cell(d1, do1),
                            near_cell(&b1, &p1, &label, h),
                        )
                    };
                    let source = meta[m.own as usize].0;
                    (
                        Item {
                            own: m.own,
                            source,
                            cell: trust::cell(e, o),
                        },
                        Item {
                            own: m.own,
                            source,
                            cell: c,
                        },
                        trust::cell(de, dout),
                        dc,
                        nc,
                        nc1,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut out = Cells {
        items: Vec::with_capacity(all.len()),
        first: Vec::with_capacity(all.len()),
        decoys: Vec::with_capacity(all.len()),
        first_decoys: Vec::with_capacity(all.len()),
        near: Vec::with_capacity(all.len()),
        first_near: Vec::with_capacity(all.len()),
    };
    for (a, b, c, d, n, n1) in all {
        out.items.push(a);
        out.first.push(b);
        out.decoys.push(c);
        out.first_decoys.push(d);
        out.near.extend(n);
        out.first_near.extend(n1);
    }
    out
}

pub fn trust_of<P: Pass>(
    pass: &P,
    v: usize,
    model: &Model,
    i: usize,
    aggs: &[Agg],
    w: &mut Work,
) -> f64 {
    let m = &pass.mentions().rows[i];
    let label = pass.label(i);
    if label.is_empty() {
        return 0.0;
    }
    let b = pass.build(i, v, Inputs::plain(aggs));
    let p = theta(pass, v, model, &b, Some(stratum(m)), w);
    label_trust(model, m, &b, &p, &label)
}

pub fn label_trust<H, R>(
    model: &Model,
    m: &Mention,
    b: &Built<H, R>,
    p: &[f64],
    label: &[(u32, f64)],
) -> f64 {
    let (e, o) = statistic(b, p, label);
    model.trust.w(m.own, trust::cell(e, o))
}

fn weights<P: Pass>(pass: &P, v: usize, model: &Model, list: &[u32], aggs: &[Agg]) -> Vec<f32> {
    list.par_chunks(1 << 10)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            chunk
                .iter()
                .map(|&i| trust_of(pass, v, model, i as usize, aggs, &mut w) as f32)
                .collect::<Vec<f32>>()
        })
        .collect()
}

fn knocked(m: &Mention) -> bool {
    key_hash(m, SALT_KNOCK).is_multiple_of(KNOCK)
}

fn dropped(m: &Mention) -> bool {
    key_hash(m, SALT_DROP).is_multiple_of(DROP)
}

pub struct Example<H, R> {
    pub built: Built<H, R>,
    pub q: Vec<f32>,
    pub knocked: bool,
}

fn example<P: Pass>(pass: &P, v: usize, i: usize, aggs: &[Agg]) -> Example<P::Head, P::Row> {
    let m = &pass.mentions().rows[i];
    let label = pass.label(i);
    let knock = knocked(m);
    let list: Vec<u32> = if knock {
        label.iter().map(|x| x.0).collect()
    } else {
        Vec::new()
    };
    let use_aggs: &[Agg] = if !aggs.is_empty() && dropped(m) {
        &[]
    } else {
        aggs
    };
    let b = pass.build(
        i,
        v,
        Inputs {
            aggs: use_aggs,
            knock: &list,
            lenient: false,
        },
    );
    let q = if knock {
        none_target(b.k())
    } else {
        target(&b, &label)
    };
    Example {
        built: b,
        q,
        knocked: knock,
    }
}

type Training<H, R> = (Set<H, R>, f64, f64, usize);

fn training_set<P: Pass>(
    pass: &P,
    v: usize,
    list: &[u32],
    weights: &[f32],
    aggs: &[Agg],
) -> Training<P::Head, P::Row> {
    let parts: Vec<Training<P::Head, P::Row>> = list
        .par_chunks(1 << 12)
        .zip(weights.par_chunks(1 << 12))
        .map(|(chunk, ws)| {
            let mut s = Set::new();
            let mut knock_w = 0.0;
            let mut all_w = 0.0;
            let mut unlisted = 0;
            for (&i, &w) in chunk.iter().zip(ws) {
                if w <= 0.0 {
                    continue;
                }
                let ex = example(pass, v, i as usize, aggs);
                let k = ex.built.k();
                if ex.knocked {
                    knock_w += f64::from(w);
                } else if ex.q[k + 1] > 0.0 {
                    unlisted += 1;
                }
                all_w += f64::from(w);
                s.push(ex.built.head, &ex.built.rows, &ex.q, w);
            }
            (s, knock_w, all_w, unlisted)
        })
        .collect();
    let mut set = Set::new();
    let mut kw = 0.0;
    let mut aw = 0.0;
    let mut un = 0;
    for (s, a, b, c) in parts {
        set.append(s);
        kw += a;
        aw += b;
        un += c;
    }
    (set, kw, aw, un)
}

fn shifts<P: Pass>(
    pass: &P,
    v: usize,
    model: &Model,
    strata: &[Vec<u32>],
    aggs: &[Agg],
) -> ([f64; STRATA], [f64; STRATA]) {
    let rows = &pass.mentions().rows;
    let mut shift = [0.0; STRATA];
    let mut pi = [model.pi0; STRATA];
    for (s, list) in strata.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let items: Vec<(f64, Option<f64>)> = list
            .par_chunks(1 << 10)
            .flat_map_iter(|chunk| {
                let mut w = Work::default();
                chunk
                    .iter()
                    .map(|&i| {
                        let i = i as usize;
                        let b = pass.build(i, v, Inputs::plain(aggs));
                        let p = theta(pass, v, model, &b, None, &mut w)[b.k()];
                        let label = pass.label(i);
                        if label.is_empty() {
                            return (p, None);
                        }
                        let pt = theta(pass, v, model, &b, Some(s), &mut w);
                        (p, Some(label_trust(model, &rows[i], &b, &pt, &label)))
                    })
                    .collect::<Vec<(f64, Option<f64>)>>()
            })
            .collect();
        let (a, b) = offset(&items, model.pi0);
        pi[s] = a;
        shift[s] = b;
    }
    (pi, shift)
}

pub fn offset(items: &[(f64, Option<f64>)], prior: f64) -> (f64, f64) {
    let weighted: Vec<(f64, f64)> = items
        .iter()
        .map(|&(p, w)| (p, 1.0 - w.unwrap_or(0.0)))
        .collect();
    logit::em_prior(&weighted, prior)
}

fn posts<P: Pass>(pass: &P, v: usize, model: &Model) -> Result<Posts> {
    let rows = &pass.mentions().rows;
    let f = |i: usize, w: &mut Work| -> Vec<(u32, f32)> {
        let m = &rows[i];
        if !pass.active(i) || excluded(m.orcid) {
            return Vec::new();
        }
        let label = pass.label(i);
        let s = stratum(m);
        let b = pass.build(i, v, Inputs::plain(&[]));
        let p = theta(pass, v, model, &b, Some(s), w);
        let w1 = if label.is_empty() {
            0.0
        } else {
            let (e, o) = statistic(&b, &p, &label);
            model.trust.w1(m.own, trust::cell(e, o))
        };
        first_order(&b, &p, &label, w1)
    };
    Posts::collect(rows.len(), CHUNK, &f)
}

pub fn aggregates<P: Pass>(pass: &P, posts: &Posts) -> Vec<Agg> {
    let rows = &pass.mentions().rows;
    let ids: Vec<u32> = (0..rows.len())
        .into_par_iter()
        .map(|i| masked_id(&rows[i], &pass.label(i)))
        .collect();
    (0..pass.keys())
        .map(|a| {
            let key = |i: usize| pass.key(a, i);
            let person = |i: usize| rows[i].orcid;
            let fold_of = |i: usize| fold(rows[i].orcid) as u8;
            let id = |i: usize| ids[i];
            let out = |i: usize| !pass.active(i) || excluded(rows[i].orcid);
            Agg::build(
                pass.key_count(a),
                &Source {
                    n: rows.len(),
                    key: &key,
                    person: &person,
                    fold: &fold_of,
                    id: &id,
                    excluded: &out,
                    posts,
                },
            )
        })
        .collect()
}

pub struct Fitted {
    pub model: Model,
    pub aggs: Vec<Agg>,
    pub report: Value,
}

fn view_name(v: usize) -> &'static str {
    if v == 0 { "full" } else { "internal" }
}

pub fn fit<P: Pass>(
    pass: &P,
    v: usize,
    u: &Units,
    meta: &[(u8, u32)],
    epochs: usize,
    say: &dyn Fn(&str),
) -> Result<Fitted> {
    let at = At { pass, v };
    let rows = &pass.mentions().rows;
    let owns = meta.len();
    let start: Vec<(u32, u8, f64)> = u
        .pool
        .par_iter()
        .map(|&i| {
            let i = i as usize;
            let label = pass.label(i);
            let b = pass.build(i, v, Inputs::plain(&[]));
            let listed = label
                .iter()
                .filter(|x| b.opts.binary_search(&x.0).is_ok())
                .count();
            let m = &rows[i];
            (
                m.own,
                meta[m.own as usize].0,
                listed as f64 / label.len().max(1) as f64,
            )
        })
        .collect();
    let mut model = Model {
        net: Net::new(pass.width(v), SEED),
        shift: [0.0; STRATA],
        pi: [0.0; STRATA],
        pi0: 0.0,
        trust: trust::start(&start, meta, owns, SOURCES.len()),
    };
    drop(start);
    say(&format!(
        "{} round 0 start: listed-share source means {:?}",
        view_name(v),
        model.trust.source
    ));
    let mut w: Vec<f32> = u
        .train
        .iter()
        .map(|&i| model.trust.rho[rows[i as usize].own as usize] as f32)
        .collect();
    let decoys = decoy_labels(&pass.mentions().rows, &u.pool, |i| pass.label(i));
    let mut aggs: Vec<Agg> = Vec::new();
    let mut rounds = Vec::new();
    let mut samples = 0;
    let mut options = 0;
    for r in 0..ROUNDS {
        let (set, kw, aw, unlisted) = training_set(pass, v, &u.train, &w, &aggs);
        model.net.standardise(&at, &set);
        let losses = model.net.fit(&at, &set, epochs, SEED ^ (r as u64 + 1));
        samples = set.len();
        options = set.options();
        drop(set);
        model.pi0 = kw / aw.max(f64::MIN_POSITIVE);
        let (pi, shift) = shifts(pass, v, &model, &u.strata, &aggs);
        model.pi = pi;
        model.shift = shift;
        let cs = cells(pass, v, &model, &u.pool, &decoys, &aggs, meta);
        let prev = model.trust.rho.clone();
        model.trust = trust::fit(&cs.items, cs.decoys(), &prev, meta, SOURCES.len());
        trust::fit_first(&mut model.trust, &cs.first, cs.first_decoys());
        w = weights(pass, v, &model, &u.train, &aggs);
        let mean_w = ordered_sum(&w.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>())
            / w.len().max(1) as f64;
        say(&format!(
            "{} round {r}: {samples} units, {options} options, none prior {:.4}, {unlisted} labels unlisted, losses {losses:?}, shift {:?}, trust iterations {} and {}, source means {:?}, mean training trust {mean_w:.4}, {}",
            view_name(v),
            model.pi0,
            model.shift,
            model.trust.iterations,
            model.trust.first_iterations,
            model.trust.source,
            model.trust.summary()
        ));
        let mut info = json!({
            "round": r,
            "units": samples,
            "options": options,
            "losses": losses,
            "none_prior": model.pi0,
            "labels_unlisted": unlisted,
            "strata_shift": model.shift.to_vec(),
            "source_means": model.trust.source,
            "trust_iterations": [model.trust.iterations, model.trust.first_iterations],
            "mean_training_trust": mean_w,
        });
        if r + 1 < ROUNDS {
            let p = posts(pass, v, &model)?;
            aggs = aggregates(pass, &p);
            info["aggregate_entries"] = json!(aggs.iter().map(|a| a.entries()).collect::<Vec<_>>());
            info["aggregate_id_entries"] =
                json!(aggs.iter().map(|a| a.id_entries()).collect::<Vec<_>>());
            info["first_order_entries"] = json!(p.entries.len());
            say(&format!(
                "{} round {r}: first-order entries {}, aggregate entries {:?}, id entries {:?}",
                view_name(v),
                p.entries.len(),
                aggs.iter().map(|a| a.entries()).collect::<Vec<_>>(),
                aggs.iter().map(|a| a.id_entries()).collect::<Vec<_>>()
            ));
        }
        rounds.push(info);
    }
    let cw = weights(pass, v, &model, &u.calib, &aggs);
    let items: Vec<Scored> = u
        .calib
        .par_chunks(1 << 10)
        .zip(cw.par_chunks(1 << 10))
        .flat_map_iter(|(chunk, ws)| {
            let mut work = Work::default();
            chunk
                .iter()
                .zip(ws)
                .filter(|x| *x.1 > 0.0)
                .map(|(&i, &wt)| {
                    let ex = example(pass, v, i as usize, &aggs);
                    let u = model
                        .net
                        .scores(&at, &ex.built.head, &ex.built.rows, &mut work);
                    Scored {
                        u,
                        q: ex.q,
                        weight: f64::from(wt),
                    }
                })
                .collect::<Vec<Scored>>()
        })
        .collect();
    let t = temperature(&items);
    let before = nll(&items, 1.0);
    let after = nll(&items, t);
    model.net.temperature = t;
    drop(items);
    let (pi, shift) = shifts(pass, v, &model, &u.strata, &aggs);
    model.pi = pi;
    model.shift = shift;
    let cs = cells(pass, v, &model, &u.pool, &decoys, &aggs, meta);
    let prev = model.trust.rho.clone();
    model.trust = trust::fit(&cs.items, cs.decoys(), &prev, meta, SOURCES.len());
    trust::fit_first(&mut model.trust, &cs.first, cs.first_decoys());
    drop(cs);
    say(&format!(
        "{} calibrated: temperature {t:.4}, objective {before:.5} -> {after:.5} over {} units, shift {:?}, source means {:?}",
        view_name(v),
        cw.len(),
        model.shift,
        model.trust.source
    ));
    let strata: serde_json::Map<String, Value> = (0..STRATA)
        .map(|s| {
            (
                Mention::group_name(s),
                json!({
                    "none_share_label_wrong_or_absent": model.pi[s],
                    "logit_shift": model.shift[s],
                    "sample": u.strata[s].len(),
                    "pool": u.strata_pool[s],
                }),
            )
        })
        .collect();
    let report = json!({
        "net": model.net.json(&pass.inputs(v)),
        "temperature": t,
        "calibration_objective": {"before": before, "after": after, "units": cw.len()},
        "rounds": rounds,
        "training_none_prior": model.pi0,
        "strata": strata,
        "trust": model.trust.json(),
        "samples": samples,
        "options": options,
    });
    Ok(Fitted {
        model,
        aggs,
        report,
    })
}

#[derive(Clone, Default)]
pub struct Eval {
    pub weighted: Groups,
    pub picked: Groups,
    pub lenient: Groups,
}

impl Eval {
    fn merge(self, o: Eval) -> Eval {
        Eval {
            weighted: self.weighted.merge(o.weighted),
            picked: self.picked.merge(o.picked),
            lenient: self.lenient.merge(o.lenient),
        }
    }
}

pub fn source_name(s: u8) -> &'static str {
    match s {
        crate::mention::NO_SOURCE => "none",
        254 => "other",
        s => SOURCES[s as usize],
    }
}

pub fn metric_keys(m: &Mention) -> Vec<(u8, String)> {
    vec![
        (0, Mention::group_name(m.group())),
        (1, source_name(m.source).to_owned()),
    ]
}

fn top_of(p: &[f64]) -> (usize, f64) {
    p.iter()
        .enumerate()
        .fold((0, -1.0), |a, (j, &x)| if x > a.1 { (j, x) } else { a })
}

pub fn evaluate<P: Pass>(
    pass: &P,
    v: usize,
    model: &Model,
    aggs: &[Agg],
    held: &[u32],
    picked: &(dyn Fn(usize) -> bool + Sync),
) -> Eval {
    let rows = &pass.mentions().rows;
    held.par_chunks(1 << 10)
        .map(|chunk| {
            let mut e = Eval::default();
            let mut w = Work::default();
            for &i in chunk {
                let i = i as usize;
                let m = &rows[i];
                let label = pass.label(i);
                let keys = metric_keys(m);
                let s = stratum(m);
                let b = pass.build(i, v, Inputs::plain(aggs));
                let p = theta(pass, v, model, &b, Some(s), &mut w);
                let (ev, _) = evidence(&b, &p, &label);
                let trust = label_trust(model, m, &b, &p, &label);
                let (top, p_top) = top_of(&p);
                let correct = top < b.k() && label.iter().any(|x| x.0 == b.opts[top]);
                e.weighted.add(&keys, p_top, correct, ev, trust);
                if picked(i) {
                    e.picked.add(&keys, p_top, correct, ev, 1.0);
                    let bl = pass.build(
                        i,
                        v,
                        Inputs {
                            aggs,
                            knock: &[],
                            lenient: true,
                        },
                    );
                    let pl = theta(pass, v, model, &bl, Some(s), &mut w);
                    let (el, _) = evidence(&bl, &pl, &label);
                    let (tl, ptl) = top_of(&pl);
                    let cl = tl < bl.k() && label.iter().any(|x| x.0 == bl.opts[tl]);
                    e.lenient.add(&keys, ptl, cl, el, 1.0);
                }
            }
            e
        })
        .collect::<Vec<Eval>>()
        .into_iter()
        .fold(Eval::default(), Eval::merge)
}

pub fn eval_json(e: &Eval) -> Value {
    let kinds = ["by_group", "by_source"];
    json!({
        "trust_weighted": e.weighted.json(&kinds),
        "ror_picked": e.picked.json(&kinds),
        "ror_picked_lenient": e.lenient.json(&kinds),
    })
}

pub fn listing<H, R>(
    b: &Built<H, R>,
    p: &[f64],
    extra: &[(u32, f64)],
    label: &[(u32, f64)],
) -> Vec<(u32, f64, f64)> {
    let k = b.k();
    let mut all: Vec<(u32, f64)> = (0..k).map(|j| (b.opts[j], p[j])).collect();
    all.extend(extra.iter().copied());
    all.sort_by(|a, x| x.1.total_cmp(&a.1).then(a.0.cmp(&x.0)));
    let mut out: Vec<(u32, f64, f64)> = Vec::new();
    for (n, &(o, x)) in all.iter().enumerate() {
        if n < LIST || label.iter().any(|t| t.0 == o) {
            out.push((o, x, 0.0));
        }
    }
    out
}

pub fn exclusion_counts(rows: &[Mention], lists: &[(&str, &[u32])]) -> Value {
    let mut o = serde_json::Map::new();
    for (name, list) in lists {
        o.insert(
            (*name).to_owned(),
            json!({
                "n": list.len(),
                "held_out_persons": list.iter().filter(|&&i| holdout(rows[i as usize].orcid)).count(),
                "calibration_persons": list.iter().filter(|&&i| calibration(rows[i as usize].orcid)).count(),
            }),
        );
    }
    Value::Object(o)
}

pub fn own_meta(ms: &Mentions) -> Vec<(u8, u32)> {
    let mut meta = vec![(crate::mention::NO_SOURCE, 0u32); ms.owns.len()];
    for m in &ms.rows {
        if m.own != 0 && meta[m.own as usize].0 == crate::mention::NO_SOURCE {
            meta[m.own as usize] = (m.source, m.id);
        }
    }
    meta
}

fn bins(values: impl Iterator<Item = f64>) -> Vec<u64> {
    let mut out = vec![0u64; BINS];
    for v in values {
        out[((v * BINS as f64) as usize).min(BINS - 1)] += 1;
    }
    out
}

pub fn rho_json(
    ms: &Mentions,
    t: &Trust,
    meta: &[(u8, u32)],
    names: &dyn Fn(u32) -> Vec<String>,
) -> Value {
    let mut by = serde_json::Map::new();
    for (s, name) in SOURCES.iter().enumerate() {
        let ids: Vec<usize> = (1..meta.len())
            .filter(|&o| meta[o].0 as usize == s && !ms.owns[o].targets.is_empty())
            .collect();
        let seen: Vec<usize> = ids.iter().copied().filter(|&o| t.n[o] > 0).collect();
        let mut lowest: Vec<usize> = seen
            .iter()
            .copied()
            .filter(|&o| t.n[o] >= LOWEST_MIN && t.rho[o] < 0.5)
            .collect();
        lowest.sort_by(|&a, &b| t.n[b].cmp(&t.n[a]).then(a.cmp(&b)));
        lowest.truncate(LOWEST);
        by.insert(
            (*name).to_owned(),
            json!({
                "ids": ids.len(),
                "ids_in_pool": seen.len(),
                "pool_units": seen.iter().map(|&o| u64::from(t.n[o])).sum::<u64>(),
                "source_mean": t.source.get(s),
                "rho_bins16_ids": bins(seen.iter().map(|&o| t.rho[o])),
                "ids_below_half_with_16_or_more_units": seen.iter().filter(|&&o| t.n[o] >= LOWEST_MIN && t.rho[o] < 0.5).count(),
                "lowest": lowest.iter().map(|&o| json!({
                    "id": ms.ids.text(meta[o].1),
                    "records": names(o as u32),
                    "rho": t.rho[o],
                    "pool_units": t.n[o],
                })).collect::<Vec<_>>(),
            }),
        );
    }
    Value::Object(by)
}

pub fn deviation(p: &[f64], extra: &[(u32, f64)]) -> f64 {
    (p.iter().sum::<f64>() + extra.iter().map(|x| x.1).sum::<f64>() - 1.0).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built(opts: &[u32]) -> Built<(), ()> {
        Built {
            opts: opts.to_vec(),
            head: (),
            rows: vec![(); opts.len() + 2],
            truncated: false,
        }
    }

    #[test]
    fn the_label_target_splits_over_listed_records_and_sends_the_unlisted_share_to_other() {
        let b = built(&[3, 5, 9]);
        let q = target(&b, &[(5, 0.5), (7, 0.5)]);
        assert_eq!(q, vec![0.0, 0.5, 0.0, 0.0, 0.5]);
        let q = target(&b, &[(3, 0.5), (9, 0.5)]);
        assert_eq!(q, vec![0.5, 0.0, 0.5, 0.0, 0.0]);
        assert_eq!(none_target(3), vec![0.0, 0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn the_posterior_mixes_the_label_with_the_learned_trust_and_the_trust_statistic_counts_only_listed_label_mass()
     {
        let b = built(&[3, 5, 9]);
        let p = [0.25, 0.125, 0.125, 0.375, 0.125];
        let label = [(5, 0.5), (7, 0.5)];
        for w in [0.0, 0.25, 1.0] {
            let (out, extra) = mixed(&b, &p, &label, w);
            assert!(deviation(&out, &extra) < 1e-12);
            assert_eq!(extra, vec![(7, w * 0.5)]);
            assert_eq!(out[1], (1.0 - w) * 0.125 + w * 0.5);
            assert_eq!(out[4], (1.0 - w) * 0.125);
        }
        let (e, star) = evidence(&b, &p, &label);
        assert_eq!(e, 0.125 + 0.125);
        assert_eq!(star, 0.375);
        let (e, star) = evidence(&b, &p, &[(3, 1.0)]);
        assert_eq!((e, star), (0.25, 0.375));
        let (e, star) = statistic(&b, &p, &label);
        assert_eq!((e, star), (0.125, 0.375));
        let (e, star) = statistic(&b, &p, &[(7, 1.0)]);
        assert_eq!((e, star), (0.0, 0.375));
    }

    #[test]
    fn the_first_order_posterior_puts_trusted_mass_on_every_label_record_and_floors_small_masses() {
        let b = built(&[3, 5]);
        let p = [0.5, 1.0 / 512.0, 0.5 - 1.0 / 512.0, 0.0];
        let f = first_order(&b, &p, &[(7, 1.0)], 0.5);
        let total: f64 = f.iter().map(|x| f64::from(x.1)).sum();
        assert!((total - 1.0).abs() < 1e-6);
        assert_eq!(f[0], (3, 0.25));
        assert_eq!(f[1], (7, 0.5));
        assert_eq!(f[2].0, NONE);
        assert_eq!(f[3].0, OTHER);
        assert!(f.iter().all(|x| x.0 != 5));
    }

    #[test]
    fn listing_keeps_the_sixteen_most_probable_records_and_every_label_record() {
        let opts: Vec<u32> = (0..32).collect();
        let b = built(&opts);
        let mut p: Vec<f64> = (0..32).map(|j| f64::from(32 - j) / 1024.0).collect();
        let rest = 1.0 - p.iter().sum::<f64>();
        p.push(rest / 2.0);
        p.push(rest / 2.0);
        let label = [(30, 0.5), (40, 0.5)];
        let (out, extra) = mixed(&b, &p, &label, 0.0);
        let list = listing(&b, &out, &extra, &label);
        let ids: Vec<u32> = list.iter().map(|x| x.0).collect();
        let mut want: Vec<u32> = (0..16).collect();
        want.push(30);
        want.push(40);
        let mut got = ids.clone();
        got.sort_unstable();
        assert_eq!(got, want);
        let listed: f64 = list.iter().map(|x| x.1).sum();
        let other = 1.0 - listed - out[32];
        let unlisted: f64 = (16..32).filter(|&j| j != 30).map(|j| out[j]).sum::<f64>() + out[33];
        assert!((other - unlisted).abs() < 1e-12);
    }

    struct Toy {
        items: Vec<Item>,
        decoys: Vec<u16>,
        near: Vec<u16>,
        meta: Vec<(u8, u32)>,
        cells: Vec<(u32, u16, f64)>,
    }

    const CORRECT: u32 = 32;
    const NEARBY: u32 = CORRECT + 1;
    const UNLISTED: u32 = CORRECT + 2;

    type Unit = (Built<(), ()>, Vec<f64>, Vec<(u32, f64)>);

    fn unit(own: u32, j: u32) -> Unit {
        if own == NEARBY {
            return (
                built(&[300, 301]),
                vec![0.875, 0.0625, 0.03125, 0.03125],
                vec![(301, 1.0)],
            );
        }
        if own == UNLISTED {
            return (
                built(&[400, 401]),
                vec![0.75, 0.125, 0.0625, 0.0625],
                vec![(999, 1.0)],
            );
        }
        let p = if j.is_multiple_of(16) {
            vec![0.25, 0.5, 0.125, 0.0625, 0.0625]
        } else {
            vec![0.75, 0.0625, 0.0625, 0.0625, 0.0625]
        };
        (
            built(&[100 + own, 200 + own, 500 + own]),
            p,
            vec![(100 + own, 1.0)],
        )
    }

    fn toy() -> Toy {
        let mut items = Vec::new();
        let mut decoys = Vec::new();
        let mut near = Vec::new();
        let mut cells = Vec::new();
        for own in 1..=UNLISTED {
            for j in 0..64 {
                let (b, p, label) = unit(own, j);
                let (e, o) = statistic(&b, &p, &label);
                let c = trust::cell(e, o);
                let next = own % UNLISTED + 1;
                let (_, _, decoy) = unit(next, j);
                let (de, dout) = statistic(&b, &p, &decoy);
                items.push(Item {
                    own,
                    source: 0,
                    cell: c,
                });
                decoys.push(trust::cell(de, dout));
                if let Some(n) = near_label(&b, &label, u64::from(own) << 16 | u64::from(j)) {
                    let (ne, nout) = statistic(&b, &p, &n);
                    near.push(trust::cell(ne, nout));
                }
                cells.push((own, c, e));
            }
        }
        let meta: Vec<(u8, u32)> = (0..=UNLISTED)
            .map(|k| if k == 0 { (u8::MAX, 0) } else { (0, k) })
            .collect();
        Toy {
            items,
            decoys,
            near,
            meta,
            cells,
        }
    }

    fn fitted(t: &Toy) -> Trust {
        let start = vec![0.875f64; t.meta.len()];
        let d = Decoys {
            unrelated: &t.decoys,
            near: &t.near,
        };
        trust::fit(&t.items, d, &start, &t.meta, 1)
    }

    #[test]
    fn a_nearby_wrong_id_listed_with_small_mass_next_to_a_strong_sibling_gets_low_trust_while_a_correct_id_on_the_id_blind_top_keeps_high_trust()
     {
        let t = toy();
        let tr = fitted(&t);
        let nearby: Vec<&(u32, u16, f64)> = t.cells.iter().filter(|c| c.0 == NEARBY).collect();
        assert!(nearby.iter().all(|c| c.2 > 0.0 && c.2 < 0.125));
        for c in &nearby {
            assert!(tr.w(c.0, c.1) < 0.125, "{}", tr.w(c.0, c.1));
        }
        assert!(tr.rho[NEARBY as usize] < 0.125);
        let top: Vec<&(u32, u16, f64)> = t
            .cells
            .iter()
            .filter(|c| c.0 <= CORRECT && c.2 > 0.5)
            .collect();
        assert!(!top.is_empty());
        for c in top {
            assert!(tr.w(c.0, c.1) > 0.875, "{}", tr.w(c.0, c.1));
        }
        assert!(tr.rho[1] > 0.875);
        let again = fitted(&t);
        assert_eq!(tr.rho, again.rho);
        assert_eq!(tr.f1, again.f1);
    }

    #[test]
    fn an_id_whose_record_is_never_listed_stays_untrusted() {
        let t = toy();
        let tr = fitted(&t);
        let unlisted: Vec<&(u32, u16, f64)> = t.cells.iter().filter(|c| c.0 == UNLISTED).collect();
        assert!(unlisted.iter().all(|c| c.2 == 0.0));
        for c in unlisted {
            assert!(tr.w(c.0, c.1) < 0.125, "{}", tr.w(c.0, c.1));
        }
        assert!(tr.rho[UNLISTED as usize] < 0.125);
    }

    #[test]
    fn the_none_offset_has_no_boundary_solution_on_a_group_whose_labelled_mentions_are_never_none()
    {
        let prior = 0.125;
        let mut items: Vec<(f64, Option<f64>)> = Vec::new();
        for j in 0..1024u32 {
            items.push((if j.is_multiple_of(2) { 0.25 } else { 0.0625 }, None));
            items.push((1.0 / 1024.0, Some(1.0 - 1.0 / 64.0)));
        }
        let labelled_layer: Vec<(f64, f64)> = items
            .iter()
            .filter(|x| x.1.is_some())
            .map(|x| (x.0, 1.0))
            .collect();
        let (old_pi, old_shift) = logit::em_prior(&labelled_layer, prior);
        assert!(
            old_pi < 1.0 / 65536.0 && old_shift < -16.0,
            "{old_pi} {old_shift}"
        );
        let (pi, shift) = offset(&items, prior);
        assert!(pi > 1.0 / 16.0 && pi < 15.0 / 16.0, "{pi}");
        assert!(shift > -4.0 && shift < 4.0, "{shift}");
        let unlabelled: Vec<(f64, Option<f64>)> =
            items.iter().copied().filter(|x| x.1.is_none()).collect();
        let (alone, _) = offset(&unlabelled, prior);
        assert!((pi - alone).abs() < 0.125, "{pi} {alone}");
        let (same, _) = offset(&items, prior);
        assert_eq!(same, pi);
    }
}
