use serde_json::{Value, json};

pub const BINS: usize = 16;
pub const CELLS: usize = BINS * BINS;
pub const SHRINK: f64 = 4.0;
pub const CAP: f64 = 1.0 - 1.0 / 65536.0;
pub const ITERATIONS: usize = 1 << 8;
pub const TOLERANCE: f64 = 1.0 / 4_294_967_296.0;

pub fn bin(x: f64) -> usize {
    if x <= 0.0 {
        return 0;
    }
    (16 + x.log2().floor() as i64).clamp(0, BINS as i64 - 1) as usize
}

pub fn cell(e: f64, other: f64) -> u16 {
    (bin(e) * BINS + bin(other)) as u16
}

#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub own: u32,
    pub source: u8,
    pub cell: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct Decoys<'a> {
    pub unrelated: &'a [u16],
    pub near: &'a [u16],
}

#[derive(Clone, Debug, Default)]
pub struct Trust {
    pub f1: Vec<f64>,
    pub unrelated: Vec<f64>,
    pub near: Vec<f64>,
    pub g1: Vec<f64>,
    pub g_unrelated: Vec<f64>,
    pub g_near: Vec<f64>,
    pub alpha: Vec<f64>,
    pub rho: Vec<f64>,
    pub source: Vec<f64>,
    pub scheme: Vec<u8>,
    pub n: Vec<u32>,
    pub iterations: usize,
    pub first_iterations: usize,
}

fn table(cells: impl Iterator<Item = (u16, f64)>) -> Vec<f64> {
    let mut a = vec![1.0f64; CELLS];
    for (c, x) in cells {
        a[c as usize] += x;
    }
    let z: f64 = a.iter().sum();
    a.into_iter().map(|x| x / z).collect()
}

pub fn null(decoys: &[u16]) -> Vec<f64> {
    table(decoys.iter().map(|&c| (c, 1.0)))
}

pub fn posterior(rho: f64, f1: f64, f0: f64) -> f64 {
    let a = rho * f1;
    let b = (1.0 - rho) * f0;
    if a + b > 0.0 { a / (a + b) } else { 0.0 }
}

fn wrong(alpha: f64, unrelated: f64, near: f64) -> f64 {
    alpha * unrelated + (1.0 - alpha) * near
}

fn mix_of(alpha: &[f64], s: usize) -> f64 {
    alpha[s.min(alpha.len() - 1)]
}

struct Step {
    w: Vec<f64>,
    alpha: Vec<f64>,
}

fn step(
    items: &[Item],
    rho: &[f64],
    f1: &[f64],
    fu: &[f64],
    fv: &[f64],
    alpha: &[f64],
    sources: usize,
) -> Step {
    let mut w = Vec::with_capacity(items.len());
    let mut u = vec![0.0f64; sources + 1];
    let mut z = vec![0.0f64; sources + 1];
    for i in items {
        let c = i.cell as usize;
        let s = (i.source as usize).min(sources);
        let al = mix_of(alpha, s);
        let r = rho[i.own as usize];
        let a = r * f1[c];
        let bu = (1.0 - r) * al * fu[c];
        let bv = (1.0 - r) * (1.0 - al) * fv[c];
        let t = a + bu + bv;
        if t > 0.0 {
            w.push(a / t);
            u[s] += bu / t;
            z[s] += (bu + bv) / t;
        } else {
            w.push(0.0);
        }
    }
    let su: f64 = u.iter().sum();
    let sz: f64 = z.iter().sum();
    let pooled = if sz > 0.0 { su / sz } else { 0.5 };
    let alpha = (0..=sources)
        .map(|s| {
            if s < sources && z[s] > 0.0 {
                u[s] / z[s]
            } else {
                pooled
            }
        })
        .collect();
    Step { w, alpha }
}

pub fn shrink(items: &[Item], w: &[f64], owns: usize, sources: usize) -> (Vec<f64>, Vec<f64>) {
    let mut ssum = vec![0.0f64; sources];
    let mut sn = vec![0u64; sources];
    let mut sum = vec![0.0f64; owns];
    let mut n = vec![0u32; owns];
    for (it, &x) in items.iter().zip(w) {
        let s = it.source as usize;
        if s < sources {
            ssum[s] += x;
            sn[s] += 1;
        }
        sum[it.own as usize] += x;
        n[it.own as usize] += 1;
    }
    let pooled = ssum.iter().sum::<f64>() / sn.iter().sum::<u64>().max(1) as f64;
    let mean: Vec<f64> = (0..sources)
        .map(|s| {
            if sn[s] > 0 {
                ssum[s] / sn[s] as f64
            } else {
                pooled
            }
        })
        .collect();
    let mut rho = vec![0.0f64; owns];
    let mut source_of = vec![usize::MAX; owns];
    for it in items {
        source_of[it.own as usize] = it.source as usize;
    }
    for k in 0..owns {
        let s = source_of[k];
        rho[k] = if s < sources {
            ((sum[k] + SHRINK * mean[s]) / (f64::from(n[k]) + SHRINK)).min(CAP)
        } else {
            0.0
        };
    }
    (rho, mean)
}

pub fn fill_missing(rho: &mut [f64], meta: &[(u8, u32)], mean: &[f64], seen: &[u32]) {
    for k in 1..rho.len() {
        let s = meta[k].0 as usize;
        if seen[k] == 0 && s < mean.len() {
            rho[k] = mean[s].min(CAP);
        }
    }
}

fn change(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

pub fn fit(
    items: &[Item],
    decoys: Decoys,
    start: &[f64],
    meta: &[(u8, u32)],
    sources: usize,
) -> Trust {
    let owns = start.len();
    let mut n = vec![0u32; owns];
    for i in items {
        n[i.own as usize] += 1;
    }
    let fu = null(decoys.unrelated);
    let fv = null(decoys.near);
    let w: Vec<f64> = items.iter().map(|it| start[it.own as usize]).collect();
    let mut f1 = table(items.iter().zip(&w).map(|(i, &x)| (i.cell, x)));
    let (mut rho, mut mean) = shrink(items, &w, owns, sources);
    let mut alpha = vec![0.5f64; sources + 1];
    let mut iterations = 0;
    for it in 0..ITERATIONS {
        iterations = it + 1;
        let st = step(items, &rho, &f1, &fu, &fv, &alpha, sources);
        let a = table(items.iter().zip(&st.w).map(|(i, &x)| (i.cell, x)));
        let (r, m) = shrink(items, &st.w, owns, sources);
        let delta = change(&a, &f1)
            .max(change(&r, &rho))
            .max(change(&m, &mean))
            .max(change(&st.alpha, &alpha));
        f1 = a;
        rho = r;
        mean = m;
        alpha = st.alpha;
        if delta < TOLERANCE {
            break;
        }
    }
    fill_missing(&mut rho, meta, &mean, &n);
    Trust {
        f1,
        unrelated: fu,
        near: fv,
        alpha,
        rho,
        source: mean,
        scheme: meta.iter().map(|x| x.0).collect(),
        n,
        iterations,
        ..Trust::default()
    }
}

pub fn fit_first(t: &mut Trust, items: &[Item], decoys: Decoys) {
    let gu = null(decoys.unrelated);
    let gv = null(decoys.near);
    let sources = t.alpha.len().saturating_sub(1);
    let w: Vec<f64> = items.iter().map(|it| t.rho[it.own as usize]).collect();
    let mut g1 = table(items.iter().zip(&w).map(|(i, &x)| (i.cell, x)));
    let mut iterations = 0;
    for it in 0..ITERATIONS {
        iterations = it + 1;
        let st = step(items, &t.rho, &g1, &gu, &gv, &t.alpha, sources);
        let a = table(items.iter().zip(&st.w).map(|(i, &x)| (i.cell, x)));
        let delta = change(&a, &g1);
        g1 = a;
        if delta < TOLERANCE {
            break;
        }
    }
    t.g1 = g1;
    t.g_unrelated = gu;
    t.g_near = gv;
    t.first_iterations = iterations;
}

pub fn start(items: &[(u32, u8, f64)], meta: &[(u8, u32)], owns: usize, sources: usize) -> Trust {
    let list: Vec<Item> = items
        .iter()
        .map(|&(own, source, _)| Item {
            own,
            source,
            cell: 0,
        })
        .collect();
    let e: Vec<f64> = items.iter().map(|x| x.2).collect();
    let (mut rho, mean) = shrink(&list, &e, owns, sources);
    let mut n = vec![0u32; owns];
    for i in &list {
        n[i.own as usize] += 1;
    }
    fill_missing(&mut rho, meta, &mean, &n);
    Trust {
        rho,
        source: mean,
        scheme: meta.iter().map(|x| x.0).collect(),
        n,
        ..Trust::default()
    }
}

impl Trust {
    fn alpha_of(&self, own: u32) -> f64 {
        let s = self
            .scheme
            .get(own as usize)
            .map_or(usize::MAX, |&s| s as usize);
        mix_of(&self.alpha, s)
    }

    pub fn w(&self, own: u32, cell: u16) -> f64 {
        if self.f1.is_empty() {
            return self.rho[own as usize];
        }
        let c = cell as usize;
        let f0 = wrong(self.alpha_of(own), self.unrelated[c], self.near[c]);
        posterior(self.rho[own as usize], self.f1[c], f0)
    }

    pub fn w1(&self, own: u32, cell: u16) -> f64 {
        if self.g1.is_empty() {
            return self.rho[own as usize];
        }
        let c = cell as usize;
        let f0 = wrong(self.alpha_of(own), self.g_unrelated[c], self.g_near[c]);
        posterior(self.rho[own as usize], self.g1[c], f0)
    }

    pub fn summary(&self) -> String {
        let by_e = |t: &[f64]| -> Vec<f64> {
            if t.is_empty() {
                return Vec::new();
            }
            (0..BINS)
                .map(|e| t[e * BINS..(e + 1) * BINS].iter().sum::<f64>())
                .collect()
        };
        format!(
            "unrelated share of wrong labels by scheme {:.4?}, f1 by e-bin {:.4?}, unrelated decoys by e-bin {:.4?}, near decoys by e-bin {:.4?}",
            self.alpha,
            by_e(&self.f1),
            by_e(&self.unrelated),
            by_e(&self.near)
        )
    }

    pub fn json(&self) -> Value {
        let grid = |t: &[f64]| -> Vec<Vec<f64>> {
            if t.is_empty() {
                return Vec::new();
            }
            (0..BINS)
                .map(|e| t[e * BINS..(e + 1) * BINS].to_vec())
                .collect()
        };
        json!({
            "cells": "rows bin(e), columns bin(e*), bin(x) = clamp(16 + floor(log2 x), 0, 15), x = 0 in bin 0",
            "f1_right_label": grid(&self.f1),
            "f_unrelated_decoy": grid(&self.unrelated),
            "f_near_decoy": grid(&self.near),
            "alpha_unrelated_share_by_scheme_then_pooled": self.alpha,
            "first_order_f1": grid(&self.g1),
            "first_order_f_unrelated": grid(&self.g_unrelated),
            "first_order_f_near": grid(&self.g_near),
            "source_means": self.source,
            "iterations": self.iterations,
            "first_order_iterations": self.first_iterations,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlp::uniform;

    fn synthetic(seed: u64) -> (Vec<Item>, Vec<f64>) {
        let rates: Vec<f64> = (0..64).map(|k| [0.0625, 0.5, 0.9375, 1.0][k % 4]).collect();
        let mut items = Vec::new();
        let mut truth = vec![0.0];
        for (k, &r) in rates.iter().enumerate() {
            let mut hits = 0.0;
            for j in 0..256u64 {
                let right = f64::from(uniform(seed, (k as u64) << 16 | j)) < r;
                hits += f64::from(u8::from(right));
                let noise = uniform(seed ^ 1, (k as u64) << 16 | j);
                let (e, o) = if right {
                    (0.5 + f64::from(noise) / 2.0, 1.0 / 64.0)
                } else {
                    (f64::from(noise) / 256.0, 0.75)
                };
                items.push(Item {
                    own: k as u32 + 1,
                    source: (k % 2) as u8,
                    cell: cell(e, o),
                });
            }
            truth.push(hits / 256.0);
        }
        (items, truth)
    }

    #[test]
    fn trust_em_recovers_known_right_label_rates_and_repeats_bit_for_bit() {
        let (items, truth) = synthetic(3);
        let owns = truth.len();
        let meta: Vec<(u8, u32)> = (0..owns)
            .map(|k| {
                if k == 0 {
                    (u8::MAX, 0)
                } else {
                    (((k - 1) % 2) as u8, k as u32)
                }
            })
            .collect();
        let mut start = vec![0.0f64; owns];
        let mut count = vec![0.0f64; owns];
        for it in &items {
            count[it.own as usize] += 1.0;
            if usize::from(it.cell) / BINS >= BINS / 2 {
                start[it.own as usize] += 1.0;
            }
        }
        for (s, c) in start.iter_mut().zip(&count) {
            *s = (*s + 1.0) / (c + 2.0);
        }
        let decoys: Vec<u16> = (0..4096u64)
            .map(|j| cell(f64::from(uniform(9, j)) / 256.0, 0.75))
            .collect();
        let d = Decoys {
            unrelated: &decoys,
            near: &decoys,
        };
        let a = fit(&items, d, &start, &meta, 2);
        let b = fit(&items, d, &start, &meta, 2);
        assert_eq!(a.rho, b.rho);
        assert_eq!(a.f1, b.f1);
        for (k, (r, t)) in a.rho.iter().zip(&truth).enumerate().skip(1) {
            assert!((r - t).abs() < 0.0625, "{k}: {r} vs {t}");
        }
        let right = cell(0.75, 1.0 / 64.0);
        let wrong = cell(1.0 / 512.0, 0.75);
        assert!(a.w(2, right) > 0.99);
        assert!(a.w(2, wrong) < 0.01);
        assert!(a.rho.iter().all(|&r| r <= CAP));
    }

    #[test]
    fn right_label_rates_are_recovered_against_the_decoy_channel_when_channels_overlap() {
        let rates = [0.125, 0.5, 0.875, 1.0];
        let f1 = [0.5, 0.25, 0.0, 0.25];
        let f0 = [0.0, 0.25, 0.5, 0.25];
        let draw = |f: &[f64; 4], u: f64| -> u16 {
            let mut acc = 0.0;
            for (c, &x) in f.iter().enumerate() {
                acc += x;
                if u < acc {
                    return c as u16;
                }
            }
            3
        };
        let mut items = Vec::new();
        let mut truth = vec![0.0];
        for k in 0..32usize {
            let r = rates[k % 4];
            let mut hits = 0.0;
            for j in 0..1024u64 {
                let key = (k as u64) << 16 | j;
                let right = f64::from(uniform(5, key)) < r;
                hits += f64::from(u8::from(right));
                let u = f64::from(uniform(6, key));
                items.push(Item {
                    own: k as u32 + 1,
                    source: 0,
                    cell: if right { draw(&f1, u) } else { draw(&f0, u) },
                });
            }
            truth.push(hits / 1024.0);
        }
        let meta: Vec<(u8, u32)> = (0..truth.len())
            .map(|k| if k == 0 { (u8::MAX, 0) } else { (0, k as u32) })
            .collect();
        let decoys: Vec<u16> = (0..8192u64)
            .map(|j| draw(&f0, f64::from(uniform(7, j))))
            .collect();
        let start = vec![0.875f64; truth.len()];
        let d = Decoys {
            unrelated: &decoys,
            near: &decoys,
        };
        let t = fit(&items, d, &start, &meta, 1);
        for (k, (r, x)) in t.rho.iter().zip(&truth).enumerate().skip(1) {
            assert!((r - x).abs() < 0.0625, "{k}: {r} vs {x}");
        }
        assert!(t.f1[2] < 0.01, "{:?}", &t.f1[..4]);
        assert!(t.iterations < ITERATIONS);
    }

    #[test]
    fn bins_are_powers_of_two_with_zero_in_the_first() {
        assert_eq!(bin(0.0), 0);
        assert_eq!(bin(1.0), 15);
        assert_eq!(bin(0.5), 15);
        assert_eq!(bin(0.49), 14);
        assert_eq!(bin(1.0 / 65536.0), 0);
        assert_eq!(bin(1.0 / 32768.0), 1);
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Agree,
        Disagree,
        Unrelated,
        Near,
        Unlisted,
    }

    const REGULAR: u32 = 64;
    const NEAR_MISS: u32 = REGULAR + 1;
    const DISAGREEING: u32 = REGULAR + 2;
    const NEVER_LISTED: u32 = REGULAR + 3;
    const UNITS: u64 = 256;
    const ALPHA: f64 = 0.25;
    const DISAGREE: f64 = 1.0 / 16.0;

    fn draw(kind: Kind, key: u64) -> u16 {
        let u = f64::from(uniform(11, key));
        let v = f64::from(uniform(13, key));
        let (e, o) = match kind {
            Kind::Agree => (0.5 + u / 2.0, v / 8.0),
            Kind::Disagree => (1.0 / 32.0 + u * 7.0 / 32.0, 0.5 + v / 2.0),
            Kind::Unrelated => (
                if u < 0.5 { 0.0 } else { (u - 0.5) / 128.0 },
                0.25 + 0.75 * v,
            ),
            Kind::Near => (1.0 / 256.0 + u * 15.0 / 256.0, 0.5 + v / 2.0),
            Kind::Unlisted => (0.0, 0.25 + 0.75 * v),
        };
        cell(e, o)
    }

    struct Mixed {
        items: Vec<Item>,
        unrelated: Vec<u16>,
        near: Vec<u16>,
        meta: Vec<(u8, u32)>,
        rate: Vec<f64>,
        alpha: [f64; 2],
        f1: Vec<f64>,
    }

    fn kind_of(own: u32, j: u64) -> Kind {
        let key = u64::from(own) << 16 | j;
        match own {
            NEAR_MISS => Kind::Near,
            NEVER_LISTED => Kind::Unlisted,
            DISAGREEING => {
                if j.is_multiple_of(8) {
                    Kind::Disagree
                } else {
                    Kind::Agree
                }
            }
            _ => {
                let rate = if own.is_multiple_of(2) {
                    61.0 / 64.0
                } else {
                    1.0 / 64.0
                };
                if f64::from(uniform(17, key)) < rate {
                    if f64::from(uniform(19, key)) < DISAGREE {
                        Kind::Disagree
                    } else {
                        Kind::Agree
                    }
                } else if f64::from(uniform(23, key)) < ALPHA {
                    Kind::Unrelated
                } else {
                    Kind::Near
                }
            }
        }
    }

    fn mixed() -> Mixed {
        let owns = NEVER_LISTED as usize + 1;
        let meta: Vec<(u8, u32)> = (0..owns)
            .map(|k| {
                if k == 0 {
                    (u8::MAX, 0)
                } else if k as u32 > REGULAR {
                    (0, k as u32)
                } else {
                    (((k / 2) % 2) as u8, k as u32)
                }
            })
            .collect();
        let mut items = Vec::new();
        let mut rate = vec![0.0f64; owns];
        let mut wrongs = [[0.0f64; 2]; 2];
        let mut right = vec![0.0f64; CELLS];
        for own in 1..owns as u32 {
            let s = meta[own as usize].0;
            for j in 0..UNITS {
                let kind = kind_of(own, j);
                let c = draw(kind, u64::from(own) << 16 | j);
                match kind {
                    Kind::Agree | Kind::Disagree => {
                        rate[own as usize] += 1.0 / UNITS as f64;
                        right[c as usize] += 1.0;
                    }
                    Kind::Unrelated | Kind::Unlisted => wrongs[s as usize][0] += 1.0,
                    Kind::Near => wrongs[s as usize][1] += 1.0,
                }
                items.push(Item {
                    own,
                    source: s,
                    cell: c,
                });
            }
        }
        let z: f64 = right.iter().sum();
        let f1 = right.into_iter().map(|x| x / z).collect();
        let alpha = [
            wrongs[0][0] / (wrongs[0][0] + wrongs[0][1]),
            wrongs[1][0] / (wrongs[1][0] + wrongs[1][1]),
        ];
        let unrelated = (0..8192u64)
            .map(|j| draw(Kind::Unrelated, 1 << 40 | j))
            .collect();
        let near = (0..8192u64)
            .map(|j| draw(Kind::Near, 1 << 41 | j))
            .collect();
        Mixed {
            items,
            unrelated,
            near,
            meta,
            rate,
            alpha,
            f1,
        }
    }

    fn fitted(m: &Mixed) -> Trust {
        let start = vec![0.875f64; m.meta.len()];
        let d = Decoys {
            unrelated: &m.unrelated,
            near: &m.near,
        };
        fit(&m.items, d, &start, &m.meta, 2)
    }

    #[test]
    fn the_unrelated_share_of_wrong_labels_and_the_right_label_channel_are_recovered_from_unrelated_and_near_decoys()
     {
        let m = mixed();
        let t = fitted(&m);
        let tv =
            t.f1.iter()
                .zip(&m.f1)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / 2.0;
        eprintln!(
            "alpha fitted {:?} realised {:?}, f1 total variation {tv}, iterations {}",
            t.alpha, m.alpha, t.iterations
        );
        for s in 0..2 {
            assert!((t.alpha[s] - m.alpha[s]).abs() < 0.0625, "{s}");
            assert!((t.alpha[s] - ALPHA).abs() < 0.0625, "{s}");
        }
        assert!(tv < 0.0625, "{tv}");
    }

    #[test]
    fn per_id_right_label_rates_are_recovered_within_an_eighth_with_mixed_decoys() {
        let m = mixed();
        let t = fitted(&m);
        let mut worst = 0.0f64;
        for k in 1..m.meta.len() {
            let d = (t.rho[k] - m.rate[k]).abs();
            worst = worst.max(d);
            assert!(d < 0.125, "{k}: {} vs {}", t.rho[k], m.rate[k]);
        }
        eprintln!(
            "largest rho error {worst}, rho of 61/64 ids {:?}, rho of 1/64 ids {:?}",
            (2..=REGULAR as usize)
                .step_by(16)
                .map(|k| (t.rho[k], m.rate[k]))
                .collect::<Vec<_>>(),
            (1..=REGULAR as usize)
                .step_by(16)
                .map(|k| (t.rho[k], m.rate[k]))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn an_id_whose_wrong_labels_are_all_near_records_gets_trust_below_an_eighth() {
        let m = mixed();
        let t = fitted(&m);
        let k = NEAR_MISS as usize;
        eprintln!("near-miss rho {}", t.rho[k]);
        assert!(t.rho[k] < 0.125, "{}", t.rho[k]);
        let c = draw(Kind::Near, 1 << 42);
        assert!(t.w(NEAR_MISS, c) < 0.125);
    }

    #[test]
    fn a_correct_id_with_an_eighth_of_its_mentions_disagreeing_keeps_trust_above_seven_eighths() {
        let m = mixed();
        let t = fitted(&m);
        let k = DISAGREEING as usize;
        eprintln!("disagreeing correct id rho {}", t.rho[k]);
        assert!(t.rho[k] > 0.875, "{}", t.rho[k]);
    }

    #[test]
    fn an_id_whose_record_is_never_listed_stays_below_an_eighth_with_mixed_decoys() {
        let m = mixed();
        let t = fitted(&m);
        let k = NEVER_LISTED as usize;
        eprintln!("never-listed rho {}", t.rho[k]);
        assert!(t.rho[k] < 0.125, "{}", t.rho[k]);
    }

    #[test]
    fn the_mixed_decoy_fit_is_bit_identical_on_repeat() {
        let m = mixed();
        let a = fitted(&m);
        let b = fitted(&m);
        assert_eq!(a.rho, b.rho);
        assert_eq!(a.f1, b.f1);
        assert_eq!(a.alpha, b.alpha);
        assert_eq!(a.iterations, b.iterations);
    }
}
