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

#[derive(Clone, Debug, Default)]
pub struct Trust {
    pub f1: Vec<f64>,
    pub f0: Vec<f64>,
    pub g1: Vec<f64>,
    pub g0: Vec<f64>,
    pub rho: Vec<f64>,
    pub source: Vec<f64>,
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
    decoys: &[u16],
    start: &[f64],
    meta: &[(u8, u32)],
    sources: usize,
) -> Trust {
    let owns = start.len();
    let mut n = vec![0u32; owns];
    for i in items {
        n[i.own as usize] += 1;
    }
    let f0 = null(decoys);
    let mut w: Vec<f64> = items.iter().map(|it| start[it.own as usize]).collect();
    let mut f1 = table(items.iter().zip(&w).map(|(i, &x)| (i.cell, x)));
    let (mut rho, mut mean) = shrink(items, &w, owns, sources);
    let mut iterations = 0;
    for it in 0..ITERATIONS {
        iterations = it + 1;
        for (x, i) in w.iter_mut().zip(items) {
            let c = i.cell as usize;
            *x = posterior(rho[i.own as usize], f1[c], f0[c]);
        }
        let a = table(items.iter().zip(&w).map(|(i, &x)| (i.cell, x)));
        let (r, m) = shrink(items, &w, owns, sources);
        let delta = change(&a, &f1).max(change(&r, &rho)).max(change(&m, &mean));
        f1 = a;
        rho = r;
        mean = m;
        if delta < TOLERANCE {
            break;
        }
    }
    fill_missing(&mut rho, meta, &mean, &n);
    Trust {
        f1,
        f0,
        g1: Vec::new(),
        g0: Vec::new(),
        rho,
        source: mean,
        n,
        iterations,
        first_iterations: 0,
    }
}

pub fn fit_first(t: &mut Trust, items: &[Item], decoys: &[u16]) {
    let g0 = null(decoys);
    let mut w: Vec<f64> = items.iter().map(|it| t.rho[it.own as usize]).collect();
    let mut g1 = table(items.iter().zip(&w).map(|(i, &x)| (i.cell, x)));
    let mut iterations = 0;
    for it in 0..ITERATIONS {
        iterations = it + 1;
        for (x, i) in w.iter_mut().zip(items) {
            let c = i.cell as usize;
            *x = posterior(t.rho[i.own as usize], g1[c], g0[c]);
        }
        let a = table(items.iter().zip(&w).map(|(i, &x)| (i.cell, x)));
        let delta = change(&a, &g1);
        g1 = a;
        if delta < TOLERANCE {
            break;
        }
    }
    t.g1 = g1;
    t.g0 = g0;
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
        n,
        ..Trust::default()
    }
}

impl Trust {
    pub fn w(&self, own: u32, cell: u16) -> f64 {
        if self.f1.is_empty() {
            return self.rho[own as usize];
        }
        let c = cell as usize;
        posterior(self.rho[own as usize], self.f1[c], self.f0[c])
    }

    pub fn w1(&self, own: u32, cell: u16) -> f64 {
        if self.g1.is_empty() {
            return self.rho[own as usize];
        }
        let c = cell as usize;
        posterior(self.rho[own as usize], self.g1[c], self.g0[c])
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
            "f1 by e-bin {:.4?}, f0 by e-bin {:.4?}",
            by_e(&self.f1),
            by_e(&self.f0)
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
            "f0_wrong_label": grid(&self.f0),
            "first_order_f1": grid(&self.g1),
            "first_order_f0": grid(&self.g0),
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
        let a = fit(&items, &decoys, &start, &meta, 2);
        let b = fit(&items, &decoys, &start, &meta, 2);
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
        let t = fit(&items, &decoys, &start, &meta, 1);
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
}
