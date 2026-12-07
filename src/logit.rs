use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub type Sparse = Vec<(u16, f32)>;

const HISTORY: usize = 8;
const ITERATIONS: usize = 256;
const BINS: usize = 16;
const SLICE: usize = 1 << 14;

#[derive(Default)]
pub struct Data {
    pub sample_start: Vec<u64>,
    pub option_start: Vec<u64>,
    pub idx: Vec<u16>,
    pub val: Vec<f32>,
    pub target: Vec<u32>,
}

impl Data {
    pub fn new() -> Self {
        Data {
            sample_start: vec![0],
            option_start: vec![0],
            ..Data::default()
        }
    }

    pub fn push(&mut self, options: &[Sparse], target: usize) {
        for o in options {
            for &(i, v) in o {
                if v != 0.0 {
                    self.idx.push(i);
                    self.val.push(v);
                }
            }
            self.option_start.push(self.idx.len() as u64);
        }
        self.sample_start.push(self.option_start.len() as u64 - 1);
        self.target.push(target as u32);
    }

    pub fn append(&mut self, other: Data) {
        let o0 = self.option_start.len() as u64 - 1;
        let n0 = self.idx.len() as u64;
        self.idx.extend(other.idx);
        self.val.extend(other.val);
        self.option_start
            .extend(other.option_start[1..].iter().map(|x| x + n0));
        self.sample_start
            .extend(other.sample_start[1..].iter().map(|x| x + o0));
        self.target.extend(other.target);
    }

    pub fn len(&self) -> usize {
        self.target.len()
    }

    pub fn options(&self) -> usize {
        self.option_start.len() - 1
    }

    fn utilities(&self, s: usize, w: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for o in self.sample_start[s] as usize..self.sample_start[s + 1] as usize {
            let mut u = 0.0;
            for z in self.option_start[o] as usize..self.option_start[o + 1] as usize {
                u += w[self.idx[z] as usize] * f64::from(self.val[z]);
            }
            out.push(u);
        }
    }

    pub fn probabilities(&self, s: usize, w: &[f64]) -> Vec<f64> {
        let mut u = Vec::new();
        self.utilities(s, w, &mut u);
        softmax(&mut u);
        u
    }

    fn loss_grad(&self, w: &[f64], lambda: f64) -> (f64, Vec<f64>) {
        let d = w.len();
        let n = self.len();
        let parts: Vec<(f64, Vec<f64>)> = (0..n.div_ceil(SLICE))
            .into_par_iter()
            .map(|c| {
                let mut g = vec![0.0; d];
                let mut l = 0.0;
                let mut u = Vec::new();
                for s in c * SLICE..((c + 1) * SLICE).min(n) {
                    self.utilities(s, w, &mut u);
                    softmax(&mut u);
                    let t = self.target[s] as usize;
                    l -= u[t].max(f64::MIN_POSITIVE).ln();
                    let base = self.sample_start[s] as usize;
                    for (j, &p) in u.iter().enumerate() {
                        let r = p - if j == t { 1.0 } else { 0.0 };
                        let o = base + j;
                        for z in self.option_start[o] as usize..self.option_start[o + 1] as usize {
                            g[self.idx[z] as usize] += r * f64::from(self.val[z]);
                        }
                    }
                }
                (l, g)
            })
            .collect();
        let mut loss = 0.0;
        let mut grad = vec![0.0; d];
        for (l, g) in parts {
            loss += l;
            for (x, y) in grad.iter_mut().zip(g) {
                *x += y;
            }
        }
        let scale = 1.0 / n.max(1) as f64;
        let mut total = loss * scale;
        for (g, x) in grad.iter_mut().zip(w) {
            *g = *g * scale + lambda * x;
            total += 0.5 * lambda * x * x;
        }
        (total, grad)
    }
}

pub fn softmax(u: &mut [f64]) {
    let m = u.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.0;
    for x in u.iter_mut() {
        *x = (*x - m).exp();
        z += *x;
    }
    for x in u.iter_mut() {
        *x /= z;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Debug, Serialize, Clone)]
pub struct Fit {
    pub weights: Vec<f64>,
    pub loss: f64,
    pub iterations: usize,
    pub samples: usize,
    pub options: usize,
}

pub fn fit(data: &Data, dim: usize, lambda: f64) -> Fit {
    let (weights, loss, iterations, _) = minimise(dim, ITERATIONS, |w| data.loss_grad(w, lambda));
    Fit {
        weights,
        loss,
        iterations,
        samples: data.len(),
        options: data.options(),
    }
}

pub fn minimise(
    dim: usize,
    cap: usize,
    objective: impl Fn(&[f64]) -> (f64, Vec<f64>),
) -> (Vec<f64>, f64, usize, &'static str) {
    let mut w = vec![0.0; dim];
    let (mut f, mut g) = objective(&w);
    let mut ss: Vec<Vec<f64>> = Vec::new();
    let mut ys: Vec<Vec<f64>> = Vec::new();
    let mut iterations = 0;
    let mut stop = "cap";
    for it in 0..cap {
        iterations = it + 1;
        let mut q = g.clone();
        let mut alphas = Vec::with_capacity(ss.len());
        for (s, y) in ss.iter().zip(&ys).rev() {
            let a = dot(s, &q) / dot(y, s);
            for (qi, yi) in q.iter_mut().zip(y) {
                *qi -= a * yi;
            }
            alphas.push(a);
        }
        let gamma = match (ss.last(), ys.last()) {
            (Some(s), Some(y)) => dot(s, y) / dot(y, y),
            _ => 1.0 / dot(&g, &g).sqrt().max(1.0),
        };
        for x in q.iter_mut() {
            *x *= gamma;
        }
        for ((s, y), a) in ss.iter().zip(&ys).zip(alphas.into_iter().rev()) {
            let b = dot(y, &q) / dot(y, s);
            for (qi, si) in q.iter_mut().zip(s) {
                *qi += (a - b) * si;
            }
        }
        let mut dir: Vec<f64> = q.iter().map(|x| -x).collect();
        let mut slope = dot(&dir, &g);
        if slope >= 0.0 {
            dir = g.iter().map(|x| -x).collect();
            slope = dot(&dir, &g);
            ss.clear();
            ys.clear();
        }
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..32 {
            let trial: Vec<f64> = w.iter().zip(&dir).map(|(x, d)| x + step * d).collect();
            let (ft, gt) = objective(&trial);
            if ft <= f + step * slope / 1024.0 {
                accepted = Some((trial, ft, gt));
                break;
            }
            step /= 2.0;
        }
        let Some((trial, ft, gt)) = accepted else {
            stop = "line_search";
            break;
        };
        let s: Vec<f64> = trial.iter().zip(&w).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gt.iter().zip(&g).map(|(a, b)| a - b).collect();
        let improvement = f - ft;
        w = trial;
        f = ft;
        g = gt;
        if dot(&s, &y) > 1e-12 {
            ss.push(s);
            ys.push(y);
            if ss.len() > HISTORY {
                ss.remove(0);
                ys.remove(0);
            }
        }
        let gmax = g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if gmax < 1e-7 {
            stop = "gradient";
            break;
        }
        if improvement < 1e-12 * f.abs().max(1.0) {
            stop = "improvement";
            break;
        }
    }
    (w, f, iterations, stop)
}

#[derive(Clone, Default)]
pub struct Calibration {
    pub n: u64,
    pub correct: u64,
    pub log_loss: f64,
    pub bins: [(u64, f64, u64); BINS],
}

impl Calibration {
    pub fn add(&mut self, p_top: f64, correct: bool, p_truth: f64) {
        self.n += 1;
        self.correct += u64::from(correct);
        self.log_loss -= p_truth.max(1e-15).ln();
        let b = ((p_top * BINS as f64) as usize).min(BINS - 1);
        self.bins[b].0 += 1;
        self.bins[b].1 += p_top;
        self.bins[b].2 += u64::from(correct);
    }

    pub fn merge(&mut self, o: &Calibration) {
        self.n += o.n;
        self.correct += o.correct;
        self.log_loss += o.log_loss;
        for (a, b) in self.bins.iter_mut().zip(&o.bins) {
            a.0 += b.0;
            a.1 += b.1;
            a.2 += b.2;
        }
    }

    pub fn ece(&self) -> f64 {
        let n = self.n.max(1) as f64;
        self.bins
            .iter()
            .filter(|b| b.0 > 0)
            .map(|b| (b.1 - b.2 as f64).abs() / n)
            .sum()
    }

    pub fn json(&self, table: bool) -> Value {
        let n = self.n.max(1) as f64;
        let mut v = json!({
            "n": self.n,
            "accuracy": self.correct as f64 / n,
            "log_loss": self.log_loss / n,
            "ece": self.ece(),
        });
        if table {
            v["reliability"] = Value::Array(
                self.bins
                    .iter()
                    .enumerate()
                    .map(|(k, b)| {
                        json!({
                            "bin": format!("{}/{BINS}-{}/{BINS}", k, k + 1),
                            "n": b.0,
                            "confidence": if b.0 > 0 { b.1 / b.0 as f64 } else { 0.0 },
                            "accuracy": if b.0 > 0 { b.2 as f64 / b.0 as f64 } else { 0.0 },
                        })
                    })
                    .collect(),
            );
        }
        v
    }
}

#[derive(Clone, Default)]
pub struct Groups {
    pub all: Calibration,
    pub by: BTreeMap<(u8, String), Calibration>,
}

impl Groups {
    pub fn add(&mut self, keys: &[(u8, String)], p_top: f64, correct: bool, p_truth: f64) {
        self.all.add(p_top, correct, p_truth);
        for k in keys {
            self.by
                .entry(k.clone())
                .or_default()
                .add(p_top, correct, p_truth);
        }
    }

    pub fn merge(mut self, o: Groups) -> Groups {
        self.all.merge(&o.all);
        for (k, v) in o.by {
            self.by.entry(k).or_default().merge(&v);
        }
        self
    }

    pub fn json(&self, kinds: &[&str], top: usize) -> Value {
        let mut v = json!({ "all": self.all.json(true) });
        for (k, kind) in kinds.iter().enumerate() {
            let mut list: Vec<(&String, &Calibration)> = self
                .by
                .iter()
                .filter(|(key, _)| key.0 as usize == k)
                .map(|(key, c)| (&key.1, c))
                .collect();
            list.sort_by(|a, b| b.1.n.cmp(&a.1.n).then(a.0.cmp(b.0)));
            list.truncate(top);
            let mut m = serde_json::Map::new();
            for (name, c) in list {
                m.insert(name.clone(), c.json(false));
            }
            v[*kind] = Value::Object(m);
        }
        v
    }
}

pub fn em_reliability(evidence: &[(f64, f64)]) -> f64 {
    let mut rho = 0.5;
    for _ in 0..256 {
        let mut sum = 0.0;
        for &(agree, chance) in evidence {
            let a = rho * agree;
            let b = (1.0 - rho) * chance;
            if a + b > 0.0 {
                sum += a / (a + b);
            }
        }
        let next = (sum / evidence.len().max(1) as f64).clamp(1e-9, 1.0 - 1e-9);
        if (next - rho).abs() < 1e-12 {
            rho = next;
            break;
        }
        rho = next;
    }
    rho
}

pub fn em_prior(p_none: &[f64], prior: f64) -> (f64, f64) {
    let prior = prior.clamp(1e-9, 1.0 - 1e-9);
    let mut pi = prior;
    for _ in 0..256 {
        let a = pi / prior;
        let b = (1.0 - pi) / (1.0 - prior);
        let mut sum = 0.0;
        for &p in p_none {
            sum += p * a / (p * a + (1.0 - p) * b);
        }
        let next = (sum / p_none.len().max(1) as f64).clamp(1e-9, 1.0 - 1e-9);
        if (next - pi).abs() < 1e-12 {
            pi = next;
            break;
        }
        pi = next;
    }
    (pi, (pi / prior).ln() - ((1.0 - pi) / (1.0 - prior)).ln())
}

pub fn evidence_posterior(p: &mut [f64], agree: &[f64], rho: f64) {
    let chance = 1.0 / p.len().max(1) as f64;
    let mut z = 0.0;
    for (x, a) in p.iter_mut().zip(agree) {
        *x *= rho * a + (1.0 - rho) * chance;
        z += *x;
    }
    if z > 0.0 {
        for x in p.iter_mut() {
            *x /= z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logit_recovers_a_dominant_feature() {
        let mut d = Data::new();
        for k in 0..512 {
            let good = k % 4;
            let opts: Vec<Sparse> = (0..4)
                .map(|j| vec![(0u16, if j == good { 1.0 } else { 0.0 }), (1, 0.5)])
                .collect();
            let t = if k % 16 == 0 { (good + 1) % 4 } else { good };
            d.push(&opts, t);
        }
        let fit = fit(&d, 2, 1.0 / 4096.0);
        assert!(fit.weights[0] > 2.0);
        let p = d.probabilities(1, &fit.weights);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p[1] > 0.8);
    }

    #[test]
    fn reliability_em_finds_the_mixture_weight() {
        let mut ev = Vec::new();
        for k in 0..1024 {
            ev.push(if k % 4 == 0 { (0.0, 0.25) } else { (1.0, 0.25) });
        }
        let rho = em_reliability(&ev);
        assert!(rho > 0.6 && rho < 0.8);
    }

    #[test]
    fn prior_shift_moves_towards_the_observed_rate() {
        let p = vec![0.9; 64];
        let (pi, shift) = em_prior(&p, 0.125);
        assert!(pi > 0.5);
        assert!(shift > 0.0);
    }

    #[test]
    fn evidence_posterior_sums_to_one() {
        let mut p = vec![0.5, 0.3, 0.2];
        evidence_posterior(&mut p, &[0.0, 1.0, 0.0], 0.9);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p[1] > 0.9);
    }
}
