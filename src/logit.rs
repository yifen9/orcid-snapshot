use serde_json::{Value, json};
use std::collections::BTreeMap;

const BINS: usize = 16;

#[derive(Clone, Default)]
pub struct Calibration {
    pub n: u64,
    pub weight: f64,
    pub correct: f64,
    pub log_loss: f64,
    pub bins: [(u64, f64, f64, f64); BINS],
}

impl Calibration {
    pub fn add(&mut self, p_top: f64, correct: bool, p_truth: f64, weight: f64) {
        self.n += 1;
        self.weight += weight;
        let hit = if correct { weight } else { 0.0 };
        self.correct += hit;
        self.log_loss -= weight * p_truth.max(1e-15).ln();
        let b = ((p_top * BINS as f64) as usize).min(BINS - 1);
        self.bins[b].0 += 1;
        self.bins[b].1 += weight;
        self.bins[b].2 += weight * p_top;
        self.bins[b].3 += hit;
    }

    pub fn merge(&mut self, o: &Calibration) {
        self.n += o.n;
        self.weight += o.weight;
        self.correct += o.correct;
        self.log_loss += o.log_loss;
        for (a, b) in self.bins.iter_mut().zip(&o.bins) {
            a.0 += b.0;
            a.1 += b.1;
            a.2 += b.2;
            a.3 += b.3;
        }
    }

    fn total(&self) -> f64 {
        self.weight.max(f64::MIN_POSITIVE)
    }

    pub fn accuracy(&self) -> f64 {
        self.correct / self.total()
    }

    pub fn mean_log_loss(&self) -> f64 {
        self.log_loss / self.total()
    }

    pub fn ece(&self) -> f64 {
        let w = self.total();
        self.bins.iter().map(|b| (b.2 - b.3).abs() / w).sum()
    }

    pub fn json(&self, table: bool) -> Value {
        let mut v = json!({
            "n": self.n,
            "weight": self.weight,
            "accuracy": self.accuracy(),
            "log_loss": self.mean_log_loss(),
            "ece": self.ece(),
        });
        if table {
            v["reliability"] = Value::Array(
                self.bins
                    .iter()
                    .enumerate()
                    .map(|(k, b)| {
                        let w = b.1.max(f64::MIN_POSITIVE);
                        json!({
                            "bin": format!("{}/{BINS}-{}/{BINS}", k, k + 1),
                            "n": b.0,
                            "weight": b.1,
                            "confidence": if b.1 > 0.0 { b.2 / w } else { 0.0 },
                            "accuracy": if b.1 > 0.0 { b.3 / w } else { 0.0 },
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
    pub fn add(
        &mut self,
        keys: &[(u8, String)],
        p_top: f64,
        correct: bool,
        p_truth: f64,
        weight: f64,
    ) {
        self.all.add(p_top, correct, p_truth, weight);
        for k in keys {
            self.by
                .entry(k.clone())
                .or_default()
                .add(p_top, correct, p_truth, weight);
        }
    }

    pub fn merge(mut self, o: Groups) -> Groups {
        self.all.merge(&o.all);
        for (k, v) in o.by {
            self.by.entry(k).or_default().merge(&v);
        }
        self
    }

    pub fn json(&self, kinds: &[&str]) -> Value {
        let mut v = json!({ "all": self.all.json(true) });
        for (k, kind) in kinds.iter().enumerate() {
            let mut m = serde_json::Map::new();
            for (key, c) in self.by.iter().filter(|(key, _)| key.0 as usize == k) {
                m.insert(key.1.clone(), c.json(true));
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
