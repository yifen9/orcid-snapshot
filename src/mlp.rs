use crate::mention::mix;
use rayon::prelude::*;
use serde_json::{Value, json};

pub const HIDDEN: usize = 64;
pub const SMALL: usize = 16;
const BATCH: usize = 1 << 10;
const PIECE: usize = 1 << 6;
const RATE: f32 = 1.0 / 1024.0;
const BETA1: f32 = 1.0 - 1.0 / 8.0;
const BETA2: f32 = 1.0 - 1.0 / 1024.0;
const EPS: f32 = 1.0 / 16_777_216.0;
const DECAY: f32 = 1.0 / 65536.0;
const MIN_SPREAD: f32 = 1.0 / 65536.0;
const BISECT: usize = 64;
const BETA_RANGE: f64 = 64.0;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            *s += p * q;
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (s, v) in y.iter_mut().zip(x) {
        *s += a * v;
    }
}

fn uniform(seed: u64, k: u64) -> f32 {
    (mix(seed ^ mix(k)) >> 40) as f32 / (1u64 << 24) as f32
}

#[derive(Clone, Debug)]
pub struct Mlp {
    pub sizes: Vec<usize>,
    pub params: Vec<f32>,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
}

#[derive(Default)]
pub struct Scratch {
    d: Vec<f32>,
    dx: Vec<f32>,
}

impl Mlp {
    pub fn new(sizes: &[usize], seed: u64) -> Self {
        let mut params = Vec::new();
        let mut k = 0u64;
        for l in 0..sizes.len() - 1 {
            let (i, o) = (sizes[l], sizes[l + 1]);
            let last = l + 2 == sizes.len();
            let a = (4.0 / i as f32).sqrt();
            for _ in 0..i * o {
                k += 1;
                params.push(if last {
                    0.0
                } else {
                    (2.0 * uniform(seed, k) - 1.0) * a
                });
            }
            params.extend(std::iter::repeat_n(0.0, o));
        }
        Mlp {
            sizes: sizes.to_vec(),
            params,
            mean: vec![0.0; sizes[0]],
            scale: vec![1.0; sizes[0]],
        }
    }

    pub fn inputs(&self) -> usize {
        self.sizes[0]
    }

    pub fn outputs(&self) -> usize {
        self.sizes[self.sizes.len() - 1]
    }

    fn width(&self) -> usize {
        self.sizes.iter().sum()
    }

    pub fn standardise(&mut self, rows: &[f32]) {
        let d = self.inputs();
        let n = rows.len() / d.max(1);
        if n == 0 {
            return;
        }
        let mut mean = vec![0.0f64; d];
        let mut sq = vec![0.0f64; d];
        for r in rows.chunks_exact(d) {
            for (k, &v) in r.iter().enumerate() {
                mean[k] += f64::from(v);
                sq[k] += f64::from(v) * f64::from(v);
            }
        }
        for k in 0..d {
            let m = mean[k] / n as f64;
            let var = (sq[k] / n as f64 - m * m).max(0.0);
            let s = var.sqrt() as f32;
            self.mean[k] = m as f32;
            self.scale[k] = if s > MIN_SPREAD { 1.0 / s } else { 1.0 };
            if s <= MIN_SPREAD {
                self.mean[k] = 0.0;
            }
        }
    }

    pub fn forward(&self, x: &[f32], acts: &mut Vec<f32>) {
        acts.clear();
        acts.resize(self.width(), 0.0);
        for (k, v) in x.iter().enumerate() {
            acts[k] = (v - self.mean[k]) * self.scale[k];
        }
        let layers = self.sizes.len() - 1;
        let mut p = 0;
        let mut a = 0;
        for l in 0..layers {
            let (i, o) = (self.sizes[l], self.sizes[l + 1]);
            let (prev, next) = acts.split_at_mut(a + i);
            let input = &prev[a..];
            let w = &self.params[p..p + i * o];
            let b = &self.params[p + i * o..p + i * o + o];
            for (r, out) in next[..o].iter_mut().enumerate() {
                let s = dot(&w[r * i..(r + 1) * i], input) + b[r];
                *out = if l + 1 < layers { s.max(0.0) } else { s };
            }
            p += i * o + o;
            a += i;
        }
    }

    pub fn output<'a>(&self, acts: &'a [f32]) -> &'a [f32] {
        &acts[acts.len() - self.outputs()..]
    }

    fn backward(&self, acts: &[f32], dout: &[f32], grad: &mut [f32], s: &mut Scratch) {
        let layers = self.sizes.len() - 1;
        let mut p_off = Vec::with_capacity(layers);
        let mut a_off = Vec::with_capacity(layers);
        let (mut p, mut a) = (0, 0);
        for l in 0..layers {
            p_off.push(p);
            a_off.push(a);
            p += self.sizes[l] * self.sizes[l + 1] + self.sizes[l + 1];
            a += self.sizes[l];
        }
        s.d.clear();
        s.d.extend_from_slice(dout);
        for l in (0..layers).rev() {
            let (i, o) = (self.sizes[l], self.sizes[l + 1]);
            let input = &acts[a_off[l]..a_off[l] + i];
            let base = p_off[l];
            for r in 0..o {
                let dr = s.d[r];
                if dr == 0.0 {
                    continue;
                }
                grad[base + i * o + r] += dr;
                axpy(&mut grad[base + r * i..base + (r + 1) * i], dr, input);
            }
            if l > 0 {
                s.dx.clear();
                s.dx.resize(i, 0.0);
                for r in 0..o {
                    let dr = s.d[r];
                    if dr != 0.0 {
                        axpy(
                            &mut s.dx,
                            dr,
                            &self.params[base + r * i..base + (r + 1) * i],
                        );
                    }
                }
                for (g, &x) in s.dx.iter_mut().zip(input) {
                    if x <= 0.0 {
                        *g = 0.0;
                    }
                }
                std::mem::swap(&mut s.d, &mut s.dx);
            }
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "sizes": self.sizes,
            "activation": "relu",
            "input_mean": self.mean,
            "input_scale": self.scale,
            "params": self.params,
        })
    }
}

#[derive(Clone)]
pub struct Set {
    pub dc: usize,
    pub dm: usize,
    pub cand: Vec<f32>,
    pub ment: Vec<f32>,
    pub start: Vec<u64>,
    pub target: Vec<f32>,
    pub weight: Vec<f32>,
}

impl Set {
    pub fn new(dc: usize, dm: usize) -> Self {
        Set {
            dc,
            dm,
            cand: Vec::new(),
            ment: Vec::new(),
            start: vec![0],
            target: Vec::new(),
            weight: Vec::new(),
        }
    }

    pub fn push(&mut self, cand: &[f32], ment: &[f32], target: &[f32], weight: f32) {
        self.cand.extend_from_slice(cand);
        self.ment.extend_from_slice(ment);
        self.start.push((self.cand.len() / self.dc) as u64);
        self.target.extend_from_slice(target);
        self.weight.push(weight);
    }

    pub fn append(&mut self, other: Set) {
        let base = (self.cand.len() / self.dc) as u64;
        self.cand.extend(other.cand);
        self.ment.extend(other.ment);
        self.start.extend(other.start[1..].iter().map(|x| x + base));
        self.target.extend(other.target);
        self.weight.extend(other.weight);
    }

    pub fn len(&self) -> usize {
        self.weight.len()
    }

    pub fn options(&self) -> usize {
        self.cand.len() / self.dc + 2 * self.len()
    }

    pub fn rows(&self, s: usize) -> (&[f32], &[f32]) {
        let a = self.start[s] as usize * self.dc;
        let b = self.start[s + 1] as usize * self.dc;
        (&self.cand[a..b], &self.ment[s * self.dm..(s + 1) * self.dm])
    }

    pub fn target(&self, s: usize) -> &[f32] {
        let a = self.start[s] as usize + 2 * s;
        let b = self.start[s + 1] as usize + 2 * (s + 1);
        &self.target[a..b]
    }
}

pub fn one_hot(options: usize, t: usize) -> Vec<f32> {
    let mut q = vec![0.0; options];
    q[t] = 1.0;
    q
}

#[derive(Clone)]
pub struct Scorer {
    pub cand: Mlp,
    pub ment: Mlp,
    pub temperature: f64,
}

#[derive(Default)]
pub struct Work {
    acts: Vec<f32>,
    cache: Vec<f32>,
    scratch: Scratch,
    dc: Vec<f32>,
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

impl Scorer {
    pub fn new(dc: usize, dm: usize, seed: u64) -> Self {
        Scorer {
            cand: Mlp::new(&[dc, HIDDEN, HIDDEN, 1], seed),
            ment: Mlp::new(&[dm, SMALL, SMALL, 2], mix(seed)),
            temperature: 1.0,
        }
    }

    pub fn standardise(&mut self, set: &Set) {
        self.cand.standardise(&set.cand);
        self.ment.standardise(&set.ment);
    }

    pub fn scores(&self, cand: &[f32], ment: &[f32], w: &mut Work) -> Vec<f64> {
        let dc = self.cand.inputs();
        let mut out = Vec::with_capacity(cand.len() / dc + 2);
        for row in cand.chunks_exact(dc) {
            self.cand.forward(row, &mut w.acts);
            out.push(f64::from(self.cand.output(&w.acts)[0]));
        }
        self.ment.forward(ment, &mut w.acts);
        let o = self.ment.output(&w.acts);
        out.push(f64::from(o[0]));
        out.push(f64::from(o[1]));
        out
    }

    fn sample_grad(
        &self,
        set: &Set,
        s: usize,
        gc: &mut [f32],
        gm: &mut [f32],
        w: &mut Work,
    ) -> f64 {
        let (cand, ment) = set.rows(s);
        let dc = set.dc;
        let k = cand.len() / dc;
        let width = self.cand.width();
        w.cache.clear();
        let mut u = Vec::with_capacity(k + 2);
        for row in cand.chunks_exact(dc) {
            self.cand.forward(row, &mut w.acts);
            u.push(f64::from(self.cand.output(&w.acts)[0]));
            w.cache.extend_from_slice(&w.acts);
        }
        self.ment.forward(ment, &mut w.acts);
        let o = self.ment.output(&w.acts);
        u.push(f64::from(o[0]));
        u.push(f64::from(o[1]));
        softmax(&mut u);
        let q = set.target(s);
        let weight = f64::from(set.weight[s]);
        let loss = -weight
            * u.iter()
                .zip(q)
                .filter(|x| *x.1 > 0.0)
                .map(|(p, &q)| f64::from(q) * p.max(f64::MIN_POSITIVE).ln())
                .sum::<f64>();
        for (j, &pj) in u.iter().enumerate().take(k) {
            let d = (weight * (pj - f64::from(q[j]))) as f32;
            if d != 0.0 {
                w.dc.clear();
                w.dc.push(d);
                let acts = &w.cache[j * width..(j + 1) * width];
                self.cand.backward(acts, &w.dc, gc, &mut w.scratch);
            }
        }
        let dn = [
            (weight * (u[k] - f64::from(q[k]))) as f32,
            (weight * (u[k + 1] - f64::from(q[k + 1]))) as f32,
        ];
        self.ment.backward(&w.acts, &dn, gm, &mut w.scratch);
        loss
    }

    pub fn loss_grad(&self, set: &Set, samples: &[u32]) -> (f64, Vec<f32>, Vec<f32>) {
        let nc = self.cand.params.len();
        let nm = self.ment.params.len();
        let parts: Vec<(f64, Vec<f32>, Vec<f32>)> = samples
            .par_chunks(PIECE)
            .map(|piece| {
                let mut gc = vec![0.0f32; nc];
                let mut gm = vec![0.0f32; nm];
                let mut w = Work::default();
                let mut l = 0.0;
                for &s in piece {
                    l += self.sample_grad(set, s as usize, &mut gc, &mut gm, &mut w);
                }
                (l, gc, gm)
            })
            .collect();
        let mut loss = 0.0;
        let mut gc = vec![0.0f32; nc];
        let mut gm = vec![0.0f32; nm];
        for (l, a, b) in parts {
            loss += l;
            axpy(&mut gc, 1.0, &a);
            axpy(&mut gm, 1.0, &b);
        }
        let scale = 1.0 / samples.len().max(1) as f32;
        for g in gc.iter_mut().chain(gm.iter_mut()) {
            *g *= scale;
        }
        (loss * f64::from(scale), gc, gm)
    }

    #[cfg(test)]
    pub fn loss(&self, set: &Set) -> f64 {
        let all: Vec<u32> = (0..set.len() as u32).collect();
        let nc = self.cand.params.len();
        let nm = self.ment.params.len();
        let parts: Vec<f64> = all
            .par_chunks(PIECE)
            .map(|piece| {
                let mut gc = vec![0.0f32; nc];
                let mut gm = vec![0.0f32; nm];
                let mut w = Work::default();
                piece
                    .iter()
                    .map(|&s| self.sample_grad(set, s as usize, &mut gc, &mut gm, &mut w))
                    .sum()
            })
            .collect();
        parts.iter().sum::<f64>() / set.len().max(1) as f64
    }

    pub fn fit(&mut self, set: &Set, epochs: usize, seed: u64) -> Vec<f64> {
        let mut adam = [
            Adam::new(self.cand.params.len()),
            Adam::new(self.ment.params.len()),
        ];
        let mut losses = Vec::with_capacity(epochs);
        for epoch in 0..epochs {
            let mut order: Vec<u32> = (0..set.len() as u32).collect();
            let key = mix(seed ^ mix(epoch as u64));
            order.par_sort_by_key(|&i| (mix(key ^ u64::from(i)), i));
            let mut total = 0.0;
            for batch in order.chunks(BATCH) {
                let (l, gc, gm) = self.loss_grad(set, batch);
                total += l * batch.len() as f64;
                adam[0].step(&mut self.cand.params, gc);
                adam[1].step(&mut self.ment.params, gm);
            }
            losses.push(total / set.len().max(1) as f64);
        }
        losses
    }

    pub fn json(&self) -> Value {
        json!({
            "candidate_net": self.cand.json(),
            "mention_net": self.ment.json(),
            "temperature": self.temperature,
        })
    }
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    fn new(n: usize) -> Self {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f32], grad: Vec<f32>) {
        self.t += 1;
        let c1 = 1.0 - BETA1.powi(self.t);
        let c2 = 1.0 - BETA2.powi(self.t);
        for (((p, g), m), v) in params
            .iter_mut()
            .zip(grad)
            .zip(self.m.iter_mut())
            .zip(self.v.iter_mut())
        {
            let g = g + DECAY * *p;
            *m = BETA1 * *m + (1.0 - BETA1) * g;
            *v = BETA2 * *v + (1.0 - BETA2) * g * g;
            *p -= RATE * (*m / c1) / ((*v / c2).sqrt() + EPS);
        }
    }
}

pub struct Scored {
    pub u: Vec<f64>,
    pub target: usize,
    pub weight: f64,
}

fn slope(items: &[Scored], beta: f64) -> f64 {
    items
        .par_iter()
        .map(|it| {
            let mut p: Vec<f64> = it.u.iter().map(|x| x * beta).collect();
            softmax(&mut p);
            let mean: f64 = p.iter().zip(&it.u).map(|(a, b)| a * b).sum();
            it.weight * (mean - it.u[it.target])
        })
        .collect::<Vec<f64>>()
        .iter()
        .sum()
}

pub fn temperature(items: &[Scored]) -> f64 {
    let (mut lo, mut hi) = ((1.0 / BETA_RANGE).ln(), BETA_RANGE.ln());
    if items.is_empty() {
        return 1.0;
    }
    if slope(items, lo.exp()) >= 0.0 {
        return 1.0 / lo.exp();
    }
    if slope(items, hi.exp()) <= 0.0 {
        return 1.0 / hi.exp();
    }
    for _ in 0..BISECT {
        let mid = (lo + hi) / 2.0;
        if slope(items, mid.exp()) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    1.0 / ((lo + hi) / 2.0).exp()
}

pub fn nll(items: &[Scored], t: f64) -> f64 {
    let (l, w) = items
        .iter()
        .map(|it| {
            let mut p: Vec<f64> = it.u.iter().map(|x| x / t).collect();
            softmax(&mut p);
            (
                -it.weight * p[it.target].max(f64::MIN_POSITIVE).ln(),
                it.weight,
            )
        })
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    l / w.max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy(seed: u64) -> Set {
        let mut s = Set::new(3, 2);
        for n in 0..16u64 {
            let k = (n % 4) as usize;
            let mut rows = Vec::new();
            for j in 0..k {
                rows.extend([
                    uniform(seed, n * 64 + j as u64) * 2.0 - 1.0,
                    uniform(seed ^ 1, n * 64 + j as u64),
                    if j == 0 { 1.0 } else { 0.0 },
                ]);
            }
            let ment = [k as f32, uniform(seed ^ 2, n)];
            let mut q: Vec<f32> = (0..k + 2)
                .map(|j| uniform(seed ^ 4, n * 64 + j as u64))
                .collect();
            let z: f32 = q.iter().sum();
            for x in q.iter_mut() {
                *x /= z;
            }
            s.push(&rows, &ment, &q, 0.5 + uniform(seed ^ 3, n));
        }
        s
    }

    #[test]
    fn listwise_softmax_gradients_with_soft_targets_match_finite_differences() {
        let set = toy(7);
        let mut sc = Scorer::new(3, 2, 11);
        for (k, p) in sc.cand.params.iter_mut().enumerate() {
            *p += (uniform(5, k as u64) - 0.5) / 2.0;
        }
        for (k, p) in sc.ment.params.iter_mut().enumerate() {
            *p += (uniform(6, k as u64) - 0.5) / 2.0;
        }
        let all: Vec<u32> = (0..set.len() as u32).collect();
        let (_, gc, gm) = sc.loss_grad(&set, &all);
        let h = 1.0 / 1024.0;
        let mut checked = 0;
        for net in 0..2 {
            let n = if net == 0 {
                sc.cand.params.len()
            } else {
                sc.ment.params.len()
            };
            for k in (0..n).step_by(7) {
                let mut up = sc.clone();
                let mut down = sc.clone();
                if net == 0 {
                    up.cand.params[k] += h;
                    down.cand.params[k] -= h;
                } else {
                    up.ment.params[k] += h;
                    down.ment.params[k] -= h;
                }
                let numeric = (up.loss(&set) - down.loss(&set)) / (2.0 * f64::from(h));
                let analytic = f64::from(if net == 0 { gc[k] } else { gm[k] });
                assert!(
                    (numeric - analytic).abs() < 2e-3 * (1.0 + numeric.abs()),
                    "net {net} param {k}: numeric {numeric} analytic {analytic}"
                );
                checked += 1;
            }
        }
        assert!(checked > 64);
    }

    #[test]
    fn fitting_learns_a_dominant_candidate_feature_and_the_none_option() {
        let mut set = Set::new(2, 1);
        for n in 0..1024u64 {
            let good = (n % 4) as usize;
            let knock = n % 8 == 0;
            let mut rows = Vec::new();
            for j in 0..4 {
                if knock && j == good {
                    continue;
                }
                rows.extend([
                    if j == good { 1.0 } else { 0.0 },
                    uniform(3, n * 8 + j as u64),
                ]);
            }
            let k = rows.len() / 2;
            let target = if knock { k } else { good };
            set.push(&rows, &[k as f32], &one_hot(k + 2, target), 1.0);
        }
        let mut sc = Scorer::new(2, 1, 1);
        sc.standardise(&set);
        let losses = sc.fit(&set, 256, 9);
        assert!(losses[255] < losses[0] / 4.0, "{losses:?}");
        let mut w = Work::default();
        let (c, m) = set.rows(1);
        let mut p = sc.scores(c, m, &mut w);
        softmax(&mut p);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p[1] > 0.75, "{p:?}");
        let (c, m) = set.rows(0);
        let mut p = sc.scores(c, m, &mut w);
        softmax(&mut p);
        assert!(p[3] > 0.5, "{p:?}");
    }

    #[test]
    fn temperature_fit_recovers_a_known_scale() {
        let mut items = Vec::new();
        for n in 0..4096u64 {
            let u: Vec<f64> = (0..4)
                .map(|j| f64::from(uniform(13, n * 4 + j)) * 8.0)
                .collect();
            let mut p: Vec<f64> = u.iter().map(|x| x / 2.0).collect();
            softmax(&mut p);
            let r = f64::from(uniform(17, n));
            let mut acc = 0.0;
            let mut target = 3;
            for (j, q) in p.iter().enumerate() {
                acc += q;
                if r < acc {
                    target = j;
                    break;
                }
            }
            items.push(Scored {
                u,
                target,
                weight: 1.0,
            });
        }
        let t = temperature(&items);
        assert!(t > 1.75 && t < 2.25, "{t}");
        assert!(nll(&items, t) <= nll(&items, 1.0));
        assert!(nll(&items, t) <= nll(&items, 4.0));
    }
}
