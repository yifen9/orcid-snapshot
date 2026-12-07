use crate::mention::mix;
use rayon::prelude::*;
use serde_json::{Value, json};

pub const HIDDEN: usize = 64;
const CONTEXT: usize = 2 * HIDDEN;
const BATCH: usize = 1 << 10;
const PIECE: usize = 1 << 6;
const RATE: f32 = 1.0 / 1024.0;
const BETA1: f32 = 1.0 - 1.0 / 8.0;
const BETA2: f32 = 1.0 - 1.0 / 1024.0;
const EPS: f32 = 1.0 / 16_777_216.0;
const DECAY: f32 = 1.0 / 65536.0;
const MIN_SPREAD: f64 = 1.0 / 65536.0;
const BISECT: usize = 64;
const BETA_RANGE: f64 = 64.0;
pub const BLOCK: usize = 1 << 12;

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

pub fn uniform(seed: u64, k: u64) -> f32 {
    (mix(seed ^ mix(k)) >> 40) as f32 / (1u64 << 24) as f32
}

pub fn ordered_sum(values: &[f64]) -> f64 {
    let parts: Vec<f64> = values
        .par_chunks(BLOCK)
        .map(|c| c.iter().sum::<f64>())
        .collect();
    parts.iter().sum()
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

pub trait Layout: Sync {
    type Head: Copy + Send + Sync;
    type Row: Copy + Send + Sync;
    fn expand(&self, head: &Self::Head, row: &Self::Row, out: &mut [f32]);
}

pub struct Set<H, R> {
    pub heads: Vec<H>,
    pub rows: Vec<R>,
    pub start: Vec<u64>,
    pub target: Vec<f32>,
    pub weight: Vec<f32>,
}

impl<H: Copy, R: Copy> Set<H, R> {
    pub fn new() -> Self {
        Set {
            heads: Vec::new(),
            rows: Vec::new(),
            start: vec![0],
            target: Vec::new(),
            weight: Vec::new(),
        }
    }

    pub fn push(&mut self, head: H, rows: &[R], target: &[f32], weight: f32) {
        self.heads.push(head);
        self.rows.extend_from_slice(rows);
        self.target.extend_from_slice(target);
        self.start.push(self.rows.len() as u64);
        self.weight.push(weight);
    }

    pub fn append(&mut self, other: Set<H, R>) {
        let base = self.rows.len() as u64;
        self.heads.extend(other.heads);
        self.rows.extend(other.rows);
        self.target.extend(other.target);
        self.start.extend(other.start[1..].iter().map(|x| x + base));
        self.weight.extend(other.weight);
    }

    pub fn len(&self) -> usize {
        self.weight.len()
    }

    pub fn options(&self) -> usize {
        self.rows.len()
    }

    pub fn range(&self, s: usize) -> std::ops::Range<usize> {
        self.start[s] as usize..self.start[s + 1] as usize
    }
}

impl<H: Copy, R: Copy> Default for Set<H, R> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct Net {
    pub d: usize,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub fixed: Vec<bool>,
    pub params: Vec<f32>,
    pub temperature: f64,
}

struct Offsets {
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
    wa: usize,
    wc: usize,
    bh: usize,
    v: usize,
    bo: usize,
    total: usize,
}

#[derive(Default)]
pub struct Work {
    x: Vec<f32>,
    a1: Vec<f32>,
    phi: Vec<f32>,
    h: Vec<f32>,
    ctx: Vec<f32>,
    arg: Vec<usize>,
    cc: Vec<f32>,
    g: Vec<f32>,
    gsum: Vec<f32>,
    dphi: Vec<f32>,
    dctx: Vec<f32>,
    dz: Vec<f32>,
    da: Vec<f32>,
}

impl Net {
    fn offsets(d: usize) -> Offsets {
        let w1 = 0;
        let b1 = w1 + HIDDEN * d;
        let w2 = b1 + HIDDEN;
        let b2 = w2 + HIDDEN * HIDDEN;
        let wa = b2 + HIDDEN;
        let wc = wa + HIDDEN * HIDDEN;
        let bh = wc + HIDDEN * CONTEXT;
        let v = bh + HIDDEN;
        let bo = v + HIDDEN;
        Offsets {
            w1,
            b1,
            w2,
            b2,
            wa,
            wc,
            bh,
            v,
            bo,
            total: bo + 1,
        }
    }

    pub fn new(d: usize, seed: u64) -> Self {
        let o = Self::offsets(d);
        let mut params = vec![0.0f32; o.total];
        let mut k = 0u64;
        let mut fill = |params: &mut [f32], start: usize, count: usize, fan_in: usize| {
            let a = (4.0 / fan_in.max(1) as f32).sqrt();
            for p in &mut params[start..start + count] {
                k += 1;
                *p = (2.0 * uniform(seed, k) - 1.0) * a;
            }
        };
        fill(&mut params, o.w1, HIDDEN * d, d);
        fill(&mut params, o.w2, HIDDEN * HIDDEN, HIDDEN);
        fill(&mut params, o.wa, HIDDEN * HIDDEN, HIDDEN + CONTEXT);
        fill(&mut params, o.wc, HIDDEN * CONTEXT, HIDDEN + CONTEXT);
        Net {
            d,
            mean: vec![0.0; d],
            scale: vec![1.0; d],
            fixed: vec![false; d],
            params,
            temperature: 1.0,
        }
    }

    pub fn standardise<L: Layout>(&mut self, layout: &L, set: &Set<L::Head, L::Row>) {
        let d = self.d;
        let parts: Vec<(Vec<f64>, Vec<f64>, u64)> = (0..set.len())
            .collect::<Vec<usize>>()
            .par_chunks(BLOCK)
            .map(|chunk| {
                let mut sum = vec![0.0f64; d];
                let mut sq = vec![0.0f64; d];
                let mut x = vec![0.0f32; d];
                let mut n = 0u64;
                for &s in chunk {
                    for r in set.range(s) {
                        layout.expand(&set.heads[s], &set.rows[r], &mut x);
                        for k in 0..d {
                            let v = f64::from(x[k]);
                            sum[k] += v;
                            sq[k] += v * v;
                        }
                        n += 1;
                    }
                }
                (sum, sq, n)
            })
            .collect();
        let mut sum = vec![0.0f64; d];
        let mut sq = vec![0.0f64; d];
        let mut n = 0u64;
        for (a, b, c) in parts {
            for k in 0..d {
                sum[k] += a[k];
                sq[k] += b[k];
            }
            n += c;
        }
        if n == 0 {
            return;
        }
        for k in 0..d {
            if self.fixed[k] {
                continue;
            }
            let m = sum[k] / n as f64;
            let var = (sq[k] / n as f64 - m * m).max(0.0);
            let s = var.sqrt();
            if s > MIN_SPREAD {
                self.mean[k] = m as f32;
                self.scale[k] = (1.0 / s) as f32;
                self.fixed[k] = true;
            } else {
                self.mean[k] = 0.0;
                self.scale[k] = 0.0;
            }
        }
    }

    fn forward(&self, k: usize, w: &mut Work) -> Vec<f64> {
        let d = self.d;
        let o = Self::offsets(d);
        let p = &self.params;
        for r in 0..k {
            let x = &mut w.x[r * d..(r + 1) * d];
            for (j, v) in x.iter_mut().enumerate() {
                *v = (*v - self.mean[j]) * self.scale[j];
            }
        }
        w.a1.clear();
        w.a1.resize(k * HIDDEN, 0.0);
        w.phi.clear();
        w.phi.resize(k * HIDDEN, 0.0);
        w.h.clear();
        w.h.resize(k * HIDDEN, 0.0);
        for r in 0..k {
            let x = &w.x[r * d..(r + 1) * d];
            let a1 = &mut w.a1[r * HIDDEN..(r + 1) * HIDDEN];
            for (q, out) in a1.iter_mut().enumerate() {
                let s = dot(&p[o.w1 + q * d..o.w1 + (q + 1) * d], x) + p[o.b1 + q];
                *out = s.max(0.0);
            }
            let a1 = &w.a1[r * HIDDEN..(r + 1) * HIDDEN];
            let phi = &mut w.phi[r * HIDDEN..(r + 1) * HIDDEN];
            for (q, out) in phi.iter_mut().enumerate() {
                let s = dot(&p[o.w2 + q * HIDDEN..o.w2 + (q + 1) * HIDDEN], a1) + p[o.b2 + q];
                *out = s.max(0.0);
            }
        }
        w.ctx.clear();
        w.ctx.resize(CONTEXT, 0.0);
        w.arg.clear();
        w.arg.resize(HIDDEN, 0);
        let inv = 1.0 / k.max(1) as f32;
        for q in 0..HIDDEN {
            let mut sum = 0.0f32;
            let mut best = f32::NEG_INFINITY;
            let mut at = 0;
            for r in 0..k {
                let v = w.phi[r * HIDDEN + q];
                sum += v;
                if v > best {
                    best = v;
                    at = r;
                }
            }
            w.ctx[q] = sum * inv;
            w.ctx[HIDDEN + q] = if k > 0 { best } else { 0.0 };
            w.arg[q] = at;
        }
        w.cc.clear();
        w.cc.resize(HIDDEN, 0.0);
        for q in 0..HIDDEN {
            w.cc[q] = dot(&p[o.wc + q * CONTEXT..o.wc + (q + 1) * CONTEXT], &w.ctx) + p[o.bh + q];
        }
        let mut u = Vec::with_capacity(k);
        for r in 0..k {
            let phi = &w.phi[r * HIDDEN..(r + 1) * HIDDEN];
            let h = &mut w.h[r * HIDDEN..(r + 1) * HIDDEN];
            for (q, out) in h.iter_mut().enumerate() {
                let s = dot(&p[o.wa + q * HIDDEN..o.wa + (q + 1) * HIDDEN], phi) + w.cc[q];
                *out = s.max(0.0);
            }
            let h = &w.h[r * HIDDEN..(r + 1) * HIDDEN];
            u.push(f64::from(dot(&p[o.v..o.v + HIDDEN], h) + p[o.bo]));
        }
        u
    }

    pub fn scores<L: Layout>(
        &self,
        layout: &L,
        head: &L::Head,
        rows: &[L::Row],
        w: &mut Work,
    ) -> Vec<f64> {
        let d = self.d;
        w.x.clear();
        w.x.resize(rows.len() * d, 0.0);
        for (r, row) in rows.iter().enumerate() {
            layout.expand(head, row, &mut w.x[r * d..(r + 1) * d]);
        }
        self.forward(rows.len(), w)
    }

    fn backward(&self, k: usize, du: &[f32], grad: &mut [f32], w: &mut Work) {
        let d = self.d;
        let o = Self::offsets(d);
        let p = &self.params;
        w.g.clear();
        w.g.resize(k * HIDDEN, 0.0);
        w.gsum.clear();
        w.gsum.resize(HIDDEN, 0.0);
        for (r, &dr) in du.iter().enumerate().take(k) {
            if dr == 0.0 {
                continue;
            }
            let h = &w.h[r * HIDDEN..(r + 1) * HIDDEN];
            axpy(&mut grad[o.v..o.v + HIDDEN], dr, h);
            grad[o.bo] += dr;
            let g = &mut w.g[r * HIDDEN..(r + 1) * HIDDEN];
            for ((gq, &hq), &vq) in g.iter_mut().zip(h).zip(&p[o.v..o.v + HIDDEN]) {
                if hq > 0.0 {
                    *gq = dr * vq;
                }
            }
            for (s, &gq) in w.gsum.iter_mut().zip(g.iter()) {
                *s += gq;
            }
        }
        for q in 0..HIDDEN {
            let gq = w.gsum[q];
            if gq != 0.0 {
                grad[o.bh + q] += gq;
                axpy(
                    &mut grad[o.wc + q * CONTEXT..o.wc + (q + 1) * CONTEXT],
                    gq,
                    &w.ctx,
                );
            }
        }
        w.dctx.clear();
        w.dctx.resize(CONTEXT, 0.0);
        for q in 0..HIDDEN {
            let gq = w.gsum[q];
            if gq != 0.0 {
                axpy(
                    &mut w.dctx,
                    gq,
                    &p[o.wc + q * CONTEXT..o.wc + (q + 1) * CONTEXT],
                );
            }
        }
        let inv = 1.0 / k.max(1) as f32;
        w.dphi.clear();
        w.dphi.resize(k * HIDDEN, 0.0);
        for r in 0..k {
            let g = &w.g[r * HIDDEN..(r + 1) * HIDDEN];
            let phi = &w.phi[r * HIDDEN..(r + 1) * HIDDEN];
            let dphi = &mut w.dphi[r * HIDDEN..(r + 1) * HIDDEN];
            for (q, &gq) in g.iter().enumerate() {
                if gq != 0.0 {
                    axpy(
                        &mut grad[o.wa + q * HIDDEN..o.wa + (q + 1) * HIDDEN],
                        gq,
                        phi,
                    );
                    axpy(dphi, gq, &p[o.wa + q * HIDDEN..o.wa + (q + 1) * HIDDEN]);
                }
            }
            for (x, &c) in dphi.iter_mut().zip(&w.dctx[..HIDDEN]) {
                *x += c * inv;
            }
        }
        for q in 0..HIDDEN {
            if k > 0 {
                w.dphi[w.arg[q] * HIDDEN + q] += w.dctx[HIDDEN + q];
            }
        }
        for r in 0..k {
            w.dz.clear();
            w.dz.resize(HIDDEN, 0.0);
            let phi = &w.phi[r * HIDDEN..(r + 1) * HIDDEN];
            let dphi = &w.dphi[r * HIDDEN..(r + 1) * HIDDEN];
            for ((z, &f), &d) in w.dz.iter_mut().zip(phi).zip(dphi) {
                if f > 0.0 {
                    *z = d;
                }
            }
            let a1 = &w.a1[r * HIDDEN..(r + 1) * HIDDEN];
            w.da.clear();
            w.da.resize(HIDDEN, 0.0);
            for q in 0..HIDDEN {
                let dq = w.dz[q];
                if dq != 0.0 {
                    grad[o.b2 + q] += dq;
                    axpy(
                        &mut grad[o.w2 + q * HIDDEN..o.w2 + (q + 1) * HIDDEN],
                        dq,
                        a1,
                    );
                    axpy(
                        &mut w.da,
                        dq,
                        &p[o.w2 + q * HIDDEN..o.w2 + (q + 1) * HIDDEN],
                    );
                }
            }
            let x = &w.x[r * d..(r + 1) * d];
            for q in 0..HIDDEN {
                if a1[q] > 0.0 && w.da[q] != 0.0 {
                    let dq = w.da[q];
                    grad[o.b1 + q] += dq;
                    axpy(&mut grad[o.w1 + q * d..o.w1 + (q + 1) * d], dq, x);
                }
            }
        }
    }

    fn sample_grad<L: Layout>(
        &self,
        layout: &L,
        set: &Set<L::Head, L::Row>,
        s: usize,
        grad: &mut [f32],
        w: &mut Work,
    ) -> f64 {
        let range = set.range(s);
        let rows = &set.rows[range.clone()];
        let q = &set.target[range];
        let mut u = self.scores(layout, &set.heads[s], rows, w);
        softmax(&mut u);
        let weight = f64::from(set.weight[s]);
        let loss = -weight
            * u.iter()
                .zip(q)
                .filter(|x| *x.1 > 0.0)
                .map(|(p, &q)| f64::from(q) * p.max(f64::MIN_POSITIVE).ln())
                .sum::<f64>();
        if weight == 0.0 {
            return 0.0;
        }
        let du: Vec<f32> = u
            .iter()
            .zip(q)
            .map(|(p, &q)| (weight * (p - f64::from(q))) as f32)
            .collect();
        self.backward(rows.len(), &du, grad, w);
        loss
    }

    pub fn loss_grad<L: Layout>(
        &self,
        layout: &L,
        set: &Set<L::Head, L::Row>,
        samples: &[u32],
    ) -> (f64, Vec<f32>) {
        let n = self.params.len();
        let parts: Vec<(f64, Vec<f32>)> = samples
            .par_chunks(PIECE)
            .map(|piece| {
                let mut g = vec![0.0f32; n];
                let mut w = Work::default();
                let mut l = 0.0;
                for &s in piece {
                    l += self.sample_grad(layout, set, s as usize, &mut g, &mut w);
                }
                (l, g)
            })
            .collect();
        let mut loss = 0.0;
        let mut g = vec![0.0f32; n];
        for (l, a) in parts {
            loss += l;
            axpy(&mut g, 1.0, &a);
        }
        let scale = 1.0 / samples.len().max(1) as f32;
        for x in g.iter_mut() {
            *x *= scale;
        }
        (loss * f64::from(scale), g)
    }

    #[cfg(test)]
    pub fn loss<L: Layout>(&self, layout: &L, set: &Set<L::Head, L::Row>) -> f64 {
        let all: Vec<u32> = (0..set.len() as u32).collect();
        self.loss_grad(layout, set, &all).0
    }

    pub fn fit<L: Layout>(
        &mut self,
        layout: &L,
        set: &Set<L::Head, L::Row>,
        epochs: usize,
        seed: u64,
    ) -> Vec<f64> {
        let mut adam = Adam::new(self.params.len());
        let mut losses = Vec::with_capacity(epochs);
        for epoch in 0..epochs {
            let mut order: Vec<u32> = (0..set.len() as u32).collect();
            let key = mix(seed ^ mix(epoch as u64));
            order.par_sort_by_key(|&i| (mix(key ^ u64::from(i)), i));
            let mut total = 0.0;
            for batch in order.chunks(BATCH) {
                let (l, g) = self.loss_grad(layout, set, batch);
                total += l * batch.len() as f64;
                adam.step(&mut self.params, g);
            }
            losses.push(total / set.len().max(1) as f64);
        }
        losses
    }

    pub fn json(&self, inputs: &[String]) -> Value {
        json!({
            "inputs": inputs,
            "encoder": [self.d, HIDDEN, HIDDEN],
            "pooling": ["mean", "max"],
            "head": [HIDDEN + CONTEXT, HIDDEN, 1],
            "activation": "relu",
            "input_mean": self.mean,
            "input_scale": self.scale,
            "input_standardised": self.fixed,
            "params": self.params,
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
    pub q: Vec<f32>,
    pub weight: f64,
}

fn slope(items: &[Scored], beta: f64) -> f64 {
    let v: Vec<f64> = items
        .par_iter()
        .map(|it| {
            let mut p: Vec<f64> = it.u.iter().map(|x| x * beta).collect();
            softmax(&mut p);
            let mean: f64 = p.iter().zip(&it.u).map(|(a, b)| a * b).sum();
            let aim: f64 = it.q.iter().zip(&it.u).map(|(a, b)| f64::from(*a) * b).sum();
            it.weight * (mean - aim)
        })
        .collect();
    ordered_sum(&v)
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
    let v: Vec<(f64, f64)> = items
        .par_iter()
        .map(|it| {
            let mut p: Vec<f64> = it.u.iter().map(|x| x / t).collect();
            softmax(&mut p);
            let l: f64 = p
                .iter()
                .zip(&it.q)
                .filter(|x| *x.1 > 0.0)
                .map(|(p, &q)| -f64::from(q) * p.max(f64::MIN_POSITIVE).ln())
                .sum();
            (it.weight * l, it.weight)
        })
        .collect();
    let l: Vec<f64> = v.iter().map(|x| x.0).collect();
    let w: Vec<f64> = v.iter().map(|x| x.1).collect();
    ordered_sum(&l) / ordered_sum(&w).max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dense;

    impl Layout for Dense {
        type Head = f32;
        type Row = [f32; 4];
        fn expand(&self, head: &f32, row: &[f32; 4], out: &mut [f32]) {
            out[..3].copy_from_slice(&row[..3]);
            out[3] = *head;
        }
    }

    fn toy(seed: u64) -> Set<f32, [f32; 4]> {
        let mut s = Set::new();
        for n in 0..16u64 {
            let k = 1 + (n % 4) as usize;
            let rows: Vec<[f32; 4]> = (0..k)
                .map(|j| {
                    [
                        uniform(seed, n * 64 + j as u64) * 2.0 - 1.0,
                        uniform(seed ^ 1, n * 64 + j as u64),
                        if j == 0 { 1.0 } else { 0.0 },
                        0.0,
                    ]
                })
                .collect();
            let mut q: Vec<f32> = (0..k)
                .map(|j| uniform(seed ^ 4, n * 64 + j as u64))
                .collect();
            let z: f32 = q.iter().sum();
            for x in q.iter_mut() {
                *x /= z;
            }
            s.push(uniform(seed ^ 2, n), &rows, &q, 0.5 + uniform(seed ^ 3, n));
        }
        s
    }

    #[test]
    fn the_pooled_set_network_gradients_match_finite_differences() {
        let layout = Dense;
        let set = toy(7);
        let mut net = Net::new(4, 11);
        for (k, p) in net.params.iter_mut().enumerate() {
            *p += (uniform(5, k as u64) - 0.5) / 4.0;
        }
        let all: Vec<u32> = (0..set.len() as u32).collect();
        let (_, g) = net.loss_grad(&layout, &set, &all);
        let h = 1.0 / 1024.0;
        let mut checked = 0;
        for k in (0..net.params.len()).step_by(61) {
            let mut up = net.clone();
            let mut down = net.clone();
            up.params[k] += h;
            down.params[k] -= h;
            let numeric =
                (up.loss(&layout, &set) - down.loss(&layout, &set)) / (2.0 * f64::from(h));
            let analytic = f64::from(g[k]);
            assert!(
                (numeric - analytic).abs() < 4e-3 * (1.0 + numeric.abs()),
                "param {k}: numeric {numeric} analytic {analytic}"
            );
            checked += 1;
        }
        assert!(checked > 64);
    }

    #[test]
    fn a_constant_input_has_no_effect_until_a_training_set_where_it_varies_standardises_it() {
        let layout = Dense;
        let set = toy(3);
        let mut net = Net::new(4, 1);
        let mut constant = Set::new();
        for s in 0..set.len() {
            let rows: Vec<[f32; 4]> = set.rows[set.range(s)].to_vec();
            constant.push(0.5f32, &rows, &set.target[set.range(s)], 1.0);
        }
        net.standardise(&layout, &constant);
        assert_eq!(net.scale[3], 0.0);
        assert!(net.scale[0] > 0.0);
        let mut w = Work::default();
        let rows = &set.rows[set.range(5)];
        let a = net.scores(&layout, &0.5, rows, &mut w);
        let b = net.scores(&layout, &1024.0, rows, &mut w);
        assert_eq!(a, b);
        let before = (net.mean[0], net.scale[0]);
        net.standardise(&layout, &set);
        assert!(net.scale[3] > 0.0);
        assert_eq!((net.mean[0], net.scale[0]), before);
    }

    #[test]
    fn fitting_learns_a_dominant_feature_and_the_none_row() {
        let layout = Dense;
        let mut set = Set::new();
        for n in 0..1024u64 {
            let good = (n % 4) as usize;
            let knock = n % 8 == 0;
            let mut rows = Vec::new();
            for j in 0..4 {
                if knock && j == good {
                    continue;
                }
                rows.push([
                    if j == good { 1.0 } else { 0.0 },
                    uniform(3, n * 8 + j as u64),
                    0.0,
                    0.0,
                ]);
            }
            rows.push([0.0, 0.0, 1.0, 0.0]);
            let k = rows.len();
            let target = if knock { k - 1 } else { good };
            let mut q = vec![0.0f32; k];
            q[target] = 1.0;
            set.push(0.0, &rows, &q, 1.0);
        }
        let mut net = Net::new(4, 1);
        net.standardise(&layout, &set);
        let losses = net.fit(&layout, &set, 128, 9);
        assert!(losses[127] < losses[0] / 4.0, "{losses:?}");
        let mut w = Work::default();
        let mut p = net.scores(&layout, &0.0, &set.rows[set.range(1)], &mut w);
        softmax(&mut p);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p[1] > 0.75, "{p:?}");
        let mut p = net.scores(&layout, &0.0, &set.rows[set.range(0)], &mut w);
        softmax(&mut p);
        assert!(p[3] > 0.5, "{p:?}");
    }

    #[test]
    fn temperature_fit_recovers_a_known_scale_with_soft_targets() {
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
            let mut q = vec![0.0f32; 4];
            q[target] = 1.0;
            items.push(Scored { u, q, weight: 1.0 });
        }
        let t = temperature(&items);
        assert!(t > 1.75 && t < 2.25, "{t}");
        assert!(nll(&items, t) <= nll(&items, 1.0));
        assert!(nll(&items, t) <= nll(&items, 4.0));
    }
}
