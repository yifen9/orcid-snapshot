use crate::mention::mix;
use anyhow::{Result, bail};
use rayon::prelude::*;

pub const NONE: u32 = u32::MAX - 1;
pub const OTHER: u32 = u32::MAX;
pub const UNIT: f64 = 4_294_967_296.0;
pub const PARTS: u64 = 16;
pub const FLOOR: f64 = 1.0 / 256.0;
pub const LIST: usize = 16;
pub const NO_KEY: u32 = u32::MAX;

pub type Each<'a, W> = dyn Fn(usize, &mut W) -> Vec<(u32, f32)> + Sync + 'a;

#[derive(Default)]
pub struct Posts {
    pub start: Vec<u32>,
    pub entries: Vec<(u32, f32)>,
}

impl Posts {
    pub fn of(&self, i: usize) -> &[(u32, f32)] {
        &self.entries[self.start[i] as usize..self.start[i + 1] as usize]
    }

    pub fn collect<W: Default + Send>(n: usize, chunk: usize, f: &Each<'_, W>) -> Result<Self> {
        let mut p = Posts {
            start: Vec::with_capacity(n + 1),
            entries: Vec::new(),
        };
        p.start.push(0);
        for s in (0..n).step_by(chunk.max(1)) {
            let e = (s + chunk).min(n);
            let lists: Vec<Vec<(u32, f32)>> = (s..e)
                .into_par_iter()
                .map_init(W::default, |w, i| f(i, w))
                .collect();
            for l in lists {
                p.entries.extend(l);
                if p.entries.len() >= u32::MAX as usize {
                    bail!("first-order posteriors exceed a u32 offset");
                }
                p.start.push(p.entries.len() as u32);
            }
        }
        Ok(p)
    }
}

pub fn floor_into_other(p: &mut Vec<(u32, f64)>) {
    let mut other = 0.0;
    p.retain(|&(o, x)| {
        if o == OTHER || x < FLOOR {
            other += x;
            false
        } else {
            true
        }
    });
    if other > 0.0 {
        p.push((OTHER, other));
    }
    p.sort_by_key(|x| x.0);
}

#[derive(Default)]
pub struct Agg {
    head: Vec<(u64, u32)>,
    opts: Vec<u32>,
    mass: Vec<[u64; 4]>,
    order: Vec<u32>,
    fold: Vec<[u64; 4]>,
    id_head: Vec<(u64, u32)>,
    ids: Vec<(u32, u32)>,
    id_mass: Vec<[u64; 4]>,
    pub contributors: u64,
    pub excluded_contributors: u64,
}

pub struct Source<'a> {
    pub n: usize,
    pub key: &'a (dyn Fn(usize) -> u32 + Sync),
    pub person: &'a (dyn Fn(usize) -> u64 + Sync),
    pub fold: &'a (dyn Fn(usize) -> u8 + Sync),
    pub id: &'a (dyn Fn(usize) -> u32 + Sync),
    pub excluded: &'a (dyn Fn(usize) -> bool + Sync),
    pub posts: &'a Posts,
}

#[derive(Clone, Debug, Default)]
pub struct Reading {
    pub n: f64,
    pub none: f64,
    pub other: f64,
    pub top: Vec<(u32, f64)>,
    pub truncated: bool,
    key: u32,
    fold: usize,
    mask: (usize, usize),
    total: u64,
}

fn sum3(m: &[u64; 4], fold: usize) -> u64 {
    let mut s = 0u64;
    for (g, v) in m.iter().enumerate() {
        if g != fold {
            s += v;
        }
    }
    s
}

impl Agg {
    pub fn entries(&self) -> usize {
        self.opts.len()
    }

    pub fn id_entries(&self) -> usize {
        self.ids.len()
    }

    pub fn build(keys: usize, src: &Source) -> Self {
        let mut agg = Agg {
            head: vec![(0, 0); keys],
            id_head: vec![(0, 0); keys],
            ..Agg::default()
        };
        for part in 0..PARTS {
            let mut ms: Vec<(u32, u64, u32)> = (0..src.n)
                .into_par_iter()
                .filter_map(|i| {
                    let k = (src.key)(i);
                    if k == NO_KEY || (src.excluded)(i) || mix(u64::from(k)) % PARTS != part {
                        return None;
                    }
                    Some((k, (src.person)(i), i as u32))
                })
                .collect();
            ms.par_sort_unstable();
            let mut weight = vec![0.0f64; ms.len()];
            let mut a = 0;
            while a < ms.len() {
                let mut b = a;
                while b < ms.len() && (ms[b].0, ms[b].1) == (ms[a].0, ms[a].1) {
                    b += 1;
                }
                agg.contributors += 1;
                let w = 1.0 / (b - a) as f64;
                for x in &mut weight[a..b] {
                    *x = w;
                }
                a = b;
            }
            let mut tuples: Vec<(u32, u32, u32, u8, u64)> =
                ms.par_iter()
                    .zip(weight.par_iter())
                    .flat_map_iter(|(&(k, _, i), &w)| {
                        let i = i as usize;
                        let f = (src.fold)(i);
                        let id = (src.id)(i);
                        src.posts.of(i).iter().map(move |&(o, x)| {
                            (k, o, id, f, (f64::from(x) * w * UNIT).round() as u64)
                        })
                    })
                    .collect();
            drop(ms);
            drop(weight);
            tuples.par_sort_unstable();
            let mut a = 0;
            while a < tuples.len() {
                let k = tuples[a].0;
                let mut b = a;
                while b < tuples.len() && tuples[b].0 == k {
                    b += 1;
                }
                let start = agg.opts.len();
                let mut total = [0u64; 4];
                let mut c = a;
                while c < b {
                    let o = tuples[c].1;
                    let mut m = [0u64; 4];
                    while c < b && tuples[c].1 == o {
                        m[tuples[c].3 as usize] += tuples[c].4;
                        c += 1;
                    }
                    for g in 0..4 {
                        total[g] += m[g];
                    }
                    agg.opts.push(o);
                    agg.mass.push(m);
                }
                let len = agg.opts.len() - start;
                agg.head[k as usize] = (start as u64, len as u32);
                let mut local: Vec<u32> = (0..len as u32).collect();
                local.sort_by(|&x, &y| {
                    let tx: u64 = agg.mass[start + x as usize].iter().sum();
                    let ty: u64 = agg.mass[start + y as usize].iter().sum();
                    ty.cmp(&tx).then(x.cmp(&y))
                });
                agg.order.extend(local);
                agg.fold.push(total);
                let mut ids: Vec<(u32, u32, u8, u64)> = tuples[a..b]
                    .iter()
                    .filter(|t| t.2 != 0)
                    .map(|t| (t.2, t.1, t.3, t.4))
                    .collect();
                ids.sort_unstable();
                let id_start = agg.ids.len();
                let mut c = 0;
                while c < ids.len() {
                    let (id, o) = (ids[c].0, ids[c].1);
                    let mut m = [0u64; 4];
                    while c < ids.len() && (ids[c].0, ids[c].1) == (id, o) {
                        m[ids[c].2 as usize] += ids[c].3;
                        c += 1;
                    }
                    agg.ids.push((id, o));
                    agg.id_mass.push(m);
                }
                agg.id_head[k as usize] = (id_start as u64, (agg.ids.len() - id_start) as u32);
                a = b;
            }
        }
        agg.fold_index();
        agg
    }

    fn fold_index(&mut self) {
        let mut totals = vec![[0u64; 4]; self.head.len()];
        let mut keys: Vec<(u64, usize)> = self
            .head
            .iter()
            .enumerate()
            .filter(|(_, h)| h.1 > 0)
            .map(|(k, h)| (h.0, k))
            .collect();
        keys.sort_unstable();
        for (pos, &(_, k)) in keys.iter().enumerate() {
            totals[k] = self.fold[pos];
        }
        self.fold = totals;
    }

    pub fn read(&self, key: u32, fold: usize, mask: u32, drop: &[u32]) -> Reading {
        let mut r = Reading {
            key,
            fold,
            ..Reading::default()
        };
        if key == NO_KEY || key as usize >= self.head.len() {
            return r;
        }
        let (start, len) = self.head[key as usize];
        if len == 0 {
            return r;
        }
        let start = start as usize;
        let (is, il) = self.id_head[key as usize];
        let (is, il) = (is as usize, il as usize);
        if mask != 0 {
            let block = &self.ids[is..is + il];
            let a = block.partition_point(|x| x.0 < mask);
            let b = block.partition_point(|x| x.0 <= mask);
            r.mask = (is + a, is + b);
        }
        let mut n = sum3(&self.fold[key as usize], fold);
        for j in r.mask.0..r.mask.1 {
            n -= sum3(&self.id_mass[j], fold);
        }
        if n == 0 {
            return r;
        }
        r.n = n as f64 / UNIT;
        r.total = n;
        let mut dropped = 0u64;
        for &d in drop {
            dropped += self.raw(&r, d);
        }
        r.none = (self.raw(&r, NONE) + dropped) as f64 / n as f64;
        r.other = self.raw(&r, OTHER) as f64 / n as f64;
        let mut best: Vec<(u64, u32)> = Vec::with_capacity(LIST + 1);
        for &l in &self.order[start..start + len as usize] {
            let j = start + l as usize;
            let o = self.opts[j];
            let total: u64 = self.mass[j].iter().sum();
            if best.len() > LIST && total < best[LIST].0 {
                break;
            }
            if o == NONE || o == OTHER || drop.contains(&o) {
                continue;
            }
            let v = self.value(&r, j);
            if v == 0 {
                continue;
            }
            let pos = best.partition_point(|b| b.0 > v || (b.0 == v && b.1 < o));
            if pos <= LIST {
                best.insert(pos, (v, o));
                best.truncate(LIST + 1);
            }
        }
        r.truncated = best.len() > LIST;
        best.truncate(LIST);
        r.top = best
            .into_iter()
            .map(|(v, o)| (o, v as f64 / n as f64))
            .collect();
        r
    }

    fn value(&self, r: &Reading, j: usize) -> u64 {
        let o = self.opts[j];
        let mut v = sum3(&self.mass[j], r.fold);
        if r.mask.1 > r.mask.0 {
            let block = &self.ids[r.mask.0..r.mask.1];
            if let Ok(p) = block.binary_search_by_key(&o, |x| x.1) {
                v -= sum3(&self.id_mass[r.mask.0 + p], r.fold);
            }
        }
        v
    }

    fn raw(&self, r: &Reading, o: u32) -> u64 {
        let (start, len) = self.head[r.key as usize];
        let slice = &self.opts[start as usize..start as usize + len as usize];
        match slice.binary_search(&o) {
            Ok(p) => self.value(r, start as usize + p),
            Err(_) => 0,
        }
    }

    pub fn share(&self, r: &Reading, o: u32) -> f64 {
        if r.total == 0 {
            return 0.0;
        }
        let n = r.total as f64;
        if o == NONE {
            return r.none;
        }
        if o == OTHER {
            return r.other;
        }
        self.raw(r, o) as f64 / n
    }
}

impl Reading {
    pub fn empty() -> Self {
        Reading::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reading_leaves_out_the_own_fold_and_every_holder_of_the_masked_id() {
        let lists: Vec<Vec<(u32, f32)>> = vec![
            vec![(7, 1.0)],
            vec![(7, 0.5), (NONE, 0.5)],
            vec![(9, 1.0)],
            vec![(9, 1.0)],
            vec![(7, 1.0)],
        ];
        let posts = Posts::collect(5, 2, &|i, _: &mut ()| lists[i].clone()).unwrap();
        let folds = [0u8, 1, 2, 2, 3];
        let ids = [3u32, 3, 0, 5, 0];
        let persons = [10u64, 11, 12, 13, 14];
        let excluded = [false, false, false, false, true];
        let src = Source {
            n: 5,
            key: &|_| 0,
            person: &|i| persons[i],
            fold: &|i| folds[i],
            id: &|i| ids[i],
            excluded: &|i| excluded[i],
            posts: &posts,
        };
        let agg = Agg::build(1, &src);
        assert_eq!(agg.excluded_contributors, 0);
        assert_eq!(agg.contributors, 4);
        let r = agg.read(0, 3, 0, &[]);
        assert_eq!(r.n, 4.0);
        assert_eq!(r.top, vec![(9, 0.5), (7, 0.375)]);
        assert_eq!(r.none, 0.125);
        let r = agg.read(0, 2, 3, &[]);
        assert_eq!(r.n, 0.0);
        assert!(r.top.is_empty());
        let r = agg.read(0, 0, 3, &[]);
        assert_eq!(r.n, 2.0);
        assert_eq!(r.top, vec![(9, 1.0)]);
        let r = agg.read(0, 3, 0, &[9]);
        assert_eq!(r.top, vec![(7, 0.375)]);
        assert_eq!(r.none, 0.625);
        assert_eq!(agg.share(&r, 9), 0.5);
    }

    #[test]
    fn each_person_weighs_one_per_key_split_over_their_mentions() {
        let lists: Vec<Vec<(u32, f32)>> = vec![vec![(1, 1.0)], vec![(2, 1.0)], vec![(2, 1.0)]];
        let posts = Posts::collect(3, 4, &|i, _: &mut ()| lists[i].clone()).unwrap();
        let persons = [1u64, 2, 2];
        let src = Source {
            n: 3,
            key: &|_| 0,
            person: &|i| persons[i],
            fold: &|_| 1,
            id: &|_| 0,
            excluded: &|_| false,
            posts: &posts,
        };
        let agg = Agg::build(1, &src);
        let r = agg.read(0, 0, 0, &[]);
        assert_eq!(r.n, 2.0);
        assert_eq!(r.top, vec![(1, 0.5), (2, 0.5)]);
    }

    #[test]
    fn small_masses_merge_into_other() {
        let mut p = vec![
            (3, 0.5),
            (4, 1.0 / 512.0),
            (OTHER, 0.25),
            (NONE, 0.25 - 1.0 / 512.0),
        ];
        floor_into_other(&mut p);
        assert_eq!(
            p,
            vec![
                (3, 0.5),
                (NONE, 0.25 - 1.0 / 512.0),
                (OTHER, 0.25 + 1.0 / 512.0)
            ]
        );
    }
}
