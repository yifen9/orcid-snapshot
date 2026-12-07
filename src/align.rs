use crate::geo::Gazetteer;
use crate::io::{Log, write_json};
use crate::logit::{self, Groups};
use crate::mention::{
    self, GROUPS, Mention, Mentions, NO_HOST, NO_ORG, NO_PUT, NO_SECTION, NO_SOURCE, NO_YEAR,
    SECTIONS, TABLES, calibration, excluded, fold, holdout, key_hash,
};
use crate::mlp::{Scored, Scorer, Set, Work, one_hot, softmax, temperature};
use crate::oa::{self, Oa};
use crate::ror::{KINDS, OWN_STATUS, Ror, SOURCES, TYPES, country, country_text};
use crate::table::{
    Writer, f32s, flags, opt_f32s, opt_strs, opt_u16s, opt_u32s, opt_u64s, scan, str_lists, strs,
    text_at, texts, u8s, u16s, values,
};
use anyhow::Result;
use arrow_array::types::{Float32Type, Float64Type, UInt32Type};
use arrow_array::{Array, PrimitiveArray, RecordBatch};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const KEEP: usize = 16;
pub const SAMPLE: usize = 1 << 20;
pub const KNOCKOUT: u64 = 8;
pub const CHUNK: usize = 1 << 20;
pub const ROUNDS: usize = 4;
pub const EPOCHS: usize = 2;
pub const PER_ID: usize = 1 << 8;
pub const SMOOTH: f64 = 4.0;
pub const CHECK: usize = 1 << 10;
pub const SEED: u64 = 1 << 32;
pub const FLOOR: f32 = 1.0 / 64.0;
pub const RHO_CAP: f32 = 1.0 - 1.0 / 65536.0;
pub const THRESHOLDS: [f64; 4] = [0.5, 0.75, 0.875, 0.9375];
pub const TOP_COUNTRIES: usize = 32;
const SALT_SAMPLE: u64 = 1;
const SALT_KNOCK: u64 = 2;
const SALT_PRIOR: u64 = 4;
const SALT_RHO: u64 = 8;
const SALT_CALIB: u64 = 16;
const SALT_CHECK: u64 = 32;
const LOWEST: usize = 32;
const LOWEST_MIN: u32 = 16;
const BINS: usize = 16;
const TYPE_BITS: usize = 9;

const C_COS: usize = 0;
const C_TEXT: usize = 1;
const C_KIND: usize = 2;
const C_HITS: usize = 6;
const C_SHARE: usize = 7;
const C_LOGSHARE: usize = 8;
const C_N: usize = 9;
const C_CSHARE: usize = 10;
const C_CLOGSHARE: usize = 11;
const C_CN: usize = 12;
const C_R: usize = 13;
const C_CR: usize = 14;
const C_OA: usize = 15;
const C_LOGOA: usize = 16;
const C_HAS_OA: usize = 17;
const C_REL: usize = 18;
const C_ACTIVE: usize = 19;
const C_CITY: usize = 20;
const C_ADMIN: usize = 21;
const C_CITY_STATED: usize = 22;
const C_COUNTRY: usize = 23;
const C_COUNTRY_STATED: usize = 24;
const C_VIA: usize = 25;
const C_TYPE: usize = 26;
const C_GROUP: usize = C_TYPE + TYPE_BITS;
pub const DC: usize = C_GROUP + GROUPS;

const M_COUNT: usize = 0;
const M_COS: usize = 1;
const M_NAME: usize = 2;
const M_N: usize = 3;
const M_R: usize = 4;
const M_OA: usize = 5;
const M_GROUP: usize = 6;
pub const DM: usize = M_GROUP + GROUPS;

pub const E_OWN: u16 = 1;
pub const E_SUCCESSOR: u16 = 2;
pub const E_NAME: u16 = 4;
pub const E_FORM: u16 = 8;
pub const E_OA: u16 = 16;
pub const E_TEXT: u16 = 32;
pub const E_TRUNCATED: u16 = 64;
pub const E_UNDATED: u16 = 128;
pub const E_OVERTURNED: u16 = 256;

pub fn candidate_inputs() -> Vec<String> {
    let mut n: Vec<String> = ["text_cosine", "text_neighbour"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    n.extend(KINDS.iter().map(|k| format!("name_{k}")));
    n.extend(
        [
            "log_name_hits",
            "form_share",
            "log_smoothed_form_share",
            "log_form_labelled",
            "form_city_share",
            "log_smoothed_form_city_share",
            "log_form_city_labelled",
            "log_smoothed_form_reliable_fraction",
            "log_smoothed_form_city_reliable_fraction",
            "oa_share",
            "log_oa_share",
            "oa_present",
            "oa_related_share",
            "log_oa_active_years",
            "city_matches_location",
            "city_or_region_matches_admin1",
            "city_stated",
            "country_matches",
            "country_stated",
            "via_successor",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    n.extend(TYPES.iter().map(|t| format!("type_{t}")));
    n.extend((0..GROUPS).map(Mention::group_name));
    n
}

pub fn mention_inputs() -> Vec<String> {
    let mut n: Vec<String> = [
        "log_candidates",
        "best_text_cosine",
        "any_exact_name",
        "log_form_labelled",
        "log_smoothed_form_reliable_fraction",
        "oa_present",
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
    pub names: PathBuf,
    pub neighbours: PathBuf,
    pub out: PathBuf,
    pub release: u16,
    pub release_name: String,
    pub residuals: Vec<String>,
    pub log: PathBuf,
}

#[derive(Default)]
pub struct FormStats {
    pub start: Vec<u64>,
    pub entries: Vec<(u32, u32, [f32; 4])>,
    pub contributors: u64,
    pub excluded_contributors: u64,
}

impl FormStats {
    pub fn build(ms: &Mentions) -> Self {
        Self::keyed(ms, &|i| ms.rows[i].form, ms.forms.len())
    }

    pub fn keyed(ms: &Mentions, key: &(dyn Fn(usize) -> u32 + Sync), keys: usize) -> Self {
        let mut raw: Vec<(u32, u64, u32, u32, u8, f64)> = ms
            .rows
            .par_iter()
            .enumerate()
            .flat_map_iter(|(i, m)| {
                let label = ms.label(m);
                let k = key(i);
                let skip = label.is_empty() || excluded(m.orcid) || k == u32::MAX;
                let w = 1.0 / label.len().max(1) as f64;
                let f = fold(m.orcid) as u8;
                label
                    .iter()
                    .filter(move |_| !skip)
                    .map(move |&t| (k, m.orcid, t, m.own, f, w))
            })
            .collect();
        raw.par_sort_unstable_by(|a, b| {
            (a.0, a.1, a.2, a.3, a.4)
                .cmp(&(b.0, b.1, b.2, b.3, b.4))
                .then(a.5.total_cmp(&b.5))
        });
        let mut contributors = 0u64;
        let mut start = 0;
        while start < raw.len() {
            contributors += 1;
            let mut end = start;
            let mut total = 0.0;
            while end < raw.len() && (raw[end].0, raw[end].1) == (raw[start].0, raw[start].1) {
                total += raw[end].5;
                end += 1;
            }
            for r in &mut raw[start..end] {
                r.5 /= total;
            }
            start = end;
        }
        raw.par_sort_unstable_by(|a, b| {
            (a.0, a.2, a.3, a.4)
                .cmp(&(b.0, b.2, b.3, b.4))
                .then(a.1.cmp(&b.1))
                .then(a.5.total_cmp(&b.5))
        });
        let mut s = FormStats {
            start: vec![0; keys + 1],
            entries: Vec::new(),
            contributors,
            excluded_contributors: raw.iter().filter(|r| excluded(r.1)).count() as u64,
        };
        let mut counts = vec![0u64; keys];
        let mut acc: Vec<f64> = Vec::new();
        let mut prev: Option<(u32, u32, u32)> = None;
        let flush = |s: &mut FormStats, acc: &mut Vec<f64>| {
            if let Some(last) = s.entries.last_mut() {
                for (k, v) in acc.iter().enumerate() {
                    last.2[k] = *v as f32;
                }
            }
            acc.clear();
            acc.resize(4, 0.0);
        };
        for &(f, _, r, own, k, w) in &raw {
            if prev != Some((f, r, own)) {
                flush(&mut s, &mut acc);
                s.entries.push((r, own, [0.0; 4]));
                counts[f as usize] += 1;
                prev = Some((f, r, own));
            }
            acc[k as usize] += w;
        }
        flush(&mut s, &mut acc);
        let mut total = 0u64;
        for (f, c) in counts.iter().enumerate() {
            s.start[f] = total;
            total += c;
        }
        s.start[keys] = total;
        s
    }

    pub fn of(
        &self,
        key: u32,
        exclude_fold: Option<usize>,
        exclude_own: Option<u32>,
        rho: &[f32],
    ) -> (f32, f32, Vec<(u32, f32)>) {
        let f = key as usize;
        if key == u32::MAX || f + 1 >= self.start.len() {
            return (0.0, 0.0, Vec::new());
        }
        let mut list: Vec<(u32, f64)> = Vec::new();
        let mut n = 0.0;
        let mut reliable = 0.0;
        for (r, own, mass) in &self.entries[self.start[f] as usize..self.start[f + 1] as usize] {
            if Some(*own) == exclude_own {
                continue;
            }
            let base: f64 = mass
                .iter()
                .enumerate()
                .filter(|(k, _)| Some(*k) != exclude_fold)
                .map(|(_, v)| f64::from(*v))
                .sum();
            n += base;
            let v = base * f64::from(rho[*own as usize]);
            reliable += v;
            if v <= 0.0 {
                continue;
            }
            match list.last_mut() {
                Some(last) if last.0 == *r => last.1 += v,
                _ => list.push((*r, v)),
            }
        }
        if n <= 0.0 {
            return (0.0, 0.0, Vec::new());
        }
        (
            n as f32,
            (reliable / n) as f32,
            list.into_iter().map(|(r, v)| (r, (v / n) as f32)).collect(),
        )
    }
}

#[derive(Default)]
pub struct Neighbours {
    pub start: Vec<u64>,
    pub entries: Vec<(u16, u32, f32)>,
}

fn cosines(b: &RecordBatch) -> Result<Vec<f32>> {
    let c = b
        .column_by_name("cosine")
        .ok_or_else(|| anyhow::anyhow!("missing cosine"))?;
    if let Some(a) = c.as_any().downcast_ref::<PrimitiveArray<Float32Type>>() {
        return Ok((0..a.len())
            .map(|k| if a.is_valid(k) { a.value(k) } else { 0.0 })
            .collect());
    }
    let a = c
        .as_any()
        .downcast_ref::<PrimitiveArray<Float64Type>>()
        .ok_or_else(|| anyhow::anyhow!("cosine is not a float"))?;
    Ok((0..a.len())
        .map(|k| {
            if a.is_valid(k) {
                a.value(k) as f32
            } else {
                0.0
            }
        })
        .collect())
}

impl Neighbours {
    pub fn load(path: &Path, ror: &Ror) -> Result<Self> {
        let mut raw: Vec<(u32, u16, u32, f32)> = Vec::new();
        if !path.exists() {
            return Ok(Neighbours::default());
        }
        scan(path, &["org_id", "country", "ror", "cosine"], |b| {
            let org = values::<UInt32Type>(b, "org_id")?;
            let cc = texts(b, "country")?;
            let id = texts(b, "ror")?;
            let cos = cosines(b)?;
            for (r, &cosine) in cos.iter().enumerate() {
                if !org.is_valid(r) || !id.is_valid(r) {
                    continue;
                }
                let bare = id.value(r).trim();
                let bare = bare.strip_prefix("https://ror.org/").unwrap_or(bare);
                let Some(idx) = ror.index(bare) else {
                    continue;
                };
                let c = text_at(cc, r).map_or(0, country);
                for t in ror.targets(idx).0 {
                    raw.push((org.value(r), c, t, cosine));
                }
            }
            Ok(())
        })?;
        raw.par_sort_unstable_by(|a, b| {
            (a.0, a.1, a.2)
                .cmp(&(b.0, b.1, b.2))
                .then(b.3.total_cmp(&a.3))
        });
        raw.dedup_by(|a, b| (a.0, a.1, a.2) == (b.0, b.1, b.2));
        let orgs = raw.last().map_or(0, |x| x.0 as usize + 1);
        let mut n = Neighbours {
            start: vec![0; orgs + 1],
            entries: Vec::with_capacity(raw.len()),
        };
        for x in &raw {
            n.start[x.0 as usize + 1] += 1;
            n.entries.push((x.1, x.2, x.3));
        }
        for k in 0..orgs {
            n.start[k + 1] += n.start[k];
        }
        Ok(n)
    }

    pub fn orgs(&self) -> usize {
        self.start.len().saturating_sub(1)
    }

    pub fn of(&self, org: u32, cc: u16) -> impl Iterator<Item = (u32, f32)> + '_ {
        let o = org as usize;
        let slice = if org == NO_ORG || o + 1 >= self.start.len() {
            &self.entries[0..0]
        } else {
            &self.entries[self.start[o] as usize..self.start[o + 1] as usize]
        };
        slice
            .iter()
            .filter(move |e| e.0 == cc || e.0 == 0)
            .map(|e| (e.1, e.2))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cand {
    pub ror: u32,
    pub kind: u8,
    pub hits: u8,
    pub share: f32,
    pub pick: f32,
    pub city_share: f32,
    pub oa: f32,
    pub rel: f32,
    pub cos: f32,
    pub text: bool,
    pub via: bool,
    pub city: bool,
    pub admin: bool,
    pub country: bool,
    pub keep: bool,
    pub own: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Built {
    pub cands: Vec<Cand>,
    pub n: f32,
    pub n_city: f32,
    pub r: f32,
    pub r_city: f32,
    pub any_name: bool,
    pub has_oa: bool,
    pub active: u8,
    pub truncated: bool,
    pub text: bool,
}

#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub mentions: &'a Mentions,
    pub ror: &'a Ror,
    pub gaz: &'a Gazetteer,
    pub stats: &'a FormStats,
    pub city_stats: &'a FormStats,
    pub city_key: &'a [u32],
    pub oa: &'a Oa,
    pub text: &'a Neighbours,
}

#[derive(Clone, Copy)]
pub struct View<'a> {
    pub internal: bool,
    pub rho: &'a [f32],
}

fn entry(cands: &mut Vec<Cand>, ror: u32) -> &mut Cand {
    let pos = match cands.iter().position(|c| c.ror == ror) {
        Some(p) => p,
        None => {
            cands.push(Cand {
                ror,
                ..Cand::default()
            });
            cands.len() - 1
        }
    };
    &mut cands[pos]
}

fn kind_score(kind: u8) -> f32 {
    match kind {
        1 | 2 => 1.0,
        3 => 0.5,
        4 => 0.25,
        _ => 0.0,
    }
}

fn ln1(x: f32) -> f32 {
    (1.0 + x).ln()
}

pub fn reliable_left(r: f32, shares: &[(u32, f32)], drop: Option<u32>) -> f32 {
    let gone: f32 = shares
        .iter()
        .filter(|x| Some(x.0) == drop)
        .map(|x| x.1)
        .sum();
    if gone <= 0.0 {
        return r;
    }
    if 1.0 - gone <= f32::EPSILON {
        return 0.0;
    }
    ((r - gone) / (1.0 - gone)).clamp(0.0, 1.0)
}

pub fn without(n: f32, shares: Vec<(u32, f32)>, drop: Option<u32>) -> (f32, Vec<(u32, f32)>) {
    let Some(d) = drop else {
        return (n, shares);
    };
    let gone: f32 = shares.iter().filter(|x| x.0 == d).map(|x| x.1).sum();
    let left = 1.0 - gone;
    if left <= f32::EPSILON {
        return (0.0, Vec::new());
    }
    (
        n * left,
        shares
            .into_iter()
            .filter(|x| x.0 != d)
            .map(|(r, s)| (r, s / left))
            .collect(),
    )
}

impl Ctx<'_> {
    pub fn contributes(&self, m: &Mention) -> bool {
        !self.mentions.label(m).is_empty() && !excluded(m.orcid)
    }

    pub fn build(
        &self,
        idx: usize,
        view: View,
        leave: bool,
        with_own: bool,
        drop: Option<u32>,
    ) -> Built {
        let m = &self.mentions.rows[idx];
        let own = self.mentions.own(m);
        let mut b = Built::default();
        let mut cands: Vec<Cand> = Vec::new();
        let gone = |r: u32| Some(r) == drop;
        if m.country != 0 && m.name != 0 {
            let mut hits = self
                .ror
                .name_hits(self.mentions.strings.text(m.name), m.country);
            hits.retain(|h| !gone(h.ror));
            let count = hits.len().min(255) as u8;
            for h in hits {
                let c = entry(&mut cands, h.ror);
                c.kind = if c.kind == 0 {
                    h.kind
                } else {
                    c.kind.min(h.kind)
                };
                c.hits = count;
                c.via |= h.via_successor;
                b.any_name = true;
            }
        }
        let fold_out = self.contributes(m).then(|| fold(m.orcid));
        let own_out = (leave && m.own != 0).then_some(m.own);
        let (n, r, shares) = self.stats.of(m.form, fold_out, own_out, view.rho);
        b.r = reliable_left(r, &shares, drop);
        let (n, shares) = without(n, shares, drop);
        b.n = n;
        let total: f32 = shares.iter().map(|x| x.1).sum();
        for (r, s) in shares {
            let c = entry(&mut cands, r);
            c.share = s;
            c.pick = s / total;
        }
        let (n_city, r_city, city_shares) =
            self.city_stats
                .of(self.city_key[idx], fold_out, own_out, view.rho);
        b.r_city = reliable_left(r_city, &city_shares, drop);
        let (n_city, city_shares) = without(n_city, city_shares, drop);
        b.n_city = n_city;
        for (r, s) in city_shares {
            if let Some(c) = cands.iter_mut().find(|c| c.ror == r) {
                c.city_share = s;
            }
        }
        for (r, cos) in self.text.of(m.org, m.country).filter(|x| !gone(x.0)) {
            let c = entry(&mut cands, r);
            c.cos = c.cos.max(cos);
            c.text = true;
            b.text = true;
        }
        if !view.internal && m.table == 0 {
            let list: Vec<(u32, f32)> = self
                .oa
                .of(idx)
                .iter()
                .copied()
                .filter(|x| !gone(x.0))
                .collect();
            b.active = self.oa.active[idx];
            b.has_oa = b.active > 0;
            for &(r, s) in &list {
                entry(&mut cands, r).oa = s;
            }
            if !list.is_empty() {
                for c in cands.iter_mut() {
                    let rel = &self.ror.related[c.ror as usize];
                    c.rel = list
                        .iter()
                        .filter(|(r, _)| rel.binary_search(r).is_ok())
                        .map(|x| x.1)
                        .sum();
                }
            }
        }
        let internal = view.internal;
        let score = |c: &Cand| -> f32 {
            let base = c.pick + kind_score(c.kind) + c.cos;
            if internal {
                base
            } else {
                base + c.oa + c.rel / 2.0
            }
        };
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|&a, &x| {
            score(&cands[x])
                .total_cmp(&score(&cands[a]))
                .then(cands[a].ror.cmp(&cands[x].ror))
        });
        b.truncated = order.len() > KEEP;
        for &k in order.iter().take(KEEP) {
            cands[k].keep = true;
        }
        if with_own {
            for &t in &own.targets {
                entry(&mut cands, t).own = true;
            }
        }
        cands.retain(|c| c.keep || c.own);
        cands.sort_by_key(|c| c.ror);
        for c in cands.iter_mut() {
            c.country = m.country != 0 && self.ror.countries[c.ror as usize].contains(&m.country);
            for &g in &self.ror.locations[c.ror as usize] {
                if m.city != 0 && self.gaz.names_of(g).binary_search(&m.city).is_ok() {
                    c.city = true;
                }
                let admin = self.gaz.admin_names_of(self.gaz.admin_of(g));
                if (m.city != 0 && admin.binary_search(&m.city).is_ok())
                    || (m.region != 0 && admin.binary_search(&m.region).is_ok())
                {
                    c.admin = true;
                }
            }
        }
        b.cands = cands;
        b
    }
}

pub fn features(
    b: &Built,
    m: &Mention,
    ror: &Ror,
    internal: bool,
    rows: &mut Vec<f32>,
) -> [f32; DM] {
    rows.clear();
    let g = m.group();
    let oa = !internal && b.has_oa;
    let smooth = |s: f32, n: f32| ((s * n + 1.0) / (n + 1.0)).ln();
    for c in &b.cands {
        let mut x = [0.0f32; DC];
        x[C_COS] = c.cos;
        x[C_TEXT] = f32::from(u8::from(c.text));
        if c.kind > 0 {
            x[C_KIND + usize::from(c.kind) - 1] = 1.0;
            x[C_HITS] = f32::from(c.hits).ln();
        }
        x[C_SHARE] = c.share;
        x[C_LOGSHARE] = smooth(c.share, b.n);
        x[C_N] = ln1(b.n);
        x[C_CSHARE] = c.city_share;
        x[C_CLOGSHARE] = smooth(c.city_share, b.n_city);
        x[C_CN] = ln1(b.n_city);
        x[C_R] = smooth(b.r, b.n);
        x[C_CR] = smooth(b.r_city, b.n_city);
        if oa {
            x[C_OA] = c.oa;
            x[C_LOGOA] = (c.oa + FLOOR).ln();
            x[C_HAS_OA] = 1.0;
            x[C_REL] = c.rel;
            x[C_ACTIVE] = ln1(f32::from(b.active));
        }
        x[C_CITY] = f32::from(u8::from(c.city));
        x[C_ADMIN] = f32::from(u8::from(c.admin));
        x[C_CITY_STATED] = f32::from(u8::from(m.city != 0));
        x[C_COUNTRY] = f32::from(u8::from(c.country));
        x[C_COUNTRY_STATED] = f32::from(u8::from(m.country != 0));
        x[C_VIA] = f32::from(u8::from(c.via));
        let types = ror.types[c.ror as usize];
        for t in 0..TYPE_BITS {
            if types & (1 << t) != 0 {
                x[C_TYPE + t] = 1.0;
            }
        }
        x[C_GROUP + g] = 1.0;
        rows.extend_from_slice(&x);
    }
    let mut k = 0usize;
    let mut best = 0.0f32;
    let mut name = false;
    for c in b.cands.iter().filter(|c| c.keep) {
        k += 1;
        best = best.max(c.cos);
        name |= c.kind > 0;
    }
    let mut y = [0.0f32; DM];
    y[M_COUNT] = ln1(k as f32);
    y[M_COS] = best;
    y[M_NAME] = f32::from(u8::from(name));
    y[M_N] = ln1(b.n);
    y[M_R] = smooth(b.r, b.n);
    if oa {
        y[M_OA] = 1.0;
    }
    y[M_GROUP + g] = 1.0;
    y
}

#[derive(Clone)]
pub struct Model {
    pub scorer: Scorer,
    pub check: Scorer,
    pub rho: Vec<f32>,
    pub shift: [f64; GROUPS],
    pub internal: bool,
}

impl Model {
    pub fn new(internal: bool, owns: usize) -> Self {
        Model {
            scorer: Scorer::new(DC, DM, SEED),
            check: Scorer::new(DC, DM, SEED),
            rho: vec![1.0; owns],
            shift: [0.0; GROUPS],
            internal,
        }
    }

    pub fn view(&self) -> View<'_> {
        View {
            internal: self.internal,
            rho: &self.rho,
        }
    }
}

pub struct Post {
    pub p: Vec<f64>,
    pub masked: Vec<f64>,
}

pub fn posterior(
    b: &Built,
    m: &Mention,
    targets: &[u32],
    model: &Model,
    ror: &Ror,
    w: &mut Work,
    rows: &mut Vec<f32>,
) -> Post {
    let ment = features(b, m, ror, model.internal, rows);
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
    if targets.is_empty() {
        p[k] += model.shift[m.group()];
        softmax(&mut p);
    } else {
        softmax(&mut p);
        mix_label(&mut p, b, targets, f64::from(model.rho[m.own as usize]));
    }
    Post { p, masked }
}

pub fn mass_on(b: &Built, p: &[f64], targets: &[u32]) -> f64 {
    targets
        .iter()
        .filter_map(|t| b.cands.iter().position(|c| c.ror == *t && c.keep))
        .map(|j| p[j])
        .sum::<f64>()
        .min(1.0)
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

pub fn source_name(s: u8) -> &'static str {
    match s {
        NO_SOURCE => "none",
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

pub fn mix_label(p: &mut [f64], b: &Built, targets: &[u32], rho: f64) {
    let k = b.cands.len();
    for x in p.iter_mut() {
        *x *= 1.0 - rho;
    }
    let share = rho / targets.len().max(1) as f64;
    for &t in targets {
        let j = b.cands.iter().position(|c| c.ror == t).unwrap_or(k + 1);
        p[j] += share;
    }
}

pub fn mixture_target(
    main: &Built,
    blind: &Built,
    p_blind: &[f64],
    labels: &[u32],
    rho: f64,
) -> Vec<f32> {
    let k = main.cands.len();
    let kb = blind.cands.len();
    let at = |ror: u32| {
        main.cands
            .iter()
            .position(|c| c.ror == ror)
            .unwrap_or(k + 1)
    };
    let mut q = vec![0.0f64; k + 2];
    let share = rho / labels.len().max(1) as f64;
    for &l in labels {
        q[at(l)] += share;
    }
    let rest = 1.0 - rho;
    for (j, c) in blind.cands.iter().enumerate() {
        q[at(c.ror)] += rest * p_blind[j];
    }
    q[k] += rest * p_blind[kb];
    q[k + 1] += rest * p_blind[kb + 1];
    q.into_iter().map(|x| x as f32).collect()
}

fn training_set(
    ctx: &Ctx,
    sample: &[u32],
    model: &Model,
    leave: bool,
    first: bool,
) -> (Set, usize, usize) {
    let rows = &ctx.mentions.rows;
    let parts: Vec<(Set, usize, usize)> = sample
        .par_chunks(1 << 12)
        .map(|chunk| {
            let mut s = Set::new(DC, DM);
            let mut feats = Vec::new();
            let mut blind_feats = Vec::new();
            let mut w = Work::default();
            let mut knocked = 0;
            let mut other = 0;
            for &i in chunk {
                let m = &rows[i as usize];
                let labels = ctx.mentions.label(m);
                let truth = labels[0];
                let knock = key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT);
                let b = ctx.build(
                    i as usize,
                    model.view(),
                    leave,
                    false,
                    knock.then_some(truth),
                );
                let ment = features(&b, m, ctx.ror, model.internal, &mut feats);
                let k = b.cands.len();
                knocked += usize::from(knock);
                if knock {
                    s.push(&feats, &ment, &one_hot(k + 2, k), 1.0);
                    continue;
                }
                other += usize::from(!b.cands.iter().any(|c| c.ror == truth));
                let rho = f64::from(model.rho[m.own as usize]);
                if first {
                    let q = mixture_target(&b, &b, &vec![0.0; k + 2], labels, 1.0);
                    s.push(&feats, &ment, &q, rho as f32);
                    continue;
                }
                let q = if leave {
                    let mut p = model.check.scores(&feats, &ment, &mut w);
                    softmax(&mut p);
                    mixture_target(&b, &b, &p, labels, rho)
                } else {
                    let blind = ctx.build(i as usize, model.view(), true, false, None);
                    let bm = features(&blind, m, ctx.ror, model.internal, &mut blind_feats);
                    let mut p = model.check.scores(&blind_feats, &bm, &mut w);
                    softmax(&mut p);
                    mixture_target(&b, &blind, &p, labels, rho)
                };
                s.push(&feats, &ment, &q, 1.0);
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

pub struct Reliability {
    pub rho: Vec<f32>,
    pub n: Vec<u32>,
    pub sum: Vec<f64>,
    pub mean: Vec<f64>,
}

pub fn own_meta(ms: &Mentions) -> Vec<(u8, u32)> {
    let mut meta = vec![(NO_SOURCE, 0u32); ms.owns.len()];
    for m in &ms.rows {
        if m.own != 0 && meta[m.own as usize].0 == NO_SOURCE {
            meta[m.own as usize] = (m.source, m.id);
        }
    }
    meta
}

pub fn shrink(sum: &[f64], n: &[u32], meta: &[(u8, u32)]) -> Reliability {
    let sources = SOURCES.len();
    let mut ssum = vec![0.0f64; sources];
    let mut sn = vec![0u64; sources];
    for (o, (&s, &c)) in sum.iter().zip(n).enumerate() {
        let src = meta[o].0 as usize;
        if src < sources {
            ssum[src] += s;
            sn[src] += u64::from(c);
        }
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
    let rho = (0..sum.len())
        .map(|o| {
            let src = meta[o].0 as usize;
            if o == 0 || src >= sources {
                return 0.0;
            }
            let r = (sum[o] + SMOOTH * mean[src]) / (f64::from(n[o]) + SMOOTH);
            (r as f32).clamp(0.0, RHO_CAP)
        })
        .collect();
    Reliability {
        rho,
        n: n.to_vec(),
        sum: sum.to_vec(),
        mean,
    }
}

fn reliability(
    ctx: &Ctx,
    pool: &[u32],
    model: &Model,
    meta: &[(u8, u32)],
    scored: bool,
) -> Reliability {
    let rows = &ctx.mentions.rows;
    let vals: Vec<f64> = pool
        .par_chunks(1 << 12)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            let mut feats = Vec::new();
            chunk
                .iter()
                .map(|&i| {
                    let m = &rows[i as usize];
                    let targets = ctx.mentions.label(m);
                    let b = ctx.build(i as usize, model.view(), true, false, None);
                    if !scored {
                        return mass_on(&b, &vec![1.0; b.cands.len() + 2], targets);
                    }
                    let ment = features(&b, m, ctx.ror, model.internal, &mut feats);
                    let mut p = model.check.scores(&feats, &ment, &mut w);
                    softmax(&mut p);
                    mass_on(&b, &p, targets)
                })
                .collect::<Vec<f64>>()
        })
        .collect();
    let owns = ctx.mentions.owns.len();
    let mut sum = vec![0.0f64; owns];
    let mut n = vec![0u32; owns];
    for (&i, v) in pool.iter().zip(&vals) {
        let o = rows[i as usize].own as usize;
        sum[o] += v;
        n[o] += 1;
    }
    shrink(&sum, &n, meta)
}

fn scored(ctx: &Ctx, list: &[u32], model: &Model) -> Vec<Scored> {
    let rows = &ctx.mentions.rows;
    list.par_chunks(1 << 12)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            let mut feats = Vec::new();
            chunk
                .iter()
                .map(|&i| {
                    let m = &rows[i as usize];
                    let truth = ctx.mentions.label(m)[0];
                    let b = ctx.build(i as usize, model.view(), false, false, None);
                    let ment = features(&b, m, ctx.ror, model.internal, &mut feats);
                    let k = b.cands.len();
                    Scored {
                        u: model.scorer.scores(&feats, &ment, &mut w),
                        target: b.cands.iter().position(|c| c.ror == truth).unwrap_or(k + 1),
                        weight: f64::from(model.rho[m.own as usize]),
                    }
                })
                .collect::<Vec<Scored>>()
        })
        .collect()
}

fn none_shift(ctx: &Ctx, unlabelled: &[u32], model: &Model, prior: f64) -> [(f64, f64); GROUPS] {
    let rows = &ctx.mentions.rows;
    let p: Vec<(usize, f64)> = unlabelled
        .par_chunks(1 << 12)
        .flat_map_iter(|chunk| {
            let mut w = Work::default();
            let mut feats = Vec::new();
            chunk
                .iter()
                .map(|&i| {
                    let m = &rows[i as usize];
                    let b = ctx.build(i as usize, model.view(), false, false, None);
                    let post = posterior(&b, m, &[], model, ctx.ror, &mut w, &mut feats);
                    (m.group(), post.masked[b.cands.len()])
                })
                .collect::<Vec<(usize, f64)>>()
        })
        .collect();
    let mut out = [(0.0, 0.0); GROUPS];
    for (g, slot) in out.iter_mut().enumerate() {
        let list: Vec<f64> = p.iter().filter(|x| x.0 == g).map(|x| x.1).collect();
        if !list.is_empty() {
            *slot = logit::em_prior(&list, prior);
        }
    }
    out
}

pub struct Pools {
    pub sample: Vec<u32>,
    pub reliability: Vec<u32>,
    pub calibration: Vec<u32>,
    pub unlabelled: Vec<u32>,
}

pub struct Fitted {
    pub model: Model,
    pub losses: Vec<Vec<f64>>,
    pub check_losses: Vec<Vec<f64>>,
    pub round_means: Vec<Vec<f64>>,
    pub retrievable_means: Vec<f64>,
    pub samples: usize,
    pub options: usize,
    pub knocked: usize,
    pub other: usize,
    pub prior: f64,
    pub shares: [f64; GROUPS],
    pub nll: (f64, f64),
    pub calibration_n: usize,
    pub reliability: Reliability,
}

pub fn fit_model(
    ctx: &Ctx,
    pools: &Pools,
    meta: &[(u8, u32)],
    internal: bool,
    epochs: usize,
    say: &dyn Fn(&str),
) -> Fitted {
    let mut model = Model::new(internal, ctx.mentions.owns.len());
    let mut losses = Vec::new();
    let mut check_losses = Vec::new();
    let mut round_means = Vec::new();
    let mut info = (0, 0, 0, 0);
    let mut rel = None;
    let r0 = reliability(ctx, &pools.reliability, &model, meta, false);
    say(&format!(
        "{} round 0 weights: retrievable share source means {:?}",
        if internal { "internal" } else { "full" },
        r0.mean
    ));
    model.rho = r0.rho;
    for round in 0..ROUNDS {
        let first = round == 0;
        let (set, knocked, other) = training_set(ctx, &pools.sample, &model, false, first);
        if round == 0 {
            model.scorer.standardise(&set);
        }
        let l = model.scorer.fit(&set, epochs, SEED ^ (round as u64 + 1));
        info = (set.len(), set.options(), knocked, other);
        drop(set);
        let (set, _, left_out) = training_set(ctx, &pools.sample, &model, true, first);
        if round == 0 {
            model.check.standardise(&set);
        }
        let lc = model.check.fit(&set, epochs, SEED ^ (round as u64 + 1));
        drop(set);
        let r = reliability(ctx, &pools.reliability, &model, meta, true);
        say(&format!(
            "{} round {round}: {} samples, {} options, {knocked} knocked out, {other} truth unlisted ({left_out} with the id left out), loss {l:?}, check loss {lc:?}, source means {:?}",
            if internal { "internal" } else { "full" },
            info.0,
            info.1,
            r.mean
        ));
        model.rho = r.rho.clone();
        losses.push(l);
        check_losses.push(lc);
        round_means.push(r.mean.clone());
        rel = Some(r);
    }
    let items = scored(ctx, &pools.calibration, &model);
    let t = temperature(&items);
    let nll = (crate::mlp::nll(&items, 1.0), crate::mlp::nll(&items, t));
    model.scorer.temperature = t;
    let prior = info.2 as f64 / info.0.max(1) as f64;
    let em = none_shift(ctx, &pools.unlabelled, &model, prior);
    let mut shares = [0.0; GROUPS];
    for g in 0..GROUPS {
        shares[g] = em[g].0;
        model.shift[g] = em[g].1;
    }
    say(&format!(
        "temperature {t:.4}, calibration log loss {:.5} -> {:.5}, none prior {prior:.4} -> {shares:?}",
        nll.0, nll.1
    ));
    Fitted {
        model,
        losses,
        check_losses,
        round_means,
        retrievable_means: r0.mean,
        samples: info.0,
        options: info.1,
        knocked: info.2,
        other: info.3,
        prior,
        shares,
        nll,
        calibration_n: items.len(),
        reliability: rel.unwrap_or(Reliability {
            rho: Vec::new(),
            n: Vec::new(),
            sum: Vec::new(),
            mean: Vec::new(),
        }),
    }
}

#[derive(Clone, Default)]
struct Eval {
    weighted: [Groups; 2],
    picked: [Groups; 2],
}

fn top_of(p: &[f64]) -> (usize, f64) {
    p.iter()
        .enumerate()
        .fold((0, -1.0), |a, (j, &x)| if x > a.1 { (j, x) } else { a })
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
                let truth = ctx.mentions.label(m)[0];
                let keys = metric_keys(m);
                for (v, model) in models.iter().enumerate() {
                    let b = ctx.build(i as usize, model.view(), false, false, None);
                    let post = posterior(&b, m, &[], model, ctx.ror, &mut w, &mut feats);
                    let k = b.cands.len();
                    let pos = b.cands.iter().position(|c| c.ror == truth);
                    let p_truth = pos.map_or(post.masked[k + 1], |j| post.masked[j]);
                    let (top, p_top) = top_of(&post.masked);
                    let correct = pos == Some(top);
                    let weight = f64::from(model.rho[m.own as usize]);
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
pub struct CandOut {
    pub ror: u32,
    pub p: [f32; 2],
    pub pm: [Option<f32>; 2],
    pub sel: [bool; 2],
    pub own: bool,
    pub kind: u8,
    pub share: f32,
    pub city_share: f32,
    pub oa: f32,
    pub rel: f32,
    pub cos: f32,
    pub city: bool,
    pub country: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Out {
    pub cands: Vec<CandOut>,
    pub p_none: [f32; 2],
    pub p_other: [f32; 2],
    pub pm_none: [Option<f32>; 2],
    pub pm_other: [Option<f32>; 2],
    pub rho: [Option<f32>; 2],
    pub top: Option<(u32, f32)>,
    pub n: f32,
    pub active: u8,
    pub flags: u16,
    pub deviation: f64,
}

pub fn infer(ctx: &Ctx, models: &[Model; 2], idx: usize) -> Out {
    let m = &ctx.mentions.rows[idx];
    let own = ctx.mentions.own(m);
    let targets = ctx.mentions.label(m);
    let labelled = !targets.is_empty();
    let mut w = Work::default();
    let mut feats = Vec::new();
    let mut out = Out::default();
    let mut flags = 0u16;
    for (v, model) in models.iter().enumerate() {
        let b = ctx.build(idx, model.view(), false, true, None);
        let post = posterior(&b, m, targets, model, ctx.ror, &mut w, &mut feats);
        let k = b.cands.len();
        out.deviation = out.deviation.max((post.p.iter().sum::<f64>() - 1.0).abs());
        if labelled {
            out.deviation = out
                .deviation
                .max((post.masked.iter().sum::<f64>() - 1.0).abs());
            out.pm_none[v] = Some(post.masked[k] as f32);
            out.pm_other[v] = Some(post.masked[k + 1] as f32);
            out.rho[v] = Some(model.rho[m.own as usize]);
        }
        out.p_none[v] = post.p[k] as f32;
        out.p_other[v] = post.p[k + 1] as f32;
        for (j, c) in b.cands.iter().enumerate() {
            let pos = match out.cands.iter().position(|x| x.ror == c.ror) {
                Some(q) => q,
                None => {
                    out.cands.push(CandOut {
                        ror: c.ror,
                        own: c.own,
                        kind: c.kind,
                        share: c.share,
                        city_share: c.city_share,
                        oa: c.oa,
                        rel: c.rel,
                        cos: c.cos,
                        city: c.city,
                        country: c.country,
                        ..CandOut::default()
                    });
                    out.cands.len() - 1
                }
            };
            let e = &mut out.cands[pos];
            e.p[v] = post.p[j] as f32;
            e.sel[v] = true;
            if labelled {
                e.pm[v] = Some(post.masked[j] as f32);
            }
        }
        if v == 0 {
            out.n = b.n;
            out.active = b.active;
            if b.n > 0.0 {
                flags |= E_FORM;
            }
            if b.has_oa {
                flags |= E_OA;
            }
        }
        if b.any_name {
            flags |= E_NAME;
        }
        if b.text {
            flags |= E_TEXT;
        }
        if b.truncated {
            flags |= E_TRUNCATED;
        }
    }
    if labelled {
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
            .then(a.ror.cmp(&x.ror))
    });
    if !own.targets.is_empty() {
        flags |= E_OWN;
        if out.cands.first().is_none_or(|c| !c.own) {
            flags |= E_OVERTURNED;
        }
    }
    if own.via_successor {
        flags |= E_SUCCESSOR;
    }
    if m.undated {
        flags |= E_UNDATED;
    }
    out.flags = flags;
    out.top = out
        .cands
        .first()
        .filter(|c| c.p[0] > 0.0)
        .map(|c| (c.ror, c.p[0]));
    out
}

fn internal_part(o: &Out) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    let mut list: Vec<&CandOut> = o.cands.iter().filter(|c| c.sel[1]).collect();
    list.sort_by_key(|c| c.ror);
    for c in list {
        v.push(u64::from(c.ror));
        v.push(u64::from(c.p[1].to_bits()));
        v.push(c.pm[1].map_or(u64::MAX, |x| u64::from(x.to_bits())));
    }
    for x in [o.p_none[1], o.p_other[1]] {
        v.push(u64::from(x.to_bits()));
    }
    for x in [o.pm_none[1], o.pm_other[1], o.rho[1]] {
        v.push(x.map_or(u64::MAX, |y| u64::from(y.to_bits())));
    }
    v
}

fn oa_check(ctx: &Ctx, models: &[Model; 2]) -> Value {
    let rows = &ctx.mentions.rows;
    let pool: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(k, _)| ctx.oa.active[*k] > 0)
        .map(|(k, m)| (key_hash(m, SALT_CHECK), k as u32))
        .collect();
    let picked = select(pool, CHECK);
    let empty = Oa::empty(rows.len());
    let hidden = Ctx { oa: &empty, ..*ctx };
    let (same, full_changed, labelled) = picked
        .par_iter()
        .map(|&i| {
            let a = infer(ctx, models, i as usize);
            let b = infer(&hidden, models, i as usize);
            (
                usize::from(internal_part(&a) == internal_part(&b)),
                usize::from(a.cands != b.cands || a.p_none != b.p_none),
                usize::from(!ctx.mentions.label(&rows[i as usize]).is_empty()),
            )
        })
        .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    json!({
        "mentions": picked.len(),
        "with_own_id": labelled,
        "internal_identical": same,
        "full_changed": full_changed,
        "passed": same == picked.len(),
    })
}

type Hist = (u64, [u64; 16], [u64; 16]);

#[derive(Clone, Default)]
pub struct Coverage {
    n: u64,
    at: [u64; 4],
    by_group: BTreeMap<usize, (u64, [u64; 4])>,
    unlabelled: BTreeMap<u16, Hist>,
}

impl Coverage {
    pub fn add(&mut self, m: &Mention, labelled: bool, p_top: f32, p_none: f32) {
        self.n += 1;
        let g = self.by_group.entry(m.group()).or_default();
        g.0 += 1;
        for (k, t) in THRESHOLDS.iter().enumerate() {
            if f64::from(p_top) >= *t {
                self.at[k] += 1;
                g.1[k] += 1;
            }
        }
        if !labelled {
            let u = self.unlabelled.entry(m.country).or_default();
            u.0 += 1;
            u.1[((p_top * 16.0) as usize).min(15)] += 1;
            u.2[((p_none * 16.0) as usize).min(15)] += 1;
        }
    }

    pub fn merge(mut self, o: Coverage) -> Coverage {
        self.n += o.n;
        for k in 0..4 {
            self.at[k] += o.at[k];
        }
        for (g, v) in o.by_group {
            let e = self.by_group.entry(g).or_default();
            e.0 += v.0;
            for k in 0..4 {
                e.1[k] += v.1[k];
            }
        }
        for (c, v) in o.unlabelled {
            let e = self.unlabelled.entry(c).or_default();
            e.0 += v.0;
            for k in 0..16 {
                e.1[k] += v.1[k];
                e.2[k] += v.2[k];
            }
        }
        self
    }

    pub fn json(&self) -> Value {
        let share = |n: u64, at: &[u64; 4]| -> Value {
            let mut o = serde_json::Map::new();
            o.insert("n".into(), json!(n));
            for (k, t) in ["1/2", "3/4", "7/8", "15/16"].iter().enumerate() {
                o.insert(format!("p_top>={t}"), json!(at[k] as f64 / n.max(1) as f64));
            }
            Value::Object(o)
        };
        let mut groups = serde_json::Map::new();
        for (g, v) in &self.by_group {
            groups.insert(Mention::group_name(*g), share(v.0, &v.1));
        }
        let mut countries: Vec<(&u16, &Hist)> = self.unlabelled.iter().collect();
        countries.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
        countries.truncate(TOP_COUNTRIES);
        let mut un = serde_json::Map::new();
        for (c, v) in countries {
            un.insert(
                country_text(*c).unwrap_or_else(|| "none".into()),
                json!({"n": v.0, "p_top_bins16": v.1.to_vec(), "p_none_bins16": v.2.to_vec()}),
            );
        }
        json!({
            "all": share(self.n, &self.at),
            "by_group": groups,
            "unlabelled_by_country": un,
        })
    }
}

fn write_chunk(
    ctx: &Ctx,
    range: std::ops::Range<usize>,
    outs: &[Out],
    mw: &mut Writer,
    cw: &mut Writer,
    release: u16,
) -> Result<()> {
    let mentions = ctx.mentions;
    let rows = &mentions.rows[range.clone()];
    let orcids: Vec<String> = rows.iter().map(|m| mentions.orcid_text(m.orcid)).collect();
    let puts: Vec<Option<u64>> = rows
        .iter()
        .map(|m| (m.put_code != NO_PUT).then_some(m.put_code))
        .collect();
    let hosts: Vec<Option<u16>> = rows
        .iter()
        .map(|m| (m.host != NO_HOST).then_some(m.host))
        .collect();
    let ror_id = |r: u32| ctx.ror.ids[r as usize].as_str();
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
        strs("form", rows.iter().map(|m| mentions.strings.text(m.name))),
        opt_strs("country", rows.iter().map(|m| country_text(m.country))),
        strs(
            "city_norm",
            rows.iter().map(|m| mentions.strings.text(m.city)),
        ),
        strs(
            "region_norm",
            rows.iter().map(|m| mentions.strings.text(m.region)),
        ),
        opt_u32s(
            "text_org_id",
            rows.iter()
                .map(|m| (m.org != NO_ORG).then_some(m.org))
                .collect(),
        ),
        opt_strs(
            "disambiguated_id",
            rows.iter()
                .map(|m| (m.id != 0).then(|| mentions.ids.text(m.id))),
        ),
        opt_strs(
            "disambiguation_source",
            rows.iter()
                .map(|m| (m.source != NO_SOURCE).then(|| source_name(m.source))),
        ),
        strs(
            "own_status",
            rows.iter()
                .map(|m| OWN_STATUS[mentions.own(m).status as usize]),
        ),
        str_lists(
            "own_rors",
            &rows
                .iter()
                .map(|m| {
                    mentions
                        .own(m)
                        .targets
                        .iter()
                        .map(|&t| ror_id(t).to_owned())
                        .collect()
                })
                .collect::<Vec<Vec<String>>>(),
        ),
        opt_f32s("own_reliability", outs.iter().map(|o| o.rho[0]).collect()),
        opt_f32s(
            "own_reliability_internal",
            outs.iter().map(|o| o.rho[1]).collect(),
        ),
        opt_u16s(
            "window_start",
            rows.iter()
                .map(|m| (!m.undated).then(|| m.window(release).0))
                .collect(),
        ),
        opt_u16s(
            "window_end",
            rows.iter()
                .map(|m| {
                    if m.undated && m.end == NO_YEAR {
                        None
                    } else {
                        Some(m.window(release).1)
                    }
                })
                .collect(),
        ),
        flags("undated", rows.iter().map(|m| m.undated).collect()),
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
        opt_strs("top_ror", outs.iter().map(|o| o.top.map(|t| ror_id(t.0)))),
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
        f32s("form_labelled", outs.iter().map(|o| o.n).collect()),
        u8s("oa_active_years", outs.iter().map(|o| o.active).collect()),
        u16s("evidence", outs.iter().map(|o| o.flags).collect()),
    ])?;
    let total: usize = outs.iter().map(|o| o.cands.len()).sum();
    let mut c_orcid = Vec::with_capacity(total);
    let mut c_put = Vec::with_capacity(total);
    let mut c_host = Vec::with_capacity(total);
    let mut c_table = Vec::with_capacity(total);
    let mut rank = Vec::with_capacity(total);
    let mut ror = Vec::with_capacity(total);
    let mut p = Vec::with_capacity(total);
    let mut pi = Vec::with_capacity(total);
    let mut pm = Vec::with_capacity(total);
    let mut pmi = Vec::with_capacity(total);
    let mut own = Vec::with_capacity(total);
    let mut kind = Vec::with_capacity(total);
    let mut share = Vec::with_capacity(total);
    let mut oa = Vec::with_capacity(total);
    let mut rel = Vec::with_capacity(total);
    let mut cos = Vec::with_capacity(total);
    let mut city = Vec::with_capacity(total);
    let mut country_match = Vec::with_capacity(total);
    let mut city_share = Vec::with_capacity(total);
    for (k, o) in outs.iter().enumerate() {
        for (r, c) in o.cands.iter().enumerate() {
            c_orcid.push(orcids[k].as_str());
            c_put.push(puts[k]);
            c_host.push(hosts[k]);
            c_table.push(TABLES[rows[k].table as usize]);
            rank.push(r as u8 + 1);
            ror.push(ror_id(c.ror));
            p.push(c.p[0]);
            pi.push(c.p[1]);
            pm.push(c.pm[0]);
            pmi.push(c.pm[1]);
            own.push(c.own);
            kind.push((c.kind > 0).then(|| KINDS[c.kind as usize - 1]));
            share.push(c.share);
            oa.push(c.oa);
            rel.push(c.rel);
            cos.push(c.cos);
            city.push(c.city);
            country_match.push(c.country);
            city_share.push(c.city_share);
        }
    }
    if total > 0 {
        cw.push(vec![
            strs("orcid", c_orcid),
            opt_u64s("put_code", c_put),
            opt_u16s("host_index", c_host),
            strs("table", c_table),
            u8s("rank", rank),
            strs("ror", ror),
            f32s("p", p),
            f32s("p_internal", pi),
            opt_f32s("p_masked", pm),
            opt_f32s("p_masked_internal", pmi),
            flags("own", own),
            opt_strs("name_kind", kind),
            f32s("form_share", share),
            f32s("form_city_share", city_share),
            f32s("oa_share", oa),
            f32s("oa_related", rel),
            f32s("text_cosine", cos),
            flags("city_match", city),
            flags("country_match", country_match),
        ])?;
    }
    Ok(())
}

pub fn form_city_keys(ms: &Mentions) -> (Vec<u32>, usize) {
    let mut map: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    let keys = ms
        .rows
        .iter()
        .map(|m| {
            if m.city == 0 {
                return u32::MAX;
            }
            let next = map.len() as u32;
            *map.entry((m.form, m.city)).or_insert(next)
        })
        .collect();
    (keys, map.len())
}

pub fn org_oa(dir: &Path, rows: &[Mention], ror: &Ror, release: u16) -> Result<Oa> {
    let map = |_inst: u64, r: Option<&str>| -> Vec<u32> {
        r.and_then(|s| {
            let s = s.trim();
            ror.index(s.strip_prefix("https://ror.org/").unwrap_or(s))
        })
        .map(|i| ror.targets(i).0)
        .unwrap_or_default()
    };
    oa::load(dir, rows, &|m: &Mention| m.table == 0, release, &map)
}

fn bins(values: impl Iterator<Item = f64>) -> Vec<u64> {
    let mut out = vec![0u64; BINS];
    for v in values {
        out[((v * BINS as f64) as usize).min(BINS - 1)] += 1;
    }
    out
}

pub fn reliability_json(ms: &Mentions, ror: &Ror, rel: &Reliability, meta: &[(u8, u32)]) -> Value {
    let mut by = serde_json::Map::new();
    for (s, name) in SOURCES.iter().enumerate() {
        let ids: Vec<usize> = (1..meta.len())
            .filter(|&o| meta[o].0 as usize == s && !ms.owns[o].targets.is_empty())
            .collect();
        let seen: Vec<usize> = ids.iter().copied().filter(|&o| rel.n[o] > 0).collect();
        let mentions: u64 = seen.iter().map(|&o| u64::from(rel.n[o])).sum();
        let mut lowest: Vec<usize> = seen
            .iter()
            .copied()
            .filter(|&o| rel.n[o] >= LOWEST_MIN && rel.rho[o] < 0.5)
            .collect();
        lowest.sort_by(|&a, &b| rel.n[b].cmp(&rel.n[a]).then(a.cmp(&b)));
        lowest.truncate(LOWEST);
        let mut weighted = vec![0u64; BINS];
        for &o in &seen {
            weighted[((f64::from(rel.rho[o]) * BINS as f64) as usize).min(BINS - 1)] +=
                u64::from(rel.n[o]);
        }
        by.insert(
            (*name).to_owned(),
            json!({
                "ids": ids.len(),
                "ids_with_pool_mentions": seen.len(),
                "pool_mentions": mentions,
                "source_mean": rel.mean.get(s),
                "rho_bins16_ids": bins(seen.iter().map(|&o| f64::from(rel.rho[o]))),
                "rho_bins16_pool_mentions": weighted,
                "ids_below_half_with_16_or_more_pool_mentions": seen
                    .iter()
                    .filter(|&&o| rel.n[o] >= LOWEST_MIN && rel.rho[o] < 0.5)
                    .count(),
                "lowest": lowest
                    .iter()
                    .map(|&o| json!({
                        "id": ms.ids.text(meta[o].1),
                        "rors": ms.owns[o].targets.iter().map(|&t| ror.ids[t as usize].as_str()).collect::<Vec<_>>(),
                        "rho": rel.rho[o],
                        "pool_mentions": rel.n[o],
                        "mean_masked_posterior": rel.sum[o] / f64::from(rel.n[o].max(1)),
                    }))
                    .collect::<Vec<_>>(),
            }),
        );
    }
    Value::Object(by)
}

fn model_json(f: &Fitted, ms: &Mentions, ror: &Ror, meta: &[(u8, u32)]) -> Value {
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
        "epoch_losses_by_round": f.losses,
        "reliability_scorer": f.model.check.json(),
        "reliability_scorer_epoch_losses_by_round": f.check_losses,
        "source_means_by_round": f.round_means,
        "round0_retrievable_source_means": f.retrievable_means,
        "reliability": reliability_json(ms, ror, &f.reliability, meta),
        "training_none_prior": f.prior,
        "unlabelled_none_prior": shares,
        "samples": f.samples,
        "options": f.options,
        "knocked_out": f.knocked,
        "truth_unlisted": f.other,
    })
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

pub fn run(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let clock = Instant::now();
    let mut timings: BTreeMap<String, f64> = BTreeMap::new();
    let mut lap = |name: &str, t: &mut Instant| {
        timings.insert(name.to_owned(), t.elapsed().as_secs_f64());
        *t = Instant::now();
    };
    let mut t = Instant::now();
    let ror = Ror::load(&o.ror)?;
    log.line(&format!("ror: {} records", ror.ids.len()));
    let names = mention::load_names(&o.names)?;
    log.line(&format!("raw name keys: {}", names.len()));
    let mentions = mention::load(&o.snapshot, &ror, &names, |s| log.line(s))?;
    drop(names);
    let with_org = mentions.rows.par_iter().filter(|m| m.org != NO_ORG).count();
    log.line(&format!(
        "mentions: {}, strings {}, forms {}, own ids {}, with a text org id {with_org}",
        mentions.rows.len(),
        mentions.strings.len(),
        mentions.forms.len(),
        mentions.owns.len()
    ));
    lap("load_mentions", &mut t);
    let keep: std::collections::HashSet<u32> = ror.locations.iter().flatten().copied().collect();
    let gaz = Gazetteer::load(
        &o.geonames,
        &mentions.strings,
        &|g| keep.contains(&g),
        false,
    )?;
    log.line(&format!("gazetteer: {} places", gaz.ids.len()));
    let text = Neighbours::load(&o.neighbours, &ror)?;
    log.line(&format!(
        "text neighbours: {} org ids, {} entries",
        text.orgs(),
        text.entries.len()
    ));
    let stats = FormStats::build(&mentions);
    let (city_key, city_keys) = form_city_keys(&mentions);
    let city_stats = FormStats::keyed(&mentions, &|i| city_key[i], city_keys);
    log.line(&format!(
        "form stats: {} entries from {} person-forms; form and city keys {city_keys}, {} entries",
        stats.entries.len(),
        stats.contributors,
        city_stats.entries.len()
    ));
    let oa = org_oa(&o.evidence, &mentions.rows, &ror, o.release)?;
    log.line(&format!("openalex: {} entries", oa.entries.len()));
    lap("load_evidence", &mut t);
    let ctx = Ctx {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        stats: &stats,
        city_stats: &city_stats,
        city_key: &city_key,
        oa: &oa,
        text: &text,
    };
    let rows = &mentions.rows;
    let meta = own_meta(&mentions);
    let single = |m: &Mention| mentions.label(m).len() == 1;
    let pick = |f: &(dyn Fn(&Mention) -> bool + Sync), salt: u64| -> (usize, Vec<u32>) {
        let pool: Vec<(u64, u32)> = rows
            .par_iter()
            .enumerate()
            .filter(|(_, m)| f(m))
            .map(|(k, m)| (key_hash(m, salt), k as u32))
            .collect();
        (pool.len(), select(pool, SAMPLE))
    };
    let (pool_size, sample) = pick(&|m| single(m) && !excluded(m.orcid), SALT_SAMPLE);
    let (un_size, unlabelled) = pick(
        &|m| mentions.label(m).is_empty() && !excluded(m.orcid),
        SALT_PRIOR,
    );
    let (calib_size, calib) = pick(&|m| single(m) && calibration(m.orcid), SALT_CALIB);
    let held: Vec<u32> = rows
        .par_iter()
        .enumerate()
        .filter(|(_, m)| single(m) && holdout(m.orcid))
        .map(|(k, _)| k as u32)
        .collect();
    let mut by_own: Vec<(u32, u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(_, m)| !mentions.label(m).is_empty() && !excluded(m.orcid))
        .map(|(k, m)| (m.own, key_hash(m, SALT_RHO), k as u32))
        .collect();
    let rel_size = by_own.len();
    by_own.par_sort_unstable();
    let mut rel_pool: Vec<u32> = Vec::new();
    let mut run_start = 0;
    while run_start < by_own.len() {
        let mut end = run_start;
        while end < by_own.len() && by_own[end].0 == by_own[run_start].0 {
            end += 1;
        }
        rel_pool.extend(
            by_own[run_start..end.min(run_start + PER_ID)]
                .iter()
                .map(|x| x.2),
        );
        run_start = end;
    }
    drop(by_own);
    rel_pool.sort_unstable();
    log.line(&format!(
        "labelled pool {pool_size}, sample {}; unlabelled pool {un_size}, sample {}; calibration pool {calib_size}, sample {}; held out {}; reliability pool {rel_size}, capped {}",
        sample.len(),
        unlabelled.len(),
        calib.len(),
        held.len(),
        rel_pool.len()
    ));
    let pools = Pools {
        sample,
        reliability: rel_pool,
        calibration: calib,
        unlabelled,
    };
    let say = |s: &str| log.line(s);
    let fitted: Vec<Fitted> = [false, true]
        .iter()
        .map(|&internal| fit_model(&ctx, &pools, &meta, internal, EPOCHS, &say))
        .collect();
    lap("fit", &mut t);
    let models: [Model; 2] = [fitted[0].model.clone(), fitted[1].model.clone()];
    let eval = evaluate(&ctx, &models, &held);
    log.line(&format!(
        "held out (reliability-weighted): full acc {:.4} ll {:.4} ece {:.4}; internal acc {:.4} ll {:.4} ece {:.4}",
        eval.weighted[0].all.accuracy(),
        eval.weighted[0].all.mean_log_loss(),
        eval.weighted[0].all.ece(),
        eval.weighted[1].all.accuracy(),
        eval.weighted[1].all.mean_log_loss(),
        eval.weighted[1].all.ece(),
    ));
    lap("evaluate", &mut t);
    let mut mw = Writer::new(&o.out.join("org_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("org_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut coverage_internal = Coverage::default();
    let mut candidates = 0u64;
    let mut deviation = 0.0f64;
    for start in (0..rows.len()).step_by(CHUNK) {
        let range = start..(start + CHUNK).min(rows.len());
        let outs: Vec<Out> = range
            .clone()
            .into_par_iter()
            .map(|i| infer(&ctx, &models, i))
            .collect();
        let (c, ci) = range
            .clone()
            .into_par_iter()
            .zip(outs.par_iter())
            .fold(
                || (Coverage::default(), Coverage::default()),
                |(mut a, mut b), (i, out)| {
                    let m = &rows[i];
                    let l = !mentions.label(m).is_empty();
                    a.add(m, l, out.top.map_or(0.0, |x| x.1), out.p_none[0]);
                    let top_int = out.cands.iter().map(|c| c.p[1]).fold(0.0f32, f32::max);
                    b.add(m, l, top_int, out.p_none[1]);
                    (a, b)
                },
            )
            .reduce(
                || (Coverage::default(), Coverage::default()),
                |a, b| (a.0.merge(b.0), a.1.merge(b.1)),
            );
        coverage = coverage.merge(c);
        coverage_internal = coverage_internal.merge(ci);
        candidates += outs.iter().map(|o| o.cands.len() as u64).sum::<u64>();
        deviation = outs.iter().map(|o| o.deviation).fold(deviation, f64::max);
        write_chunk(&ctx, range, &outs, &mut mw, &mut cw, o.release)?;
        log.line(&format!("wrote mentions up to {}", start + CHUNK));
    }
    let mention_rows = mw.finish()?;
    let candidate_rows = cw.finish()?;
    lap("infer_write", &mut t);
    let c3 = oa_check(&ctx, &models);
    log.line(&format!("openalex check: {c3}"));
    lap("checks", &mut t);
    let kinds = ["by_group", "by_source"];
    let c2 = exclusion_counts(
        rows,
        &[
            ("training_sample", pools.sample.as_slice()),
            ("reliability_pool", pools.reliability.as_slice()),
            ("unlabelled_sample", pools.unlabelled.as_slice()),
        ],
    );
    write_json(
        &o.out.join("org_model.json"),
        &json!({
            "release": o.release_name,
            "open_end_year": o.release,
            "inputs": {
                "snapshot": o.snapshot, "ror": o.ror, "geonames": o.geonames,
                "evidence": o.evidence, "text_names": o.names, "text_neighbours": o.neighbours,
            },
            "scheme": {
                "labels": "every own id is a noisy label: its crosswalked active ROR records, with no country filter or vote; the label is right with probability rho, the id's learned reliability, and otherwise the evidence decides; a mention trains the scorer when its id resolves to exactly one record, with weight 1 and the mixture target rho x one-hot(label) + (1 - rho) x the reliability scorer's previous-round posterior on the id-blind table of the same mention, mapped onto the main table (a candidate listed in both keeps its id-blind mass, the label's record gets rho plus its id-blind mass when listed there, id-blind candidates the main table lacks and the id-blind other go to other, none to none, candidates only the main table lists get 0; an id with several records splits rho evenly); round 0 targets are one-hot with weight rho0",
                "scorer": format!("each candidate gets a score from an MLP with two hidden layers of {} relu units over generic evidence (candidate_inputs); none and other get scores from an MLP with two hidden layers of {} units over mention-level summaries (mention_inputs); a listwise softmax over candidates, none and other is fitted by Adam with a fixed seed on knocked-out and masked training mentions", crate::mlp::HIDDEN, crate::mlp::SMALL),
                "masked": "a masked posterior hides the mention's own id: it is neither a candidate nor evidence, and the mention's person is left out of the form statistics through the fold",
                "reliability": format!("{ROUNDS} rounds alternate {EPOCHS} epochs of fitting (warm start) with re-estimating each (source, id) reliability as (sum of the masked posteriors its mentions put on its crosswalked record, 0 when retrieval misses it, + {SMOOTH} x source mean) / (mentions + {SMOOTH}), over at most {PER_ID} hashed mentions per id; the posterior comes from a second scorer of the same form (reliability_scorer) over its own id-blind table, with the mention's id left out of the form statistics as well, so that no id vouches for itself, fitted on rho x one-hot(the label's record in the id-blind table, else other) + (1 - rho) x its own previous-round posterior; round 0 has no scorer yet and uses rho0, the same smoothed estimate with the share of the id's mentions whose record the id-blind table lists in place of the posterior mass, as the sample weight of one-hot targets for both scorers and as the reliability in the form statistics; the fourth fit uses the third estimate and inference uses the fourth"),
                "form_share": "the share of other persons with the same form whose own-id label names the candidate, each label weighted by its id's learned reliability while the denominator counts every labelled person, so the unreliable part of a label points nowhere; each person counts once per form, split evenly over their labels; form_labelled is the labelled person count; form_reliable_fraction is the reliability-weighted part of that count (sum of rho x person mass / sum of person mass), smoothed as ln((r n + 1) / (n + 1)), an input for every candidate and for the mention network; each model uses its own reliabilities",
                "form_city_share": "the same share and reliable fraction over mentions with the same form and stated city",
                "text": "bge-m3 neighbours of the raw organisation name and stated country: 16 ROR records in the stated country and 4 worldwide, joined by raw name and raw country; the cosine is an input for every candidate, 0 when absent",
                "folds": "4 folds by splitmix64(orcid code) & 3; a contributing mention uses only the other folds in its form shares",
                "holdout": "persons with (splitmix64(orcid code) >> 8) & 15 == 0 are held out; == 1 is the calibration fold, used only to fit one temperature per model; both are excluded from every fit, the form statistics, the reliability estimate and the city prior",
                "knockout": format!("1/{KNOCKOUT} of training mentions lose their true candidate and target none with weight 1 in every round; a truth that retrieval misses targets other"),
                "prior_shift": "after the temperature, EM on unlabelled mentions re-estimates the none prior per table and section; the shift applies to mentions without an own id",
                "evidence": "at inference the own id's records join the candidates and enter with the id's learned reliability under the same noisy-label model: p = rho x one-hot(the id's records, split evenly) + (1 - rho) x p_scorer, for each model with its own rho; the masked columns stay the scorer's own posterior",
                "outside": "none and other are separated only by the knockout simulation; analyses of mass outside the listed candidates should use p_none + p_other",
                "keep": format!("each model keeps at most {KEEP} candidates by the candidate's part of the reliable label mass in the form share + exact-name kind + cosine (+ OpenAlex share and half the related share for the full model) before own-id records are added; the internal model never sees OpenAlex; org_candidates holds the union, a candidate outside a model's set has p 0 there"),
                "masked_columns": "p_masked, p_none_masked and p_other_masked are the masked posteriors of mentions with an own id (null otherwise), from which held-out metrics can be recomputed",
                "sample": SAMPLE,
                "seed": SEED,
            },
            "sizes": {
                "mentions": mention_rows,
                "candidates": candidate_rows,
                "labelled_pool": pool_size,
                "unlabelled_pool": un_size,
                "calibration_pool": calib_size,
                "training_sample": pools.sample.len(),
                "unlabelled_sample": pools.unlabelled.len(),
                "calibration_sample": pools.calibration.len(),
                "held_out": held.len(),
                "reliability_pool": rel_size,
                "reliability_pool_capped": pools.reliability.len(),
                "mentions_with_text_org_id": with_org,
                "mean_candidates": candidates as f64 / mention_rows.max(1) as f64,
            },
            "full": model_json(&fitted[0], &mentions, &ror, &meta),
            "internal": model_json(&fitted[1], &mentions, &ror, &meta),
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
                "c2_form_stats_excluded_contributors": stats.excluded_contributors + city_stats.excluded_contributors,
                "c3_openalex_hidden": c3,
            },
            "residuals": o.residuals,
            "timings": timings,
            "seconds": clock.elapsed().as_secs_f64(),
        }),
    )?;
    log.line(&format!(
        "done: {mention_rows} mentions, {candidate_rows} candidates"
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Strings;
    use crate::ror::{MULTIPLE, NameHit, SINGLE};

    fn cc(s: &str) -> u16 {
        country(s)
    }

    fn ror_fixture() -> Ror {
        let mut r = Ror {
            ids: vec!["00a".into(), "00b".into(), "00c".into(), "00d".into()],
            active: vec![true, false, true, true],
            status: vec![
                "active".into(),
                "inactive".into(),
                "active".into(),
                "active".into(),
            ],
            types: vec![1, 1, 1, 2],
            successors: vec![vec![], vec![0, 2], vec![], vec![]],
            locations: vec![vec![7], vec![], vec![8], vec![]],
            countries: vec![vec![cc("US")]; 4],
            related: vec![vec![2], vec![], vec![0], vec![]],
            ..Ror::default()
        };
        r.crosswalk.insert((1, "42".into()), vec![1]);
        r.crosswalk.insert((1, "43".into()), vec![2]);
        for (name, idx) in [("alpha university", 0u32), ("gamma institute", 2)] {
            r.names.insert(
                name.into(),
                vec![(
                    cc("US"),
                    NameHit {
                        ror: idx,
                        kind: 1,
                        via_successor: false,
                    },
                )],
            );
        }
        r
    }

    fn kept(from: u64) -> u64 {
        (from..).find(|&k| !excluded(k)).unwrap_or(from)
    }

    fn mention(orcid: u64, put: u64, name: u32, form: u32, own: u32, source: u8) -> Mention {
        Mention {
            orcid,
            put_code: put,
            host: NO_HOST,
            table: 0,
            section: 0,
            name,
            form,
            country: cc("US"),
            own,
            source,
            org: NO_ORG,
            ..Mention::default()
        }
    }

    fn toy() -> (Ror, Mentions) {
        let r = ror_fixture();
        let mut strings = Strings::new();
        let alpha = strings.id("alpha university".into());
        let gamma = strings.id("gamma institute".into());
        let owns = vec![
            crate::ror::Own::default(),
            r.resolve("ROR", "https://ror.org/00a"),
            r.resolve("ROR", "00c"),
            r.resolve("RINGGOLD", "43"),
        ];
        let mut rows = Vec::new();
        let mut next = 0u64;
        for k in 0..384u64 {
            next = kept(next + 1);
            let (name, form, own, source) = match k % 8 {
                0..=3 => (alpha, 0, 1, 0),
                4 | 5 => (gamma, 1, 2, 0),
                _ => (alpha, 0, 3, 1),
            };
            rows.push(mention(next, k, name, form, own, source));
        }
        let held = (0..).find(|&k| holdout(k)).unwrap_or(0);
        rows.push(mention(held, 9999, alpha, 0, 1, 0));
        rows.push(mention(kept(next + 1), 10_000, alpha, 0, 0, NO_SOURCE));
        let ms = Mentions {
            rows,
            strings,
            ids: {
                let mut s = Strings::new();
                s.id("00a".into());
                s.id("00c".into());
                s.id("43".into());
                s
            },
            forms: vec![(alpha, cc("US")), (gamma, cc("US"))],
            owns,
            odd_orcids: Vec::new(),
        };
        (r, ms)
    }

    struct Parts {
        stats: FormStats,
        city: FormStats,
        keys: Vec<u32>,
        oa: Oa,
        text: Neighbours,
        gaz: Gazetteer,
    }

    fn parts(ms: &Mentions) -> Parts {
        Parts {
            stats: FormStats::build(ms),
            city: FormStats::default(),
            keys: vec![u32::MAX; ms.rows.len()],
            oa: Oa::empty(ms.rows.len()),
            text: Neighbours::default(),
            gaz: Gazetteer::default(),
        }
    }

    fn ctx<'a>(ms: &'a Mentions, r: &'a Ror, p: &'a Parts) -> Ctx<'a> {
        Ctx {
            mentions: ms,
            ror: r,
            gaz: &p.gaz,
            stats: &p.stats,
            city_stats: &p.city,
            city_key: &p.keys,
            oa: &p.oa,
            text: &p.text,
        }
    }

    fn pools(ms: &Mentions) -> Pools {
        let all: Vec<u32> = (0..ms.rows.len() as u32)
            .filter(|&i| {
                let m = &ms.rows[i as usize];
                !ms.label(m).is_empty() && !excluded(m.orcid)
            })
            .collect();
        Pools {
            sample: all.clone(),
            reliability: all.clone(),
            calibration: all,
            unlabelled: (0..ms.rows.len() as u32)
                .filter(|&i| ms.label(&ms.rows[i as usize]).is_empty())
                .collect(),
        }
    }

    #[test]
    fn crosswalk_replaces_inactive_records_with_every_active_successor() {
        let r = ror_fixture();
        let own = r.resolve("RINGGOLD", "42");
        assert_eq!(own.status, MULTIPLE);
        assert_eq!(own.targets, vec![0, 2]);
        assert!(own.via_successor);
        assert_eq!(r.resolve("ROR", "00d").status, SINGLE);
        assert_eq!(r.resolve("GRID", "grid.1").status, crate::ror::UNMAPPED);
    }

    #[test]
    fn form_share_counts_each_person_once_and_leaves_out_folds_and_ids() {
        let (r, mut ms) = toy();
        let name = ms.rows[0].name;
        let a = kept(0);
        let b = (a + 1..)
            .find(|&k| !excluded(k) && fold(k) != fold(a))
            .unwrap_or(a);
        let h = (0..).find(|&k| holdout(k)).unwrap_or(0);
        ms.rows = vec![
            mention(a, 1, name, 0, 1, 0),
            mention(a, 2, name, 0, 1, 0),
            mention(a, 3, name, 0, 1, 0),
            mention(b, 4, name, 0, 3, 1),
            mention(h, 5, name, 0, 3, 1),
        ];
        let stats = FormStats::build(&ms);
        let ones = vec![1.0f32; ms.owns.len()];
        let (n, _, shares) = stats.of(0, None, None, &ones);
        assert_eq!(n, 2.0);
        assert_eq!(shares, vec![(0, 0.5), (2, 0.5)]);
        let (n, _, shares) = stats.of(0, Some(fold(a)), None, &ones);
        assert_eq!(n, 1.0);
        assert_eq!(shares, vec![(2, 1.0)]);
        let (n, _, shares) = stats.of(0, None, Some(3), &ones);
        assert_eq!(n, 1.0);
        assert_eq!(shares, vec![(0, 1.0)]);
        let mut rho = ones.clone();
        rho[3] = 0.25;
        let (n, _, shares) = stats.of(0, None, None, &rho);
        assert_eq!(n, 2.0);
        assert_eq!(shares, vec![(0, 0.5), (2, 0.125)]);
        assert_eq!(stats.excluded_contributors, 0);
        let _ = r;
    }

    #[test]
    fn a_form_labelled_only_by_an_unreliable_id_keeps_its_count_but_not_its_share() {
        let (r, mut ms) = toy();
        let name = ms.rows[0].name;
        let people: Vec<u64> = (0..).filter(|&k| !excluded(k)).take(4).collect();
        ms.rows = people
            .iter()
            .enumerate()
            .map(|(i, &p)| mention(p, i as u64, name, 0, 3, 1))
            .collect();
        let stats = FormStats::build(&ms);
        let mut rho = vec![1.0f32; ms.owns.len()];
        let (n, r1, shares) = stats.of(0, None, None, &rho);
        assert_eq!((n, r1, shares), (4.0, 1.0, vec![(2, 1.0)]));
        rho[3] = 1.0 / 64.0;
        let (n, r1, shares) = stats.of(0, None, None, &rho);
        assert_eq!((n, r1, shares), (4.0, 1.0 / 64.0, vec![(2, 1.0 / 64.0)]));
        rho[3] = 0.0;
        let (n, r1, shares) = stats.of(0, None, None, &rho);
        assert_eq!((n, r1), (4.0, 0.0));
        assert!(shares.is_empty());
        let _ = r;
    }

    #[test]
    fn knockout_removes_the_truth_from_every_source_and_targets_none() {
        let (r, ms) = toy();
        let p = parts(&ms);
        let c = ctx(&ms, &r, &p);
        let model = Model::new(false, ms.owns.len());
        let b = c.build(0, model.view(), false, false, None);
        assert!(b.cands.iter().any(|x| x.ror == 0));
        assert!(b.cands.iter().all(|x| !x.own && x.keep));
        let with = c.build(0, model.view(), false, true, None);
        assert!(with.cands.iter().any(|x| x.ror == 0 && x.own));
        let gone = c.build(0, model.view(), false, false, Some(0));
        assert!(gone.cands.iter().all(|x| x.ror != 0 && x.kind == 0));
        assert!(!gone.any_name);
        let total: f32 = gone.cands.iter().map(|x| x.share).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        let kept_share = b.cands.iter().find(|x| x.ror == 0).map_or(0.0, |x| x.share);
        assert!((gone.n - b.n * (1.0 - kept_share)).abs() < 1e-3);
        let sample: Vec<u32> = (0..ms.rows.len() as u32)
            .filter(|&i| {
                key_hash(&ms.rows[i as usize], SALT_KNOCK).is_multiple_of(KNOCKOUT)
                    && ms.label(&ms.rows[i as usize]).len() == 1
            })
            .take(4)
            .collect();
        assert!(!sample.is_empty());
        let (set, knocked, _) = training_set(&c, &sample, &model, false, false);
        assert_eq!(knocked, sample.len());
        for s in 0..set.len() {
            let k = (set.start[s + 1] - set.start[s]) as u32;
            assert_eq!(
                set.target(s),
                one_hot(k as usize + 2, k as usize).as_slice()
            );
        }
    }

    #[test]
    fn the_reliable_fraction_is_the_reliability_weighted_part_of_the_labelled_mass() {
        let (_, mut ms) = toy();
        let name = ms.rows[0].name;
        let people: Vec<u64> = (0..).filter(|&k| !excluded(k)).take(8).collect();
        ms.rows = people
            .iter()
            .enumerate()
            .flat_map(|(i, &p)| {
                let own = [1, 2, 3][i % 3];
                let copies = 1 + i % 2;
                (0..copies).map(move |c| mention(p, (i * 4 + c) as u64, name, 0, own, 0))
            })
            .collect();
        let stats = FormStats::build(&ms);
        let rho = vec![0.0f32, 0.5, 0.25, 0.125];
        let base = |exclude: Option<usize>| -> (f64, f64) {
            people
                .iter()
                .enumerate()
                .filter(|(_, p)| Some(fold(**p)) != exclude)
                .map(|(i, _)| (1.0, f64::from(rho[[1, 2, 3][i % 3]])))
                .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        for exclude in [None, Some(fold(people[0]))] {
            let (n, r, shares) = stats.of(0, exclude, None, &rho);
            let (total, reliable) = base(exclude);
            assert!((f64::from(n) - total).abs() < 1e-6);
            assert!((f64::from(r) - reliable / total).abs() < 1e-6, "{r}");
            let mass: f32 = shares.iter().map(|x| x.1).sum();
            assert!((mass - r).abs() < 1e-6);
        }
        assert_eq!(reliable_left(1.0, &[(0, 0.5), (2, 0.5)], Some(0)), 1.0);
        assert_eq!(reliable_left(0.5, &[(0, 0.25)], None), 0.5);
    }

    fn table(rors: &[u32]) -> Built {
        Built {
            cands: rors
                .iter()
                .map(|&ror| Cand {
                    ror,
                    keep: true,
                    ..Cand::default()
                })
                .collect(),
            ..Built::default()
        }
    }

    #[test]
    fn the_mixture_target_sums_to_one_and_is_the_label_at_full_reliability_and_the_mapped_id_blind_posterior_at_none()
     {
        let main = table(&[0, 1, 2]);
        let blind = table(&[0, 3]);
        let p_blind = [0.25, 0.125, 0.5, 0.125];
        for labels in [[1u32].as_slice(), &[0], &[4], &[0, 1]] {
            for rho in [0.0, 0.25, 0.5, 1.0] {
                let q = mixture_target(&main, &blind, &p_blind, labels, rho);
                assert_eq!(q.len(), 5);
                let total: f64 = q.iter().map(|&x| f64::from(x)).sum();
                assert!((total - 1.0).abs() < 1e-6, "{labels:?} {rho} {q:?}");
                assert_eq!(q[2], 0.0);
            }
        }
        assert_eq!(
            mixture_target(&main, &blind, &p_blind, &[1], 1.0),
            one_hot(5, 1)
        );
        assert_eq!(
            mixture_target(&main, &blind, &p_blind, &[4], 1.0),
            one_hot(5, 4)
        );
        assert_eq!(
            mixture_target(&main, &blind, &p_blind, &[1], 0.0),
            vec![0.25, 0.0, 0.0, 0.5, 0.25]
        );
        assert_eq!(
            mixture_target(&main, &blind, &p_blind, &[1], 0.5),
            vec![0.125, 0.5, 0.0, 0.25, 0.125]
        );
        assert_eq!(mixture_target(&main, &blind, &p_blind, &[0], 0.5)[0], 0.625);
        let q = mixture_target(&main, &blind, &p_blind, &[0, 1], 0.5);
        assert_eq!((q[0], q[1]), (0.375, 0.25));
        let q = mixture_target(&blind, &blind, &p_blind, &[1], 0.5);
        assert_eq!(q, vec![0.125, 0.0625, 0.25, 0.5625]);
    }

    #[test]
    fn training_targets_are_one_hot_with_weight_rho_in_round_zero_and_mixtures_afterwards() {
        let (r, ms) = toy();
        let p = parts(&ms);
        let c = ctx(&ms, &r, &p);
        let meta = own_meta(&ms);
        let mut model = fit_model(&c, &pools(&ms), &meta, true, 4, &|_: &str| ()).model;
        let sample: Vec<u32> = (0..ms.rows.len() as u32)
            .filter(|&i| {
                let m = &ms.rows[i as usize];
                !ms.label(m).is_empty()
                    && !excluded(m.orcid)
                    && !key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT)
            })
            .collect();
        let truth_at = |b: &Built, i: u32| {
            let truth = ms.label(&ms.rows[i as usize])[0];
            let k = b.cands.len();
            b.cands.iter().position(|x| x.ror == truth).unwrap_or(k + 1)
        };
        for leave in [false, true] {
            let (set, _, _) = training_set(&c, &sample, &model, leave, true);
            for (s, &i) in sample.iter().enumerate() {
                let b = c.build(i as usize, model.view(), leave, false, None);
                let k = b.cands.len();
                assert_eq!(set.target(s), one_hot(k + 2, truth_at(&b, i)).as_slice());
                assert_eq!(set.weight[s], model.rho[ms.rows[i as usize].own as usize]);
            }
        }
        model.rho = vec![1.0; ms.owns.len()];
        let (set, _, _) = training_set(&c, &sample, &model, false, false);
        for (s, &i) in sample.iter().enumerate() {
            let b = c.build(i as usize, model.view(), false, false, None);
            let k = b.cands.len();
            assert_eq!(set.target(s), one_hot(k + 2, truth_at(&b, i)).as_slice());
            assert_eq!(set.weight[s], 1.0);
        }
        model.rho = vec![0.0; ms.owns.len()];
        let (set, _, _) = training_set(&c, &sample, &model, true, false);
        let mut w = Work::default();
        let mut feats = Vec::new();
        for (s, &i) in sample.iter().enumerate() {
            let m = &ms.rows[i as usize];
            let b = c.build(i as usize, model.view(), true, false, None);
            let ment = features(&b, m, &r, true, &mut feats);
            let mut p = model.check.scores(&feats, &ment, &mut w);
            softmax(&mut p);
            assert_eq!(set.target(s).len(), p.len());
            for (q, x) in set.target(s).iter().zip(&p) {
                assert!((f64::from(*q) - x).abs() < 1e-6, "{q} {x}");
            }
        }
    }

    #[test]
    fn rho0_is_the_smoothed_share_of_mentions_whose_record_the_id_blind_table_lists() {
        let (r, mut ms) = toy();
        let alpha = ms.rows[0].name;
        ms.rows
            .push(mention(kept(1 << 20), 1 << 20, alpha, 0, 2, 0));
        let p = parts(&ms);
        let c = ctx(&ms, &r, &p);
        let model = Model::new(false, ms.owns.len());
        let pool = pools(&ms).reliability;
        let meta = own_meta(&ms);
        let got = reliability(&c, &pool, &model, &meta, false);
        let owns = ms.owns.len();
        let mut listed = vec![0.0f64; owns];
        let mut n = vec![0.0f64; owns];
        for &i in &pool {
            let m = &ms.rows[i as usize];
            let b = c.build(i as usize, model.view(), true, false, None);
            let hit = ms
                .label(m)
                .iter()
                .any(|t| b.cands.iter().any(|x| x.ror == *t && x.keep));
            listed[m.own as usize] += f64::from(u8::from(hit));
            n[m.own as usize] += 1.0;
        }
        for o in 1..owns {
            let same: Vec<usize> = (1..owns).filter(|&x| meta[x].0 == meta[o].0).collect();
            let mean = same.iter().map(|&x| listed[x]).sum::<f64>()
                / same.iter().map(|&x| n[x]).sum::<f64>();
            let want = ((listed[o] + SMOOTH * mean) / (n[o] + SMOOTH)).min(f64::from(RHO_CAP));
            assert!(
                (f64::from(got.rho[o]) - want).abs() < 1e-6,
                "{o} {:?} {want}",
                got.rho
            );
        }
        assert!(listed[3] > 0.0 && listed[3] < n[3], "{listed:?} {n:?}");
        assert!(got.rho[3] < got.rho[1], "{:?}", got.rho);
        assert_eq!(got.rho[1], RHO_CAP);
    }

    #[test]
    fn the_inference_mixture_puts_rho_on_the_id_records_and_sums_to_one() {
        let b = table(&[0, 1, 2]);
        let base = vec![0.25, 0.125, 0.125, 0.25, 0.25];
        for targets in [[1u32].as_slice(), &[0, 2], &[7]] {
            for rho in [0.0, 0.5, f64::from(RHO_CAP)] {
                let mut p = base.clone();
                mix_label(&mut p, &b, targets, rho);
                assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{p:?}");
            }
        }
        let mut p = base.clone();
        mix_label(&mut p, &b, &[0, 2], 0.5);
        assert_eq!(p, vec![0.375, 0.0625, 0.3125, 0.125, 0.125]);
        let mut p = base;
        mix_label(&mut p, &b, &[1], 0.0);
        assert_eq!(p, vec![0.25, 0.125, 0.125, 0.25, 0.25]);
    }

    #[test]
    fn a_wrong_id_labelling_most_of_a_form_loses_in_both_scorers_while_a_reliable_id_the_id_blind_evidence_can_list_keeps_its_record()
     {
        let records = 9usize;
        let mut r = Ror {
            ids: (0..records).map(|k| format!("{k:03}")).collect(),
            active: vec![true; records],
            status: vec!["active".into(); records],
            types: vec![1; records],
            successors: vec![vec![]; records],
            locations: vec![vec![]; records],
            countries: vec![vec![cc("US")]; records],
            related: vec![vec![]; records],
            ..Ror::default()
        };
        let mut strings = Strings::new();
        let mut forms = Vec::new();
        let named = [0usize, 2, 3, 4, 5, 6, 7];
        for &k in &named {
            let name = format!("organisation {k}");
            r.names.insert(
                name.clone(),
                vec![(
                    cc("US"),
                    NameHit {
                        ror: k as u32,
                        kind: 1,
                        via_successor: false,
                    },
                )],
            );
            forms.push((strings.id(name), cc("US")));
        }
        forms.push((strings.id("delta lab".into()), cc("US")));
        for k in 0..records {
            r.crosswalk
                .insert((1, format!("{}", 100 + k)), vec![k as u32]);
        }
        let mut owns = vec![crate::ror::Own::default()];
        let mut ror_own = Vec::new();
        let mut rg_own = Vec::new();
        for k in 0..records {
            ror_own.push(owns.len() as u32);
            owns.push(r.resolve("ROR", &format!("{k:03}")));
            rg_own.push(owns.len() as u32);
            owns.push(r.resolve("RINGGOLD", &format!("{}", 100 + k)));
        }
        let wrong = rg_own[1];
        let delta = forms.len() as u32 - 1;
        let mut plan: Vec<(u32, u32, u8)> = Vec::new();
        plan.extend([(0, ror_own[0], 0); 2]);
        plan.extend([(0, wrong, 1); 6]);
        for (f, &k) in named.iter().enumerate().skip(1) {
            plan.extend([(f as u32, ror_own[k], 0); 2]);
            plan.extend([(f as u32, rg_own[k], 1); 2]);
        }
        plan.extend([(delta, ror_own[8], 0); 4]);
        plan.extend([(delta, rg_own[8], 1); 4]);
        let mut rows = Vec::new();
        let mut next = 0u64;
        for k in 0..8 * plan.len() {
            next = kept(next + 1);
            let (form, own, source) = plan[k % plan.len()];
            rows.push(mention(
                next,
                k as u64,
                forms[form as usize].0,
                form,
                own,
                source,
            ));
        }
        let ms = Mentions {
            rows,
            strings,
            ids: Strings::new(),
            forms,
            owns,
            odd_orcids: Vec::new(),
        };
        let p = parts(&ms);
        let c = ctx(&ms, &r, &p);
        let meta = own_meta(&ms);
        let model = fit_model(&c, &pools(&ms), &meta, true, 512, &|_: &str| ()).model;
        let rho = model.rho.clone();
        assert!(rho[wrong as usize] < 0.5, "{rho:?}");
        assert!(rho[ror_own[8] as usize] > 0.5, "{rho:?}");
        assert!(rho[rg_own[8] as usize] > 0.5, "{rho:?}");
        let first = |own: u32| {
            (0..ms.rows.len())
                .find(|&i| ms.rows[i].own == own)
                .unwrap_or(0)
        };
        let mut w = Work::default();
        let mut feats = Vec::new();
        let both = |i: usize, w: &mut Work, feats: &mut Vec<f32>| {
            let m = &ms.rows[i];
            let main = c.build(i, model.view(), false, false, None);
            let post = posterior(&main, m, &[], &model, &r, w, feats);
            let blind = c.build(i, model.view(), true, false, None);
            let ment = features(&blind, m, &r, true, feats);
            let mut check = model.check.scores(feats, &ment, w);
            softmax(&mut check);
            let at = |b: &Built, p: &[f64], ror: u32| {
                b.cands
                    .iter()
                    .position(|x| x.ror == ror)
                    .map_or(0.0, |j| p[j])
            };
            let kb = blind.cands.len();
            let km = main.cands.len();
            (
                [
                    at(&main, &post.masked, 0),
                    at(&main, &post.masked, 1),
                    at(&main, &post.masked, 8),
                    post.masked[km].max(post.masked[km + 1]),
                ],
                [
                    at(&blind, &check, 0),
                    at(&blind, &check, 1),
                    at(&blind, &check, 8),
                    check[kb].max(check[kb + 1]),
                ],
            )
        };
        let (main, check) = both(first(wrong), &mut w, &mut feats);
        assert!(main[0] > main[1], "{rho:?} {main:?}");
        assert!(check[0] > check[1], "{rho:?} {check:?}");
        for own in [ror_own[8], rg_own[8]] {
            let (main, check) = both(first(own), &mut w, &mut feats);
            assert!(main[2] > main[3], "{rho:?} {main:?}");
            assert!(check[2] > check[3], "{rho:?} {check:?}");
        }
        let models = [model.clone(), model];
        let p_of = |out: &Out, ror: u32| {
            out.cands
                .iter()
                .find(|x| x.ror == ror)
                .map_or(0.0, |x| x.p[1])
        };
        let out = infer(&c, &models, first(wrong));
        assert_eq!(out.top.map(|t| t.0), Some(0), "{rho:?} {out:?}");
        assert!(p_of(&out, 0) > p_of(&out, 1), "{rho:?} {out:?}");
        let out = infer(&c, &models, first(ror_own[8]));
        assert_eq!(out.top.map(|t| t.0), Some(8), "{rho:?} {out:?}");
        assert!(p_of(&out, 8) > out.p_none[1], "{rho:?} {out:?}");
        assert!(p_of(&out, 8) > out.p_other[1], "{rho:?} {out:?}");
    }

    #[test]
    fn reliability_em_marks_a_systematically_wrong_id() {
        let (r, ms) = toy();
        let p = parts(&ms);
        let c = ctx(&ms, &r, &p);
        let meta = own_meta(&ms);
        let f = fit_model(&c, &pools(&ms), &meta, true, 256, &|_: &str| ());
        let rho = &f.model.rho;
        assert!(rho[3] < 0.5, "wrong id {rho:?}");
        assert!(rho[1] > rho[3] + 0.25, "right id {rho:?}");
        assert!(rho[2] > rho[3] + 0.25, "right id {rho:?}");
        assert!(f.model.scorer.temperature > 0.0);
    }

    #[test]
    fn probabilities_sum_to_one_across_candidates_none_and_other() {
        let (r, ms) = toy();
        let p = parts(&ms);
        let c = ctx(&ms, &r, &p);
        let meta = own_meta(&ms);
        let full = fit_model(&c, &pools(&ms), &meta, false, 4, &|_: &str| ()).model;
        let mut internal = full.clone();
        internal.internal = true;
        let models = [full, internal];
        for i in 0..ms.rows.len() {
            let out = infer(&c, &models, i);
            assert!(out.deviation < 1e-9, "{}", out.deviation);
            for v in 0..2 {
                let named: f64 = out.cands.iter().map(|x| f64::from(x.p[v])).sum();
                let total = named + f64::from(out.p_none[v]) + f64::from(out.p_other[v]);
                assert!((total - 1.0).abs() < 1e-5, "{total}");
                if let (Some(a), Some(b)) = (out.pm_none[v], out.pm_other[v]) {
                    let named: f64 = out
                        .cands
                        .iter()
                        .map(|x| f64::from(x.pm[v].unwrap_or(0.0)))
                        .sum();
                    let total = named + f64::from(a) + f64::from(b);
                    assert!((total - 1.0).abs() < 1e-5, "{total}");
                }
            }
        }
        let held = ms.rows.len() - 2;
        let out = infer(&c, &models, held);
        assert_eq!(out.top.map(|t| t.0), Some(0));
        let hidden = Oa::empty(ms.rows.len());
        let h = Ctx { oa: &hidden, ..c };
        assert_eq!(
            internal_part(&infer(&h, &models, 0)),
            internal_part(&infer(&c, &models, 0))
        );
    }

    #[test]
    fn removing_the_truth_renormalises_the_remaining_shares_and_count() {
        let (n, s) = without(8.0, vec![(1, 0.5), (2, 0.25), (3, 0.25)], Some(1));
        assert_eq!(n, 4.0);
        assert_eq!(s, vec![(2, 0.5), (3, 0.5)]);
        let (n, s) = without(8.0, vec![(1, 1.0)], Some(1));
        assert_eq!(n, 0.0);
        assert!(s.is_empty());
        let (n, s) = without(8.0, vec![(2, 1.0)], None);
        assert_eq!((n, s), (8.0, vec![(2, 1.0)]));
    }

    #[test]
    fn reliability_shrinks_towards_the_source_mean() {
        let meta = vec![(NO_SOURCE, 0), (0, 1), (0, 2), (1, 3)];
        let rel = shrink(&[0.0, 8.0, 0.0, 4.0], &[0, 8, 0, 4], &meta);
        assert_eq!(rel.mean[0], 1.0);
        assert!((rel.rho[1] - RHO_CAP).abs() < 1e-6);
        assert!((rel.rho[2] - RHO_CAP).abs() < 1e-6);
        assert_eq!(rel.rho[0], 0.0);
        let rel = shrink(&[0.0, 0.0, 4.0, 0.0], &[0, 4, 4, 0], &meta);
        assert!((rel.rho[1] - 0.25).abs() < 1e-6);
        assert!((rel.rho[2] - 0.75).abs() < 1e-6);
    }
}
