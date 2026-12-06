use crate::geo::{Gazetteer, Strings};
use crate::io::{Log, write_json};
use crate::logit::{self, Data, Fit, Groups, Sparse, softmax};
use crate::mention::{
    self, GROUPS, Mention, Mentions, NO_HOST, NO_PUT, NO_SECTION, NO_SOURCE, NO_YEAR, SECTIONS,
    TABLES, fold, holdout, key_hash,
};
use crate::oa::{self, Oa};
use crate::ror::{KINDS, OWN_STATUS, Ror, SINGLE, SOURCES, TYPES, country_text};
use crate::table::{
    Writer, f32s, flags, opt_strs, opt_u16s, opt_u64s, scan, str_lists, strs, text_at, texts, u8s,
    u16s,
};
use anyhow::Result;
use arrow_array::types::{Float32Type, Float64Type};
use arrow_array::{Array, PrimitiveArray, RecordBatch};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const KEEP: usize = 16;
pub const SAMPLE: usize = 1 << 22;
pub const KNOCKOUT: u64 = 8;
pub const CHUNK: usize = 1 << 20;
pub const LAMBDA: f64 = 1.0 / 65536.0;
pub const FLOOR: f32 = 1.0 / 64.0;
pub const THRESHOLDS: [f64; 4] = [0.5, 0.75, 0.875, 0.9375];
pub const TOP_COUNTRIES: usize = 32;
const SALT_SAMPLE: u64 = 1;
const SALT_KNOCK: u64 = 2;
const SALT_PRIOR: u64 = 4;

const F_SHARE: usize = 0;
const F_SHARE_N: usize = 1;
const F_UNSEEN: usize = 2;
const F_LOGSHARE: usize = 3;
const F_KIND: usize = 4;
const F_HITS: usize = 8;
const F_COS: usize = 9;
const F_TEXT: usize = 10;
const F_OA: usize = 11;
const F_LOGOA: usize = 12;
const F_REL: usize = 13;
const F_ACT: usize = 14;
const F_ABSENT: usize = 15;
const F_OA_UNDATED: usize = 16;
const F_CITY: usize = 17;
const F_ADMIN: usize = 18;
const F_CITY_MISS: usize = 19;
const F_VIA: usize = 20;
const F_TYPE: usize = 21;
const TYPE_BITS: usize = 9;
const F_NONE: usize = F_TYPE + TYPE_BITS * GROUPS;
const F_NONE_N: usize = F_NONE + GROUPS;
const F_NONE_NAME: usize = F_NONE_N + 1;
const F_NONE_OA: usize = F_NONE_NAME + 1;
const F_OTHER: usize = F_NONE_OA + 1;
const F_OTHER_N: usize = F_OTHER + GROUPS;
const F_OTHER_NAME: usize = F_OTHER_N + 1;
const F_OTHER_EMPTY: usize = F_OTHER_NAME + 1;
const F_OTHER_OA: usize = F_OTHER_EMPTY + 1;
pub const DIM: usize = F_OTHER_OA + 1;

pub const E_OWN: u16 = 1;
pub const E_SUCCESSOR: u16 = 2;
pub const E_NAME: u16 = 4;
pub const E_FORM: u16 = 8;
pub const E_OA: u16 = 16;
pub const E_TEXT: u16 = 32;
pub const E_TRUNCATED: u16 = 64;
pub const E_UNDATED: u16 = 128;
pub const E_OVERTURNED: u16 = 256;

pub fn feature_names() -> Vec<String> {
    let mut n: Vec<String> = [
        "share",
        "share_x_log_labelled",
        "unseen_x_log_labelled",
        "log_share",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    n.extend(KINDS.iter().map(|k| format!("name_{k}")));
    n.extend(
        [
            "log_name_hits",
            "text_cosine",
            "text_present",
            "oa_share",
            "log_oa_share",
            "oa_related",
            "log_active_years_present",
            "log_active_years_absent",
            "oa_share_undated",
            "city_matches_location",
            "city_or_region_matches_admin1",
            "city_stated_no_match",
            "via_successor",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    for t in TYPES {
        for g in 0..GROUPS {
            n.push(format!("type_{t}_x_{}", Mention::group_name(g)));
        }
    }
    for g in 0..GROUPS {
        n.push(format!("none_{}", Mention::group_name(g)));
    }
    n.extend(
        ["none_log_labelled", "none_name_hit", "none_oa_present"]
            .iter()
            .map(|s| s.to_string()),
    );
    for g in 0..GROUPS {
        n.push(format!("other_{}", Mention::group_name(g)));
    }
    n.extend(
        [
            "other_log_labelled",
            "other_name_hit",
            "other_no_candidates",
            "other_oa_present",
        ]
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
    pub out: PathBuf,
    pub release: u16,
    pub log: PathBuf,
}

#[derive(Default)]
pub struct FormStats {
    pub start: Vec<u64>,
    pub entries: Vec<(u32, [f32; 4])>,
    pub totals: Vec<[f32; 4]>,
}

impl FormStats {
    pub fn build(rows: &[Mention], owns: &[crate::ror::Own], forms: usize) -> Self {
        let mut tuples: Vec<(u32, u32, u8, f32)> = Vec::new();
        for m in rows {
            let own = &owns[m.own as usize];
            if own.targets.is_empty() {
                continue;
            }
            let w = 1.0 / own.targets.len() as f32;
            for &t in &own.targets {
                tuples.push((m.form, t, fold(m.orcid) as u8, w));
            }
        }
        tuples.par_sort_unstable_by_key(|t| (t.0, t.1, t.2));
        let mut s = FormStats {
            start: vec![0; forms + 1],
            entries: Vec::new(),
            totals: vec![[0.0; 4]; forms],
        };
        let mut counts = vec![0u64; forms];
        let mut prev: Option<(u32, u32)> = None;
        for &(f, r, k, w) in &tuples {
            if prev != Some((f, r)) {
                s.entries.push((r, [0.0; 4]));
                counts[f as usize] += 1;
                prev = Some((f, r));
            }
            if let Some(last) = s.entries.last_mut() {
                last.1[k as usize] += w;
            }
            s.totals[f as usize][k as usize] += w;
        }
        let mut acc = 0u64;
        for (f, c) in counts.iter().enumerate() {
            s.start[f] = acc;
            acc += c;
        }
        s.start[forms] = acc;
        s
    }

    pub fn of(&self, form: u32, exclude: Option<usize>) -> (f32, Vec<(u32, f32)>) {
        let f = form as usize;
        if f + 1 >= self.start.len() {
            return (0.0, Vec::new());
        }
        let sum = |c: &[f32; 4]| -> f32 {
            c.iter()
                .enumerate()
                .filter(|(k, _)| Some(*k) != exclude)
                .map(|(_, v)| v)
                .sum()
        };
        let n = sum(&self.totals[f]);
        if n <= 0.0 {
            return (0.0, Vec::new());
        }
        let list = self.entries[self.start[f] as usize..self.start[f + 1] as usize]
            .iter()
            .map(|(r, c)| (*r, sum(c) / n))
            .filter(|x| x.1 > 0.0)
            .collect();
        (n, list)
    }
}

#[derive(Default)]
pub struct Text {
    pub map: HashMap<(u32, u16), Vec<(u32, f32)>>,
}

impl Text {
    pub fn load(path: &Path, strings: &Strings, ror: &Ror) -> Result<Self> {
        let mut t = Text::default();
        if !path.exists() {
            return Ok(t);
        }
        scan(path, &["form", "country", "ror", "cosine"], |b| {
            let form = texts(b, "form")?;
            let cc = b
                .column_by_name("country")
                .and_then(|c| c.as_any().downcast_ref::<arrow_array::StringArray>());
            let id = texts(b, "ror")?;
            let cos = cosines(b)?;
            for (r, &cosine) in cos.iter().enumerate() {
                let Some(name) = strings.get(form.value(r)) else {
                    continue;
                };
                let bare = id.value(r).trim();
                let bare = bare.strip_prefix("https://ror.org/").unwrap_or(bare);
                let Some(idx) = ror.index(bare) else {
                    continue;
                };
                let c = cc
                    .and_then(|a| text_at(a, r))
                    .map_or(0, crate::ror::country);
                for target in ror.targets(idx).0 {
                    let e = t.map.entry((name, c)).or_default();
                    match e.iter_mut().find(|x| x.0 == target) {
                        Some(x) => x.1 = x.1.max(cosine),
                        None => e.push((target, cosine)),
                    }
                }
            }
            Ok(())
        })?;
        Ok(t)
    }

    fn of(&self, name: u32, cc: u16) -> impl Iterator<Item = &(u32, f32)> {
        self.map
            .get(&(name, cc))
            .into_iter()
            .chain(self.map.get(&(name, 0)))
            .flatten()
    }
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

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cand {
    pub ror: u32,
    pub own: bool,
    pub kind: u8,
    pub hits: u8,
    pub share: f32,
    pub oa: f32,
    pub rel: f32,
    pub cos: f32,
    pub text: bool,
    pub via: bool,
    pub oa_only: bool,
    pub city: bool,
    pub admin: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Built {
    pub cands: Vec<Cand>,
    pub n: f32,
    pub any_name: bool,
    pub has_oa: bool,
    pub active: u8,
    pub truncated: bool,
    pub text: bool,
}

pub struct Ctx<'a> {
    pub mentions: &'a Mentions,
    pub ror: &'a Ror,
    pub gaz: &'a Gazetteer,
    pub stats: &'a FormStats,
    pub oa: &'a Oa,
    pub text: &'a Text,
}

fn entry(cands: &mut Vec<Cand>, ror: u32) -> &mut Cand {
    let pos = match cands.iter().position(|c| c.ror == ror) {
        Some(p) => p,
        None => {
            cands.push(Cand {
                ror,
                oa_only: true,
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

impl Ctx<'_> {
    pub fn contributes(&self, m: &Mention) -> bool {
        !self.mentions.own(m).targets.is_empty()
    }

    pub fn build(&self, idx: usize, masked: bool) -> Built {
        let m = &self.mentions.rows[idx];
        let own = self.mentions.own(m);
        let mut b = Built::default();
        let mut cands: Vec<Cand> = Vec::new();
        if !masked {
            for &t in &own.targets {
                let c = entry(&mut cands, t);
                c.own = true;
                c.oa_only = false;
                c.via |= own.via_successor;
            }
        }
        if m.country != 0 && m.name != 0 {
            let hits = self
                .ror
                .name_hits(self.mentions.strings.text(m.name), m.country);
            let count = hits.len().min(255) as u8;
            for h in hits {
                let c = entry(&mut cands, h.ror);
                c.oa_only = false;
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
        let exclude = self.contributes(m).then(|| fold(m.orcid));
        let (n, shares) = self.stats.of(m.form, exclude);
        b.n = n;
        for (r, s) in shares {
            let c = entry(&mut cands, r);
            c.oa_only = false;
            c.share = s;
        }
        for &(r, cos) in self.text.of(m.name, m.country) {
            let c = entry(&mut cands, r);
            c.oa_only = false;
            c.cos = c.cos.max(cos);
            c.text = true;
            b.text = true;
        }
        if m.table == 0 {
            let list = self.oa.of(idx);
            b.active = self.oa.active[idx];
            b.has_oa = b.active > 0;
            for &(r, s) in list {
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
        if cands.len() > KEEP {
            let score = |c: &Cand| -> f32 {
                if c.own {
                    1024.0
                } else {
                    c.share + kind_score(c.kind) + c.oa + c.rel / 2.0 + c.cos
                }
            };
            cands.sort_by(|a, x| score(x).total_cmp(&score(a)).then(a.ror.cmp(&x.ror)));
            cands.truncate(KEEP);
            b.truncated = true;
        }
        cands.sort_by_key(|c| c.ror);
        for c in cands.iter_mut() {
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

pub fn options(b: &Built, m: &Mention, ror: &Ror, internal: bool) -> (Vec<usize>, Vec<Sparse>) {
    let g = m.group();
    let ln_n = (1.0 + b.n).ln();
    let undated = m.undated;
    let mut keep = Vec::new();
    let mut out: Vec<Sparse> = Vec::new();
    for (k, c) in b.cands.iter().enumerate() {
        if internal && c.oa_only {
            continue;
        }
        keep.push(k);
        let mut x: Sparse = Vec::with_capacity(16);
        let f = |i: usize, v: f32| (i as u16, v);
        x.push(f(F_SHARE, c.share));
        if b.n > 0.0 {
            x.push(f(F_SHARE_N, c.share * ln_n));
            x.push(f(F_LOGSHARE, (c.share + FLOOR).ln()));
            if c.share == 0.0 {
                x.push(f(F_UNSEEN, ln_n));
            }
        }
        if c.kind > 0 {
            x.push(f(F_KIND + usize::from(c.kind) - 1, 1.0));
            x.push(f(F_HITS, f32::from(c.hits).ln()));
        }
        if c.text {
            x.push(f(F_COS, c.cos));
            x.push(f(F_TEXT, 1.0));
        }
        if !internal {
            x.push(f(F_OA, c.oa));
            x.push(f(F_REL, c.rel));
            if b.has_oa {
                x.push(f(F_LOGOA, (c.oa + FLOOR).ln()));
                let a = (1.0 + f32::from(b.active)).ln();
                if c.oa > 0.0 {
                    x.push(f(F_ACT, a));
                } else {
                    x.push(f(F_ABSENT, a));
                }
                if undated {
                    x.push(f(F_OA_UNDATED, c.oa));
                }
            }
        }
        if c.city {
            x.push(f(F_CITY, 1.0));
        }
        if c.admin {
            x.push(f(F_ADMIN, 1.0));
        }
        if m.city != 0 && !c.city && !c.admin {
            x.push(f(F_CITY_MISS, 1.0));
        }
        if c.via {
            x.push(f(F_VIA, 1.0));
        }
        let types = ror.types[c.ror as usize];
        for t in 0..TYPE_BITS {
            if types & (1 << t) != 0 {
                x.push(f(F_TYPE + t * GROUPS + g, 1.0));
            }
        }
        out.push(x);
    }
    let any_name = b.any_name;
    let mut none: Sparse = vec![((F_NONE + g) as u16, 1.0), (F_NONE_N as u16, ln_n)];
    let mut other: Sparse = vec![((F_OTHER + g) as u16, 1.0), (F_OTHER_N as u16, ln_n)];
    if any_name {
        none.push((F_NONE_NAME as u16, 1.0));
        other.push((F_OTHER_NAME as u16, 1.0));
    }
    if keep.is_empty() {
        other.push((F_OTHER_EMPTY as u16, 1.0));
    }
    if !internal && b.has_oa {
        none.push((F_NONE_OA as u16, 1.0));
        other.push((F_OTHER_OA as u16, 1.0));
    }
    out.push(none);
    out.push(other);
    (keep, out)
}

pub fn utilities(opts: &[Sparse], w: &[f64]) -> Vec<f64> {
    opts.iter()
        .map(|o| o.iter().map(|&(i, v)| w[i as usize] * f64::from(v)).sum())
        .collect()
}

pub struct Model {
    pub weights: Vec<f64>,
    pub rho: f64,
    pub shift: [f64; GROUPS],
}

pub struct Posterior {
    pub keep: Vec<usize>,
    pub p: Vec<f64>,
}

pub fn posterior(
    b: &Built,
    m: &Mention,
    targets: &[u32],
    labelled: bool,
    ror: &Ror,
    model: &Model,
    internal: bool,
) -> Posterior {
    let (keep, opts) = options(b, m, ror, internal);
    let mut u = utilities(&opts, &model.weights);
    let k = keep.len();
    if !labelled {
        u[k] += model.shift[m.group()];
        u[k + 1] += model.shift[m.group()];
    }
    softmax(&mut u);
    if !targets.is_empty() {
        let mut agree = vec![0.0; u.len()];
        let share = 1.0 / targets.len() as f64;
        for (j, &c) in keep.iter().enumerate() {
            if targets.contains(&b.cands[c].ror) {
                agree[j] = share;
            }
        }
        logit::evidence_posterior(&mut u, &agree, model.rho);
    }
    Posterior { keep, p: u }
}

pub fn training_target(b: &mut Built, truth: u32, knock: bool, internal: bool) -> usize {
    if knock {
        b.cands.retain(|c| c.ror != truth);
    }
    let listed: Vec<usize> = b
        .cands
        .iter()
        .enumerate()
        .filter(|(_, c)| !(internal && c.oa_only))
        .map(|(k, _)| k)
        .collect();
    if knock {
        return listed.len();
    }
    listed
        .iter()
        .position(|&k| b.cands[k].ror == truth)
        .unwrap_or(listed.len() + 1)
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
        (2, country_text(m.country).unwrap_or_else(|| "none".into())),
    ]
}

struct Trained {
    fit: Fit,
    rho: f64,
    prior: f64,
    shift: [f64; GROUPS],
    shares: [f64; GROUPS],
    knocked: usize,
    other: usize,
}

fn train(ctx: &Ctx, sample: &[u32], internal: bool, log: &Log) -> Trained {
    let rows = &ctx.mentions.rows;
    let parts: Vec<(Data, usize, usize)> = sample
        .par_chunks(1 << 16)
        .map(|chunk| {
            let mut d = Data::new();
            let mut knocked = 0;
            let mut other = 0;
            for &i in chunk {
                let m = &rows[i as usize];
                let truth = ctx.mentions.own(m).targets[0];
                let knock = key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT);
                let mut b = ctx.build(i as usize, true);
                let t = training_target(&mut b, truth, knock, internal);
                let (keep, opts) = options(&b, m, ctx.ror, internal);
                knocked += usize::from(knock);
                other += usize::from(t == keep.len() + 1);
                d.push(&opts, t);
            }
            (d, knocked, other)
        })
        .collect();
    let mut data = Data::new();
    let mut knocked = 0;
    let mut other = 0;
    for (d, k, o) in parts {
        data.append(d);
        knocked += k;
        other += o;
    }
    log.line(&format!(
        "{} model: {} samples, {} options, {knocked} knocked out, {other} truth unlisted",
        if internal { "internal" } else { "full" },
        data.len(),
        data.options()
    ));
    let fit = logit::fit(&data, DIM, LAMBDA);
    log.line(&format!(
        "fit: loss {:.5} after {} iterations",
        fit.loss, fit.iterations
    ));
    let evidence: Vec<(f64, f64)> = (0..data.len())
        .into_par_iter()
        .filter(|&s| {
            let m = &rows[sample[s] as usize];
            !key_hash(m, SALT_KNOCK).is_multiple_of(KNOCKOUT)
        })
        .map(|s| {
            let p = data.probabilities(s, &fit.weights);
            let t = data.target[s] as usize;
            (p[t], 1.0 / p.len() as f64)
        })
        .collect();
    let rho = logit::em_reliability(&evidence);
    let prior = (knocked + other) as f64 / data.len().max(1) as f64;
    Trained {
        fit,
        rho,
        prior,
        shift: [0.0; GROUPS],
        shares: [0.0; GROUPS],
        knocked,
        other,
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
            let b = ctx.build(i as usize, false);
            let post = posterior(&b, m, &[], true, ctx.ror, &model, internal);
            let k = post.keep.len();
            (m.group(), post.p[k] + post.p[k + 1])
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

fn evaluate(ctx: &Ctx, models: &[Model; 2], holdout_rows: &[u32]) -> Eval {
    let rows = &ctx.mentions.rows;
    holdout_rows
        .par_chunks(1 << 12)
        .map(|chunk| {
            let mut e = Eval::default();
            for &i in chunk {
                let m = &rows[i as usize];
                let truth = ctx.mentions.own(m).targets[0];
                let keys = metric_keys(m);
                let b = ctx.build(i as usize, true);
                for (v, model) in models.iter().enumerate() {
                    let post = posterior(&b, m, &[], true, ctx.ror, model, v == 1);
                    let k = post.keep.len();
                    let named: Vec<f64> = post.p[..k].to_vec();
                    let truth_pos = post.keep.iter().position(|&c| b.cands[c].ror == truth);
                    let p_truth = truth_pos.map_or(post.p[k + 1], |j| post.p[j]);
                    let (top, p_top) = post
                        .p
                        .iter()
                        .enumerate()
                        .fold((0, -1.0), |a, (j, &p)| if p > a.1 { (j, p) } else { a });
                    let correct = truth_pos == Some(top) && top < named.len();
                    let g = if v == 0 { &mut e.full } else { &mut e.internal };
                    g.add(&keys, p_top, correct, p_truth);
                }
            }
            e
        })
        .reduce(Eval::default, |a, b| Eval {
            full: a.full.merge(b.full),
            internal: a.internal.merge(b.internal),
        })
}

type Row = (u32, f32, f32, bool, u8, f32, f32, f32, f32, bool);

struct Out {
    cands: Vec<Row>,
    p_none: [f32; 2],
    p_other: [f32; 2],
    top: Option<(u32, f32)>,
    n: f32,
    active: u8,
    flags: u16,
}

fn infer(ctx: &Ctx, models: &[Model; 2], idx: usize) -> Out {
    let m = &ctx.mentions.rows[idx];
    let own = ctx.mentions.own(m);
    let labelled = own.status == SINGLE;
    let b = ctx.build(idx, false);
    let full = posterior(&b, m, &own.targets, labelled, ctx.ror, &models[0], false);
    let internal = posterior(&b, m, &own.targets, labelled, ctx.ror, &models[1], true);
    let mut p_int = vec![0.0f32; b.cands.len()];
    for (j, &c) in internal.keep.iter().enumerate() {
        p_int[c] = internal.p[j] as f32;
    }
    let mut cands: Vec<_> = full
        .keep
        .iter()
        .enumerate()
        .map(|(j, &c)| {
            let x = &b.cands[c];
            (
                x.ror,
                full.p[j] as f32,
                p_int[c],
                x.own,
                x.kind,
                x.share,
                x.oa,
                x.rel,
                x.cos,
                x.city,
            )
        })
        .collect();
    cands.sort_by(|a, x| x.1.total_cmp(&a.1).then(a.0.cmp(&x.0)));
    let k = full.keep.len();
    let ki = internal.keep.len();
    let mut flags = 0u16;
    if !own.targets.is_empty() {
        flags |= E_OWN;
        if cands.first().is_none_or(|c| !c.3) {
            flags |= E_OVERTURNED;
        }
    }
    if own.via_successor {
        flags |= E_SUCCESSOR;
    }
    if b.any_name {
        flags |= E_NAME;
    }
    if b.n > 0.0 {
        flags |= E_FORM;
    }
    if b.has_oa {
        flags |= E_OA;
    }
    if b.text {
        flags |= E_TEXT;
    }
    if b.truncated {
        flags |= E_TRUNCATED;
    }
    if m.undated {
        flags |= E_UNDATED;
    }
    Out {
        top: cands.first().map(|c| (c.0, c.1)),
        cands,
        p_none: [full.p[k] as f32, internal.p[ki] as f32],
        p_other: [full.p[k + 1] as f32, internal.p[ki + 1] as f32],
        n: b.n,
        active: b.active,
        flags,
    }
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
        f32s("form_labelled", outs.iter().map(|o| o.n).collect()),
        u8s("oa_active_years", outs.iter().map(|o| o.active).collect()),
        u16s("evidence", outs.iter().map(|o| o.flags).collect()),
    ])?;
    let total: usize = outs.iter().map(|o| o.cands.len()).sum();
    let mut c_orcid = Vec::with_capacity(total);
    let mut c_put = Vec::with_capacity(total);
    let mut c_host = Vec::with_capacity(total);
    let mut rank = Vec::with_capacity(total);
    let mut ror = Vec::with_capacity(total);
    let mut p = Vec::with_capacity(total);
    let mut pi = Vec::with_capacity(total);
    let mut own = Vec::with_capacity(total);
    let mut kind = Vec::with_capacity(total);
    let mut share = Vec::with_capacity(total);
    let mut oa = Vec::with_capacity(total);
    let mut rel = Vec::with_capacity(total);
    let mut cos = Vec::with_capacity(total);
    let mut city = Vec::with_capacity(total);
    for (k, o) in outs.iter().enumerate() {
        for (r, c) in o.cands.iter().enumerate() {
            c_orcid.push(orcids[k].as_str());
            c_put.push(puts[k]);
            c_host.push(hosts[k]);
            rank.push(r as u8 + 1);
            ror.push(ror_id(c.0));
            p.push(c.1);
            pi.push(c.2);
            own.push(c.3);
            kind.push((c.4 > 0).then(|| KINDS[c.4 as usize - 1]));
            share.push(c.5);
            oa.push(c.6);
            rel.push(c.7);
            cos.push(c.8);
            city.push(c.9);
        }
    }
    if total > 0 {
        cw.push(vec![
            strs("orcid", c_orcid),
            opt_u64s("put_code", c_put),
            opt_u16s("host_index", c_host),
            u8s("rank", rank),
            strs("ror", ror),
            f32s("p", p),
            f32s("p_internal", pi),
            flags("own", own),
            opt_strs("name_kind", kind),
            f32s("form_share", share),
            f32s("oa_share", oa),
            f32s("oa_related", rel),
            f32s("text_cosine", cos),
            flags("city_match", city),
        ])?;
    }
    Ok(())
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
    let mentions = mention::load(&o.snapshot, &ror, |s| log.line(s))?;
    log.line(&format!(
        "mentions: {}, strings {}, forms {}, own ids {}",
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
    let text = Text::load(
        &o.out.join("text_neighbors.parquet"),
        &mentions.strings,
        &ror,
    )?;
    log.line(&format!("text neighbours: {} forms", text.map.len()));
    let stats = FormStats::build(&mentions.rows, &mentions.owns, mentions.forms.len());
    log.line(&format!("form stats: {} entries", stats.entries.len()));
    let oa = org_oa(&o.evidence, &mentions.rows, &ror, o.release)?;
    log.line(&format!("openalex: {} entries", oa.entries.len()));
    lap("load_evidence", &mut t);
    let ctx = Ctx {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        stats: &stats,
        oa: &oa,
        text: &text,
    };
    let rows = &mentions.rows;
    let labelled = |m: &Mention| mentions.own(m).status == SINGLE;
    let train_pool: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(_, m)| labelled(m) && !holdout(m.orcid))
        .map(|(k, m)| (key_hash(m, SALT_SAMPLE), k as u32))
        .collect();
    let pool_size = train_pool.len();
    let sample = select(train_pool, SAMPLE);
    let un_pool: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(_, m)| !labelled(m) && !holdout(m.orcid))
        .map(|(k, m)| (key_hash(m, SALT_PRIOR), k as u32))
        .collect();
    let un_size = un_pool.len();
    let unlabelled = select(un_pool, SAMPLE);
    let held: Vec<u32> = rows
        .par_iter()
        .enumerate()
        .filter(|(_, m)| labelled(m) && holdout(m.orcid))
        .map(|(k, _)| k as u32)
        .collect();
    log.line(&format!(
        "labelled pool {pool_size}, sample {}, unlabelled pool {un_size}, sample {}, held out {}",
        sample.len(),
        unlabelled.len(),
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
    log.line(&format!(
        "held out: full acc {:.4} ll {:.4} ece {:.4}; internal acc {:.4} ll {:.4} ece {:.4}",
        eval.full.all.correct as f64 / eval.full.all.n.max(1) as f64,
        eval.full.all.log_loss / eval.full.all.n.max(1) as f64,
        eval.full.all.ece(),
        eval.internal.all.correct as f64 / eval.internal.all.n.max(1) as f64,
        eval.internal.all.log_loss / eval.internal.all.n.max(1) as f64,
        eval.internal.all.ece(),
    ));
    lap("evaluate", &mut t);
    let mut mw = Writer::new(&o.out.join("org_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("org_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut coverage_internal = Coverage::default();
    let mut candidates = 0u64;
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
                    let l = labelled(m);
                    a.add(m, l, out.top.map_or(0.0, |x| x.1), out.p_none[0]);
                    let top_int = out.cands.iter().map(|c| c.2).fold(0.0f32, f32::max);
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
        write_chunk(&ctx, range, &outs, &mut mw, &mut cw, o.release)?;
        log.line(&format!("wrote mentions up to {}", start + CHUNK));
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
                json!({"absent_share": tr.shares[g], "logit_shift": tr.shift[g]}),
            );
        }
        json!({
            "weights": w,
            "rho": tr.rho,
            "training_absent_prior": tr.prior,
            "unlabelled_absent_prior": shares,
            "loss": tr.fit.loss,
            "iterations": tr.fit.iterations,
            "samples": tr.fit.samples,
            "options": tr.fit.options,
            "knocked_out": tr.knocked,
            "truth_unlisted": tr.other,
        })
    };
    let kinds = ["by_group", "by_source", "by_country"];
    write_json(
        &o.out.join("org_model.json"),
        &json!({
            "release": o.release,
            "inputs": {
                "snapshot": o.snapshot, "ror": o.ror, "geonames": o.geonames,
                "evidence": o.evidence, "text_neighbors": !text.map.is_empty(),
            },
            "scheme": {
                "folds": "4 folds by splitmix64(orcid code) & 3; a mention whose own id resolves uses only the other folds in its form share",
                "holdout": "persons with (splitmix64(orcid code) >> 8) & 15 == 0 are excluded from all fitting",
                "knockout": format!("1/{KNOCKOUT} of training mentions lose their true candidate and target none"),
                "prior_shift": "EM on unlabelled mentions re-estimates the share of mass outside the listed candidates (none plus other) per table and section; the shift is added to both none and other",
                "sample": SAMPLE,
                "keep": KEEP,
                "lambda": LAMBDA,
                "unlabelled": "own id does not resolve to exactly one active ROR record",
            },
            "sizes": {
                "mentions": mention_rows,
                "candidates": candidate_rows,
                "labelled_pool": pool_size,
                "unlabelled_pool": un_size,
                "training_sample": sample.len(),
                "unlabelled_sample": unlabelled.len(),
                "held_out": held.len(),
                "mean_candidates": candidates as f64 / mention_rows.max(1) as f64,
            },
            "full": model_json(0),
            "internal": model_json(1),
            "metrics": {
                "held_out_full": eval.full.json(&kinds, TOP_COUNTRIES),
                "held_out_internal": eval.internal.json(&kinds, TOP_COUNTRIES),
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
        "done: {mention_rows} mentions, {candidate_rows} candidates"
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ror::{MULTIPLE, NameHit, Own};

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
            related: vec![vec![2], vec![], vec![0], vec![]],
            ..Ror::default()
        };
        r.crosswalk.insert((1, "42".into()), vec![1]);
        r.names.insert(
            "alpha university".into(),
            vec![(
                crate::ror::country("US"),
                NameHit {
                    ror: 0,
                    kind: 1,
                    via_successor: false,
                },
            )],
        );
        r
    }

    fn mention(orcid: u64, form: u32, name: u32, own: u32) -> Mention {
        Mention {
            orcid,
            put_code: orcid,
            host: NO_HOST,
            table: 0,
            section: 0,
            name,
            form,
            country: crate::ror::country("US"),
            own,
            ..Mention::default()
        }
    }

    fn mentions_fixture(r: &Ror) -> Mentions {
        let mut strings = Strings::new();
        let name = strings.id("alpha university".into());
        let owns = vec![
            Own::default(),
            r.resolve("ROR", "https://ror.org/00a"),
            r.resolve("ROR", "00c"),
        ];
        let rows = (0..64u64)
            .map(|k| mention(k, 0, name, if k % 2 == 0 { 1 } else { 2 }))
            .chain([mention(1000, 0, name, 0)])
            .collect();
        Mentions {
            rows,
            strings,
            ids: Strings::new(),
            forms: vec![(name, crate::ror::country("US"))],
            owns,
            odd_orcids: Vec::new(),
        }
    }

    #[test]
    fn crosswalk_replaces_inactive_records_with_every_active_successor() {
        let r = ror_fixture();
        let own = r.resolve("RINGGOLD", "42");
        assert_eq!(own.status, MULTIPLE);
        assert_eq!(own.targets, vec![0, 2]);
        assert!(own.via_successor);
        let direct = r.resolve("ROR", "https://ror.org/00b");
        assert_eq!(direct.targets, vec![0, 2]);
        assert_eq!(r.resolve("ROR", "00d").status, SINGLE);
        assert_eq!(r.resolve("GRID", "grid.1").status, crate::ror::UNMAPPED);
    }

    #[test]
    fn cross_fitting_keeps_a_mention_out_of_its_own_form_share() {
        let r = ror_fixture();
        let mut ms = mentions_fixture(&r);
        ms.rows.truncate(1);
        ms.rows.push(mention(4096, 0, ms.rows[0].name, 2));
        let f0 = fold(ms.rows[0].orcid);
        let f1 = fold(ms.rows[1].orcid);
        let stats = FormStats::build(&ms.rows, &ms.owns, 1);
        let (n_all, all) = stats.of(0, None);
        assert_eq!(n_all, 2.0);
        assert_eq!(all.len(), 2);
        let (n, list) = stats.of(0, Some(f0));
        if f0 == f1 {
            assert_eq!(n, 0.0);
            assert!(list.is_empty());
        } else {
            assert_eq!(n, 1.0);
            assert_eq!(list, vec![(2, 1.0)]);
        }
    }

    fn ctx_parts(ms: &Mentions) -> (FormStats, Oa, Text, Gazetteer) {
        (
            FormStats::build(&ms.rows, &ms.owns, ms.forms.len()),
            Oa::empty(ms.rows.len()),
            Text::default(),
            Gazetteer::default(),
        )
    }

    #[test]
    fn knockout_removes_the_truth_and_targets_none() {
        let r = ror_fixture();
        let ms = mentions_fixture(&r);
        let (stats, oa, text, gaz) = ctx_parts(&ms);
        let ctx = Ctx {
            mentions: &ms,
            ror: &r,
            gaz: &gaz,
            stats: &stats,
            oa: &oa,
            text: &text,
        };
        let mut b = ctx.build(0, true);
        assert!(b.cands.iter().any(|c| c.ror == 0));
        assert!(b.cands.iter().all(|c| !c.own));
        let t = training_target(&mut b, 0, true, false);
        assert!(b.cands.iter().all(|c| c.ror != 0));
        let (keep, opts) = options(&b, &ms.rows[0], &r, false);
        assert_eq!(t, keep.len());
        assert_eq!(opts.len(), keep.len() + 2);
        let mut b2 = ctx.build(0, true);
        let t2 = training_target(&mut b2, 0, false, false);
        assert_eq!(b2.cands[t2].ror, 0);
        let mut b3 = ctx.build(0, true);
        let t3 = training_target(&mut b3, 3, false, false);
        assert_eq!(t3, b3.cands.len() + 1);
    }

    #[test]
    fn probabilities_sum_to_one_across_candidates_none_and_other() {
        let r = ror_fixture();
        let ms = mentions_fixture(&r);
        let (stats, oa, text, gaz) = ctx_parts(&ms);
        let ctx = Ctx {
            mentions: &ms,
            ror: &r,
            gaz: &gaz,
            stats: &stats,
            oa: &oa,
            text: &text,
        };
        let mut w = vec![0.0; DIM];
        w[F_SHARE] = 2.0;
        w[F_NONE] = -1.0;
        let models = [0.9, 0.5].map(|rho| Model {
            weights: w.clone(),
            rho,
            shift: [0.5; GROUPS],
        });
        for i in [0usize, 1, 64] {
            let out = infer(&ctx, &models, i);
            for v in 0..2 {
                let named: f32 = out
                    .cands
                    .iter()
                    .map(|c| if v == 0 { c.1 } else { c.2 })
                    .sum();
                let total = named + out.p_none[v] + out.p_other[v];
                assert!((total - 1.0).abs() < 1e-5, "{total}");
            }
        }
        let out = infer(&ctx, &models, 1);
        assert_eq!(out.top.map(|t| t.0), Some(2));
    }
}
