use crate::agg::{Agg, NO_KEY, Reading};
use crate::fit::{
    self, Built, CHECK, Fitted, Inputs, Model, Pass, SALT_CHECK, exclusion_counts, listing, mixed,
    select, source_name, statistic, stratum, theta,
};
use crate::geo::Gazetteer;
use crate::io::{Log, write_json};
use crate::mention::{
    self, GROUPS, Mention, Mentions, NO_HOST, NO_ORG, NO_PUT, NO_SECTION, NO_YEAR, SECTIONS,
    TABLES, calibration, fold, holdout, key_hash,
};
use crate::mlp::Work;
use crate::oa::{self, Oa};
use crate::ror::{KINDS, OWN_STATUS, Ror, TYPES, country, country_text};
use crate::table::{
    Writer, f32s, flags, opt_f32s, opt_strs, opt_u16s, opt_u32s, opt_u64s, scan, str_lists, strs,
    text_at, texts, u8s, u16s, values,
};
use crate::trust;
use anyhow::{Result, bail};
use arrow_array::types::{Float32Type, Float64Type, UInt32Type};
use arrow_array::{Array, PrimitiveArray, RecordBatch};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const LIST: usize = 16;
pub const FLOOR: f32 = 1.0 / 64.0;
pub const THRESHOLDS: [f64; 4] = [0.5, 0.75, 0.875, 0.9375];
pub const TOP_COUNTRIES: usize = 32;
const TYPE_BITS: usize = 9;
const WRITE: usize = 1 << 20;

pub const E_OWN: u16 = 1;
pub const E_SUCCESSOR: u16 = 2;
pub const E_NAME: u16 = 4;
pub const E_FORM: u16 = 8;
pub const E_OA: u16 = 16;
pub const E_TEXT: u16 = 32;
pub const E_TRUNCATED: u16 = 64;
pub const E_UNDATED: u16 = 128;
pub const E_OVERTURNED: u16 = 256;

const ROLE_CAND: u8 = 0;
const ROLE_NONE: u8 = 1;
const ROLE_OTHER: u8 = 2;

const B_TEXT: u8 = 1;
const B_VIA: u8 = 2;
const B_CITY: u8 = 4;
const B_ADMIN: u8 = 8;
const B_COUNTRY: u8 = 16;

const H_OA: u8 = 1;
const H_CITY: u8 = 2;
const H_COUNTRY: u8 = 4;

pub struct Options {
    pub snapshot: PathBuf,
    pub ror: PathBuf,
    pub geonames: PathBuf,
    pub evidence: PathBuf,
    pub names: PathBuf,
    pub neighbours: PathBuf,
    pub out: PathBuf,
    pub keys: Option<PathBuf>,
    pub release: u16,
    pub release_name: String,
    pub residuals: Vec<String>,
    pub log: PathBuf,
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

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Row {
    pub ror: u32,
    pub cos: f32,
    pub s: f32,
    pub sc: f32,
    pub oa: f32,
    pub rel: f32,
    pub types: u16,
    pub kind: u8,
    pub bits: u8,
    pub role: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Head {
    pub n: f32,
    pub nc: f32,
    pub hits: u8,
    pub active: u8,
    pub group: u8,
    pub bits: u8,
    pub rows: u16,
}

pub struct Org<'a> {
    pub mentions: &'a Mentions,
    pub ror: &'a Ror,
    pub gaz: &'a Gazetteer,
    pub city_key: &'a [u32],
    pub city_keys: usize,
    pub oa: &'a Oa,
    pub text: &'a Neighbours,
}

pub struct Detail {
    pub hits: Vec<(u32, u8, bool)>,
    pub text: Vec<(u32, f32)>,
    pub oa: Vec<(u32, f32)>,
    pub form: Reading,
    pub city: Reading,
    pub any_text: bool,
}

fn ln1(x: f32) -> f32 {
    (1.0 + x).ln()
}

fn smooth(s: f32, n: f32) -> f32 {
    ((s * n + 1.0) / (n + 1.0)).ln()
}

impl Org<'_> {
    pub fn names(&self, m: &Mention, knock: &[u32]) -> Vec<(u32, u8, bool)> {
        if m.country == 0 || m.name == 0 {
            return Vec::new();
        }
        let mut hits: Vec<(u32, u8, bool)> = Vec::new();
        for h in self
            .ror
            .name_hits(self.mentions.strings.text(m.name), m.country)
        {
            if knock.contains(&h.ror) {
                continue;
            }
            match hits.iter_mut().find(|x| x.0 == h.ror) {
                Some(x) => {
                    x.1 = x.1.min(h.kind);
                    x.2 |= h.via_successor;
                }
                None => hits.push((h.ror, h.kind, h.via_successor)),
            }
        }
        hits.sort_by_key(|x| (x.1, x.0));
        hits
    }

    pub fn texts(&self, m: &Mention, knock: &[u32]) -> Vec<(u32, f32)> {
        let mut list: Vec<(u32, f32)> = Vec::new();
        for (r, cos) in self.text.of(m.org, m.country) {
            if knock.contains(&r) {
                continue;
            }
            match list.iter_mut().find(|x| x.0 == r) {
                Some(x) => x.1 = x.1.max(cos),
                None => list.push((r, cos)),
            }
        }
        list
    }

    pub fn openalex(&self, i: usize, knock: &[u32]) -> Vec<(u32, f32)> {
        self.oa
            .of(i)
            .iter()
            .copied()
            .filter(|x| !knock.contains(&x.0))
            .collect()
    }

    pub fn detail(&self, i: usize, v: usize, inputs: Inputs) -> (Built<Head, Row>, Detail) {
        let m = &self.mentions.rows[i];
        let label = self.mentions.label(m);
        let knock = inputs.knock;
        let hits = self.names(m, knock);
        let text = self.texts(m, knock);
        let oa = if v == 0 {
            self.openalex(i, knock)
        } else {
            Vec::new()
        };
        let (f, mask) = if inputs.lenient {
            (4, 0)
        } else {
            (fold(m.orcid), if label.is_empty() { 0 } else { m.own })
        };
        let (form, city) = if inputs.aggs.len() == 2 {
            (
                inputs.aggs[0].read(m.form, f, mask, knock),
                inputs.aggs[1].read(self.city_key[i], f, mask, knock),
            )
        } else {
            (Reading::empty(), Reading::empty())
        };
        let mut opts: Vec<u32> = Vec::new();
        opts.extend(hits.iter().take(LIST).map(|x| x.0));
        opts.extend(text.iter().map(|x| x.0));
        opts.extend(form.top.iter().map(|x| x.0));
        opts.extend(city.top.iter().map(|x| x.0));
        let mut by_oa = oa.clone();
        by_oa.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        opts.extend(by_oa.iter().take(LIST).map(|x| x.0));
        opts.sort_unstable();
        opts.dedup();
        let truncated = hits.len() > LIST || by_oa.len() > LIST || form.truncated || city.truncated;
        let active = if v == 0 { self.oa.active[i] } else { 0 };
        let mut hb = 0u8;
        if active > 0 {
            hb |= H_OA;
        }
        if m.city != 0 {
            hb |= H_CITY;
        }
        if m.country != 0 {
            hb |= H_COUNTRY;
        }
        let head = Head {
            n: form.n as f32,
            nc: city.n as f32,
            hits: hits.len().min(255) as u8,
            active,
            group: m.group() as u8,
            bits: hb,
            rows: (opts.len() + 2).min(usize::from(u16::MAX)) as u16,
        };
        let mut rows: Vec<Row> = Vec::with_capacity(opts.len() + 2);
        for &r in &opts {
            let mut row = Row {
                ror: r,
                types: self.ror.types[r as usize],
                role: ROLE_CAND,
                ..Row::default()
            };
            if let Some(h) = hits.iter().find(|x| x.0 == r) {
                row.kind = h.1;
                if h.2 {
                    row.bits |= B_VIA;
                }
            }
            if let Some(t) = text.iter().find(|x| x.0 == r) {
                row.cos = t.1;
                row.bits |= B_TEXT;
            }
            if inputs.aggs.len() == 2 {
                row.s = inputs.aggs[0].share(&form, r) as f32;
                row.sc = inputs.aggs[1].share(&city, r) as f32;
            }
            if let Some(x) = oa.iter().find(|x| x.0 == r) {
                row.oa = x.1;
            }
            if !oa.is_empty() {
                let rel = &self.ror.related[r as usize];
                row.rel = oa
                    .iter()
                    .filter(|(o, _)| rel.binary_search(o).is_ok())
                    .map(|x| x.1)
                    .sum();
            }
            if m.country != 0 && self.ror.countries[r as usize].contains(&m.country) {
                row.bits |= B_COUNTRY;
            }
            for &g in &self.ror.locations[r as usize] {
                if m.city != 0 && self.gaz.names_of(g).binary_search(&m.city).is_ok() {
                    row.bits |= B_CITY;
                }
                let admin = self.gaz.admin_names_of(self.gaz.admin_of(g));
                if (m.city != 0 && admin.binary_search(&m.city).is_ok())
                    || (m.region != 0 && admin.binary_search(&m.region).is_ok())
                {
                    row.bits |= B_ADMIN;
                }
            }
            rows.push(row);
        }
        rows.push(Row {
            ror: u32::MAX,
            s: form.none as f32,
            sc: city.none as f32,
            role: ROLE_NONE,
            ..Row::default()
        });
        rows.push(Row {
            ror: u32::MAX,
            s: form.other as f32,
            sc: city.other as f32,
            role: ROLE_OTHER,
            ..Row::default()
        });
        let any_text = !text.is_empty();
        (
            Built {
                opts,
                head,
                rows,
                truncated,
            },
            Detail {
                hits,
                text,
                oa,
                form,
                city,
                any_text,
            },
        )
    }
}

pub fn input_names(v: usize) -> Vec<String> {
    let mut n: Vec<String> = ["text_cosine", "text_neighbour"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    n.extend(KINDS.iter().map(|k| format!("name_{k}")));
    n.extend(
        [
            "log_name_hits",
            "via_successor",
            "form_share",
            "log_smoothed_form_share",
            "log_1p_form_n",
            "form_city_share",
            "log_smoothed_form_city_share",
            "log_1p_form_city_n",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    if v == 0 {
        n.extend(
            [
                "oa_share",
                "log_oa_share",
                "oa_present",
                "oa_related_share",
                "log_1p_oa_active_years",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
    }
    n.extend(
        [
            "city_match",
            "admin1_match",
            "country_match",
            "city_stated",
            "country_stated",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    n.extend(TYPES.iter().map(|t| format!("type_{t}")));
    n.extend(
        ["row_candidate", "row_none", "row_other"]
            .iter()
            .map(|s| s.to_string()),
    );
    n.extend((0..GROUPS).map(Mention::group_name));
    n.push("log_1p_rows".into());
    n
}

fn bit(x: bool) -> f32 {
    f32::from(u8::from(x))
}

impl Pass for Org<'_> {
    type Head = Head;
    type Row = Row;

    fn mentions(&self) -> &Mentions {
        self.mentions
    }

    fn active(&self, _i: usize) -> bool {
        true
    }

    fn label(&self, i: usize) -> Vec<(u32, f64)> {
        let t = self.mentions.label(&self.mentions.rows[i]);
        let mut list: Vec<u32> = t.to_vec();
        list.sort_unstable();
        list.dedup();
        let share = 1.0 / list.len().max(1) as f64;
        list.into_iter().map(|r| (r, share)).collect()
    }

    fn keys(&self) -> usize {
        2
    }

    fn key(&self, a: usize, i: usize) -> u32 {
        if a == 0 {
            self.mentions.rows[i].form
        } else {
            self.city_key[i]
        }
    }

    fn key_count(&self, a: usize) -> usize {
        if a == 0 {
            self.mentions.forms.len()
        } else {
            self.city_keys
        }
    }

    fn build(&self, i: usize, v: usize, inputs: Inputs) -> Built<Head, Row> {
        self.detail(i, v, inputs).0
    }

    fn width(&self, v: usize) -> usize {
        input_names(v).len()
    }

    fn inputs(&self, v: usize) -> Vec<String> {
        input_names(v)
    }

    fn expand(&self, v: usize, h: &Head, r: &Row, out: &mut [f32]) {
        out.fill(0.0);
        let cand = r.role == ROLE_CAND;
        let mut c = 0;
        if cand {
            out[0] = r.cos;
            out[1] = bit(r.bits & B_TEXT != 0);
            if r.kind > 0 {
                out[2 + usize::from(r.kind) - 1] = 1.0;
                out[6] = f32::from(h.hits).ln();
            }
            out[7] = bit(r.bits & B_VIA != 0);
        }
        c += 8;
        out[c] = r.s;
        out[c + 1] = smooth(r.s, h.n);
        out[c + 2] = ln1(h.n);
        out[c + 3] = r.sc;
        out[c + 4] = smooth(r.sc, h.nc);
        out[c + 5] = ln1(h.nc);
        c += 6;
        if v == 0 {
            if h.bits & H_OA != 0 {
                if cand {
                    out[c] = r.oa;
                    out[c + 1] = (r.oa + FLOOR).ln();
                    out[c + 3] = r.rel;
                }
                out[c + 2] = 1.0;
                out[c + 4] = ln1(f32::from(h.active));
            }
            c += 5;
        }
        if cand {
            out[c] = bit(r.bits & B_CITY != 0);
            out[c + 1] = bit(r.bits & B_ADMIN != 0);
            out[c + 2] = bit(r.bits & B_COUNTRY != 0);
        }
        out[c + 3] = bit(h.bits & H_CITY != 0);
        out[c + 4] = bit(h.bits & H_COUNTRY != 0);
        c += 5;
        if cand {
            for t in 0..TYPE_BITS {
                if r.types & (1 << t) != 0 {
                    out[c + t] = 1.0;
                }
            }
        }
        c += TYPE_BITS;
        out[c + usize::from(r.role)] = 1.0;
        c += 3;
        out[c + usize::from(h.group)] = 1.0;
        c += GROUPS;
        out[c] = ln1(f32::from(h.rows));
    }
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
    pub trust: [Option<f32>; 2],
    pub top: Option<(u32, f32)>,
    pub n: f32,
    pub active: u8,
    pub flags: u16,
    pub deviation: f64,
}

pub fn infer(org: &Org, models: &[&Model; 2], aggs: &[&[Agg]; 2], i: usize) -> Out {
    let m = &org.mentions.rows[i];
    let own = org.mentions.own(m);
    let label = org.label(i);
    let labelled = !label.is_empty();
    let s = stratum(m);
    let mut w = Work::default();
    let mut out = Out::default();
    let mut flags = 0u16;
    let mut full_detail: Option<Detail> = None;
    for v in 0..2 {
        let model = models[v];
        let (b, d) = org.detail(i, v, Inputs::plain(aggs[v]));
        let pt = theta(org, v, model, &b, Some(s), &mut w);
        let trust = if labelled {
            let (e, o) = statistic(&b, &pt, &label);
            model.trust.w(m.own, trust::cell(e, o))
        } else {
            0.0
        };
        let (p, extra) = mixed(&b, &pt, &label, trust);
        let k = b.k();
        out.deviation = out
            .deviation
            .max(fit::deviation(&p, &extra))
            .max(fit::deviation(&pt, &[]));
        let listed = listing(&b, &p, &extra, &label);
        let mut sum = 0.0f64;
        let mut sum_m = 0.0f64;
        for &(r, x, _) in &listed {
            let pm = b.opts.binary_search(&r).map_or(0.0, |j| pt[j]);
            sum += x;
            sum_m += pm;
            let pos = match out.cands.iter().position(|c| c.ror == r) {
                Some(q) => q,
                None => {
                    out.cands.push(CandOut {
                        ror: r,
                        ..CandOut::default()
                    });
                    out.cands.len() - 1
                }
            };
            let e = &mut out.cands[pos];
            e.p[v] = x as f32;
            e.sel[v] = true;
            if labelled {
                e.pm[v] = Some(pm as f32);
            }
        }
        out.p_none[v] = p[k] as f32;
        out.p_other[v] = (1.0 - sum - p[k]).max(0.0) as f32;
        if labelled {
            out.pm_none[v] = Some(pt[k] as f32);
            out.pm_other[v] = Some((1.0 - sum_m - pt[k]).max(0.0) as f32);
            out.rho[v] = Some(model.trust.rho[m.own as usize] as f32);
            out.trust[v] = Some(trust as f32);
        }
        if b.truncated {
            flags |= E_TRUNCATED;
        }
        if v == 0 {
            out.n = d.form.n as f32;
            out.active = b.head.active;
            if d.form.n > 0.0 {
                flags |= E_FORM;
            }
            if b.head.active > 0 {
                flags |= E_OA;
            }
            if !d.hits.is_empty() {
                flags |= E_NAME;
            }
            if d.any_text {
                flags |= E_TEXT;
            }
            full_detail = Some(d);
        }
    }
    if let Some(d) = full_detail {
        for c in out.cands.iter_mut() {
            c.own = own.targets.contains(&c.ror);
            if let Some(h) = d.hits.iter().find(|x| x.0 == c.ror) {
                c.kind = h.1;
            }
            if let Some(t) = d.text.iter().find(|x| x.0 == c.ror) {
                c.cos = t.1;
            }
            if aggs[0].len() == 2 {
                c.share = aggs[0][0].share(&d.form, c.ror) as f32;
                c.city_share = aggs[0][1].share(&d.city, c.ror) as f32;
            }
            if let Some(x) = d.oa.iter().find(|x| x.0 == c.ror) {
                c.oa = x.1;
            }
            if !d.oa.is_empty() {
                let rel = &org.ror.related[c.ror as usize];
                c.rel =
                    d.oa.iter()
                        .filter(|(o, _)| rel.binary_search(o).is_ok())
                        .map(|x| x.1)
                        .sum();
            }
            c.country = m.country != 0 && org.ror.countries[c.ror as usize].contains(&m.country);
            c.city = m.city != 0
                && org.ror.locations[c.ror as usize]
                    .iter()
                    .any(|&g| org.gaz.names_of(g).binary_search(&m.city).is_ok());
            for v in 0..2 {
                if labelled && !c.sel[v] {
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
    if labelled {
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

pub fn internal_part(o: &Out) -> Vec<u64> {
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
    for x in [o.pm_none[1], o.pm_other[1], o.rho[1], o.trust[1]] {
        v.push(x.map_or(u64::MAX, |y| u64::from(y.to_bits())));
    }
    v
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
    org: &Org,
    items: &[(usize, Out)],
    mw: &mut Writer,
    cw: &mut Writer,
    release: u16,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let mentions = org.mentions;
    let rows: Vec<&Mention> = items.iter().map(|(i, _)| &mentions.rows[*i]).collect();
    let outs: Vec<&Out> = items.iter().map(|(_, o)| o).collect();
    let orcids: Vec<String> = rows.iter().map(|m| mentions.orcid_text(m.orcid)).collect();
    let puts: Vec<Option<u64>> = rows
        .iter()
        .map(|m| (m.put_code != NO_PUT).then_some(m.put_code))
        .collect();
    let hosts: Vec<Option<u16>> = rows
        .iter()
        .map(|m| (m.host != NO_HOST).then_some(m.host))
        .collect();
    let ror_id = |r: u32| org.ror.ids[r as usize].as_str();
    let mut counts = Vec::with_capacity(outs.len());
    for o in &outs {
        if o.cands.len() > usize::from(u8::MAX) {
            bail!("a mention lists {} organisations", o.cands.len());
        }
        counts.push(o.cands.len() as u8);
    }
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
                .map(|m| (m.source != mention::NO_SOURCE).then(|| source_name(m.source))),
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
        opt_f32s("own_trust", outs.iter().map(|o| o.trust[0]).collect()),
        opt_f32s(
            "own_trust_internal",
            outs.iter().map(|o| o.trust[1]).collect(),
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
        u8s("n_candidates", counts),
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
    if total == 0 {
        return Ok(());
    }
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
    Ok(())
}

pub fn form_city_keys(ms: &Mentions) -> (Vec<u32>, usize) {
    let mut map: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    let keys = ms
        .rows
        .iter()
        .map(|m| {
            if m.city == 0 {
                return NO_KEY;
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
    oa::load(dir, rows, &|_m: &Mention| true, release, &map)
}

fn oa_check(org: &Org, models: &[&Model; 2], aggs: &[&[Agg]; 2], pool: &[bool]) -> Value {
    let rows = &org.mentions.rows;
    let cand: Vec<(u64, u32)> = rows
        .par_iter()
        .enumerate()
        .filter(|(k, _)| org.oa.active[*k] > 0 && pool[*k])
        .map(|(k, m)| (key_hash(m, SALT_CHECK), k as u32))
        .collect();
    let picked = select(cand, CHECK);
    let empty = Oa::empty(rows.len());
    let hidden = Org { oa: &empty, ..*org };
    let (same, full_changed, labelled) = picked
        .par_iter()
        .map(|&i| {
            let a = infer(org, models, aggs, i as usize);
            let b = infer(&hidden, models, aggs, i as usize);
            (
                usize::from(internal_part(&a) == internal_part(&b)),
                usize::from(a.cands != b.cands || a.p_none != b.p_none),
                usize::from(!org.mentions.label(&rows[i as usize]).is_empty()),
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
    let mentions = mention::load(&o.snapshot, &ror, &names, |s| log.line(s))?;
    drop(names);
    let selected: Vec<bool> = match &o.keys {
        Some(p) => mention::selection(p, &mentions)?,
        None => vec![true; mentions.rows.len()],
    };
    let chosen = selected.iter().filter(|&&x| x).count();
    log.line(&format!(
        "mentions: {}, strings {}, forms {}, own ids {}, inferred {chosen}",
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
    let text = Neighbours::load(&o.neighbours, &ror)?;
    let (city_key, city_keys) = form_city_keys(&mentions);
    let oa = org_oa(&o.evidence, &mentions.rows, &ror, o.release)?;
    log.line(&format!(
        "gazetteer {} places, text neighbours {} org ids {} entries, form and city keys {city_keys}, openalex {} entries",
        gaz.ids.len(),
        text.orgs(),
        text.entries.len(),
        oa.entries.len()
    ));
    lap("load_evidence", &mut t);
    let org = Org {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        city_key: &city_key,
        city_keys,
        oa: &oa,
        text: &text,
    };
    let rows = &mentions.rows;
    let meta = fit::own_meta(&mentions);
    let u = fit::units(&org);
    log.line(&format!(
        "labelled mentions {}, units {}; training pool {} sample {}; trust pool {} capped {}; calibration pool {} sample {}; held out {}; strata samples {:?}",
        u.labelled_mentions,
        u.units,
        u.train_pool,
        u.train.len(),
        u.rho_pool,
        u.pool.len(),
        u.calib_pool,
        u.calib.len(),
        u.held.len(),
        u.strata.iter().map(|s| s.len()).collect::<Vec<_>>()
    ));
    lap("units", &mut t);
    let say = |s: &str| log.line(s);
    let mut fitted: Vec<Fitted> = Vec::new();
    for v in 0..2 {
        fitted.push(fit::fit(&org, v, &u, &meta, fit::EPOCHS, &say)?);
        lap(if v == 0 { "fit_full" } else { "fit_internal" }, &mut t);
    }
    let models = [&fitted[0].model, &fitted[1].model];
    let aggs: [&[Agg]; 2] = [&fitted[0].aggs, &fitted[1].aggs];
    let picked = |i: usize| rows[i].source == 0 && org.label(i).len() == 1;
    let evals: Vec<fit::Eval> = (0..2)
        .map(|v| fit::evaluate(&org, v, models[v], aggs[v], &u.held, &picked))
        .collect();
    log.line(&format!(
        "held out ROR-picked: full acc {:.5} ll {:.5} ece {:.5}; internal acc {:.5} ll {:.5} ece {:.5}; lenient full acc {:.5} ll {:.5}",
        evals[0].picked.all.accuracy(),
        evals[0].picked.all.mean_log_loss(),
        evals[0].picked.all.ece(),
        evals[1].picked.all.accuracy(),
        evals[1].picked.all.mean_log_loss(),
        evals[1].picked.all.ece(),
        evals[0].lenient.all.accuracy(),
        evals[0].lenient.all.mean_log_loss(),
    ));
    lap("evaluate", &mut t);
    let mut mw = Writer::new(&o.out.join("org_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("org_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut coverage_internal = Coverage::default();
    let mut candidates = 0u64;
    let mut written = 0u64;
    let mut deviation = 0.0f64;
    for start in (0..rows.len()).step_by(WRITE) {
        let end = (start + WRITE).min(rows.len());
        let items: Vec<(usize, Out)> = (start..end)
            .into_par_iter()
            .filter(|&i| selected[i])
            .map(|i| (i, infer(&org, &models, &aggs, i)))
            .collect();
        for (i, out) in &items {
            let m = &rows[*i];
            let l = !mentions.label(m).is_empty();
            coverage.add(m, l, out.top.map_or(0.0, |x| x.1), out.p_none[0]);
            let top_int = out.cands.iter().map(|c| c.p[1]).fold(0.0f32, f32::max);
            coverage_internal.add(m, l, top_int, out.p_none[1]);
            candidates += out.cands.len() as u64;
            deviation = deviation.max(out.deviation);
        }
        written += items.len() as u64;
        write_chunk(&org, &items, &mut mw, &mut cw, o.release)?;
        log.line(&format!("wrote mentions up to {end}"));
    }
    let mention_rows = mw.finish()?;
    let candidate_rows = cw.finish()?;
    lap("infer_write", &mut t);
    let c3 = oa_check(&org, &models, &aggs, &selected);
    log.line(&format!("openalex check: {c3}"));
    lap("checks", &mut t);
    let strata_all: Vec<u32> = u.strata.iter().flatten().copied().collect();
    let c2 = exclusion_counts(
        rows,
        &[
            ("training_sample", u.train.as_slice()),
            ("trust_pool", u.pool.as_slice()),
            ("strata_samples", strata_all.as_slice()),
        ],
    );
    let agg_excluded: Vec<u64> = fitted
        .iter()
        .flat_map(|f| f.aggs.iter().map(|a| a.excluded_contributors))
        .collect();
    let names_of = |o: u32| -> Vec<String> {
        mentions.owns[o as usize]
            .targets
            .iter()
            .map(|&t| ror.ids[t as usize].clone())
            .collect()
    };
    let view_json = |f: &Fitted, e: &fit::Eval| -> Value {
        let mut r = f.report.clone();
        r["rho"] = fit::rho_json(&mentions, &f.model.trust, &meta, &names_of);
        r["held_out"] = fit::eval_json(e);
        r
    };
    write_json(
        &o.out.join("org_model.json"),
        &json!({
            "release": o.release_name,
            "open_end_year": o.release,
            "inputs": {
                "snapshot": o.snapshot, "ror": o.ror, "geonames": o.geonames,
                "evidence": o.evidence, "text_names": o.names, "text_neighbours": o.neighbours,
                "keys": o.keys,
            },
            "scheme": {
                "options": format!("each retrieval channel lists at most {LIST} records in its own order: exact ROR names by kind then record, the stored bge-m3 neighbours (16 in the stated country and 4 worldwide), the form and the form-and-city aggregates by share, and in the full model the OpenAlex institutions of the person in the mention's window by share; the union is scored together with none and other; own ids are never options"),
                "scorer": format!("one set network per model: every row (candidates, none, other) passes the same encoder of two relu layers of {}, mean and max pooling over all rows give the context, one head scores each row from its encoding and the context, a listwise softmax over all rows", crate::mlp::HIDDEN),
                "aggregates": "form and form-and-city aggregates are the mean first-order posterior of other persons (labelled and unlabelled, each person weighing 1 per key); a reader drops its own fold and, when labelled, every holder of its own id; masses below 2^-8 in a first-order posterior merge into other",
                "labels": "an own id is a noisy label T (its crosswalked records split evenly); training targets are T's listed records, T's unlisted share going to other, weighted by the learned per-mention trust w",
                "trust": "w = rho_k f1(c) / (rho_k f1(c) + (1 - rho_k) f0_s(c)) with c = (bin of the id-blind mass on T's listed records, bin of the largest other option, other and none included); f0_s = alpha_s f_unrelated + (1 - alpha_s) f_near, f_unrelated the distribution of c for the label of another unit of the pool in hashed order, f_near for one listed non-label record of the same mention chosen by hash; the shared 16 x 16 table f1, alpha_s per scheme and rho_k shrunk towards its scheme mean with weight 4 are fitted by one EM on at most 256 units per id",
                "posterior": "p = w delta_T + (1 - w) p_theta, p_masked = p_theta; unlabelled mentions have w = 0",
                "rounds": format!("{} rounds of {} epochs; round 0 starts from the listed share of T and empty aggregates; rounds 1 to 3 read aggregates of the previous round's first-order posteriors; 1/8 of units are knocked out (T leaves every channel, its aggregate mass moves to none, target none), 1/2 read empty aggregates", fit::ROUNDS, fit::EPOCHS),
                "shift": "a none logit shift per table-section group (10 layers), fitted by EM on at most 2^16 mentions each, labelled and unlabelled alike; the shift sets the none prior of p_theta, which is the whole posterior of an unlabelled mention and the label-wrong branch of a labelled one, so each mention enters the M-step with weight 1 - w (1 when unlabelled) and the fixed point is the none rate among mentions whose label is wrong or absent; applied to every mention of the group including p_masked",
                "temperature": "one temperature per model minimising the training objective on calibration persons",
                "listing": format!("each model lists its {LIST} most probable records and T's records; org_candidates holds the union; p_other is 1 minus the listed mass and p_none"),
                "folds": "4 folds by splitmix64(orcid) & 3; every reader drops its own fold",
                "holdout": "persons with (splitmix64(orcid) >> 8) & 15 == 0 are held out, == 1 calibrate; both stay out of every fit, aggregate, trust pool and shift sample",
                "seed": fit::SEED,
            },
            "sizes": {
                "mentions": mention_rows,
                "inferred": written,
                "candidates": candidate_rows,
                "labelled_mentions": u.labelled_mentions,
                "units": u.units,
                "training_pool": u.train_pool,
                "training_sample": u.train.len(),
                "trust_pool": u.rho_pool,
                "trust_pool_capped": u.pool.len(),
                "calibration_pool": u.calib_pool,
                "calibration_sample": u.calib.len(),
                "held_out": u.held.len(),
                "mean_candidates": candidates as f64 / written.max(1) as f64,
            },
            "full": view_json(&fitted[0], &evals[0]),
            "internal": view_json(&fitted[1], &evals[1]),
            "metrics": {
                "coverage_full": coverage.json(),
                "coverage_internal": coverage_internal.json(),
            },
            "checks": {
                "c1_max_abs_sum_minus_one": deviation,
                "c2_excluded_persons": c2,
                "c2_aggregate_excluded_contributors": agg_excluded,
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
    use crate::agg::{NONE, Posts};
    use crate::fit::{Units, units};
    use crate::geo::Strings;
    use crate::mention::excluded;
    use crate::ror::{NameHit, Own};

    fn cc(s: &str) -> u16 {
        country(s)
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

    struct Toy {
        ror: Ror,
        ms: Mentions,
        wrong: u32,
        right: u32,
        multi: u32,
    }

    fn toy() -> Toy {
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
        r.crosswalk.insert((1, "200".into()), vec![0, 2]);
        let mut owns = vec![Own::default()];
        let mut ror_own = Vec::new();
        let mut rg_own = Vec::new();
        for k in 0..records {
            ror_own.push(owns.len() as u32);
            owns.push(r.resolve("ROR", &format!("{k:03}")));
            rg_own.push(owns.len() as u32);
            owns.push(r.resolve("RINGGOLD", &format!("{}", 100 + k)));
        }
        let multi = owns.len() as u32;
        owns.push(r.resolve("RINGGOLD", "200"));
        let wrong = rg_own[1];
        let delta = forms.len() as u32 - 1;
        let mut plan: Vec<(u32, u32, u8)> = Vec::new();
        plan.extend([(0, ror_own[0], 0); 2]);
        plan.extend([(0, wrong, 1); 6]);
        plan.push((0, 0, mention::NO_SOURCE));
        for (f, &k) in named.iter().enumerate().skip(1) {
            plan.extend([(f as u32, ror_own[k], 0); 2]);
            plan.extend([(f as u32, rg_own[k], 1); 2]);
        }
        plan.extend([(delta, ror_own[8], 0); 4]);
        plan.extend([(delta, rg_own[8], 1); 4]);
        plan.push((1, multi, 1));
        let mut rows = Vec::new();
        let mut next = 0u64;
        for k in 0..8 * plan.len() {
            next = kept(next + 1);
            let (form, own, source) = plan[k % plan.len()];
            let mut m = mention(next, k as u64, forms[form as usize].0, form, own, source);
            m.org = form;
            rows.push(m);
        }
        let held = (0..).find(|&k| holdout(k)).unwrap_or(0);
        rows.push(mention(held, 1 << 20, forms[0].0, 0, ror_own[0], 0));
        let calib: Vec<u64> = (0..).filter(|&k| calibration(k)).take(8).collect();
        for (j, &c) in calib.iter().enumerate() {
            let f = (j % 7) as u32;
            let k = named[f as usize];
            rows.push(mention(
                c,
                (1 << 21) + j as u64,
                forms[f as usize].0,
                f,
                ror_own[k],
                0,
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
        Toy {
            ror: r,
            ms,
            wrong,
            right: rg_own[8],
            multi,
        }
    }

    fn openalex(ms: &Mentions) -> Oa {
        let mut oa = Oa::empty(ms.rows.len());
        let mut entries = Vec::new();
        for (i, m) in ms.rows.iter().enumerate() {
            let t = ms.label(m);
            if i % 4 == 0 && !t.is_empty() {
                entries.push((t[0], 0.75f32));
                oa.active[i] = 2;
            }
            oa.offsets[i + 1] = entries.len() as u64;
        }
        oa.entries = entries;
        oa
    }

    struct Parts {
        keys: Vec<u32>,
        count: usize,
        text: Neighbours,
        gaz: Gazetteer,
    }

    fn parts(ms: &Mentions) -> Parts {
        let (keys, count) = form_city_keys(ms);
        let delta = ms.forms.len() as u32 - 1;
        let mut start = vec![0u64; delta as usize + 1];
        start.push(1);
        Parts {
            keys,
            count,
            text: Neighbours {
                start,
                entries: vec![(cc("US"), 8, 0.875)],
            },
            gaz: Gazetteer::default(),
        }
    }

    fn org<'a>(t: &'a Toy, p: &'a Parts, oa: &'a Oa) -> Org<'a> {
        Org {
            mentions: &t.ms,
            ror: &t.ror,
            gaz: &p.gaz,
            city_key: &p.keys,
            city_keys: p.count,
            oa,
            text: &p.text,
        }
    }

    fn fit_both(o: &Org, u: &Units, epochs: usize) -> Vec<Fitted> {
        let meta = fit::own_meta(o.mentions);
        (0..2)
            .map(|v| fit::fit(o, v, u, &meta, epochs, &|_: &str| ()).unwrap())
            .collect()
    }

    fn outs(o: &Org, f: &[Fitted]) -> Vec<Out> {
        let models = [&f[0].model, &f[1].model];
        let aggs: [&[Agg]; 2] = [&f[0].aggs, &f[1].aggs];
        (0..o.mentions.rows.len())
            .map(|i| infer(o, &models, &aggs, i))
            .collect()
    }

    #[test]
    fn probabilities_and_masked_probabilities_sum_to_one_for_every_kind_of_label() {
        let t = toy();
        let p = parts(&t.ms);
        let oa = openalex(&t.ms);
        let o = org(&t, &p, &oa);
        let u = units(&o);
        let f = fit_both(&o, &u, 4);
        let all = outs(&o, &f);
        let mut kinds = [0usize; 3];
        for (i, out) in all.iter().enumerate() {
            assert!(out.deviation < 1e-9, "{i} {}", out.deviation);
            let m = &t.ms.rows[i];
            kinds[usize::from(m.own == t.multi) + usize::from(m.own == 0) * 2] += 1;
            for v in 0..2 {
                let listed: f64 = out.cands.iter().map(|c| f64::from(c.p[v])).sum();
                let total = listed + f64::from(out.p_none[v]) + f64::from(out.p_other[v]);
                assert!((total - 1.0).abs() < 1e-5, "{i} {v} {total}");
                if let (Some(a), Some(b)) = (out.pm_none[v], out.pm_other[v]) {
                    let listed: f64 = out
                        .cands
                        .iter()
                        .map(|c| f64::from(c.pm[v].unwrap_or(0.0)))
                        .sum();
                    assert!((listed + f64::from(a) + f64::from(b) - 1.0).abs() < 1e-5);
                }
                for &r in t.ms.label(m) {
                    assert!(out.cands.iter().any(|c| c.ror == r && c.sel[v]));
                }
                assert!(
                    out.cands.iter().filter(|c| c.sel[v]).count() <= LIST + t.ms.label(m).len()
                );
            }
        }
        assert!(kinds.iter().all(|&k| k > 0), "{kinds:?}");
    }

    #[test]
    fn a_systematically_wrong_identifier_on_most_persons_of_a_form_loses_trust_and_the_evidence_wins()
     {
        let t = toy();
        let p = parts(&t.ms);
        let oa = Oa::empty(t.ms.rows.len());
        let o = org(&t, &p, &oa);
        let u = units(&o);
        let f = fit_both(&o, &u, 128);
        let rho = &f[1].model.trust.rho;
        assert!(rho[t.wrong as usize] < 0.5, "{rho:?}");
        assert!(rho[t.right as usize] > 0.5, "{rho:?}");
        for k in [2usize, 3, 4, 5, 6, 7] {
            assert!(rho[2 * k + 2] > 0.5, "{k} {rho:?}");
        }
        let all = outs(&o, &f);
        let first = |own: u32| {
            (0..t.ms.rows.len())
                .find(|&i| t.ms.rows[i].own == own)
                .unwrap()
        };
        let p_of = |out: &Out, r: u32, v: usize| {
            out.cands
                .iter()
                .find(|c| c.ror == r)
                .map_or(0.0, |c| c.p[v])
        };
        let w = &all[first(t.wrong)];
        for v in 0..2 {
            assert!(p_of(w, 0, v) > p_of(w, 1, v), "{v} {w:?}");
            assert!(p_of(w, 1, v) < 0.5, "{v} {w:?}");
        }
        assert_eq!(w.top.map(|x| x.0), Some(0), "{w:?}");
        assert!(w.trust[1].unwrap_or(1.0) < 0.5, "{w:?}");
        let r = &all[first(t.right)];
        assert_eq!(r.top.map(|x| x.0), Some(8), "{r:?}");
        assert!(
            p_of(r, 8, 1) > r.p_none[1] && p_of(r, 8, 1) > r.p_other[1],
            "{r:?}"
        );
    }

    #[test]
    fn internal_outputs_stay_bit_for_bit_when_openalex_changes_or_threads_change() {
        let t = toy();
        let p = parts(&t.ms);
        let with = openalex(&t.ms);
        let without = Oa::empty(t.ms.rows.len());
        let run = |oa: &Oa, threads: usize| -> (Vec<Vec<u64>>, Vec<f32>, Vec<Vec<u64>>) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let o = org(&t, &p, oa);
                let u = units(&o);
                let f = fit_both(&o, &u, 4);
                let all = outs(&o, &f);
                (
                    all.iter().map(internal_part).collect(),
                    f[1].model.net.params.clone(),
                    all.iter()
                        .map(|x| {
                            x.cands
                                .iter()
                                .map(|c| u64::from(c.p[0].to_bits()))
                                .collect()
                        })
                        .collect(),
                )
            })
        };
        let a = run(&with, 4);
        let b = run(&without, 4);
        let c = run(&with, 1);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.0, c.0);
        assert_eq!(a.1, c.1);
        assert_eq!(a.2, c.2);
        assert_ne!(a.2, b.2);
    }

    #[test]
    fn a_knockout_removes_the_label_from_every_channel_and_moves_its_aggregate_mass_to_none() {
        let t = toy();
        let p = parts(&t.ms);
        let oa = openalex(&t.ms);
        let o = org(&t, &p, &oa);
        let lists: Vec<Vec<(u32, f32)>> =
            t.ms.rows
                .iter()
                .map(|m| match t.ms.label(m) {
                    [r] => vec![(*r, 0.75), (NONE, 0.25)],
                    _ => vec![(NONE, 1.0)],
                })
                .collect();
        let posts = Posts::collect(lists.len(), 8, &|i, _: &mut ()| lists[i].clone()).unwrap();
        let aggs = fit::aggregates(&o, &posts);
        let i = (0..t.ms.rows.len())
            .find(|&i| {
                t.ms.rows[i].source == 0 && t.ms.label(&t.ms.rows[i]) == [2] && oa.active[i] > 0
            })
            .unwrap();
        let (b, d) = o.detail(i, 0, Inputs::plain(&aggs));
        assert!(b.opts.contains(&2));
        assert!(!d.hits.is_empty() && !d.oa.is_empty());
        let (k, dk) = o.detail(
            i,
            0,
            Inputs {
                aggs: &aggs,
                knock: &[2],
                lenient: false,
            },
        );
        assert!(!k.opts.contains(&2));
        assert!(dk.hits.is_empty() && dk.oa.is_empty());
        assert_eq!(dk.form.n, d.form.n);
        let share = aggs[0].share(&d.form, 2);
        assert!(share > 0.0);
        assert!((dk.form.none - d.form.none - share).abs() < 1e-12);
        let held = t.ms.rows.len() - 9;
        assert!(holdout(t.ms.rows[held].orcid));
        let n_all: f64 = aggs[0].read(0, 4, 0, &[]).n;
        let persons: std::collections::HashSet<u64> =
            t.ms.rows
                .iter()
                .filter(|m| m.form == 0 && !excluded(m.orcid))
                .map(|m| m.orcid)
                .collect();
        assert!((n_all - persons.len() as f64).abs() < 1e-6);
        assert!(aggs.iter().all(|a| a.excluded_contributors == 0));
    }
}
