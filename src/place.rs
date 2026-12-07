use crate::agg::{Agg, NO_KEY, NONE, OTHER, Reading, floor_into_other};
use crate::align::{Coverage, FLOOR};
use crate::fit::{
    self, Built, CHECK, Fitted, Inputs, Model, Pass, SALT_CHECK, exclusion_counts, listing, mixed,
    select, source_name, statistic, stratum, theta,
};
use crate::geo::{COLLOQUIAL, Gazetteer, HISTORIC, MAIN, PREFERRED, SHORT};
use crate::io::{Log, write_json};
use crate::mention::{
    self, GROUPS, Mention, Mentions, NO_HOST, NO_PUT, NO_SECTION, SECTIONS, TABLES, calibration,
    fold, holdout, key_hash,
};
use crate::mlp::Work;
use crate::oa::{self, Oa};
use crate::ror::{Ror, country_text};
use crate::table::{
    Writer, f32s, flags, opt_f32s, opt_strs, opt_u16s, opt_u32s, opt_u64s, scan, strs, text_at,
    texts, u8s, u32s, values,
};
use crate::trust;
use anyhow::{Result, bail};
use arrow_array::Array;
use arrow_array::types::{Float32Type, UInt8Type, UInt16Type, UInt64Type};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

const LIST: usize = 16;
const CHUNK: usize = 1 << 20;

const ROLE_CAND: u8 = 0;
const ROLE_NONE: u8 = 1;
const ROLE_OTHER: u8 = 2;

pub const E_NAMES: u16 = 1;
pub const E_ORG: u16 = 2;
pub const E_PRIOR: u16 = 4;
pub const E_OA: u16 = 8;
pub const E_TRUNCATED: u16 = 16;
pub const E_REGION: u16 = 32;
pub const E_OWN: u16 = 64;

pub struct Options {
    pub snapshot: PathBuf,
    pub ror: PathBuf,
    pub geonames: PathBuf,
    pub evidence: PathBuf,
    pub institutions: PathBuf,
    pub org: PathBuf,
    pub out: PathBuf,
    pub keys: Option<PathBuf>,
    pub release: u16,
    pub release_name: String,
    pub residuals: Vec<String>,
    pub log: PathBuf,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrgEntry {
    pub ror: u32,
    pub p: [f32; 2],
    pub pm: [f32; 2],
}

#[derive(Default)]
pub struct OrgPost {
    pub idx: Vec<u32>,
    pub start: Vec<u64>,
    pub entries: Vec<OrgEntry>,
}

impl OrgPost {
    pub fn of(&self, m: usize) -> &[OrgEntry] {
        match self.idx.binary_search(&(m as u32)) {
            Ok(k) => &self.entries[self.start[k] as usize..self.start[k + 1] as usize],
            Err(_) => &[],
        }
    }
}

pub struct OrgMeta {
    pub counts: Vec<u8>,
    pub outside: Vec<[f32; 4]>,
}

fn read_meta(dir: &Path, ms: &Mentions) -> Result<OrgMeta> {
    let mut meta = OrgMeta {
        counts: Vec::with_capacity(ms.rows.len()),
        outside: Vec::with_capacity(ms.rows.len()),
    };
    let mut bad = 0u64;
    scan(
        &dir.join("org_mentions.parquet"),
        &[
            "orcid",
            "put_code",
            "host_index",
            "n_candidates",
            "p_none",
            "p_other",
            "p_none_internal",
            "p_other_internal",
            "p_none_masked",
            "p_other_masked",
            "p_none_masked_internal",
            "p_other_masked_internal",
        ],
        |b| {
            let orcid = texts(b, "orcid")?;
            let put = values::<UInt64Type>(b, "put_code")?;
            let host = values::<UInt16Type>(b, "host_index")?;
            let n = values::<UInt8Type>(b, "n_candidates")?;
            let cols = [
                values::<Float32Type>(b, "p_none")?,
                values::<Float32Type>(b, "p_other")?,
                values::<Float32Type>(b, "p_none_internal")?,
                values::<Float32Type>(b, "p_other_internal")?,
                values::<Float32Type>(b, "p_none_masked")?,
                values::<Float32Type>(b, "p_other_masked")?,
                values::<Float32Type>(b, "p_none_masked_internal")?,
                values::<Float32Type>(b, "p_other_masked_internal")?,
            ];
            for r in 0..b.num_rows() {
                let k = meta.counts.len();
                let Some(m) = ms.rows.get(k) else {
                    bail!("org_mentions has more rows than the mentions");
                };
                let p = if put.is_valid(r) {
                    put.value(r)
                } else {
                    NO_PUT
                };
                let h = if host.is_valid(r) {
                    host.value(r)
                } else {
                    NO_HOST
                };
                if p != m.put_code || h != m.host || orcid.value(r) != ms.orcid_text(m.orcid) {
                    bad += 1;
                }
                meta.counts.push(n.value(r));
                let pick = |a: usize, masked: usize| -> f32 {
                    if cols[masked].is_valid(r) {
                        cols[masked].value(r)
                    } else {
                        cols[a].value(r)
                    }
                };
                meta.outside
                    .push([pick(0, 4), pick(1, 5), pick(2, 6), pick(3, 7)]);
            }
            Ok(())
        },
    )?;
    if meta.counts.len() != ms.rows.len() || bad > 0 {
        bail!(
            "org_mentions does not line up with the mentions ({} rows, {bad} mismatches); the place pass needs organisation outputs for every mention",
            meta.counts.len()
        );
    }
    Ok(meta)
}

fn stream(
    dir: &Path,
    counts: &[u8],
    ror: &Ror,
    mut each: impl FnMut(Range<usize>, &OrgPost) -> Result<()>,
) -> Result<()> {
    let n = counts.len();
    let need = |a: usize, b: usize| -> usize { counts[a..b].iter().map(|&c| usize::from(c)).sum() };
    let mut begin = 0;
    let mut end = CHUNK.min(n);
    let mut want = need(begin, end);
    let mut entries: Vec<OrgEntry> = Vec::new();
    let mut flush = |entries: &mut Vec<OrgEntry>,
                     begin: &mut usize,
                     end: &mut usize,
                     want: &mut usize|
     -> Result<()> {
        while *begin < n && entries.len() == *want {
            let mut post = OrgPost {
                idx: (*begin as u32..*end as u32).collect(),
                start: Vec::with_capacity(*end - *begin + 1),
                entries: std::mem::take(entries),
            };
            let mut acc = 0u64;
            post.start.push(0);
            for &c in &counts[*begin..*end] {
                acc += u64::from(c);
                post.start.push(acc);
            }
            each(*begin..*end, &post)?;
            *begin = *end;
            *end = (*begin + CHUNK).min(n);
            *want = need(*begin, *end);
        }
        Ok(())
    };
    flush(&mut entries, &mut begin, &mut end, &mut want)?;
    scan(
        &dir.join("org_candidates.parquet"),
        &["ror", "p", "p_internal", "p_masked", "p_masked_internal"],
        |b| {
            let id = texts(b, "ror")?;
            let p = values::<Float32Type>(b, "p")?;
            let pi = values::<Float32Type>(b, "p_internal")?;
            let pm = values::<Float32Type>(b, "p_masked")?;
            let pmi = values::<Float32Type>(b, "p_masked_internal")?;
            let batch: Vec<OrgEntry> = (0..b.num_rows())
                .into_par_iter()
                .map(|r| {
                    let full = [p.value(r), pi.value(r)];
                    let masked = [
                        if pm.is_valid(r) { pm.value(r) } else { full[0] },
                        if pmi.is_valid(r) {
                            pmi.value(r)
                        } else {
                            full[1]
                        },
                    ];
                    OrgEntry {
                        ror: ror.index(id.value(r)).unwrap_or(u32::MAX),
                        p: full,
                        pm: masked,
                    }
                })
                .collect();
            for e in batch {
                if begin >= n {
                    bail!("org_candidates has more rows than org_mentions announces");
                }
                entries.push(e);
                flush(&mut entries, &mut begin, &mut end, &mut want)?;
            }
            Ok(())
        },
    )?;
    flush(&mut entries, &mut begin, &mut end, &mut want)?;
    if begin < n {
        bail!("org_candidates ended before every mention was covered");
    }
    Ok(())
}

pub fn places_of(ror: &Ror, gaz: &Gazetteer, r: u32) -> Vec<u32> {
    if r == u32::MAX {
        return Vec::new();
    }
    let mut out: Vec<u32> = ror.locations[r as usize]
        .iter()
        .filter_map(|&g| gaz.index(g).map(|p| p as u32))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

pub fn spread(
    ror: &Ror,
    gaz: &Gazetteer,
    entries: &[OrgEntry],
    mass: &dyn Fn(&OrgEntry) -> f32,
) -> (Vec<(u32, f64)>, f64) {
    let mut rows: Vec<&OrgEntry> = entries.iter().filter(|e| mass(e) > 0.0).collect();
    rows.sort_by_key(|e| e.ror);
    let mut acc: Vec<(u32, f64)> = Vec::new();
    let mut placeless = 0.0f64;
    for e in rows {
        let x = f64::from(mass(e));
        let places = places_of(ror, gaz, e.ror);
        if places.is_empty() {
            placeless += x;
            continue;
        }
        let share = x / places.len() as f64;
        for p in places {
            match acc.iter_mut().find(|a| a.0 == p) {
                Some(a) => a.1 += share,
                None => acc.push((p, share)),
            }
        }
    }
    acc.sort_by_key(|a| a.0);
    (acc, placeless)
}

pub fn blind_list(
    ror: &Ror,
    gaz: &Gazetteer,
    entries: &[OrgEntry],
    v: usize,
    outside: [f32; 4],
) -> Vec<(u32, f32)> {
    let (mut acc, placeless) = spread(ror, gaz, entries, &|e| e.pm[v]);
    let none = f64::from(outside[2 * v]);
    let other = f64::from(outside[2 * v + 1]) + placeless;
    if none > 0.0 {
        acc.push((NONE, none));
    }
    if other > 0.0 {
        acc.push((OTHER, other));
    }
    floor_into_other(&mut acc);
    acc.into_iter().map(|(p, x)| (p, x as f32)).collect()
}

#[derive(Default)]
pub struct Blind {
    pub base: usize,
    pub start: [Vec<u32>; 2],
    pub entries: [Vec<(u32, f32)>; 2],
}

impl Blind {
    pub fn of(&self, i: usize, v: usize) -> &[(u32, f32)] {
        let s = &self.start[v];
        if i < self.base || i + 1 - self.base >= s.len() {
            return &[];
        }
        let k = i - self.base;
        &self.entries[v][s[k] as usize..s[k + 1] as usize]
    }

    fn push(&mut self, v: usize, list: Vec<(u32, f32)>) -> Result<()> {
        if self.start[v].is_empty() {
            self.start[v].push(0);
        }
        self.entries[v].extend(list);
        if self.entries[v].len() >= u32::MAX as usize {
            bail!("organisation place masses exceed a u32 offset");
        }
        self.start[v].push(self.entries[v].len() as u32);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Row {
    pub place: u32,
    pub s: f32,
    pub org: f32,
    pub oa: f32,
    pub pop: f32,
    pub flags: u8,
    pub named: bool,
    pub class_a: bool,
    pub region: bool,
    pub role: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Head {
    pub n: f32,
    pub names: u16,
    pub oa: bool,
    pub region: bool,
    pub group: u8,
    pub rows: u16,
}

pub struct Place<'a> {
    pub mentions: &'a Mentions,
    pub ror: &'a Ror,
    pub gaz: &'a Gazetteer,
    pub city_key: &'a [u32],
    pub city_keys: usize,
    pub oa: &'a Oa,
    pub blind: &'a Blind,
}

pub struct Detail {
    pub names: Vec<(u32, u8)>,
    pub oa: Vec<(u32, f32)>,
    pub city: Reading,
    pub org: bool,
}

pub fn input_names(v: usize) -> Vec<String> {
    let mut n: Vec<String> = [
        "name_main",
        "name_preferred",
        "name_historic",
        "name_colloquial",
        "name_short",
        "named",
        "log_1p_name_candidates",
        "feature_class_a",
        "log_1p_population",
        "city_share",
        "log_smoothed_city_share",
        "log_1p_city_n",
        "org_id_blind_mass",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if v == 0 {
        n.extend(
            ["oa_share", "log_oa_share", "oa_present"]
                .iter()
                .map(|s| s.to_string()),
        );
    }
    n.extend(
        [
            "region_matches_admin1",
            "region_stated",
            "row_candidate",
            "row_none",
            "row_other",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    n.extend((0..GROUPS).map(Mention::group_name));
    n.push("log_1p_rows".into());
    n
}

fn ln1(x: f32) -> f32 {
    (1.0 + x).ln()
}

impl Place<'_> {
    pub fn detail(&self, i: usize, v: usize, inputs: Inputs) -> (Built<Head, Row>, Detail) {
        let m = &self.mentions.rows[i];
        let knock = inputs.knock;
        let gaz = self.gaz;
        let mut names: Vec<(u32, u8)> = if m.country != 0 && m.city != 0 {
            gaz.candidates(m.city, m.country)
                .iter()
                .copied()
                .filter(|x| !knock.contains(&x.0))
                .collect()
        } else {
            Vec::new()
        };
        names.sort_by(|a, b| {
            gaz.population[b.0 as usize]
                .cmp(&gaz.population[a.0 as usize])
                .then(a.0.cmp(&b.0))
        });
        let blind: Vec<(u32, f32)> = self
            .blind
            .of(i, v)
            .iter()
            .copied()
            .filter(|x| !knock.contains(&x.0))
            .collect();
        let mut by_org: Vec<(u32, f32)> = blind
            .iter()
            .copied()
            .filter(|x| x.0 != NONE && x.0 != OTHER)
            .collect();
        by_org.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut oa: Vec<(u32, f32)> = Vec::new();
        if v == 0 {
            for &(g, s) in self.oa.of(i) {
                if let Some(p) = gaz.index(g) {
                    let p = p as u32;
                    if knock.contains(&p) {
                        continue;
                    }
                    match oa.iter_mut().find(|x| x.0 == p) {
                        Some(x) => x.1 += s,
                        None => oa.push((p, s)),
                    }
                }
            }
        }
        let mut by_oa = oa.clone();
        by_oa.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let label_empty = inputs.lenient || self.label(i).is_empty();
        let (f, mask) = if inputs.lenient {
            (4, 0)
        } else {
            (fold(m.orcid), if label_empty { 0 } else { m.own })
        };
        let city = if inputs.aggs.len() == 1 {
            inputs.aggs[0].read(self.city_key[i], f, mask, knock)
        } else {
            Reading::empty()
        };
        let mut opts: Vec<u32> = Vec::new();
        opts.extend(names.iter().take(LIST).map(|x| x.0));
        opts.extend(by_org.iter().take(LIST).map(|x| x.0));
        opts.extend(city.top.iter().map(|x| x.0));
        opts.extend(by_oa.iter().take(LIST).map(|x| x.0));
        opts.sort_unstable();
        opts.dedup();
        let truncated =
            names.len() > LIST || by_org.len() > LIST || by_oa.len() > LIST || city.truncated;
        let head = Head {
            n: city.n as f32,
            names: names.len().min(usize::from(u16::MAX)) as u16,
            oa: v == 0 && self.oa.active[i] > 0,
            region: m.region != 0,
            group: m.group() as u8,
            rows: (opts.len() + 2).min(usize::from(u16::MAX)) as u16,
        };
        let mass = |p: u32| -> f32 { blind.iter().find(|x| x.0 == p).map_or(0.0, |x| x.1) };
        let mut rows = Vec::with_capacity(opts.len() + 2);
        for &p in &opts {
            let k = p as usize;
            let mut row = Row {
                place: p,
                org: mass(p),
                pop: ln1(gaz.population[k].max(0) as f32),
                class_a: gaz.class[k] != 0,
                role: ROLE_CAND,
                ..Row::default()
            };
            if let Some(x) = names.iter().find(|x| x.0 == p) {
                row.flags = x.1;
                row.named = true;
            }
            if inputs.aggs.len() == 1 {
                row.s = inputs.aggs[0].share(&city, p) as f32;
            }
            if let Some(x) = oa.iter().find(|x| x.0 == p) {
                row.oa = x.1;
            }
            if m.region != 0 {
                row.region = gaz
                    .admin_names_of(gaz.admin1[k])
                    .binary_search(&m.region)
                    .is_ok();
            }
            rows.push(row);
        }
        rows.push(Row {
            place: u32::MAX,
            s: city.none as f32,
            org: mass(NONE),
            role: ROLE_NONE,
            ..Row::default()
        });
        rows.push(Row {
            place: u32::MAX,
            s: city.other as f32,
            org: mass(OTHER),
            role: ROLE_OTHER,
            ..Row::default()
        });
        let org = blind.iter().any(|x| x.0 != NONE && x.0 != OTHER);
        (
            Built {
                opts,
                head,
                rows,
                truncated,
            },
            Detail {
                names,
                oa,
                city,
                org,
            },
        )
    }
}

impl Pass for Place<'_> {
    type Head = Head;
    type Row = Row;

    fn mentions(&self) -> &Mentions {
        self.mentions
    }

    fn active(&self, i: usize) -> bool {
        self.mentions.rows[i].city != 0
    }

    fn label(&self, i: usize) -> Vec<(u32, f64)> {
        let m = &self.mentions.rows[i];
        let mut records: Vec<u32> = self.mentions.label(m).to_vec();
        records.sort_unstable();
        records.dedup();
        let with: Vec<Vec<u32>> = records
            .iter()
            .map(|&r| places_of(self.ror, self.gaz, r))
            .filter(|p| !p.is_empty())
            .collect();
        let mut out: Vec<(u32, f64)> = Vec::new();
        let per = 1.0 / with.len().max(1) as f64;
        for places in &with {
            let share = per / places.len() as f64;
            for &p in places {
                match out.iter_mut().find(|x| x.0 == p) {
                    Some(x) => x.1 += share,
                    None => out.push((p, share)),
                }
            }
        }
        out.sort_by_key(|x| x.0);
        out
    }

    fn keys(&self) -> usize {
        1
    }

    fn key(&self, _a: usize, i: usize) -> u32 {
        self.city_key[i]
    }

    fn key_count(&self, _a: usize) -> usize {
        self.city_keys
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
        if cand {
            for (k, bit) in [MAIN, PREFERRED, HISTORIC, COLLOQUIAL, SHORT]
                .iter()
                .enumerate()
            {
                if r.flags & bit != 0 {
                    out[k] = 1.0;
                }
            }
            out[5] = f32::from(u8::from(r.named));
            out[7] = f32::from(u8::from(r.class_a));
            out[8] = r.pop;
        }
        out[6] = ln1(f32::from(h.names));
        out[9] = r.s;
        out[10] = ((r.s * h.n + 1.0) / (h.n + 1.0)).ln();
        out[11] = ln1(h.n);
        out[12] = r.org;
        let mut c = 13;
        if v == 0 {
            if h.oa {
                if cand {
                    out[c] = r.oa;
                    out[c + 1] = (r.oa + FLOOR).ln();
                }
                out[c + 2] = 1.0;
            }
            c += 3;
        }
        if cand {
            out[c] = f32::from(u8::from(r.region));
        }
        out[c + 1] = f32::from(u8::from(h.region));
        c += 2;
        out[c + usize::from(r.role)] = 1.0;
        c += 3;
        out[c + usize::from(h.group)] = 1.0;
        c += GROUPS;
        out[c] = ln1(f32::from(h.rows));
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PCandOut {
    pub place: u32,
    pub p: [f32; 2],
    pub pm: [Option<f32>; 2],
    pub sel: [bool; 2],
    pub own: bool,
    pub flags: u8,
    pub named: bool,
    pub agree: [f32; 2],
    pub agree_m: [f32; 2],
    pub prior: f32,
    pub oa: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Out {
    pub cands: Vec<PCandOut>,
    pub p_none: [f32; 2],
    pub p_other: [f32; 2],
    pub pm_none: [Option<f32>; 2],
    pub pm_other: [Option<f32>; 2],
    pub rho: [Option<f32>; 2],
    pub trust: [Option<f32>; 2],
    pub top: Option<(u32, f32)>,
    pub flags: u16,
    pub eligible: bool,
    pub deviation: f64,
}

pub fn agreements(ror: &Ror, gaz: &Gazetteer, entries: &[OrgEntry]) -> [Vec<(u32, f64)>; 4] {
    [
        spread(ror, gaz, entries, &|e| e.p[0]).0,
        spread(ror, gaz, entries, &|e| e.p[1]).0,
        spread(ror, gaz, entries, &|e| e.pm[0]).0,
        spread(ror, gaz, entries, &|e| e.pm[1]).0,
    ]
}

pub fn infer(
    place: &Place,
    models: &[&Model; 2],
    aggs: &[&[Agg]; 2],
    agree: &[Vec<(u32, f64)>; 4],
    i: usize,
) -> Option<Out> {
    let m = &place.mentions.rows[i];
    if m.city == 0 {
        return None;
    }
    let label = place.label(i);
    let labelled = !label.is_empty();
    let s = stratum(m, labelled);
    let mut w = Work::default();
    let mut out = Out {
        eligible: labelled,
        ..Out::default()
    };
    let mut flags = 0u16;
    let mut full: Option<Detail> = None;
    for v in 0..2 {
        let model = models[v];
        let (b, d) = place.detail(i, v, Inputs::plain(aggs[v]));
        let pt = theta(place, v, model, &b, Some(s), &mut w);
        let tr = if labelled {
            let (e, o) = statistic(&b, &pt, &label);
            model.trust.w(m.own, trust::cell(e, o))
        } else {
            0.0
        };
        let (p, extra) = mixed(&b, &pt, &label, tr);
        let k = b.k();
        out.deviation = out
            .deviation
            .max(fit::deviation(&p, &extra))
            .max(fit::deviation(&pt, &[]));
        let mut sum = 0.0f64;
        let mut sum_m = 0.0f64;
        for &(pl, x, _) in &listing(&b, &p, &extra, &label) {
            let pm = b.opts.binary_search(&pl).map_or(0.0, |j| pt[j]);
            sum += x;
            sum_m += pm;
            let pos = match out.cands.iter().position(|c| c.place == pl) {
                Some(q) => q,
                None => {
                    out.cands.push(PCandOut {
                        place: pl,
                        ..PCandOut::default()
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
            out.trust[v] = Some(tr as f32);
        }
        if b.truncated {
            flags |= E_TRUNCATED;
        }
        if d.org {
            flags |= E_ORG;
        }
        if v == 0 {
            if !d.names.is_empty() {
                flags |= E_NAMES;
            }
            if d.city.n > 0.0 {
                flags |= E_PRIOR;
            }
            if b.head.oa {
                flags |= E_OA;
            }
            full = Some(d);
        }
    }
    let lookup = |list: &[(u32, f64)], p: u32| -> f32 {
        list.binary_search_by_key(&p, |x| x.0)
            .map_or(0.0, |k| list[k].1 as f32)
    };
    if let Some(d) = full {
        for c in out.cands.iter_mut() {
            c.own = label.iter().any(|x| x.0 == c.place);
            if let Some(x) = d.names.iter().find(|x| x.0 == c.place) {
                c.flags = x.1;
                c.named = true;
            }
            if aggs[0].len() == 1 {
                c.prior = aggs[0][0].share(&d.city, c.place) as f32;
            }
            if let Some(x) = d.oa.iter().find(|x| x.0 == c.place) {
                c.oa = x.1;
            }
            for v in 0..2 {
                c.agree[v] = lookup(&agree[v], c.place);
                c.agree_m[v] = lookup(&agree[2 + v], c.place);
                if labelled && !c.sel[v] {
                    c.pm[v] = Some(0.0);
                }
            }
            if m.region != 0 {
                let admin = place.gaz.admin1[c.place as usize];
                if place
                    .gaz
                    .admin_names_of(admin)
                    .binary_search(&m.region)
                    .is_ok()
                {
                    flags |= E_REGION;
                }
            }
        }
    }
    if labelled {
        flags |= E_OWN;
    }
    out.cands.sort_by(|a, x| {
        x.p[0]
            .total_cmp(&a.p[0])
            .then(x.p[1].total_cmp(&a.p[1]))
            .then(a.place.cmp(&x.place))
    });
    out.flags = flags;
    out.top = out
        .cands
        .first()
        .filter(|c| c.p[0] > 0.0)
        .map(|c| (place.gaz.ids[c.place as usize], c.p[0]));
    Some(out)
}

pub fn internal_part(o: &Out) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    let mut list: Vec<&PCandOut> = o.cands.iter().filter(|c| c.sel[1]).collect();
    list.sort_by_key(|c| c.place);
    for c in list {
        v.push(u64::from(c.place));
        v.push(u64::from(c.p[1].to_bits()));
        v.push(c.pm[1].map_or(u64::MAX, |x| u64::from(x.to_bits())));
        v.push(u64::from(c.agree[1].to_bits()));
        v.push(u64::from(c.agree_m[1].to_bits()));
    }
    for x in [o.p_none[1], o.p_other[1]] {
        v.push(u64::from(x.to_bits()));
    }
    for x in [o.pm_none[1], o.pm_other[1], o.rho[1], o.trust[1]] {
        v.push(x.map_or(u64::MAX, |y| u64::from(y.to_bits())));
    }
    v
}

fn write_chunk(
    place: &Place,
    items: &[(usize, Out)],
    mw: &mut Writer,
    cw: &mut Writer,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let ms = place.mentions;
    let rows: Vec<&Mention> = items.iter().map(|(i, _)| &ms.rows[*i]).collect();
    let outs: Vec<&Out> = items.iter().map(|(_, o)| o).collect();
    let orcids: Vec<String> = rows.iter().map(|m| ms.orcid_text(m.orcid)).collect();
    let puts: Vec<Option<u64>> = rows
        .iter()
        .map(|m| (m.put_code != NO_PUT).then_some(m.put_code))
        .collect();
    let hosts: Vec<Option<u16>> = rows
        .iter()
        .map(|m| (m.host != NO_HOST).then_some(m.host))
        .collect();
    let mut counts = Vec::with_capacity(outs.len());
    for o in &outs {
        if o.cands.len() > usize::from(u8::MAX) {
            bail!("a mention lists {} places", o.cands.len());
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
        strs("city_norm", rows.iter().map(|m| ms.strings.text(m.city))),
        strs(
            "region_norm",
            rows.iter().map(|m| ms.strings.text(m.region)),
        ),
        opt_strs("country", rows.iter().map(|m| country_text(m.country))),
        strs(
            "disambiguation_source",
            rows.iter().map(|m| source_name(m.source)),
        ),
        flags("eligible", outs.iter().map(|o| o.eligible).collect()),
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
        u8s("fold", rows.iter().map(|m| fold(m.orcid) as u8).collect()),
        flags("holdout", rows.iter().map(|m| holdout(m.orcid)).collect()),
        flags(
            "calibration",
            rows.iter().map(|m| calibration(m.orcid)).collect(),
        ),
        u8s("n_candidates", counts),
        opt_u32s(
            "top_geonameid",
            outs.iter().map(|o| o.top.map(|t| t.0)).collect(),
        ),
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
        crate::table::u16s("evidence", outs.iter().map(|o| o.flags).collect()),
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
    let mut geo = Vec::with_capacity(total);
    let mut p = Vec::with_capacity(total);
    let mut pi = Vec::with_capacity(total);
    let mut pm = Vec::with_capacity(total);
    let mut pmi = Vec::with_capacity(total);
    let mut own = Vec::with_capacity(total);
    let mut fl = Vec::with_capacity(total);
    let mut named = Vec::with_capacity(total);
    let mut agree = Vec::with_capacity(total);
    let mut agree_i = Vec::with_capacity(total);
    let mut agree_m = Vec::with_capacity(total);
    let mut agree_mi = Vec::with_capacity(total);
    let mut prior = Vec::with_capacity(total);
    let mut oa = Vec::with_capacity(total);
    for (k, o) in outs.iter().enumerate() {
        for (r, c) in o.cands.iter().enumerate() {
            c_orcid.push(orcids[k].as_str());
            c_put.push(puts[k]);
            c_host.push(hosts[k]);
            c_table.push(TABLES[rows[k].table as usize]);
            rank.push(r as u8 + 1);
            geo.push(place.gaz.ids[c.place as usize]);
            p.push(c.p[0]);
            pi.push(c.p[1]);
            pm.push(c.pm[0]);
            pmi.push(c.pm[1]);
            own.push(c.own);
            fl.push(c.flags);
            named.push(c.named);
            agree.push(c.agree[0]);
            agree_i.push(c.agree[1]);
            agree_m.push(c.agree_m[0]);
            agree_mi.push(c.agree_m[1]);
            prior.push(c.prior);
            oa.push(c.oa);
        }
    }
    cw.push(vec![
        strs("orcid", c_orcid),
        opt_u64s("put_code", c_put),
        opt_u16s("host_index", c_host),
        strs("table", c_table),
        u8s("rank", rank),
        u32s("geonameid", geo),
        f32s("p", p),
        f32s("p_internal", pi),
        opt_f32s("p_masked", pm),
        opt_f32s("p_masked_internal", pmi),
        flags("own", own),
        u8s("name_flags", fl),
        flags("named", named),
        f32s("org_agreement", agree),
        f32s("org_agreement_internal", agree_i),
        f32s("org_agreement_masked", agree_m),
        f32s("org_agreement_masked_internal", agree_mi),
        f32s("prior_share", prior),
        f32s("oa_share", oa),
    ])?;
    Ok(())
}

fn institution_cities(path: &Path) -> Result<HashMap<u64, u32>> {
    let mut out = HashMap::new();
    if !path.exists() {
        return Ok(out);
    }
    scan(path, &["id", "geonames_city_id"], |b| {
        let id = values::<UInt64Type>(b, "id")?;
        let city = texts(b, "geonames_city_id")?;
        for r in 0..b.num_rows() {
            if let Some(g) = text_at(city, r).and_then(|s| s.trim().parse::<u32>().ok()) {
                out.insert(id.value(r), g);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

pub fn city_keys(ms: &Mentions) -> (Vec<u32>, usize) {
    let mut map: HashMap<(u32, u16), u32> = HashMap::new();
    let keys = ms
        .rows
        .iter()
        .map(|m| {
            if m.city == 0 {
                return NO_KEY;
            }
            let next = map.len() as u32;
            *map.entry((m.city, m.country)).or_insert(next)
        })
        .collect();
    (keys, map.len())
}

pub fn run(o: &Options) -> Result<()> {
    let log = Log::open(&o.log)?;
    let clock = Instant::now();
    let mut timings: BTreeMap<String, f64> = BTreeMap::new();
    let mut t = Instant::now();
    let mut lap = |name: &str, t: &mut Instant| {
        timings.insert(name.to_owned(), t.elapsed().as_secs_f64());
        *t = Instant::now();
    };
    let ror = Ror::load(&o.ror)?;
    let mentions = mention::load(&o.snapshot, &ror, &HashMap::new(), |s| log.line(s))?;
    let selected: Vec<bool> = match &o.keys {
        Some(p) => mention::selection(p, &mentions)?,
        None => vec![true; mentions.rows.len()],
    };
    log.line(&format!(
        "mentions: {}, selected for inference {}",
        mentions.rows.len(),
        selected.iter().filter(|&&x| x).count()
    ));
    lap("load_mentions", &mut t);
    let meta = read_meta(&o.org, &mentions)?;
    let keep: HashSet<u32> = ror.locations.iter().flatten().copied().collect();
    let gaz = Gazetteer::load(&o.geonames, &mentions.strings, &|g| keep.contains(&g), true)?;
    let cities = institution_cities(&o.institutions)?;
    let map = |inst: u64, _r: Option<&str>| -> Vec<u32> {
        cities.get(&inst).map(|&g| vec![g]).unwrap_or_default()
    };
    let oa = oa::load(
        &o.evidence,
        &mentions.rows,
        &|m: &Mention| m.city != 0,
        o.release,
        &map,
    )?;
    drop(cities);
    let (city_key, city_count) = city_keys(&mentions);
    log.line(&format!(
        "gazetteer: {} places, {} name keys; openalex city entries {}; city keys {city_count}",
        gaz.ids.len(),
        gaz.by_string.len(),
        oa.entries.len()
    ));
    lap("load_evidence", &mut t);
    let rows = &mentions.rows;
    let own_meta = fit::own_meta(&mentions);
    let empty = Blind::default();
    let probe = Place {
        mentions: &mentions,
        ror: &ror,
        gaz: &gaz,
        city_key: &city_key,
        city_keys: city_count,
        oa: &oa,
        blind: &empty,
    };
    let u = fit::units(&probe);
    log.line(&format!(
        "labelled city mentions {}, units {}; training pool {} sample {}; trust pool {} capped {}; calibration pool {} sample {}; held out {}; strata samples {:?}",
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
    let mut evals: Vec<fit::Eval> = Vec::new();
    let mut eligible_eval: Vec<fit::Eval> = Vec::new();
    let mut org_rows = 0u64;
    for v in 0..2 {
        let mut blind = Blind::default();
        org_rows = 0;
        stream(&o.org, &meta.counts, &ror, |range, post| {
            org_rows += post.entries.len() as u64;
            let lists: Vec<Vec<(u32, f32)>> = range
                .clone()
                .into_par_iter()
                .map(|i| {
                    if rows[i].city == 0 {
                        Vec::new()
                    } else {
                        blind_list(&ror, &gaz, post.of(i), v, meta.outside[i])
                    }
                })
                .collect();
            for l in lists {
                blind.push(v, l)?;
            }
            Ok(())
        })?;
        log.line(&format!(
            "{} organisation place masses: {} entries from {org_rows} organisation rows",
            if v == 0 { "full" } else { "internal" },
            blind.entries[v].len()
        ));
        let place = Place {
            blind: &blind,
            ..probe
        };
        let f = fit::fit(&place, v, &u, &own_meta, fit::EPOCHS, &say)?;
        let picked = |i: usize| rows[i].source == 0 && mentions.label(&rows[i]).len() == 1;
        evals.push(fit::evaluate(
            &place, v, &f.model, &f.aggs, &u.held, &picked,
        ));
        let old_eligible = |i: usize| {
            let m = &rows[i];
            let label = mentions.label(m);
            if label.len() != 1 {
                return false;
            }
            match ror.locations[label[0] as usize].as_slice() {
                [g] => gaz.names_of(*g).binary_search(&m.city).is_ok(),
                _ => false,
            }
        };
        eligible_eval.push(fit::evaluate(
            &place,
            v,
            &f.model,
            &f.aggs,
            &u.held
                .iter()
                .copied()
                .filter(|&i| old_eligible(i as usize))
                .collect::<Vec<u32>>(),
            &|_| true,
        ));
        fitted.push(f);
        drop(blind);
        lap(if v == 0 { "fit_full" } else { "fit_internal" }, &mut t);
    }
    log.line(&format!(
        "held out ROR-picked: full acc {:.5} ll {:.5} ece {:.5}; internal acc {:.5} ll {:.5} ece {:.5}",
        evals[0].picked.all.accuracy(),
        evals[0].picked.all.mean_log_loss(),
        evals[0].picked.all.ece(),
        evals[1].picked.all.accuracy(),
        evals[1].picked.all.mean_log_loss(),
        evals[1].picked.all.ece(),
    ));
    let models = [&fitted[0].model, &fitted[1].model];
    let aggs: [&[Agg]; 2] = [&fitted[0].aggs, &fitted[1].aggs];
    let check: Vec<u32> = {
        let pool: Vec<(u64, u32)> = rows
            .par_iter()
            .enumerate()
            .filter(|(k, m)| m.city != 0 && oa.active[*k] > 0 && selected[*k])
            .map(|(k, m)| (key_hash(m, SALT_CHECK), k as u32))
            .collect();
        select(pool, CHECK)
    };
    let empty_oa = Oa::empty(rows.len());
    let mut mw = Writer::new(&o.out.join("place_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("place_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut coverage_internal = Coverage::default();
    let mut deviation = 0.0f64;
    let mut same = 0usize;
    let mut full_changed = 0usize;
    let mut written = 0u64;
    stream(&o.org, &meta.counts, &ror, |range, post| {
        let mut chunk = Blind {
            base: range.start,
            ..Blind::default()
        };
        for v in 0..2 {
            let lists: Vec<Vec<(u32, f32)>> = range
                .clone()
                .into_par_iter()
                .map(|i| {
                    if rows[i].city == 0 || !selected[i] {
                        Vec::new()
                    } else {
                        blind_list(&ror, &gaz, post.of(i), v, meta.outside[i])
                    }
                })
                .collect();
            for l in lists {
                chunk.push(v, l)?;
            }
        }
        let place = Place {
            blind: &chunk,
            ..probe
        };
        let items: Vec<(usize, Out)> = range
            .clone()
            .into_par_iter()
            .filter(|&i| selected[i])
            .filter_map(|i| {
                let agree = agreements(&ror, &gaz, post.of(i));
                infer(&place, &models, &aggs, &agree, i).map(|o| (i, o))
            })
            .collect();
        let a = check.partition_point(|&x| (x as usize) < range.start);
        let b = check.partition_point(|&x| (x as usize) < range.end);
        let hidden = Place {
            oa: &empty_oa,
            ..place
        };
        let (s, c) = check[a..b]
            .par_iter()
            .map(|&i| {
                let i = i as usize;
                let agree = agreements(&ror, &gaz, post.of(i));
                let x = infer(&place, &models, &aggs, &agree, i);
                let y = infer(&hidden, &models, &aggs, &agree, i);
                (
                    usize::from(x.as_ref().map(internal_part) == y.as_ref().map(internal_part)),
                    usize::from(x != y),
                )
            })
            .reduce(|| (0, 0), |x, y| (x.0 + y.0, x.1 + y.1));
        same += s;
        full_changed += c;
        for (i, out) in &items {
            let m = &rows[*i];
            coverage.add(m, out.eligible, out.top.map_or(0.0, |x| x.1), out.p_none[0]);
            let ti = out.cands.iter().map(|c| c.p[1]).fold(0.0f32, f32::max);
            coverage_internal.add(m, out.eligible, ti, out.p_none[1]);
            deviation = deviation.max(out.deviation);
        }
        written += items.len() as u64;
        write_chunk(&place, &items, &mut mw, &mut cw)
    })?;
    let mention_rows = mw.finish()?;
    let candidate_rows = cw.finish()?;
    lap("infer_write", &mut t);
    let c3 = json!({
        "mentions": check.len(),
        "internal_identical": same,
        "full_changed": full_changed,
        "passed": same == check.len(),
    });
    log.line(&format!("openalex check: {c3}"));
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
    let names_of = |k: u32| -> Vec<String> {
        mentions.owns[k as usize]
            .targets
            .iter()
            .map(|&t| ror.ids[t as usize].clone())
            .collect()
    };
    let view_json = |f: &Fitted, e: &fit::Eval, el: &fit::Eval| -> Value {
        let mut r = f.report.clone();
        r["rho"] = fit::rho_json(&mentions, &f.model.trust, &own_meta, &names_of);
        r["held_out"] = fit::eval_json(e);
        r["held_out_old_eligible"] = fit::eval_json(el);
        r
    };
    write_json(
        &o.out.join("place_model.json"),
        &json!({
            "release": o.release_name,
            "open_end_year": o.release,
            "inputs": {"org": o.org, "keys": o.keys},
            "scheme": {
                "mentions": "every mention with a stated city",
                "options": format!("each channel lists at most {LIST} places in its own order: GeoNames names of the (city, country) by population, the organisation id-blind mass (p_masked of labelled mentions, p otherwise, each record's mass split evenly over its places, summed in ROR order, masses below 2^-8 merged into other), the (city, country) aggregate by share, and in the full model the OpenAlex institution cities; the union is scored with none and other"),
                "labels": "the own id's records' places, split by record then by place; records without a place are left out, an id with no placed record gives no place label",
                "trust": "the organisation pass's rule with its own rho, f1, f0 and first-order channel on place posteriors",
                "aggregates": "the (city, country) aggregate is the mean first-order place posterior of other persons, read like the organisation aggregates",
                "outputs": "org_agreement and org_agreement_masked are the organisation p and p_masked mass on the place, summed in ROR order over the rows each model lists",
            },
            "sizes": {
                "mentions": mention_rows,
                "candidates": candidate_rows,
                "inferred": written,
                "org_candidates_read": org_rows,
                "labelled_mentions": u.labelled_mentions,
                "units": u.units,
                "training_pool": u.train_pool,
                "training_sample": u.train.len(),
                "trust_pool": u.rho_pool,
                "trust_pool_capped": u.pool.len(),
                "calibration_pool": u.calib_pool,
                "calibration_sample": u.calib.len(),
                "held_out": u.held.len(),
            },
            "full": view_json(&fitted[0], &evals[0], &eligible_eval[0]),
            "internal": view_json(&fitted[1], &evals[1], &eligible_eval[1]),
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
        "done: {mention_rows} place mentions, {candidate_rows} candidates"
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::Strings;
    use crate::mention::excluded;
    use crate::ror::{Own, country};

    struct Toy {
        ror: Ror,
        gaz: Gazetteer,
        ms: Mentions,
        entries: Vec<Vec<OrgEntry>>,
    }

    fn toy() -> Toy {
        let us = country("US");
        let mut strings = Strings::new();
        let a = strings.id("alpha".into());
        let b = strings.id("beta".into());
        let mut gaz = Gazetteer {
            ids: vec![10, 20, 30, 40],
            country: vec![us; 4],
            admin1: vec![crate::geo::NONE; 4],
            class: vec![0, 0, 0, 1],
            population: vec![1000, 500, 200, 10],
            ..Gazetteer::default()
        };
        gaz.place_names.insert(10, vec![a]);
        gaz.place_names.insert(20, vec![a]);
        gaz.place_names.insert(30, vec![b]);
        gaz.by_string.insert((a, us), vec![(0, MAIN), (1, MAIN)]);
        gaz.by_string.insert((b, us), vec![(2, MAIN)]);
        let mut ror = Ror {
            ids: (0..4).map(|k| format!("{k:03}")).collect(),
            active: vec![true; 4],
            status: vec!["active".into(); 4],
            types: vec![1; 4],
            successors: vec![vec![]; 4],
            locations: vec![vec![10], vec![20], vec![30, 40], vec![]],
            countries: vec![vec![us]; 4],
            related: vec![vec![]; 4],
            ..Ror::default()
        };
        ror.crosswalk.insert((1, "500".into()), vec![0, 3]);
        let mut owns = vec![Own::default()];
        for k in 0..4 {
            owns.push(ror.resolve("ROR", &format!("{k:03}")));
        }
        owns.push(ror.resolve("RINGGOLD", "500"));
        let mut rows = Vec::new();
        let mut entries = Vec::new();
        let mut next = 0u64;
        for k in 0..96u64 {
            next = (next + 1..).find(|&x| !excluded(x)).unwrap_or(next + 1);
            let (city, own, ror_k) = match k % 6 {
                0 | 1 => (a, 1, 0u32),
                2 => (a, 2, 1),
                3 => (b, 3, 2),
                4 => (b, 0, 2),
                _ => (a, 5, 0),
            };
            rows.push(Mention {
                orcid: next,
                put_code: k,
                host: NO_HOST,
                name: a,
                form: 0,
                country: us,
                city,
                own,
                source: if own == 5 { 1 } else { 0 },
                ..Mention::default()
            });
            let mut list = vec![
                OrgEntry {
                    ror: ror_k,
                    p: [0.75, 0.5],
                    pm: [0.625, 0.5],
                },
                OrgEntry {
                    ror: 3,
                    p: [0.125, 0.25],
                    pm: [0.125, 0.25],
                },
            ];
            if k % 2 == 0 {
                list.reverse();
            }
            entries.push(list);
        }
        let ms = Mentions {
            rows,
            strings,
            ids: Strings::new(),
            forms: vec![(a, us)],
            owns,
            odd_orcids: Vec::new(),
        };
        Toy {
            ror,
            gaz,
            ms,
            entries,
        }
    }

    fn blind(t: &Toy) -> Blind {
        let mut b = Blind::default();
        for v in 0..2 {
            for e in &t.entries {
                b.push(v, blind_list(&t.ror, &t.gaz, e, v, [0.125; 4]))
                    .unwrap();
            }
        }
        b
    }

    fn city_oa(t: &Toy) -> Oa {
        let mut oa = Oa::empty(t.ms.rows.len());
        let mut list = Vec::new();
        for i in 0..t.ms.rows.len() {
            if i % 3 == 0 {
                list.push((20u32, 0.5f32));
                oa.active[i] = 1;
            }
            oa.offsets[i + 1] = list.len() as u64;
        }
        oa.entries = list;
        oa
    }

    #[test]
    fn a_place_label_splits_by_record_then_by_place_and_skips_records_without_a_place() {
        let t = toy();
        let (keys, count) = city_keys(&t.ms);
        let oa = Oa::empty(t.ms.rows.len());
        let b = Blind::default();
        let p = Place {
            mentions: &t.ms,
            ror: &t.ror,
            gaz: &t.gaz,
            city_key: &keys,
            city_keys: count,
            oa: &oa,
            blind: &b,
        };
        let at = |own: u32| {
            (0..t.ms.rows.len())
                .find(|&i| t.ms.rows[i].own == own)
                .unwrap()
        };
        assert_eq!(p.label(at(1)), vec![(0, 1.0)]);
        assert_eq!(p.label(at(3)), vec![(2, 0.5), (3, 0.5)]);
        assert_eq!(p.label(at(5)), vec![(0, 1.0)]);
        assert!(p.label(at(0)).is_empty());
    }

    #[test]
    fn organisation_place_masses_follow_record_order_and_not_file_order() {
        let t = toy();
        let e = &t.entries[0];
        let mut r = e.clone();
        r.reverse();
        for v in 0..2 {
            let a = blind_list(&t.ror, &t.gaz, e, v, [0.125; 4]);
            let b = blind_list(&t.ror, &t.gaz, &r, v, [0.125; 4]);
            assert_eq!(a, b);
            let total: f32 = a.iter().map(|x| x.1).sum();
            assert!((total - 1.0).abs() < 1e-6, "{a:?}");
        }
        let (acc, placeless) = spread(&t.ror, &t.gaz, &t.entries[3], &|x| x.p[0]);
        assert_eq!(acc, vec![(2, 0.375), (3, 0.375)]);
        assert_eq!(placeless, 0.125);
    }

    #[test]
    fn place_probabilities_sum_to_one_and_internal_outputs_ignore_openalex() {
        let t = toy();
        let (keys, count) = city_keys(&t.ms);
        let b = blind(&t);
        let with = city_oa(&t);
        let without = Oa::empty(t.ms.rows.len());
        let meta = fit::own_meta(&t.ms);
        let run = |oa: &Oa| -> (Vec<Vec<u64>>, Vec<Out>) {
            let p = Place {
                mentions: &t.ms,
                ror: &t.ror,
                gaz: &t.gaz,
                city_key: &keys,
                city_keys: count,
                oa,
                blind: &b,
            };
            let u = fit::units(&p);
            let f: Vec<Fitted> = (0..2)
                .map(|v| fit::fit(&p, v, &u, &meta, 4, &|_: &str| ()).unwrap())
                .collect();
            let models = [&f[0].model, &f[1].model];
            let aggs: [&[Agg]; 2] = [&f[0].aggs, &f[1].aggs];
            let outs: Vec<Out> = (0..t.ms.rows.len())
                .filter_map(|i| {
                    let agree = agreements(&t.ror, &t.gaz, &t.entries[i]);
                    infer(&p, &models, &aggs, &agree, i)
                })
                .collect();
            (outs.iter().map(internal_part).collect(), outs)
        };
        let (a, outs) = run(&with);
        let (b2, _) = run(&without);
        assert_eq!(a, b2);
        for out in &outs {
            assert!(out.deviation < 1e-9);
            for v in 0..2 {
                let listed: f64 = out.cands.iter().map(|c| f64::from(c.p[v])).sum();
                let total = listed + f64::from(out.p_none[v]) + f64::from(out.p_other[v]);
                assert!((total - 1.0).abs() < 1e-5, "{total}");
                if let (Some(x), Some(y)) = (out.pm_none[v], out.pm_other[v]) {
                    let listed: f64 = out
                        .cands
                        .iter()
                        .map(|c| f64::from(c.pm[v].unwrap_or(0.0)))
                        .sum();
                    assert!((listed + f64::from(x) + f64::from(y) - 1.0).abs() < 1e-5);
                }
            }
        }
        assert!(outs.iter().any(|o| o.eligible) && outs.iter().any(|o| !o.eligible));
    }
}
