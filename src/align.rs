use crate::fit::{
    self, Built, Trusted, decoy_labels, exclusion_counts, metric_keys, near_label, source_name,
    statistic,
};
use crate::io::{Log, sha256, write_json};
use crate::logit::Groups;
use crate::matcher::Index;
use crate::mention::{
    self, Mention, Mentions, NO_HOST, NO_PUT, NO_SECTION, NO_YEAR, SECTIONS, TABLES, calibration,
    fold, holdout, key_hash,
};
use crate::ror::{OWN_STATUS, Ror, SOURCES, country_text};
use crate::table::{
    Writer, f32s, flags, lists, opt_f32s, opt_strs, opt_u16s, opt_u64s, parts, scan, str_lists,
    strs, u8s, u32s, values,
};
use crate::trust::{self, Decoys, Item, Trust};
use anyhow::{Context, Result, bail};
use arrow_array::types::UInt32Type;
use arrow_array::{Array, Float64Array, StringArray};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const FLOOR: f32 = 1.0 / 64.0;
pub const THRESHOLDS: [f64; 4] = [0.5, 0.75, 0.875, 0.9375];
pub const TOP_COUNTRIES: usize = 32;
const WRITE: usize = 1 << 20;
const SHARDS: usize = 1 << 4;
const NO_ROW: u32 = u32::MAX;
const PROVENANCE: [&str; 13] = [
    "repo_commit",
    "model_pt_sha256",
    "base_model",
    "base_revision",
    "generators",
    "generators_empty",
    "chooser",
    "chooser_fset",
    "student_dtype",
    "revision",
    "input",
    "run",
    "texts_sha256",
];

pub struct Options {
    pub snapshot: PathBuf,
    pub ror: PathBuf,
    pub texts: PathBuf,
    pub scores: PathBuf,
    pub out: PathBuf,
    pub keys: Option<PathBuf>,
    pub release: u16,
    pub release_name: String,
    pub residuals: Vec<String>,
    pub log: PathBuf,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inst {
    pub targets: Vec<u32>,
    pub score: f64,
    pub student: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opt {
    pub ror: u32,
    pub p: f64,
    pub chooser: f32,
    pub student: f32,
}

pub fn odds(pool: &[Inst]) -> (Vec<Opt>, f64) {
    let top = pool.iter().map(|x| x.score).fold(0.0f64, f64::max);
    let base = (-top).exp();
    let mut unmatched = 0.0f64;
    let mut by: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for x in pool {
        let o = (x.score - top).exp();
        if x.targets.is_empty() {
            unmatched += o;
            continue;
        }
        let share = o / x.targets.len() as f64;
        for &t in &x.targets {
            let e = by.entry(t).or_insert((0.0, 0.0));
            e.0 += share;
            e.1 = e.1.max(x.student);
        }
    }
    let total = by.values().fold(base + unmatched, |a, x| a + x.0);
    let opts = by
        .into_iter()
        .map(|(ror, (o, student))| Opt {
            ror,
            p: o / total,
            chooser: (o / (base + o)) as f32,
            student: student as f32,
        })
        .collect();
    (opts, (base + unmatched) / total)
}

pub struct Scores {
    row: Vec<u32>,
    start: Vec<u64>,
    opts: Vec<Opt>,
    none: Vec<f64>,
}

impl Scores {
    pub fn new(texts: usize) -> Self {
        Scores {
            row: vec![NO_ROW; texts],
            start: vec![0],
            opts: Vec::new(),
            none: Vec::new(),
        }
    }

    pub fn add(&mut self, text: u32, opts: &[Opt], none: f64) -> Result<()> {
        let Some(slot) = self.row.get_mut(text as usize) else {
            bail!("score row for text {text}, which texts.parquet does not have");
        };
        if *slot != NO_ROW {
            bail!("text {text} has two score rows");
        }
        *slot = self.none.len() as u32;
        self.opts.extend_from_slice(opts);
        self.start.push(self.opts.len() as u64);
        self.none.push(none);
        Ok(())
    }

    pub fn row(&self, text: u32) -> Result<u32> {
        match self.row.get(text as usize) {
            Some(&r) if r != NO_ROW => Ok(r),
            _ => bail!("text {text} of a mention has no score row"),
        }
    }

    pub fn of(&self, row: u32) -> (&[Opt], f64) {
        let r = row as usize;
        (
            &self.opts[self.start[r] as usize..self.start[r + 1] as usize],
            self.none[r],
        )
    }

    pub fn rows(&self) -> usize {
        self.none.len()
    }

    pub fn entries(&self) -> usize {
        self.opts.len()
    }
}

type Shard = Vec<(u32, Vec<Opt>, f64)>;

fn child<'a, T: 'static>(l: &'a arrow_array::ListArray, name: &str) -> Result<&'a T> {
    l.values()
        .as_any()
        .downcast_ref::<T>()
        .with_context(|| format!("{name} items have another type"))
}

fn read_shard(path: &Path, ror: &Ror) -> Result<Shard> {
    let mut out: Shard = Vec::new();
    scan(path, &["id", "ror", "student", "score"], |b| {
        let id = values::<UInt32Type>(b, "id")?;
        let r_list = lists(b, "ror")?;
        let s_list = lists(b, "student")?;
        let c_list = lists(b, "score")?;
        let rors: &StringArray = child(r_list, "ror")?;
        let students: &Float64Array = child(s_list, "student")?;
        let scores: &Float64Array = child(c_list, "score")?;
        for r in 0..b.num_rows() {
            if r_list.is_null(r) || s_list.is_null(r) || c_list.is_null(r) {
                bail!("text {} has a null list", id.value(r));
            }
            let span = r_list.value_offsets()[r] as usize..r_list.value_offsets()[r + 1] as usize;
            let same = |l: &arrow_array::ListArray| {
                l.value_offsets()[r] as usize == span.start
                    && l.value_offsets()[r + 1] as usize == span.end
            };
            if !same(s_list) || !same(c_list) {
                bail!("text {} has lists of unequal length", id.value(r));
            }
            let pool: Vec<Inst> = span
                .map(|k| {
                    if scores.is_null(k) || !scores.value(k).is_finite() {
                        bail!("text {} has a score that is not a number", id.value(r));
                    }
                    Ok(Inst {
                        targets: if rors.is_valid(k) {
                            ror.resolve(SOURCES[0], rors.value(k)).targets
                        } else {
                            Vec::new()
                        },
                        score: scores.value(k),
                        student: students.value(k),
                    })
                })
                .collect::<Result<_>>()?;
            let (opts, none) = odds(&pool);
            out.push((id.value(r), opts, none));
        }
        Ok(())
    })?;
    Ok(out)
}

fn provenance(files: &[PathBuf]) -> Result<Value> {
    let mut first: Option<serde_json::Map<String, Value>> = None;
    for f in files {
        let side = f.with_extension("json");
        let v: Value = serde_json::from_slice(
            &std::fs::read(&side).with_context(|| format!("reading {}", side.display()))?,
        )?;
        let mut picked = serde_json::Map::new();
        for k in PROVENANCE {
            let x = v
                .get(k)
                .with_context(|| format!("{} has no {k}", side.display()))?;
            picked.insert(k.to_owned(), x.clone());
        }
        match &first {
            None => first = Some(picked),
            Some(a) if *a == picked => {}
            Some(_) => bail!("{} comes from another matcher run", side.display()),
        }
    }
    let mut out = first.context("no score shards")?;
    out.insert("shards".into(), json!(files.len()));
    Ok(Value::Object(out))
}

pub fn load_scores(dir: &Path, ror: &Ror, texts: usize) -> Result<(Scores, Value)> {
    let files = parts(dir)?;
    let meta = provenance(&files)?;
    let mut scores = Scores::new(texts);
    for chunk in files.chunks(SHARDS) {
        let shards: Vec<Shard> = chunk
            .par_iter()
            .map(|f| read_shard(f, ror))
            .collect::<Result<_>>()?;
        for (id, opts, none) in shards.into_iter().flatten() {
            scores.add(id, &opts, none)?;
        }
    }
    Ok((scores, meta))
}

pub fn score_rows(ms: &Mentions, scores: &Scores) -> Result<Vec<u32>> {
    ms.rows.par_iter().map(|m| scores.row(m.text)).collect()
}

pub struct Org<'a> {
    pub mentions: &'a Mentions,
    pub scores: &'a Scores,
    pub rows: &'a [u32],
}

impl Org<'_> {
    pub fn pool(&self, i: usize) -> (&[Opt], f64) {
        self.scores.of(self.rows[i])
    }

    fn built(&self, i: usize) -> (Built<(), ()>, Vec<f64>) {
        let (opts, none) = self.pool(i);
        let mut p: Vec<f64> = opts.iter().map(|o| o.p).collect();
        p.push(none);
        p.push(0.0);
        (
            Built {
                opts: opts.iter().map(|o| o.ror).collect(),
                head: (),
                rows: Vec::new(),
                truncated: false,
            },
            p,
        )
    }

    fn label(&self, i: usize) -> Vec<(u32, f64)> {
        let t = self.mentions.label(&self.mentions.rows[i]);
        let share = 1.0 / t.len().max(1) as f64;
        t.iter().map(|&r| (r, share)).collect()
    }

    pub fn trusted(&self) -> Trusted {
        let rows = &self.mentions.rows;
        let labelled: Vec<bool> = rows
            .par_iter()
            .map(|m| !self.mentions.label(m).is_empty())
            .collect();
        fit::trusted(rows, &labelled)
    }
}

pub fn fit_trust(org: &Org, u: &Trusted, meta: &[(u8, u32)]) -> (Trust, Vec<f64>) {
    let rows = &org.mentions.rows;
    let start: Vec<(u32, u8, f64)> = u
        .pool
        .par_iter()
        .map(|&i| {
            let i = i as usize;
            let label = org.label(i);
            let (b, _) = org.built(i);
            let listed = label
                .iter()
                .filter(|x| b.opts.binary_search(&x.0).is_ok())
                .count();
            let m = &rows[i];
            (
                m.own,
                meta[m.own as usize].0,
                listed as f64 / label.len().max(1) as f64,
            )
        })
        .collect();
    let first = trust::start(&start, meta, meta.len(), SOURCES.len());
    let decoys = decoy_labels(rows, &u.pool, |i| org.label(i));
    let cells: Vec<(Item, u16, Option<u16>)> = u
        .pool
        .par_iter()
        .zip(decoys.par_iter())
        .map(|(&i, decoy)| {
            let i = i as usize;
            let m = &rows[i];
            let label = org.label(i);
            let (b, p) = org.built(i);
            let (e, o) = statistic(&b, &p, &label);
            let (de, dout) = statistic(&b, &p, decoy);
            let near = near_label(&b, &label, key_hash(m, fit::SALT_NEAR)).map(|n| {
                let (ne, nout) = statistic(&b, &p, &n);
                trust::cell(ne, nout)
            });
            (
                Item {
                    own: m.own,
                    source: meta[m.own as usize].0,
                    cell: trust::cell(e, o),
                },
                trust::cell(de, dout),
                near,
            )
        })
        .collect();
    let items: Vec<Item> = cells.iter().map(|c| c.0).collect();
    let unrelated: Vec<u16> = cells.iter().map(|c| c.1).collect();
    let near: Vec<u16> = cells.iter().filter_map(|c| c.2).collect();
    let t = trust::fit(
        &items,
        Decoys {
            unrelated: &unrelated,
            near: &near,
        },
        &first.rho,
        meta,
        SOURCES.len(),
    );
    (t, first.source)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cand {
    pub ror: u32,
    pub p: f64,
    pub masked: f64,
    pub own: bool,
    pub chooser: Option<f32>,
    pub student: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Out {
    pub cands: Vec<Cand>,
    pub none: f64,
    pub none_masked: f64,
    pub labelled: bool,
    pub rho: f64,
    pub w: f64,
}

impl Out {
    pub fn top(&self) -> Option<(u32, f64)> {
        self.cands
            .first()
            .filter(|c| c.p > 0.0)
            .map(|c| (c.ror, c.p))
    }

    pub fn deviation(&self) -> f64 {
        let p = self.cands.iter().map(|c| c.p).sum::<f64>() + self.none;
        let q = self.cands.iter().map(|c| c.masked).sum::<f64>() + self.none_masked;
        (p - 1.0).abs().max((q - 1.0).abs())
    }
}

pub fn infer(org: &Org, t: &Trust, i: usize) -> Out {
    let m = &org.mentions.rows[i];
    let label = org.label(i);
    let (opts, none) = org.pool(i);
    let labelled = !label.is_empty();
    let w = if labelled {
        let (b, p) = org.built(i);
        let (e, o) = statistic(&b, &p, &label);
        t.w(m.own, trust::cell(e, o))
    } else {
        0.0
    };
    let share = |r: u32| label.iter().find(|x| x.0 == r).map_or(0.0, |x| x.1);
    let mut cands: Vec<Cand> = opts
        .iter()
        .map(|o| Cand {
            ror: o.ror,
            p: (1.0 - w) * o.p + w * share(o.ror),
            masked: o.p,
            own: false,
            chooser: Some(o.chooser),
            student: Some(o.student),
        })
        .collect();
    for &(r, x) in &label {
        if opts.binary_search_by_key(&r, |o| o.ror).is_err() {
            cands.push(Cand {
                ror: r,
                p: w * x,
                ..Cand::default()
            });
        }
    }
    for c in cands.iter_mut() {
        c.own = share(c.ror) > 0.0;
    }
    cands.sort_by(|a, b| b.p.total_cmp(&a.p).then(a.ror.cmp(&b.ror)));
    Out {
        cands,
        none: (1.0 - w) * none,
        none_masked: none,
        labelled,
        rho: if labelled { t.rho[m.own as usize] } else { 0.0 },
        w,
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

fn judged(cands: &[Cand], none: f64, value: impl Fn(&Cand) -> f64) -> (f64, bool, f64) {
    let best = cands.iter().fold(None::<&Cand>, |a, c| match a {
        Some(x) if value(x) > value(c) || (value(x) == value(c) && x.ror < c.ror) => Some(x),
        _ => Some(c),
    });
    let truth: f64 = cands.iter().filter(|c| c.own).map(&value).sum();
    match best {
        Some(c) if value(c) > none => (value(c), c.own, truth),
        _ => (none, false, truth),
    }
}

pub fn evaluate(org: &Org, t: &Trust, held: &[u32]) -> [Groups; 2] {
    let rows = &org.mentions.rows;
    held.par_chunks(1 << 10)
        .map(|chunk| {
            let mut g = [Groups::default(), Groups::default()];
            for &i in chunk {
                let i = i as usize;
                let m = &rows[i];
                if m.source != 0 || org.mentions.label(m).len() != 1 {
                    continue;
                }
                let out = infer(org, t, i);
                let keys = metric_keys(m);
                let (p, c, truth) = judged(&out.cands, out.none_masked, |c| c.masked);
                g[0].add(&keys, p, c, truth, 1.0);
                let (p, c, truth) = judged(&out.cands, out.none, |c| c.p);
                g[1].add(&keys, p, c, truth, 1.0);
            }
            g
        })
        .reduce(
            || [Groups::default(), Groups::default()],
            |[a0, a1], [b0, b1]| [a0.merge(b0), a1.merge(b1)],
        )
}

fn write_chunk(
    org: &Org,
    ror: &Ror,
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
    let ror_id = |r: u32| ror.ids[r as usize].as_str();
    let mut counts = Vec::with_capacity(outs.len());
    for o in &outs {
        if o.cands.len() > usize::from(u8::MAX) {
            bail!("a mention lists {} organisations", o.cands.len());
        }
        counts.push(o.cands.len() as u8);
    }
    let given = |f: &dyn Fn(&Out) -> f64| -> Vec<Option<f32>> {
        outs.iter()
            .map(|o| o.labelled.then(|| f(o) as f32))
            .collect()
    };
    let p_top: Vec<f32> = outs
        .iter()
        .map(|o| o.top().map_or(0.0, |t| t.1 as f32))
        .collect();
    let p_none: Vec<f32> = outs.iter().map(|o| o.none as f32).collect();
    let p_other = vec![0.0f32; outs.len()];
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
        u32s("text_id", rows.iter().map(|m| m.text).collect()),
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
        opt_f32s("own_reliability", given(&|o| o.rho)),
        opt_f32s("own_reliability_internal", given(&|o| o.rho)),
        opt_f32s("own_trust", given(&|o| o.w)),
        opt_f32s("own_trust_internal", given(&|o| o.w)),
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
        opt_strs("top_ror", outs.iter().map(|o| o.top().map(|t| ror_id(t.0)))),
        f32s("p_top", p_top),
        f32s("p_none", p_none.clone()),
        f32s("p_other", p_other.clone()),
        f32s("p_none_internal", p_none),
        f32s("p_other_internal", p_other),
        opt_f32s("p_none_masked", given(&|o| o.none_masked)),
        opt_f32s("p_other_masked", given(&|_| 0.0)),
        opt_f32s("p_none_masked_internal", given(&|o| o.none_masked)),
        opt_f32s("p_other_masked_internal", given(&|_| 0.0)),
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
    let mut id = Vec::with_capacity(total);
    let mut p = Vec::with_capacity(total);
    let mut pm = Vec::with_capacity(total);
    let mut own = Vec::with_capacity(total);
    let mut chooser = Vec::with_capacity(total);
    let mut student = Vec::with_capacity(total);
    for (k, o) in outs.iter().enumerate() {
        for (r, c) in o.cands.iter().enumerate() {
            c_orcid.push(orcids[k].as_str());
            c_put.push(puts[k]);
            c_host.push(hosts[k]);
            c_table.push(TABLES[rows[k].table as usize]);
            rank.push(r as u8 + 1);
            id.push(ror_id(c.ror));
            p.push(c.p as f32);
            pm.push(o.labelled.then_some(c.masked as f32));
            own.push(c.own);
            chooser.push(c.chooser);
            student.push(c.student);
        }
    }
    cw.push(vec![
        strs("orcid", c_orcid),
        opt_u64s("put_code", c_put),
        opt_u16s("host_index", c_host),
        strs("table", c_table),
        u8s("rank", rank),
        strs("ror", id),
        f32s("p", p.clone()),
        f32s("p_internal", p),
        opt_f32s("p_masked", pm.clone()),
        opt_f32s("p_masked_internal", pm),
        flags("own", own),
        opt_f32s("matcher_chooser", chooser),
        opt_f32s("matcher_student", student),
    ])?;
    Ok(())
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
    let index = Index::load(&o.texts, &o.ror)?;
    let texts = index.count();
    let mentions = mention::load(&o.snapshot, &ror, Some(&index), |s| log.line(s))?;
    drop(index);
    let selected: Vec<bool> = match &o.keys {
        Some(p) => mention::selection(p, &mentions)?,
        None => vec![true; mentions.rows.len()],
    };
    let chosen = selected.iter().filter(|&&x| x).count();
    log.line(&format!(
        "mentions: {}, texts {texts}, own ids {}, inferred {chosen}",
        mentions.rows.len(),
        mentions.owns.len()
    ));
    lap("load_mentions", &mut t);
    let (scores, matcher) = load_scores(&o.scores, &ror, texts)?;
    let digest = sha256(&o.texts)?;
    if matcher["texts_sha256"] != digest.as_str() {
        bail!(
            "the scores come from texts with sha256 {}, {} has {digest}",
            matcher["texts_sha256"],
            o.texts.display()
        );
    }
    let rows = score_rows(&mentions, &scores)?;
    log.line(&format!(
        "scores: {} texts, {} options",
        scores.rows(),
        scores.entries()
    ));
    lap("load_scores", &mut t);
    let org = Org {
        mentions: &mentions,
        scores: &scores,
        rows: &rows,
    };
    let meta = fit::own_meta(&mentions);
    let u = org.trusted();
    log.line(&format!(
        "labelled mentions {}, units {}; trust pool {} capped {}; held out {}",
        u.labelled_mentions,
        u.reps.len(),
        u.rho_pool,
        u.pool.len(),
        u.held.len(),
    ));
    lap("units", &mut t);
    let (trust, start_means) = fit_trust(&org, &u, &meta);
    log.line(&format!(
        "trust: {} iterations, source means {:?}, {}",
        trust.iterations,
        trust.source,
        trust.summary()
    ));
    lap("trust", &mut t);
    let [hidden, shown] = evaluate(&org, &trust, &u.held);
    log.line(&format!(
        "held out ROR-picked ({}): hidden acc {:.5} ll {:.5} ece {:.5}; shown acc {:.5} ll {:.5} ece {:.5}",
        hidden.all.n,
        hidden.all.accuracy(),
        hidden.all.mean_log_loss(),
        hidden.all.ece(),
        shown.all.accuracy(),
        shown.all.mean_log_loss(),
        shown.all.ece(),
    ));
    lap("evaluate", &mut t);
    let mut mw = Writer::new(&o.out.join("org_mentions.parquet"));
    let mut cw = Writer::new(&o.out.join("org_candidates.parquet"));
    let mut coverage = Coverage::default();
    let mut candidates = 0u64;
    let mut written = 0u64;
    let mut deviation = 0.0f64;
    for start in (0..mentions.rows.len()).step_by(WRITE) {
        let end = (start + WRITE).min(mentions.rows.len());
        let items: Vec<(usize, Out)> = (start..end)
            .into_par_iter()
            .filter(|&i| selected[i])
            .map(|i| (i, infer(&org, &trust, i)))
            .collect();
        for (i, out) in &items {
            let m = &mentions.rows[*i];
            coverage.add(
                m,
                out.labelled,
                out.top().map_or(0.0, |x| x.1 as f32),
                out.none as f32,
            );
            candidates += out.cands.len() as u64;
            deviation = deviation.max(out.deviation());
        }
        written += items.len() as u64;
        write_chunk(&org, &ror, &items, &mut mw, &mut cw, o.release)?;
        log.line(&format!("wrote mentions up to {end}"));
    }
    let mention_rows = mw.finish()?;
    let candidate_rows = cw.finish()?;
    lap("infer_write", &mut t);
    let names_of = |k: u32| -> Vec<String> {
        mentions.owns[k as usize]
            .targets
            .iter()
            .map(|&r| ror.ids[r as usize].clone())
            .collect()
    };
    let kinds = ["by_group", "by_source"];
    write_json(
        &o.out.join("org_model.json"),
        &json!({
            "release": o.release_name,
            "open_end_year": o.release,
            "inputs": {
                "snapshot": o.snapshot, "ror": o.ror, "texts": o.texts, "scores": o.scores,
                "keys": o.keys,
            },
            "matcher": matcher,
            "scheme": {
                "text": "the non-empty parts among organisation name, city, region and country joined by \", \", the country being the smallest ROR country name of the record's country code and the code as written when ROR has none",
                "p_text": "the OpenAlex affiliation matcher scores every institution i of the text's pool with chooser log-odds s_i; o_i = exp(s_i); an institution's ROR id resolves like an own id of scheme ROR (merged records to their successors, odds split evenly over several); p_text(r) = O_r / (1 + sum o), O_r the summed odds of the institutions resolving to r; p_text(none) = (1 + odds of institutions without a record) / (1 + sum o)",
                "trust": "w = rho_k f1(c) / (rho_k f1(c) + (1 - rho_k) f0_s(c)) with c = (bin of the p_text mass on T's pool records, bin of the largest other option, none included); f0_s = alpha_s f_unrelated + (1 - alpha_s) f_near, f_unrelated the distribution of c for the label of another unit of the pool in hashed order, f_near for one non-label pool record of the same mention chosen by hash; the shared 16 x 16 table f1, alpha_s per scheme and rho_k shrunk towards its scheme mean with weight 4 are fitted by one EM on at most 256 units per id, starting from the share of T's records in the pool",
                "posterior": "p = w onehot(T) + (1 - w) p_text, T's records splitting the label evenly; mentions without an own id that maps to ROR have w = 0; p_masked = p_text",
                "internal": "the organisation step reads no OpenAlex data about persons, so every *_internal column equals its full column",
                "other": "every option record is listed, so p_other is 0",
                "candidates": "every pool record and every record of the own id, ordered by p descending, then ror; matcher_chooser = O_r / (1 + O_r), matcher_student = the largest student probability among the institutions resolving to r, both null for an own-id record outside the pool",
                "holdout": "persons with (splitmix64(orcid) >> 8) & 15 == 0 are held out, == 1 calibrate; both stay out of the trust pool",
                "seed": fit::SEED,
            },
            "sizes": {
                "mentions": mention_rows,
                "inferred": written,
                "candidates": candidate_rows,
                "texts": texts,
                "score_rows": scores.rows(),
                "score_options": scores.entries(),
                "labelled_mentions": u.labelled_mentions,
                "units": u.reps.len(),
                "trust_pool": u.rho_pool,
                "trust_pool_capped": u.pool.len(),
                "held_out": u.held.len(),
                "held_out_ror_picked": hidden.all.n,
                "mean_candidates": candidates as f64 / written.max(1) as f64,
            },
            "trust": {
                "start_source_means": start_means,
                "fit": trust.json(),
                "rho": fit::rho_json(&mentions, &trust, &meta, &names_of),
            },
            "held_out": {
                "ror_picked_identifier_hidden": hidden.json(&kinds),
                "ror_picked_identifier_shown": shown.json(&kinds),
            },
            "metrics": {"coverage": coverage.json()},
            "checks": {
                "max_abs_sum_minus_one": deviation,
                "excluded_persons": exclusion_counts(&mentions.rows, &[("trust_pool", u.pool.as_slice())]),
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
    use crate::mention::excluded;
    use crate::ror::Own;
    use arrow_array::RecordBatch;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    const RECORDS: usize = 8;

    fn reference() -> Ror {
        let mut active = vec![true; RECORDS + 1];
        active[RECORDS] = false;
        let mut successors = vec![Vec::new(); RECORDS + 1];
        successors[RECORDS] = vec![1];
        Ror {
            ids: (0..=RECORDS).map(|k| format!("{k:03}")).collect(),
            active,
            status: vec!["active".into(); RECORDS + 1],
            successors,
            ..Ror::default()
        }
    }

    fn inst(targets: Vec<u32>, score: f64) -> Inst {
        Inst {
            targets,
            score,
            student: 0.5,
        }
    }

    fn total(opts: &[Opt], none: f64) -> f64 {
        opts.iter().map(|o| o.p).sum::<f64>() + none
    }

    #[test]
    fn the_odds_rule_sums_to_one_and_a_pool_of_weak_candidates_goes_mostly_to_none() {
        let weak: Vec<Inst> = (0..16).map(|k| inst(vec![k], -8.0)).collect();
        let (opts, none) = odds(&weak);
        assert_eq!(opts.len(), 16);
        assert!((total(&opts, none) - 1.0).abs() < 1e-12);
        assert!(none > 0.99, "{none}");
        let strong = [inst(vec![3], 6.0), inst(vec![5], -2.0)];
        let (opts, none) = odds(&strong);
        assert!((total(&opts, none) - 1.0).abs() < 1e-12);
        assert!(opts[0].p > 0.99 && none < 0.01);
        let huge = [inst(vec![3], 1024.0)];
        let (opts, none) = odds(&huge);
        assert!(opts[0].p.is_finite() && (opts[0].p - 1.0).abs() < 1e-12 && none >= 0.0);
        assert_eq!(odds(&[]), (Vec::new(), 1.0));
    }

    #[test]
    fn institutions_resolving_to_one_record_add_their_odds_and_an_institution_without_a_record_counts_towards_none()
     {
        let ror = reference();
        let direct = ror.resolve(SOURCES[0], "001").targets;
        let merged = ror.resolve(SOURCES[0], "https://ror.org/008").targets;
        let unknown = ror.resolve(SOURCES[0], "0zzzzzz99").targets;
        assert_eq!((direct.clone(), merged.clone()), (vec![1], vec![1]));
        let pool = [
            Inst {
                targets: direct,
                score: 0.0,
                student: 0.25,
            },
            Inst {
                targets: merged,
                score: 0.0,
                student: 0.75,
            },
            inst(unknown, 2f64.ln()),
        ];
        let (opts, none) = odds(&pool);
        assert_eq!(opts.len(), 1);
        assert_eq!(opts[0].ror, 1);
        assert!((opts[0].p - 2.0 / 5.0).abs() < 1e-12);
        assert!((none - 3.0 / 5.0).abs() < 1e-12);
        assert!((f64::from(opts[0].chooser) - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(opts[0].student, 0.75);
        let split = odds(&[inst(vec![2, 4], 0.0)]);
        assert_eq!(split.0.iter().map(|o| o.ror).collect::<Vec<_>>(), [2, 4]);
        assert!((split.0[0].p - 0.25).abs() < 1e-12 && (split.1 - 0.5).abs() < 1e-12);
    }

    struct Toy {
        ror: Ror,
        ms: Mentions,
        scores: Scores,
    }

    fn mention(orcid: u64, own: u32, text: u32) -> Mention {
        Mention {
            orcid,
            put_code: orcid,
            host: NO_HOST,
            own,
            text,
            source: if own == 0 { mention::NO_SOURCE } else { 0 },
            ..Mention::default()
        }
    }

    fn toy(rows: Vec<Mention>, pools: &[Vec<Inst>]) -> Toy {
        let ror = reference();
        let mut owns = vec![Own::default()];
        owns.extend((0..RECORDS).map(|k| ror.resolve(SOURCES[0], &format!("{k:03}"))));
        let mut scores = Scores::new(pools.len());
        for (k, p) in pools.iter().enumerate() {
            let (opts, none) = odds(p);
            scores.add(k as u32, &opts, none).unwrap();
        }
        Toy {
            ror,
            ms: Mentions {
                rows,
                strings: Strings::new(),
                ids: Strings::new(),
                owns,
                odd_orcids: Vec::new(),
            },
            scores,
        }
    }

    fn own_of(record: usize) -> u32 {
        record as u32 + 1
    }

    fn fixed(rho: f64) -> Trust {
        Trust {
            rho: vec![rho; RECORDS + 1],
            ..Trust::default()
        }
    }

    #[test]
    fn without_an_own_identifier_the_posterior_is_the_text_distribution_and_with_one_it_mixes_in_the_trusted_identifier()
     {
        let pools = vec![vec![inst(vec![2], 1.0), inst(vec![3], -1.0)]];
        let t = toy(
            vec![
                mention(1, 0, 0),
                mention(2, own_of(3), 0),
                mention(3, own_of(5), 0),
            ],
            &pools,
        );
        let rows = score_rows(&t.ms, &t.scores).unwrap();
        let org = Org {
            mentions: &t.ms,
            scores: &t.scores,
            rows: &rows,
        };
        let w = 0.75;
        let trust = fixed(w);
        let (opts, none) = t.scores.of(0);
        let plain = infer(&org, &trust, 0);
        assert!(!plain.labelled && plain.w == 0.0);
        assert_eq!(plain.none, none);
        for c in &plain.cands {
            let o = opts.iter().find(|o| o.ror == c.ror).unwrap();
            assert_eq!((c.p, c.masked), (o.p, o.p));
            assert!(!c.own && c.chooser.is_some());
        }
        let inside = infer(&org, &trust, 1);
        assert!(inside.labelled && inside.w == w && inside.rho == w);
        for c in &inside.cands {
            let o = opts.iter().find(|o| o.ror == c.ror).unwrap();
            let one = if c.ror == 3 { 1.0 } else { 0.0 };
            assert!((c.p - (w * one + (1.0 - w) * o.p)).abs() < 1e-12);
            assert_eq!(c.masked, o.p);
            assert_eq!(c.own, c.ror == 3);
        }
        assert!((inside.none - (1.0 - w) * none).abs() < 1e-12);
        assert_eq!(inside.none_masked, none);
        assert_eq!(inside.top().map(|x| x.0), Some(3));
        let outside = infer(&org, &trust, 2);
        assert_eq!(outside.cands.len(), 3);
        let own = outside.cands.iter().find(|c| c.ror == 5).unwrap();
        assert_eq!(
            (own.p, own.masked, own.chooser, own.student),
            (w, 0.0, None, None)
        );
        for out in [&plain, &inside, &outside] {
            assert!(out.deviation() < 1e-12);
            let p: Vec<f64> = out.cands.iter().map(|c| c.p).collect();
            assert!(p.windows(2).all(|x| x[0] >= x[1]));
        }
    }

    #[test]
    fn a_mention_whose_text_has_no_score_row_is_an_error() {
        let mut scores = Scores::new(3);
        let (opts, none) = odds(&[inst(vec![1], 0.0)]);
        scores.add(0, &opts, none).unwrap();
        scores.add(2, &opts, none).unwrap();
        assert!(scores.add(2, &opts, none).is_err());
        assert!(scores.add(3, &opts, none).is_err());
        let t = toy(vec![mention(1, 0, 0), mention(2, 0, 2)], &[]);
        assert_eq!(score_rows(&t.ms, &scores).unwrap(), vec![0, 1]);
        let t = toy(vec![mention(1, 0, 0), mention(2, 0, 1)], &[]);
        assert!(score_rows(&t.ms, &scores).is_err());
        let t = toy(vec![mention(1, 0, mention::NO_TEXT), mention(2, 0, 0)], &[]);
        assert!(score_rows(&t.ms, &scores).is_err());
    }

    fn read(path: &Path) -> RecordBatch {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
        arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap()
    }

    #[test]
    fn every_internal_column_equals_its_full_column_and_the_scorer_columns_are_gone() {
        let pools = vec![
            vec![inst(vec![2], 1.0), inst(vec![3], -1.0)],
            vec![inst(vec![4], -4.0), inst(Vec::new(), 0.0)],
        ];
        let t = toy(
            vec![
                mention(1, 0, 0),
                mention(2, own_of(3), 0),
                mention(3, own_of(6), 1),
            ],
            &pools,
        );
        let rows = score_rows(&t.ms, &t.scores).unwrap();
        let org = Org {
            mentions: &t.ms,
            scores: &t.scores,
            rows: &rows,
        };
        let trust = fixed(0.5);
        let items: Vec<(usize, Out)> = (0..3).map(|i| (i, infer(&org, &trust, i))).collect();
        let dir = tempfile::tempdir().unwrap();
        let mp = dir.path().join("m.parquet");
        let cp = dir.path().join("c.parquet");
        let mut mw = Writer::new(&mp);
        let mut cw = Writer::new(&cp);
        write_chunk(&org, &t.ror, &items, &mut mw, &mut cw, 2026).unwrap();
        mw.finish().unwrap();
        cw.finish().unwrap();
        let (m, c) = (read(&mp), read(&cp));
        let same = |b: &RecordBatch, a: &str| {
            let x = b.column_by_name(a).unwrap().to_data();
            let y = b
                .column_by_name(&format!("{a}_internal"))
                .unwrap()
                .to_data();
            assert_eq!(x, y, "{a}");
        };
        for a in [
            "own_reliability",
            "own_trust",
            "p_none",
            "p_other",
            "p_none_masked",
            "p_other_masked",
        ] {
            same(&m, a);
        }
        for a in ["p", "p_masked"] {
            same(&c, a);
        }
        for gone in [
            "text_org_id",
            "form_labelled",
            "oa_active_years",
            "evidence",
        ] {
            assert!(m.column_by_name(gone).is_none(), "{gone}");
        }
        for gone in [
            "name_kind",
            "form_share",
            "form_city_share",
            "oa_share",
            "oa_related",
            "text_cosine",
            "city_match",
            "country_match",
        ] {
            assert!(c.column_by_name(gone).is_none(), "{gone}");
        }
        let ids = values::<UInt32Type>(&m, "text_id").unwrap();
        assert_eq!(ids.values().to_vec(), vec![0, 0, 1]);
        let n: usize = values::<arrow_array::types::UInt8Type>(&m, "n_candidates")
            .unwrap()
            .values()
            .iter()
            .map(|&x| usize::from(x))
            .sum();
        assert_eq!(n, c.num_rows());
        let chooser = c.column_by_name("matcher_chooser").unwrap();
        let student = c.column_by_name("matcher_student").unwrap();
        assert_eq!(chooser.null_count(), 1);
        assert_eq!(student.null_count(), 1);
    }

    #[test]
    fn an_own_identifier_that_maps_to_no_ror_record_gives_no_trust_the_text_distribution_and_null_masked_columns()
     {
        let pools = vec![vec![inst(vec![2], 1.0), inst(vec![3], -1.0)]];
        let mut t = toy(vec![mention(1, own_of(RECORDS), 0)], &pools);
        t.ms.owns.push(t.ror.resolve(SOURCES[0], "0zzzzzz99"));
        let rows = score_rows(&t.ms, &t.scores).unwrap();
        let org = Org {
            mentions: &t.ms,
            scores: &t.scores,
            rows: &rows,
        };
        let out = infer(&org, &fixed(0.75), 0);
        let (opts, none) = t.scores.of(0);
        assert_eq!((out.labelled, out.w, out.none), (false, 0.0, none));
        assert_eq!(out.cands.len(), opts.len());
        for c in &out.cands {
            let o = opts.iter().find(|o| o.ror == c.ror).unwrap();
            assert_eq!((c.p, c.masked, c.own), (o.p, o.p, false));
        }
        let dir = tempfile::tempdir().unwrap();
        let mp = dir.path().join("m.parquet");
        let cp = dir.path().join("c.parquet");
        let mut mw = Writer::new(&mp);
        let mut cw = Writer::new(&cp);
        write_chunk(&org, &t.ror, &[(0, out)], &mut mw, &mut cw, 2026).unwrap();
        mw.finish().unwrap();
        cw.finish().unwrap();
        let (m, c) = (read(&mp), read(&cp));
        for a in [
            "own_trust",
            "p_none_masked",
            "p_other_masked",
            "p_none_masked_internal",
            "p_other_masked_internal",
        ] {
            assert_eq!(m.column_by_name(a).unwrap().null_count(), 1, "{a}");
        }
        for a in ["p_masked", "p_masked_internal"] {
            assert_eq!(
                c.column_by_name(a).unwrap().null_count(),
                c.num_rows(),
                "{a}"
            );
        }
    }

    fn persons(wrong: &dyn Fn(u64) -> bool) -> Toy {
        let mut pools: Vec<Vec<Inst>> = Vec::new();
        for k in 0..RECORDS as u32 {
            pools.push(vec![
                inst(vec![k], 4.0),
                inst(vec![(k + 3) % RECORDS as u32], -6.0),
            ]);
        }
        for k in 0..RECORDS as u32 {
            pools.push(vec![
                inst(vec![(k + 1) % RECORDS as u32], 4.0),
                inst(vec![(k + 2) % RECORDS as u32], -6.0),
            ]);
        }
        let rows = (1..=1u64 << 12)
            .map(|orcid| {
                let k = (orcid % RECORDS as u64) as usize;
                let text = if (orcid / 8) % 8 < k as u64 || wrong(orcid) {
                    (RECORDS + k) as u32
                } else {
                    k as u32
                };
                mention(orcid, own_of(k), text)
            })
            .collect();
        toy(rows, &pools)
    }

    fn rho_of(t: &Toy) -> Vec<f64> {
        let rows = score_rows(&t.ms, &t.scores).unwrap();
        let org = Org {
            mentions: &t.ms,
            scores: &t.scores,
            rows: &rows,
        };
        let u = org.trusted();
        assert_eq!(u.pool.len(), RECORDS * fit::PER_ID);
        assert_eq!(
            u.held,
            (0..t.ms.rows.len() as u32)
                .filter(|&i| holdout(t.ms.rows[i as usize].orcid))
                .collect::<Vec<_>>()
        );
        let meta = fit::own_meta(&t.ms);
        let (trust, _) = fit_trust(&org, &u, &meta);
        trust.rho
    }

    #[test]
    fn held_out_and_calibration_persons_do_not_enter_the_trust_fit() {
        let base = rho_of(&persons(&|_| false));
        for k in 1..=RECORDS {
            let rate = 1.0 - (k - 1) as f64 / RECORDS as f64;
            assert!((base[k] - rate).abs() < 0.125, "{k} {base:?}");
        }
        let excluded_wrong = rho_of(&persons(&excluded));
        assert_eq!(base, excluded_wrong);
        let others_wrong = rho_of(&persons(&|o| !excluded(o) && (o / 8) % 8 == 7));
        assert!(
            (1..=RECORDS).all(|k| others_wrong[k] < base[k]),
            "{others_wrong:?}"
        );
    }
}
