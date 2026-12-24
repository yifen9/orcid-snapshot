use super::*;
use crate::evidence::decode;
use arrow_array::types::{UInt8Type, UInt16Type, UInt32Type, UInt64Type};

const PWU: [&str; 9] = [
    "orcid",
    "work_id",
    "year",
    "work_type",
    "n_authors",
    "rank",
    "position",
    "openalex",
    "orcid_doi",
];
const COUNTS: [&str; 7] = [
    "works",
    "single_author_works",
    "first_author_works",
    "last_author_works",
    "attributed_works",
    "topic_works",
    "share_sum",
];
const TEXT: [(&str, &str); 1] = [("summary.json", "union_summary.json")];

fn files(o: &Options, name: &str) -> Result<Vec<PathBuf>> {
    parts(&o.union.join(name))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pw {
    pub code: u64,
    pub year: u16,
    pub work: u64,
    pub kind: u8,
    pub n: u16,
    pub rank: Option<u16>,
    pub position: Option<u8>,
    pub openalex: bool,
    pub orcid_doi: bool,
}

fn kinds_of(o: &Options) -> Result<Vec<String>> {
    let mut kinds = std::collections::BTreeSet::new();
    scan(
        &files(o, "person_works_union")?,
        &["work_type"],
        |b| {
            Ok(str_col(&b, "work_type")?
                .iter()
                .flatten()
                .map(str::to_string)
                .collect::<std::collections::BTreeSet<String>>())
        },
        |k| {
            kinds.extend(k);
            Ok(())
        },
    )?;
    Ok(kinds.into_iter().collect())
}

type Attr = (u64, u8, u16);

fn shrink(v: &mut Vec<Attr>) {
    v.par_sort_unstable();
    v.dedup();
}

pub fn work_attrs(rows: Vec<Vec<Attr>>) -> Result<Vec<Attr>> {
    let mut all: Vec<Attr> = Vec::new();
    for mut r in rows {
        all.append(&mut r);
        if all.len() >= GROUP << 3 {
            shrink(&mut all);
        }
    }
    shrink(&mut all);
    if let Some(w) = all.windows(2).find(|w| w[0].0 == w[1].0) {
        bail!("work {} has two types or author counts", w[0].0);
    }
    Ok(all)
}

fn works_ready(o: &Options, log: &Log, kinds: &[String]) -> Result<Vec<u64>> {
    let path = file_path(&o.out, "union_works");
    if path.exists() {
        let b = load_all(&[path], &["work_id"])?;
        return Ok(prim::<UInt64Type>(&b, "work_id")?.values().to_vec());
    }
    let list: Vec<&str> = kinds.iter().map(|x| x.as_str()).collect();
    let mut rows = Vec::new();
    scan(
        &files(o, "person_works_union")?,
        &["work_id", "work_type", "n_authors"],
        |b| {
            let w = prim::<UInt64Type>(&b, "work_id")?;
            let t = str_col(&b, "work_type")?;
            let n = prim::<UInt16Type>(&b, "n_authors")?;
            let mut v: Vec<Attr> = (0..b.num_rows())
                .map(|i| Ok((w.value(i), index(&list, t.value(i))?, n.value(i))))
                .collect::<Result<_>>()?;
            v.sort_unstable();
            v.dedup();
            Ok(v)
        },
        |v| {
            rows.push(v);
            if rows.len() >= 64 {
                let merged = work_attrs(std::mem::take(&mut rows))?;
                rows.push(merged);
            }
            Ok(())
        },
    )?;
    let attrs = work_attrs(rows)?;
    log.line(&format!(
        "{} works, {} work types",
        attrs.len(),
        kinds.len()
    ));
    let mut ws = Sink::new(&path, &works_cols(), BIG)?;
    ws.push(vec![
        u64a(attrs.iter().map(|a| Some(a.0)).collect()),
        Arc::new(StringArray::from(
            attrs
                .iter()
                .map(|a| Some(list[a.1 as usize]))
                .collect::<Vec<_>>(),
        )),
        u16a(attrs.iter().map(|a| Some(a.2)).collect()),
    ])?;
    ws.finish()?;
    Ok(attrs.into_iter().map(|a| a.0).collect())
}

fn pw_rows(b: &RecordBatch, s: usize, list: &[&str]) -> Result<Vec<Pw>> {
    let c = codes(b)?;
    let w = prim::<UInt64Type>(b, "work_id")?;
    let y = prim::<UInt16Type>(b, "year")?;
    let t = str_col(b, "work_type")?;
    let n = prim::<UInt16Type>(b, "n_authors")?;
    let r = prim::<UInt16Type>(b, "rank")?;
    let p = prim::<UInt8Type>(b, "position")?;
    let oa = bools(b, "openalex")?;
    let od = bools(b, "orcid_doi")?;
    (0..b.num_rows())
        .filter(|&i| shard(c[i]) == s)
        .map(|i| {
            Ok(Pw {
                code: c[i],
                year: y.value(i),
                work: w.value(i),
                kind: index(list, t.value(i))?,
                n: n.value(i),
                rank: opt(r, i),
                position: opt(p, i),
                openalex: oa.value(i),
                orcid_doi: od.value(i),
            })
        })
        .collect()
}

fn load_pwu(o: &Options, s: usize, kinds: &[String]) -> Result<Vec<Pw>> {
    let list: Vec<&str> = kinds.iter().map(|x| x.as_str()).collect();
    let mut out = Vec::new();
    scan(
        &files(o, "person_works_union")?,
        &PWU,
        |b| pw_rows(&b, s, &list),
        |v| {
            out.extend(v);
            Ok(())
        },
    )?;
    Ok(out)
}

pub struct Years {
    pub keys: Vec<(u64, u16)>,
    pub counts: Vec<[u32; 6]>,
    pub share: Vec<f64>,
    pub topic_share: Vec<f64>,
}

fn load_years(o: &Options, s: usize) -> Result<Years> {
    let mut y = Years {
        keys: Vec::new(),
        counts: Vec::new(),
        share: Vec::new(),
        topic_share: Vec::new(),
    };
    let mut cols = vec!["orcid", "year"];
    cols.extend(COUNTS);
    cols.push("topic_share_sum");
    let b = load_shard(&files(o, "person_years")?, &cols, s)?;
    let c = codes(&b)?;
    let yr = prim::<UInt16Type>(&b, "year")?;
    let cs: Vec<&PrimitiveArray<UInt32Type>> = COUNTS[..6]
        .iter()
        .map(|n| prim::<UInt32Type>(&b, n))
        .collect::<Result<_>>()?;
    let sh = prim::<Float64Type>(&b, "share_sum")?;
    let ts = prim::<Float64Type>(&b, "topic_share_sum")?;
    for (i, &ci) in c.iter().enumerate() {
        y.keys.push((ci, yr.value(i)));
        y.counts.push(std::array::from_fn(|k| cs[k].value(i)));
        y.share.push(sh.value(i));
        y.topic_share.push(ts.value(i));
    }
    Ok(y)
}

pub struct Topics {
    pub runs: Vec<((u64, u16), usize)>,
    pub topic: Vec<u16>,
    pub weight: Vec<f64>,
}

type Run = ((u64, u16), usize);

fn topic_rows(b: &RecordBatch, s: usize) -> Result<(Vec<Run>, Vec<u16>, Vec<f64>)> {
    let c = codes(b)?;
    let y = prim::<UInt16Type>(b, "year")?;
    let tp = prim::<UInt16Type>(b, "topic_id")?;
    let w = prim::<Float64Type>(b, "weight")?;
    let mut runs: Vec<Run> = Vec::new();
    let (mut a, mut x) = (Vec::new(), Vec::new());
    for i in (0..b.num_rows()).filter(|&i| shard(c[i]) == s) {
        let k = (c[i], y.value(i));
        match runs.last_mut() {
            Some(r) if r.0 == k => r.1 += 1,
            _ => runs.push((k, 1)),
        }
        a.push(tp.value(i));
        x.push(w.value(i));
    }
    Ok((runs, a, x))
}

fn merge_runs(all: &mut Vec<Run>, runs: Vec<Run>) {
    for r in runs {
        match all.last_mut() {
            Some(l) if l.0 == r.0 => l.1 += r.1,
            _ => all.push(r),
        }
    }
}

fn load_topics(o: &Options, s: usize) -> Result<Topics> {
    let mut t = Topics {
        runs: Vec::new(),
        topic: Vec::new(),
        weight: Vec::new(),
    };
    scan(
        &files(o, "person_year_topics")?,
        &["orcid", "year", "topic_id", "weight"],
        |b| topic_rows(&b, s),
        |(runs, a, x)| {
            merge_runs(&mut t.runs, runs);
            t.topic.extend(a);
            t.weight.extend(x);
            Ok(())
        },
    )?;
    Ok(t)
}

fn load_first(o: &Options, s: usize) -> Result<(Vec<u64>, Vec<u16>, Vec<bool>)> {
    let b = load_shard(
        &files(o, "person_first_year")?,
        &["orcid", "first_year", "censored"],
        s,
    )?;
    let c = codes(&b)?;
    let f = prim::<UInt16Type>(&b, "first_year")?.values().to_vec();
    let z = bools(&b, "censored")?;
    Ok((c, f, (0..b.num_rows()).map(|i| z.value(i)).collect()))
}

pub fn distinct_years(rows: &[Pw]) -> Vec<(u64, u16)> {
    let mut out: Vec<(u64, u16)> = Vec::new();
    for r in rows {
        if out.last() != Some(&(r.code, r.year)) {
            out.push((r.code, r.year));
        }
    }
    out
}

pub fn distinct_persons(rows: &[Pw]) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for r in rows {
        if out.last() != Some(&r.code) {
            out.push(r.code);
        }
    }
    out
}

pub fn topic_counts(keys: &[(u64, u16)], runs: &[((u64, u16), usize)]) -> Result<Vec<u16>> {
    let mut j = 0;
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        if j < runs.len() && runs[j].0 == *k {
            out.push(u16::try_from(runs[j].1)?);
            j += 1;
        } else {
            out.push(0);
        }
    }
    if j != runs.len() {
        bail!(
            "person_year_topics run {j} of {} has no person_years row",
            runs.len()
        );
    }
    Ok(out)
}

fn pwu_cols() -> Vec<Col> {
    let same = "as in the source";
    vec![
        col(
            "orcid",
            DataType::UInt64,
            Enc::Delta,
            19,
            "ORCID code, see conventions.orcid_code",
        ),
        col("year", DataType::UInt16, Enc::Plain, 19, same),
        col(
            "work",
            DataType::UInt32,
            Enc::Delta,
            19,
            "row index into union_works.parquet; work_id, work_type and n_authors are that row's",
        ),
        col("rank", DataType::UInt16, Enc::Plain, 19, same),
        col("position", DataType::UInt8, Enc::Dict, 19, same),
        col("openalex", DataType::Boolean, Enc::Dict, 19, same),
        col("orcid_doi", DataType::Boolean, Enc::Dict, 19, same),
    ]
}

fn works_cols() -> Vec<Col> {
    vec![
        col(
            "work_id",
            DataType::UInt64,
            Enc::Delta,
            19,
            "ascending, distinct",
        ),
        col(
            "work_type",
            DataType::Utf8,
            Enc::Dict,
            19,
            "constant per work in the source",
        ),
        col(
            "n_authors",
            DataType::UInt16,
            Enc::Plain,
            22,
            "constant per work in the source",
        ),
    ]
}

fn years_cols() -> Vec<Col> {
    let same = "as in the source";
    vec![
        col("works", DataType::UInt32, Enc::Dict, 22, same),
        col(
            "single_author_works",
            DataType::UInt32,
            Enc::Plain,
            22,
            same,
        ),
        col("first_author_works", DataType::UInt32, Enc::Dict, 22, same),
        col("last_author_works", DataType::UInt32, Enc::Plain, 22, same),
        col("attributed_works", DataType::UInt32, Enc::Dict, 22, same),
        col("topic_works", DataType::UInt32, Enc::Dict, 19, same),
        col("share_sum", DataType::Float32, Enc::Plain, 22, "rounded"),
        col(
            "topic_share_sum",
            DataType::Float32,
            Enc::Plain,
            22,
            "rounded",
        ),
        col(
            "n_topics",
            DataType::UInt16,
            Enc::Plain,
            22,
            "new: number of person_year_topics rows of this person-year",
        ),
    ]
}

fn pyt_cols() -> Vec<Col> {
    vec![
        col(
            "topic_id",
            DataType::UInt16,
            Enc::Plain,
            22,
            "as in the source",
        ),
        col("weight", DataType::Float32, Enc::Plain, 22, "rounded"),
    ]
}

fn first_cols() -> Vec<Col> {
    vec![
        col(
            "first_year",
            DataType::UInt16,
            Enc::Dict,
            19,
            "as in the source",
        ),
        col(
            "censored",
            DataType::Boolean,
            Enc::Dict,
            22,
            "as in the source",
        ),
    ]
}

fn wt_cols() -> Vec<Col> {
    vec![
        col(
            "work_id",
            DataType::UInt64,
            Enc::Delta,
            19,
            "as in the source",
        ),
        col(
            "topic_id",
            DataType::UInt16,
            Enc::Plain,
            19,
            "as in the source",
        ),
        col(
            "count",
            DataType::UInt32,
            Enc::Plain,
            19,
            "as in the source",
        ),
        col(
            "total",
            DataType::UInt32,
            Enc::Plain,
            19,
            "as in the source",
        ),
    ]
}

type Wt = (u64, u16, u32, u32);

fn load_work_topics(o: &Options) -> Result<Vec<Wt>> {
    let b = load_all(
        &files(o, "work_topics")?,
        &["work_id", "topic_id", "count", "total"],
    )?;
    let w = prim::<UInt64Type>(&b, "work_id")?;
    let t = prim::<UInt16Type>(&b, "topic_id")?;
    let c = prim::<UInt32Type>(&b, "count")?;
    let n = prim::<UInt32Type>(&b, "total")?;
    let mut v: Vec<Wt> = (0..b.num_rows())
        .map(|i| (w.value(i), t.value(i), c.value(i), n.value(i)))
        .collect();
    v.sort_unstable();
    Ok(v)
}

pub fn pack(o: &Options, log: &Log) -> Result<Value> {
    let kinds = kinds_of(o)?;
    let works = works_ready(o, log, &kinds)?;
    let pt = Table::new("person_works_union", pwu_cols(), HUGE, false);
    let yt = Table::new("person_years", years_cols(), BIG, false);
    let ft = Table::new("person_first_year", first_cols(), BIG, false);
    let tt = Table::new("person_year_topics", pyt_cols(), BIG, true);
    let notes = shards(
        o,
        log,
        "union",
        |s| {
            let rows = load_pwu(o, s, &kinds)?;
            let work: Vec<Option<u32>> = rows
                .par_iter()
                .map(|r| {
                    works
                        .binary_search(&r.work)
                        .map(|w| Some(w as u32))
                        .map_err(|_| anyhow::anyhow!("work {} missing", r.work))
                })
                .collect::<Result<_>>()?;
            let y = load_years(o, s)?;
            if y.keys != distinct_years(&rows) {
                bail!("person_years shard {s} does not follow person_works_union");
            }
            let t = load_topics(o, s)?;
            let nt = topic_counts(&y.keys, &t.runs)?;
            let (fcodes, fy, fz) = load_first(o, s)?;
            if fcodes != distinct_persons(&rows) {
                bail!("person_first_year shard {s} does not follow person_works_union");
            }
            let mut ps = pt.sink(o, s)?;
            ps.push(vec![
                u64a(rows.iter().map(|r| Some(r.code)).collect()),
                u16a(rows.iter().map(|r| Some(r.year)).collect()),
                u32a(work),
                u16a(rows.iter().map(|r| r.rank).collect()),
                u8a(rows.iter().map(|r| r.position).collect()),
                boola(rows.iter().map(|r| Some(r.openalex)).collect()),
                boola(rows.iter().map(|r| Some(r.orcid_doi)).collect()),
            ])?;
            let pw = ps.finish()?;
            let mut ya: Vec<ArrayRef> = (0..6)
                .map(|k| u32a(y.counts.iter().map(|c| Some(c[k])).collect()))
                .collect();
            ya.push(f32a(y.share.iter().map(|&v| Some(r14(v))).collect()));
            ya.push(f32a(y.topic_share.iter().map(|&v| Some(r14(v))).collect()));
            ya.push(u16a(nt.into_iter().map(Some).collect()));
            let mut ys = yt.sink(o, s)?;
            ys.push(ya)?;
            let yw = ys.finish()?;
            let mut fs = ft.sink(o, s)?;
            fs.push(vec![
                u16a(fy.into_iter().map(Some).collect()),
                boola(fz.into_iter().map(Some).collect()),
            ])?;
            let fw = fs.finish()?;
            let mut ts = tt.sink(o, s)?;
            ts.push(vec![
                u16a(t.topic.iter().map(|&v| Some(v)).collect()),
                f32a(t.weight.iter().map(|&v| Some(r14(v))).collect()),
            ])?;
            let tw = ts.finish()?;
            log.line(&format!(
                "union shard {s}: {} rows, {} person-years, {} topic rows",
                rows.len(),
                y.keys.len(),
                t.topic.len()
            ));
            Ok(json!({"rows": rows_note(&[(&pt, &pw), (&yt, &yw), (&ft, &fw), (&tt, &tw)])}))
        },
        |_| Ok(()),
    )?;
    let pw = assemble(o, log, &pt, &notes)?;
    let yw = assemble(o, log, &yt, &notes)?;
    let fw = assemble(o, log, &ft, &notes)?;
    let tw = assemble(o, log, &tt, &notes)?;
    let ww = written(&file_path(&o.out, "union_works"))?;
    let wtc = wt_cols();
    let wpath = file_path(&o.out, "work_topics");
    if !wpath.exists() {
        let wt = load_work_topics(o)?;
        let mut wts = Sink::new(&wpath, &wtc, BIG)?;
        wts.push(vec![
            u64a(wt.iter().map(|x| Some(x.0)).collect()),
            u16a(wt.iter().map(|x| Some(x.1)).collect()),
            u32a(wt.iter().map(|x| Some(x.2)).collect()),
            u32a(wt.iter().map(|x| Some(x.3)).collect()),
        ])?;
        wts.finish()?;
    }
    let wtw = written(&wpath)?;
    let mut text = Vec::new();
    for (from, to) in TEXT {
        let dst = o.out.join(to);
        if !dst.exists() {
            write_bytes(&dst, &portable(o, &o.union.join(from))?)?;
        }
        text.push(json!({"file": to, "source": format!("union/{from}"), "bytes": std::fs::metadata(&dst)?.len(), "decode": format!("the source bytes, except that {}", crate::pack::portable_rule(&o.roots))}));
    }
    Ok(json!([
        doc("person_works_union", "union/person_works_union/*.parquet", &pw, &pt.cols, HUGE, "orcid stored; work_id, work_type, n_authors through union_works.parquet", json!({})),
        doc("union_works", "distinct work_id of union/person_works_union", &[ww], &works_cols(), BIG, "row index is the code used by person_works_union.work", json!({})),
        doc("person_years", "union/person_years/*.parquet", &yw, &yt.cols, BIG,
            "no key columns: within a shard the person_works_union rows of each orcid, and within it of each year, are contiguous, and row i belongs to the i-th run of equal (orcid, year) in row order", json!({})),
        doc("person_year_topics", "union/person_year_topics/*.parquet", &tw, &tt.cols, BIG,
            "no key columns: in each shard, person_years row i owns the next n_topics[i] rows and gives their orcid and year", json!({})),
        doc("person_first_year", "union/person_first_year/*.parquet", &fw, &ft.cols, BIG,
            "no key columns: within a shard the person_works_union rows of each orcid are contiguous, and row i belongs to the i-th run of equal orcid in row order", json!({})),
        doc("work_topics", "union/work_topics/*.parquet", &[wtw], &wtc, BIG, "sorted by (work_id, topic_id), unique; the source's file split carries no meaning", json!({})),
        {"table": "union_text", "files": text},
    ]))
}

struct Works<'a> {
    id: &'a [u64],
    kind: &'a [u8],
    n: &'a [u16],
}

fn check_pw(
    pr: &mut Report,
    pb: &RecordBatch,
    rows: &[Pw],
    s: usize,
    w: &Works,
    keys: &mut Vec<(u64, u16)>,
    persons: &mut Vec<u64>,
) -> Result<()> {
    let c = prim::<UInt64Type>(pb, "orcid")?;
    let yy = prim::<UInt16Type>(pb, "year")?;
    let wi = prim::<UInt32Type>(pb, "work")?;
    let rk = prim::<UInt16Type>(pb, "rank")?;
    let ps = prim::<UInt8Type>(pb, "position")?;
    let oa = bools(pb, "openalex")?;
    let od = bools(pb, "orcid_doi")?;
    let dec: Vec<Pw> = (0..pb.num_rows())
        .map(|i| {
            let k = wi.value(i) as usize;
            Pw {
                code: c.value(i),
                year: yy.value(i),
                work: w.id.get(k).copied().unwrap_or(NONE),
                kind: w.kind.get(k).copied().unwrap_or(u8::MAX),
                n: w.n.get(k).copied().unwrap_or(0),
                rank: opt(rk, i),
                position: opt(ps, i),
                openalex: oa.value(i),
                orcid_doi: od.value(i),
            }
        })
        .collect();
    pr.source_rows += rows.len() as u64;
    pr.package_rows += dec.len() as u64;
    pr.exact(
        "orcid",
        dec.iter().map(|r| decode(r.code)),
        rows.iter().map(|r| decode(r.code)),
    );
    pr.exact(
        "shard",
        dec.iter().map(|r| shard(r.code)),
        dec.iter().map(|_| s),
    );
    pr.exact(
        "year",
        dec.iter().map(|r| r.year),
        rows.iter().map(|r| r.year),
    );
    pr.exact(
        "work_id",
        dec.iter().map(|r| r.work),
        rows.iter().map(|r| r.work),
    );
    pr.exact(
        "work_type",
        dec.iter().map(|r| r.kind),
        rows.iter().map(|r| r.kind),
    );
    pr.exact(
        "n_authors",
        dec.iter().map(|r| r.n),
        rows.iter().map(|r| r.n),
    );
    pr.exact(
        "rank",
        dec.iter().map(|r| r.rank),
        rows.iter().map(|r| r.rank),
    );
    pr.exact(
        "position",
        dec.iter().map(|r| r.position),
        rows.iter().map(|r| r.position),
    );
    pr.exact(
        "openalex",
        dec.iter().map(|r| r.openalex),
        rows.iter().map(|r| r.openalex),
    );
    pr.exact(
        "orcid_doi",
        dec.iter().map(|r| r.orcid_doi),
        rows.iter().map(|r| r.orcid_doi),
    );
    for r in &dec {
        if keys.last() != Some(&(r.code, r.year)) {
            keys.push((r.code, r.year));
        }
        if persons.last() != Some(&r.code) {
            persons.push(r.code);
        }
    }
    Ok(())
}

pub struct Sums<'a> {
    nt: &'a [u16],
    next: usize,
    need: usize,
    acc: f64,
    out: Acc,
}

impl<'a> Sums<'a> {
    pub fn new(nt: &'a [u16]) -> Self {
        Self {
            nt,
            next: 0,
            need: 0,
            acc: 0.0,
            out: Acc::default(),
        }
    }

    pub fn feed(&mut self, x: f64) {
        if self.need == 0 {
            while self.next < self.nt.len() && self.nt[self.next] == 0 {
                self.next += 1;
            }
            let Some(&n) = self.nt.get(self.next) else {
                return;
            };
            self.need = usize::from(n);
            self.next += 1;
            self.acc = 0.0;
        }
        self.acc += x;
        self.need -= 1;
        if self.need == 0 {
            self.out.dev(self.acc - 1.0, SUM);
        }
    }

    pub fn finish(mut self) -> Acc {
        if self.need > 0 {
            self.out.dev(self.acc - 1.0, SUM);
        }
        for &n in &self.nt[self.next..] {
            if n > 0 {
                self.out.dev(-1.0, SUM);
            }
        }
        self.out
    }
}

fn check_topics(
    tr: &mut Report,
    sums: &mut Sums,
    tb: &RecordBatch,
    topic: &[u16],
    weight: &[f64],
) -> Result<()> {
    tr.package_rows += tb.num_rows() as u64;
    tr.exact(
        "topic_id",
        prim::<UInt16Type>(tb, "topic_id")?.values().iter().copied(),
        topic.iter().copied(),
    );
    let dw = prim::<Float32Type>(tb, "weight")?.values();
    for &x in dw.iter() {
        sums.feed(f64::from(x));
    }
    tr.rounded(
        "weight",
        dw.iter().map(|&x| Some(f64::from(x))),
        weight.iter().map(|&v| Some(v)),
    );
    Ok(())
}

pub fn verify(o: &Options, log: &Log) -> Result<Vec<Report>> {
    let kinds = kinds_of(o)?;
    let list: Vec<&str> = kinds.iter().map(|x| x.as_str()).collect();
    let (mut wid, mut wn, mut wk) = (Vec::new(), Vec::new(), Vec::new());
    let mut works = Reader::new(
        vec![file_path(&o.out, "union_works")],
        &["work_id", "work_type", "n_authors"],
    )?;
    while let Some(b) = works.next_batch()? {
        wid.extend_from_slice(prim::<UInt64Type>(&b, "work_id")?.values());
        wn.extend_from_slice(prim::<UInt16Type>(&b, "n_authors")?.values());
        let t = str_col(&b, "work_type")?;
        for i in 0..b.num_rows() {
            wk.push(index(&list, t.value(i))?);
        }
    }
    let lookup = Works {
        id: &wid,
        kind: &wk,
        n: &wn,
    };
    let mut pr = Report::new("person_works_union");
    let mut yr = Report::new("person_years");
    let mut tr = Report::new("person_year_topics");
    let mut fr = Report::new("person_first_year");
    pr.fact(
        "works_ascending_distinct",
        wid.windows(2).all(|w| w[0] < w[1]),
    );
    let counts = super::topic::package_counts(&file_path(&o.out, "person_works_union"))?;
    let mut pwu = Reader::new(
        vec![file_path(&o.out, "person_works_union")],
        &[
            "orcid",
            "year",
            "work",
            "rank",
            "position",
            "openalex",
            "orcid_doi",
        ],
    )?;
    covered(&mut pr, &files(o, "person_works_union")?, &PWU, &[])?;
    let mut ycols = vec!["orcid", "year", "topic_share_sum"];
    ycols.extend(COUNTS);
    covered(&mut yr, &files(o, "person_years")?, &ycols, &[])?;
    covered(
        &mut tr,
        &files(o, "person_year_topics")?,
        &["orcid", "year", "topic_id", "weight"],
        &[],
    )?;
    covered(
        &mut fr,
        &files(o, "person_first_year")?,
        &["orcid", "first_year", "censored"],
        &[],
    )?;
    let yn: Vec<String> = years_cols().iter().map(|c| c.name.clone()).collect();
    let mut years = Reader::new(
        vec![file_path(&o.out, "person_years")],
        &yn.iter().map(|x| x.as_str()).collect::<Vec<_>>(),
    )?;
    let mut first = Reader::new(
        vec![file_path(&o.out, "person_first_year")],
        &["first_year", "censored"],
    )?;
    for (s, &n) in counts.iter().enumerate() {
        let mut source = Pull::new(&files(o, "person_works_union")?, &PWU, |b| {
            pw_rows(&b, s, &list)
        })?;
        let mut left = n;
        let mut keys: Vec<(u64, u16)> = Vec::new();
        let mut persons: Vec<u64> = Vec::new();
        while let Some(rows) = source.next()? {
            let k = rows.len().min(left);
            left -= k;
            let pb = pwu.take(k)?;
            check_pw(&mut pr, &pb, &rows, s, &lookup, &mut keys, &mut persons)?;
        }
        if left > 0 {
            let pb = pwu.take(left)?;
            check_pw(&mut pr, &pb, &[], s, &lookup, &mut keys, &mut persons)?;
        }
        let y = load_years(o, s)?;
        let yb = years.take(keys.len())?;
        yr.source_rows += y.keys.len() as u64;
        yr.package_rows += yb.num_rows() as u64;
        yr.exact("orcid_year", keys.iter().copied(), y.keys.iter().copied());
        for (k, name) in COUNTS[..6].iter().enumerate() {
            yr.exact(
                name,
                prim::<UInt32Type>(&yb, name)?.values().iter().copied(),
                y.counts.iter().map(|c| c[k]),
            );
        }
        yr.rounded(
            "share_sum",
            f32s_of(any_col(&yb, "share_sum")?)?,
            y.share.iter().map(|&v| Some(v)),
        );
        yr.rounded(
            "topic_share_sum",
            f32s_of(any_col(&yb, "topic_share_sum")?)?,
            y.topic_share.iter().map(|&v| Some(v)),
        );
        let nt: Vec<u16> = prim::<UInt16Type>(&yb, "n_topics")?.values().to_vec();
        let mut topics = Pull::new(
            &files(o, "person_year_topics")?,
            &["orcid", "year", "topic_id", "weight"],
            |b| topic_rows(&b, s),
        )?;
        let mut tb = Reader::new(
            vec![shard_path(&o.out, "person_year_topics", s)],
            &["topic_id", "weight"],
        )?;
        let mut runs: Vec<Run> = Vec::new();
        let mut sums = Sums::new(&nt);
        while let Some((r, a, x)) = topics.next()? {
            merge_runs(&mut runs, r);
            let b = tb.take_some(a.len())?;
            tr.source_rows += a.len() as u64;
            check_topics(&mut tr, &mut sums, &b, &a, &x)?;
        }
        while let Some(b) = tb.next_batch()? {
            check_topics(&mut tr, &mut sums, &b, &[], &[])?;
        }
        let src_nt = topic_counts(&y.keys, &runs).unwrap_or_default();
        yr.exact("n_topics", nt.iter().copied(), src_nt.iter().copied());
        let dr: Vec<Run> = keys
            .iter()
            .zip(&nt)
            .filter(|x| *x.1 > 0)
            .map(|(k, &n)| (*k, n as usize))
            .collect();
        tr.exact("orcid_year_runs", dr, runs.iter().copied());
        tr.put("sum_weight", SUMS, sums.finish());
        let (fcodes, fy, fz) = load_first(o, s)?;
        let fb = first.take(persons.len())?;
        fr.source_rows += fcodes.len() as u64;
        fr.package_rows += fb.num_rows() as u64;
        fr.exact("orcid", persons.iter().copied(), fcodes.iter().copied());
        fr.exact(
            "first_year",
            prim::<UInt16Type>(&fb, "first_year")?
                .values()
                .iter()
                .copied(),
            fy.iter().copied(),
        );
        let z = bools(&fb, "censored")?;
        fr.exact(
            "censored",
            (0..fb.num_rows()).map(|i| z.value(i)),
            fz.iter().copied(),
        );
        log.line(&format!("verified union shard {s}"));
    }
    pr.fact("package_fully_read", pwu.done()?);
    yr.fact("package_fully_read", years.done()?);
    fr.fact("package_fully_read", first.done()?);
    let mut wr = Report::new("work_topics");
    let src_wt = load_work_topics(o)?;
    let b = load_all(
        &[file_path(&o.out, "work_topics")],
        &["work_id", "topic_id", "count", "total"],
    )?;
    let w = prim::<UInt64Type>(&b, "work_id")?;
    let t = prim::<UInt16Type>(&b, "topic_id")?;
    let c = prim::<UInt32Type>(&b, "count")?;
    let n = prim::<UInt32Type>(&b, "total")?;
    wr.source_rows = src_wt.len() as u64;
    wr.package_rows = b.num_rows() as u64;
    wr.exact(
        "rows_as_sorted_multiset",
        (0..b.num_rows()).map(|i| (w.value(i), t.value(i), c.value(i), n.value(i))),
        src_wt.iter().copied(),
    );
    let mut xr = Report::new("union_text");
    for (from, to) in TEXT {
        let a = portable(o, &o.union.join(from))?;
        let b = std::fs::read(o.out.join(to))?;
        xr.fact(to, a == b);
        xr.source_rows += 1;
        xr.package_rows += 1;
        xr.source_bytes += a.len() as u64;
        xr.package_bytes += b.len() as u64;
    }
    pr.source_bytes = bytes_of(&files(o, "person_works_union")?);
    pr.package_bytes = bytes_of(&[
        file_path(&o.out, "person_works_union"),
        file_path(&o.out, "union_works"),
    ]);
    yr.source_bytes = bytes_of(&files(o, "person_years")?);
    yr.package_bytes = bytes_of(&[file_path(&o.out, "person_years")]);
    tr.source_bytes = bytes_of(&files(o, "person_year_topics")?);
    tr.package_bytes = bytes_of(
        &(0..SHARDS)
            .map(|s| shard_path(&o.out, "person_year_topics", s))
            .collect::<Vec<_>>(),
    );
    fr.source_bytes = bytes_of(&files(o, "person_first_year")?);
    fr.package_bytes = bytes_of(&[file_path(&o.out, "person_first_year")]);
    wr.source_bytes = bytes_of(&files(o, "work_topics")?);
    wr.package_bytes = bytes_of(&[file_path(&o.out, "work_topics")]);
    Ok(vec![pr, yr, tr, fr, wr, xr])
}
