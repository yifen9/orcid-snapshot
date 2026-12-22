use super::org::org_affiliations;
use super::*;
use crate::evidence::decode;
use crate::mention::SECTIONS;
use arrow_array::FixedSizeListArray;
use arrow_array::types::{UInt8Type, UInt16Type, UInt32Type, UInt64Type};
use arrow_select::take::take;
use std::collections::HashMap;

pub type Tkey = (u64, u64, u8);
pub type Runs = Vec<(Tkey, usize)>;
pub type Spans = Vec<(Tkey, usize, usize)>;
pub type Parts<R> = Vec<(Runs, Vec<R>)>;

const WIDTH: usize = 26;
const BIN_SRC: [&str; 8] = [
    "orcid",
    "put_code",
    "section",
    "measure",
    "bin",
    "measured",
    "p",
    "p_internal",
];
const TCAND_SRC: [&str; 7] = [
    "orcid",
    "put_code",
    "section",
    "rank",
    "topic_id",
    "p",
    "p_internal",
];
const BINS: usize = 8;

const TOPIC_M: [&str; 13] = [
    "orcid",
    "put_code",
    "section",
    "fold",
    "holdout",
    "window_start",
    "window_end",
    "undated",
    "n_eff",
    "works",
    "evidence",
    "fields",
    "fields_internal",
];
const TOPIC_PLAIN: [&str; 8] = [
    "fold",
    "holdout",
    "window_start",
    "window_end",
    "undated",
    "n_eff",
    "works",
    "evidence",
];
const ROLE_M: [&str; 17] = [
    "orcid",
    "put_code",
    "section",
    "role_id",
    "fold",
    "holdout",
    "start_year",
    "end_year",
    "first_year",
    "censored",
    "active_years",
    "career_age",
    "multi_author_works",
    "first_author_share",
    "last_author_share",
    "output_per_year",
    "education_gap",
];
const ROLE_PLAIN: [&str; 11] = [
    "role_id",
    "fold",
    "holdout",
    "start_year",
    "end_year",
    "first_year",
    "censored",
    "active_years",
    "career_age",
    "multi_author_works",
    "education_gap",
];
const ROLE_FLOAT: [&str; 3] = ["first_author_share", "last_author_share", "output_per_year"];

fn src(o: &Options, name: &str) -> PathBuf {
    o.align.join(format!("{name}.parquet"))
}

pub fn tkeys(b: &RecordBatch) -> Result<Vec<Tkey>> {
    let c = codes(b)?;
    let p = prim::<UInt64Type>(b, "put_code")?;
    let s = str_col(b, "section")?;
    (0..b.num_rows())
        .map(|i| {
            Ok((
                c[i],
                opt(p, i).unwrap_or(NONE),
                index(&SECTIONS, s.value(i))?,
            ))
        })
        .collect()
}

pub fn permutation(aff: &[Tkey], keys: &[Tkey]) -> Result<Vec<u32>> {
    if aff.len() != keys.len() {
        bail!(
            "{} affiliation mentions against {} rows",
            aff.len(),
            keys.len()
        );
    }
    let map: HashMap<Tkey, u32> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (*k, i as u32))
        .collect();
    if map.len() != keys.len() {
        bail!("duplicate mention keys");
    }
    aff.iter()
        .map(|k| {
            map.get(k)
                .copied()
                .with_context(|| format!("no row for affiliation {k:?}"))
        })
        .collect()
}

fn reorder(b: &RecordBatch, names: &[&str], perm: &[u32]) -> Result<Vec<ArrayRef>> {
    let idx = UInt32Array::from(perm.to_vec());
    names
        .iter()
        .map(|n| Ok(take(any_col(b, n)?.as_ref(), &idx, None)?))
        .collect()
}

fn fields(b: &RecordBatch, name: &str) -> Result<Vec<f32>> {
    let l = any_col(b, name)?
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .with_context(|| format!("{name} is not a fixed list"))?;
    if l.value_length() as usize != WIDTH {
        bail!("{name} has width {}", l.value_length());
    }
    let v = l
        .values()
        .as_any()
        .downcast_ref::<PrimitiveArray<Float32Type>>()
        .context("fields are not f32")?;
    let off = l.offset() * WIDTH;
    Ok(v.values()[off..off + l.len() * WIDTH].to_vec())
}

#[derive(Clone, Copy, Debug)]
pub struct Trow {
    pub rank: u8,
    pub topic: Option<u16>,
    pub p: f32,
    pub pi: f32,
}

pub struct Tcands {
    pub runs: Spans,
    pub rows: Vec<Trow>,
}

pub fn group_runs<R>(parts: Parts<R>) -> (Spans, Vec<R>) {
    let mut runs: Spans = Vec::new();
    let mut rows = Vec::new();
    for (r, v) in parts {
        for (k, n) in r {
            match runs.last_mut() {
                Some(last) if last.0 == k => last.2 += n,
                _ => runs.push((k, 0, n)),
            }
        }
        rows.extend(v);
    }
    let mut start = 0;
    for r in &mut runs {
        r.1 = start;
        start += r.2;
    }
    (runs, rows)
}

fn key_runs(keys: &[Tkey], keep: &[bool]) -> Runs {
    let mut runs: Runs = Vec::new();
    for (k, &x) in keys.iter().zip(keep) {
        if !x {
            continue;
        }
        match runs.last_mut() {
            Some(last) if last.0 == *k => last.1 += 1,
            _ => runs.push((*k, 1)),
        }
    }
    runs
}

pub fn load_tcands(o: &Options, s: usize) -> Result<Tcands> {
    let mut parts = Vec::new();
    scan(
        &[src(o, "topic_candidates")],
        &TCAND_SRC,
        |b| {
            let k = tkeys(&b)?;
            let keep: Vec<bool> = k.iter().map(|x| shard(x.0) == s).collect();
            let rank = prim::<UInt8Type>(&b, "rank")?;
            let topic = prim::<UInt16Type>(&b, "topic_id")?;
            let p = prim::<Float32Type>(&b, "p")?;
            let pi = prim::<Float32Type>(&b, "p_internal")?;
            let rows: Vec<Trow> = (0..b.num_rows())
                .filter(|&i| keep[i])
                .map(|i| Trow {
                    rank: rank.value(i),
                    topic: opt(topic, i),
                    p: p.value(i),
                    pi: pi.value(i),
                })
                .collect();
            Ok((key_runs(&k, &keep), rows))
        },
        |x| {
            parts.push(x);
            Ok(())
        },
    )?;
    let (runs, rows) = group_runs(parts);
    Ok(Tcands { runs, rows })
}

fn topic_m_cols() -> Vec<Col> {
    let mut v = vec![
        col("fold", DataType::UInt8, Enc::Delta, 22, "as in the source"),
        col(
            "holdout",
            DataType::Boolean,
            Enc::Dict,
            19,
            "as in the source",
        ),
        col(
            "window_start",
            DataType::UInt16,
            Enc::Plain,
            19,
            "as in the source",
        ),
        col(
            "window_end",
            DataType::UInt16,
            Enc::Plain,
            19,
            "as in the source",
        ),
        col(
            "undated",
            DataType::Boolean,
            Enc::Dict,
            19,
            "as in the source",
        ),
        col("n_eff", DataType::UInt16, Enc::Dict, 19, "as in the source"),
        col(
            "works",
            DataType::UInt32,
            Enc::Plain,
            22,
            "as in the source",
        ),
        col(
            "evidence",
            DataType::UInt16,
            Enc::Plain,
            19,
            "as in the source",
        ),
    ];
    for k in 0..WIDTH {
        v.push(col(
            &format!("f{k:02}"),
            DataType::Float32,
            Enc::Bss,
            19,
            "fields[k], rounded",
        ));
    }
    for k in 0..WIDTH {
        v.push(col(
            &format!("fi{k:02}"),
            DataType::Float32,
            Enc::Bss,
            19,
            "fields_internal[k], rounded; in a row either all 26 are null, meaning fields_internal equals the decoded fields, or none is",
        ));
    }
    v
}

fn topic_c_cols() -> Vec<Col> {
    vec![
        col("rank", DataType::UInt8, Enc::Dict, 19, "as in the source"),
        col(
            "topic_id",
            DataType::UInt16,
            Enc::Plain,
            19,
            "as in the source; null marks the remainder row that ends every mention's segment",
        ),
        col(
            "p",
            DataType::Float32,
            Enc::Bss,
            19,
            "rounded; on the remainder row max(1 - sum of the segment's other p, 0)",
        ),
        col(
            "p_internal",
            DataType::Float32,
            Enc::Bss,
            19,
            "rounded; null means equal to this row's p; on the remainder row (topic_id null) a stored value is max(1 - sum of the segment's other decoded p_internal, 0), nulls replaced by p before the sum",
        ),
    ]
}

pub fn round_fields(f: &[f32]) -> Vec<f32> {
    f.iter().map(|&x| r14(f64::from(x))).collect()
}

pub fn segment(rows: &[Trow]) -> Result<(Vec<f32>, Vec<f32>)> {
    let n = rows.len();
    if n == 0 || rows[n - 1].topic.is_some() || rows[..n - 1].iter().any(|r| r.topic.is_none()) {
        bail!("a topic segment does not end in exactly one remainder row");
    }
    let mut p: Vec<f32> = rows[..n - 1].iter().map(|r| r14(f64::from(r.p))).collect();
    let mut pi: Vec<f32> = rows[..n - 1].iter().map(|r| r14(f64::from(r.pi))).collect();
    p.push(rest(p.iter().map(|&x| f64::from(x)).sum()));
    pi.push(rest(pi.iter().map(|&x| f64::from(x)).sum()));
    Ok((p, pi))
}

pub fn pack_topic(o: &Options, log: &Log) -> Result<Value> {
    let mt = Table::new("topic_mentions", topic_m_cols(), BIG, true);
    let ct = Table::new("topic_candidates", topic_c_cols(), HUGE, true);
    let notes = shards(
        o,
        log,
        "topic",
        |s| {
            let aff = org_affiliations(o, s)?;
            let m = load_shard(&[src(o, "topic_mentions")], &TOPIC_M, s)?;
            let k = tkeys(&m)?;
            let perm = permutation(&aff, &k)?;
            let c = load_tcands(o, s)?;
            if c.runs.len() != k.len() || c.runs.iter().zip(&k).any(|(r, x)| r.0 != *x) {
                bail!("topic candidate runs do not follow topic mentions in shard {s}");
            }
            let mut a = reorder(&m, &TOPIC_PLAIN, &perm)?;
            let f = fields(&m, "fields")?;
            let fi = fields(&m, "fields_internal")?;
            let mut fc: Vec<Vec<f32>> = (0..WIDTH).map(|_| Vec::with_capacity(k.len())).collect();
            let mut fic: Vec<Vec<Option<f32>>> =
                (0..WIDTH).map(|_| Vec::with_capacity(k.len())).collect();
            let (mut rank, mut topic, mut p, mut pi) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut fi_null = 0u64;
            for &j in &perm {
                let j = j as usize;
                let a1 = round_fields(&f[j * WIDTH..(j + 1) * WIDTH]);
                let a2 = round_fields(&fi[j * WIDTH..(j + 1) * WIDTH]);
                let eq = a1.iter().zip(&a2).all(|(x, y)| x.to_bits() == y.to_bits());
                fi_null += u64::from(eq);
                for w in 0..WIDTH {
                    fc[w].push(a1[w]);
                    fic[w].push((!eq).then_some(a2[w]));
                }
                let (_, start, n) = c.runs[j];
                let seg = &c.rows[start..start + n];
                let (sp, spi) = segment(seg)?;
                for (r, (x, y)) in seg.iter().zip(sp.into_iter().zip(spi)) {
                    rank.push(Some(r.rank));
                    topic.push(r.topic);
                    p.push(Some(x));
                    pi.push((x.to_bits() != y.to_bits()).then_some(y));
                }
            }
            a.extend(fc.into_iter().map(f32v));
            a.extend(fic.into_iter().map(f32a));
            let mut ms = mt.sink(o, s)?;
            ms.push(a)?;
            let mw = ms.finish()?;
            let mut cs = ct.sink(o, s)?;
            cs.push(vec![u8a(rank), u16a(topic), f32a(p), f32a(pi)])?;
            let cw = cs.finish()?;
            log.line(&format!(
                "topic shard {s}: {} mentions, {} candidates",
                k.len(),
                c.rows.len()
            ));
            Ok(
                json!({"rows": rows_note(&[(&mt, &mw), (&ct, &cw)]), "fields_internal_null_rows": fi_null}),
            )
        },
        |_| Ok(()),
    )?;
    let mw = assemble(o, log, &mt, &notes)?;
    let cw = assemble(o, log, &ct, &notes)?;
    Ok(json!([
        doc(
            "topic_mentions",
            "align/topic_mentions.parquet",
            &mw,
            &mt.cols,
            BIG,
            "no key columns: in each shard, row i is the i-th org_mentions row of that shard with table affiliations (code 0); orcid = decode_orcid(that row's orcid), put_code = that row's put_code, section = conventions.sections[that row's section]; fields = [f00..f25], fields_internal = [fi00..fi25], or fields when all fi are null",
            json!({"fields_internal_null_rows": note_sum(&notes, "fields_internal_null_rows"), "order": "org_mentions order, not the source's, which is by orcid, put_code, section"})
        ),
        doc(
            "topic_candidates",
            "align/topic_candidates.parquet",
            &cw,
            &ct.cols,
            HUGE,
            "no key columns: in each shard the rows split into segments, one per topic_mentions row in order, each ending at its row with topic_id null",
            json!({"order": "topic_mentions order; within a segment the source order, rank ascending with the remainder row last"})
        ),
    ]))
}

#[derive(Clone, Debug)]
pub struct Cell {
    pub measure: u8,
    pub measured: Option<u8>,
    pub pi: [f64; BINS],
}

pub fn cells_of(b: &RecordBatch, s: usize) -> Result<(Runs, Vec<Cell>)> {
    let k = tkeys(b)?;
    let measure = str_col(b, "measure")?;
    let bin = prim::<UInt8Type>(b, "bin")?;
    let measured = bools(b, "measured")?;
    let p = prim::<Float64Type>(b, "p")?;
    let pi = prim::<Float64Type>(b, "p_internal")?;
    if !b.num_rows().is_multiple_of(BINS) {
        bail!(
            "a role_bins row group of {} rows splits a cell",
            b.num_rows()
        );
    }
    let mut keys = Vec::new();
    let mut keep = Vec::new();
    let mut cells = Vec::new();
    for c in 0..b.num_rows() / BINS {
        let r0 = c * BINS;
        let key = k[r0];
        if shard(key.0) != s {
            continue;
        }
        let m = index(&crate::role::MEASURES, measure.value(r0))?;
        let on = measured.value(r0);
        let mut v = [0f64; BINS];
        let mut hot = None;
        for (t, x) in v.iter_mut().enumerate() {
            let r = r0 + t;
            if k[r] != key
                || measure.value(r) != measure.value(r0)
                || usize::from(bin.value(r)) != t
                || measured.value(r) != on
            {
                bail!("role_bins rows {r0}.. do not form a cell");
            }
            *x = pi.value(r);
            let q = p.value(r);
            if on {
                if q == 1.0 {
                    hot = Some(t as u8);
                } else if q != 0.0 {
                    bail!("measured cell at {r0} is not one-hot");
                }
            } else if q.to_bits() != x.to_bits() {
                bail!("unmeasured cell at {r0} has p unequal to p_internal");
            }
        }
        if on && hot.is_none() {
            bail!("measured cell at {r0} has no bin");
        }
        keys.push(key);
        keep.push(true);
        cells.push(Cell {
            measure: m,
            measured: hot,
            pi: v,
        });
    }
    Ok((key_runs(&keys, &keep), cells))
}

pub fn load_cells(o: &Options, s: usize) -> Result<(Spans, Vec<Cell>)> {
    let mut parts = Vec::new();
    scan(
        &parts_of(&o.align.join("role_bins"))?,
        &BIN_SRC,
        |b| cells_of(&b, s),
        |x| {
            parts.push(x);
            Ok(())
        },
    )?;
    Ok(group_runs(parts))
}

fn parts_of(dir: &Path) -> Result<Vec<PathBuf>> {
    parts(dir)
}

pub struct Vectors {
    pub index: HashMap<[u32; BINS], u32>,
    pub list: Vec<[f32; BINS]>,
}

impl Vectors {
    pub fn arrays(&self, from: usize) -> Vec<ArrayRef> {
        (0..BINS)
            .map(|b| f32v(self.list[from..].iter().map(|v| v[b]).collect()))
            .collect()
    }

    pub fn load(&mut self, b: &RecordBatch) -> Result<()> {
        let cols: Vec<&PrimitiveArray<Float32Type>> = (0..BINS)
            .map(|k| prim::<Float32Type>(b, &format!("p{k}")))
            .collect::<Result<_>>()?;
        for i in 0..b.num_rows() {
            let v: [f32; BINS] = std::array::from_fn(|k| cols[k].value(i));
            let bits: [u32; BINS] = std::array::from_fn(|k| v[k].to_bits());
            let next = self.list.len() as u32;
            if self.index.insert(bits, next).is_some() {
                bail!("vector {i} appears twice");
            }
            self.list.push(v);
        }
        Ok(())
    }

    pub fn new() -> Self {
        Self {
            index: HashMap::new(),
            list: Vec::new(),
        }
    }

    pub fn code(&mut self, pi: &[f64; BINS]) -> u32 {
        let v: [f32; BINS] = std::array::from_fn(|b| r14(pi[b]));
        let bits: [u32; BINS] = std::array::from_fn(|b| v[b].to_bits());
        let next = self.list.len() as u32;
        let id = *self.index.entry(bits).or_insert(next);
        if id == next {
            self.list.push(v);
        }
        id
    }
}

fn role_m_cols() -> Vec<Col> {
    let same = "as in the source";
    vec![
        col("role_id", DataType::UInt32, Enc::Plain, 19, same),
        col("fold", DataType::UInt8, Enc::Delta, 22, same),
        col("holdout", DataType::Boolean, Enc::Dict, 19, same),
        col("start_year", DataType::UInt16, Enc::Plain, 19, same),
        col("end_year", DataType::UInt16, Enc::Plain, 19, same),
        col("first_year", DataType::UInt16, Enc::Plain, 19, same),
        col("censored", DataType::Boolean, Enc::Dict, 19, same),
        col("active_years", DataType::UInt16, Enc::Dict, 19, same),
        col("career_age", DataType::Int32, Enc::Plain, 19, same),
        col("multi_author_works", DataType::UInt32, Enc::Plain, 22, same),
        col("education_gap", DataType::Int32, Enc::Plain, 19, same),
        col(
            "first_author_share",
            DataType::Float32,
            Enc::Dict,
            19,
            "rounded",
        ),
        col(
            "last_author_share",
            DataType::Float32,
            Enc::Dict,
            19,
            "rounded",
        ),
        col(
            "output_per_year",
            DataType::Float32,
            Enc::Plain,
            19,
            "rounded",
        ),
    ]
}

fn cell_cols() -> Vec<Col> {
    vec![
        col(
            "measured_bin",
            DataType::UInt8,
            Enc::Dict,
            22,
            "null when the cell is not measured (measured false); else the bin whose p is 1",
        ),
        col(
            "vector",
            DataType::UInt32,
            Enc::Plain,
            22,
            "row index into role_bin_vectors: p_internal[bin] = p<bin> of that row",
        ),
    ]
}

fn vector_cols() -> Vec<Col> {
    (0..BINS)
        .map(|b| {
            col(
                &format!("p{b}"),
                DataType::Float32,
                Enc::Bss,
                if [2, 4, 5, 6].contains(&b) { 19 } else { 22 },
                "pK is the rounded p_internal of bin K; rows are distinct rounded vectors numbered by first appearance in role_bins order",
            )
        })
        .collect()
}

pub fn pack_role(o: &Options, log: &Log) -> Result<Value> {
    let mt = Table::new("role_mentions", role_m_cols(), BIG, false);
    let ct = Table::new("role_bins", cell_cols(), BIG, false);
    let vt = Table::new("role_bin_vectors", vector_cols(), BIG, false);
    let vectors = std::cell::RefCell::new(Vectors::new());
    let files = parts(&o.align.join("role_mentions"))?;
    let vnames: Vec<String> = vt.names();
    let notes = shards(
        o,
        log,
        "role",
        |s| {
            let aff = org_affiliations(o, s)?;
            let m = load_shard(&files, &ROLE_M, s)?;
            let k = tkeys(&m)?;
            let perm = permutation(&aff, &k)?;
            let (runs, cells) = load_cells(o, s)?;
            if runs.len() != k.len() || runs.iter().zip(&k).any(|(r, x)| r.0 != *x) {
                bail!("role_bins cells do not follow role_mentions in shard {s}");
            }
            let mut a = reorder(&m, &ROLE_PLAIN, &perm)?;
            for n in ROLE_FLOAT {
                a.push(round_col(&reorder(&m, &[n], &perm)?[0])?);
            }
            let mut ms = mt.sink(o, s)?;
            ms.push(a)?;
            let mw = ms.finish()?;
            let (mut mb, mut vi) = (
                Vec::with_capacity(cells.len()),
                Vec::with_capacity(cells.len()),
            );
            let mut vectors = vectors.borrow_mut();
            let before = vectors.list.len();
            for &j in &perm {
                let (key, start, n) = runs[j as usize];
                let want = measures(key.2);
                let got: Vec<usize> = cells[start..start + n]
                    .iter()
                    .map(|c| c.measure as usize)
                    .collect();
                if got != want {
                    bail!("mention {key:?} has measures {got:?}, expected {want:?}");
                }
                for c in &cells[start..start + n] {
                    mb.push(c.measured);
                    vi.push(Some(vectors.code(&c.pi)));
                }
            }
            let mut cs = ct.sink(o, s)?;
            cs.push(vec![u8a(mb), u32a(vi)])?;
            let cw = cs.finish()?;
            let mut vs = vt.sink(o, s)?;
            vs.push(vectors.arrays(before))?;
            let vw = vs.finish()?;
            log.line(&format!(
                "role shard {s}: {} mentions, {} cells, {} vectors so far",
                k.len(),
                cells.len(),
                vectors.list.len()
            ));
            Ok(json!({"rows": rows_note(&[(&mt, &mw), (&ct, &cw), (&vt, &vw)])}))
        },
        |s| {
            let cols: Vec<&str> = vnames.iter().map(|x| x.as_str()).collect();
            let path = vt.shard_file(o, s);
            if footer_rows(&path)? == 0 {
                return Ok(());
            }
            vectors.borrow_mut().load(&load_all(&[path], &cols)?)
        },
    )?;
    let mw = assemble(o, log, &mt, &notes)?;
    let cw = assemble(o, log, &ct, &notes)?;
    let vw = assemble(o, log, &vt, &notes)?;
    Ok(json!([
        doc(
            "role_mentions",
            "align/role_mentions/*.parquet",
            &mw,
            &mt.cols,
            BIG,
            "no key columns: in each shard, row i is the i-th org_mentions row of that shard with table affiliations; orcid = decode_orcid(that row's orcid), put_code = that row's put_code, section = conventions.sections[that row's section]",
            json!({"order": "org_mentions order, not the source's, which is by orcid, then section in the order of conventions.sections, then put_code"})
        ),
        doc(
            "role_bins",
            "align/role_bins/*.parquet",
            &cw,
            &ct.cols,
            BIG,
            "one row per cell (mention, measure); in each shard the cells follow role_mentions rows in order, each mention having one cell per measure of conventions.measures_by_section[section] in that order; a cell expands to 8 source rows bin 0..7 with measured = measured_bin is not null, p_internal = the vector, p = one-hot(measured_bin) when measured, else p_internal",
            json!({"order": "role_mentions order, then measure in measures_by_section[section] order, then bin 0..7; the source follows its own role_mentions order instead"})
        ),
        doc(
            "role_bin_vectors",
            "distinct rounded p_internal vectors of align/role_bins",
            &vw,
            &vt.cols,
            BIG,
            "row index is the code used by role_bins.vector; rows_per_shard counts the vectors first seen in each shard",
            json!({})
        ),
    ]))
}

pub fn package_counts(path: &Path) -> Result<Vec<usize>> {
    let mut counts = vec![0usize; SHARDS];
    let mut last = 0usize;
    let mut ordered = true;
    scan(
        &[path.to_path_buf()],
        &["orcid"],
        |b| {
            Ok(prim::<UInt64Type>(&b, "orcid")?
                .values()
                .iter()
                .map(|&c| shard(c))
                .collect::<Vec<usize>>())
        },
        |v| {
            for s in v {
                ordered &= s >= last;
                last = s;
                counts[s] += 1;
            }
            Ok(())
        },
    )?;
    if !ordered {
        bail!("{} is not in shard order", path.display());
    }
    Ok(counts)
}

pub fn package_affiliations(o: &Options) -> Result<Vec<Vec<Tkey>>> {
    let mut out: Vec<Vec<Tkey>> = vec![Vec::new(); SHARDS];
    scan(
        &[file_path(&o.out, "org_mentions")],
        &["orcid", "table", "put_code", "section"],
        |b| {
            let c = prim::<UInt64Type>(&b, "orcid")?;
            let t = prim::<UInt8Type>(&b, "table")?;
            let p = prim::<UInt64Type>(&b, "put_code")?;
            let s = prim::<UInt8Type>(&b, "section")?;
            Ok((0..b.num_rows())
                .filter(|&i| t.value(i) == 0)
                .map(|i| {
                    (
                        c.value(i),
                        opt(p, i).unwrap_or(NONE),
                        opt(s, i).unwrap_or(u8::MAX),
                    )
                })
                .collect::<Vec<Tkey>>())
        },
        |v| {
            for k in v {
                out[shard(k.0)].push(k);
            }
            Ok(())
        },
    )?;
    Ok(out)
}

fn key_check(rep: &mut Report, aff: &[Tkey], m: &RecordBatch, perm: &[u32]) -> Result<()> {
    let o = str_col(m, "orcid")?;
    let p = prim::<UInt64Type>(m, "put_code")?;
    let s = str_col(m, "section")?;
    rep.exact(
        "orcid",
        aff.iter().map(|k| decode(k.0)),
        perm.iter().map(|&j| o.value(j as usize).to_string()),
    );
    rep.exact(
        "put_code",
        aff.iter().map(|k| (k.1 != NONE).then_some(k.1)),
        perm.iter().map(|&j| opt(p, j as usize)),
    );
    rep.exact(
        "section",
        aff.iter().map(|k| SECTIONS.get(k.2 as usize).copied()),
        perm.iter().map(|&j| Some(s.value(j as usize))),
    );
    Ok(())
}

fn same_cols(rep: &mut Report, pkg: &RecordBatch, src: &[ArrayRef], names: &[&str]) -> Result<()> {
    for (n, b) in names.iter().zip(src) {
        let a = any_col(pkg, n)?;
        if a.len() == b.len() && a.as_ref() == b.as_ref() {
            rep.exact(n, (0..a.len()).map(|_| true), (0..a.len()).map(|_| true));
        } else {
            rep.exact(
                n,
                (0..a.len()).map(|i| a.slice(i, 1).to_data()),
                (0..b.len()).map(|i| b.slice(i, 1).to_data()),
            );
        }
    }
    Ok(())
}

pub fn verify_topic(o: &Options, log: &Log) -> Result<Vec<Report>> {
    let mut mr = Report::new("topic_mentions");
    let mut cr = Report::new("topic_candidates");
    covered(&mut mr, &[src(o, "topic_mentions")], &TOPIC_M)?;
    covered(&mut cr, &[src(o, "topic_candidates")], &TCAND_SRC)?;
    let aff_all = package_affiliations(o)?;
    let mut fi_null = 0u64;
    for (s, aff) in aff_all.iter().enumerate() {
        let m = load_shard(&[src(o, "topic_mentions")], &TOPIC_M, s)?;
        let k = tkeys(&m)?;
        let perm = match permutation(aff, &k) {
            Ok(p) => p,
            Err(e) => {
                mr.fact(&format!("keys_match_org_shard_{s}: {e}"), false);
                continue;
            }
        };
        let c = load_tcands(o, s)?;
        let mn = names(&topic_m_cols());
        let pm = Reader::new(
            vec![shard_path(&o.out, "topic_mentions", s)],
            &mn.iter().map(|x| x.as_str()).collect::<Vec<_>>(),
        )?
        .take(aff.len())?;
        let cn = names(&topic_c_cols());
        let pc = load_all(
            &[shard_path(&o.out, "topic_candidates", s)],
            &cn.iter().map(|x| x.as_str()).collect::<Vec<_>>(),
        )?;
        mr.source_rows += m.num_rows() as u64;
        mr.package_rows += pm.num_rows() as u64;
        cr.source_rows += c.rows.len() as u64;
        cr.package_rows += pc.num_rows() as u64;
        key_check(&mut mr, aff, &m, &perm)?;
        same_cols(
            &mut mr,
            &pm,
            &reorder(&m, &TOPIC_PLAIN, &perm)?,
            &TOPIC_PLAIN,
        )?;
        let f = fields(&m, "fields")?;
        let fi = fields(&m, "fields_internal")?;
        let fd: Vec<&PrimitiveArray<Float32Type>> = (0..WIDTH)
            .map(|w| prim::<Float32Type>(&pm, &format!("f{w:02}")))
            .collect::<Result<_>>()?;
        let fid: Vec<&PrimitiveArray<Float32Type>> = (0..WIDTH)
            .map(|w| prim::<Float32Type>(&pm, &format!("fi{w:02}")))
            .collect::<Result<_>>()?;
        let (mut af, mut afi, mut sf, mut sfi) = (
            Acc::default(),
            Acc::default(),
            Acc::default(),
            Acc::default(),
        );
        for (i, &j) in perm.iter().enumerate().take(pm.num_rows()) {
            let j = j as usize;
            let null = fid.iter().all(|a| a.is_null(i));
            fi_null += u64::from(null);
            let (mut s1, mut s2) = (0f64, 0f64);
            for w in 0..WIDTH {
                let x = f64::from(fd[w].value(i));
                let y = if null { x } else { f64::from(fid[w].value(i)) };
                s1 += x;
                s2 += y;
                af.rel(Some(x), Some(f64::from(f[j * WIDTH + w])));
                afi.rel(Some(y), Some(f64::from(fi[j * WIDTH + w])));
            }
            sf.dev(s1 - 1.0, SUM);
            sfi.dev(s2 - 1.0, SUM);
        }
        mr.put("fields", ROUNDED, af);
        mr.put("fields_internal", ROUNDED, afi);
        mr.put("sum_fields", SUMS, sf);
        mr.put("sum_fields_internal", SUMS, sfi);
        let rank = prim::<UInt8Type>(&pc, "rank")?;
        let topic = prim::<UInt16Type>(&pc, "topic_id")?;
        let p = prim::<Float32Type>(&pc, "p")?;
        let pi = prim::<Float32Type>(&pc, "p_internal")?;
        let mut cur = 0usize;
        let (mut ar, mut at, mut ap, mut api) = (
            Acc::default(),
            Acc::default(),
            Acc::default(),
            Acc::default(),
        );
        let (mut arem, mut asum, mut asumi) = (Acc::default(), Acc::default(), Acc::default());
        let mut aligned = true;
        for &j in &perm {
            let (_, start, n) = c.runs[j as usize];
            let seg = &c.rows[start..start + n];
            let mut end = cur;
            while end < pc.num_rows() && topic.is_valid(end) {
                end += 1;
            }
            end += 1;
            if end > pc.num_rows() || end - cur != n {
                aligned = false;
                break;
            }
            let (mut s1, mut s2) = (0f64, 0f64);
            for (t, r) in seg.iter().enumerate() {
                let q = cur + t;
                let x = p.value(q);
                let y = opt(pi, q).unwrap_or(x);
                s1 += f64::from(x);
                s2 += f64::from(y);
                ar.eq(rank.value(q), r.rank);
                at.eq(opt(topic, q), r.topic);
                if r.topic.is_none() {
                    arem.dev(f64::from(x) - f64::from(r.p), SUM);
                    arem.dev(f64::from(y) - f64::from(r.pi), SUM);
                } else {
                    ap.rel(Some(f64::from(x)), Some(f64::from(r.p)));
                    api.rel(Some(f64::from(y)), Some(f64::from(r.pi)));
                }
            }
            asum.dev(s1 - 1.0, SUM);
            asumi.dev(s2 - 1.0, SUM);
            cur = end;
        }
        cr.fact("segments_align", aligned && cur == pc.num_rows());
        cr.put("rank", EQUAL, ar);
        cr.put("topic_id", EQUAL, at);
        cr.put("p", ROUNDED, ap);
        cr.put("p_internal", ROUNDED, api);
        cr.put("remainder_rows", ABS, arem);
        cr.put("sum_p", SUMS, asum);
        cr.put("sum_p_internal", SUMS, asumi);
        log.line(&format!("verified topic shard {s}"));
    }
    mr.count("fields_internal_null_rows", fi_null);
    mr.source_bytes = bytes_of(&[src(o, "topic_mentions")]);
    cr.source_bytes = bytes_of(&[src(o, "topic_candidates")]);
    mr.package_bytes = bytes_of(
        &(0..SHARDS)
            .map(|s| shard_path(&o.out, "topic_mentions", s))
            .collect::<Vec<_>>(),
    );
    cr.package_bytes = bytes_of(
        &(0..SHARDS)
            .map(|s| shard_path(&o.out, "topic_candidates", s))
            .collect::<Vec<_>>(),
    );
    Ok(vec![mr, cr])
}

pub fn verify_role(o: &Options, log: &Log) -> Result<Vec<Report>> {
    let mut mr = Report::new("role_mentions");
    let mut cr = Report::new("role_bins");
    let aff_all = package_affiliations(o)?;
    let vb = load_all(
        &[file_path(&o.out, "role_bin_vectors")],
        &(0..BINS)
            .map(|b| format!("p{b}"))
            .collect::<Vec<_>>()
            .iter()
            .map(|x| x.as_str())
            .collect::<Vec<_>>(),
    )?;
    let vcols: Vec<&PrimitiveArray<Float32Type>> = (0..BINS)
        .map(|b| prim::<Float32Type>(&vb, &format!("p{b}")))
        .collect::<Result<_>>()?;
    let files = parts(&o.align.join("role_mentions"))?;
    let mn = names(&role_m_cols());
    let mut pm_reader = Reader::new(
        vec![file_path(&o.out, "role_mentions")],
        &mn.iter().map(|x| x.as_str()).collect::<Vec<_>>(),
    )?;
    let mut pc_reader = Reader::new(
        vec![file_path(&o.out, "role_bins")],
        &["measured_bin", "vector"],
    )?;
    covered(&mut mr, &files, &ROLE_M)?;
    covered(&mut cr, &parts(&o.align.join("role_bins"))?, &BIN_SRC)?;
    for (s, aff) in aff_all.iter().enumerate() {
        let m = load_shard(&files, &ROLE_M, s)?;
        let k = tkeys(&m)?;
        let pm = pm_reader.take(aff.len())?;
        let ncells: usize = aff.iter().map(|x| measures(x.2).len()).sum();
        let pc = pc_reader.take(ncells)?;
        mr.source_rows += m.num_rows() as u64;
        mr.package_rows += pm.num_rows() as u64;
        cr.package_rows += (pc.num_rows() * BINS) as u64;
        let perm = match permutation(aff, &k) {
            Ok(p) => p,
            Err(e) => {
                mr.fact(&format!("keys_match_org_shard_{s}: {e}"), false);
                continue;
            }
        };
        key_check(&mut mr, aff, &m, &perm)?;
        same_cols(&mut mr, &pm, &reorder(&m, &ROLE_PLAIN, &perm)?, &ROLE_PLAIN)?;
        for n in ROLE_FLOAT {
            mr.rounded(
                n,
                f32s_of(any_col(&pm, n)?)?,
                f32s_of(&reorder(&m, &[n], &perm)?[0])?,
            );
        }
        let (runs, cells) = load_cells(o, s)?;
        cr.source_rows += (cells.len() * BINS) as u64;
        let mb = prim::<UInt8Type>(&pc, "measured_bin")?;
        let vi = prim::<UInt32Type>(&pc, "vector")?;
        let mut q = 0usize;
        let (mut am, mut av, mut ap, mut asum) = (
            Acc::default(),
            Acc::default(),
            Acc::default(),
            Acc::default(),
        );
        let mut aligned = runs.len() == k.len();
        for (&j, a) in perm.iter().zip(aff) {
            let Some(&(key, start, n)) = runs.get(j as usize) else {
                aligned = false;
                break;
            };
            let want = measures(a.2);
            aligned &= key == *a && n == want.len();
            for (t, c) in cells[start..start + n].iter().enumerate() {
                if q >= pc.num_rows() {
                    aligned = false;
                    break;
                }
                aligned &= want.get(t) == Some(&(c.measure as usize));
                let bin = opt(mb, q);
                am.eq(bin, c.measured);
                let v = vi.value(q) as usize;
                let mut total = 0f64;
                for (b, col) in vcols.iter().enumerate() {
                    let x = col.values().get(v).map_or(f64::NAN, |&x| f64::from(x));
                    total += x;
                    av.rel(Some(x), Some(c.pi[b]));
                    let full = match bin {
                        Some(h) => f64::from(u8::from(h as usize == b)),
                        None => x,
                    };
                    let sfull = match c.measured {
                        Some(h) => f64::from(u8::from(h as usize == b)),
                        None => c.pi[b],
                    };
                    ap.rel(Some(full), Some(sfull));
                }
                asum.dev(total - 1.0, SUM);
                q += 1;
            }
        }
        cr.fact("cells_align", aligned && q == pc.num_rows());
        cr.put("measured_and_bin", EQUAL, am);
        cr.put("p_internal", ROUNDED, av);
        cr.put("p", ROUNDED, ap);
        cr.put("sum_p_internal", SUMS, asum);
        log.line(&format!("verified role shard {s}"));
    }
    mr.fact("package_fully_read", pm_reader.done());
    cr.fact("package_fully_read", pc_reader.done());
    mr.source_bytes = bytes_of(&files);
    cr.source_bytes = bytes_of(&parts(&o.align.join("role_bins"))?);
    mr.package_bytes = bytes_of(&[file_path(&o.out, "role_mentions")]);
    cr.package_bytes = bytes_of(&[
        file_path(&o.out, "role_bins"),
        file_path(&o.out, "role_bin_vectors"),
    ]);
    Ok(vec![mr, cr])
}
