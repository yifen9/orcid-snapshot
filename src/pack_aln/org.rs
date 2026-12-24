use super::*;
use crate::evidence::decode;
use crate::mention::{SECTIONS, TABLES};
use arrow_array::types::{UInt8Type, UInt16Type, UInt64Type};
use arrow_array::{ListArray, builder::ListBuilder, builder::UInt32Builder};
use std::collections::{BTreeSet, HashMap};

pub type Key = (u64, u8, u64, u16);

pub const P: [&str; 4] = ["p", "p_internal", "p_masked", "p_masked_internal"];
pub const NONE_COLS: [&str; 4] = [
    "p_none",
    "p_none_internal",
    "p_none_masked",
    "p_none_masked_internal",
];
pub const OTHER_COLS: [&str; 4] = [
    "p_other",
    "p_other_internal",
    "p_other_masked",
    "p_other_masked_internal",
];
const KEY_COLS: [&str; 4] = ["orcid", "table", "put_code", "host_index"];

pub const ORG_M: [&str; 34] = [
    "orcid",
    "put_code",
    "host_index",
    "table",
    "section",
    "form",
    "country",
    "city_norm",
    "region_norm",
    "disambiguated_id",
    "disambiguation_source",
    "own_status",
    "own_rors",
    "own_reliability",
    "own_reliability_internal",
    "own_trust",
    "own_trust_internal",
    "window_start",
    "window_end",
    "undated",
    "fold",
    "holdout",
    "calibration",
    "n_candidates",
    "top_ror",
    "p_top",
    "p_none",
    "p_other",
    "p_none_internal",
    "p_other_internal",
    "p_none_masked",
    "p_other_masked",
    "p_none_masked_internal",
    "p_other_masked_internal",
];
const ORG_DROPPED: [(&str, &str); 1] = [(
    "text_id",
    "row index into the organisation matcher's texts table, which is not part of the release; the text is built from the organisation name, city, region and country of the mention's extraction row by the rule in org_model.json scheme.text",
)];
const ORG_C: [&str; 9] = [
    "rank",
    "ror",
    "p",
    "p_internal",
    "p_masked",
    "p_masked_internal",
    "own",
    "matcher_chooser",
    "matcher_student",
];
const PLACE_M: [&str; 29] = [
    "orcid",
    "put_code",
    "host_index",
    "table",
    "section",
    "city_norm",
    "region_norm",
    "country",
    "disambiguation_source",
    "eligible",
    "own_reliability",
    "own_reliability_internal",
    "own_trust",
    "own_trust_internal",
    "fold",
    "holdout",
    "calibration",
    "n_candidates",
    "top_geonameid",
    "p_top",
    "p_none",
    "p_other",
    "p_none_internal",
    "p_other_internal",
    "p_none_masked",
    "p_other_masked",
    "p_none_masked_internal",
    "p_other_masked_internal",
    "evidence",
];
const PLACE_C: [&str; 15] = [
    "rank",
    "geonameid",
    "p",
    "p_internal",
    "p_masked",
    "p_masked_internal",
    "own",
    "name_flags",
    "named",
    "org_agreement",
    "org_agreement_internal",
    "org_agreement_masked",
    "org_agreement_masked_internal",
    "prior_share",
    "oa_share",
];
const SHARED: [&str; 4] = ["section", "city_norm", "region_norm", "country"];

fn src(o: &Options, name: &str) -> PathBuf {
    o.align.join(format!("{name}.parquet"))
}

pub fn keys(b: &RecordBatch) -> Result<Vec<Key>> {
    let orcid = str_col(b, "orcid")?;
    let table = str_col(b, "table")?;
    let put = prim::<UInt64Type>(b, "put_code")?;
    let host = prim::<UInt16Type>(b, "host_index")?;
    (0..b.num_rows())
        .map(|i| {
            Ok((
                code(orcid.value(i))?,
                index(&TABLES, table.value(i))?,
                opt(put, i).unwrap_or(NONE),
                opt(host, i).unwrap_or(u16::MAX),
            ))
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Run {
    pub key: Key,
    pub total: u32,
    pub kept: u32,
    pub dropped: [f64; 4],
}

pub struct Cands {
    pub runs: Vec<Run>,
    pub rows: RecordBatch,
}

fn p4(b: &RecordBatch) -> Result<[&PrimitiveArray<Float32Type>; 4]> {
    Ok([
        prim::<Float32Type>(b, P[0])?,
        prim::<Float32Type>(b, P[1])?,
        prim::<Float32Type>(b, P[2])?,
        prim::<Float32Type>(b, P[3])?,
    ])
}

pub fn cand_runs(b: &RecordBatch, s: usize) -> Result<(Vec<Run>, BooleanArray)> {
    let k = keys(b)?;
    let p = p4(b)?;
    let mut runs: Vec<Run> = Vec::new();
    let mut keep = Vec::with_capacity(b.num_rows());
    for (i, key) in k.iter().enumerate() {
        if shard(key.0) != s {
            keep.push(false);
            continue;
        }
        let v = [opt(p[0], i), opt(p[1], i), opt(p[2], i), opt(p[3], i)];
        let stay = kept(v);
        keep.push(stay);
        if runs.last().is_none_or(|r| r.key != *key) {
            runs.push(Run {
                key: *key,
                total: 0,
                kept: 0,
                dropped: [0.0; 4],
            });
        }
        let Some(r) = runs.last_mut() else {
            bail!("no run");
        };
        r.total += 1;
        if stay {
            r.kept += 1;
        } else {
            for (d, x) in r.dropped.iter_mut().zip(v) {
                *d += f64::from(x.unwrap_or(0.0));
            }
        }
    }
    Ok((runs, BooleanArray::from(keep)))
}

pub fn load_cands(path: &Path, value: &[&str], s: usize) -> Result<Cands> {
    let mut cols: Vec<&str> = KEY_COLS.to_vec();
    for c in value {
        if !cols.contains(c) {
            cols.push(c);
        }
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut parts = Vec::new();
    let mut schema = None;
    scan(
        &[path.to_path_buf()],
        &cols,
        |b| {
            let (r, keep) = cand_runs(&b, s)?;
            let order: Vec<usize> = value
                .iter()
                .map(|c| b.schema().index_of(c))
                .collect::<Result<_, _>>()?;
            Ok((r, filter(&b.project(&order)?, &keep)?))
        },
        |(r, b)| {
            for x in r {
                match runs.last_mut() {
                    Some(last) if last.key == x.key => {
                        last.total += x.total;
                        last.kept += x.kept;
                        for (a, d) in last.dropped.iter_mut().zip(x.dropped) {
                            *a += d;
                        }
                    }
                    _ => runs.push(x),
                }
            }
            schema.get_or_insert_with(|| b.schema());
            parts.push(b);
            Ok(())
        },
    )?;
    let schema = schema.context("no candidate rows")?;
    Ok(Cands {
        runs,
        rows: concat_batches(&schema, &parts)?,
    })
}

pub struct CandRuns<'a> {
    pull: Pull<'a, (Vec<Run>, RecordBatch)>,
    runs: VecDeque<Run>,
    rows: VecDeque<RecordBatch>,
    buffered: usize,
    schema: Option<SchemaRef>,
    ended: bool,
}

impl<'a> CandRuns<'a> {
    pub fn new(path: &Path, value: &'a [&'a str], s: usize) -> Result<Self> {
        let mut cols: Vec<&str> = KEY_COLS.to_vec();
        for c in value {
            if !cols.contains(c) {
                cols.push(c);
            }
        }
        Ok(Self {
            pull: Pull::new(&[path.to_path_buf()], &cols, move |b| {
                let (r, keep) = cand_runs(&b, s)?;
                let order: Vec<usize> = value
                    .iter()
                    .map(|c| b.schema().index_of(c))
                    .collect::<Result<_, _>>()?;
                Ok((r, filter(&b.project(&order)?, &keep)?))
            })?,
            runs: VecDeque::new(),
            rows: VecDeque::new(),
            buffered: 0,
            schema: None,
            ended: false,
        })
    }

    fn fill(&mut self, k: usize) -> Result<()> {
        while !self.ended && (self.runs.len() <= k || self.schema.is_none()) {
            let Some((r, b)) = self.pull.next()? else {
                self.ended = true;
                break;
            };
            for x in r {
                match self.runs.back_mut() {
                    Some(last) if last.key == x.key => {
                        last.total += x.total;
                        last.kept += x.kept;
                        for (a, d) in last.dropped.iter_mut().zip(x.dropped) {
                            *a += d;
                        }
                    }
                    _ => self.runs.push_back(x),
                }
            }
            self.schema.get_or_insert_with(|| b.schema());
            self.buffered += b.num_rows();
            self.rows.push_back(b);
        }
        Ok(())
    }

    pub fn take(&mut self, k: usize) -> Result<Cands> {
        self.fill(k)?;
        let runs: Vec<Run> = self.runs.drain(..k.min(self.runs.len())).collect();
        let kept: usize = runs.iter().map(|r| r.kept as usize).sum();
        let parts = front(&mut self.rows, &mut self.buffered, kept);
        let schema = self.schema.clone().context("no candidate rows")?;
        Ok(Cands {
            runs,
            rows: concat_batches(&schema, &parts)?,
        })
    }

    pub fn rest(&mut self) -> Result<Vec<Run>> {
        while !self.ended {
            self.fill(self.runs.len())?;
            self.rows.clear();
            self.buffered = 0;
        }
        Ok(self.runs.drain(..).collect())
    }
}

pub struct Dist {
    pub none: [Vec<Option<f32>>; 4],
    pub other: [Vec<Option<f32>>; 4],
    pub cand: [Vec<Option<f32>>; 4],
    pub labelled: Vec<bool>,
    pub row_labelled: Vec<bool>,
    pub n_kept: Vec<u8>,
    pub clamps: u64,
}

pub fn distribute(m: &RecordBatch, keys: &[Key], c: &Cands) -> Result<Dist> {
    let n_cand = prim::<UInt8Type>(m, "n_candidates")?;
    let trust = prim::<Float32Type>(m, "own_trust")?;
    let none: Vec<&PrimitiveArray<Float32Type>> = NONE_COLS
        .iter()
        .map(|x| prim::<Float32Type>(m, x))
        .collect::<Result<_>>()?;
    let cp = p4(&c.rows)?;
    let cand: [Vec<Option<f32>>; 4] =
        std::array::from_fn(|v| cp[v].iter().map(|x| x.map(|y| r14(f64::from(y)))).collect());
    let mut d = Dist {
        none: std::array::from_fn(|_| Vec::with_capacity(keys.len())),
        other: std::array::from_fn(|_| Vec::with_capacity(keys.len())),
        cand,
        labelled: Vec::with_capacity(keys.len()),
        row_labelled: Vec::with_capacity(c.rows.num_rows()),
        n_kept: Vec::with_capacity(keys.len()),
        clamps: 0,
    };
    let (mut r, mut k) = (0usize, 0usize);
    for (i, key) in keys.iter().enumerate() {
        let labelled = trust.is_valid(i);
        let n = u32::from(n_cand.value(i));
        let nk = if n > 0 {
            let run = c
                .runs
                .get(r)
                .with_context(|| format!("mention {i} has no candidates"))?;
            if run.key != *key || run.total != n {
                bail!(
                    "candidate run {r} {:?} x{} does not follow mention {i} {:?} x{n}",
                    run.key,
                    run.total,
                    key
                );
            }
            r += 1;
            run.kept as usize
        } else {
            0
        };
        let mut sum = [0f64; 4];
        for row in k..k + nk {
            for v in 0..4 {
                let x = d.cand[v][row];
                if (v >= 2) && (x.is_some() != labelled) {
                    bail!(
                        "candidate row {row} has {} masked against labelled {labelled}",
                        P[v]
                    );
                }
                sum[v] += f64::from(x.unwrap_or(0.0));
            }
            d.row_labelled.push(labelled);
        }
        k += nk;
        for v in 0..4 {
            let pn = opt(none[v], i).map(|x| r14(f64::from(x)));
            if (v >= 2) && (pn.is_some() != labelled) {
                bail!(
                    "mention {i} has {} against labelled {labelled}",
                    NONE_COLS[v]
                );
            }
            let other = pn.map(|x| {
                let t = sum[v] + f64::from(x);
                if t > 1.0 {
                    d.clamps += 1;
                }
                rest(t)
            });
            d.none[v].push(pn);
            d.other[v].push(other);
        }
        d.labelled.push(labelled);
        d.n_kept.push(nk as u8);
    }
    if r != c.runs.len() || k != c.rows.num_rows() {
        bail!(
            "{} of {} candidate runs and {k} of {} kept rows used",
            r,
            c.runs.len(),
            c.rows.num_rows()
        );
    }
    Ok(d)
}

pub fn null_equal(v: &[Option<f32>], base: &[Option<f32>], labelled: &[bool]) -> Vec<Option<f32>> {
    v.iter()
        .zip(base)
        .zip(labelled)
        .map(|((x, b), l)| if *l && x == b { None } else { *x })
        .collect()
}

pub fn coalesce(v: &[Option<f32>], base: &[Option<f32>], labelled: &[bool]) -> Vec<Option<f32>> {
    v.iter()
        .zip(base)
        .zip(labelled)
        .map(|((x, b), l)| if *l { x.or(*b) } else { None })
        .collect()
}

pub fn ror_ids(list: &[String]) -> HashMap<&str, u32> {
    list.iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i as u32))
        .collect()
}

fn ror_table(o: &Options) -> Result<Vec<String>> {
    let mut all = BTreeSet::new();
    scan(
        &[src(o, "org_candidates")],
        &["ror"],
        |b| {
            let a = str_col(&b, "ror")?;
            Ok(a.iter()
                .flatten()
                .map(str::to_string)
                .collect::<BTreeSet<String>>())
        },
        |set| {
            all.extend(set);
            Ok(())
        },
    )?;
    let m = load_all(&[src(o, "org_mentions")], &["own_rors", "top_ror"])?;
    all.extend(str_col(&m, "top_ror")?.iter().flatten().map(str::to_string));
    let lists = any_col(&m, "own_rors")?
        .as_any()
        .downcast_ref::<ListArray>()
        .context("own_rors is not a list")?;
    let values = lists
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .context("own_rors items are not text")?;
    all.extend(values.iter().flatten().map(str::to_string));
    Ok(all.into_iter().collect())
}

pub fn ror_codes(a: &StringArray, ids: &HashMap<&str, u32>) -> Result<ArrayRef> {
    Ok(u32a(
        a.iter()
            .map(|x| {
                x.map(|s| {
                    ids.get(s)
                        .copied()
                        .with_context(|| format!("ROR {s} missing"))
                })
                .transpose()
            })
            .collect::<Result<_>>()?,
    ))
}

pub fn ror_lists(a: &ListArray, ids: &HashMap<&str, u32>) -> Result<ArrayRef> {
    let values = a
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .context("own_rors items are not text")?;
    let mut b = ListBuilder::new(UInt32Builder::new()).with_field(Arc::new(Field::new(
        "element",
        DataType::UInt32,
        false,
    )));
    let offsets = a.value_offsets();
    for i in 0..a.len() {
        if a.is_valid(i) {
            for j in offsets[i] as usize..offsets[i + 1] as usize {
                let s = values.value(j);
                b.values()
                    .append_value(*ids.get(s).with_context(|| format!("ROR {s} missing"))?);
            }
            b.append(true);
        } else {
            b.append(false);
        }
    }
    Ok(Arc::new(b.finish()))
}

pub fn codes_of(a: &StringArray, list: &[&str]) -> Result<ArrayRef> {
    Ok(u8a(a
        .iter()
        .map(|x| x.map(|s| index(list, s)).transpose())
        .collect::<Result<_>>()?))
}

fn rounded(b: &RecordBatch, name: &str) -> Result<ArrayRef> {
    round_col(any_col(b, name)?)
}

fn rounded_values(b: &RecordBatch, name: &str) -> Result<Vec<Option<f32>>> {
    Ok(f32s_of(any_col(b, name)?)?
        .into_iter()
        .map(|v| v.map(r14))
        .collect())
}

const R: &str = "rounded, see conventions.rounding";
const CLAMPED: &str = "clamped_remainders counts, over the four remainder columns of all mentions (the masked ones only for labelled mentions), the cases where the float64 sum of the decoded candidate values in row order plus the none value exceeds 1; there the remainder is 0 and the distribution sums to at most 1 + 2^-15";
const SAME: &str = "as in the source";

#[derive(Clone, Copy)]
pub enum Internal {
    Stored,
    Equal,
}

type F32s = Vec<Option<f32>>;

fn stored4(v: [F32s; 4], labelled: &[bool], i: Internal) -> [F32s; 4] {
    let [v0, v1, v2, v3] = v;
    let s3 = match i {
        Internal::Stored => null_equal(&v3, &v1, labelled),
        Internal::Equal => null_equal(&v3, &v2, labelled),
    };
    drop(v3);
    let s2 = null_equal(&v2, &v0, labelled);
    drop(v2);
    let s1 = match i {
        Internal::Stored => v1,
        Internal::Equal => null_equal(&v1, &v0, &vec![true; v0.len()]),
    };
    [v0, s1, s2, s3]
}

fn decoded4(raw: [F32s; 4], labelled: &[bool], i: Internal) -> [F32s; 4] {
    let [r0, r1, r2, r3] = raw;
    let d1 = match i {
        Internal::Stored => r1,
        Internal::Equal => coalesce(&r1, &r0, &vec![true; r0.len()]),
    };
    let d2 = coalesce(&r2, &r0, labelled);
    let d3 = match i {
        Internal::Stored => coalesce(&r3, &d1, labelled),
        Internal::Equal => coalesce(&r3, &d2, labelled),
    };
    [r0, d1, d2, d3]
}

fn dist_cols(level_masked: i32, i: Internal) -> Vec<Col> {
    let f = DataType::Float32;
    let [
        none_internal,
        other_internal,
        none_masked_internal,
        other_masked_internal,
    ] = match i {
        Internal::Stored => [
            R,
            "remainder: max(1 - p_none_internal - sum of stored candidate p_internal, 0)",
            "rounded; null in the source when unlabelled; for labelled mentions a null means equal to p_none_internal",
            "remainder max(1 - p_none_masked_internal - sum of decoded candidate p_masked_internal, 0); null when unlabelled; for labelled mentions a null means equal to p_other_internal",
        ],
        Internal::Equal => [
            "rounded; null means equal to p_none",
            "remainder max(1 - p_none_internal - sum of decoded candidate p_internal, 0); null means equal to p_other",
            "rounded; null in the source when unlabelled; for labelled mentions a null means equal to the decoded p_none_masked",
            "remainder max(1 - p_none_masked_internal - sum of decoded candidate p_masked_internal, 0); null when unlabelled; for labelled mentions a null means equal to the decoded p_other_masked",
        ],
    };
    vec![
        col("p_none", f.clone(), Enc::Plain, 19, R),
        col(
            "p_other",
            f.clone(),
            Enc::Plain,
            22,
            "remainder: max(1 - p_none - sum of the mention's stored candidate p, 0), see conventions.remainder",
        ),
        col("p_none_internal", f.clone(), Enc::Plain, 22, none_internal),
        col(
            "p_other_internal",
            f.clone(),
            Enc::Plain,
            22,
            other_internal,
        ),
        col(
            "p_none_masked",
            f.clone(),
            Enc::Plain,
            level_masked,
            "rounded; null in the source when unlabelled; for labelled mentions a null means equal to p_none",
        ),
        col(
            "p_other_masked",
            f.clone(),
            Enc::Plain,
            level_masked,
            "remainder max(1 - p_none_masked - sum of decoded candidate p_masked, 0); null when unlabelled; for labelled mentions a null means equal to p_other",
        ),
        col(
            "p_none_masked_internal",
            f.clone(),
            Enc::Plain,
            22,
            none_masked_internal,
        ),
        col(
            "p_other_masked_internal",
            f,
            Enc::Plain,
            22,
            other_masked_internal,
        ),
    ]
}

fn dist_arrays(d: &Dist, i: Internal) -> Vec<ArrayRef> {
    let [n0, n1, n2, n3] = stored4(d.none.clone(), &d.labelled, i);
    let [o0, o1, o2, o3] = stored4(d.other.clone(), &d.labelled, i);
    [n0, o0, n1, o1, n2, o2, n3, o3]
        .into_iter()
        .map(f32a)
        .collect()
}

fn cand_p_cols(i: Internal) -> Vec<Col> {
    let f = DataType::Float32;
    let [p_internal, masked_internal] = match i {
        Internal::Stored => [
            R,
            "rounded; null for unlabelled mentions; for labelled mentions a null means equal to p_internal",
        ],
        Internal::Equal => [
            "rounded; null means equal to p",
            "rounded; null for unlabelled mentions; for labelled mentions a null means equal to the decoded p_masked",
        ],
    };
    vec![
        col("p", f.clone(), Enc::Bss, 22, R),
        col("p_internal", f.clone(), Enc::Bss, 22, p_internal),
        col(
            "p_masked",
            f.clone(),
            Enc::Bss,
            22,
            "rounded; null for unlabelled mentions; for labelled mentions a null means equal to p",
        ),
        col("p_masked_internal", f, Enc::Bss, 22, masked_internal),
    ]
}

fn cand_p_arrays(d: &mut Dist, i: Internal) -> Vec<ArrayRef> {
    stored4(std::mem::take(&mut d.cand), &d.row_labelled, i)
        .into_iter()
        .map(f32a)
        .collect()
}

const INTERNAL: &str = "equal to the column without _internal: the organisation step reads no OpenAlex data about persons, so every *_internal column equals its full column (org_model.json scheme.internal)";
const OTHER: &str = "0 in the source wherever it is not null, since every option record is listed (org_model.json scheme.other), so the stored remainder is the mass of the dropped candidate rows plus the rounding of the stored members";
const ORG_NOTES: [(&str, &str); 6] = [
    (
        "own_reliability",
        "rho_k, the reliability of the mention's own identifier k fitted with the trust (org_model.json scheme.trust); null when the mention has no own id that maps to ROR",
    ),
    (
        "own_trust",
        "w, the trust of the mention's own identifier in p = w onehot(T) + (1 - w) p_text (org_model.json scheme.trust and scheme.posterior); null when the mention has no own id that maps to ROR, whose w is 0",
    ),
    ("p_other", OTHER),
    ("p_other_masked", OTHER),
    (
        "matcher_chooser",
        "O_r / (1 + O_r), O_r the summed chooser odds of the matcher institutions resolving to this record (org_model.json scheme.p_text and scheme.candidates); null for a record of the own id outside the text's pool",
    ),
    (
        "matcher_student",
        "the largest student probability among the matcher institutions resolving to this record, for a record of the own id outside the text's pool its pair score (org_model.json scheme.pair_scores and scheme.candidates); null when the matcher has no institution for the record",
    ),
];

fn described(mut cols: Vec<Col>) -> Vec<Col> {
    for c in &mut cols {
        let note = if c.name.ends_with("_internal") {
            Some(INTERNAL)
        } else {
            ORG_NOTES.iter().find(|x| x.0 == c.name).map(|x| x.1)
        };
        if let Some(n) = note {
            c.rule = format!("{}; {n}", c.rule);
        }
    }
    cols
}

fn org_m_cols() -> Vec<Col> {
    let s = DataType::Utf8;
    let mut v = vec![
        col(
            "orcid",
            DataType::UInt64,
            Enc::Delta,
            22,
            "ORCID code, see conventions.orcid_code",
        ),
        col("put_code", DataType::UInt64, Enc::Plain, 22, SAME),
        col("host_index", DataType::UInt16, Enc::Plain, 22, SAME),
        col(
            "table",
            DataType::UInt8,
            Enc::Dict,
            19,
            "index into conventions.tables",
        ),
        col(
            "section",
            DataType::UInt8,
            Enc::Dict,
            19,
            "index into conventions.sections",
        ),
        col("form", s.clone(), Enc::Dict, 22, SAME),
        col("country", s.clone(), Enc::Dict, 19, SAME),
        col("city_norm", s.clone(), Enc::Dict, 19, SAME),
        col("region_norm", s.clone(), Enc::Dict, 19, SAME),
        col("disambiguated_id", s.clone(), Enc::Dict, 19, SAME),
        col("disambiguation_source", s.clone(), Enc::Dict, 19, SAME),
        col("own_status", s, Enc::Dict, 19, SAME),
        col(
            "own_rors",
            list_u32(),
            Enc::Dict,
            22,
            "row indices into ror.parquet",
        ),
        col("own_reliability", DataType::Float32, Enc::Plain, 22, R),
        col(
            "own_reliability_internal",
            DataType::Float32,
            Enc::Plain,
            22,
            "rounded; null means equal to own_reliability",
        ),
        col("own_trust", DataType::Float32, Enc::Plain, 22, R),
        col(
            "own_trust_internal",
            DataType::Float32,
            Enc::Plain,
            22,
            "rounded; null means equal to own_trust",
        ),
        col("window_start", DataType::UInt16, Enc::Plain, 22, SAME),
        col("window_end", DataType::UInt16, Enc::Plain, 22, SAME),
        col("undated", DataType::Boolean, Enc::Dict, 19, SAME),
        col("fold", DataType::UInt8, Enc::Delta, 22, SAME),
        col("holdout", DataType::Boolean, Enc::Dict, 22, SAME),
        col("calibration", DataType::Boolean, Enc::Dict, 22, SAME),
        col(
            "n_candidates",
            DataType::UInt8,
            Enc::Plain,
            22,
            "source candidate count, before the drop",
        ),
        col(
            "n_kept",
            DataType::UInt8,
            Enc::Dict,
            22,
            "new: number of this mention's rows in org_candidates",
        ),
        col(
            "top_ror",
            DataType::UInt32,
            Enc::Plain,
            22,
            "row index into ror.parquet",
        ),
        col("p_top", DataType::Float32, Enc::Plain, 19, R),
    ];
    v.extend(dist_cols(19, Internal::Equal));
    v.push(col(
        "has_place",
        DataType::Boolean,
        Enc::Dict,
        22,
        "new: the mention has a row in place_mentions",
    ));
    described(v)
}

fn org_c_cols() -> Vec<Col> {
    let f = DataType::Float32;
    let mut v = vec![
        col(
            "rank",
            DataType::UInt8,
            Enc::Plain,
            22,
            "source rank; ranks of dropped rows are absent",
        ),
        col(
            "ror",
            DataType::UInt32,
            Enc::Plain,
            22,
            "row index into ror.parquet",
        ),
    ];
    v.extend(cand_p_cols(Internal::Equal));
    v.extend([
        col("own", DataType::Boolean, Enc::Dict, 22, SAME),
        col("matcher_chooser", f.clone(), Enc::Bss, 22, R),
        col("matcher_student", f, Enc::Dict, 22, R),
    ]);
    described(v)
}

fn place_keys(o: &Options, s: usize) -> Result<Vec<Key>> {
    let mut out = Vec::new();
    scan(
        &[src(o, "place_mentions")],
        &KEY_COLS,
        |b| {
            let k = keys(&b)?;
            Ok(k.into_iter()
                .filter(|x| shard(x.0) == s)
                .collect::<Vec<Key>>())
        },
        |k| {
            out.extend(k);
            Ok(())
        },
    )?;
    Ok(out)
}

pub fn subset(all: &[Key], part: &[Key]) -> Result<Vec<bool>> {
    let mut j = 0;
    let mut has = Vec::with_capacity(all.len());
    for k in all {
        let hit = j < part.len() && part[j] == *k;
        j += usize::from(hit);
        has.push(hit);
    }
    if j != part.len() {
        bail!("place mention {j} of {} is not in org order", part.len());
    }
    Ok(has)
}

fn ror_cols() -> Vec<Col> {
    vec![col(
        "ror",
        DataType::Utf8,
        Enc::DeltaBytes,
        19,
        "ROR id; row i is code i",
    )]
}

fn ror_ready(o: &Options, log: &Log) -> Result<Vec<String>> {
    let path = file_path(&o.out, "ror");
    if path.exists() {
        return read_ror(o);
    }
    let ror = ror_table(o)?;
    log.line(&format!("{} ROR ids", ror.len()));
    let mut rs = Sink::new(&path, &ror_cols(), BIG)?;
    rs.push(vec![Arc::new(StringArray::from(ror.clone()))])?;
    rs.finish()?;
    Ok(ror)
}

pub fn pack_org(o: &Options, log: &Log) -> Result<Value> {
    let ror = ror_ready(o, log)?;
    let ids = ror_ids(&ror);
    let mt = Table::new("org_mentions", org_m_cols(), BIG, false);
    let ct = Table::new("org_candidates", org_c_cols(), BIG, false);
    let notes = shards(
        o,
        log,
        "org",
        |s| {
            let m = load_shard(&[src(o, "org_mentions")], &ORG_M, s)?;
            let k = keys(&m)?;
            let c = load_cands(&src(o, "org_candidates"), &ORG_C, s)?;
            let has = subset(&k, &place_keys(o, s)?)?;
            let mut d = distribute(&m, &k, &c)?;
            let dropped: u64 = c.runs.iter().map(|r| u64::from(r.total - r.kept)).sum();
            log.line(&format!(
                "org shard {s}: {} mentions, {} runs, {} kept candidates, {dropped} dropped, {} clamps",
                k.len(),
                c.runs.len(),
                c.rows.num_rows(),
                d.clamps
            ));
            let mut a: Vec<ArrayRef> = vec![
                u64a(k.iter().map(|x| Some(x.0)).collect()),
                any_col(&m, "put_code")?.clone(),
                any_col(&m, "host_index")?.clone(),
                u8a(k.iter().map(|x| Some(x.1)).collect()),
                codes_of(str_col(&m, "section")?, &SECTIONS)?,
            ];
            for n in [
                "form",
                "country",
                "city_norm",
                "region_norm",
                "disambiguated_id",
                "disambiguation_source",
                "own_status",
            ] {
                a.push(any_col(&m, n)?.clone());
            }
            a.push(ror_lists(
                any_col(&m, "own_rors")?
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .context("own_rors is not a list")?,
                &ids,
            )?);
            let all = vec![true; k.len()];
            for n in ["own_reliability", "own_trust"] {
                let full = rounded_values(&m, n)?;
                let internal = rounded_values(&m, &format!("{n}_internal"))?;
                let stored = null_equal(&internal, &full, &all);
                a.push(f32a(full));
                a.push(f32a(stored));
            }
            for n in [
                "window_start",
                "window_end",
                "undated",
                "fold",
                "holdout",
                "calibration",
                "n_candidates",
            ] {
                a.push(any_col(&m, n)?.clone());
            }
            a.push(u8a(d.n_kept.iter().map(|&x| Some(x)).collect()));
            a.push(ror_codes(str_col(&m, "top_ror")?, &ids)?);
            a.push(rounded(&m, "p_top")?);
            a.extend(dist_arrays(&d, Internal::Equal));
            a.push(boola(has.into_iter().map(Some).collect()));
            let mut ms = mt.sink(o, s)?;
            ms.push(a)?;
            let mw = ms.finish()?;
            drop(m);
            let r = &c.rows;
            let mut b: Vec<ArrayRef> = vec![
                any_col(r, "rank")?.clone(),
                ror_codes(str_col(r, "ror")?, &ids)?,
            ];
            b.extend(cand_p_arrays(&mut d, Internal::Equal));
            b.push(any_col(r, "own")?.clone());
            b.push(rounded(r, "matcher_chooser")?);
            b.push(rounded(r, "matcher_student")?);
            let mut cs = ct.sink(o, s)?;
            cs.push(b)?;
            let cw = cs.finish()?;
            Ok(json!({
                "rows": rows_note(&[(&mt, &mw), (&ct, &cw)]),
                "clamps": d.clamps,
                "dropped": dropped,
            }))
        },
        |_| Ok(()),
    )?;
    let mw = assemble(o, log, &mt, &notes)?;
    let cw = assemble(o, log, &ct, &notes)?;
    let clamps = note_sum(&notes, "clamps");
    let dropped = note_sum(&notes, "dropped");
    log.line(&format!(
        "org: {} mentions, {} candidates, {dropped} dropped, {clamps} clamped remainders",
        mw[0].rows, cw[0].rows
    ));
    let rw = written(&file_path(&o.out, "ror"))?;
    Ok(json!([
        doc(
            "ror",
            "ROR ids referenced by the source org_mentions.own_rors, org_mentions.top_ror and org_candidates.ror of the packed persons, the candidate rows dropped by conventions.candidate_drop included, sorted by byte order",
            &[rw],
            &ror_cols(),
            BIG,
            "the 0-based row index is the code",
            json!({})
        ),
        doc(
            "org_mentions",
            &aligned(o, "org_mentions.parquet"),
            &mw,
            &mt.cols,
            BIG,
            "orcid, table, put_code, host_index stored",
            json!({"clamped_remainders": clamps, "clamped": CLAMPED, "dropped_columns": ORG_DROPPED.iter().map(|x| (x.0.to_string(), json!(x.1))).collect::<serde_json::Map<String, Value>>()})
        ),
        doc(
            "org_candidates",
            &aligned(o, "org_candidates.parquet"),
            &cw,
            &ct.cols,
            BIG,
            "no key columns: within the same shard order, mention i of org_mentions owns the next n_kept[i] rows; orcid, put_code, host_index and table repeat the mention's",
            json!({"dropped_rows": dropped, "dropped": "rows with p, p_internal, p_masked, p_masked_internal all below 2^-16 are absent, see conventions.candidate_drop"})
        ),
    ]))
}

fn place_m_cols() -> Vec<Col> {
    let f = DataType::Float32;
    let mut v = vec![
        col("disambiguation_source", DataType::Utf8, Enc::Dict, 19, SAME),
        col("eligible", DataType::Boolean, Enc::Dict, 19, SAME),
        col("own_reliability", f.clone(), Enc::Plain, 22, R),
        col("own_reliability_internal", f.clone(), Enc::Plain, 22, R),
        col("own_trust", f.clone(), Enc::Plain, 22, R),
        col("own_trust_internal", f.clone(), Enc::Plain, 22, R),
        col("fold", DataType::UInt8, Enc::Delta, 22, SAME),
        col("holdout", DataType::Boolean, Enc::Dict, 22, SAME),
        col("calibration", DataType::Boolean, Enc::Dict, 19, SAME),
        col(
            "n_candidates",
            DataType::UInt8,
            Enc::Plain,
            22,
            "source candidate count, before the drop",
        ),
        col(
            "n_kept",
            DataType::UInt8,
            Enc::Plain,
            22,
            "new: number of this mention's rows in place_candidates",
        ),
        col("top_geonameid", DataType::UInt32, Enc::Dict, 19, SAME),
        col("p_top", f, Enc::Plain, 22, R),
    ];
    v.extend(dist_cols(22, Internal::Stored));
    v.push(col("evidence", DataType::UInt16, Enc::Plain, 22, SAME));
    v
}

fn place_c_cols() -> Vec<Col> {
    let f = DataType::Float32;
    let mut v = vec![
        col(
            "rank",
            DataType::UInt8,
            Enc::Plain,
            22,
            "source rank; ranks of dropped rows are absent",
        ),
        col("geonameid", DataType::UInt32, Enc::Dict, 22, SAME),
    ];
    v.extend(cand_p_cols(Internal::Stored));
    v.extend([
        col("own", DataType::Boolean, Enc::Dict, 22, SAME),
        col("name_flags", DataType::UInt8, Enc::Dict, 22, SAME),
        col("named", DataType::Boolean, Enc::Dict, 22, SAME),
        col("org_agreement", f.clone(), Enc::Plain, 22, R),
        col(
            "org_agreement_internal",
            f.clone(),
            Enc::Plain,
            22,
            "rounded; null means equal to org_agreement",
        ),
        col(
            "org_agreement_masked",
            f.clone(),
            Enc::Plain,
            22,
            "rounded; null means equal to org_agreement",
        ),
        col(
            "org_agreement_masked_internal",
            f.clone(),
            Enc::Plain,
            22,
            "rounded; null means equal to the decoded org_agreement_internal",
        ),
        col("prior_share", f.clone(), Enc::Plain, 22, R),
        col("oa_share", f, Enc::Plain, 22, R),
    ]);
    v
}

fn org_shared(o: &Options, s: usize) -> Result<RecordBatch> {
    let mut cols = KEY_COLS.to_vec();
    cols.extend(SHARED);
    load_shard(&[src(o, "org_mentions")], &cols, s)
}

fn equal_rows(a: &RecordBatch, ai: &[usize], b: &RecordBatch) -> Result<()> {
    for n in SHARED {
        let x = str_col(a, n)?;
        let y = str_col(b, n)?;
        for (j, &i) in ai.iter().enumerate() {
            if opt_str(x, i) != opt_str(y, j) {
                bail!("place mention {j} differs from its org mention in {n}");
            }
        }
    }
    Ok(())
}

fn places_in(has: &[bool]) -> Vec<usize> {
    has.iter()
        .enumerate()
        .filter(|x| *x.1)
        .map(|x| x.0)
        .collect()
}

pub fn pack_place(o: &Options, log: &Log) -> Result<Value> {
    let mt = Table::new("place_mentions", place_m_cols(), BIG, false);
    let ct = Table::new("place_candidates", place_c_cols(), BIG, false);
    let notes = shards(
        o,
        log,
        "place",
        |s| {
            let org = org_shared(o, s)?;
            let ok = keys(&org)?;
            let m = load_shard(&[src(o, "place_mentions")], &PLACE_M, s)?;
            let k = keys(&m)?;
            let has = subset(&ok, &k)?;
            equal_rows(&org, &places_in(&has), &m)?;
            let c = load_cands(&src(o, "place_candidates"), &PLACE_C, s)?;
            let mut d = distribute(&m, &k, &c)?;
            let dropped: u64 = c.runs.iter().map(|r| u64::from(r.total - r.kept)).sum();
            log.line(&format!(
                "place shard {s}: {} mentions, {} runs, {} kept candidates, {dropped} dropped, {} clamps",
                k.len(),
                c.runs.len(),
                c.rows.num_rows(),
                d.clamps
            ));
            let mut a: Vec<ArrayRef> = vec![
                any_col(&m, "disambiguation_source")?.clone(),
                any_col(&m, "eligible")?.clone(),
            ];
            for n in [
                "own_reliability",
                "own_reliability_internal",
                "own_trust",
                "own_trust_internal",
            ] {
                a.push(rounded(&m, n)?);
            }
            for n in ["fold", "holdout", "calibration", "n_candidates"] {
                a.push(any_col(&m, n)?.clone());
            }
            a.push(u8a(d.n_kept.iter().map(|&x| Some(x)).collect()));
            a.push(any_col(&m, "top_geonameid")?.clone());
            a.push(rounded(&m, "p_top")?);
            a.extend(dist_arrays(&d, Internal::Stored));
            a.push(any_col(&m, "evidence")?.clone());
            let mut ms = mt.sink(o, s)?;
            ms.push(a)?;
            let mw = ms.finish()?;
            drop(m);
            let r = &c.rows;
            let mut b: Vec<ArrayRef> = vec![
                any_col(r, "rank")?.clone(),
                any_col(r, "geonameid")?.clone(),
            ];
            b.extend(cand_p_arrays(&mut d, Internal::Stored));
            for n in ["own", "name_flags", "named"] {
                b.push(any_col(r, n)?.clone());
            }
            let ag: Vec<Vec<Option<f32>>> = AGREEMENT
                .iter()
                .map(|n| rounded_values(r, n))
                .collect::<Result<_>>()?;
            let all = vec![true; r.num_rows()];
            b.push(f32a(ag[0].clone()));
            b.push(f32a(null_equal(&ag[1], &ag[0], &all)));
            b.push(f32a(null_equal(&ag[2], &ag[0], &all)));
            b.push(f32a(null_equal(&ag[3], &ag[1], &all)));
            b.push(rounded(r, "prior_share")?);
            b.push(rounded(r, "oa_share")?);
            let mut cs = ct.sink(o, s)?;
            cs.push(b)?;
            let cw = cs.finish()?;
            Ok(json!({
                "rows": rows_note(&[(&mt, &mw), (&ct, &cw)]),
                "clamps": d.clamps,
                "dropped": dropped,
            }))
        },
        |_| Ok(()),
    )?;
    let mw = assemble(o, log, &mt, &notes)?;
    let cw = assemble(o, log, &ct, &notes)?;
    let clamps = note_sum(&notes, "clamps");
    let dropped = note_sum(&notes, "dropped");
    log.line(&format!(
        "place: {} mentions, {} candidates, {dropped} dropped, {clamps} clamped remainders",
        mw[0].rows, cw[0].rows
    ));
    Ok(json!([
        doc(
            "place_mentions",
            &aligned(o, "place_mentions.parquet"),
            &mw,
            &mt.cols,
            BIG,
            "no key columns: the rows are the org_mentions rows with has_place true, in the same order; orcid, put_code, host_index, table, section, city_norm, region_norm and country are those of that org_mentions row",
            json!({"clamped_remainders": clamps, "clamped": CLAMPED})
        ),
        doc(
            "place_candidates",
            &aligned(o, "place_candidates.parquet"),
            &cw,
            &ct.cols,
            BIG,
            "no key columns: within the same shard order, place mention i owns the next n_kept[i] rows; orcid, put_code, host_index and table repeat that place mention's",
            json!({"dropped_rows": dropped, "dropped": "rows with p, p_internal, p_masked, p_masked_internal all below 2^-16 are absent, see conventions.candidate_drop"})
        ),
    ]))
}

const AGREEMENT: [&str; 4] = [
    "org_agreement",
    "org_agreement_internal",
    "org_agreement_masked",
    "org_agreement_masked_internal",
];

fn f64s(a: &ArrayRef) -> Result<Vec<Option<f64>>> {
    f32s_of(a)
}

pub fn read_ror(o: &Options) -> Result<Vec<String>> {
    let b = load_all(&[file_path(&o.out, "ror")], &["ror"])?;
    Ok(str_col(&b, "ror")?
        .iter()
        .map(|x| x.unwrap_or_default().to_string())
        .collect())
}

pub fn ror_text(a: &ArrayRef, ror: &[String]) -> Result<Vec<Option<String>>> {
    let x = a
        .as_any()
        .downcast_ref::<UInt32Array>()
        .context("ror codes are not u32")?;
    Ok(x.iter()
        .map(|v| v.map(|i| ror[i as usize].clone()))
        .collect())
}

pub fn texts_of(a: &ArrayRef) -> Result<Vec<Option<String>>> {
    Ok(a.as_any()
        .downcast_ref::<StringArray>()
        .context("not text")?
        .iter()
        .map(|x| x.map(str::to_string))
        .collect())
}

pub fn coded(a: &ArrayRef, list: &[&str]) -> Result<Vec<Option<String>>> {
    Ok(a.as_any()
        .downcast_ref::<UInt8Array>()
        .context("not u8 codes")?
        .iter()
        .map(|v| v.map(|i| list.get(i as usize).copied().unwrap_or("?").to_string()))
        .collect())
}

pub fn list_texts(a: &ArrayRef, ror: Option<&[String]>) -> Result<Vec<Option<Vec<String>>>> {
    let l = a
        .as_any()
        .downcast_ref::<ListArray>()
        .context("not a list")?;
    let off = l.value_offsets();
    let mut out = Vec::with_capacity(l.len());
    for i in 0..l.len() {
        if !l.is_valid(i) {
            out.push(None);
            continue;
        }
        let r = off[i] as usize..off[i + 1] as usize;
        let v: Vec<String> = match ror {
            Some(t) => {
                let x = l
                    .values()
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .context("not u32")?;
                r.map(|j| t[x.value(j) as usize].clone()).collect()
            }
            None => {
                let x = l
                    .values()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .context("not text")?;
                r.map(|j| x.value(j).to_string()).collect()
            }
        };
        out.push(Some(v));
    }
    Ok(out)
}

fn same(rep: &mut Report, name: &str, pkg: &RecordBatch, src: &RecordBatch) -> Result<()> {
    let a = any_col(pkg, name)?;
    let b = any_col(src, name)?;
    if a.len() == b.len() && a.as_ref() == b.as_ref() {
        rep.exact(name, (0..a.len()).map(|_| true), (0..b.len()).map(|_| true));
    } else {
        rep.exact(
            name,
            (0..a.len()).map(|i| a.slice(i, 1).to_data()),
            (0..b.len()).map(|i| b.slice(i, 1).to_data()),
        );
    }
    Ok(())
}

fn approx(rep: &mut Report, name: &str, pkg: &RecordBatch, src: &RecordBatch) -> Result<()> {
    rep.rounded(name, f64s(any_col(pkg, name)?)?, f64s(any_col(src, name)?)?);
    Ok(())
}

pub struct Decoded {
    pub none: [Vec<Option<f32>>; 4],
    pub other: [Vec<Option<f32>>; 4],
    pub cand: [Vec<Option<f32>>; 4],
}

fn opt32(a: &ArrayRef) -> Result<Vec<Option<f32>>> {
    Ok(a.as_any()
        .downcast_ref::<PrimitiveArray<Float32Type>>()
        .context("not f32")?
        .iter()
        .collect())
}

fn read4(b: &RecordBatch, names: &[&str; 4]) -> Result<[F32s; 4]> {
    let mut out: [F32s; 4] = Default::default();
    for (o, n) in out.iter_mut().zip(names) {
        *o = opt32(any_col(b, n)?)?;
    }
    Ok(out)
}

pub fn decode_dist(
    pm: &RecordBatch,
    pc: &RecordBatch,
    labelled: &[bool],
    row_labelled: &[bool],
    i: Internal,
) -> Result<Decoded> {
    Ok(Decoded {
        none: decoded4(read4(pm, &NONE_COLS)?, labelled, i),
        other: decoded4(read4(pm, &OTHER_COLS)?, labelled, i),
        cand: decoded4(read4(pc, &P)?, row_labelled, i),
    })
}

pub fn check_dist(
    rep: &mut Report,
    mrep: &mut Report,
    dec: &Decoded,
    n_kept: &[u8],
    m: &RecordBatch,
    c: &Cands,
    keys: &[Key],
) -> Result<bool> {
    let n_cand = prim::<UInt8Type>(m, "n_candidates")?;
    let mut dropped: Vec<[f64; 4]> = vec![[0.0; 4]; keys.len()];
    let mut src_kept = vec![0u8; keys.len()];
    let mut r = 0usize;
    let mut aligned = true;
    for (i, key) in keys.iter().enumerate() {
        if n_cand.value(i) > 0 {
            match c.runs.get(r) {
                Some(run) if run.key == *key && run.total == u32::from(n_cand.value(i)) => {
                    dropped[i] = run.dropped;
                    src_kept[i] = run.kept as u8;
                }
                _ => aligned = false,
            }
            r += 1;
        }
    }
    mrep.exact(
        "n_kept_matches_drop_rule",
        n_kept.iter().copied(),
        src_kept.iter().copied(),
    );
    for v in 0..4 {
        let srcn = f64s(any_col(m, NONE_COLS[v])?)?;
        mrep.rounded(
            NONE_COLS[v],
            dec.none[v].iter().map(|x| x.map(f64::from)),
            srcn,
        );
        let srco = f64s(any_col(m, OTHER_COLS[v])?)?;
        let devs: Vec<f64> = dec.other[v]
            .iter()
            .zip(&srco)
            .zip(&dropped)
            .filter_map(|((d, s), dr)| match (d, s) {
                (Some(x), Some(y)) => Some(f64::from(*x) - (y + dr[v])),
                (None, None) => None,
                _ => Some(f64::INFINITY),
            })
            .collect();
        mrep.within(
            &format!("{}_is_source_plus_dropped_mass", OTHER_COLS[v]),
            "absolute difference <= 2^-12",
            devs,
            SUM,
        );
        rep.rounded(
            P[v],
            dec.cand[v].iter().map(|x| x.map(f64::from)),
            f64s(any_col(&c.rows, P[v])?)?,
        );
        let mut k = 0usize;
        let mut devs = Vec::with_capacity(keys.len());
        for (i, &nk) in n_kept.iter().enumerate() {
            let s: f64 = (k..k + nk as usize)
                .map(|j| f64::from(dec.cand[v].get(j).copied().flatten().unwrap_or(0.0)))
                .sum();
            k += nk as usize;
            if let (Some(a), Some(b)) = (dec.none[v][i], dec.other[v][i]) {
                devs.push(s + f64::from(a) + f64::from(b) - 1.0);
            }
        }
        mrep.within(&format!("sum_{}", P[v]), "|sum - 1| <= 2^-12", devs, SUM);
    }
    Ok(aligned && r == c.runs.len())
}

fn labels(pm: &RecordBatch, n_kept: &[u8]) -> Result<(Vec<bool>, Vec<bool>)> {
    let t = any_col(pm, "own_trust")?;
    let l: Vec<bool> = (0..t.len()).map(|i| t.is_valid(i)).collect();
    let mut rows = Vec::new();
    for (x, &n) in l.iter().zip(n_kept) {
        rows.extend(std::iter::repeat_n(*x, n as usize));
    }
    Ok((l, rows))
}

fn nkept(pm: &RecordBatch) -> Result<Vec<u8>> {
    Ok(prim::<UInt8Type>(pm, "n_kept")?.values().to_vec())
}

pub fn verify_org(o: &Options, log: &Log) -> Result<Vec<Report>> {
    let ror = read_ror(o)?;
    let mut mr = Report::new("org_mentions");
    let mut cr = Report::new("org_candidates");
    let mut pkg = Package {
        mentions: Reader::new(
            vec![file_path(&o.out, "org_mentions")],
            &names(&org_m_cols()),
        )?,
        candidates: Reader::new(
            vec![file_path(&o.out, "org_candidates")],
            &names(&org_c_cols()),
        )?,
    };
    covered(
        &mut mr,
        &[src(o, "org_mentions")],
        &ORG_M,
        &ORG_DROPPED.map(|x| x.0),
    )?;
    let mut cand_cols = KEY_COLS.to_vec();
    cand_cols.extend(ORG_C);
    covered(&mut cr, &[src(o, "org_candidates")], &cand_cols, &[])?;
    for s in 0..SHARDS {
        let mut msrc = Rows::shard(&[src(o, "org_mentions")], &ORG_M, s)?;
        let mut cands = CandRuns::new(&src(o, "org_candidates"), &ORG_C, s)?;
        let mut aligned = true;
        while let Some(m) = msrc.next_batch()? {
            if m.num_rows() == 0 {
                continue;
            }
            aligned &= verify_org_rows(&m, &mut cands, &mut pkg, &ror, s, &mut mr, &mut cr)?;
        }
        let left = cands.rest()?;
        cr.source_rows += left.iter().map(|r| u64::from(r.total)).sum::<u64>();
        cr.dropped += left
            .iter()
            .map(|r| u64::from(r.total - r.kept))
            .sum::<u64>();
        mr.fact("candidate_runs_follow_mentions", aligned && left.is_empty());
        log.line(&format!("verified org shard {s}"));
    }
    mr.fact("package_fully_read", pkg.mentions.done()?);
    cr.fact("package_fully_read", pkg.candidates.done()?);
    mr.source_bytes = bytes_of(&[src(o, "org_mentions")]);
    cr.source_bytes = bytes_of(&[src(o, "org_candidates")]);
    mr.package_bytes = bytes_of(&[file_path(&o.out, "org_mentions"), file_path(&o.out, "ror")]);
    cr.package_bytes = bytes_of(&[file_path(&o.out, "org_candidates")]);
    Ok(vec![mr, cr])
}

pub struct Package {
    pub mentions: Reader,
    pub candidates: Reader,
}

fn with_candidates(m: &RecordBatch) -> Result<usize> {
    Ok(prim::<UInt8Type>(m, "n_candidates")?
        .values()
        .iter()
        .filter(|&&x| x > 0)
        .count())
}

fn verify_org_rows(
    m: &RecordBatch,
    cands: &mut CandRuns,
    pkg: &mut Package,
    ror: &[String],
    s: usize,
    mr: &mut Report,
    cr: &mut Report,
) -> Result<bool> {
    let k = keys(m)?;
    let c = cands.take(with_candidates(m)?)?;
    let pm = pkg.mentions.take(m.num_rows())?;
    let nk = nkept(&pm)?;
    let total: usize = nk.iter().map(|&x| x as usize).sum();
    let pc = pkg.candidates.take(total)?;
    mr.source_rows += m.num_rows() as u64;
    mr.package_rows += pm.num_rows() as u64;
    cr.source_rows += c.runs.iter().map(|r| u64::from(r.total)).sum::<u64>();
    cr.package_rows += pc.num_rows() as u64;
    cr.dropped += c
        .runs
        .iter()
        .map(|r| u64::from(r.total - r.kept))
        .sum::<u64>();
    let codes = prim::<UInt64Type>(&pm, "orcid")?;
    mr.exact(
        "shard",
        codes.values().iter().map(|&x| shard(x)),
        (0..pm.num_rows()).map(|_| s),
    );
    mr.exact(
        "orcid",
        codes.values().iter().map(|&x| Some(decode(x))),
        texts_of(any_col(m, "orcid")?)?,
    );
    mr.exact(
        "table",
        coded(any_col(&pm, "table")?, &TABLES)?,
        texts_of(any_col(m, "table")?)?,
    );
    mr.exact(
        "section",
        coded(any_col(&pm, "section")?, &SECTIONS)?,
        texts_of(any_col(m, "section")?)?,
    );
    for n in [
        "put_code",
        "host_index",
        "form",
        "country",
        "city_norm",
        "region_norm",
        "disambiguated_id",
        "disambiguation_source",
        "own_status",
        "window_start",
        "window_end",
        "undated",
        "fold",
        "holdout",
        "calibration",
        "n_candidates",
    ] {
        same(mr, n, &pm, m)?;
    }
    mr.exact(
        "own_rors",
        list_texts(any_col(&pm, "own_rors")?, Some(ror))?,
        list_texts(any_col(m, "own_rors")?, None)?,
    );
    mr.exact(
        "top_ror",
        ror_text(any_col(&pm, "top_ror")?, ror)?,
        texts_of(any_col(m, "top_ror")?)?,
    );
    for n in ["own_reliability", "own_trust", "p_top"] {
        approx(mr, n, &pm, m)?;
    }
    let all = vec![true; pm.num_rows()];
    for n in ["own_reliability", "own_trust"] {
        let internal = format!("{n}_internal");
        let dec = coalesce(
            &opt32(any_col(&pm, &internal)?)?,
            &opt32(any_col(&pm, n)?)?,
            &all,
        );
        mr.rounded(
            &internal,
            dec.into_iter().map(|x| x.map(f64::from)),
            f64s(any_col(m, &internal)?)?,
        );
    }
    let (l, rl) = labels(&pm, &nk)?;
    let dec = decode_dist(&pm, &pc, &l, &rl, Internal::Equal)?;
    let aligned = check_dist(cr, mr, &dec, &nk, m, &c, &k)?;
    let r = &c.rows;
    same(cr, "rank", &pc, r)?;
    cr.exact(
        "ror",
        ror_text(any_col(&pc, "ror")?, ror)?,
        texts_of(any_col(r, "ror")?)?,
    );
    same(cr, "own", &pc, r)?;
    for n in ["matcher_chooser", "matcher_student"] {
        approx(cr, n, &pc, r)?;
    }
    Ok(aligned)
}

const CHUNK: usize = 1 << 17;

pub fn verify_place(o: &Options, log: &Log) -> Result<Vec<Report>> {
    let mut mr = Report::new("place_mentions");
    let mut cr = Report::new("place_candidates");
    let mut org_reader = Reader::new(
        vec![file_path(&o.out, "org_mentions")],
        &[
            "orcid",
            "table",
            "put_code",
            "host_index",
            "section",
            "city_norm",
            "region_norm",
            "country",
            "has_place",
        ],
    )?;
    let mut pkg = Package {
        mentions: Reader::new(
            vec![file_path(&o.out, "place_mentions")],
            &names(&place_m_cols()),
        )?,
        candidates: Reader::new(
            vec![file_path(&o.out, "place_candidates")],
            &names(&place_c_cols()),
        )?,
    };
    covered(&mut mr, &[src(o, "place_mentions")], &PLACE_M, &[])?;
    let mut cand_cols = KEY_COLS.to_vec();
    cand_cols.extend(PLACE_C);
    covered(&mut cr, &[src(o, "place_candidates")], &cand_cols, &[])?;
    let org_counts = super::topic::package_counts(&file_path(&o.out, "org_mentions"))?;
    for (s, &org_n) in org_counts.iter().enumerate() {
        let mut msrc = Rows::shard(&[src(o, "place_mentions")], &PLACE_M, s)?;
        let mut cands = CandRuns::new(&src(o, "place_candidates"), &PLACE_C, s)?;
        let mut aligned = true;
        let mut left_org = org_n;
        while left_org > 0 {
            let n = CHUNK.min(left_org);
            left_org -= n;
            let org = org_reader.take(n)?;
            aligned &= verify_place_rows(&org, &mut msrc, &mut cands, &mut pkg, &mut mr, &mut cr)?;
        }
        mr.source_rows += msrc.rest()?;
        let left = cands.rest()?;
        cr.source_rows += left.iter().map(|r| u64::from(r.total)).sum::<u64>();
        cr.dropped += left
            .iter()
            .map(|r| u64::from(r.total - r.kept))
            .sum::<u64>();
        mr.fact("candidate_runs_follow_mentions", aligned && left.is_empty());
        log.line(&format!("verified place shard {s}"));
    }
    mr.fact("org_package_fully_read", org_reader.done()?);
    mr.fact("package_fully_read", pkg.mentions.done()?);
    cr.fact("package_fully_read", pkg.candidates.done()?);
    mr.source_bytes = bytes_of(&[src(o, "place_mentions")]);
    cr.source_bytes = bytes_of(&[src(o, "place_candidates")]);
    mr.package_bytes = bytes_of(&[file_path(&o.out, "place_mentions")]);
    cr.package_bytes = bytes_of(&[file_path(&o.out, "place_candidates")]);
    Ok(vec![mr, cr])
}

fn verify_place_rows(
    org: &RecordBatch,
    msrc: &mut Rows,
    cands: &mut CandRuns,
    pkg: &mut Package,
    mr: &mut Report,
    cr: &mut Report,
) -> Result<bool> {
    let has = bools(org, "has_place")?;
    let idx: Vec<usize> = (0..org.num_rows()).filter(|&i| has.value(i)).collect();
    let m = msrc.take_some(idx.len())?;
    let k = keys(&m)?;
    let c = cands.take(with_candidates(&m)?)?;
    let pm = pkg.mentions.take(idx.len())?;
    let nk = nkept(&pm)?;
    let total: usize = nk.iter().map(|&x| x as usize).sum();
    let pc = pkg.candidates.take(total)?;
    mr.source_rows += m.num_rows() as u64;
    mr.package_rows += pm.num_rows() as u64;
    cr.source_rows += c.runs.iter().map(|r| u64::from(r.total)).sum::<u64>();
    cr.package_rows += pc.num_rows() as u64;
    cr.dropped += c
        .runs
        .iter()
        .map(|r| u64::from(r.total - r.kept))
        .sum::<u64>();
    let oc = prim::<UInt64Type>(org, "orcid")?;
    mr.exact(
        "orcid",
        idx.iter().map(|&i| Some(decode(oc.value(i)))),
        texts_of(any_col(&m, "orcid")?)?,
    );
    let ot = coded(any_col(org, "table")?, &TABLES)?;
    mr.exact(
        "table",
        idx.iter().map(|&i| ot[i].clone()),
        texts_of(any_col(&m, "table")?)?,
    );
    let os = coded(any_col(org, "section")?, &SECTIONS)?;
    mr.exact(
        "section",
        idx.iter().map(|&i| os[i].clone()),
        texts_of(any_col(&m, "section")?)?,
    );
    let op = prim::<UInt64Type>(org, "put_code")?;
    mr.exact(
        "put_code",
        idx.iter().map(|&i| opt(op, i)),
        prim::<UInt64Type>(&m, "put_code")?.iter(),
    );
    let oh = prim::<UInt16Type>(org, "host_index")?;
    mr.exact(
        "host_index",
        idx.iter().map(|&i| opt(oh, i)),
        prim::<UInt16Type>(&m, "host_index")?.iter(),
    );
    for n in ["city_norm", "region_norm", "country"] {
        let a = texts_of(any_col(org, n)?)?;
        mr.exact(
            n,
            idx.iter().map(|&i| a[i].clone()),
            texts_of(any_col(&m, n)?)?,
        );
    }
    for n in [
        "disambiguation_source",
        "eligible",
        "fold",
        "holdout",
        "calibration",
        "n_candidates",
        "top_geonameid",
        "evidence",
    ] {
        same(mr, n, &pm, &m)?;
    }
    for n in [
        "own_reliability",
        "own_reliability_internal",
        "own_trust",
        "own_trust_internal",
        "p_top",
    ] {
        approx(mr, n, &pm, &m)?;
    }
    let (l, rl) = labels(&pm, &nk)?;
    let dec = decode_dist(&pm, &pc, &l, &rl, Internal::Stored)?;
    let aligned = check_dist(cr, mr, &dec, &nk, &m, &c, &k)?;
    let r = &c.rows;
    for n in ["rank", "geonameid", "own", "name_flags", "named"] {
        same(cr, n, &pc, r)?;
    }
    let ag: Vec<Vec<Option<f32>>> = AGREEMENT
        .iter()
        .map(|n| opt32(any_col(&pc, n)?))
        .collect::<Result<_>>()?;
    let all = vec![true; pc.num_rows()];
    let a1 = coalesce(&ag[1], &ag[0], &all);
    let decs = [
        ag[0].clone(),
        a1.clone(),
        coalesce(&ag[2], &ag[0], &all),
        coalesce(&ag[3], &a1, &all),
    ];
    for (n, d) in AGREEMENT.iter().zip(decs) {
        cr.rounded(
            n,
            d.into_iter().map(|x| x.map(f64::from)),
            f64s(any_col(r, n)?)?,
        );
    }
    for n in ["prior_share", "oa_share"] {
        approx(cr, n, &pc, r)?;
    }
    Ok(aligned)
}

pub fn org_affiliations(o: &Options, s: usize) -> Result<Vec<(u64, u64, u8)>> {
    let mut out = Vec::new();
    scan(
        &[src(o, "org_mentions")],
        &["orcid", "table", "put_code", "section"],
        |b| {
            let t = str_col(&b, "table")?;
            let p = prim::<UInt64Type>(&b, "put_code")?;
            let sec = str_col(&b, "section")?;
            let c = codes(&b)?;
            let mut v = Vec::new();
            for (i, &ci) in c.iter().enumerate() {
                if shard(ci) == s && t.value(i) == TABLES[0] {
                    v.push((
                        ci,
                        opt(p, i).unwrap_or(NONE),
                        index(&SECTIONS, opt_str(sec, i).unwrap_or(""))?,
                    ));
                }
            }
            Ok(v)
        },
        |v| {
            out.extend(v);
            Ok(())
        },
    )?;
    Ok(out)
}
