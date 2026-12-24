use super::*;
use crate::mention::SECTIONS;
use crate::role::{CLUSTERS, MEASURES};
use arrow_array::types::{UInt8Type, UInt32Type};

const BINS: usize = 8;
const FORM_SRC: [&str; 9] = [
    "role_id", "section", "text", "mentions", "labelled", "measure", "bin", "count", "p",
];
const MODELS: [&str; 4] = ["org", "place", "role", "topic"];

#[derive(Clone, Debug, PartialEq)]
pub struct Form {
    pub role_id: Option<u32>,
    pub section: String,
    pub text: Option<String>,
    pub mentions: u32,
    pub labelled: u32,
}

#[derive(Default)]
pub struct Parser {
    form: Option<Form>,
    want: Vec<usize>,
    at: usize,
}

pub struct Parsed {
    pub forms: Vec<Form>,
    pub count: Vec<u32>,
    pub p: Vec<f64>,
}

impl Parser {
    pub fn feed(&mut self, b: &RecordBatch) -> Result<Parsed> {
        let id = prim::<UInt32Type>(b, "role_id")?;
        let section = str_col(b, "section")?;
        let text = str_col(b, "text")?;
        let mentions = prim::<UInt32Type>(b, "mentions")?;
        let labelled = prim::<UInt32Type>(b, "labelled")?;
        let measure = str_col(b, "measure")?;
        let bin = prim::<UInt8Type>(b, "bin")?;
        let count = prim::<UInt32Type>(b, "count")?;
        let p = prim::<Float64Type>(b, "p")?;
        let mut out = Parsed {
            forms: Vec::new(),
            count: Vec::with_capacity(b.num_rows()),
            p: Vec::with_capacity(b.num_rows()),
        };
        for i in 0..b.num_rows() {
            let row = Form {
                role_id: opt(id, i),
                section: section.value(i).to_string(),
                text: opt_str(text, i).map(str::to_string),
                mentions: mentions.value(i),
                labelled: labelled.value(i),
            };
            if self.at == 0 {
                self.want = measures(index(&SECTIONS, section.value(i))?);
                out.forms.push(row.clone());
                self.form = Some(row);
            } else if self.form.as_ref() != Some(&row) {
                bail!("role_forms row {i} changes form inside a block");
            }
            let m = self.want[self.at / BINS];
            if measure.value(i) != MEASURES[m] || usize::from(bin.value(i)) != self.at % BINS {
                bail!("role_forms row {i} is out of measure and bin order");
            }
            out.count.push(count.value(i));
            out.p.push(p.value(i));
            self.at += 1;
            if self.at == self.want.len() * BINS {
                self.at = 0;
            }
        }
        Ok(out)
    }

    pub fn closed(&self) -> bool {
        self.at == 0
    }
}

fn form_cols() -> Vec<Col> {
    vec![
        col(
            "role_id",
            DataType::UInt32,
            Enc::Delta,
            19,
            "as in the source",
        ),
        col("section", DataType::Utf8, Enc::Dict, 19, "as in the source"),
        col(
            "text",
            DataType::Utf8,
            Enc::DeltaBytes,
            22,
            "as in the source",
        ),
        col(
            "mentions",
            DataType::UInt32,
            Enc::Delta,
            22,
            "as in the source",
        ),
        col(
            "labelled",
            DataType::UInt32,
            Enc::Delta,
            19,
            "as in the source",
        ),
    ]
}

fn value_cols() -> Vec<Col> {
    vec![
        col("count", DataType::UInt32, Enc::Dict, 19, "as in the source"),
        col("p", DataType::Float32, Enc::Bss, 19, "rounded"),
    ]
}

fn member_cols() -> Vec<Col> {
    vec![col("p", DataType::Float32, Enc::Bss, 22, "rounded")]
}

fn cluster_cols() -> Vec<Col> {
    let same = "as in the source";
    vec![
        col("cluster", DataType::UInt8, Enc::Dict, 19, same),
        col("name", DataType::Utf8, Enc::Dict, 19, same),
        col("titles", list_str(), Enc::Dict, 19, same),
        col("forms_clustered", DataType::UInt32, Enc::Dict, 19, same),
        col("forms_assigned", DataType::UInt32, Enc::Dict, 19, same),
        col("mentions", DataType::Float32, Enc::Dict, 19, "rounded"),
        col("measure", DataType::Utf8, Enc::Dict, 19, same),
        col("bin", DataType::UInt8, Enc::Dict, 19, same),
        col("centroid", DataType::Float32, Enc::Dict, 19, "rounded"),
    ]
}

fn form_arrays(forms: &[Form]) -> Vec<ArrayRef> {
    vec![
        u32a(forms.iter().map(|f| f.role_id).collect()),
        Arc::new(StringArray::from(
            forms
                .iter()
                .map(|f| Some(f.section.as_str()))
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            forms.iter().map(|f| f.text.as_deref()).collect::<Vec<_>>(),
        )),
        u32a(forms.iter().map(|f| Some(f.mentions)).collect()),
        u32a(forms.iter().map(|f| Some(f.labelled)).collect()),
    ]
}

fn src(o: &Options, name: &str) -> PathBuf {
    o.align.join(format!("{name}.parquet"))
}

fn member_rows(b: &RecordBatch, start: u64, forms: &[(Option<u32>, String)]) -> Result<()> {
    let id = prim::<UInt32Type>(b, "role_id")?;
    let section = str_col(b, "section")?;
    let cluster = prim::<UInt8Type>(b, "cluster")?;
    for i in 0..b.num_rows() {
        let r = start as usize + i;
        let f = forms
            .get(r / CLUSTERS)
            .with_context(|| format!("role_membership row {r} beyond the forms"))?;
        if usize::from(cluster.value(i)) != r % CLUSTERS
            || opt(id, i) != f.0
            || section.value(i) != f.1
        {
            bail!("role_membership row {r} does not follow the forms");
        }
    }
    Ok(())
}

fn package_keys(o: &Options) -> Result<Vec<(Option<u32>, String)>> {
    let b = load_all(&[file_path(&o.out, "role_forms")], &["role_id", "section"])?;
    let id = prim::<UInt32Type>(&b, "role_id")?;
    let section = str_col(&b, "section")?;
    Ok((0..b.num_rows())
        .map(|i| (opt(id, i), section.value(i).to_string()))
        .collect())
}

pub fn pack(o: &Options, log: &Log) -> Result<Value> {
    let fc = form_cols();
    let vc = value_cols();
    let (fpath, vpath) = (
        file_path(&o.out, "role_forms"),
        file_path(&o.out, "role_form_values"),
    );
    let mpath = file_path(&o.out, "role_membership");
    if !(fpath.exists() && vpath.exists()) {
        let mut fs = Sink::new(&fpath, &fc, BIG)?;
        let mut vs = Sink::new(&vpath, &vc, HUGE)?;
        let mut parser = Parser::default();
        scan(&[src(o, "role_forms")], &FORM_SRC, Ok, |b| {
            let x = parser.feed(&b)?;
            fs.push(form_arrays(&x.forms))?;
            vs.push(vec![
                u32a(x.count.into_iter().map(Some).collect()),
                f32a(x.p.into_iter().map(|v| Some(r14(v))).collect()),
            ])
        })?;
        if !parser.closed() {
            bail!("role_forms ends inside a form");
        }
        let fw = fs.finish()?;
        let vw = vs.finish()?;
        log.line(&format!(
            "role_forms: {} forms, {} values",
            fw.rows, vw.rows
        ));
    }
    let mc = member_cols();
    if !mpath.exists() {
        let keys = package_keys(o)?;
        let mut ms = Sink::new(&mpath, &mc, BIG)?;
        let mut start = 0u64;
        scan(
            &[src(o, "role_membership")],
            &["role_id", "section", "cluster", "p"],
            Ok,
            |b| {
                member_rows(&b, start, &keys)?;
                start += b.num_rows() as u64;
                ms.push(vec![round_col(any_col(&b, "p")?)?])
            },
        )?;
        if start != (keys.len() * CLUSTERS) as u64 {
            bail!("role_membership has {start} rows for {} forms", keys.len());
        }
        ms.finish()?;
    }
    let cc = cluster_cols();
    let cpath = file_path(&o.out, "role_clusters");
    if !cpath.exists() {
        let c = load_all(
            &[src(o, "role_clusters")],
            &cc.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(),
        )?;
        let mut cs = Sink::new(&cpath, &cc, BIG)?;
        cs.push(
            cc.iter()
                .map(|x| {
                    let a = any_col(&c, &x.name)?;
                    if x.dt == DataType::Float32 {
                        round_col(a)
                    } else if x.dt == list_str() {
                        relist(a)
                    } else {
                        Ok(a.clone())
                    }
                })
                .collect::<Result<_>>()?,
        )?;
        cs.finish()?;
    }
    let mut models = Vec::new();
    for m in MODELS {
        let name = format!("{m}_model.json");
        let dst = o.out.join(format!("{name}.zst"));
        if !dst.exists() {
            copy_zstd(o, &o.align.join(&name), &dst, 19)?;
        }
        models.push(json!({"file": format!("{name}.zst"), "source": aligned(o, &name), "bytes": std::fs::metadata(&dst)?.len(), "decode": format!("zstd decompression gives the source bytes, except that {}", crate::pack::portable_rule(&o.roots))}));
    }
    Ok(json!([
        doc("role_forms", &format!("{} (form columns)", aligned(o, "role_forms.parquet")), &[written(&fpath)?], &fc, BIG,
            "one row per form; the form's source rows are its 8 bins of each measure of conventions.measures_by_section[section] in that order",
            json!({})),
        doc("role_form_values", &format!("{} (count, p)", aligned(o, "role_forms.parquet")), &[written(&vpath)?], &vc, HUGE,
            "no key columns: rows follow role_forms, 8 * len(measures_by_section[section]) per form, measure-major then bin 0..7; role_id, section, text, mentions, labelled repeat the form's",
            json!({})),
        doc("role_membership", &aligned(o, "role_membership.parquet"), &[written(&mpath)?], &mc, BIG,
            "no key columns: row r belongs to role_forms row r // 16 with cluster r % 16; role_id and section are that form's",
            json!({"clusters_per_form": CLUSTERS})),
        doc("role_clusters", &aligned(o, "role_clusters.parquet"), &[written(&cpath)?], &cc, BIG, "as in the source", json!({})),
        {"table": "models", "files": models},
    ]))
}

pub fn verify(o: &Options, log: &Log) -> Result<Vec<Report>> {
    let mut fr = Report::new("role_forms");
    let mut mr = Report::new("role_membership");
    let mut cr = Report::new("role_clusters");
    let mut jr = Report::new("models");
    let fnames: Vec<&str> = FORM_SRC[..5].to_vec();
    let mut forms = Reader::new(vec![file_path(&o.out, "role_forms")], &fnames)?;
    let mut values = Reader::new(vec![file_path(&o.out, "role_form_values")], &["count", "p"])?;
    covered(&mut fr, &[src(o, "role_forms")], &FORM_SRC, &[])?;
    covered(
        &mut mr,
        &[src(o, "role_membership")],
        &["role_id", "section", "cluster", "p"],
        &[],
    )?;
    let mut parser = Parser::default();
    let mut keys: Vec<(Option<u32>, String)> = Vec::new();
    let mut pending: Vec<f64> = Vec::new();
    let mut sums: Vec<f64> = Vec::new();
    scan(&[src(o, "role_forms")], &FORM_SRC, Ok, |b| {
        let x = parser.feed(&b)?;
        let pf = forms.take(x.forms.len())?;
        let pv = values.take(x.count.len())?;
        let dec: Vec<Form> = {
            let id = prim::<UInt32Type>(&pf, "role_id")?;
            let s = str_col(&pf, "section")?;
            let t = str_col(&pf, "text")?;
            let m = prim::<UInt32Type>(&pf, "mentions")?;
            let l = prim::<UInt32Type>(&pf, "labelled")?;
            (0..pf.num_rows())
                .map(|i| Form {
                    role_id: opt(id, i),
                    section: s.value(i).to_string(),
                    text: opt_str(t, i).map(str::to_string),
                    mentions: m.value(i),
                    labelled: l.value(i),
                })
                .collect()
        };
        keys.extend(dec.iter().map(|f| (f.role_id, f.section.clone())));
        fr.exact("form", dec, x.forms);
        fr.exact(
            "count",
            prim::<UInt32Type>(&pv, "count")?.values().iter().copied(),
            x.count.iter().copied(),
        );
        let dp = f32s_of(any_col(&pv, "p")?)?;
        for v in &dp {
            pending.push(v.unwrap_or(f64::NAN));
            if pending.len() == BINS {
                sums.push(pending.iter().sum::<f64>() - 1.0);
                pending.clear();
            }
        }
        fr.rounded("p", dp, x.p.into_iter().map(Some));
        fr.source_rows += b.num_rows() as u64;
        fr.package_rows += pv.num_rows() as u64;
        Ok(())
    })?;
    fr.fact("source_closes_last_form", parser.closed());
    fr.fact("package_fully_read", forms.done()? && values.done()?);
    fr.within("sum_p", "|sum - 1| <= 2^-12", sums, SUM);
    let mut members = Reader::new(vec![file_path(&o.out, "role_membership")], &["p"])?;
    let mut start = 0u64;
    let mut msums: Vec<f64> = Vec::new();
    let mut acc = 0f64;
    scan(
        &[src(o, "role_membership")],
        &["role_id", "section", "cluster", "p"],
        Ok,
        |b| {
            mr.fact(
                "rows_follow_package_forms",
                member_rows(&b, start, &keys).is_ok(),
            );
            let pm = members.take(b.num_rows())?;
            let dp = f32s_of(any_col(&pm, "p")?)?;
            for (i, v) in dp.iter().enumerate() {
                acc += v.unwrap_or(f64::NAN);
                if (start as usize + i) % CLUSTERS == CLUSTERS - 1 {
                    msums.push(acc - 1.0);
                    acc = 0.0;
                }
            }
            mr.rounded("p", dp, f32s_of(any_col(&b, "p")?)?);
            start += b.num_rows() as u64;
            mr.source_rows += b.num_rows() as u64;
            mr.package_rows += pm.num_rows() as u64;
            Ok(())
        },
    )?;
    mr.fact("package_fully_read", members.done()?);
    mr.within("sum_p", "|sum - 1| <= 2^-12", msums, SUM);
    let cc = cluster_cols();
    let names: Vec<&str> = cc.iter().map(|x| x.name.as_str()).collect();
    covered(&mut cr, &[src(o, "role_clusters")], &names, &[])?;
    let c = load_all(&[src(o, "role_clusters")], &names)?;
    let pc = load_all(&[file_path(&o.out, "role_clusters")], &names)?;
    cr.source_rows = c.num_rows() as u64;
    cr.package_rows = pc.num_rows() as u64;
    for x in &cc {
        let a = any_col(&pc, &x.name)?;
        let b = any_col(&c, &x.name)?;
        if x.dt == DataType::Float32 {
            cr.rounded(&x.name, f32s_of(a)?, f32s_of(b)?);
        } else {
            let b = if x.dt == list_str() {
                relist(b)?
            } else {
                b.clone()
            };
            cr.exact(
                &x.name,
                std::iter::once(a.to_data()),
                std::iter::once(b.to_data()),
            );
        }
    }
    for m in MODELS {
        let name = format!("{m}_model.json");
        let raw = portable(o, &o.align.join(&name))?;
        let packed = std::fs::read(o.out.join(format!("{name}.zst")))?;
        let back = zstd::bulk::decompress(&packed, raw.len().max(1) * 2)?;
        jr.fact(&name, back == raw);
        jr.source_rows += 1;
        jr.package_rows += 1;
        jr.source_bytes += raw.len() as u64;
        jr.package_bytes += packed.len() as u64;
    }
    fr.source_bytes = bytes_of(&[src(o, "role_forms")]);
    fr.package_bytes = bytes_of(&[
        file_path(&o.out, "role_forms"),
        file_path(&o.out, "role_form_values"),
    ]);
    mr.source_bytes = bytes_of(&[src(o, "role_membership")]);
    mr.package_bytes = bytes_of(&[file_path(&o.out, "role_membership")]);
    cr.source_bytes = bytes_of(&[src(o, "role_clusters")]);
    cr.package_bytes = bytes_of(&[file_path(&o.out, "role_clusters")]);
    log.line("verified role forms, membership, clusters and models");
    Ok(vec![fr, mr, cr, jr])
}
