use super::codec::{Elem, Templates, digest, ser_elem, ser_list, unpack_orcid};
use super::spec::{self, MEMBER_TABLES, Table};
use super::transform::{
    Cols, DecodeCtx, GElem, GroupSide, PersonSide, Side, add_maxima, add_members, decode,
    private_expected, read_enc_elems, read_raw_elems,
};
use super::write::{parquet_batches, parquet_columns, read_parquet, rows_of};
use super::{
    COPIED, DICTIONARIES, Options, SOURCES, VERIFY_BUCKETS, blocks, clear, copied, cuts_of,
    load_templates, oids_of, read_block, route, sorted_spill, spill_set, with_keys,
};
use crate::io::Log;
use anyhow::{Context, Result, bail};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, StringArray};
use arrow_select::concat::concat_batches;
use arrow_select::filter::filter_record_batch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

const PARTS: usize = 1 << 6;
const BUFFER: usize = 1 << 20;
#[cfg(not(test))]
const CHUNK: usize = 1 << 16;
#[cfg(test)]
const CHUNK: usize = 1;
const SHOWN: usize = 1 << 3;
const PRIVATE: [&str; 8] = [
    "given_names",
    "family_name",
    "credit_name",
    "biography",
    "email",
    "url_name",
    "verification_date",
    "primary",
];
const DROPPED_TABLES: [&str; 3] = ["person_emails", "person_other_names", "person_urls"];

fn lock<T>(m: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>> {
    m.lock().map_err(|_| anyhow::anyhow!("lock poisoned"))
}

fn each<J: Sync, R: Send>(
    jobs: &[J],
    workers: usize,
    f: impl Fn(&J) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let out: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::new());
    let (next, stop, out_ref, f) = (&next, &stop, &out, &f);
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = (0..workers.clamp(1, jobs.len().max(1)))
            .map(|_| {
                scope.spawn(move || -> Result<()> {
                    while !stop.load(Ordering::SeqCst) {
                        let i = next.fetch_add(1, Ordering::SeqCst);
                        let Some(job) = jobs.get(i) else {
                            break;
                        };
                        match f(job) {
                            Ok(r) => lock(out_ref)?.push((i, r)),
                            Err(e) => {
                                stop.store(true, Ordering::SeqCst);
                                return Err(e);
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let mut first = Ok(());
        for h in handles {
            let r = h
                .join()
                .map_err(|_| anyhow::anyhow!("a verify worker panicked"))
                .and_then(|r| r);
            if first.is_ok() {
                first = r;
            }
        }
        first
    })?;
    let mut done = out
        .into_inner()
        .map_err(|_| anyhow::anyhow!("lock poisoned"))?;
    done.sort_by_key(|x| x.0);
    Ok(done.into_iter().map(|x| x.1).collect())
}

struct Deferred {
    parts: Vec<Mutex<BufWriter<File>>>,
    shift: u32,
}

type Rec = (u32, u8, u16, u128);

const REC: usize = 4 + 1 + 2 + 16;

fn shift_for(size: u64) -> u32 {
    let bits = 64 - size.max(1).leading_zeros();
    bits.saturating_sub(PARTS.trailing_zeros())
}

impl Deferred {
    fn create(dir: &Path, size: u64) -> Result<Self> {
        if dir.exists() {
            std::fs::remove_dir_all(dir)?;
        }
        std::fs::create_dir_all(dir)?;
        let parts = (0..PARTS)
            .map(|p| -> Result<Mutex<BufWriter<File>>> {
                Ok(Mutex::new(BufWriter::with_capacity(
                    BUFFER,
                    File::create(dir.join(format!("part-{p}")))?,
                )))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            parts,
            shift: shift_for(size),
        })
    }

    fn push(&self, recs: Vec<Rec>) -> Result<()> {
        let mut by: Vec<Vec<Rec>> = (0..PARTS).map(|_| Vec::new()).collect();
        for r in recs {
            let p = ((r.0 >> self.shift) as usize).min(PARTS - 1);
            by[p].push(r);
        }
        for (p, rs) in by.into_iter().enumerate() {
            if rs.is_empty() {
                continue;
            }
            let mut w = lock(&self.parts[p])?;
            for (id, kind, pos, h) in rs {
                w.write_all(&id.to_le_bytes())?;
                w.write_all(&[kind])?;
                w.write_all(&pos.to_le_bytes())?;
                w.write_all(&h.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn close(self) -> Result<()> {
        for p in self.parts {
            p.into_inner()
                .map_err(|_| anyhow::anyhow!("lock poisoned"))?
                .into_inner()
                .map_err(|e| e.into_error())?
                .sync_all()?;
        }
        Ok(())
    }
}

fn load_deferred(dirs: &[PathBuf], p: usize) -> Result<Vec<Rec>> {
    let mut out = Vec::new();
    for dir in dirs {
        let path = dir.join(format!("part-{p}"));
        let mut r = BufReader::with_capacity(BUFFER, File::open(&path)?);
        let mut rec = [0u8; REC];
        loop {
            match r.read_exact(&mut rec) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            let id = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
            let pos = u16::from_le_bytes([rec[5], rec[6]]);
            let mut h = [0u8; 16];
            h.copy_from_slice(&rec[7..]);
            out.push((id, rec[4], pos, u128::from_le_bytes(h)));
        }
    }
    out.par_sort_unstable();
    Ok(out)
}

#[derive(Default, Serialize, Deserialize)]
struct Report {
    rows_source: u64,
    rows_package: u64,
    columns: BTreeMap<String, (u64, u64)>,
    examples: Vec<String>,
    notes: BTreeMap<String, u64>,
}

impl Report {
    fn add(&mut self, col: &str, equal: u64, bad: u64) {
        let e = self.columns.entry(col.to_owned()).or_default();
        e.0 += equal;
        e.1 += bad;
    }

    fn note(&mut self, k: &str, n: u64) {
        *self.notes.entry(k.to_owned()).or_default() += n;
    }

    fn example(&mut self, s: String) {
        if self.examples.len() < SHOWN {
            self.examples.push(s);
        }
    }

    fn merge(&mut self, o: Report) {
        self.rows_source += o.rows_source;
        self.rows_package += o.rows_package;
        for (k, (a, b)) in o.columns {
            self.add(&k, a, b);
        }
        for (k, v) in o.notes {
            self.note(&k, v);
        }
        for e in o.examples {
            self.example(e);
        }
    }

    fn json(&self) -> Value {
        let bad: BTreeMap<&String, u64> = self
            .columns
            .iter()
            .filter(|(_, v)| v.1 > 0)
            .map(|(k, v)| (k, v.1))
            .collect();
        json!({
            "rows_source": self.rows_source,
            "rows_package": self.rows_package,
            "columns_compared": self.columns.len(),
            "columns_equal": self.columns.values().filter(|v| v.1 == 0).count(),
            "mismatches": bad,
            "notes": self.notes,
            "examples": self.examples,
            "ok": bad.is_empty() && self.rows_source == self.rows_package,
        })
    }
}

struct Piece {
    cols: RecordBatch,
    groups: Option<Vec<Option<Vec<GElem>>>>,
    containers: Option<(RecordBatch, Vec<usize>)>,
}

impl Piece {
    fn rows(&self) -> usize {
        self.cols.num_rows()
    }

    fn split(mut self, k: usize) -> (Piece, Piece) {
        let n = self.rows();
        let groups_rest = self.groups.as_mut().map(|g| g.split_off(k));
        let (cf, cr) = match self.containers.take() {
            Some((b, mut counts)) => {
                let rest_counts = counts.split_off(k);
                let m: usize = counts.iter().sum();
                (
                    Some((b.slice(0, m), counts)),
                    Some((b.slice(m, b.num_rows() - m), rest_counts)),
                )
            }
            None => (None, None),
        };
        (
            Piece {
                cols: self.cols.slice(0, k),
                groups: self.groups,
                containers: cf,
            },
            Piece {
                cols: self.cols.slice(k, n - k),
                groups: groups_rest,
                containers: cr,
            },
        )
    }

    fn join(pieces: Vec<Piece>) -> Result<Option<Piece>> {
        let Some(first) = pieces.first() else {
            return Ok(None);
        };
        let schema = first.cols.schema();
        let cols = concat_batches(&schema, pieces.iter().map(|p| &p.cols))?;
        let groups = if first.groups.is_some() {
            Some(
                pieces
                    .iter()
                    .flat_map(|p| p.groups.clone().unwrap_or_default())
                    .collect(),
            )
        } else {
            None
        };
        let containers = match &first.containers {
            Some((b, _)) => {
                let s = b.schema();
                let batch = concat_batches(
                    &s,
                    pieces
                        .iter()
                        .filter_map(|p| p.containers.as_ref().map(|c| &c.0)),
                )?;
                let counts = pieces
                    .iter()
                    .flat_map(|p| {
                        p.containers
                            .as_ref()
                            .map(|c| c.1.clone())
                            .unwrap_or_default()
                    })
                    .collect();
                Some((batch, counts))
            }
            None => None,
        };
        Ok(Some(Piece {
            cols,
            groups,
            containers,
        }))
    }
}

struct FileCursor {
    reader: ParquetRecordBatchReader,
    buf: Option<(Vec<u64>, RecordBatch)>,
}

struct Cursor {
    table: Table,
    files: Vec<FileCursor>,
}

fn package_oids(b: &RecordBatch) -> Result<Vec<u64>> {
    Ok(b.column_by_name("oid")
        .context("package batch without oid")?
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec())
}

impl Cursor {
    fn open(o: &Options, table: Table) -> Result<Self> {
        let columns = table.reads();
        let files = (0..o.shards(table.name))
            .map(|s| -> Result<FileCursor> {
                Ok(FileCursor {
                    reader: parquet_columns(&o.out.join(o.file(table.name, s)), Some(&columns))?,
                    buf: None,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { table, files })
    }

    fn take_upto(&mut self, hi: u64, ctx: &DecodeCtx) -> Result<Vec<RecordBatch>> {
        let mut out = Vec::new();
        for f in &mut self.files {
            loop {
                if f.buf.is_none() {
                    match f.reader.next() {
                        None => break,
                        Some(b) => {
                            let b = b?;
                            let oids = package_oids(&b)?;
                            let d = decode(&self.table, &b, ctx, &Side::None)?.cols.batch()?;
                            f.buf = Some((oids, d));
                        }
                    }
                }
                let Some((oids, d)) = f.buf.take() else {
                    break;
                };
                let k = oids.partition_point(|&x| x <= hi);
                if k == oids.len() {
                    out.push(d);
                    continue;
                }
                out.push(d.slice(0, k));
                f.buf = Some((oids[k..].to_vec(), d.slice(k, d.num_rows() - k)));
                break;
            }
        }
        Ok(out)
    }
}

struct Stream<'a> {
    table: &'a Table,
    reader: ParquetRecordBatchReader,
    members: Vec<Cursor>,
    carry: Vec<(&'static str, RecordBatch)>,
    pending: Vec<Piece>,
    buffered: usize,
}

impl<'a> Stream<'a> {
    fn take(&mut self, n: usize, ctx: &DecodeCtx) -> Result<Option<Piece>> {
        while self.buffered < n {
            let Some(b) = self.reader.next() else {
                break;
            };
            let b = b?;
            if b.num_rows() == 0 {
                continue;
            }
            let oids = package_oids(&b)?;
            let hi = oids.last().copied().unwrap_or(0);
            let mut parts = std::mem::take(&mut self.carry);
            for c in &mut self.members {
                for d in c.take_upto(hi, ctx)? {
                    parts.push((c.table.name, d));
                }
            }
            let side = match self.table.name {
                "persons" => {
                    let mut side = PersonSide::default();
                    for (t, d) in &parts {
                        add_maxima(&mut side, t, &Cols::from_batch(d))?;
                    }
                    Side::Persons(side)
                }
                "groups" => {
                    let mut side = GroupSide::default();
                    for (t, d) in &parts {
                        add_members(&mut side, t, &Cols::from_batch(d))?;
                    }
                    Side::Groups(side)
                }
                _ => Side::None,
            };
            let last = unpack_orcid(hi);
            for (t, d) in parts {
                let orcid = d
                    .column_by_name("orcid")
                    .context("member rows without orcid")?
                    .as_string::<i32>();
                let keep =
                    BooleanArray::from_iter(orcid.iter().map(|v| Some(v == Some(last.as_str()))));
                let kept = filter_record_batch(&d, &keep)?;
                if kept.num_rows() > 0 {
                    self.carry.push((t, kept));
                }
            }
            let d = decode(self.table, &b, ctx, &side)?;
            let containers = match d.containers {
                Some(c) => {
                    let orcid = c.text("orcid")?;
                    let mut counts = Vec::new();
                    let mut i = 0;
                    let ids = d.cols.text("orcid")?;
                    for r in 0..ids.len() {
                        let mut k = 0;
                        while i < orcid.len() && orcid.value(i) == ids.value(r) {
                            i += 1;
                            k += 1;
                        }
                        counts.push(k);
                    }
                    Some((c.batch()?, counts))
                }
                None => None,
            };
            self.buffered += d.cols.rows;
            self.pending.push(Piece {
                cols: d.cols.batch()?,
                groups: d.groups,
                containers,
            });
        }
        let mut need = n;
        let mut out = Vec::new();
        while need > 0 && !self.pending.is_empty() {
            let p = self.pending.remove(0);
            if p.rows() <= need {
                need -= p.rows();
                self.buffered -= p.rows();
                out.push(p);
            } else {
                let (a, b) = p.split(need);
                self.buffered -= need;
                need = 0;
                out.push(a);
                self.pending.insert(0, b);
            }
        }
        Piece::join(out)
    }

    fn remaining(&mut self) -> Result<u64> {
        let mut n = self.buffered as u64;
        for b in self.reader.by_ref() {
            n += b?.num_rows() as u64;
        }
        Ok(n)
    }
}

fn mismatched_rows(a: &ArrayRef, b: &ArrayRef) -> Vec<usize> {
    if a.len() != b.len() {
        return (0..a.len().max(b.len())).collect();
    }
    if a.as_ref() == b.as_ref() {
        return Vec::new();
    }
    (0..a.len())
        .filter(|&i| a.slice(i, 1).as_ref() != b.slice(i, 1).as_ref())
        .collect()
}

struct Shared<'a> {
    o: &'a Options,
    ctx: DecodeCtx<'a>,
    title_rows: u64,
    list_rows: u64,
}

struct Pair {
    titles: Deferred,
    lists: Deferred,
}

fn opt_str(a: &StringArray, i: usize) -> Option<&str> {
    a.is_valid(i).then(|| a.value(i))
}

fn compare_works(src: &Cols, dec: &Cols, rep: &mut Report, pair: &Pair) -> Result<()> {
    let n = src.rows;
    let title = src.text("title")?;
    let tid = dec.get("title_id")?.as_primitive::<UInt32Type>();
    let ids = dec.get("ids_id")?.as_primitive::<UInt32Type>();
    let lists = read_raw_elems(src.get("external_ids")?)?;
    let url = src.text("url")?;
    let durl = dec.text("url")?;
    let k = dec.get("url_k")?.as_primitive::<UInt8Type>();
    let mut tr = Vec::new();
    let mut lr = Vec::new();
    let (mut te, mut tb, mut le, mut lb, mut ue, mut ub) = (0, 0, 0, 0, 0, 0);
    for (i, list) in lists.iter().enumerate().take(n) {
        match (opt_str(title, i), tid.is_valid(i)) {
            (None, false) => te += 1,
            (Some(t), true) => tr.push((tid.value(i), 0, 0, digest(t.as_bytes()))),
            _ => tb += 1,
        }
        match (list, ids.is_valid(i)) {
            (None, false) => le += 1,
            (Some(l), true) => lr.push((ids.value(i), 0, 0, digest(&ser_list(l)))),
            _ => lb += 1,
        }
        let u = opt_str(url, i);
        if let Some(d) = opt_str(durl, i) {
            if u == Some(d) && !k.is_valid(i) {
                ue += 1;
            } else {
                ub += 1;
            }
        } else if k.is_valid(i) {
            match (u, ids.is_valid(i)) {
                (Some(u), true) => {
                    lr.push((ids.value(i), 1, u16::from(k.value(i)), digest(u.as_bytes())))
                }
                _ => ub += 1,
            }
        } else if u.is_none() {
            ue += 1;
        } else {
            ub += 1;
        }
    }
    rep.note("title_deferred", tr.len() as u64);
    rep.note("external_ids_deferred", lr.len() as u64);
    rep.add("title", te, tb);
    rep.add("external_ids", le, lb);
    rep.add("url", ue, ub);
    pair.titles.push(tr)?;
    pair.lists.push(lr)?;
    Ok(())
}

fn compare_groups(
    src: &Cols,
    dec: &[Option<Vec<GElem>>],
    rep: &mut Report,
    pair: &Pair,
) -> Result<()> {
    let lists = read_raw_elems(src.get("external_ids")?)?;
    let mut recs = Vec::new();
    let (mut eq, mut bad, mut refs) = (0, 0, 0);
    for (i, s) in lists.iter().enumerate() {
        let ok = match (s, dec.get(i).and_then(Option::as_ref)) {
            (None, None) => dec.get(i).is_some(),
            (Some(s), Some(d)) if s.len() == d.len() => {
                let mut ok = true;
                for (e, g) in s.iter().zip(d) {
                    match g {
                        GElem::Known(x) => ok &= x == e,
                        GElem::Deferred(id, p) => {
                            refs += 1;
                            recs.push((*id, 2, *p, digest(&ser_elem(e))));
                        }
                        GElem::Broken => ok = false,
                    }
                }
                ok
            }
            _ => false,
        };
        if ok {
            eq += 1;
        } else {
            bad += 1;
        }
    }
    rep.add("external_ids", eq, bad);
    rep.note("work_member_references_deferred", refs);
    pair.lists.push(recs)?;
    Ok(())
}

fn compare(
    t: &Table,
    src: &RecordBatch,
    dec: &Piece,
    rep: &mut Report,
    pair: Option<&Pair>,
) -> Result<()> {
    let s = Cols::from_batch(src);
    let d = Cols::from_batch(&dec.cols);
    if dec.rows() != src.num_rows() {
        rep.example(format!(
            "{}: {} source rows against {} decoded",
            t.name,
            src.num_rows(),
            dec.rows()
        ));
    }
    for name in s.names() {
        if name == "oid" {
            continue;
        }
        if t.dropped.contains(&name.as_str()) {
            let present = d.opt(name).is_some();
            rep.add(
                &format!("{name} (dropped)"),
                u64::from(!present) * s.rows as u64,
                u64::from(present) * s.rows as u64,
            );
            continue;
        }
        match (t.name, name.as_str()) {
            ("works", "title" | "external_ids" | "url") => continue,
            ("groups", "external_ids") => continue,
            _ => {}
        }
        let expected = if name == "source_name" || name == "assertion_origin_name" {
            let kind = s.text(&name.replace("_name", "_kind"))?;
            let names = s.text(name)?;
            let dropped = (0..s.rows)
                .filter(|&i| kind.is_valid(i) && kind.value(i) == "orcid" && names.is_valid(i))
                .count();
            rep.note(&format!("{name}_dropped_for_orcid_sources"), dropped as u64);
            private_expected(kind, names)
        } else {
            s.get(name)?.clone()
        };
        let Some(got) = d.opt(name) else {
            rep.add(name, 0, s.rows as u64);
            rep.example(format!("{}.{name} missing from the decoded rows", t.name));
            continue;
        };
        if got.data_type() != expected.data_type() {
            rep.example(format!(
                "{}.{name}: decoded type {} against source {}",
                t.name,
                got.data_type(),
                expected.data_type()
            ));
        }
        let bad = mismatched_rows(&expected, got);
        if let Some(&i) = bad.first() {
            rep.example(format!(
                "{}.{name} row {i}: source {:?} decoded {:?}",
                t.name,
                expected.slice(i, 1),
                got.slice(i, 1)
            ));
        }
        rep.add(name, (s.rows - bad.len()) as u64, bad.len() as u64);
    }
    if let Some(pair) = pair {
        match t.name {
            "works" => compare_works(&s, &d, rep, pair)?,
            "groups" => compare_groups(&s, dec.groups.as_deref().unwrap_or(&[]), rep, pair)?,
            _ => {}
        }
    }
    Ok(())
}

fn verify_dir(o: &Options) -> PathBuf {
    o.spill.join("verify")
}

fn raw_dir(o: &Options) -> PathBuf {
    verify_dir(o).join("raw")
}

fn job_dir(o: &Options, file: &str) -> PathBuf {
    verify_dir(o).join("jobs").join(file)
}

fn deferred(o: &Options, file: &str) -> [PathBuf; 2] {
    let d = job_dir(o, file);
    [d.join("titles"), d.join("lists")]
}

fn raw_spills(o: &Options, table: &str) -> Vec<super::write::Spill> {
    spill_set(&raw_dir(o), table, o.shards(table), VERIFY_BUCKETS)
}

fn verify_file(t: &Table, shard: usize, sh: &Shared, tables: &[Table]) -> Result<Report> {
    let o = sh.o;
    let file = o.file(t.name, shard);
    let path = o.out.join(&file);
    let members: &[&str] = match t.name {
        "persons" => &MEMBER_TABLES[..8],
        "groups" => &MEMBER_TABLES[..5],
        _ => &[],
    };
    let cursors = members
        .iter()
        .map(|m| {
            let table = tables
                .iter()
                .find(|x| x.name == *m)
                .context("unknown member table")?;
            Cursor::open(o, table.member_view(t.name == "groups"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut stream = Stream {
        table: t,
        reader: parquet_batches(&path)?,
        members: cursors,
        carry: Vec::new(),
        pending: Vec::new(),
        buffered: 0,
    };
    let pair = match t.name {
        "works" | "groups" => {
            let [a, b] = deferred(o, &file);
            Some(Pair {
                titles: Deferred::create(&a, sh.title_rows)?,
                lists: Deferred::create(&b, sh.list_rows)?,
            })
        }
        _ => None,
    };
    let raw = raw_spills(o, t.name);
    let raw = &raw[shard * VERIFY_BUCKETS..(shard + 1) * VERIFY_BUCKETS];
    let craw = if t.name == "persons" {
        raw_spills(o, "containers")
            .into_iter()
            .skip(shard * VERIFY_BUCKETS)
            .take(VERIFY_BUCKETS)
            .collect()
    } else {
        Vec::new()
    };
    let mut rep = Report::default();
    let mut crep = Report::default();
    let containers = Table::plain("containers");
    'buckets: for (r, spill) in raw.iter().enumerate() {
        let csrc = match craw.get(r) {
            Some(c) => sorted_spill(c.path())?,
            None => None,
        };
        let Some(src) = sorted_spill(spill.path())? else {
            if let Some(cs) = csrc {
                crep.rows_source += cs.num_rows() as u64;
            }
            continue;
        };
        let n = src.num_rows();
        rep.rows_source += n as u64;
        let src_oids = package_oids(&src)?;
        let coids = csrc.as_ref().map(package_oids).transpose()?;
        let mut cpos = 0;
        let mut start = 0;
        while start < n {
            let len = CHUNK.min(n - start);
            let Some(dec) = stream.take(len, &sh.ctx)? else {
                rep.example(format!("{}: package ended early", t.name));
                break 'buckets;
            };
            rep.rows_package += dec.rows() as u64;
            compare(t, &src.slice(start, len), &dec, &mut rep, pair.as_ref())?;
            start += len;
            if t.name != "persons" {
                continue;
            }
            let cs = match (&csrc, &coids) {
                (Some(cs), Some(coids)) => {
                    let end = if start == n {
                        coids.len()
                    } else {
                        let hi = src_oids[start - 1];
                        cpos + coids[cpos..].partition_point(|&x| x <= hi)
                    };
                    let part = cs.slice(cpos, end - cpos);
                    cpos = end;
                    Some(part)
                }
                _ => None,
            };
            let cd = dec.containers.as_ref().map(|c| c.0.clone());
            match (cs, cd) {
                (Some(cs), Some(cd)) => {
                    crep.rows_source += cs.num_rows() as u64;
                    crep.rows_package += cd.num_rows() as u64;
                    if cs.num_rows() + cd.num_rows() > 0 {
                        let piece = Piece {
                            cols: cd,
                            groups: None,
                            containers: None,
                        };
                        compare(&containers, &cs, &piece, &mut crep, None)?;
                    }
                }
                (None, Some(cd)) => crep.rows_package += cd.num_rows() as u64,
                (Some(cs), None) => crep.rows_source += cs.num_rows() as u64,
                (None, None) => {}
            }
        }
    }
    let extra = stream.remaining()?;
    rep.rows_package += extra;
    if t.name == "persons" {
        rep.examples.extend(crep.examples.iter().cloned());
        for (k, (a, b)) in &crep.columns {
            rep.add(&format!("containers.{k}"), *a, *b);
        }
        rep.note("containers_rows_source", crep.rows_source);
        rep.note("containers_rows_decoded", crep.rows_package);
        if crep.rows_source != crep.rows_package {
            rep.add("containers rows", 0, 1);
        }
    }
    if let Some(p) = pair {
        p.titles.close()?;
        p.lists.close()?;
    }
    Ok(rep)
}

struct Dictionary<'a> {
    file: &'a str,
    entries: u64,
    referenced: u64,
    out_of_order: u64,
}

fn check_titles(o: &Options, dirs: &[PathBuf], rep: &mut Report) -> Result<()> {
    let mut reader = parquet_batches(&o.out.join("work_titles.parquet"))?;
    let mut cur: Vec<Option<String>> = Vec::new();
    let mut base = 0u64;
    let mut prev: Option<String> = None;
    let mut d = Dictionary {
        file: "work_titles",
        entries: 0,
        referenced: 0,
        out_of_order: 0,
    };
    let (mut eq, mut bad) = (0u64, 0u64);
    let mut last_ref: Option<u32> = None;
    for p in 0..PARTS {
        for (id, _, _, h) in load_deferred(dirs, p)? {
            while u64::from(id) >= base + cur.len() as u64 {
                base += cur.len() as u64;
                let Some(b) = reader.next() else {
                    bail!("title id {id} beyond the dictionary");
                };
                cur = b?
                    .column(0)
                    .as_string::<i32>()
                    .iter()
                    .map(|v| v.map(str::to_owned))
                    .collect();
                for v in &cur {
                    d.entries += 1;
                    if prev.is_some() && prev.as_ref() >= v.as_ref() {
                        d.out_of_order += 1;
                    }
                    prev = v.clone();
                }
            }
            if last_ref != Some(id) {
                d.referenced += 1;
                last_ref = Some(id);
            }
            let v = &cur[(u64::from(id) - base) as usize];
            if v.as_deref().map(|x| digest(x.as_bytes())) == Some(h) {
                eq += 1;
            } else {
                bad += 1;
                rep.example(format!("title id {id}: dictionary {v:?}"));
            }
        }
    }
    for b in reader {
        let b = b?;
        for v in b.column(0).as_string::<i32>().iter() {
            d.entries += 1;
            let v = v.map(str::to_owned);
            if prev.is_some() && prev >= v {
                d.out_of_order += 1;
            }
            prev = v;
        }
    }
    rep.add("work_titles (works.title)", eq, bad);
    finish_dictionary(rep, &d);
    Ok(())
}

fn finish_dictionary(rep: &mut Report, d: &Dictionary) {
    rep.note(&format!("{}_entries", d.file), d.entries);
    rep.note(&format!("{}_referenced", d.file), d.referenced);
    rep.note(&format!("{}_out_of_order", d.file), d.out_of_order);
    rep.add(
        &format!("{} sorted and fully referenced", d.file),
        u64::from(d.out_of_order == 0 && d.referenced == d.entries),
        u64::from(d.out_of_order != 0 || d.referenced != d.entries),
    );
}

fn check_lists(
    o: &Options,
    dirs: &[PathBuf],
    templates: &Templates,
    rep: &mut Report,
) -> Result<()> {
    let mut reader = parquet_batches(&o.out.join("work_external_ids.parquet"))?;
    let decode_batch = |b: RecordBatch| -> Result<Vec<Vec<Elem>>> {
        Ok(read_enc_elems(b.column(0))?
            .into_iter()
            .map(|r| {
                r.unwrap_or_default()
                    .iter()
                    .map(|e| super::codec::decode_elem(e, templates))
                    .collect()
            })
            .collect())
    };
    let mut cur: Vec<Vec<Elem>> = Vec::new();
    let mut base = 0u64;
    let mut prev: Option<Vec<u8>> = None;
    let mut d = Dictionary {
        file: "work_external_ids",
        entries: 0,
        referenced: 0,
        out_of_order: 0,
    };
    let mut order = |l: &[Elem], d: &mut Dictionary| {
        d.entries += 1;
        let s = ser_list(l);
        if prev.as_ref().is_some_and(|p| *p >= s) {
            d.out_of_order += 1;
        }
        prev = Some(s);
    };
    let mut last_ref: Option<u32> = None;
    let mut counts = [(0u64, 0u64); 3];
    for p in 0..PARTS {
        for (id, kind, pos, h) in load_deferred(dirs, p)? {
            while u64::from(id) >= base + cur.len() as u64 {
                base += cur.len() as u64;
                let Some(b) = reader.next() else {
                    bail!("list id {id} beyond the dictionary");
                };
                cur = decode_batch(b?)?;
                for l in &cur {
                    order(l, &mut d);
                }
            }
            if kind == 0 && last_ref != Some(id) {
                d.referenced += 1;
                last_ref = Some(id);
            }
            let l = &cur[(u64::from(id) - base) as usize];
            let e = usize::from(pos).checked_sub(1).and_then(|k| l.get(k));
            let got = match kind {
                0 => Some(digest(&ser_list(l))),
                1 => e
                    .and_then(|e| e.url.as_deref())
                    .map(|u| digest(u.as_bytes())),
                _ => e.map(|e| digest(&ser_elem(e))),
            };
            let c = &mut counts[usize::from(kind).min(2)];
            if got == Some(h) {
                c.0 += 1;
            } else {
                c.1 += 1;
                rep.example(format!("list id {id} kind {kind} pos {pos} differs"));
            }
        }
    }
    for b in reader {
        for l in decode_batch(b?)? {
            order(&l, &mut d);
        }
    }
    rep.add(
        "work_external_ids (works.external_ids)",
        counts[0].0,
        counts[0].1,
    );
    rep.add(
        "work_external_ids (works.url via url_k)",
        counts[1].0,
        counts[1].1,
    );
    rep.add(
        "work_external_ids (groups member references)",
        counts[2].0,
        counts[2].1,
    );
    finish_dictionary(rep, &d);
    Ok(())
}

fn spill_raw(o: &Options, log: &Log) -> Result<()> {
    let pending: Vec<&str> = SOURCES
        .iter()
        .copied()
        .filter(|t| !raw_dir(o).join(format!("{t}.done")).exists())
        .collect();
    if pending.is_empty() {
        return Ok(());
    }
    let blocks = blocks(&o.source)?;
    let oids: Vec<u64> = o
        .files("persons")
        .iter()
        .map(|f| -> Result<Vec<u64>> {
            Ok(read_parquet(&o.out.join(f), Some(&["oid"]))?
                .column(0)
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec())
        })
        .collect::<Result<Vec<_>>>()?
        .concat();
    let cuts = cuts_of(oids, VERIFY_BUCKETS);
    for t in pending {
        let started = Instant::now();
        let spills = raw_spills(o, t);
        clear(&spills)?;
        let only: BTreeSet<&'static str> = SOURCES.iter().copied().filter(|x| *x == t).collect();
        blocks
            .par_iter()
            .enumerate()
            .try_for_each(|(bi, b)| -> Result<()> {
                for batch in read_block(o, b, &only)?.values() {
                    let oids = oids_of(batch)?;
                    let keyed = with_keys(batch, &oids, bi)?;
                    route(&keyed, &oids, o.shards(t), &cuts, &spills)?;
                }
                Ok(())
            })?;
        for s in &spills {
            s.close()?;
        }
        crate::io::write_bytes(&raw_dir(o).join(format!("{t}.done")), b"")?;
        log.line(&format!(
            "verify: source {t} spilled in {:.0}s",
            started.elapsed().as_secs_f64()
        ));
    }
    Ok(())
}

pub fn run(o: &Options, log: &Log) -> Result<Value> {
    let started = Instant::now();
    let tables = spec::tables();
    let templates = load_templates(o)?;
    let journals: Vec<String> = read_parquet(&o.out.join("journal_titles.parquet"), None)?
        .column(0)
        .as_string::<i32>()
        .iter()
        .map(|v| v.unwrap_or_default().to_owned())
        .collect();
    spill_raw(o, log)?;
    let sh = Shared {
        o,
        ctx: DecodeCtx {
            templates: &templates,
            journals: Some(&journals),
        },
        title_rows: rows_of(&o.out.join("work_titles.parquet"))?,
        list_rows: rows_of(&o.out.join("work_external_ids.parquet"))?,
    };
    let mut reports: BTreeMap<String, Report> = BTreeMap::new();
    let mut title_dirs = Vec::new();
    let mut list_dirs = Vec::new();
    for stage in [false, true] {
        let jobs: Vec<(&Table, usize)> = tables
            .iter()
            .filter(|t| matches!(t.name, "persons" | "groups") == stage)
            .flat_map(|t| (0..o.shards(t.name)).map(move |s| (t, s)))
            .collect();
        for (t, s) in &jobs {
            if matches!(t.name, "works" | "groups") {
                let [a, b] = deferred(o, &o.file(t.name, *s));
                title_dirs.push(a);
                list_dirs.push(b);
            }
        }
        let workers = if stage {
            1
        } else {
            rayon::current_num_threads()
        };
        let done = each(&jobs, workers, |(t, s)| -> Result<(String, Report)> {
            let file = o.file(t.name, *s);
            let result = job_dir(o, &file).join("report.json");
            if result.exists() {
                let r: Report = serde_json::from_slice(&std::fs::read(&result)?)?;
                return Ok((t.name.to_owned(), r));
            }
            let t0 = Instant::now();
            let r =
                verify_file(t, *s, &sh, &tables).with_context(|| format!("verifying {file}"))?;
            crate::io::write_json(&result, &r)?;
            let raw = raw_spills(o, t.name);
            clear(&raw[*s * VERIFY_BUCKETS..(*s + 1) * VERIFY_BUCKETS])?;
            if t.name == "persons" {
                let craw = raw_spills(o, "containers");
                clear(&craw[*s * VERIFY_BUCKETS..(*s + 1) * VERIFY_BUCKETS])?;
            }
            log.line(&format!(
                "verified {file} in {:.0}s ({}): {}",
                t0.elapsed().as_secs_f64(),
                crate::pack::peak(),
                r.json()
            ));
            Ok((t.name.to_owned(), r))
        })?;
        for (k, r) in done {
            reports.entry(k).or_default().merge(r);
        }
    }
    let mut dict = Report::default();
    check_titles(o, &title_dirs, &mut dict)?;
    check_lists(o, &list_dirs, &templates, &mut dict)?;
    dict.note(
        "dictionary references compared by 128-bit MD5 of the exact bytes",
        1,
    );
    log.line(&format!("verified dictionaries: {}", dict.json()));
    let mut mine: Vec<String> = tables.iter().flat_map(|t| o.files(t.name)).collect();
    mine.extend(DICTIONARIES.iter().map(|n| format!("{n}.parquet")));
    mine.extend(COPIED.iter().map(|f| (*f).to_owned()));
    let mut files = BTreeMap::new();
    let mut total = 0u64;
    let mut private = Vec::new();
    for e in std::fs::read_dir(&o.out)? {
        let name = e?.file_name().to_string_lossy().into_owned();
        if DROPPED_TABLES.iter().any(|t| name.starts_with(t)) {
            private.push(name);
        }
    }
    for name in &mine {
        let path = o.out.join(name);
        let bytes = std::fs::metadata(&path)
            .with_context(|| format!("missing {name}"))?
            .len();
        total += bytes;
        if name.ends_with(".parquet") {
            for f in read_parquet_schema(&path)? {
                if PRIVATE.contains(&f.as_str()) {
                    private.push(format!("{name}:{f}"));
                }
            }
        }
        files.insert(name.clone(), bytes);
    }
    let copied: BTreeMap<&str, bool> = COPIED
        .iter()
        .map(|f| -> Result<(&str, bool)> {
            Ok((*f, std::fs::read(o.out.join(f))? == copied(o, f)?))
        })
        .collect::<Result<_>>()?;
    let mut tables_json = serde_json::Map::new();
    for t in &tables {
        let Some(r) = reports.get(t.name) else {
            continue;
        };
        let names = o.files(t.name);
        let bytes: u64 = names.iter().filter_map(|n| files.get(n)).sum();
        let mut j = r.json();
        j["files"] = json!(names);
        j["package_bytes"] = json!(bytes);
        tables_json.insert(t.name.to_owned(), j);
    }
    let ok = reports.values().all(|r| r.json()["ok"] == json!(true))
        && dict.json()["ok"] == json!(true)
        && private.is_empty()
        && copied.values().all(|v| *v);
    Ok(json!({
        "ok": ok,
        "sample": o.sample,
        "tables": tables_json,
        "dictionaries": dict.json(),
        "copied_byte_equal": copied,
        "privacy_columns_present": private,
        "files": files,
        "total_bytes": total,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

fn read_parquet_schema(path: &Path) -> Result<Vec<String>> {
    let file = File::open(path)?;
    let reader = parquet::file::serialized_reader::SerializedFileReader::new(file)?;
    let meta = parquet::file::reader::FileReader::metadata(&reader);
    Ok(meta
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .map(|c| c.path().parts()[0].clone())
        .collect())
}
