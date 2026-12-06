use crate::evidence::encode;
use crate::mention::Mention;
use crate::table::{parts, scan, text_at, texts, values};
use anyhow::Result;
use arrow_array::types::{Float64Type, UInt16Type, UInt64Type};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

const CHUNK: usize = 16;

#[derive(Default)]
pub struct Oa {
    pub offsets: Vec<u64>,
    pub entries: Vec<(u32, f32)>,
    pub active: Vec<u8>,
}

impl Oa {
    pub fn empty(n: usize) -> Self {
        Oa {
            offsets: vec![0; n + 1],
            entries: Vec::new(),
            active: vec![0; n],
        }
    }

    pub fn of(&self, m: usize) -> &[(u32, f32)] {
        &self.entries[self.offsets[m] as usize..self.offsets[m + 1] as usize]
    }
}

type Years = HashMap<u64, Vec<(u16, u32, f32)>>;
type Found = (u32, u8, Vec<(u32, f32)>);

fn read(
    pyi: &Path,
    py: Option<&Path>,
    map: &(dyn Fn(u64, Option<&str>) -> Vec<u32> + Sync),
) -> Result<(Years, HashMap<u64, Vec<u16>>)> {
    let mut years: Years = HashMap::new();
    scan(
        pyi,
        &["orcid", "year", "institution_id", "ror", "weight"],
        |b| {
            let orcid = texts(b, "orcid")?;
            let year = values::<UInt16Type>(b, "year")?;
            let inst = values::<UInt64Type>(b, "institution_id")?;
            let ror = texts(b, "ror")?;
            let weight = values::<Float64Type>(b, "weight")?;
            for r in 0..b.num_rows() {
                let Some(code) = encode(orcid.value(r)) else {
                    continue;
                };
                let keys = map(inst.value(r), text_at(ror, r));
                if keys.is_empty() {
                    continue;
                }
                let w = weight.value(r) as f32 / keys.len() as f32;
                let e = years.entry(code).or_default();
                for k in keys {
                    e.push((year.value(r), k, w));
                }
            }
            Ok(())
        },
    )?;
    let mut active: HashMap<u64, Vec<u16>> = HashMap::new();
    if let Some(py) = py {
        scan(py, &["orcid", "year"], |b| {
            let orcid = texts(b, "orcid")?;
            let year = values::<UInt16Type>(b, "year")?;
            for r in 0..b.num_rows() {
                if let Some(code) = encode(orcid.value(r)) {
                    active.entry(code).or_default().push(year.value(r));
                }
            }
            Ok(())
        })?;
    }
    for (code, rows) in &years {
        let e = active.entry(*code).or_default();
        e.extend(rows.iter().map(|r| r.0));
    }
    for v in active.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    Ok((years, active))
}

pub fn summarise(
    rows: &[(u16, u32, f32)],
    active: &[u16],
    window: (u16, u16),
) -> (u8, Vec<(u32, f32)>) {
    let n = active
        .iter()
        .filter(|&&y| y >= window.0 && y <= window.1)
        .count();
    if n == 0 {
        return (0, Vec::new());
    }
    let mut acc: Vec<(u32, f32)> = Vec::new();
    for &(y, k, w) in rows {
        if y < window.0 || y > window.1 {
            continue;
        }
        match acc.iter_mut().find(|e| e.0 == k) {
            Some(e) => e.1 += w,
            None => acc.push((k, w)),
        }
    }
    for e in &mut acc {
        e.1 /= n as f32;
    }
    acc.sort_unstable_by_key(|e| e.0);
    (n.min(255) as u8, acc)
}

pub fn load(
    dir: &Path,
    rows: &[Mention],
    select: &(dyn Fn(&Mention) -> bool + Sync),
    release: u16,
    map: &(dyn Fn(u64, Option<&str>) -> Vec<u32> + Sync),
) -> Result<Oa> {
    let pyi_dir = dir.join("person_year_institutions");
    if !pyi_dir.exists() {
        return Ok(Oa::empty(rows.len()));
    }
    let files = parts(&pyi_dir)?;
    let py_dir = dir.join("person_years");
    let mut order: Vec<(u64, u32)> = rows
        .iter()
        .enumerate()
        .filter(|(_, m)| select(m))
        .map(|(k, m)| (m.orcid, k as u32))
        .collect();
    order.sort_unstable();
    let mut found: Vec<Found> = Vec::new();
    for chunk in files.chunks(CHUNK) {
        let part: Vec<Vec<Found>> = chunk
            .par_iter()
            .map(|f| {
                let py = f.file_name().map(|n| py_dir.join(n)).filter(|p| p.exists());
                let (years, active) = read(f, py.as_deref(), map)?;
                let (Some(lo), Some(hi)) = (active.keys().min(), active.keys().max()) else {
                    return Ok(Vec::new());
                };
                let a = order.partition_point(|x| x.0 < *lo);
                let b = order.partition_point(|x| x.0 <= *hi);
                let mut out = Vec::new();
                for &(code, idx) in &order[a..b] {
                    let Some(act) = active.get(&code) else {
                        continue;
                    };
                    let m = &rows[idx as usize];
                    let empty = Vec::new();
                    let ys = years.get(&code).unwrap_or(&empty);
                    let (n, acc) = summarise(ys, act, m.window(release));
                    if n > 0 {
                        out.push((idx, n, acc));
                    }
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        found.extend(part.into_iter().flatten());
    }
    found.sort_unstable_by_key(|f| f.0);
    let mut oa = Oa::empty(rows.len());
    let mut counts = vec![0u32; rows.len()];
    for f in &found {
        counts[f.0 as usize] = f.2.len() as u32;
        oa.active[f.0 as usize] = f.1;
    }
    for (k, c) in counts.iter().enumerate() {
        oa.offsets[k + 1] = oa.offsets[k] + u64::from(*c);
    }
    oa.entries.reserve(oa.offsets[rows.len()] as usize);
    for f in found {
        oa.entries.extend(f.2);
    }
    Ok(oa)
}
