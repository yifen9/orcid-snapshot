use crate::refdata::normalise;
use crate::table::{lists, scan, text_at, text_list, texts, values};
use anyhow::{Context, Result};
use arrow_array::types::UInt32Type;
use std::collections::HashMap;
use std::path::Path;

pub const TYPES: [&str; 9] = [
    "education",
    "funder",
    "healthcare",
    "company",
    "archive",
    "nonprofit",
    "government",
    "facility",
    "other",
];
pub const KINDS: [&str; 4] = ["ror_display", "label", "alias", "acronym"];
pub const SOURCES: [&str; 5] = ["ROR", "RINGGOLD", "GRID", "FUNDREF", "LEI"];
const SCHEMES: [&str; 5] = ["ror", "ringgold", "grid", "fundref", "lei"];
const PREFIX: &str = "https://ror.org/";

pub const ABSENT: u8 = 0;
pub const UNMAPPED: u8 = 1;
pub const SINGLE: u8 = 2;
pub const MULTIPLE: u8 = 3;
pub const OWN_STATUS: [&str; 4] = ["absent", "unmapped", "single", "multiple"];

pub fn country(code: &str) -> u16 {
    match code.trim().as_bytes() {
        [a, b] if a.is_ascii_alphabetic() && b.is_ascii_alphabetic() => {
            (u16::from(a.to_ascii_uppercase()) << 8) | u16::from(b.to_ascii_uppercase())
        }
        _ => 0,
    }
}

pub fn country_text(code: u16) -> Option<String> {
    (code != 0).then(|| {
        let [a, b] = code.to_be_bytes();
        String::from_utf8_lossy(&[a, b]).into_owned()
    })
}

pub fn source_index(source: &str) -> Option<usize> {
    SOURCES
        .iter()
        .position(|s| s.eq_ignore_ascii_case(source.trim()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NameHit {
    pub ror: u32,
    pub kind: u8,
    pub via_successor: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Own {
    pub status: u8,
    pub targets: Vec<u32>,
    pub via_successor: bool,
}

#[derive(Default)]
pub struct Ror {
    pub ids: Vec<String>,
    pub active: Vec<bool>,
    pub status: Vec<String>,
    pub types: Vec<u16>,
    pub successors: Vec<Vec<u32>>,
    pub locations: Vec<Vec<u32>>,
    pub countries: Vec<Vec<u16>>,
    pub related: Vec<Vec<u32>>,
    pub crosswalk: HashMap<(u8, String), Vec<u32>>,
    pub names: HashMap<String, Vec<(u16, NameHit)>>,
}

impl Ror {
    pub fn index(&self, id: &str) -> Option<u32> {
        self.ids
            .binary_search_by(|x| x.as_str().cmp(id))
            .ok()
            .map(|k| k as u32)
    }

    pub fn targets(&self, idx: u32) -> (Vec<u32>, bool) {
        let k = idx as usize;
        if self.active[k] {
            (vec![idx], false)
        } else {
            (self.successors[k].clone(), true)
        }
    }

    pub fn resolve(&self, source: &str, id: &str) -> Own {
        let Some(s) = source_index(source) else {
            return Own {
                status: UNMAPPED,
                ..Own::default()
            };
        };
        let mut found: Vec<u32> = Vec::new();
        let mut via = false;
        if s == 0 {
            let bare = id.trim();
            let bare = bare.strip_prefix(PREFIX).unwrap_or(bare);
            let bare = bare.strip_prefix("ror.org/").unwrap_or(bare);
            if let Some(idx) = self.index(&bare.to_ascii_lowercase()) {
                let (t, v) = self.targets(idx);
                found = t;
                via = v;
            }
        } else if let Some(t) = self
            .crosswalk
            .get(&(s as u8, normalise(SCHEMES[s], id)))
            .cloned()
        {
            for idx in t {
                let (targets, v) = self.targets(idx);
                via |= v;
                found.extend(targets);
            }
        }
        found.sort_unstable();
        found.dedup();
        let status = match found.len() {
            0 => UNMAPPED,
            1 => SINGLE,
            _ => MULTIPLE,
        };
        Own {
            status,
            targets: found,
            via_successor: via,
        }
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let mut ror = Ror::default();
        let mut types_raw: Vec<Vec<String>> = Vec::new();
        scan(
            &dir.join("ror_orgs.parquet"),
            &["ror", "status", "types"],
            |b| {
                let id = texts(b, "ror")?;
                let status = texts(b, "status")?;
                let types = lists(b, "types")?;
                for r in 0..b.num_rows() {
                    ror.ids.push(id.value(r).to_owned());
                    ror.status.push(status.value(r).to_owned());
                    types_raw.push(text_list(types, r)?);
                }
                Ok(())
            },
        )?;
        let mut order: Vec<usize> = (0..ror.ids.len()).collect();
        order.sort_by(|&a, &b| ror.ids[a].cmp(&ror.ids[b]));
        ror.ids = order.iter().map(|&k| ror.ids[k].clone()).collect();
        ror.status = order.iter().map(|&k| ror.status[k].clone()).collect();
        ror.active = ror.status.iter().map(|s| s == "active").collect();
        ror.types = order
            .iter()
            .map(|&k| {
                types_raw[k].iter().fold(0u16, |m, t| {
                    m | TYPES.iter().position(|x| x == t).map_or(1 << 8, |p| 1 << p)
                })
            })
            .collect();
        let n = ror.ids.len();
        ror.successors = vec![Vec::new(); n];
        ror.locations = vec![Vec::new(); n];
        ror.related = vec![Vec::new(); n];
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        scan(
            &dir.join("ror_successors.parquet"),
            &["ror", "active_successor"],
            |b| {
                let from = texts(b, "ror")?;
                let to = texts(b, "active_successor")?;
                for r in 0..b.num_rows() {
                    if let (Some(a), Some(c)) = (ror.index(from.value(r)), ror.index(to.value(r))) {
                        pairs.push((a, c));
                    }
                }
                Ok(())
            },
        )?;
        for (a, c) in pairs {
            ror.successors[a as usize].push(c);
        }
        for s in &mut ror.successors {
            s.sort_unstable();
            s.dedup();
        }
        let mut countries: Vec<Vec<u16>> = vec![Vec::new(); n];
        let mut locs: Vec<(u32, u32, u16)> = Vec::new();
        scan(
            &dir.join("ror_locations.parquet"),
            &["ror", "geonames_id", "country_code"],
            |b| {
                let id = texts(b, "ror")?;
                let geo = values::<UInt32Type>(b, "geonames_id")?;
                let cc = texts(b, "country_code")?;
                for r in 0..b.num_rows() {
                    let idx = ror.index(id.value(r)).context("unknown ROR in locations")?;
                    locs.push((idx, geo.value(r), text_at(cc, r).map_or(0, country)));
                }
                Ok(())
            },
        )?;
        for (idx, geo, cc) in locs {
            ror.locations[idx as usize].push(geo);
            if cc != 0 && !countries[idx as usize].contains(&cc) {
                countries[idx as usize].push(cc);
            }
        }
        let mut rel: Vec<(u32, u32)> = Vec::new();
        scan(
            &dir.join("ror_relationships.parquet"),
            &["ror", "type", "related"],
            |b| {
                let id = texts(b, "ror")?;
                let kind = texts(b, "type")?;
                let other = texts(b, "related")?;
                for r in 0..b.num_rows() {
                    if matches!(kind.value(r), "parent" | "child")
                        && let (Some(a), Some(c)) =
                            (ror.index(id.value(r)), ror.index(other.value(r)))
                    {
                        rel.push((a, c));
                    }
                }
                Ok(())
            },
        )?;
        for (a, c) in rel {
            for x in ror.targets(a).0 {
                for y in ror.targets(c).0 {
                    if x != y {
                        ror.related[x as usize].push(y);
                        ror.related[y as usize].push(x);
                    }
                }
            }
        }
        for r in &mut ror.related {
            r.sort_unstable();
            r.dedup();
        }
        let mut walk: HashMap<(u8, String), Vec<u32>> = HashMap::new();
        scan(
            &dir.join("ror_crosswalk.parquet"),
            &["scheme", "value_norm", "ror"],
            |b| {
                let scheme = texts(b, "scheme")?;
                let value = texts(b, "value_norm")?;
                let id = texts(b, "ror")?;
                for r in 0..b.num_rows() {
                    let Some(s) = SCHEMES.iter().position(|x| *x == scheme.value(r)) else {
                        continue;
                    };
                    if let Some(idx) = ror.index(id.value(r)) {
                        walk.entry((s as u8, value.value(r).to_owned()))
                            .or_default()
                            .push(idx);
                    }
                }
                Ok(())
            },
        )?;
        for v in walk.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        ror.crosswalk = walk;
        let mut names: HashMap<String, Vec<(u16, NameHit)>> = HashMap::new();
        scan(
            &dir.join("ror_names.parquet"),
            &["ror", "name_norm", "kind"],
            |b| {
                let id = texts(b, "ror")?;
                let name = texts(b, "name_norm")?;
                let kind = texts(b, "kind")?;
                for r in 0..b.num_rows() {
                    let text = name.value(r);
                    if text.is_empty() {
                        continue;
                    }
                    let Some(k) = KINDS.iter().position(|x| *x == kind.value(r)) else {
                        continue;
                    };
                    let idx = ror.index(id.value(r)).context("unknown ROR in names")?;
                    let (targets, via) = ror.targets(idx);
                    let entry = names.entry(text.to_owned()).or_default();
                    for &cc in &countries[idx as usize] {
                        for &t in &targets {
                            entry.push((
                                cc,
                                NameHit {
                                    ror: t,
                                    kind: k as u8 + 1,
                                    via_successor: via,
                                },
                            ));
                        }
                    }
                }
                Ok(())
            },
        )?;
        for v in names.values_mut() {
            v.sort_unstable_by_key(|(cc, h)| (*cc, h.ror, h.via_successor, h.kind));
            v.dedup_by(|a, b| a.0 == b.0 && a.1.ror == b.1.ror);
        }
        ror.names = names;
        ror.countries = countries;
        Ok(ror)
    }

    pub fn name_hits(&self, name: &str, cc: u16) -> Vec<NameHit> {
        self.names
            .get(name)
            .map(|v| v.iter().filter(|x| x.0 == cc).map(|x| x.1).collect())
            .unwrap_or_default()
    }
}
