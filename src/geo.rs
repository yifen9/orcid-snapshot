use crate::norm::norm;
use crate::ror::country;
use crate::table::{scan, text_at, texts, values};
use anyhow::Result;
use arrow_array::Array;
use arrow_array::types::{Int64Type, UInt32Type};
use arrow_array::{BooleanArray, RecordBatch};
use std::collections::HashMap;
use std::path::Path;

pub const NOT_NAMES: [&str; 13] = [
    "post", "link", "wkdt", "iata", "icao", "faac", "unlc", "abbr", "fr_1793", "lauc", "nuts",
    "phon", "tcid",
];

pub const MAIN: u8 = 1;
pub const PREFERRED: u8 = 2;
pub const HISTORIC: u8 = 4;
pub const COLLOQUIAL: u8 = 8;
pub const SHORT: u8 = 16;
pub const NONE: u32 = u32::MAX;

#[derive(Default)]
pub struct Strings {
    map: HashMap<String, u32>,
    list: Vec<String>,
}

impl Strings {
    pub fn new() -> Self {
        let mut s = Strings::default();
        s.id(String::new());
        s
    }

    pub fn id(&mut self, text: String) -> u32 {
        if let Some(&k) = self.map.get(&text) {
            return k;
        }
        let k = self.list.len() as u32;
        self.list.push(text.clone());
        self.map.insert(text, k);
        k
    }

    pub fn get(&self, text: &str) -> Option<u32> {
        self.map.get(text).copied()
    }

    pub fn text(&self, id: u32) -> &str {
        &self.list[id as usize]
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }
}

pub fn real_name(language: Option<&str>) -> bool {
    language.is_none_or(|l| !NOT_NAMES.contains(&l))
}

#[derive(Default)]
pub struct Gazetteer {
    pub ids: Vec<u32>,
    pub country: Vec<u16>,
    pub admin1: Vec<u32>,
    pub class: Vec<u8>,
    pub population: Vec<i64>,
    pub admin_keys: HashMap<String, u32>,
    pub admin_names: HashMap<u32, Vec<u32>>,
    pub place_names: HashMap<u32, Vec<u32>>,
    pub by_string: HashMap<(u32, u16), Vec<(u32, u8)>>,
}

fn flag(array: &BooleanArray, row: usize) -> bool {
    array.is_valid(row) && array.value(row)
}

fn booleans<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>())
        .ok_or_else(|| anyhow::anyhow!("column {name} is not boolean"))
}

impl Gazetteer {
    pub fn index(&self, geonameid: u32) -> Option<usize> {
        self.ids.binary_search(&geonameid).ok()
    }

    pub fn load(
        dir: &Path,
        strings: &Strings,
        keep: &dyn Fn(u32) -> bool,
        index: bool,
    ) -> Result<Self> {
        let mut g = Gazetteer::default();
        let mut rows: Vec<(u32, u16, Option<String>, u8, i64)> = Vec::new();
        scan(
            &dir.join("places.parquet"),
            &[
                "geonameid",
                "feature_class",
                "country_code",
                "admin1_code",
                "population",
            ],
            |b| {
                let id = values::<UInt32Type>(b, "geonameid")?;
                let class = texts(b, "feature_class")?;
                let cc = texts(b, "country_code")?;
                let a1 = texts(b, "admin1_code")?;
                let pop = values::<Int64Type>(b, "population")?;
                for r in 0..b.num_rows() {
                    let c = text_at(cc, r).unwrap_or("");
                    let key = text_at(a1, r)
                        .filter(|a| !a.is_empty())
                        .map(|a| format!("{c}.{a}"));
                    rows.push((
                        id.value(r),
                        country(c),
                        key,
                        u8::from(class.value(r) == "A"),
                        if pop.is_valid(r) { pop.value(r) } else { 0 },
                    ));
                }
                Ok(())
            },
        )?;
        rows.sort_unstable_by_key(|r| r.0);
        let mut admin_geo: HashMap<u32, u32> = HashMap::new();
        scan(
            &dir.join("admin1.parquet"),
            &["code", "name", "asciiname", "geonameid"],
            |b| {
                let code = texts(b, "code")?;
                let name = texts(b, "name")?;
                let ascii = texts(b, "asciiname")?;
                let geo = values::<UInt32Type>(b, "geonameid")?;
                for r in 0..b.num_rows() {
                    let next = g.admin_keys.len() as u32;
                    let key = *g.admin_keys.entry(code.value(r).to_owned()).or_insert(next);
                    let suffix = code.value(r).split_once('.').map_or("", |s| s.1);
                    for text in [name.value(r), ascii.value(r), suffix] {
                        if let Some(s) = strings.get(&norm(text)).filter(|&s| s != 0) {
                            g.admin_names.entry(key).or_default().push(s);
                        }
                    }
                    if geo.is_valid(r) {
                        admin_geo.insert(geo.value(r), key);
                    }
                }
                Ok(())
            },
        )?;
        for r in &rows {
            g.ids.push(r.0);
            g.country.push(r.1);
            g.admin1.push(match &r.2 {
                Some(k) => match g.admin_keys.get(k) {
                    Some(&v) => v,
                    None => {
                        let next = g.admin_keys.len() as u32;
                        g.admin_keys.insert(k.clone(), next);
                        next
                    }
                },
                None => NONE,
            });
            g.class.push(r.3);
            g.population.push(r.4);
        }
        drop(rows);
        let mut by_string: HashMap<(u32, u16), Vec<(u32, u8)>> = HashMap::new();
        scan(
            &dir.join("place_names.parquet"),
            &[
                "geonameid",
                "name_norm",
                "kind",
                "language",
                "is_preferred_name",
                "is_short_name",
                "is_colloquial",
                "is_historic",
            ],
            |b| {
                let id = values::<UInt32Type>(b, "geonameid")?;
                let name = texts(b, "name_norm")?;
                let kind = texts(b, "kind")?;
                let lang = texts(b, "language")?;
                let preferred = booleans(b, "is_preferred_name")?;
                let short = booleans(b, "is_short_name")?;
                let colloquial = booleans(b, "is_colloquial")?;
                let historic = booleans(b, "is_historic")?;
                for r in 0..b.num_rows() {
                    let language = text_at(lang, r);
                    let geo = id.value(r);
                    let Some(s) = strings.get(name.value(r)).filter(|&s| s != 0) else {
                        continue;
                    };
                    if let Some(&key) = admin_geo.get(&geo)
                        && (real_name(language) || language == Some("abbr"))
                    {
                        g.admin_names.entry(key).or_default().push(s);
                    }
                    if !real_name(language) {
                        continue;
                    }
                    let Some(p) = g.index(geo) else {
                        continue;
                    };
                    let mut f = 0u8;
                    if kind.value(r) != "alternate" {
                        f |= MAIN;
                    }
                    if flag(preferred, r) {
                        f |= PREFERRED;
                    }
                    if flag(historic, r) {
                        f |= HISTORIC;
                    }
                    if flag(colloquial, r) {
                        f |= COLLOQUIAL;
                    }
                    if flag(short, r) {
                        f |= SHORT;
                    }
                    if index {
                        by_string
                            .entry((s, g.country[p]))
                            .or_default()
                            .push((p as u32, f));
                    }
                    if keep(geo) {
                        g.place_names.entry(geo).or_default().push(s);
                    }
                }
                Ok(())
            },
        )?;
        for v in by_string.values_mut() {
            v.sort_unstable();
            let mut merged: Vec<(u32, u8)> = Vec::with_capacity(v.len());
            for &(p, f) in v.iter() {
                match merged.last_mut() {
                    Some(last) if last.0 == p => last.1 |= f,
                    _ => merged.push((p, f)),
                }
            }
            *v = merged;
        }
        g.by_string = by_string;
        for v in g.place_names.values_mut().chain(g.admin_names.values_mut()) {
            v.sort_unstable();
            v.dedup();
        }
        Ok(g)
    }

    pub fn admin_of(&self, geonameid: u32) -> u32 {
        self.index(geonameid).map_or(NONE, |p| self.admin1[p])
    }

    pub fn names_of(&self, geonameid: u32) -> &[u32] {
        self.place_names
            .get(&geonameid)
            .map_or(&[][..], |v| v.as_slice())
    }

    pub fn admin_names_of(&self, admin: u32) -> &[u32] {
        self.admin_names
            .get(&admin)
            .map_or(&[][..], |v| v.as_slice())
    }

    pub fn candidates(&self, string: u32, cc: u16) -> &[(u32, u8)] {
        self.by_string
            .get(&(string, cc))
            .map_or(&[][..], |v| v.as_slice())
    }
}
