use crate::evidence::{decode, encode};
use crate::geo::Strings;
use crate::norm::norm;
use crate::ror::{ABSENT, Own, Ror, country, source_index};
use crate::table::{lists, parts, scan, text_at, texts, values};
use anyhow::{Context, Result};
use arrow_array::types::{UInt16Type, UInt64Type};
use arrow_array::{Array, RecordBatch, StringArray, StructArray};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

pub const TABLES: [&str; 4] = [
    "affiliations",
    "fundings",
    "peer_reviews",
    "research_resources",
];
pub const SECTIONS: [&str; 7] = [
    "employment",
    "education",
    "qualification",
    "invited-position",
    "distinction",
    "membership",
    "service",
];
pub const GROUPS: usize = 10;
pub const NO_HOST: u16 = u16::MAX;
pub const NO_SECTION: u8 = u8::MAX;
pub const NO_SOURCE: u8 = u8::MAX;
pub const NO_PUT: u64 = u64::MAX;
pub const NO_YEAR: u16 = 0;
pub const NO_ORG: u32 = u32::MAX;
const CHUNK: usize = 64;

#[derive(Clone, Copy, Debug, Default)]
pub struct Mention {
    pub orcid: u64,
    pub put_code: u64,
    pub host: u16,
    pub table: u8,
    pub section: u8,
    pub name: u32,
    pub form: u32,
    pub country: u16,
    pub city: u32,
    pub region: u32,
    pub id: u32,
    pub source: u8,
    pub start: u16,
    pub end: u16,
    pub undated: bool,
    pub own: u32,
    pub org: u32,
}

impl Mention {
    pub fn group(&self) -> usize {
        if self.table == 0 {
            usize::from(self.section.min(6))
        } else {
            6 + usize::from(self.table)
        }
    }

    pub fn group_name(group: usize) -> String {
        if group < 7 {
            format!("affiliations/{}", SECTIONS[group])
        } else {
            TABLES[group - 6].to_owned()
        }
    }

    pub fn window(&self, release: u16) -> (u16, u16) {
        let end = if self.end == NO_YEAR {
            release
        } else {
            self.end
        };
        if self.undated {
            (0, end)
        } else {
            (self.start.min(end), self.start.max(end))
        }
    }
}

pub struct Mentions {
    pub rows: Vec<Mention>,
    pub strings: Strings,
    pub ids: Strings,
    pub forms: Vec<(u32, u16)>,
    pub owns: Vec<Own>,
    pub odd_orcids: Vec<String>,
}

impl Mentions {
    pub fn orcid_text(&self, code: u64) -> String {
        match u64::MAX.checked_sub(code) {
            Some(k) if (k as usize) < self.odd_orcids.len() => self.odd_orcids[k as usize].clone(),
            _ => decode(code),
        }
    }

    pub fn own(&self, m: &Mention) -> &Own {
        &self.owns[m.own as usize]
    }

    pub fn label(&self, m: &Mention) -> &[u32] {
        &self.owns[m.own as usize].targets
    }
}

pub type Names = HashMap<String, u32>;

pub fn name_key(country: &str, raw: &str) -> String {
    format!("{}\u{1f}{raw}", country.trim())
}

pub fn load_names(path: &Path) -> Result<Names> {
    let mut out: Names = HashMap::new();
    if !path.exists() {
        return Ok(out);
    }
    scan(path, &["raw", "country", "org_id"], |b| {
        let raw = texts(b, "raw")?;
        let cc = texts(b, "country")?;
        let id = values::<arrow_array::types::UInt32Type>(b, "org_id")?;
        for r in 0..b.num_rows() {
            let (Some(name), true) = (text_at(raw, r), id.is_valid(r)) else {
                continue;
            };
            let key = name_key(text_at(cc, r).unwrap_or(""), name);
            let v = id.value(r);
            out.entry(key).and_modify(|e| *e = (*e).min(v)).or_insert(v);
        }
        Ok(())
    })?;
    Ok(out)
}

pub fn fold(orcid: u64) -> usize {
    (mix(orcid) & 3) as usize
}

pub fn holdout(orcid: u64) -> bool {
    (mix(orcid) >> 8) & 15 == 0
}

pub fn calibration(orcid: u64) -> bool {
    (mix(orcid) >> 8) & 15 == 1
}

pub fn excluded(orcid: u64) -> bool {
    (mix(orcid) >> 8) & 15 < 2
}

pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn key_hash(m: &Mention, salt: u64) -> u64 {
    mix(mix(m.orcid ^ salt) ^ m.put_code.rotate_left(17) ^ u64::from(m.host))
}

struct Raw {
    orcid: String,
    put_code: u64,
    host: u16,
    table: u8,
    section: u8,
    name: String,
    country: u16,
    city: String,
    region: String,
    id: String,
    source: u8,
    start: u16,
    end: u16,
    undated: bool,
    org: u32,
}

fn year(batch: &RecordBatch, name: &str, row: usize) -> Result<u16> {
    let a = values::<UInt16Type>(batch, name)?;
    Ok(if a.is_valid(row) {
        a.value(row)
    } else {
        NO_YEAR
    })
}

fn opt(a: &StringArray, row: usize) -> &str {
    text_at(a, row).unwrap_or("")
}

fn source_code(text: &str) -> u8 {
    source_index(text).map_or(if text.is_empty() { NO_SOURCE } else { 254 }, |s| s as u8)
}

fn read_file(path: &Path, table: u8, names: &Names) -> Result<Vec<Raw>> {
    let mut out = Vec::new();
    let base: Vec<&str> = vec!["orcid", "put_code"];
    let cols: Vec<&str> = match table {
        0 => [
            "section",
            "org_name",
            "org_city",
            "org_region",
            "org_country",
            "disambiguated_id",
            "disambiguation_source",
            "start_year",
            "end_year",
        ]
        .to_vec(),
        1 => [
            "org_name",
            "org_city",
            "org_region",
            "org_country",
            "disambiguated_id",
            "disambiguation_source",
            "start_year",
            "end_year",
        ]
        .to_vec(),
        2 => [
            "org_name",
            "org_city",
            "org_region",
            "org_country",
            "disambiguated_id",
            "disambiguation_source",
            "completion_year",
        ]
        .to_vec(),
        _ => ["hosts", "start_year", "end_year"].to_vec(),
    };
    let all: Vec<&str> = base.into_iter().chain(cols).collect();
    scan(path, &all, |b| {
        let orcid = texts(b, "orcid")?;
        let put = values::<UInt64Type>(b, "put_code")?;
        for r in 0..b.num_rows() {
            let put_code = if put.is_valid(r) {
                put.value(r)
            } else {
                NO_PUT
            };
            let (start, end, undated) = match table {
                2 => {
                    let y = year(b, "completion_year", r)?;
                    (y, y, y == NO_YEAR)
                }
                _ => {
                    let s = year(b, "start_year", r)?;
                    let e = year(b, "end_year", r)?;
                    match (table, s, e) {
                        (0, _, _) => (s, e, s == NO_YEAR),
                        (_, NO_YEAR, NO_YEAR) => (NO_YEAR, NO_YEAR, true),
                        (_, NO_YEAR, e) => (e, e, false),
                        (_, s, NO_YEAR) => (s, s, false),
                        (_, s, e) => (s, e, false),
                    }
                }
            };
            if table == 3 {
                let hosts = lists(b, "hosts")?;
                if hosts.is_null(r) {
                    continue;
                }
                let inner = hosts.value(r);
                let st = inner
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .context("hosts items are not structs")?;
                let field = |n: &str| -> Result<&StringArray> {
                    st.column_by_name(n)
                        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                        .with_context(|| format!("hosts.{n} missing"))
                };
                let (name, city, region, cc, id, src) = (
                    field("name")?,
                    field("city")?,
                    field("region")?,
                    field("country")?,
                    field("disambiguated_id")?,
                    field("disambiguation_source")?,
                );
                for k in 0..st.len() {
                    let org = names
                        .get(&name_key(opt(cc, k), opt(name, k)))
                        .copied()
                        .unwrap_or(NO_ORG);
                    out.push(Raw {
                        orcid: orcid.value(r).to_owned(),
                        put_code,
                        host: k as u16,
                        table,
                        section: NO_SECTION,
                        name: norm(opt(name, k)),
                        country: country(opt(cc, k)),
                        city: norm(opt(city, k)),
                        region: norm(opt(region, k)),
                        id: opt(id, k).trim().to_owned(),
                        source: source_code(opt(src, k)),
                        start,
                        end,
                        undated,
                        org,
                    });
                }
                continue;
            }
            let section = if table == 0 {
                let s = texts(b, "section")?.value(r);
                SECTIONS.iter().position(|x| *x == s).map_or(6, |p| p as u8)
            } else {
                NO_SECTION
            };
            let raw_name = opt(texts(b, "org_name")?, r);
            let raw_cc = opt(texts(b, "org_country")?, r);
            let org = names
                .get(&name_key(raw_cc, raw_name))
                .copied()
                .unwrap_or(NO_ORG);
            out.push(Raw {
                orcid: orcid.value(r).to_owned(),
                put_code,
                host: NO_HOST,
                table,
                section,
                name: norm(raw_name),
                country: country(raw_cc),
                city: norm(opt(texts(b, "org_city")?, r)),
                region: norm(opt(texts(b, "org_region")?, r)),
                id: opt(texts(b, "disambiguated_id")?, r).trim().to_owned(),
                source: source_code(opt(texts(b, "disambiguation_source")?, r)),
                start,
                end,
                undated,
                org,
            });
        }
        Ok(())
    })?;
    Ok(out)
}

pub fn load(
    root: &Path,
    ror: &Ror,
    names: &Names,
    mut progress: impl FnMut(&str),
) -> Result<Mentions> {
    let mut strings = Strings::new();
    let mut ids = Strings::new();
    let mut form_map: HashMap<(u32, u16), u32> = HashMap::new();
    let mut forms: Vec<(u32, u16)> = Vec::new();
    let mut own_map: HashMap<(u8, u32), u32> = HashMap::new();
    let mut owns: Vec<Own> = vec![Own::default()];
    let mut odd: HashMap<String, u64> = HashMap::new();
    let mut odd_orcids: Vec<String> = Vec::new();
    let mut rows: Vec<Mention> = Vec::new();
    for (t, table) in TABLES.iter().enumerate() {
        let files = parts(&root.join(table))?;
        for chunk in files.chunks(CHUNK) {
            let batches: Vec<Vec<Raw>> = chunk
                .par_iter()
                .map(|p| read_file(p, t as u8, names))
                .collect::<Result<_>>()?;
            for raw in batches.into_iter().flatten() {
                let orcid = match encode(&raw.orcid) {
                    Some(c) => c,
                    None => {
                        let next = odd.len() as u64;
                        let k = *odd.entry(raw.orcid.clone()).or_insert_with(|| {
                            odd_orcids.push(raw.orcid.clone());
                            next
                        });
                        u64::MAX - k
                    }
                };
                let name = strings.id(raw.name);
                let next = forms.len() as u32;
                let form = *form_map.entry((name, raw.country)).or_insert_with(|| {
                    forms.push((name, raw.country));
                    next
                });
                let id = ids.id(raw.id);
                let own = if id == 0 || raw.source == NO_SOURCE {
                    0
                } else {
                    let next = owns.len() as u32;
                    *own_map.entry((raw.source, id)).or_insert_with(|| {
                        owns.push(match raw.source {
                            254 => Own {
                                status: crate::ror::UNMAPPED,
                                ..Own::default()
                            },
                            s => ror.resolve(crate::ror::SOURCES[s as usize], ids.text(id)),
                        });
                        next
                    })
                };
                rows.push(Mention {
                    orcid,
                    put_code: raw.put_code,
                    host: raw.host,
                    table: raw.table,
                    section: raw.section,
                    name,
                    form,
                    country: raw.country,
                    city: strings.id(raw.city),
                    region: strings.id(raw.region),
                    id,
                    source: raw.source,
                    start: raw.start,
                    end: raw.end,
                    undated: raw.undated,
                    own,
                    org: raw.org,
                });
            }
        }
        progress(&format!("{table}: {} mentions so far", rows.len()));
    }
    owns[0].status = ABSENT;
    Ok(Mentions {
        rows,
        strings,
        ids,
        forms,
        owns,
        odd_orcids,
    })
}

pub fn selection(path: &Path, ms: &Mentions) -> Result<Vec<bool>> {
    let odd: HashMap<&str, u64> = ms
        .odd_orcids
        .iter()
        .enumerate()
        .map(|(k, s)| (s.as_str(), u64::MAX - k as u64))
        .collect();
    let mut keys: std::collections::HashSet<(u64, u64, u16, u8)> = std::collections::HashSet::new();
    scan(path, &["orcid", "put_code", "host_index", "table"], |b| {
        let orcid = texts(b, "orcid")?;
        let put = values::<UInt64Type>(b, "put_code")?;
        let host = values::<UInt16Type>(b, "host_index")?;
        let table = texts(b, "table")?;
        for r in 0..b.num_rows() {
            let text = orcid.value(r);
            let Some(code) = encode(text).or_else(|| odd.get(text).copied()) else {
                continue;
            };
            let Some(t) = TABLES.iter().position(|x| *x == table.value(r)) else {
                continue;
            };
            keys.insert((
                code,
                if put.is_valid(r) {
                    put.value(r)
                } else {
                    NO_PUT
                },
                if host.is_valid(r) {
                    host.value(r)
                } else {
                    NO_HOST
                },
                t as u8,
            ));
        }
        Ok(())
    })?;
    Ok(ms
        .rows
        .par_iter()
        .map(|m| keys.contains(&(m.orcid, m.put_code, m.host, m.table)))
        .collect())
}
