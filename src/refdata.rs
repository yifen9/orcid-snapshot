use crate::io::write_json;
use crate::norm::norm;
use crate::table::{
    self, Column, Writer, f64s, opt_f64s, opt_flags, opt_i32s, opt_i64s, opt_strs, opt_u8s,
    opt_u32s, str_lists, strs, u8s, u32s,
};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Cross<'a> = (String, String, String, String, &'a str, Option<bool>);

const ROR_PREFIX: &str = "https://ror.org/";
const CHUNK: usize = 1 << 20;
const SCHEMES: [&str; 4] = ["grid", "fundref", "isni", "wikidata"];
const KINDS: [&str; 4] = ["ror_display", "alias", "label", "acronym"];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    id: String,
    status: String,
    types: Vec<String>,
    established: Option<i32>,
    names: Vec<Name>,
    locations: Vec<Location>,
    relationships: Vec<Relationship>,
    external_ids: Vec<ExternalId>,
    links: Vec<Link>,
    domains: Vec<String>,
    admin: Admin,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Name {
    value: String,
    types: Vec<String>,
    lang: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Location {
    geonames_id: u32,
    geonames_details: Details,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Details {
    continent_code: Option<String>,
    continent_name: Option<String>,
    country_code: Option<String>,
    country_name: Option<String>,
    country_subdivision_code: Option<String>,
    country_subdivision_name: Option<String>,
    lat: Option<f64>,
    lng: Option<f64>,
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Relationship {
    #[serde(rename = "type")]
    kind: String,
    label: String,
    id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExternalId {
    #[serde(rename = "type")]
    kind: String,
    all: Vec<String>,
    preferred: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Link {
    #[serde(rename = "type")]
    kind: String,
    value: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Admin {
    created: Stamp,
    last_modified: Stamp,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stamp {
    date: String,
    schema_version: String,
}

#[derive(Debug, Serialize)]
pub struct Input {
    pub path: String,
    pub bytes: u64,
}

impl Input {
    pub fn of(path: &Path) -> Result<Self> {
        let bytes = std::fs::metadata(path)
            .with_context(|| format!("reading {}", path.display()))?
            .len();
        Ok(Self {
            path: path.display().to_string(),
            bytes,
        })
    }
}

#[derive(Debug, Serialize)]
struct RorSummary {
    inputs: Vec<Input>,
    rows: BTreeMap<String, u64>,
    records: u64,
    status: BTreeMap<String, u64>,
    active_successor_count: BTreeMap<String, BTreeMap<String, u64>>,
    active_successor_chain: BTreeMap<String, BTreeMap<String, u64>>,
    crosswalk: BTreeMap<String, BTreeMap<String, u64>>,
    ringgold_pairs_with_unknown_ror: u64,
    ringgold_duplicate_pairs: u64,
    seconds: f64,
}

#[derive(Debug, Serialize)]
struct GeonamesSummary {
    inputs: Vec<Input>,
    rows: BTreeMap<String, u64>,
    features: u64,
    places_by_class: BTreeMap<String, u64>,
    alternates: u64,
    alternates_of_places: u64,
    seconds: f64,
}

pub struct Options {
    pub ror: PathBuf,
    pub ringgold: PathBuf,
    pub geonames: PathBuf,
    pub out: PathBuf,
}

pub fn run(options: &Options) -> Result<()> {
    let ror_out = options.out.join(format!("ror-{}", leaf(&options.ror)?));
    ror(&options.ror, &options.ringgold, &ror_out)?;
    let geo_out = options
        .out
        .join(format!("geonames-{}", leaf(&options.geonames)?));
    geonames(&options.geonames, &geo_out)
}

fn leaf(path: &Path) -> Result<String> {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .with_context(|| format!("{} has no name", path.display()))
}

pub fn bare(id: &str) -> Result<&str> {
    id.strip_prefix(ROR_PREFIX)
        .with_context(|| format!("{id} is not a ROR URL"))
}

pub fn normalise(scheme: &str, value: &str) -> String {
    let value = value.trim();
    match scheme {
        "fundref" => value.rsplit('/').next().unwrap_or(value).trim().to_owned(),
        "grid" => value.to_ascii_lowercase(),
        "isni" => value
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_uppercase(),
        "wikidata" => value.to_ascii_uppercase(),
        _ => value.to_owned(),
    }
}

pub fn successors<'a>(
    graph: &BTreeMap<&'a str, (bool, Vec<&'a str>)>,
    start: &'a str,
) -> Result<Vec<(&'a str, u8)>> {
    let mut seen = BTreeSet::from([start]);
    let mut level = vec![start];
    let mut found = Vec::new();
    let mut depth = 0u8;
    while !level.is_empty() {
        depth = depth
            .checked_add(1)
            .with_context(|| format!("{start} has a successor chain too long"))?;
        let mut next = Vec::new();
        for id in &level {
            if let Some((_, targets)) = graph.get(id) {
                for &target in targets {
                    if let Some((active, _)) = graph.get(target)
                        && seen.insert(target)
                    {
                        if *active {
                            found.push((target, depth));
                        } else {
                            next.push(target);
                        }
                    }
                }
            }
        }
        level = next;
    }
    found.sort_unstable();
    Ok(found)
}

fn single_json(dir: &Path) -> Result<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "json") {
            found.push(path);
        }
    }
    match found.as_slice() {
        [one] => Ok(one.clone()),
        _ => bail!("{} must hold exactly one JSON file", dir.display()),
    }
}

pub fn ringgold(path: &Path) -> Result<Vec<(String, String)>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut lines = BufReader::new(file).lines();
    let header = lines.next().transpose()?.unwrap_or_default();
    if header.trim_end_matches('\r') != "r,ror" {
        bail!("{} has header {header:?}, expected r,ror", path.display());
    }
    let mut out = Vec::new();
    for line in lines {
        let line = line?;
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((r, ror)) = line.split_once(',') else {
            bail!("{} has a malformed line {line:?}", path.display());
        };
        if ror.contains(',') {
            bail!("{} has a malformed line {line:?}", path.display());
        }
        out.push((r.to_owned(), ror.to_owned()));
    }
    Ok(out)
}

fn ror(dir: &Path, ringgold_path: &Path, out: &Path) -> Result<()> {
    let clock = Instant::now();
    let path = single_json(dir)?;
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut records: Vec<Record> =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    drop(text);
    records.sort_by(|a, b| a.id.cmp(&b.id));
    let ids: Vec<&str> = records.iter().map(|r| bare(&r.id)).collect::<Result<_>>()?;
    if ids.windows(2).any(|w| w[0] == w[1]) {
        bail!("{} repeats a ROR id", path.display());
    }
    let mut graph: BTreeMap<&str, (bool, Vec<&str>)> = BTreeMap::new();
    for (record, &id) in records.iter().zip(&ids) {
        let mut targets = Vec::new();
        for r in &record.relationships {
            if r.kind == "successor" {
                targets.push(bare(&r.id)?);
            }
        }
        graph.insert(id, (record.status == "active", targets));
    }
    let mut rows = BTreeMap::new();
    let mut status: BTreeMap<String, u64> = BTreeMap::new();
    let mut chains: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();

    let mut counts: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut reached: Vec<Option<Vec<(&str, u8)>>> = Vec::with_capacity(records.len());
    for (record, &id) in records.iter().zip(&ids) {
        *status.entry(record.status.clone()).or_default() += 1;
        if record.status == "active" {
            reached.push(None);
            continue;
        }
        let found = successors(&graph, id)?;
        *counts
            .entry(record.status.clone())
            .or_default()
            .entry(found.len().to_string())
            .or_default() += 1;
        for hit in &found {
            *chains
                .entry(record.status.clone())
                .or_default()
                .entry(hit.1.to_string())
                .or_default() += 1;
        }
        reached.push(Some(found));
    }
    let display: Vec<Option<&str>> = records
        .iter()
        .map(|r| {
            r.names
                .iter()
                .find(|n| n.types.iter().any(|t| t == "ror_display"))
                .map(|n| n.value.as_str())
        })
        .collect();
    let countries: Vec<Vec<String>> = records
        .iter()
        .map(|r| {
            let mut seen = Vec::new();
            for l in &r.locations {
                if let Some(c) = &l.geonames_details.country_code
                    && !seen.contains(c)
                {
                    seen.push(c.clone());
                }
            }
            seen
        })
        .collect();
    let orgs: Vec<Column> = vec![
        strs("ror", ids.iter()),
        strs("status", records.iter().map(|r| r.status.as_str())),
        str_lists(
            "types",
            &records.iter().map(|r| r.types.clone()).collect::<Vec<_>>(),
        ),
        opt_i32s(
            "established",
            records.iter().map(|r| r.established).collect(),
        ),
        opt_strs("name", display),
        str_lists("country_codes", &countries),
        opt_u32s(
            "geonames_id",
            records
                .iter()
                .map(|r| r.locations.first().map(|l| l.geonames_id))
                .collect(),
        ),
        opt_u8s(
            "n_active_successors",
            reached
                .iter()
                .map(|s| s.as_ref().map(|f| u8::try_from(f.len())).transpose())
                .collect::<Result<_, _>>()?,
        ),
        str_lists(
            "domains",
            &records
                .iter()
                .map(|r| r.domains.clone())
                .collect::<Vec<_>>(),
        ),
        strs(
            "created",
            records.iter().map(|r| r.admin.created.date.as_str()),
        ),
        strs(
            "created_schema",
            records
                .iter()
                .map(|r| r.admin.created.schema_version.as_str()),
        ),
        strs(
            "last_modified",
            records.iter().map(|r| r.admin.last_modified.date.as_str()),
        ),
        strs(
            "last_modified_schema",
            records
                .iter()
                .map(|r| r.admin.last_modified.schema_version.as_str()),
        ),
    ];
    rows.insert(
        "ror_orgs".to_owned(),
        table::write(&out.join("ror_orgs.parquet"), orgs)?,
    );

    let pairs: Vec<(&str, &str, u8)> = ids
        .iter()
        .zip(&reached)
        .flat_map(|(&id, s)| s.iter().flatten().map(move |h| (id, h.0, h.1)))
        .collect();
    rows.insert(
        "ror_successors".to_owned(),
        table::write(
            &out.join("ror_successors.parquet"),
            vec![
                strs("ror", pairs.iter().map(|p| p.0)),
                strs("active_successor", pairs.iter().map(|p| p.1)),
                u8s("chain", pairs.iter().map(|p| p.2).collect()),
            ],
        )?,
    );

    let mut names: Vec<(&str, &str, &str, Option<&str>)> = Vec::new();
    for (record, &id) in records.iter().zip(&ids) {
        for n in &record.names {
            for kind in &n.types {
                if !KINDS.contains(&kind.as_str()) {
                    bail!("{id} has a name of unknown kind {kind}");
                }
                names.push((id, kind.as_str(), n.value.as_str(), n.lang.as_deref()));
            }
        }
    }
    names.sort_unstable();
    names.dedup();
    let normed: Vec<String> = names.par_iter().map(|n| norm(n.2)).collect();
    rows.insert(
        "ror_names".to_owned(),
        table::write(
            &out.join("ror_names.parquet"),
            vec![
                strs("ror", names.iter().map(|n| n.0)),
                strs("name", names.iter().map(|n| n.2)),
                strs("name_norm", normed.iter()),
                strs("kind", names.iter().map(|n| n.1)),
                opt_strs("lang", names.iter().map(|n| n.3)),
            ],
        )?,
    );

    let mut locations: Vec<(&str, u8, &Location)> = Vec::new();
    for (record, &id) in records.iter().zip(&ids) {
        for (rank, l) in record.locations.iter().enumerate() {
            let rank =
                u8::try_from(rank).with_context(|| format!("{id} has too many locations"))?;
            locations.push((id, rank, l));
        }
    }
    let details = |f: fn(&Details) -> Option<&str>| -> Vec<Option<&str>> {
        locations.iter().map(|l| f(&l.2.geonames_details)).collect()
    };
    rows.insert(
        "ror_locations".to_owned(),
        table::write(
            &out.join("ror_locations.parquet"),
            vec![
                strs("ror", locations.iter().map(|l| l.0)),
                u8s("rank", locations.iter().map(|l| l.1).collect()),
                u32s(
                    "geonames_id",
                    locations.iter().map(|l| l.2.geonames_id).collect(),
                ),
                opt_strs("name", details(|d| d.name.as_deref())),
                opt_strs("country_code", details(|d| d.country_code.as_deref())),
                opt_strs("country_name", details(|d| d.country_name.as_deref())),
                opt_strs(
                    "subdivision_code",
                    details(|d| d.country_subdivision_code.as_deref()),
                ),
                opt_strs(
                    "subdivision_name",
                    details(|d| d.country_subdivision_name.as_deref()),
                ),
                opt_strs("continent_code", details(|d| d.continent_code.as_deref())),
                opt_strs("continent_name", details(|d| d.continent_name.as_deref())),
                opt_f64s(
                    "lat",
                    locations.iter().map(|l| l.2.geonames_details.lat).collect(),
                ),
                opt_f64s(
                    "lng",
                    locations.iter().map(|l| l.2.geonames_details.lng).collect(),
                ),
            ],
        )?,
    );

    let mut relations: Vec<(&str, &str, &str, &str)> = Vec::new();
    for (record, &id) in records.iter().zip(&ids) {
        for r in &record.relationships {
            relations.push((id, r.kind.as_str(), bare(&r.id)?, r.label.as_str()));
        }
    }
    relations.sort_unstable();
    rows.insert(
        "ror_relationships".to_owned(),
        table::write(
            &out.join("ror_relationships.parquet"),
            vec![
                strs("ror", relations.iter().map(|r| r.0)),
                strs("type", relations.iter().map(|r| r.1)),
                strs("related", relations.iter().map(|r| r.2)),
                strs("label", relations.iter().map(|r| r.3)),
            ],
        )?,
    );

    let mut links: Vec<(&str, &str, &str)> = Vec::new();
    for (record, &id) in records.iter().zip(&ids) {
        for l in &record.links {
            links.push((id, l.kind.as_str(), l.value.as_str()));
        }
    }
    links.sort_unstable();
    rows.insert(
        "ror_links".to_owned(),
        table::write(
            &out.join("ror_links.parquet"),
            vec![
                strs("ror", links.iter().map(|l| l.0)),
                strs("type", links.iter().map(|l| l.1)),
                strs("value", links.iter().map(|l| l.2)),
            ],
        )?,
    );

    let mut walk: Vec<Cross> = Vec::new();
    for (record, &id) in records.iter().zip(&ids) {
        for x in &record.external_ids {
            if !SCHEMES.contains(&x.kind.as_str()) {
                bail!("{id} has an external id of unknown type {}", x.kind);
            }
            let mut values: Vec<&String> = x.all.iter().collect();
            if let Some(p) = &x.preferred
                && !x.all.contains(p)
            {
                values.push(p);
            }
            for v in values {
                walk.push((
                    x.kind.clone(),
                    normalise(&x.kind, v),
                    id.to_owned(),
                    "ror".to_owned(),
                    v.as_str(),
                    Some(x.preferred.as_ref() == Some(v)),
                ));
            }
        }
    }
    let pairs = ringgold(ringgold_path)?;
    let known: BTreeSet<&str> = ids.iter().copied().collect();
    let unknown = pairs
        .iter()
        .filter(|p| !known.contains(p.1.as_str()))
        .count() as u64;
    let mut ring: Vec<Cross> = pairs
        .iter()
        .map(|(r, ror)| {
            (
                "ringgold".to_owned(),
                normalise("ringgold", r),
                ror.clone(),
                "wikidata".to_owned(),
                r.as_str(),
                None,
            )
        })
        .collect();
    ring.sort_unstable();
    let before = ring.len();
    ring.dedup();
    let duplicates = (before - ring.len()) as u64;
    walk.extend(ring);
    walk.sort_unstable();
    let mut crosswalk: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    for w in &walk {
        *crosswalk
            .entry(w.0.clone())
            .or_default()
            .entry(w.3.clone())
            .or_default() += 1;
    }
    rows.insert(
        "ror_crosswalk".to_owned(),
        table::write(
            &out.join("ror_crosswalk.parquet"),
            vec![
                strs("scheme", walk.iter().map(|w| w.0.as_str())),
                strs("value", walk.iter().map(|w| w.4)),
                strs("value_norm", walk.iter().map(|w| w.1.as_str())),
                strs("ror", walk.iter().map(|w| w.2.as_str())),
                strs("source", walk.iter().map(|w| w.3.as_str())),
                opt_flags("preferred", walk.iter().map(|w| w.5).collect()),
            ],
        )?,
    );

    write_json(
        &out.join("summary.json"),
        &RorSummary {
            inputs: vec![Input::of(&path)?, Input::of(ringgold_path)?],
            rows,
            records: records.len() as u64,
            status,
            active_successor_count: counts,
            active_successor_chain: chains,
            crosswalk,
            ringgold_pairs_with_unknown_ror: unknown,
            ringgold_duplicate_pairs: duplicates,
            seconds: clock.elapsed().as_secs_f64(),
        },
    )
}

fn tsv(path: &Path, width: usize, mut each: impl FnMut(&[&str]) -> Result<()>) -> Result<()> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut line = String::new();
    let mut number = 0u64;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Ok(());
        }
        number += 1;
        let text = line.trim_end_matches(['\n', '\r']);
        if text.starts_with('#') || text.is_empty() {
            continue;
        }
        let fields: Vec<&str> = text.split('\t').collect();
        if fields.len() != width {
            bail!(
                "{} line {number} has {} fields, expected {width}",
                path.display(),
                fields.len()
            );
        }
        each(&fields).with_context(|| format!("{} line {number}", path.display()))?;
    }
}

fn opt(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_owned())
}

fn number<T: std::str::FromStr>(value: &str) -> Result<Option<T>> {
    if value.is_empty() {
        return Ok(None);
    }
    value
        .parse()
        .map(Some)
        .map_err(|_| anyhow::anyhow!("{value:?} is not a number"))
}

fn required<T: std::str::FromStr>(value: &str) -> Result<T> {
    number(value)?.with_context(|| "missing number".to_owned())
}

struct Place {
    id: u32,
    name: String,
    ascii: String,
    class: String,
    code: Option<String>,
    country: Option<String>,
    admin: [Option<String>; 4],
    population: Option<i64>,
    lat: f64,
    lng: f64,
    modified: Option<String>,
}

struct PlaceName {
    id: u32,
    kind: u8,
    alternate: Option<u32>,
    name: String,
    lang: Option<String>,
    marks: Option<[bool; 4]>,
    from: Option<String>,
    to: Option<String>,
}

const NAME_KINDS: [&str; 3] = ["name", "asciiname", "alternate"];

fn geonames(dir: &Path, out: &Path) -> Result<()> {
    let clock = Instant::now();
    let all = dir.join("allCountries.txt");
    let alternates_path = dir.join("alternateNamesV2.txt");
    let admin1_path = dir.join("admin1CodesASCII.txt");
    let admin2_path = dir.join("admin2Codes.txt");
    let countries_path = dir.join("countryInfo.txt");
    let hierarchy_path = dir.join("hierarchy.txt");
    let mut rows = BTreeMap::new();

    let mut places: Vec<Place> = Vec::new();
    let mut features = 0u64;
    let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
    tsv(&all, 19, |f| {
        features += 1;
        if f[6] != "P" && f[6] != "A" {
            return Ok(());
        }
        *by_class.entry(f[6].to_owned()).or_default() += 1;
        places.push(Place {
            id: required(f[0])?,
            name: f[1].to_owned(),
            ascii: f[2].to_owned(),
            class: f[6].to_owned(),
            code: opt(f[7]),
            country: opt(f[8]),
            admin: [opt(f[10]), opt(f[11]), opt(f[12]), opt(f[13])],
            population: number(f[14])?,
            lat: required(f[4])?,
            lng: required(f[5])?,
            modified: opt(f[18]),
        });
        Ok(())
    })?;
    places.sort_unstable_by_key(|p| p.id);
    if places.windows(2).any(|w| w[0].id == w[1].id) {
        bail!("{} repeats a geonameid", all.display());
    }
    let ids: Vec<u32> = places.iter().map(|p| p.id).collect();
    let mut writer = Writer::new(&out.join("places.parquet"));
    for chunk in places.chunks(CHUNK) {
        let admin = |k: usize| {
            opt_strs(
                &format!("admin{}_code", k + 1),
                chunk.iter().map(|p| p.admin[k].as_deref()),
            )
        };
        writer.push(vec![
            u32s("geonameid", chunk.iter().map(|p| p.id).collect()),
            strs("name", chunk.iter().map(|p| p.name.as_str())),
            strs("asciiname", chunk.iter().map(|p| p.ascii.as_str())),
            strs("feature_class", chunk.iter().map(|p| p.class.as_str())),
            opt_strs("feature_code", chunk.iter().map(|p| p.code.as_deref())),
            opt_strs("country_code", chunk.iter().map(|p| p.country.as_deref())),
            admin(0),
            admin(1),
            admin(2),
            admin(3),
            opt_i64s("population", chunk.iter().map(|p| p.population).collect()),
            f64s("lat", chunk.iter().map(|p| p.lat).collect()),
            f64s("lng", chunk.iter().map(|p| p.lng).collect()),
            opt_strs(
                "modification_date",
                chunk.iter().map(|p| p.modified.as_deref()),
            ),
        ])?;
    }
    rows.insert("places".to_owned(), writer.finish()?);

    let mut names: Vec<PlaceName> = Vec::with_capacity(places.len() * 4);
    for p in places.drain(..) {
        for (kind, name) in [(0u8, p.name), (1u8, p.ascii)] {
            names.push(PlaceName {
                id: p.id,
                kind,
                alternate: None,
                name,
                lang: None,
                marks: None,
                from: None,
                to: None,
            });
        }
    }
    let mut alternates = 0u64;
    let mut kept = 0u64;
    tsv(&alternates_path, 10, |f| {
        alternates += 1;
        let id: u32 = required(f[1])?;
        if ids.binary_search(&id).is_err() {
            return Ok(());
        }
        kept += 1;
        let mark = |v: &str| v == "1";
        names.push(PlaceName {
            id,
            kind: 2,
            alternate: Some(required(f[0])?),
            name: f[3].to_owned(),
            lang: opt(f[2]),
            marks: Some([mark(f[4]), mark(f[5]), mark(f[6]), mark(f[7])]),
            from: opt(f[8]),
            to: opt(f[9]),
        });
        Ok(())
    })?;
    names.par_sort_unstable_by_key(|n| (n.id, n.kind, n.alternate));
    let mut writer = Writer::new(&out.join("place_names.parquet"));
    for chunk in names.chunks(CHUNK) {
        let normed: Vec<String> = chunk.par_iter().map(|n| norm(&n.name)).collect();
        let mark = |k: usize| {
            opt_flags(
                MARKS[k],
                chunk.iter().map(|n| n.marks.map(|m| m[k])).collect(),
            )
        };
        writer.push(vec![
            u32s("geonameid", chunk.iter().map(|n| n.id).collect()),
            strs("name", chunk.iter().map(|n| n.name.as_str())),
            strs("name_norm", normed.iter()),
            strs(
                "kind",
                chunk.iter().map(|n| NAME_KINDS[usize::from(n.kind)]),
            ),
            opt_u32s("alternate_id", chunk.iter().map(|n| n.alternate).collect()),
            opt_strs("language", chunk.iter().map(|n| n.lang.as_deref())),
            mark(0),
            mark(1),
            mark(2),
            mark(3),
            opt_strs("from", chunk.iter().map(|n| n.from.as_deref())),
            opt_strs("to", chunk.iter().map(|n| n.to.as_deref())),
        ])?;
    }
    rows.insert("place_names".to_owned(), writer.finish()?);
    drop(names);

    for (table_name, path) in [("admin1", &admin1_path), ("admin2", &admin2_path)] {
        let mut codes: Vec<(String, String, String, Option<u32>)> = Vec::new();
        tsv(path, 4, |f| {
            codes.push((
                f[0].to_owned(),
                f[1].to_owned(),
                f[2].to_owned(),
                number(f[3])?,
            ));
            Ok(())
        })?;
        codes.sort_unstable();
        rows.insert(
            table_name.to_owned(),
            table::write(
                &out.join(format!("{table_name}.parquet")),
                vec![
                    strs("code", codes.iter().map(|c| c.0.as_str())),
                    strs("name", codes.iter().map(|c| c.1.as_str())),
                    strs("asciiname", codes.iter().map(|c| c.2.as_str())),
                    opt_u32s("geonameid", codes.iter().map(|c| c.3).collect()),
                ],
            )?,
        );
    }

    let mut countries: Vec<Vec<String>> = Vec::new();
    tsv(&countries_path, COUNTRY.len(), |f| {
        countries.push(f.iter().map(|v| (*v).to_owned()).collect());
        Ok(())
    })?;
    countries.sort_unstable();
    let mut columns = Vec::new();
    for (k, name) in COUNTRY.iter().enumerate() {
        let values = countries.iter().map(|c| c[k].as_str());
        columns.push(match *name {
            "area" => opt_f64s(name, values.map(number).collect::<Result<_>>()?),
            "population" => opt_i64s(name, values.map(number).collect::<Result<_>>()?),
            "geonameid" => opt_u32s(name, values.map(number).collect::<Result<_>>()?),
            _ => opt_strs(name, values.map(|v| (!v.is_empty()).then_some(v))),
        });
    }
    rows.insert(
        "countries".to_owned(),
        table::write(&out.join("countries.parquet"), columns)?,
    );

    let mut links: Vec<(u32, u32, Option<String>)> = Vec::new();
    tsv(&hierarchy_path, 3, |f| {
        links.push((required(f[0])?, required(f[1])?, opt(f[2])));
        Ok(())
    })?;
    links.sort_unstable();
    rows.insert(
        "hierarchy".to_owned(),
        table::write(
            &out.join("hierarchy.parquet"),
            vec![
                u32s("parent", links.iter().map(|l| l.0).collect()),
                u32s("child", links.iter().map(|l| l.1).collect()),
                opt_strs("type", links.iter().map(|l| l.2.as_deref())),
            ],
        )?,
    );

    let inputs = [
        &all,
        &alternates_path,
        &admin1_path,
        &admin2_path,
        &countries_path,
        &hierarchy_path,
    ]
    .iter()
    .map(|p| Input::of(p))
    .collect::<Result<_>>()?;
    write_json(
        &out.join("summary.json"),
        &GeonamesSummary {
            inputs,
            rows,
            features,
            places_by_class: by_class,
            alternates,
            alternates_of_places: kept,
            seconds: clock.elapsed().as_secs_f64(),
        },
    )
}

const MARKS: [&str; 4] = [
    "is_preferred_name",
    "is_short_name",
    "is_colloquial",
    "is_historic",
];

const COUNTRY: [&str; 19] = [
    "iso",
    "iso3",
    "iso_numeric",
    "fips",
    "country",
    "capital",
    "area",
    "population",
    "continent",
    "tld",
    "currency_code",
    "currency_name",
    "phone",
    "postal_code_format",
    "postal_code_regex",
    "languages",
    "geonameid",
    "neighbours",
    "equivalent_fips_code",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{scan, texts, values};
    use arrow_array::Array;
    use arrow_array::types::{UInt8Type, UInt32Type};

    #[test]
    fn crosswalk_values_normalise_per_scheme() {
        assert_eq!(normalise("grid", " grid.1088.1 "), "grid.1088.1");
        assert_eq!(normalise("grid", "GRID.5.A"), "grid.5.a");
        assert_eq!(normalise("grid", "100011307"), "100011307");
        assert_eq!(normalise("fundref", "501100000780"), "501100000780");
        assert_eq!(
            normalise("fundref", "10.13039/501100000780"),
            "501100000780"
        );
        assert_eq!(normalise("isni", "0000 0004 0622 684X"), "000000040622684X");
        assert_eq!(normalise("wikidata", "q27982338"), "Q27982338");
        assert_eq!(normalise("ringgold", " 5116 "), "5116");
    }

    #[test]
    fn successors_follow_splits() -> Result<()> {
        let mut g: BTreeMap<&str, (bool, Vec<&str>)> = BTreeMap::new();
        g.insert("a", (false, vec!["b"]));
        g.insert("b", (false, vec!["c", "z"]));
        g.insert("c", (true, vec![]));
        g.insert("d", (false, vec!["e"]));
        g.insert("e", (false, vec!["d"]));
        g.insert("f", (false, vec!["h", "g", "i"]));
        g.insert("g", (true, vec![]));
        g.insert("h", (true, vec!["g"]));
        g.insert("i", (false, vec!["j", "g"]));
        g.insert("j", (true, vec![]));
        assert_eq!(successors(&g, "a")?, vec![("c", 2)]);
        assert_eq!(successors(&g, "b")?, vec![("c", 1)]);
        assert_eq!(successors(&g, "d")?, vec![]);
        assert_eq!(successors(&g, "f")?, vec![("g", 1), ("h", 1), ("j", 2)]);
        assert_eq!(successors(&g, "c")?, vec![]);
        Ok(())
    }

    fn record(id: &str, status: &str, extra: &str) -> String {
        format!(
            r#"{{"locations":[{{"geonames_id":2643743,"geonames_details":{{"continent_code":"EU","continent_name":"Europe","country_code":"GB","country_name":"United Kingdom","country_subdivision_code":"ENG","country_subdivision_name":"England","lat":51.5,"lng":-0.12,"name":"London"}}}}],
            "established":1900,"id":"https://ror.org/{id}","domains":[],"links":[{{"type":"website","value":"https://x.org"}}],
            "names":[{{"value":"Org {id}","types":["ror_display","label"],"lang":"en"}},{{"value":"O{id}","types":["acronym"],"lang":null}}],
            "status":"{status}","types":["education"],
            "admin":{{"created":{{"date":"2020-01-01","schema_version":"1.0"}},"last_modified":{{"date":"2024-01-01","schema_version":"2.1"}}}},
            {extra}}}"#
        )
    }

    #[test]
    fn ror_tables_from_a_tiny_dump() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("v0");
        std::fs::create_dir_all(&dir)?;
        let ids = r#""relationships":[],"external_ids":[
            {"type":"grid","all":["grid.1088.1"],"preferred":"grid.1088.1"},
            {"type":"fundref","all":["501100000780","100000001"],"preferred":"100000001"},
            {"type":"isni","all":["0000 0004 0622 6844"],"preferred":null},
            {"type":"wikidata","all":["Q42"],"preferred":null}]"#;
        let dump = format!(
            "[{},{},{},{}]",
            record(
                "0aaaaaa01",
                "withdrawn",
                r#""relationships":[{"type":"successor","label":"B","id":"https://ror.org/0bbbbbb02"},{"type":"successor","label":"D","id":"https://ror.org/0dddddd04"}],"external_ids":[]"#
            ),
            record(
                "0bbbbbb02",
                "inactive",
                r#""relationships":[{"type":"successor","label":"C","id":"https://ror.org/0cccccc03"}],"external_ids":[]"#
            ),
            record("0cccccc03", "active", ids),
            record(
                "0dddddd04",
                "active",
                r#""relationships":[],"external_ids":[]"#
            ),
        );
        std::fs::write(dir.join("dump.json"), dump)?;
        let csv = root.path().join("ringgold.csv");
        std::fs::write(
            &csv,
            "r,ror\n5116,0cccccc03\n5116,0cccccc03\n77,0zzzzzz99\n",
        )?;
        let out = root.path().join("out");
        ror(&dir, &csv, &out)?;
        let mut counts = Vec::new();
        scan(
            &out.join("ror_orgs.parquet"),
            &["ror", "n_active_successors"],
            |b| {
                let n = values::<UInt8Type>(b, "n_active_successors")?;
                for r in 0..b.num_rows() {
                    counts.push((
                        texts(b, "ror")?.value(r).to_owned(),
                        n.is_valid(r).then(|| n.value(r)),
                    ));
                }
                Ok(())
            },
        )?;
        assert_eq!(
            counts,
            vec![
                ("0aaaaaa01".into(), Some(2)),
                ("0bbbbbb02".into(), Some(1)),
                ("0cccccc03".into(), None),
                ("0dddddd04".into(), None),
            ]
        );
        let mut chain = Vec::new();
        scan(
            &out.join("ror_successors.parquet"),
            &["ror", "active_successor", "chain"],
            |b| {
                let len = values::<UInt8Type>(b, "chain")?;
                for r in 0..b.num_rows() {
                    chain.push((
                        texts(b, "ror")?.value(r).to_owned(),
                        texts(b, "active_successor")?.value(r).to_owned(),
                        len.value(r),
                    ));
                }
                Ok(())
            },
        )?;
        assert_eq!(
            chain,
            vec![
                ("0aaaaaa01".into(), "0cccccc03".into(), 2),
                ("0aaaaaa01".into(), "0dddddd04".into(), 1),
                ("0bbbbbb02".into(), "0cccccc03".into(), 1),
            ]
        );
        let mut walk = Vec::new();
        scan(
            &out.join("ror_crosswalk.parquet"),
            &["scheme", "value", "value_norm", "ror", "source"],
            |b| {
                for r in 0..b.num_rows() {
                    walk.push(
                        ["scheme", "value", "value_norm", "ror", "source"]
                            .iter()
                            .map(|c| texts(b, c).map(|a| a.value(r).to_owned()))
                            .collect::<Result<Vec<_>>>()?
                            .join("|"),
                    );
                }
                Ok(())
            },
        )?;
        assert_eq!(
            walk,
            vec![
                "fundref|100000001|100000001|0cccccc03|ror",
                "fundref|501100000780|501100000780|0cccccc03|ror",
                "grid|grid.1088.1|grid.1088.1|0cccccc03|ror",
                "isni|0000 0004 0622 6844|0000000406226844|0cccccc03|ror",
                "ringgold|5116|5116|0cccccc03|wikidata",
                "ringgold|77|77|0zzzzzz99|wikidata",
                "wikidata|Q42|Q42|0cccccc03|ror",
            ]
        );
        let mut names = Vec::new();
        scan(
            &out.join("ror_names.parquet"),
            &["ror", "name_norm", "kind"],
            |b| {
                for r in 0..b.num_rows() {
                    names.push(format!(
                        "{}|{}|{}",
                        texts(b, "ror")?.value(r),
                        texts(b, "name_norm")?.value(r),
                        texts(b, "kind")?.value(r)
                    ));
                }
                Ok(())
            },
        )?;
        assert_eq!(
            names[..3],
            [
                "0aaaaaa01|o0aaaaaa01|acronym",
                "0aaaaaa01|org 0aaaaaa01|label",
                "0aaaaaa01|org 0aaaaaa01|ror_display"
            ]
        );
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("summary.json"))?)?;
        assert_eq!(summary["ringgold_duplicate_pairs"], 1);
        assert_eq!(summary["ringgold_pairs_with_unknown_ror"], 1);
        assert_eq!(summary["active_successor_chain"]["withdrawn"]["2"], 1);
        assert_eq!(summary["active_successor_chain"]["withdrawn"]["1"], 1);
        assert_eq!(summary["active_successor_count"]["withdrawn"]["2"], 1);
        Ok(())
    }

    #[test]
    fn geonames_tables_from_tiny_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("2026-01-01");
        std::fs::create_dir_all(&dir)?;
        let row = |id: u32, name: &str, class: &str, code: &str| {
            format!(
                "{id}\t{name}\t{name}\t\t46.07\t11.12\t{class}\t{code}\tIT\t\t17\tTN\t022205\t\t117417\t\t194\tEurope/Rome\t2024-01-01\n"
            )
        };
        std::fs::write(
            dir.join("allCountries.txt"),
            [
                row(3165243, "Trento", "P", "PPLA"),
                row(1, "Monte Bondone", "T", "MT"),
                row(3165244, "Provincia di Trento", "A", "ADM2"),
            ]
            .concat(),
        )?;
        std::fs::write(
            dir.join("alternateNamesV2.txt"),
            "9\t3165243\tde\tTrient\t1\t\t\t\t\t\n8\t3165243\tla\tTridentum\t\t\t\t1\t\t1803\n7\t1\tit\tBondone\t\t\t\t\t\t\n",
        )?;
        std::fs::write(
            dir.join("admin1CodesASCII.txt"),
            "IT.17\tTrentino-Alto Adige\tTrentino-Alto Adige\t3165244\n",
        )?;
        std::fs::write(
            dir.join("admin2Codes.txt"),
            "IT.17.TN\tTrento\tTrento\t3165243\n",
        )?;
        let mut info = "#ISO\tetc\n".to_owned();
        let fields = [
            "IT",
            "ITA",
            "380",
            "IT",
            "Italy",
            "Rome",
            "301230",
            "58941499",
            "EU",
            ".it",
            "EUR",
            "Euro",
            "39",
            "#####",
            "^(\\d{5})$",
            "it-IT,de-IT",
            "3175395",
            "CH,FR",
            "",
        ];
        info.push_str(&fields.join("\t"));
        info.push_str("\r\n");
        std::fs::write(dir.join("countryInfo.txt"), info)?;
        std::fs::write(dir.join("hierarchy.txt"), "3165244\t3165243\tADM\n")?;
        let out = root.path().join("out");
        geonames(&dir, &out)?;
        let mut ids = Vec::new();
        scan(&out.join("places.parquet"), &["geonameid"], |b| {
            ids.extend(
                values::<UInt32Type>(b, "geonameid")?
                    .values()
                    .iter()
                    .copied(),
            );
            Ok(())
        })?;
        assert_eq!(ids, [3165243, 3165244]);
        let mut names = Vec::new();
        scan(
            &out.join("place_names.parquet"),
            &["geonameid", "name_norm", "kind"],
            |b| {
                for r in 0..b.num_rows() {
                    names.push(format!(
                        "{}|{}|{}",
                        values::<UInt32Type>(b, "geonameid")?.value(r),
                        texts(b, "name_norm")?.value(r),
                        texts(b, "kind")?.value(r)
                    ));
                }
                Ok(())
            },
        )?;
        assert_eq!(
            names,
            [
                "3165243|trento|name",
                "3165243|trento|asciiname",
                "3165243|tridentum|alternate",
                "3165243|trient|alternate",
                "3165244|provincia di trento|name",
                "3165244|provincia di trento|asciiname",
            ]
        );
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("summary.json"))?)?;
        assert_eq!(summary["rows"]["countries"], 1);
        assert_eq!(summary["alternates_of_places"], 2);
        Ok(())
    }
}
