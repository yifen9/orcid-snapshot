use crate::io::zstd;
use anyhow::{Result, bail};
use arrow_array::types::{Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type};
use arrow_array::{
    ArrayRef, ArrowPrimitiveType, BooleanArray, ListArray, PrimitiveArray, RecordBatch,
    StringArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use parquet::arrow::ArrowWriter;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Utf8,
    U8,
    U16,
    U32,
    U64,
    I64,
    Bool,
    List(&'static [(&'static str, Kind)]),
}

#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Value {
    #[default]
    Null,
    Str(String),
    U(u64),
    I(i64),
    Bool(bool),
    List(Vec<Vec<Value>>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum T {
    Persons,
    OtherNames,
    Keywords,
    Urls,
    Emails,
    Addresses,
    ExternalIds,
    Affiliations,
    Works,
    Fundings,
    PeerReviews,
    ResearchResources,
    Groups,
    Containers,
    Unavailable,
}

pub const ALL: [T; 15] = [
    T::Persons,
    T::OtherNames,
    T::Keywords,
    T::Urls,
    T::Emails,
    T::Addresses,
    T::ExternalIds,
    T::Affiliations,
    T::Works,
    T::Fundings,
    T::PeerReviews,
    T::ResearchResources,
    T::Groups,
    T::Containers,
    T::Unavailable,
];

pub const EXTERNAL_ID: &[(&str, Kind)] = &[
    ("type", Kind::Utf8),
    ("value", Kind::Utf8),
    ("normalized", Kind::Utf8),
    ("normalized_transient", Kind::Bool),
    ("normalized_error_code", Kind::Utf8),
    ("normalized_error_message", Kind::Utf8),
    ("normalized_error_transient", Kind::Bool),
    ("url", Kind::Utf8),
    ("relationship", Kind::Utf8),
];

pub const ORGANIZATION: &[(&str, Kind)] = &[
    ("name", Kind::Utf8),
    ("city", Kind::Utf8),
    ("region", Kind::Utf8),
    ("country", Kind::Utf8),
    ("disambiguated_id", Kind::Utf8),
    ("disambiguation_source", Kind::Utf8),
];

pub const SOURCE: [&str; 14] = [
    "source_orcid_uri",
    "source_orcid",
    "source_orcid_host",
    "source_client_uri",
    "source_client_id",
    "source_client_host",
    "source_name",
    "assertion_origin_orcid_uri",
    "assertion_origin_orcid",
    "assertion_origin_orcid_host",
    "assertion_origin_client_uri",
    "assertion_origin_client_id",
    "assertion_origin_client_host",
    "assertion_origin_name",
];

pub const HISTORY_SOURCE: [&str; 14] = [
    "history_source_orcid_uri",
    "history_source_orcid",
    "history_source_orcid_host",
    "history_source_client_uri",
    "history_source_client_id",
    "history_source_client_host",
    "history_source_name",
    "history_assertion_origin_orcid_uri",
    "history_assertion_origin_orcid",
    "history_assertion_origin_orcid_host",
    "history_assertion_origin_client_uri",
    "history_assertion_origin_client_id",
    "history_assertion_origin_client_host",
    "history_assertion_origin_name",
];

pub const COUNTS: [&str; 11] = [
    "n_works",
    "n_fundings",
    "n_peer_reviews",
    "n_research_resources",
    "n_educations",
    "n_employments",
    "n_qualifications",
    "n_invited_positions",
    "n_distinctions",
    "n_memberships",
    "n_services",
];

const PRECISIONS: [&str; 4] = ["none", "year", "year-month", "full"];

pub struct Column {
    pub name: &'static str,
    pub kind: Kind,
    pub required: bool,
}

pub struct Table {
    pub name: &'static str,
    pub columns: Vec<Column>,
    pub keys: Vec<usize>,
    pub dates: Vec<&'static str>,
    pub section: Option<&'static str>,
    pub organizations: Option<&'static str>,
}

impl Table {
    pub fn index(&self, column: &str) -> Option<usize> {
        self.columns.iter().position(|c| c.name == column)
    }
}

struct Spec {
    name: &'static str,
    columns: Vec<Column>,
    keys: &'static [&'static str],
    dates: Vec<&'static str>,
    section: Option<&'static str>,
    organizations: Option<&'static str>,
}

impl Spec {
    fn new(name: &'static str, keys: &'static [&'static str]) -> Self {
        Self {
            name,
            columns: Vec::new(),
            keys,
            dates: Vec::new(),
            section: None,
            organizations: None,
        }
    }

    fn add(mut self, name: &'static str, kind: Kind) -> Self {
        self.columns.push(Column {
            name,
            kind,
            required: false,
        });
        self
    }

    fn required(mut self, name: &'static str, kind: Kind) -> Self {
        self.columns.push(Column {
            name,
            kind,
            required: true,
        });
        self
    }

    fn text(self, names: &[&'static str]) -> Self {
        names.iter().fold(self, |s, n| s.add(n, Kind::Utf8))
    }

    fn meta(self) -> Self {
        self.add("put_code", Kind::U64)
            .add("display_index", Kind::I64)
            .text(&["visibility", "path", "created", "last_modified"])
            .text(&SOURCE)
    }

    fn date(mut self, prefix: &'static str, names: [&'static str; 3]) -> Self {
        self.dates.push(prefix);
        self.add(names[0], Kind::U16)
            .add(names[1], Kind::U8)
            .add(names[2], Kind::U8)
    }

    fn organization(self) -> Self {
        self.text(&[
            "org_name",
            "org_city",
            "org_region",
            "org_country",
            "disambiguated_id",
            "disambiguation_source",
        ])
    }

    fn section(mut self, section: &'static str) -> Self {
        self.section = Some(section);
        self
    }

    fn organizations(mut self, column: &'static str) -> Self {
        self.organizations = Some(column);
        self
    }

    fn external_ids(self) -> Self {
        self.add("external_ids", Kind::List(EXTERNAL_ID))
    }

    fn build(self) -> Table {
        let keys = self
            .keys
            .iter()
            .map(|k| {
                self.columns
                    .iter()
                    .position(|c| c.name == *k)
                    .unwrap_or_else(|| panic!("{}: no key column {k}", self.name))
            })
            .collect();
        Table {
            name: self.name,
            columns: self.columns,
            keys,
            dates: self.dates,
            section: self.section,
            organizations: self.organizations,
        }
    }
}

const PERSON_KEYS: &[&str] = &["orcid", "put_code"];
const ITEM_KEYS: &[&str] = &["orcid", "group", "put_code"];

fn person_item(name: &'static str) -> Spec {
    Spec::new(name, PERSON_KEYS)
        .required("orcid", Kind::Utf8)
        .meta()
}

fn activity(name: &'static str, section: &'static str) -> Spec {
    Spec::new(name, ITEM_KEYS)
        .required("orcid", Kind::Utf8)
        .required("group", Kind::U32)
        .meta()
        .section(section)
}

fn build() -> Vec<Table> {
    let persons = COUNTS.iter().fold(
        Spec::new("persons", &["orcid"])
            .required("orcid", Kind::Utf8)
            .text(&[
                "path",
                "orcid_uri",
                "orcid_host",
                "locale",
                "person_path",
                "person_last_modified",
                "name_visibility",
                "name_path",
                "name_created",
                "name_last_modified",
                "given_names",
                "family_name",
                "credit_name",
                "biography",
                "biography_visibility",
                "biography_path",
                "biography_created",
                "biography_last_modified",
                "history_visibility",
                "creation_method",
                "completion_date",
                "submission_date",
                "last_modified_date",
            ])
            .add("claimed", Kind::Bool)
            .text(&HISTORY_SOURCE)
            .add("deactivation_date", Kind::Utf8)
            .add("verified_email", Kind::Bool)
            .add("verified_primary_email", Kind::Bool)
            .text(&["activities_path", "activities_last_modified"]),
        |s, n| s.required(n, Kind::U32),
    );
    let external_ids = EXTERNAL_ID
        .iter()
        .fold(person_item("person_external_ids"), |s, (n, k)| s.add(n, *k));
    vec![
        persons.build(),
        person_item("person_other_names")
            .add("content", Kind::Utf8)
            .build(),
        person_item("person_keywords")
            .add("content", Kind::Utf8)
            .build(),
        person_item("person_urls")
            .text(&["url_name", "url"])
            .build(),
        person_item("person_emails")
            .add("email", Kind::Utf8)
            .add("verified", Kind::Bool)
            .add("primary", Kind::Bool)
            .add("verification_date", Kind::Utf8)
            .build(),
        person_item("person_addresses")
            .add("country", Kind::Utf8)
            .build(),
        external_ids.build(),
        Spec::new("affiliations", &["orcid", "section", "group", "put_code"])
            .required("orcid", Kind::Utf8)
            .required("section", Kind::Utf8)
            .required("group", Kind::U32)
            .meta()
            .text(&["department", "role_title"])
            .date("start", ["start_year", "start_month", "start_day"])
            .date("end", ["end_year", "end_month", "end_day"])
            .organization()
            .add("url", Kind::Utf8)
            .external_ids()
            .organizations("org")
            .build(),
        activity("works", "work")
            .text(&[
                "title",
                "subtitle",
                "translated_title",
                "translated_title_language",
                "journal_title",
                "type",
            ])
            .date(
                "publication",
                ["publication_year", "publication_month", "publication_day"],
            )
            .add("url", Kind::Utf8)
            .external_ids()
            .build(),
        activity("fundings", "funding")
            .text(&[
                "title",
                "translated_title",
                "translated_title_language",
                "type",
            ])
            .date("start", ["start_year", "start_month", "start_day"])
            .date("end", ["end_year", "end_month", "end_day"])
            .organization()
            .add("url", Kind::Utf8)
            .external_ids()
            .organizations("org")
            .build(),
        Spec::new("peer_reviews", &["orcid", "group", "subgroup", "put_code"])
            .required("orcid", Kind::Utf8)
            .required("group", Kind::U32)
            .required("subgroup", Kind::U32)
            .meta()
            .section("peer-review")
            .text(&["reviewer_role", "review_url", "review_type"])
            .date(
                "completion",
                ["completion_year", "completion_month", "completion_day"],
            )
            .add("review_group_id", Kind::Utf8)
            .organization()
            .external_ids()
            .organizations("org")
            .build(),
        activity("research_resources", "research-resource")
            .text(&["title", "translated_title", "translated_title_language"])
            .add("hosts", Kind::List(ORGANIZATION))
            .date("start", ["start_year", "start_month", "start_day"])
            .date("end", ["end_year", "end_month", "end_day"])
            .add("url", Kind::Utf8)
            .external_ids()
            .organizations("hosts")
            .build(),
        Spec::new("groups", &["orcid", "section", "group", "subgroup"])
            .required("orcid", Kind::Utf8)
            .required("section", Kind::Utf8)
            .required("group", Kind::U32)
            .add("subgroup", Kind::U32)
            .add("last_modified", Kind::Utf8)
            .external_ids()
            .build(),
        Spec::new("containers", &["orcid", "container"])
            .required("orcid", Kind::Utf8)
            .required("container", Kind::Utf8)
            .text(&["path", "last_modified"])
            .build(),
        Spec::new("unavailable", &["orcid"])
            .required("orcid", Kind::Utf8)
            .add("response_code", Kind::U16)
            .text(&["developer_message", "user_message"])
            .add("error_code", Kind::U32)
            .add("more_info", Kind::Utf8)
            .build(),
    ]
}

pub static TABLES: LazyLock<Vec<Table>> = LazyLock::new(build);

pub fn table(t: T) -> &'static Table {
    &TABLES[t as usize]
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub seq: u64,
    pub ordinal: u32,
    pub values: Vec<Value>,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct RowStats {
    pub rows: BTreeMap<String, u64>,
    pub affiliation_sections: BTreeMap<String, u64>,
    pub disambiguation_sources: BTreeMap<String, BTreeMap<String, u64>>,
    pub date_precision: BTreeMap<String, BTreeMap<String, u64>>,
    pub max_utf8_length: BTreeMap<String, u64>,
}

fn add(into: &mut BTreeMap<String, u64>, from: BTreeMap<String, u64>) {
    for (key, count) in from {
        *into.entry(key).or_default() += count;
    }
}

impl RowStats {
    pub fn merge(&mut self, other: RowStats) {
        add(&mut self.rows, other.rows);
        add(&mut self.affiliation_sections, other.affiliation_sections);
        for (key, counts) in other.disambiguation_sources {
            add(self.disambiguation_sources.entry(key).or_default(), counts);
        }
        for (key, counts) in other.date_precision {
            add(self.date_precision.entry(key).or_default(), counts);
        }
        for (key, length) in other.max_utf8_length {
            let entry = self.max_utf8_length.entry(key).or_default();
            *entry = (*entry).max(length);
        }
    }

    pub fn ensure(&mut self) {
        for t in &*TABLES {
            self.rows.entry(t.name.to_owned()).or_default();
        }
    }

    fn length(&mut self, key: String, longest: u64) {
        let entry = self.max_utf8_length.entry(key).or_default();
        *entry = (*entry).max(longest);
    }

    fn observe(&mut self, table: &Table, rows: &[Row]) {
        *self.rows.entry(table.name.to_owned()).or_default() += rows.len() as u64;
        let section = table.index("section");
        let label = |row: &Row| -> String {
            section
                .and_then(|i| row.values[i].as_str())
                .or(table.section)
                .unwrap_or(table.name)
                .to_owned()
        };
        if table.name == "affiliations" {
            for row in rows {
                *self.affiliation_sections.entry(label(row)).or_default() += 1;
            }
        }
        for prefix in &table.dates {
            let parts = ["year", "month", "day"]
                .map(|p| table.index(&format!("{prefix}_{p}")).unwrap_or(0));
            for row in rows {
                let present = parts.map(|i| row.values[i] != Value::Null);
                let precision = match present {
                    [false, false, false] => "none",
                    [true, false, false] => "year",
                    [true, true, false] => "year-month",
                    [true, true, true] => "full",
                    _ => "other",
                };
                let counts = self
                    .date_precision
                    .entry(format!("{}.{prefix}", label(row)))
                    .or_insert_with(|| PRECISIONS.iter().map(|p| ((*p).to_owned(), 0)).collect());
                *counts.entry(precision.to_owned()).or_default() += 1;
            }
        }
        if let Some(column) = table.organizations {
            let counts = self
                .disambiguation_sources
                .entry(table.name.to_owned())
                .or_default();
            let mut count = |source: Option<&str>| {
                *counts
                    .entry(source.unwrap_or("null").to_owned())
                    .or_default() += 1;
            };
            if let Some(i) = table.index("disambiguation_source") {
                for row in rows {
                    count(row.values[i].as_str());
                }
            } else if let Some(i) = table.index(column) {
                let source = ORGANIZATION.len() - 1;
                for row in rows {
                    if let Value::List(items) = &row.values[i] {
                        for item in items {
                            count(item[source].as_str());
                        }
                    }
                }
            }
        }
    }
}

fn compare(keys: &[usize], a: &Row, b: &Row) -> Ordering {
    for &k in keys {
        match a.values[k].cmp(&b.values[k]) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    (a.seq, a.ordinal).cmp(&(b.seq, b.ordinal))
}

fn primitive<P: ArrowPrimitiveType>(
    values: &[&Value],
    convert: impl Fn(&Value) -> Option<P::Native>,
) -> ArrayRef {
    Arc::new(PrimitiveArray::<P>::from_iter(
        values.iter().map(|v| convert(v)),
    ))
}

fn unsigned<N: TryFrom<u64>>(value: &Value) -> Option<N> {
    match value {
        Value::U(n) => N::try_from(*n).ok(),
        _ => None,
    }
}

fn data_type(kind: Kind) -> DataType {
    match kind {
        Kind::Utf8 => DataType::Utf8,
        Kind::U8 => DataType::UInt8,
        Kind::U16 => DataType::UInt16,
        Kind::U32 => DataType::UInt32,
        Kind::U64 => DataType::UInt64,
        Kind::I64 => DataType::Int64,
        Kind::Bool => DataType::Boolean,
        Kind::List(fields) => DataType::List(Arc::new(Field::new_list_field(
            DataType::Struct(struct_fields(fields)),
            false,
        ))),
    }
}

fn struct_fields(fields: &[(&str, Kind)]) -> Fields {
    fields
        .iter()
        .map(|(n, k)| Field::new(*n, data_type(*k), true))
        .collect()
}

fn matches(kind: Kind, value: &Value) -> bool {
    matches!(
        (kind, value),
        (_, Value::Null)
            | (Kind::Utf8, Value::Str(_))
            | (Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64, Value::U(_))
            | (Kind::I64, Value::I(_))
            | (Kind::Bool, Value::Bool(_))
            | (Kind::List(_), Value::List(_))
    )
}

fn array(kind: Kind, name: &str, values: &[&Value], stats: &mut RowStats) -> Result<ArrayRef> {
    if let Some(bad) = values.iter().find(|v| !matches(kind, v)) {
        bail!("column {name} of kind {kind:?} got {bad:?}");
    }
    Ok(match kind {
        Kind::Utf8 => {
            let longest = values
                .iter()
                .map(|v| v.as_str().map_or(0, str::len))
                .max()
                .unwrap_or(0);
            stats.length(name.to_owned(), longest as u64);
            Arc::new(StringArray::from_iter(values.iter().map(|v| v.as_str())))
        }
        Kind::U8 => primitive::<UInt8Type>(values, unsigned),
        Kind::U16 => primitive::<UInt16Type>(values, unsigned),
        Kind::U32 => primitive::<UInt32Type>(values, unsigned),
        Kind::U64 => primitive::<UInt64Type>(values, unsigned),
        Kind::I64 => primitive::<Int64Type>(values, |v| match v {
            Value::I(n) => Some(*n),
            _ => None,
        }),
        Kind::Bool => Arc::new(BooleanArray::from_iter(values.iter().map(|v| match v {
            Value::Bool(b) => Some(*b),
            _ => None,
        }))),
        Kind::List(fields) => {
            let mut lengths = Vec::with_capacity(values.len());
            let mut valid = Vec::with_capacity(values.len());
            let mut items: Vec<&Vec<Value>> = Vec::new();
            for v in values {
                match v {
                    Value::List(list) => {
                        lengths.push(list.len());
                        valid.push(true);
                        items.extend(list.iter());
                    }
                    _ => {
                        lengths.push(0);
                        valid.push(false);
                    }
                }
            }
            if let Some(bad) = items.iter().find(|i| i.len() != fields.len()) {
                bail!("column {name} struct has {} fields: {bad:?}", bad.len());
            }
            let children = fields
                .iter()
                .enumerate()
                .map(|(j, (field, k))| {
                    let column: Vec<&Value> = items.iter().map(|i| &i[j]).collect();
                    array(*k, &format!("{name}.{field}"), &column, stats)
                })
                .collect::<Result<Vec<_>>>()?;
            let structs = StructArray::try_new(struct_fields(fields), children, None)?;
            let item = Arc::new(Field::new_list_field(
                DataType::Struct(struct_fields(fields)),
                false,
            ));
            let nulls = arrow_buffer::NullBuffer::from(valid);
            Arc::new(ListArray::try_new(
                item,
                OffsetBuffer::from_lengths(lengths),
                Arc::new(structs),
                (nulls.null_count() > 0).then_some(nulls),
            )?)
        }
    })
}

pub fn batch(t: T, rows: &mut [Row], stats: &mut RowStats) -> Result<RecordBatch> {
    let table = table(t);
    rows.sort_by(|a, b| compare(&table.keys, a, b));
    stats.observe(table, rows);
    let mut fields = Vec::with_capacity(table.columns.len());
    let mut arrays = Vec::with_capacity(table.columns.len());
    for (i, column) in table.columns.iter().enumerate() {
        let values: Vec<&Value> = rows.iter().map(|r| &r.values[i]).collect();
        if column.required && values.iter().any(|v| **v == Value::Null) {
            bail!("{}.{} has a null", table.name, column.name);
        }
        let key = format!("{}.{}", table.name, column.name);
        arrays.push(array(column.kind, &key, &values, stats)?);
        fields.push(Field::new(
            column.name,
            data_type(column.kind),
            !column.required,
        ));
    }
    Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?)
}

pub fn errors(rows: &mut [(String, String)], stats: &mut RowStats) -> Result<RecordBatch> {
    rows.sort();
    *stats.rows.entry("errors".to_owned()).or_default() += rows.len() as u64;
    let member: Vec<Value> = rows.iter().map(|r| Value::Str(r.0.clone())).collect();
    let error: Vec<Value> = rows.iter().map(|r| Value::Str(r.1.clone())).collect();
    let member = array(
        Kind::Utf8,
        "errors.member",
        &member.iter().collect::<Vec<_>>(),
        stats,
    )?;
    let error = array(
        Kind::Utf8,
        "errors.error",
        &error.iter().collect::<Vec<_>>(),
        stats,
    )?;
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("member", DataType::Utf8, false),
            Field::new("error", DataType::Utf8, false),
        ])),
        vec![member, error],
    )?)
}

pub fn encode(batch: &RecordBatch) -> Result<Vec<u8>> {
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(zstd()))?;
    writer.write(batch)?;
    Ok(writer.into_inner()?)
}
