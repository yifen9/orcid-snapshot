use crate::tables::{self, ALL, COUNTS, DATE_PARTS, EXTERNAL_ID, Row, SOURCE, T, Value};
use anyhow::{Result, bail};
use roxmltree::{Document, Node, ParsingOptions};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashSet};

const NS: &str = "http://www.orcid.org/ns/";
pub const UNMAPPED_SAMPLES: usize = 4;
pub const UNPARSED_SAMPLES: usize = 16;

const ORGANIZATION_COLUMNS: [&str; 6] = [
    "org_name",
    "org_city",
    "org_region",
    "org_country",
    "disambiguated_id",
    "disambiguation_source",
];

const AFFILIATIONS: [(&str, &str, &str, usize); 7] = [
    ("education", "educations", "education-summary", 4),
    ("employment", "employments", "employment-summary", 5),
    (
        "qualification",
        "qualifications",
        "qualification-summary",
        6,
    ),
    (
        "invited-position",
        "invited-positions",
        "invited-position-summary",
        7,
    ),
    ("distinction", "distinctions", "distinction-summary", 8),
    ("membership", "memberships", "membership-summary", 9),
    ("service", "services", "service-summary", 10),
];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Sample {
    pub orcid: String,
    pub value: String,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct Samples<const K: usize> {
    pub count: u64,
    pub samples: BTreeSet<Sample>,
}

impl<const K: usize> Samples<K> {
    pub fn add(&mut self, orcid: &str, value: &str) {
        self.count += 1;
        if self.samples.len() == K
            && self
                .samples
                .last()
                .is_some_and(|l| (l.orcid.as_str(), l.value.as_str()) <= (orcid, value))
        {
            return;
        }
        self.samples.insert(Sample {
            orcid: orcid.to_owned(),
            value: value.to_owned(),
        });
        while self.samples.len() > K {
            self.samples.pop_last();
        }
    }

    pub fn merge(&mut self, other: Samples<K>) {
        self.count += other.count;
        self.samples.extend(other.samples);
        while self.samples.len() > K {
            self.samples.pop_last();
        }
    }
}

#[derive(Debug, Default)]
pub struct ParseStats {
    pub unmapped: BTreeMap<String, Samples<UNMAPPED_SAMPLES>>,
    pub unparsed: BTreeMap<String, Samples<UNPARSED_SAMPLES>>,
    pub orcid_mismatches: Samples<UNPARSED_SAMPLES>,
}

impl ParseStats {
    pub fn merge(&mut self, other: ParseStats) {
        for (key, samples) in other.unmapped {
            self.unmapped.entry(key).or_default().merge(samples);
        }
        for (key, samples) in other.unparsed {
            self.unparsed.entry(key).or_default().merge(samples);
        }
        self.orcid_mismatches.merge(other.orcid_mismatches);
    }

    pub fn unmapped_total(&self) -> u64 {
        self.unmapped.values().map(|s| s.count).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Record,
    Unavailable,
}

#[derive(Debug)]
pub struct Parsed {
    pub outcome: Outcome,
    pub rows: Vec<Vec<Row>>,
}

fn element<'a, 'i>(node: Node<'a, 'i>, ns: &str, name: &str) -> Option<Node<'a, 'i>> {
    node.children().find(|c| is(*c, ns, name))
}

fn elements<'a, 'i>(
    node: Node<'a, 'i>,
    ns: &'static str,
    name: &'static str,
) -> impl Iterator<Item = Node<'a, 'i>> {
    node.children().filter(move |c| is(*c, ns, name))
}

fn is(node: Node, ns: &str, name: &str) -> bool {
    node.is_element()
        && node.tag_name().name() == name
        && node
            .tag_name()
            .namespace()
            .and_then(|uri| uri.strip_prefix(NS))
            == Some(ns)
}

fn qualify(namespace: Option<&str>, name: &str) -> String {
    match namespace {
        Some(uri) => match uri.strip_prefix(NS) {
            Some(short) => format!("{short}:{name}"),
            None => format!("{{{uri}}}{name}"),
        },
        None => name.to_owned(),
    }
}

fn path(node: Node) -> String {
    let mut parts: Vec<String> = node
        .ancestors()
        .filter(Node::is_element)
        .map(|n| qualify(n.tag_name().namespace(), n.tag_name().name()))
        .collect();
    parts.reverse();
    parts.join("/")
}

fn raw(node: Node) -> String {
    node.children()
        .filter(Node::is_text)
        .filter_map(|c| c.text())
        .collect()
}

#[derive(Clone, Copy)]
enum Spot<'a, 'i> {
    Text(Node<'a, 'i>),
    Attribute(Node<'a, 'i>, usize),
}

fn at<'a, 'i>(parent: Option<Node<'a, 'i>>, ns: &str, name: &str) -> Option<Spot<'a, 'i>> {
    parent.and_then(|p| element(p, ns, name)).map(Spot::Text)
}

fn attribute<'a, 'i>(node: Option<Node<'a, 'i>>, name: &str) -> Option<Spot<'a, 'i>> {
    let node = node?;
    node.attributes()
        .position(|a| a.namespace().is_none() && a.name() == name)
        .map(|i| Spot::Attribute(node, i))
}

struct Builder {
    table: T,
    values: Vec<Value>,
}

impl Builder {
    fn new(table: T) -> Self {
        Self {
            table,
            values: vec![Value::Null; tables::table(table).columns.len()],
        }
    }

    fn set(&mut self, column: &str, value: Value) {
        let table = tables::table(self.table);
        let index = table
            .index(column)
            .unwrap_or_else(|| panic!("{} has no column {column}", table.name));
        self.values[index] = value;
    }
}

struct Parser<'s> {
    text: Vec<bool>,
    attributes: HashSet<(usize, usize)>,
    orcid: String,
    seq: u64,
    ordinal: u32,
    rows: Vec<Vec<Row>>,
    counts: [u64; 11],
    stats: &'s mut ParseStats,
}

impl Parser<'_> {
    fn builder(&self, table: T) -> Builder {
        let mut b = Builder::new(table);
        b.set("orcid", Value::Str(self.orcid.clone()));
        b
    }

    fn push(&mut self, b: Builder) {
        self.rows[b.table as usize].push(Row {
            seq: self.seq,
            ordinal: self.ordinal,
            values: b.values,
        });
        self.ordinal += 1;
    }

    fn read(spot: Spot) -> String {
        match spot {
            Spot::Text(node) => raw(node),
            Spot::Attribute(node, i) => node
                .attributes()
                .nth(i)
                .map(|a| a.value().to_owned())
                .unwrap_or_default(),
        }
    }

    fn mark(&mut self, spot: Spot) {
        match spot {
            Spot::Text(node) => self.text[node.id().get_usize()] = true,
            Spot::Attribute(node, i) => {
                self.attributes.insert((node.id().get_usize(), i));
            }
        }
    }

    fn string(&mut self, spot: Option<Spot>) -> Value {
        let Some(spot) = spot else {
            return Value::Null;
        };
        self.mark(spot);
        let value = Self::read(spot);
        if value.is_empty() {
            Value::Null
        } else {
            Value::Str(value)
        }
    }

    fn text(&mut self, parent: Option<Node>, ns: &str, name: &str) -> Value {
        self.string(at(parent, ns, name))
    }

    fn own(&mut self, node: Option<Node>) -> Value {
        self.string(node.map(Spot::Text))
    }

    fn attr(&mut self, node: Option<Node>, name: &str) -> Value {
        self.string(attribute(node, name))
    }

    fn unparsed(&mut self, table: T, column: &str, value: &str) {
        self.stats
            .unparsed
            .entry(format!("{}.{column}", tables::table(table).name))
            .or_default()
            .add(&self.orcid, value);
    }

    fn typed(
        &mut self,
        table: T,
        column: &str,
        spot: Option<Spot>,
        parse: impl Fn(&str) -> Option<Value>,
    ) -> Value {
        let Some(spot) = spot else {
            return Value::Null;
        };
        let value = Self::read(spot);
        if value.is_empty() {
            self.mark(spot);
            return Value::Null;
        }
        match parse(&value) {
            Some(parsed) => {
                self.mark(spot);
                parsed
            }
            None => {
                self.unparsed(table, column, &value);
                Value::Null
            }
        }
    }

    fn uint(&mut self, table: T, column: &str, spot: Option<Spot>, max: u64) -> Value {
        self.typed(table, column, spot, |s| {
            s.bytes()
                .all(|b| b.is_ascii_digit())
                .then(|| s.parse::<u64>().ok())
                .flatten()
                .filter(|n| *n <= max && n.to_string() == s)
                .map(Value::U)
        })
    }

    fn int(&mut self, table: T, column: &str, spot: Option<Spot>) -> Value {
        self.typed(table, column, spot, |s| {
            let digits = s.strip_prefix('-').unwrap_or(s);
            (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse::<i64>().ok())
                .flatten()
                .filter(|n| n.to_string() == s)
                .map(Value::I)
        })
    }

    fn boolean(&mut self, table: T, column: &str, spot: Option<Spot>) -> Value {
        self.typed(table, column, spot, |s| match s {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        })
    }

    fn source(&mut self, b: &mut Builder, node: Option<Node>) {
        let mut agents = Vec::with_capacity(4);
        for (name, offset) in [
            ("source-orcid", 6),
            ("source-client-id", 9),
            ("assertion-origin-orcid", 12),
            ("assertion-origin-client-id", 15),
        ] {
            let agent = node.and_then(|n| element(n, "common", name));
            let mut id = Value::Null;
            for (k, leaf) in ["uri", "path", "host"].into_iter().enumerate() {
                let value = self.text(agent, "common", leaf);
                if leaf == "path" {
                    id = value.clone();
                }
                b.set(SOURCE[offset + k], value);
            }
            agents.push(agent.map(|_| id));
        }
        for (offset, orcid, client) in [(0, 0, 1), (3, 2, 3)] {
            let (kind, id) = match (&agents[client], &agents[orcid]) {
                (Some(id), _) => ("client", id.clone()),
                (None, Some(id)) => ("orcid", id.clone()),
                (None, None) => continue,
            };
            b.set(SOURCE[offset], Value::Str(kind.to_owned()));
            b.set(SOURCE[offset + 1], id);
        }
        let name = self.text(node, "common", "source-name");
        b.set(SOURCE[2], name);
        let origin = self.text(node, "common", "assertion-origin-name");
        b.set(SOURCE[5], origin);
    }

    fn meta(&mut self, b: &mut Builder, node: Node) {
        let t = b.table;
        let put_code = self.uint(t, "put_code", attribute(Some(node), "put-code"), u64::MAX);
        b.set("put_code", put_code);
        let index = self.int(t, "display_index", attribute(Some(node), "display-index"));
        b.set("display_index", index);
        let visibility = self.attr(Some(node), "visibility");
        b.set("visibility", visibility);
        let path = self.attr(Some(node), "path");
        b.set("path", path);
        let created = self.text(Some(node), "common", "created-date");
        b.set("created", created);
        let modified = self.text(Some(node), "common", "last-modified-date");
        b.set("last_modified", modified);
        self.source(b, element(node, "common", "source"));
    }

    fn date(&mut self, b: &mut Builder, node: Option<Node>, prefix: &str) {
        let limits = [u64::from(u16::MAX), u64::from(u8::MAX), u64::from(u8::MAX)];
        for (part, max) in DATE_PARTS.into_iter().zip(limits) {
            let column = format!("{prefix}_{part}");
            let raw = self.text(node, "common", part);
            let value = match raw.as_str() {
                None => Value::Null,
                Some(s) => match s
                    .bytes()
                    .all(|c| c.is_ascii_digit())
                    .then(|| s.parse::<u64>().ok())
                    .flatten()
                    .filter(|n| *n <= max)
                {
                    Some(n) => Value::U(n),
                    None => {
                        self.unparsed(b.table, &column, s);
                        Value::Null
                    }
                },
            };
            b.set(&column, value);
            b.set(&format!("{column}_raw"), raw);
        }
    }

    fn organization(&mut self, node: Option<Node>) -> Vec<Value> {
        let address = node.and_then(|o| element(o, "common", "address"));
        let disambiguated = node.and_then(|o| element(o, "common", "disambiguated-organization"));
        vec![
            self.text(node, "common", "name"),
            self.text(address, "common", "city"),
            self.text(address, "common", "region"),
            self.text(address, "common", "country"),
            self.text(
                disambiguated,
                "common",
                "disambiguated-organization-identifier",
            ),
            self.text(disambiguated, "common", "disambiguation-source"),
        ]
    }

    fn flat_organization(&mut self, b: &mut Builder, node: Option<Node>) {
        let values = self.organization(node);
        for (value, column) in values.into_iter().zip(ORGANIZATION_COLUMNS) {
            b.set(column, value);
        }
    }

    fn external_id(&mut self, table: T, prefix: &str, node: Node) -> Vec<Value> {
        let normalized = element(node, "common", "external-id-normalized");
        let error = element(node, "common", "external-id-normalized-error");
        vec![
            self.text(Some(node), "common", "external-id-type"),
            self.text(Some(node), "common", "external-id-value"),
            self.own(normalized),
            self.boolean(
                table,
                &format!("{prefix}normalized_transient"),
                attribute(normalized, "transient"),
            ),
            self.text(error, "common", "error-code"),
            self.text(error, "common", "error-message"),
            self.boolean(
                table,
                &format!("{prefix}normalized_error_transient"),
                attribute(error, "transient"),
            ),
            self.text(Some(node), "common", "external-id-url"),
            self.text(Some(node), "common", "external-id-relationship"),
        ]
    }

    fn external_ids(&mut self, table: T, parent: Option<Node>) -> Value {
        match parent.and_then(|p| element(p, "common", "external-ids")) {
            None => Value::Null,
            Some(ids) => Value::List(
                elements(ids, "common", "external-id")
                    .map(|e| self.external_id(table, "external_ids.", e))
                    .collect(),
            ),
        }
    }

    fn titles(&mut self, b: &mut Builder, title: Option<Node>, subtitle: bool) {
        let main = self.text(title, "common", "title");
        b.set("title", main);
        if subtitle {
            let sub = self.text(title, "common", "subtitle");
            b.set("subtitle", sub);
        }
        let translated = title.and_then(|t| element(t, "common", "translated-title"));
        let value = self.own(translated);
        b.set("translated_title", value);
        let language = self.attr(translated, "language-code");
        b.set("translated_title_language", language);
    }

    fn container(&mut self, name: &str, node: Node) {
        let mut b = self.builder(T::Containers);
        b.set("container", Value::Str(name.to_owned()));
        let path = self.attr(Some(node), "path");
        b.set("path", path);
        let modified = self.text(Some(node), "common", "last-modified-date");
        b.set("last_modified", modified);
        self.push(b);
    }

    fn group(&mut self, section: &str, group: usize, subgroup: Option<usize>, node: Node) {
        let mut b = self.builder(T::Groups);
        b.set("section", Value::Str(section.to_owned()));
        b.set("group", Value::U(group as u64));
        b.set(
            "subgroup",
            subgroup.map_or(Value::Null, |s| Value::U(s as u64)),
        );
        let modified = self.text(Some(node), "common", "last-modified-date");
        b.set("last_modified", modified);
        let ids = self.external_ids(T::Groups, Some(node));
        b.set("external_ids", ids);
        self.push(b);
    }

    fn item(&mut self, table: T, group: usize, node: Node) -> Builder {
        let mut b = self.builder(table);
        b.set("group", Value::U(group as u64));
        self.meta(&mut b, node);
        let ids = self.external_ids(table, Some(node));
        b.set("external_ids", ids);
        b
    }

    fn work(&mut self, group: usize, node: Node) {
        let mut b = self.item(T::Works, group, node);
        self.titles(&mut b, element(node, "work", "title"), true);
        let journal = self.text(Some(node), "work", "journal-title");
        b.set("journal_title", journal);
        let kind = self.text(Some(node), "work", "type");
        b.set("type", kind);
        self.date(
            &mut b,
            element(node, "common", "publication-date"),
            "publication",
        );
        let url = self.text(Some(node), "common", "url");
        b.set("url", url);
        self.push(b);
    }

    fn funding(&mut self, group: usize, node: Node) {
        let mut b = self.item(T::Fundings, group, node);
        self.titles(&mut b, element(node, "funding", "title"), false);
        let kind = self.text(Some(node), "funding", "type");
        b.set("type", kind);
        self.date(&mut b, element(node, "common", "start-date"), "start");
        self.date(&mut b, element(node, "common", "end-date"), "end");
        self.flat_organization(&mut b, element(node, "common", "organization"));
        let url = self.text(Some(node), "common", "url");
        b.set("url", url);
        self.push(b);
    }

    fn peer_review(&mut self, group: usize, subgroup: usize, node: Node) {
        let mut b = self.item(T::PeerReviews, group, node);
        b.set("subgroup", Value::U(subgroup as u64));
        for (column, name) in [
            ("reviewer_role", "reviewer-role"),
            ("review_url", "review-url"),
            ("review_type", "review-type"),
            ("review_group_id", "review-group-id"),
        ] {
            let value = self.text(Some(node), "peer-review", name);
            b.set(column, value);
        }
        self.date(
            &mut b,
            element(node, "peer-review", "completion-date"),
            "completion",
        );
        self.flat_organization(
            &mut b,
            element(node, "peer-review", "convening-organization"),
        );
        self.push(b);
    }

    fn research_resource(&mut self, group: usize, node: Node) {
        let mut b = self.builder(T::ResearchResources);
        b.set("group", Value::U(group as u64));
        self.meta(&mut b, node);
        let proposal = element(node, "research-resource", "proposal");
        let title = proposal.and_then(|p| element(p, "research-resource", "title"));
        self.titles(&mut b, title, false);
        let hosts = match proposal.and_then(|p| element(p, "research-resource", "hosts")) {
            None => Value::Null,
            Some(hosts) => Value::List(
                elements(hosts, "common", "organization")
                    .map(|o| self.organization(Some(o)))
                    .collect(),
            ),
        };
        b.set("hosts", hosts);
        self.date(
            &mut b,
            proposal.and_then(|p| element(p, "common", "start-date")),
            "start",
        );
        self.date(
            &mut b,
            proposal.and_then(|p| element(p, "common", "end-date")),
            "end",
        );
        let url = self.text(proposal, "common", "url");
        b.set("url", url);
        let ids = self.external_ids(T::ResearchResources, proposal);
        b.set("external_ids", ids);
        self.push(b);
    }

    fn affiliation(&mut self, section: &str, group: usize, node: Node) {
        let mut b = self.item(T::Affiliations, group, node);
        b.set("section", Value::Str(section.to_owned()));
        let department = self.text(Some(node), "common", "department-name");
        b.set("department", department);
        let role = self.text(Some(node), "common", "role-title");
        b.set("role_title", role);
        self.date(&mut b, element(node, "common", "start-date"), "start");
        self.date(&mut b, element(node, "common", "end-date"), "end");
        self.flat_organization(&mut b, element(node, "common", "organization"));
        let url = self.text(Some(node), "common", "url");
        b.set("url", url);
        self.push(b);
    }

    fn list<'a, 'i>(
        &mut self,
        person: Option<Node<'a, 'i>>,
        names: [&'static str; 3],
        table: T,
        fill: impl Fn(&mut Self, &mut Builder, Node<'a, 'i>),
    ) {
        let [ns, container, item] = names;
        let Some(node) = person.and_then(|p| element(p, ns, container)) else {
            return;
        };
        self.container(container, node);
        for child in elements(node, ns, item) {
            let mut b = self.builder(table);
            self.meta(&mut b, child);
            fill(self, &mut b, child);
            self.push(b);
        }
    }

    fn history(&mut self, b: &mut Builder, history: Option<Node>) {
        let visibility = self.attr(history, "visibility");
        b.set("history_visibility", visibility);
        for (column, name) in [
            ("creation_method", "creation-method"),
            ("completion_date", "completion-date"),
            ("submission_date", "submission-date"),
            ("deactivation_date", "deactivation-date"),
        ] {
            let value = self.text(history, "history", name);
            b.set(column, value);
        }
        let modified = self.text(history, "common", "last-modified-date");
        b.set("last_modified_date", modified);
        for (column, name) in [
            ("claimed", "claimed"),
            ("verified_email", "verified-email"),
            ("verified_primary_email", "verified-primary-email"),
        ] {
            let value = self.boolean(T::Persons, column, at(history, "history", name));
            b.set(column, value);
        }
        self.source(b, history.and_then(|h| element(h, "common", "source")));
    }

    fn person(&mut self, b: &mut Builder, person: Option<Node>) {
        let path = self.attr(person, "path");
        b.set("person_path", path);
        let modified = self.text(person, "common", "last-modified-date");
        b.set("person_last_modified", modified);
        let name = person.and_then(|p| element(p, "person", "name"));
        for (column, value) in [
            ("name_visibility", self.attr(name, "visibility")),
            ("name_path", self.attr(name, "path")),
            ("name_created", self.text(name, "common", "created-date")),
            (
                "name_last_modified",
                self.text(name, "common", "last-modified-date"),
            ),
            (
                "given_names",
                self.text(name, "personal-details", "given-names"),
            ),
            (
                "family_name",
                self.text(name, "personal-details", "family-name"),
            ),
            (
                "credit_name",
                self.text(name, "personal-details", "credit-name"),
            ),
        ] {
            b.set(column, value);
        }
        let bio = person.and_then(|p| element(p, "person", "biography"));
        for (column, value) in [
            ("biography", self.text(bio, "personal-details", "content")),
            ("biography_visibility", self.attr(bio, "visibility")),
            ("biography_path", self.attr(bio, "path")),
            (
                "biography_created",
                self.text(bio, "common", "created-date"),
            ),
            (
                "biography_last_modified",
                self.text(bio, "common", "last-modified-date"),
            ),
        ] {
            b.set(column, value);
        }
        self.list(
            person,
            ["other-name", "other-names", "other-name"],
            T::OtherNames,
            |p, b, n| b.set("content", p.text(Some(n), "other-name", "content")),
        );
        self.list(
            person,
            ["keyword", "keywords", "keyword"],
            T::Keywords,
            |p, b, n| b.set("content", p.text(Some(n), "keyword", "content")),
        );
        self.list(
            person,
            ["researcher-url", "researcher-urls", "researcher-url"],
            T::Urls,
            |p, b, n| {
                b.set("url_name", p.text(Some(n), "researcher-url", "url-name"));
                b.set("url", p.text(Some(n), "researcher-url", "url"));
            },
        );
        self.list(
            person,
            ["email", "emails", "email"],
            T::Emails,
            |p, b, n| {
                b.set("email", p.text(Some(n), "email", "email"));
                b.set(
                    "verified",
                    p.boolean(T::Emails, "verified", attribute(Some(n), "verified")),
                );
                b.set(
                    "primary",
                    p.boolean(T::Emails, "primary", attribute(Some(n), "primary")),
                );
                b.set(
                    "verification_date",
                    p.text(Some(n), "common", "verification-date"),
                );
            },
        );
        self.list(
            person,
            ["address", "addresses", "address"],
            T::Addresses,
            |p, b, n| b.set("country", p.text(Some(n), "address", "country")),
        );
        self.list(
            person,
            [
                "external-identifier",
                "external-identifiers",
                "external-identifier",
            ],
            T::ExternalIds,
            |p, b, n| {
                let values = p.external_id(T::ExternalIds, "", n);
                for (value, (column, _)) in values.into_iter().zip(EXTERNAL_ID) {
                    b.set(column, value);
                }
            },
        );
    }

    fn activities(&mut self, b: &mut Builder, node: Option<Node>) {
        let path = self.attr(node, "path");
        b.set("activities_path", path);
        let modified = self.text(node, "common", "last-modified-date");
        b.set("activities_last_modified", modified);
        let Some(node) = node else {
            return;
        };
        if let Some(c) = element(node, "activities", "works") {
            self.container("works", c);
            for (g, group) in elements(c, "activities", "group").enumerate() {
                self.group("work", g, None, group);
                for s in elements(group, "work", "work-summary") {
                    self.work(g, s);
                    self.counts[0] += 1;
                }
            }
        }
        if let Some(c) = element(node, "activities", "fundings") {
            self.container("fundings", c);
            for (g, group) in elements(c, "activities", "group").enumerate() {
                self.group("funding", g, None, group);
                for s in elements(group, "funding", "funding-summary") {
                    self.funding(g, s);
                    self.counts[1] += 1;
                }
            }
        }
        if let Some(c) = element(node, "activities", "peer-reviews") {
            self.container("peer-reviews", c);
            for (g, group) in elements(c, "activities", "group").enumerate() {
                self.group("peer-review", g, None, group);
                for (k, sub) in elements(group, "activities", "peer-review-group").enumerate() {
                    self.group("peer-review", g, Some(k), sub);
                    for s in elements(sub, "peer-review", "peer-review-summary") {
                        self.peer_review(g, k, s);
                        self.counts[2] += 1;
                    }
                }
            }
        }
        if let Some(c) = element(node, "activities", "research-resources") {
            self.container("research-resources", c);
            for (g, group) in elements(c, "activities", "group").enumerate() {
                self.group("research-resource", g, None, group);
                for s in elements(group, "research-resource", "research-resource-summary") {
                    self.research_resource(g, s);
                    self.counts[3] += 1;
                }
            }
        }
        for (section, container, summary, count) in AFFILIATIONS {
            let Some(c) = element(node, "activities", container) else {
                continue;
            };
            self.container(container, c);
            for (g, group) in elements(c, "activities", "affiliation-group").enumerate() {
                self.group(section, g, None, group);
                for s in elements(group, section, summary) {
                    self.affiliation(section, g, s);
                    self.counts[count] += 1;
                }
            }
        }
    }

    fn record(&mut self, root: Node) {
        let mut b = self.builder(T::Persons);
        let path = self.attr(Some(root), "path");
        b.set("path", path);
        let id = element(root, "common", "orcid-identifier");
        let uri = self.text(id, "common", "uri");
        b.set("orcid_uri", uri);
        let host = self.text(id, "common", "host");
        b.set("orcid_host", host);
        let locale = self.text(
            element(root, "preferences", "preferences"),
            "preferences",
            "locale",
        );
        b.set("locale", locale);
        self.history(&mut b, element(root, "history", "history"));
        self.person(&mut b, element(root, "person", "person"));
        self.activities(&mut b, element(root, "activities", "activities-summary"));
        for (column, count) in COUNTS.iter().zip(self.counts) {
            b.set(column, Value::U(count));
        }
        self.push(b);
    }

    fn unavailable(&mut self, root: Node) {
        let mut b = self.builder(T::Unavailable);
        let t = T::Unavailable;
        let code = self.uint(
            t,
            "response_code",
            at(Some(root), "error", "response-code"),
            u64::from(u16::MAX),
        );
        b.set("response_code", code);
        let developer = self.text(Some(root), "error", "developer-message");
        b.set("developer_message", developer);
        let user = self.text(Some(root), "error", "user-message");
        b.set("user_message", user);
        let error = self.uint(
            t,
            "error_code",
            at(Some(root), "error", "error-code"),
            u64::from(u32::MAX),
        );
        b.set("error_code", error);
        let info = self.text(Some(root), "error", "more-info");
        b.set("more_info", info);
        self.push(b);
    }

    fn audit(&mut self, root: Node) {
        for node in root.descendants().filter(Node::is_element) {
            let id = node.id().get_usize();
            if !self.text[id] {
                let value = raw(node);
                if value.chars().any(|c| !c.is_whitespace()) {
                    self.stats
                        .unmapped
                        .entry(path(node))
                        .or_default()
                        .add(&self.orcid, &value);
                }
            }
            for (i, a) in node.attributes().enumerate() {
                if !self.attributes.contains(&(id, i)) {
                    let key = format!("{}/@{}", path(node), qualify(a.namespace(), a.name()));
                    self.stats
                        .unmapped
                        .entry(key)
                        .or_default()
                        .add(&self.orcid, a.value());
                }
            }
        }
    }
}

pub fn parse(stem: &str, bytes: &[u8], seq: u64, stats: &mut ParseStats) -> Result<Parsed> {
    let text = std::str::from_utf8(bytes)?;
    let doc = Document::parse_with_options(
        text,
        ParsingOptions {
            allow_dtd: false,
            ..ParsingOptions::default()
        },
    )?;
    let root = doc.root_element();
    let stem = stem.to_ascii_uppercase();
    let outcome = if is(root, "record", "record") {
        Outcome::Record
    } else if is(root, "error", "error") {
        Outcome::Unavailable
    } else {
        bail!(
            "unexpected root element {}",
            qualify(root.tag_name().namespace(), root.tag_name().name())
        );
    };
    let nodes = doc.descendants().count() + 1;
    let mut parser = Parser {
        text: vec![false; nodes],
        attributes: HashSet::new(),
        orcid: stem.clone(),
        seq,
        ordinal: 0,
        rows: ALL.iter().map(|_| Vec::new()).collect(),
        counts: [0; 11],
        stats,
    };
    match outcome {
        Outcome::Record => {
            let id = element(root, "common", "orcid-identifier")
                .and_then(|i| element(i, "common", "path"));
            match id.map(|n| (n, raw(n))).filter(|(_, p)| !p.is_empty()) {
                Some((node, path)) => {
                    let upper = path.to_ascii_uppercase();
                    if upper == path {
                        parser.mark(Spot::Text(node));
                    }
                    if upper != stem {
                        parser.stats.orcid_mismatches.add(&stem, &path);
                    }
                    parser.orcid = upper;
                }
                None => parser
                    .stats
                    .orcid_mismatches
                    .add(&stem, "missing orcid-identifier"),
            }
            parser.record(root);
        }
        Outcome::Unavailable => parser.unavailable(root),
    }
    parser.audit(root);
    Ok(Parsed {
        outcome,
        rows: parser.rows,
    })
}
