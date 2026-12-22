use super::write::{Spec, spec};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Part {
    Lit(&'static str),
    Col(String),
}

#[derive(Debug, Clone)]
pub enum Rule {
    Cat(Option<String>, Vec<Part>),
    Coalesce(String, String),
    Pad(String, usize),
}

#[derive(Debug, Clone)]
pub enum Tr {
    Orcid,
    Keep(String),
    Ts(String, Option<String>),
    Derived(String, Rule),
    SrcOid(String),
    Private(String),
    Ids,
    TitleId,
    JournalId,
    IdsId,
    UrlK,
    DevMsg,
    Containers,
    GroupLm,
    GroupIds,
}

pub struct Table {
    pub name: &'static str,
    pub trs: Vec<Tr>,
    pub dropped: Vec<&'static str>,
    codes: HashMap<String, String>,
}

pub const CONTAINERS: [&str; 17] = [
    "addresses",
    "distinctions",
    "educations",
    "emails",
    "employments",
    "external-identifiers",
    "fundings",
    "invited-positions",
    "keywords",
    "memberships",
    "other-names",
    "peer-reviews",
    "qualifications",
    "research-resources",
    "researcher-urls",
    "services",
    "works",
];

pub const STORED: [(&str, &str); 3] = [
    ("emails", "lm_emails"),
    ("other-names", "lm_other_names"),
    ("researcher-urls", "lm_researcher_urls"),
];

pub fn container_path(orcid: &str, container: &str) -> String {
    let seg = match container {
        "addresses" => "address",
        "emails" => "email",
        c => c,
    };
    format!("/{orcid}/{seg}")
}

pub fn member_container(table: &str, section: Option<&str>) -> Option<&'static str> {
    Some(match (table, section) {
        ("person_addresses", _) => "addresses",
        ("person_external_ids", _) => "external-identifiers",
        ("person_keywords", _) => "keywords",
        ("fundings", _) => "fundings",
        ("peer_reviews", _) => "peer-reviews",
        ("research_resources", _) => "research-resources",
        ("works", _) => "works",
        ("affiliations", Some("distinction")) => "distinctions",
        ("affiliations", Some("education")) => "educations",
        ("affiliations", Some("employment")) => "employments",
        ("affiliations", Some("invited-position")) => "invited-positions",
        ("affiliations", Some("membership")) => "memberships",
        ("affiliations", Some("qualification")) => "qualifications",
        ("affiliations", Some("service")) => "services",
        _ => return None,
    })
}

pub const MEMBER_TABLES: [&str; 9] = [
    "works",
    "affiliations",
    "fundings",
    "peer_reviews",
    "research_resources",
    "person_addresses",
    "person_external_ids",
    "person_keywords",
    "groups",
];

pub fn group_section(table: &str) -> Option<&'static str> {
    Some(match table {
        "works" => "work",
        "fundings" => "funding",
        "research_resources" => "research-resource",
        "peer_reviews" => "peer-review",
        _ => return None,
    })
}

fn c(s: &str) -> Part {
    Part::Col(s.to_owned())
}

fn s(x: &str) -> String {
    x.to_owned()
}

fn source(p: &str) -> Vec<Tr> {
    let col = |k: &str| format!("{p}_{k}");
    vec![
        Tr::Keep(col("kind")),
        Tr::Private(s(p)),
        Tr::SrcOid(s(p)),
        Tr::Keep(col("client_id")),
        Tr::Derived(
            col("orcid_host"),
            Rule::Cat(Some(col("orcid")), vec![Part::Lit("orcid.org")]),
        ),
        Tr::Derived(
            col("client_host"),
            Rule::Cat(Some(col("client_id")), vec![Part::Lit("orcid.org")]),
        ),
        Tr::Derived(
            col("orcid_uri"),
            Rule::Cat(
                None,
                vec![
                    Part::Lit("https://"),
                    c(&col("orcid_host")),
                    Part::Lit("/"),
                    c(&col("orcid")),
                ],
            ),
        ),
        Tr::Derived(
            col("client_uri"),
            Rule::Cat(
                None,
                vec![
                    Part::Lit("https://"),
                    c(&col("client_host")),
                    Part::Lit("/client/"),
                    c(&col("client_id")),
                ],
            ),
        ),
        Tr::Derived(col("id"), Rule::Coalesce(col("orcid"), col("client_id"))),
    ]
}

fn sources() -> Vec<Tr> {
    let mut v = source("source");
    v.extend(source("assertion_origin"));
    v
}

fn date(prefix: &str) -> Vec<Tr> {
    let mut v: Vec<Tr> = ["year", "month", "day"]
        .iter()
        .map(|p| Tr::Keep(format!("{prefix}_{p}")))
        .collect();
    for (p, w) in [("year", 4), ("month", 2), ("day", 2)] {
        v.push(Tr::Derived(
            format!("{prefix}_{p}_raw"),
            Rule::Pad(format!("{prefix}_{p}"), w),
        ));
    }
    v
}

fn item(keys: &[&str], seg: Part) -> Vec<Tr> {
    let mut v = vec![Tr::Orcid];
    v.extend(keys.iter().map(|k| Tr::Keep(s(k))));
    v.extend([
        Tr::Keep(s("put_code")),
        Tr::Keep(s("display_index")),
        Tr::Keep(s("visibility")),
        Tr::Derived(
            s("path"),
            Rule::Cat(
                None,
                vec![
                    Part::Lit("/"),
                    c("orcid"),
                    Part::Lit("/"),
                    seg,
                    Part::Lit("/"),
                    c("put_code"),
                ],
            ),
        ),
        Tr::Ts(s("created"), None),
        Tr::Ts(s("last_modified"), Some(s("created"))),
    ]);
    v.extend(sources());
    v
}

fn keeps(names: &[&str]) -> Vec<Tr> {
    names.iter().map(|n| Tr::Keep(s(n))).collect()
}

const ORG: [&str; 6] = [
    "org_name",
    "org_city",
    "org_region",
    "org_country",
    "disambiguated_id",
    "disambiguation_source",
];

fn codes(list: &str) -> HashMap<String, String> {
    list.split_whitespace()
        .filter_map(|e| e.split_once(':'))
        .map(|(a, b)| (a.to_owned(), b.to_owned()))
        .collect()
}

const COMMON: &str = "created_x:P19 last_modified_x:P19 last_modified_d:P22 xn:P19 source_orcid_x:P19 assertion_origin_orcid_x:P19";

fn table(name: &'static str, trs: Vec<Tr>, list: &str) -> Table {
    let mut codes = codes(COMMON);
    codes.extend(self::codes(list));
    Table {
        name,
        trs,
        dropped: Vec::new(),
        codes,
    }
}

pub fn tables() -> Vec<Table> {
    let lit = Part::Lit;
    let mut works = item(&["group"], lit("work"));
    works.extend([
        Tr::TitleId,
        Tr::Keep(s("subtitle")),
        Tr::Keep(s("translated_title")),
        Tr::Keep(s("translated_title_language")),
        Tr::JournalId,
        Tr::Keep(s("type")),
    ]);
    works.extend(date("publication"));
    works.extend([Tr::IdsId, Tr::UrlK]);

    let mut affiliations = item(&["section", "group"], c("section"));
    affiliations.extend(keeps(&["department", "role_title"]));
    affiliations.extend(date("start"));
    affiliations.extend(date("end"));
    affiliations.extend(keeps(&ORG));
    affiliations.extend([Tr::Keep(s("url")), Tr::Ids]);

    let mut fundings = item(&["group"], lit("funding"));
    fundings.extend(keeps(&[
        "title",
        "translated_title",
        "translated_title_language",
        "type",
    ]));
    fundings.extend(date("start"));
    fundings.extend(date("end"));
    fundings.extend(keeps(&ORG));
    fundings.extend([Tr::Keep(s("url")), Tr::Ids]);

    let mut peer = item(&["group", "subgroup"], lit("peer-review"));
    peer.extend(keeps(&["reviewer_role", "review_url", "review_type"]));
    peer.extend(date("completion"));
    peer.push(Tr::Keep(s("review_group_id")));
    peer.extend(keeps(&ORG));
    peer.push(Tr::Ids);

    let mut resources = item(&["group"], lit("research-resource"));
    resources.extend(keeps(&[
        "title",
        "translated_title",
        "translated_title_language",
        "hosts",
    ]));
    resources.extend(date("start"));
    resources.extend(date("end"));
    resources.extend([Tr::Keep(s("url")), Tr::Ids]);

    let mut addresses = item(&[], lit("address"));
    addresses.push(Tr::Keep(s("country")));
    let mut external = item(&[], lit("external-identifiers"));
    external.extend(keeps(&[
        "type",
        "value",
        "normalized",
        "normalized_transient",
        "normalized_error_code",
        "normalized_error_message",
        "normalized_error_transient",
        "url",
        "relationship",
    ]));
    let mut keywords = item(&[], lit("keywords"));
    keywords.push(Tr::Keep(s("content")));

    let mut persons = vec![
        Tr::Orcid,
        Tr::Keep(s("locale")),
        Tr::Ts(s("submission_date"), None),
        Tr::Ts(s("last_modified_date"), Some(s("submission_date"))),
        Tr::Ts(s("person_last_modified"), Some(s("last_modified_date"))),
        Tr::Keep(s("name_visibility")),
        Tr::Ts(s("name_created"), Some(s("submission_date"))),
        Tr::Ts(s("name_last_modified"), Some(s("name_created"))),
        Tr::Keep(s("biography_visibility")),
        Tr::Ts(s("biography_created"), Some(s("submission_date"))),
        Tr::Ts(s("biography_last_modified"), Some(s("biography_created"))),
        Tr::Keep(s("history_visibility")),
        Tr::Keep(s("creation_method")),
        Tr::Ts(s("completion_date"), None),
        Tr::Keep(s("claimed")),
    ];
    persons.extend(sources());
    persons.extend([
        Tr::Ts(s("deactivation_date"), None),
        Tr::Keep(s("verified_email")),
        Tr::Keep(s("verified_primary_email")),
        Tr::Ts(s("activities_last_modified"), Some(s("last_modified_date"))),
    ]);
    persons.extend(
        crate::tables::COUNTS
            .iter()
            .map(|n| Tr::Keep((*n).to_owned())),
    );
    persons.extend([
        Tr::Derived(s("orcid_host"), Rule::Cat(None, vec![lit("orcid.org")])),
        Tr::Derived(s("path"), Rule::Cat(None, vec![lit("/"), c("orcid")])),
        Tr::Derived(
            s("orcid_uri"),
            Rule::Cat(
                None,
                vec![lit("https://"), c("orcid_host"), lit("/"), c("orcid")],
            ),
        ),
        Tr::Derived(
            s("person_path"),
            Rule::Cat(None, vec![lit("/"), c("orcid"), lit("/person")]),
        ),
        Tr::Derived(
            s("name_path"),
            Rule::Cat(Some(s("name_created")), vec![c("orcid")]),
        ),
        Tr::Derived(
            s("biography_path"),
            Rule::Cat(
                Some(s("biography_created")),
                vec![lit("/"), c("orcid"), lit("/biography")],
            ),
        ),
        Tr::Derived(
            s("activities_path"),
            Rule::Cat(None, vec![lit("/"), c("orcid"), lit("/activities")]),
        ),
        Tr::Containers,
    ]);

    let groups = vec![
        Tr::Orcid,
        Tr::Keep(s("section")),
        Tr::Keep(s("group")),
        Tr::Keep(s("subgroup")),
        Tr::GroupLm,
        Tr::GroupIds,
    ];
    let unavailable = vec![
        Tr::Orcid,
        Tr::Keep(s("response_code")),
        Tr::DevMsg,
        Tr::Keep(s("user_message")),
        Tr::Keep(s("error_code")),
        Tr::Keep(s("more_info")),
    ];

    let mut persons = table(
        "persons",
        persons,
        "oid:T19 path_x:P19 orcid_uri_x:P19 orcid_host_x:P19 locale:D19 person_path_x:P19 person_last_modified_d:P22 person_last_modified_x:P19 name_visibility:D19 name_path_x:P19 name_created_d:P22 name_created_x:P19 name_last_modified_d:P22 name_last_modified_x:P19 biography_visibility:D19 biography_path_x:P19 biography_created_d:P22 biography_created_x:P19 biography_last_modified_d:P22 biography_last_modified_x:P19 history_visibility:P19 creation_method:D19 completion_date:T19 completion_date_x:P19 submission_date:T22 submission_date_x:P19 last_modified_date_d:P22 last_modified_date_x:P19 claimed:R19 source_kind:P19 source_id_x:P19 source_name:D19 source_orcid_uri_x:P19 source_oid:D19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:P19 assertion_origin_id_x:P19 assertion_origin_name:P19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:P19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 deactivation_date:T19 deactivation_date_x:P19 verified_email:R19 verified_primary_email:R19 activities_path_x:P19 activities_last_modified_d:P22 activities_last_modified_x:P19 n_works:P22 n_fundings:D22 n_peer_reviews:P22 n_research_resources:D19 n_educations:P19 n_employments:D19 n_qualifications:D22 n_invited_positions:D22 n_distinctions:D22 n_memberships:D22 n_services:D22 lm_emails:T22 lm_other_names:T22 lm_researcher_urls:T22 containers_x:D19",
    );
    persons.dropped = vec!["given_names", "family_name", "credit_name", "biography"];
    vec![
        persons,
        table(
            "works",
            works,
            "oid:T19 group:P22 put_code:P22 display_index:D22 visibility:D19 path_x:P19 created:P22 source_kind:D19 source_id_x:P19 source_name:D22 source_orcid_uri_x:P19 source_oid:T22 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D22 source_client_host_x:P19 assertion_origin_kind:D19 assertion_origin_id_x:P19 assertion_origin_name:D19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:T19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 title_id:P19 subtitle:L22 translated_title:L19 translated_title_language:D19 journal_id:P19 type:D19 publication_year:P22 publication_month:D19 publication_day:D22 publication_year_raw_x:P19 publication_month_raw_x:P19 publication_day_raw_x:P19 url_k:D19 url_x:P19 ids_id:P19",
        ),
        table(
            "affiliations",
            affiliations,
            "oid:T19 section:D19 group:D19 put_code:P22 display_index:T22 visibility:D19 path_x:P19 created:P22 source_kind:D19 source_id_x:P19 source_name:P22 source_orcid_uri_x:P19 source_oid:T19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:D19 assertion_origin_id_x:P19 assertion_origin_name:D19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:P19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:D19 assertion_origin_client_host_x:P19 department:D22 role_title:D22 start_year:P19 start_month:D19 start_day:D19 start_year_raw_x:P19 start_month_raw_x:P19 start_day_raw_x:P19 end_year:P19 end_month:D19 end_day:D19 end_year_raw_x:P19 end_month_raw_x:P19 end_day_raw_x:P19 org_name:D22 org_city:D19 org_region:D19 org_country:D19 disambiguated_id:D19 disambiguation_source:D19 url:L22 external_ids:D19",
        ),
        table(
            "fundings",
            fundings,
            "oid:P19 group:D19 put_code:T19 display_index:D19 visibility:D19 path_x:P19 created:T22 source_kind:D19 source_id_x:P19 source_name:P22 source_orcid_uri_x:P19 source_oid:D19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:D19 assertion_origin_id_x:P19 assertion_origin_name:P19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:T19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 title:L22 translated_title:L19 translated_title_language:D19 type:D19 start_year:D19 start_month:D19 start_day:D19 start_year_raw_x:P19 start_month_raw_x:P19 start_day_raw_x:P19 end_year:P19 end_month:D19 end_day:D19 end_year_raw_x:P19 end_month_raw_x:P19 end_day_raw_x:P19 org_name:D19 org_city:D19 org_region:D19 org_country:D19 disambiguated_id:D19 disambiguation_source:D19 url:P22 external_ids:D22",
        ),
        table(
            "peer_reviews",
            peer,
            "oid:P22 group:P22 subgroup:P22 put_code:T22 display_index:T22 visibility:D19 path_x:P19 created:T22 source_kind:D19 source_id_x:P19 source_name:D19 source_orcid_uri_x:P19 source_oid:P19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:P19 assertion_origin_id_x:P19 assertion_origin_name:P19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:P19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 reviewer_role:D19 review_url:L22 review_type:D19 completion_year:P22 completion_month:D19 completion_day:D19 completion_year_raw_x:P19 completion_month_raw_x:P19 completion_day_raw_x:P19 review_group_id:D19 org_name:D19 org_city:D19 org_region:D19 org_country:L22 disambiguated_id:D19 disambiguation_source:D19 external_ids:D22",
        ),
        table(
            "research_resources",
            resources,
            "oid:P19 group:T19 put_code:T19 display_index:T19 visibility:P19 path_x:P19 created:P19 last_modified_d:P19 source_kind:P19 source_id_x:P19 source_name:D19 source_orcid_uri_x:P19 source_oid:P19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:P19 assertion_origin_id_x:P19 assertion_origin_name:P19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:P19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 title:P22 translated_title:P19 translated_title_language:P19 hosts:D19 start_year:T19 start_month:T19 start_day:T19 start_year_raw_x:P19 start_month_raw_x:P19 start_day_raw_x:P19 end_year:T19 end_month:T19 end_day:T19 end_year_raw_x:P19 end_month_raw_x:P19 end_day_raw_x:P19 url:P22 external_ids:D19",
        ),
        table(
            "person_addresses",
            addresses,
            "oid:T19 put_code:T19 display_index:D19 visibility:D19 path_x:P19 created:T19 source_kind:D19 source_id_x:P19 source_name:L22 source_orcid_uri_x:P19 source_oid:P22 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:P19 assertion_origin_id_x:P19 assertion_origin_name:L19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:T19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 country:D19",
        ),
        table(
            "person_external_ids",
            external,
            "oid:T19 put_code:T19 display_index:D22 visibility:D19 path_x:P19 created:T19 source_kind:D19 source_id_x:P19 source_name:D19 source_orcid_uri_x:P19 source_oid:P19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:A19 assertion_origin_id_x:P19 assertion_origin_name:L19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:T19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 type:D19 value:P19 normalized:P19 normalized_transient:R19 normalized_error_code:P19 normalized_error_message:P19 normalized_error_transient:R19 url:P22 relationship:D19",
        ),
        table(
            "person_keywords",
            keywords,
            "oid:P19 put_code:T19 display_index:D22 visibility:D19 path_x:P19 created:T19 source_kind:D19 source_id_x:P19 source_name:P22 source_orcid_uri_x:P19 source_oid:T19 source_orcid_host_x:P19 source_client_uri_x:P19 source_client_id:D19 source_client_host_x:P19 assertion_origin_kind:P19 assertion_origin_id_x:P19 assertion_origin_name:P19 assertion_origin_orcid_uri_x:P19 assertion_origin_oid:P19 assertion_origin_orcid_host_x:P19 assertion_origin_client_uri_x:P19 assertion_origin_client_id:P19 assertion_origin_client_host_x:P19 content:P19",
        ),
        table(
            "groups",
            groups,
            "oid:T19 section:D19 group:P22 subgroup:P19 last_modified_x:P19 external_ids:D22",
        ),
        table(
            "unavailable",
            unavailable,
            "oid:T19 response_code:D19 developer_message_t:D19 developer_message_x:P19 user_message:D19 error_code:D19 more_info:D19",
        ),
    ]
}

impl Table {
    pub fn plain(name: &'static str) -> Self {
        Self {
            name,
            trs: Vec::new(),
            dropped: Vec::new(),
            codes: HashMap::new(),
        }
    }

    pub fn code(&self, column: &str) -> Spec {
        spec(column, self.codes.get(column).map_or("P19", String::as_str))
    }

    pub fn member_view(&self, groups: bool) -> Table {
        let trs = self
            .trs
            .iter()
            .filter(|tr| match tr {
                Tr::Orcid => true,
                Tr::Ts(c, _) => c == "created" || c == "last_modified",
                Tr::Keep(c) => {
                    c == "section"
                        || (groups
                            && matches!(c.as_str(), "group" | "subgroup" | "review_group_id"))
                }
                Tr::IdsId | Tr::Ids => groups,
                _ => false,
            })
            .cloned()
            .collect();
        Table {
            name: self.name,
            trs,
            dropped: Vec::new(),
            codes: HashMap::new(),
        }
    }

    pub fn reads(&self) -> Vec<String> {
        let mut out = Vec::new();
        for tr in &self.trs {
            match tr {
                Tr::Orcid => out.push(s("oid")),
                Tr::Keep(c) => out.push(c.clone()),
                Tr::Ts(c, None) => out.extend([c.clone(), format!("{c}_x")]),
                Tr::Ts(c, Some(_)) => out.extend([format!("{c}_d"), format!("{c}_x")]),
                Tr::IdsId => out.push(s("ids_id")),
                Tr::Ids => out.push(s("external_ids")),
                _ => {}
            }
        }
        out
    }
}

pub fn dictionary_specs() -> Vec<(&'static str, Vec<Spec>)> {
    vec![
        ("work_titles", vec![spec("title", "A22")]),
        ("journal_titles", vec![spec("journal_title", "A22")]),
        ("work_external_ids", vec![spec("external_ids", "D22")]),
        (
            "ext_url_templates",
            vec![
                spec("tid", "P19"),
                spec("mode", "P19"),
                spec("pre", "A19"),
                spec("suf", "A19"),
            ],
        ),
    ]
}
