use crate::config::Config;
use crate::extract;
use crate::record::{Outcome, ParseStats, Parsed, parse};
use crate::tables::{self, ALL, T, Value};
use flate2::Compression;
use flate2::write::GzEncoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::BTreeMap;
use std::path::Path;

const NAMESPACES: &str = concat!(
    r#"xmlns:record="http://www.orcid.org/ns/record" "#,
    r#"xmlns:common="http://www.orcid.org/ns/common" "#,
    r#"xmlns:person="http://www.orcid.org/ns/person" "#,
    r#"xmlns:personal-details="http://www.orcid.org/ns/personal-details" "#,
    r#"xmlns:other-name="http://www.orcid.org/ns/other-name" "#,
    r#"xmlns:keyword="http://www.orcid.org/ns/keyword" "#,
    r#"xmlns:researcher-url="http://www.orcid.org/ns/researcher-url" "#,
    r#"xmlns:email="http://www.orcid.org/ns/email" "#,
    r#"xmlns:address="http://www.orcid.org/ns/address" "#,
    r#"xmlns:external-identifier="http://www.orcid.org/ns/external-identifier" "#,
    r#"xmlns:history="http://www.orcid.org/ns/history" "#,
    r#"xmlns:preferences="http://www.orcid.org/ns/preferences" "#,
    r#"xmlns:activities="http://www.orcid.org/ns/activities" "#,
    r#"xmlns:work="http://www.orcid.org/ns/work" "#,
    r#"xmlns:funding="http://www.orcid.org/ns/funding" "#,
    r#"xmlns:peer-review="http://www.orcid.org/ns/peer-review" "#,
    r#"xmlns:research-resource="http://www.orcid.org/ns/research-resource" "#,
    r#"xmlns:education="http://www.orcid.org/ns/education" "#,
    r#"xmlns:employment="http://www.orcid.org/ns/employment" "#,
    r#"xmlns:qualification="http://www.orcid.org/ns/qualification" "#,
    r#"xmlns:invited-position="http://www.orcid.org/ns/invited-position" "#,
    r#"xmlns:distinction="http://www.orcid.org/ns/distinction" "#,
    r#"xmlns:membership="http://www.orcid.org/ns/membership" "#,
    r#"xmlns:service="http://www.orcid.org/ns/service""#,
);

const DATES: &str = "<common:created-date>2020-01-01T00:00:00.000Z</common:created-date><common:last-modified-date>2021-01-01T00:00:00.000Z</common:last-modified-date>";
const MODIFIED: &str =
    "<common:last-modified-date>2022-01-01T00:00:00.000Z</common:last-modified-date>";

fn agent(element: &str, kind: &str, id: &str) -> String {
    format!(
        "<common:{element}><common:uri>https://orcid.org/{kind}{id}</common:uri><common:path>{id}</common:path><common:host>orcid.org</common:host></common:{element}>"
    )
}

fn full_source() -> String {
    format!(
        "<common:source>{}{}<common:source-name>Both &amp; Sources</common:source-name>{}{}<common:assertion-origin-name>Origin</common:assertion-origin-name></common:source>",
        agent("source-orcid", "", "0000-0000-0000-0009"),
        agent("source-client-id", "client/", "APP-0000000000000001"),
        agent("assertion-origin-orcid", "", "0000-0000-0000-0008"),
        agent(
            "assertion-origin-client-id",
            "client/",
            "APP-0000000000000002"
        ),
    )
}

fn client_source() -> String {
    format!(
        "<common:source>{}<common:source-name>A Client</common:source-name></common:source>",
        agent("source-client-id", "client/", "APP-0000000000000003")
    )
}

fn meta(put_code: u32) -> String {
    format!(
        r#"put-code="{put_code}" display-index="-{put_code}" visibility="public" path="/item/{put_code}""#
    )
}

fn ids() -> &'static str {
    concat!(
        "<common:external-ids><common:external-id>",
        "<common:external-id-type>doi</common:external-id-type>",
        "<common:external-id-value>10.0000/Test</common:external-id-value>",
        r#"<common:external-id-normalized transient="true">10.0000/test</common:external-id-normalized>"#,
        r#"<common:external-id-normalized-error transient="true"><common:error-code>8001</common:error-code><common:error-message>Cannot normalize</common:error-message></common:external-id-normalized-error>"#,
        "<common:external-id-url>https://doi.org/10.0000/Test</common:external-id-url>",
        "<common:external-id-relationship>self</common:external-id-relationship>",
        "</common:external-id></common:external-ids>",
    )
}

fn organization(element: &str, disambiguated: bool) -> String {
    let id = if disambiguated {
        "<common:disambiguated-organization><common:disambiguated-organization-identifier>https://ror.org/000000000</common:disambiguated-organization-identifier><common:disambiguation-source>ROR</common:disambiguation-source></common:disambiguated-organization>"
    } else {
        ""
    };
    format!(
        "<{element}><common:name>Org</common:name><common:address><common:city>City</common:city><common:region>Region</common:region><common:country>IT</common:country></common:address>{id}</{element}>"
    )
}

fn date(element: &str, parts: &[&str]) -> String {
    let names = ["year", "month", "day"];
    let inner: String = parts
        .iter()
        .zip(names)
        .map(|(v, n)| format!("<common:{n}>{v}</common:{n}>"))
        .collect();
    format!("<{element}>{inner}</{element}>")
}

fn record(orcid: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<record:record {NAMESPACES} path="/{orcid}">
    <common:orcid-identifier><common:uri>https://orcid.org/{orcid}</common:uri><common:path>{orcid}</common:path><common:host>orcid.org</common:host></common:orcid-identifier>
    {body}
</record:record>"#
    )
}

fn person_item(ns: &str, put_code: u32, inner: &str) -> String {
    format!(
        "<{ns}:{ns} {}>{DATES}{}{inner}</{ns}:{ns}>",
        meta(put_code),
        full_source()
    )
}

fn person() -> String {
    format!(
        concat!(
            r#"<person:person path="/p/person">{modified}"#,
            r#"<person:name visibility="public" path="p">{dates}<personal-details:given-names>Ada</personal-details:given-names><personal-details:family-name>Tester</personal-details:family-name><personal-details:credit-name>A. Tester</personal-details:credit-name></person:name>"#,
            r#"<other-name:other-names path="/p/other-names">{modified}{other}</other-name:other-names>"#,
            r#"<person:biography visibility="public" path="/p/biography">{dates}<personal-details:content>  Line one &amp; two
  </personal-details:content></person:biography>"#,
            r#"<researcher-url:researcher-urls path="/p/researcher-urls">{modified}{url}</researcher-url:researcher-urls>"#,
            r#"<email:emails path="/p/email">{modified}<email:email {email_meta} verified="true" primary="false">{dates}{source}<common:verification-date>2023-01-01T00:00:00.000Z</common:verification-date><email:email>ada@example.org</email:email></email:email></email:emails>"#,
            r#"<address:addresses path="/p/address">{modified}{address}</address:addresses>"#,
            r#"<keyword:keywords path="/p/keywords">{modified}{keyword}</keyword:keywords>"#,
            r#"<external-identifier:external-identifiers path="/p/external-identifiers">{modified}<external-identifier:external-identifier {xid_meta}>{dates}{source}<common:external-id-type>Scopus Author ID</common:external-id-type><common:external-id-value>123</common:external-id-value><common:external-id-normalized transient="true">123</common:external-id-normalized><common:external-id-normalized-error transient="false"><common:error-code>8001</common:error-code><common:error-message>bad</common:error-message></common:external-id-normalized-error><common:external-id-url>https://example.org/123</common:external-id-url><common:external-id-relationship>self</common:external-id-relationship></external-identifier:external-identifier></external-identifier:external-identifiers>"#,
            "</person:person>"
        ),
        modified = MODIFIED,
        dates = DATES,
        source = full_source(),
        other = person_item(
            "other-name",
            1,
            "<other-name:content>Ada T.</other-name:content>"
        ),
        url = person_item(
            "researcher-url",
            2,
            "<researcher-url:url-name>Home</researcher-url:url-name><researcher-url:url>https://example.org/ada</researcher-url:url>"
        ),
        email_meta = meta(3),
        address = person_item("address", 4, "<address:country>IT</address:country>"),
        keyword = person_item("keyword", 5, "<keyword:content>testing</keyword:content>"),
        xid_meta = meta(6),
    )
}

fn history() -> String {
    format!(
        concat!(
            r#"<history:history visibility="private"><history:creation-method>Direct</history:creation-method>"#,
            "<history:completion-date>2020-01-01T00:00:00.000Z</history:completion-date>",
            "<history:submission-date>2020-01-02T00:00:00.000Z</history:submission-date>",
            "{modified}<history:claimed>true</history:claimed>{source}",
            "<history:deactivation-date>2025-01-01T00:00:00.000Z</history:deactivation-date>",
            "<history:verified-email>true</history:verified-email>",
            "<history:verified-primary-email>false</history:verified-primary-email></history:history>"
        ),
        modified = MODIFIED,
        source = full_source()
    )
}

fn affiliation(section: &str, put_code: u32, full: bool) -> String {
    let start = if full {
        date("common:start-date", &["2001", "02", "03"])
    } else {
        date("common:start-date", &["2001", "02"])
    };
    format!(
        "<activities:affiliation-group>{MODIFIED}{ids}<{section}:{section}-summary {meta}>{DATES}{source}<common:department-name>Dept</common:department-name><common:role-title>Role</common:role-title>{start}{end}{org}<common:url>https://example.org/aff</common:url>{ids}</{section}:{section}-summary></activities:affiliation-group>",
        ids = ids(),
        meta = meta(put_code),
        source = full_source(),
        end = if full {
            date("common:end-date", &["2004", "05", "06"])
        } else {
            date("common:end-date", &["2004"])
        },
        org = organization("common:organization", full),
    )
}

fn activities() -> String {
    let sections = [
        ("distinction", "distinctions"),
        ("education", "educations"),
        ("employment", "employments"),
        ("invited-position", "invited-positions"),
        ("membership", "memberships"),
        ("qualification", "qualifications"),
        ("service", "services"),
    ];
    let affiliations: String = sections
        .iter()
        .enumerate()
        .map(|(i, (section, container))| {
            format!(
                r#"<activities:{container} path="/p/{container}">{MODIFIED}{}</activities:{container}>"#,
                affiliation(section, 100 + i as u32, i != 2)
            )
        })
        .collect();
    format!(
        concat!(
            r#"<activities:activities-summary path="/p/activities">{modified}{affiliations}"#,
            r#"<activities:fundings path="/p/fundings">{modified}<activities:group>{modified}{ids}<funding:funding-summary {funding_meta}>{dates}{source}<funding:title><common:title>Grant</common:title><common:translated-title language-code="it">Sovvenzione</common:translated-title></funding:title>{ids}<common:url>https://example.org/grant</common:url><funding:type>grant</funding:type>{start}{end}{funding_org}</funding:funding-summary></activities:group><activities:group>{modified}<funding:funding-summary {funding_second}>{dates}{source}<funding:title><common:title>Second</common:title></funding:title><funding:type>award</funding:type>{full_org}</funding:funding-summary></activities:group></activities:fundings>"#,
            r#"<activities:peer-reviews path="/p/peer-reviews">{modified}<activities:group>{modified}<common:external-ids><common:external-id><common:external-id-type>peer-review</common:external-id-type><common:external-id-value>issn:0000-0000</common:external-id-value></common:external-id></common:external-ids><activities:peer-review-group>{modified}{ids}<peer-review:peer-review-summary {review_meta}>{dates}{source}<peer-review:reviewer-role>reviewer</peer-review:reviewer-role>{ids}<peer-review:review-url>https://example.org/review</peer-review:review-url><peer-review:review-type>review</peer-review:review-type>{completion}<peer-review:review-group-id>issn:0000-0000</peer-review:review-group-id>{convening}</peer-review:peer-review-summary></activities:peer-review-group></activities:group></activities:peer-reviews>"#,
            r#"<activities:research-resources path="/p/research-resources">{modified}<activities:group>{modified}{ids}<research-resource:research-resource-summary {resource_meta}>{dates}{source}<research-resource:proposal><research-resource:title><common:title>Beamtime</common:title><common:translated-title language-code="de">Strahlzeit</common:translated-title></research-resource:title><research-resource:hosts>{host_full}{host_bare}</research-resource:hosts>{ids}{start}{end}<common:url>https://example.org/resource</common:url></research-resource:proposal></research-resource:research-resource-summary></activities:group></activities:research-resources>"#,
            r#"<activities:works path="/p/works">{modified}<activities:group>{modified}{ids}<work:work-summary {work_meta}>{dates}{source}<work:title><common:title>Paper</common:title><common:subtitle>Sub</common:subtitle><common:translated-title language-code="fr">Papier</common:translated-title></work:title>{ids}<common:url>https://example.org/paper</common:url><work:type>journal-article</work:type>{year}<work:journal-title>Journal</work:journal-title></work:work-summary>"#,
            r#"<work:work-summary {second_meta}>{dates}{client}<work:title><common:title>Paper</common:title></work:title><work:type>preprint</work:type>{year_month}</work:work-summary></activities:group></activities:works>"#,
            "</activities:activities-summary>"
        ),
        modified = MODIFIED,
        dates = DATES,
        affiliations = affiliations,
        ids = ids(),
        source = full_source(),
        client = client_source(),
        funding_meta = meta(200),
        funding_second = meta(201),
        full_org = organization("common:organization", true),
        review_meta = meta(300),
        resource_meta = meta(400),
        work_meta = meta(500),
        second_meta = meta(501),
        start = date("common:start-date", &["2010", "01", "01"]),
        end = date("common:end-date", &["2012", "12", "31"]),
        funding_org = organization("common:organization", false),
        completion = date("peer-review:completion-date", &["2020", "05", "06"]),
        convening = organization("peer-review:convening-organization", true),
        host_full = organization("common:organization", true),
        host_bare = organization("common:organization", false),
        year = date("common:publication-date", &["2019"]),
        year_month = date("common:publication-date", &["2019", "07", "15"]),
    )
}

const RICH: &str = "0000-0000-0000-100X";

fn rich() -> String {
    record(
        RICH,
        &format!(
            "<preferences:preferences><preferences:locale>en</preferences:locale></preferences:preferences>{}{}{}",
            history(),
            person(),
            activities()
        ),
    )
}

fn minimal(orcid: &str) -> String {
    record(
        orcid,
        &format!(
            r#"<person:person path="/{orcid}/person"><person:name visibility="public" path="{orcid}"><personal-details:given-names>Min</personal-details:given-names></person:name><email:emails path="/{orcid}/email"/></person:person>"#
        ),
    )
}

fn locked() -> &'static str {
    r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<error:error xmlns:error="http://www.orcid.org/ns/error"><error:response-code>409</error:response-code><error:developer-message>409 Conflict: locked</error:developer-message><error:user-message>The ORCID record is locked.</error:user-message><error:error-code>9018</error:error-code><error:more-info>https://example.org/info</error:more-info></error:error>"#
}

fn run(stem: &str, xml: &str) -> (Parsed, ParseStats) {
    let mut stats = ParseStats::default();
    let parsed = parse(stem, xml.as_bytes(), 0, &mut stats).expect("fixture parses");
    (parsed, stats)
}

fn column<'a>(parsed: &'a Parsed, t: T, name: &str) -> Vec<&'a Value> {
    let index = tables::table(t).index(name).expect("column exists");
    parsed.rows[t as usize]
        .iter()
        .map(|r| &r.values[index])
        .collect()
}

fn strings(parsed: &Parsed, t: T, name: &str) -> Vec<Option<String>> {
    column(parsed, t, name)
        .into_iter()
        .map(|v| v.as_str().map(str::to_owned))
        .collect()
}

#[test]
fn the_rich_fixture_maps_every_value_and_leaves_the_audit_at_zero() {
    let (parsed, stats) = run(RICH, &rich());
    assert_eq!(parsed.outcome, Outcome::Record);
    assert_eq!(stats.unmapped, BTreeMap::new());
    assert!(stats.unparsed.is_empty());
    assert_eq!(stats.orcid_mismatches.count, 0);
}

#[test]
fn every_column_of_every_table_receives_a_value_from_the_fixtures() {
    let (rich, _) = run(RICH, &rich());
    let (locked, _) = run("0000-0000-0000-0002", locked());
    for t in ALL {
        let table = tables::table(t);
        let source = if t == T::Unavailable { &locked } else { &rich };
        assert!(
            !source.rows[t as usize].is_empty(),
            "{} has rows",
            table.name
        );
        for (i, c) in table.columns.iter().enumerate() {
            let filled = source.rows[t as usize]
                .iter()
                .any(|r| r.values[i] != Value::Null);
            assert!(filled, "{}.{} is never filled", table.name, c.name);
        }
    }
}

#[test]
fn text_is_kept_whole_with_entities_decoded_and_whitespace_untouched() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        strings(&parsed, T::Persons, "biography"),
        vec![Some("  Line one & two\n  ".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Persons, "source_name"),
        vec![Some("Both & Sources".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Persons, "orcid"),
        vec![Some(RICH.to_owned())]
    );
}

#[test]
fn partial_dates_fill_only_the_parts_that_are_present() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        column(&parsed, T::Works, "publication_year"),
        vec![&Value::U(2019), &Value::U(2019)]
    );
    assert_eq!(
        column(&parsed, T::Works, "publication_month"),
        vec![&Value::Null, &Value::U(7)]
    );
    assert_eq!(
        column(&parsed, T::Works, "publication_day"),
        vec![&Value::Null, &Value::U(15)]
    );
    let employment = parsed.rows[T::Affiliations as usize]
        .iter()
        .find(|r| r.values[1] == Value::Str("employment".to_owned()))
        .expect("employment row");
    let table = tables::table(T::Affiliations);
    let get = |name: &str| &employment.values[table.index(name).expect("column")];
    assert_eq!(get("start_month"), &Value::U(2));
    assert_eq!(get("start_day"), &Value::Null);
    assert_eq!(get("end_year"), &Value::U(2004));
    assert_eq!(get("end_month"), &Value::Null);
}

#[test]
fn a_group_with_two_summaries_from_different_sources_keeps_both_rows() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        column(&parsed, T::Works, "group"),
        vec![&Value::U(0), &Value::U(0)]
    );
    assert_eq!(
        column(&parsed, T::Works, "put_code"),
        vec![&Value::U(500), &Value::U(501)]
    );
    assert_eq!(
        strings(&parsed, T::Works, "source_orcid"),
        vec![Some("0000-0000-0000-0009".to_owned()), None]
    );
    assert_eq!(
        strings(&parsed, T::Works, "source_client_id"),
        vec![
            Some("APP-0000000000000001".to_owned()),
            Some("APP-0000000000000003".to_owned())
        ]
    );
    assert_eq!(column(&parsed, T::Persons, "n_works"), vec![&Value::U(2)]);
}

#[test]
fn missing_organisation_identifiers_stay_null() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        strings(&parsed, T::Fundings, "disambiguated_id"),
        vec![None, Some("https://ror.org/000000000".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Fundings, "org_name"),
        vec![Some("Org".to_owned()), Some("Org".to_owned())]
    );
    let Value::List(hosts) = column(&parsed, T::ResearchResources, "hosts")[0] else {
        panic!("hosts is a list");
    };
    assert_eq!(hosts.len(), 2);
    assert_eq!(
        hosts[0][4],
        Value::Str("https://ror.org/000000000".to_owned())
    );
    assert_eq!(hosts[1][4], Value::Null);
}

#[test]
fn peer_reviews_record_their_nesting_and_groups_keep_group_level_ids() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        column(&parsed, T::PeerReviews, "subgroup"),
        vec![&Value::U(0)]
    );
    let sections = strings(&parsed, T::Groups, "section");
    let subgroups = column(&parsed, T::Groups, "subgroup");
    let review: Vec<_> = sections
        .iter()
        .zip(subgroups)
        .filter(|(s, _)| s.as_deref() == Some("peer-review"))
        .map(|(_, g)| g.clone())
        .collect();
    assert_eq!(review, vec![Value::Null, Value::U(0)]);
    assert_eq!(parsed.rows[T::Groups as usize].len(), 13);
    assert_eq!(parsed.rows[T::Affiliations as usize].len(), 7);
    assert_eq!(parsed.rows[T::Containers as usize].len(), 17);
}

#[test]
fn the_audit_catches_an_unknown_element_and_an_unknown_attribute() {
    let xml = rich()
        .replacen(
            "<work:journal-title>",
            "<work:short-description>new</work:short-description><work:journal-title>",
            1,
        )
        .replacen(
            r#"<person:name visibility="public""#,
            r#"<person:name visibility="public" flavour="odd""#,
            1,
        );
    let (_, stats) = run(RICH, &xml);
    let element = "record:record/activities:activities-summary/activities:works/activities:group/work:work-summary/work:short-description";
    let attribute = "record:record/person:person/person:name/@flavour";
    assert_eq!(
        stats
            .unmapped
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec![element, attribute]
    );
    let sample = stats.unmapped[attribute].samples.first().expect("sample");
    assert_eq!(
        (sample.orcid.as_str(), sample.value.as_str()),
        (RICH, "odd")
    );
    assert_eq!(stats.unmapped_total(), 2);
}

#[test]
fn a_date_part_that_is_not_all_digits_is_null_counted_and_kept_as_raw_text() {
    let xml = rich().replacen(
        "<common:year>2019</common:year>",
        "<common:year>2O19</common:year>",
        1,
    );
    let (parsed, stats) = run(RICH, &xml);
    assert_eq!(
        column(&parsed, T::Works, "publication_year")[0],
        &Value::Null
    );
    assert_eq!(
        strings(&parsed, T::Works, "publication_year_raw")[0],
        Some("2O19".to_owned())
    );
    assert_eq!(stats.unparsed["works.publication_year"].count, 1);
    assert_eq!(stats.unmapped_total(), 0);
}

#[test]
fn date_parts_keep_their_raw_text_beside_the_typed_value() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        strings(&parsed, T::Works, "publication_month_raw"),
        vec![None, Some("07".to_owned())]
    );
    assert_eq!(
        column(&parsed, T::Works, "publication_month"),
        vec![&Value::Null, &Value::U(7)]
    );
}

#[test]
fn a_source_with_a_client_id_is_a_client_and_one_with_only_an_orcid_is_an_orcid() {
    let (parsed, _) = run(RICH, &rich());
    assert_eq!(
        strings(&parsed, T::Works, "source_kind"),
        vec![Some("client".to_owned()), Some("client".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Works, "source_id"),
        vec![
            Some("APP-0000000000000001".to_owned()),
            Some("APP-0000000000000003".to_owned())
        ]
    );
    let xml = rich()
        .replace(
            &agent("source-client-id", "client/", "APP-0000000000000001"),
            "",
        )
        .replace(
            &agent(
                "assertion-origin-client-id",
                "client/",
                "APP-0000000000000002",
            ),
            "",
        );
    let (parsed, stats) = run(RICH, &xml);
    assert_eq!(stats.unmapped_total(), 0);
    assert_eq!(
        strings(&parsed, T::Persons, "source_kind"),
        vec![Some("orcid".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Persons, "source_id"),
        vec![Some("0000-0000-0000-0009".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Persons, "assertion_origin_kind"),
        vec![Some("orcid".to_owned())]
    );
    assert_eq!(
        strings(&parsed, T::Persons, "assertion_origin_id"),
        vec![Some("0000-0000-0000-0008".to_owned())]
    );
}

#[test]
fn an_integer_with_a_leading_zero_is_left_to_the_audit() {
    let xml = rich().replacen(r#"put-code="500""#, r#"put-code="0500""#, 1);
    let (parsed, stats) = run(RICH, &xml);
    assert_eq!(column(&parsed, T::Works, "put_code")[0], &Value::Null);
    assert_eq!(stats.unmapped_total(), 1);
}

#[test]
fn a_locked_record_becomes_an_unavailable_row() {
    let (parsed, stats) = run("0000-0000-0000-0002", locked());
    assert_eq!(parsed.outcome, Outcome::Unavailable);
    assert_eq!(stats.unmapped_total(), 0);
    assert_eq!(
        column(&parsed, T::Unavailable, "response_code"),
        vec![&Value::U(409)]
    );
    assert!(parsed.rows[T::Persons as usize].is_empty());
}

fn archive(path: &Path, members: &[(&str, String)]) {
    let file = std::fs::File::create(path).expect("archive file");
    let mut tar = tar::Builder::new(GzEncoder::new(file, Compression::default()));
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Directory);
    header.set_size(0);
    header.set_mode(0o755);
    tar.append_data(&mut header, "top/000/", std::io::empty())
        .expect("directory entry");
    for (name, body) in members {
        let mut header = tar::Header::new_gnu();
        header.set_size(body.len() as u64);
        header.set_mode(0o644);
        tar.append_data(&mut header, name, body.as_bytes())
            .expect("member");
    }
    tar.into_inner().expect("tar").finish().expect("gzip");
}

fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let name = path
                    .strip_prefix(dir)
                    .expect("prefix")
                    .to_string_lossy()
                    .into_owned();
                out.insert(name, std::fs::read(&path).expect("read"));
            }
        }
    }
    out
}

fn rows(path: &Path) -> usize {
    let file = std::fs::File::open(path).expect("parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("reader")
        .build()
        .expect("build");
    reader.map(|b| b.expect("batch").num_rows()).sum()
}

#[test]
fn extract_twice_writes_identical_bytes_and_the_expected_rows() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("input.tar.gz");
    archive(
        &input,
        &[
            ("top/00X/0000-0000-0000-100X.xml", rich()),
            (
                "top/000/0000-0000-0000-2000.xml",
                minimal("0000-0000-0000-2000"),
            ),
            (
                "top/000/0000-0000-0000-1000.xml",
                minimal("0000-0000-0000-1000"),
            ),
            ("top/002/0000-0000-0000-0002.xml", locked().to_owned()),
            ("top/001/0000-0000-0000-0001.xml", "<broken".to_owned()),
            (
                "top/000/0000-0000-0000-3000.xml",
                minimal("0000-0000-0000-3000"),
            ),
        ],
    );
    let config = Config::parse(
        &format!(
            r#"root = "{}"
release = "test"
threads = 2

[releases.test]
archive = "input.tar.gz"
url = "https://example.org/input.tar.gz"
size = 1
md5 = "00000000000000000000000000000000"
doi = "10.0000/test"

[ref]
ror = "ror"
ror_version = "v0"
geonames = "geonames"
geonames_date = "2026-01-01"
ringgold = "ringgold.csv"

[openalex]
root = "openalex"
release = "2026-01-01"
"#,
            dir.path().display()
        ),
        None,
    )
    .expect("config");
    let outputs: Vec<_> = (0..2)
        .map(|k| {
            let out = dir.path().join(format!("out{k}"));
            let summary =
                extract::run(&config, Some(input.clone()), Some(out.clone())).expect("extract");
            assert_eq!(summary.members_read, 6);
            assert_eq!(summary.records_parsed, 4);
            assert_eq!(summary.unavailable_records, 1);
            assert_eq!(summary.errors, 1);
            assert_eq!(summary.unmapped_total, 0);
            let mut written = files(&out);
            written.remove("extract-summary.json");
            (out, written)
        })
        .collect();
    assert_eq!(outputs[0].1, outputs[1].1);
    let out = &outputs[0].0;
    for t in ALL {
        let name = tables::table(t).name;
        for part in ["000", "000-1", "001", "002", "00X"] {
            assert!(
                out.join(name).join(format!("{part}.parquet")).is_file(),
                "{name}/{part}"
            );
        }
    }
    assert_eq!(rows(&out.join("persons/000.parquet")), 2);
    assert_eq!(rows(&out.join("persons/000-1.parquet")), 1);
    assert_eq!(rows(&out.join("persons/00X.parquet")), 1);
    assert_eq!(rows(&out.join("works/00X.parquet")), 2);
    assert_eq!(rows(&out.join("affiliations/00X.parquet")), 7);
    assert_eq!(rows(&out.join("unavailable/002.parquet")), 1);
    assert_eq!(rows(&out.join("errors.parquet")), 1);
    let file = std::fs::File::open(out.join("persons/000.parquet")).expect("parquet");
    let batch = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("reader")
        .build()
        .expect("build")
        .next()
        .expect("batch")
        .expect("batch");
    let orcids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::StringArray>()
        .expect("strings");
    assert_eq!(orcids.value(0), "0000-0000-0000-1000");
    assert_eq!(orcids.value(1), "0000-0000-0000-2000");
    let manifest = String::from_utf8(outputs[0].1["manifest.json"].clone()).expect("utf8");
    assert!(manifest.contains("\"persons/000-1.parquet\""));
}
