use super::spec::{CONTAINERS, Part, Rule, STORED, Table, Tr};
use super::{BUCKETS, COPIED, Options, SHARDS};
use anyhow::Result;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Map, Value, json};
use std::fs::File;

fn rule_text(rule: &Rule) -> String {
    match rule {
        Rule::Cat(when, parts) => {
            let body = parts
                .iter()
                .map(|p| match p {
                    Part::Lit(l) => format!("'{l}'"),
                    Part::Col(c) => c.clone(),
                })
                .collect::<Vec<_>>()
                .join(" || ");
            let body = if parts.iter().any(|p| matches!(p, Part::Col(_))) {
                format!(
                    "{body} (null when a column named in it is null; numbers written in plain decimal)"
                )
            } else {
                body
            };
            match when {
                Some(w) => format!("else, when {w} is non-null, {body}; else null"),
                None => format!("else {body}"),
            }
        }
        Rule::Coalesce(a, b) => format!("else coalesce({a}, {b})"),
        Rule::Pad(c, w) => format!(
            "else {c} written in decimal, left-padded with '0' to at least {w} digits (null when {c} is null)"
        ),
    }
}

fn columns_of(t: &Table) -> (Map<String, Value>, Vec<Value>) {
    let mut rules = Map::new();
    let mut derived = Vec::new();
    let mut bit = 0;
    for tr in &t.trs {
        match tr {
            Tr::Orcid => {
                rules.insert("oid".into(), json!("orcid = decode_orcid(oid)"));
            }
            Tr::Keep(_) => {}
            Tr::Ts(c, None) => {
                rules.insert(c.clone(), json!(format!("{c} = {c}_x when {c}_x is non-null, else format_ts({c}), null when both are null")));
                rules.insert(
                    format!("{c}_x"),
                    json!(format!(
                        "literal source {c} when it is not a well-formed timestamp string (functions.timestamp_string)"
                    )),
                );
            }
            Tr::Ts(c, Some(b)) => {
                rules.insert(format!("{c}_d"), json!(format!("{c} = {c}_x when {c}_x is non-null, else format_ts({c}_d + base_ms(decoded {b})), null when both are null; base_ms as in functions.timestamp_string")));
                rules.insert(
                    format!("{c}_x"),
                    json!(format!(
                        "literal source {c} when it is not a well-formed timestamp string (functions.timestamp_string)"
                    )),
                );
            }
            Tr::Derived(c, rule) => {
                rules.insert(
                    format!("{c}_x"),
                    json!(format!(
                        "{c} = null when bit {bit} of xn is set; else {c}_x when {c}_x is non-null; {}",
                        rule_text(rule)
                    )),
                );
                derived.push(json!({"bit": bit, "column": c}));
                bit += 1;
            }
            Tr::SrcOid(p) => {
                rules.insert(format!("{p}_oid"), json!(format!("{p}_orcid = {p}_orcid_x when non-null, else orcid when {p}_oid = 0, else decode_orcid({p}_oid), null when {p}_oid and {p}_orcid_x are null")));
                rules.insert(
                    format!("{p}_orcid_x"),
                    json!(format!(
                        "literal source {p}_orcid when it is not a well-formed ORCID iD"
                    )),
                );
            }
            Tr::Private(p) => {
                rules.insert(format!("{p}_name"), json!(format!("source {p}_name, null on every row whose {p}_kind is 'orcid' (a person's name; dropped for privacy, not recoverable)")));
            }
            Tr::Ids => {
                rules.insert("external_ids".into(), json!("list of encoded external-id elements, decoded element by element with the external_id_element rule; null and empty lists stay as they are"));
            }
            Tr::TitleId => {
                rules.insert("title_id".into(), json!("title = work_titles.title at 0-based row title_id; null when title_id is null"));
            }
            Tr::JournalId => {
                rules.insert("journal_id".into(), json!("journal_title = journal_titles.journal_title at 0-based row journal_id; null when journal_id is null"));
            }
            Tr::IdsId => {
                rules.insert("ids_id".into(), json!("external_ids = work_external_ids.external_ids at 0-based row ids_id, each element decoded with the external_id_element rule; null when ids_id is null"));
            }
            Tr::UrlK => {
                rules.insert("url_k".into(), json!("url = url_x when non-null, else the url of element url_k (1-based) of the decoded external_ids when url_k is non-null, else null"));
                rules.insert("url_x".into(), json!("literal source url when it is not the url of one of the row's first 254 external ids"));
            }
            Tr::DevMsg => {
                rules.insert("developer_message_t".into(), json!("developer_message = developer_message_x when non-null, else developer_message_t with every U+0002 replaced by orcid"));
                rules.insert(
                    "developer_message_x".into(),
                    json!("literal source developer_message when it already contained U+0002"),
                );
            }
            Tr::Containers => {
                for (c, col) in STORED {
                    rules.insert(col.into(), json!(format!("last_modified of the person's '{c}' container row, as a timestamp (format with format_ts)")));
                }
                rules.insert("containers_x".into(), json!("null when the person's container rows follow the containers rule; otherwise the literal list of the person's container rows (container, path, last_modified) in source order, and lm_* are null"));
            }
            Tr::GroupLm => {
                rules.insert("last_modified_x".into(), json!(format!("last_modified = null when bit {bit} of xn is set, else last_modified_x when non-null, else the greatest (string order) non-null last_modified among the group's members, null when there is none")));
                derived.push(json!({"bit": bit, "column": "last_modified"}));
                bit += 1;
            }
            Tr::GroupIds => {
                rules.insert("external_ids".into(), json!("list of {m, p, lit}: an element is lit when lit is non-null, else element p (1-based) of the decoded external_ids of member m (0-based) of the group, see group_members"));
            }
        }
    }
    if bit > 0 {
        rules.insert("xn".into(), json!("bitmask (null = 0) of derived columns whose source value is null although the rule gives a value; bits listed under derived; the stored columns are decoded in the listed column order, then the derived columns in increasing bit order, and each rule reads the decoded values of the columns it names"));
    }
    (rules, derived)
}

fn arrow_columns(path: &std::path::Path, t: Option<&Table>) -> Result<Vec<Value>> {
    let b = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let schema = b.schema().clone();
    let (rules, _) = t.map(columns_of).unwrap_or_default();
    Ok(schema
        .fields()
        .iter()
        .map(|f| {
            let s = t.map(|t| t.code(f.name()));
            let mut v = json!({
                "name": f.name(),
                "type": f.data_type().to_string(),
            });
            if let Some(s) = s {
                v["encoding"] = json!(s.enc.name());
                v["zstd"] = json!(s.level);
            }
            if let Some(r) = rules.get(f.name()) {
                v["rule"] = r.clone();
            }
            v
        })
        .collect())
}

pub fn fragment(o: &Options, tables: &[Table], files: &[Value]) -> Result<Value> {
    let size = |name: &str| -> Value {
        files
            .iter()
            .find(|f| f["file"] == json!(name))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let mut tjson = Map::new();
    for t in tables {
        let names: Vec<String> = (0..o.shards(t.name)).map(|s| o.file(t.name, s)).collect();
        let (_, derived) = columns_of(t);
        let mut v = json!({
            "source": format!("{}/{}/*.parquet", o.source.file_name().unwrap_or_default().to_string_lossy(), t.name),
            "files": names.iter().map(|n| size(n)).collect::<Vec<_>>(),
            "columns": arrow_columns(&o.out.join(&names[0]), Some(t))?,
            "derived": derived,
            "order": "rows sorted by oid ascending; the rows of one person keep their source order. The source splits each table into block files named by the last three characters XYZ of the ORCID iD (XYZ, then XYZ-1, XYZ-2, ... in numeric order of the suffix, rows in file order); which block file held a person and the row order across persons are not kept, so the decoded table equals the source as a set of persons, each with its rows in source order",
        });
        if !t.dropped.is_empty() {
            v["dropped_columns"] = json!(t.dropped);
        }
        if names.len() > 1 {
            v["shards"] = json!(format!(
                "file {}-k.parquet holds the rows with splitmix64(oid) & {} = k",
                t.name,
                SHARDS - 1
            ));
        }
        tjson.insert(t.name.to_owned(), v);
    }
    let mut djson = Map::new();
    for (name, rule) in [
        (
            "work_titles",
            "distinct non-null works.title values sorted by UTF-8 bytes; works.title_id is the 0-based row",
        ),
        (
            "journal_titles",
            "distinct non-null works.journal_title values sorted by UTF-8 bytes; works.journal_id is the 0-based row",
        ),
        (
            "work_external_ids",
            "distinct non-null works.external_ids lists, sorted by their source values (element by element, field by field in source order, null first, strings by UTF-8 bytes, false before true, a shorter list before its extensions); each element encoded with the external_id_element rule; works.ids_id is the 0-based row",
        ),
        (
            "ext_url_templates",
            "url templates (tid 1..n): mode 'V' means url = pre || value || suf, mode 'N' means url = pre || normalized || suf; a url's template is found by cutting the first occurrence of value out of the url (mode 'V') or, when value does not occur, the first occurrence of normalized (mode 'N'); the table keeps the templates used by at least two external-id elements, counted over every element of every row of works, fundings, peer_reviews, research_resources and affiliations, ordered by that count descending and then by (mode, pre, suf) in byte order; at most 65534; an element whose url has no kept template stores it in ux",
        ),
    ] {
        let file = format!("{name}.parquet");
        djson.insert(
            name.to_owned(),
            json!({
                "file": size(&file),
                "rule": rule,
                "columns": arrow_columns(&o.out.join(&file), None)?,
            }),
        );
    }
    let containers = CONTAINERS.join(", ");
    Ok(json!({
        "privacy": "given_names, family_name, credit_name and biography of persons are dropped; the tables person_emails, person_other_names and person_urls are not packed; source_name is null on rows whose source_kind is 'orcid' and assertion_origin_name is null on rows whose assertion_origin_kind is 'orcid'. ORCID iDs, keywords, external ids and countries are kept.",
        "functions": {
            "format_ts": "a timestamp[ms, UTC] written as YYYY-MM-DDTHH:MM:SS.mmmZ with exactly three fraction digits (UTC)",
            "timestamp_string": "a well-formed timestamp string is exactly the format_ts output of some timestamp: 24 characters YYYY-MM-DDTHH:MM:SS.mmmZ naming a valid UTC date and time, so that parsing it and writing it back with format_ts gives the same string; such a source value is stored as a timestamp, every other non-null source value is kept literally in the column's _x column; base_ms(s) is the epoch milliseconds of s when s is a well-formed timestamp string and 0 when s is null or not well-formed",
            "nk": "normalized from nk: 0 null; 1 value; 2 value with A-Z mapped to a-z; 3 nx; 4 'arXiv:' + value; 5 value without its leading 'PMC'; 6 value[0:4] + '-' + value[4:8] (code points); 7 value with every '-' removed; 8 value stripped of leading and trailing U+0020, U+0009, U+000A, U+000C, U+000D, then A-Z mapped to a-z; codes 1, 2, 4..8 apply to a non-null value; nk is never null, and code 5 is stored only for a value that starts with 'PMC'",
        },
        "decoding": "a decoded table has the columns named on the left of the rules plus every stored column without a rule, which is kept as it is; timestamps decode to strings (format_ts or the literal _x value); the source's column order and nullability flags are not part of the release",
        "external_id_element": {
            "fields": "type, value, nk, nx, tr_x, ec, em_x, et_x, ut, ux, rel, xn",
            "decode": "type = type; value = value; normalized = nk rule; normalized_transient = null if xn & 1 else tr_x if non-null else (true if normalized is non-null else null); normalized_error_code = ec; normalized_error_message = null if xn & 2 else em_x if non-null else ('Cannot normalize identifier value ' + type + ':' + value when ec, type and value are non-null, else null); normalized_error_transient = null if xn & 4 else et_x if non-null else (true if ec is non-null else null); url = null if ut = 0, ux if ut = 65535, else pre + part + suf of ext_url_templates row tid = ut, where part is value for mode 'V' and normalized for mode 'N' (url is null when that part is null); relationship = rel; xn null means 0",
        },
        "group_members": "members of a groups row (orcid, section, group, subgroup), in package row order: section 'work' -> works rows with that orcid and group; 'funding' -> fundings; 'research-resource' -> research_resources; distinction, education, employment, invited-position, membership, qualification, service -> affiliations rows with that section and group; 'peer-review' with null subgroup -> peer_reviews rows with that orcid and group, each standing for the single element {type: 'peer-review', value: review_group_id, all other fields null}; 'peer-review' with subgroup s -> peer_reviews rows with that orcid, group and subgroup s and their external_ids",
        "containers": format!("the source table containers is not stored: each person has the rows (orcid, container, path, last_modified) for container in [{containers}] unless containers_x is non-null; path = '/' + orcid + '/' + ('address' for addresses, 'email' for emails, else container); last_modified comes from lm_emails, lm_other_names and lm_researcher_urls for emails, other-names and researcher-urls, and otherwise is the greatest (string order) non-null last_modified among the person's rows of the member table: addresses person_addresses, external-identifiers person_external_ids, keywords person_keywords, fundings fundings, peer-reviews peer_reviews, research-resources research_resources, works works, and affiliations with section distinction, education, employment, invited-position, membership, qualification, service for distinctions, educations, employments, invited-positions, memberships, qualifications, services; null when there is none"),
        "layout": format!("one file per table except {} split into {SHARDS} shards by shard(oid); packing used {BUCKETS} oid ranges internally, which leave no trace in the files", o.sharded.join(", ")),
        "tables": tjson,
        "dictionaries": djson,
        "copied": COPIED.iter().map(|f| json!({"file": size(f), "rule": format!("the extraction output's bytes; in a JSON file {}", crate::pack::portable_rule(&o.roots))})).collect::<Vec<_>>(),
    }))
}
