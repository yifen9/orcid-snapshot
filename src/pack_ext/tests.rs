use super::codec::{
    Elem, Templates, Tpl, de_list, decode_elem, encode_elem, encode_ts, format_ts, mix, nk_decode,
    nk_encode, pack_orcid, ser_list, shard_of, unpack_orcid,
};
use super::dict::{DictBuilder, Lookup};
use super::spec::{self, Table};
use super::transform::{
    Cols, Ctx, DecodeCtx, GElem, GroupSide, Members, PersonSide, Side, add_containers, add_maxima,
    add_members, decode, encode, private_expected, read_raw_elems,
};
use super::write::{Sink, read_parquet, spec as col_spec};
use super::{Options, in_sample, pack, run};
use crate::tables::{self, Row, RowStats, T, Value};
use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_array::{Array, ArrayRef, RecordBatch};
use std::collections::BTreeMap;
use std::sync::Arc;

fn s(v: &str) -> Value {
    Value::Str(v.to_owned())
}

fn u(v: u64) -> Value {
    Value::U(v)
}

fn fixture(t: T, rows: &[Vec<(&str, Value)>]) -> RecordBatch {
    let table = tables::table(t);
    let mut out: Vec<Row> = rows
        .iter()
        .enumerate()
        .map(|(k, kv)| Row {
            seq: k as u64,
            ordinal: 0,
            values: table
                .columns
                .iter()
                .map(|c| {
                    kv.iter()
                        .find(|(n, _)| *n == c.name)
                        .map(|(_, v)| v.clone())
                        .unwrap_or(Value::Null)
                })
                .collect(),
        })
        .collect();
    tables::batch(t, &mut out, &mut RowStats::default()).expect("fixture batch")
}

fn ext(ty: &str, value: &str, normalized: Option<&str>, url: Option<&str>) -> Vec<Value> {
    let o = |x: Option<&str>| x.map_or(Value::Null, s);
    vec![
        s(ty),
        s(value),
        o(normalized),
        if normalized.is_some() {
            Value::Bool(true)
        } else {
            Value::Null
        },
        Value::Null,
        Value::Null,
        Value::Null,
        o(url),
        s("self"),
    ]
}

const A: &str = "0000-0002-1825-0097";
const B: &str = "0000-0001-5109-370X";

fn item(orcid: &str, seg: &str, put: u64) -> Vec<(&'static str, Value)> {
    vec![
        ("orcid", s(orcid)),
        ("put_code", u(put)),
        ("display_index", Value::I(1)),
        ("visibility", s("public")),
        ("path", s(&format!("/{orcid}/{seg}/{put}"))),
        ("created", s("2020-01-02T03:04:05.678Z")),
        ("last_modified", s("2021-01-02T03:04:05.006Z")),
        ("source_kind", s("orcid")),
        ("source_id", s(orcid)),
        ("source_name", s("Jane Q. Person")),
        ("source_orcid_uri", s(&format!("https://orcid.org/{orcid}"))),
        ("source_orcid", s(orcid)),
        ("source_orcid_host", s("orcid.org")),
    ]
}

fn client(mut row: Vec<(&'static str, Value)>) -> Vec<(&'static str, Value)> {
    row.retain(|(n, _)| !n.starts_with("source_"));
    row.extend([
        ("source_kind", s("client")),
        ("source_id", s("APP-1")),
        ("source_name", s("Crossref")),
        ("source_client_uri", s("https://orcid.org/client/APP-1")),
        ("source_client_id", s("APP-1")),
        ("source_client_host", s("orcid.org")),
        ("assertion_origin_kind", s("orcid")),
        ("assertion_origin_id", s(B)),
        ("assertion_origin_name", s("Some Body")),
        ("assertion_origin_orcid", s(B)),
        ("assertion_origin_orcid_host", s("orcid.org")),
        (
            "assertion_origin_orcid_uri",
            s(&format!("https://orcid.org/{B}")),
        ),
    ]);
    row
}

fn set(row: &mut Vec<(&'static str, Value)>, name: &'static str, v: Value) {
    row.retain(|(n, _)| *n != name);
    row.push((name, v));
}

fn table(name: &str) -> Table {
    spec::tables()
        .into_iter()
        .find(|t| t.name == name)
        .expect("table spec")
}

fn through_parquet(t: &Table, b: &RecordBatch) -> RecordBatch {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("t.parquet");
    let specs: Vec<_> = b
        .schema()
        .fields()
        .iter()
        .map(|f| t.code(f.name()))
        .collect();
    let mut sink = Sink::create(&path, b.schema(), &specs, 1).expect("sink");
    sink.push(b.clone()).expect("push");
    sink.finish().expect("finish");
    read_parquet(&path, None).expect("read back")
}

fn assert_decoded(t: &Table, src: &RecordBatch, dec: &Cols, skip: &[&str]) {
    let s = Cols::from_batch(src);
    for name in s.names() {
        if skip.contains(&name.as_str()) || t.dropped.contains(&name.as_str()) {
            continue;
        }
        let expected: ArrayRef = if name.ends_with("_name") && name != "org_name" {
            let kind = s.text(&name.replace("_name", "_kind")).expect("kind");
            private_expected(kind, s.text(name).expect("name"))
        } else {
            s.get(name).expect("source").clone()
        };
        let got = dec.get(name).unwrap_or_else(|_| panic!("decoded {name}"));
        assert_eq!(expected.as_ref(), got.as_ref(), "{}.{name}", t.name);
    }
}

fn templates() -> Templates {
    Templates::new(vec![Tpl {
        mode: b'V',
        pre: "https://doi.org/".to_owned(),
        suf: String::new(),
    }])
}

fn none_ctx(t: &Templates) -> Ctx<'_> {
    Ctx {
        templates: t,
        titles: None,
        journals: None,
        lists: None,
    }
}

#[test]
fn orcid_codes_round_trip_including_the_x_check_digit() {
    for o in [A, B, "0009-0000-0000-0001"] {
        let code = pack_orcid(o).expect("well formed");
        assert_eq!(unpack_orcid(code), o);
    }
    assert_eq!(pack_orcid(B).map(|c| c % 16), Some(10));
    assert_eq!(pack_orcid("0000-0002-1825-0097"), Some(21_825_009 * 16 + 7));
}

#[test]
fn malformed_orcids_and_lowercase_check_digits_are_not_packed() {
    for bad in [
        "0000-0001-5109-370x",
        "0000000215090097",
        "0000-0002-1825-009",
        "0000-0002-1825-00977",
        "a000-0002-1825-0097",
    ] {
        assert_eq!(pack_orcid(bad), None, "{bad}");
    }
}

#[test]
fn shards_follow_splitmix64_of_the_orcid_code() {
    assert_eq!(mix(0), 0xE220_A839_7B1D_CDAF);
    let code = pack_orcid(A).expect("code");
    assert_eq!(shard_of(code, 8), (mix(code) & 7) as usize);
    assert_eq!(shard_of(code, 1), 0);
}

#[test]
fn timestamps_round_trip_and_odd_strings_stay_literal() {
    for t in [
        "2020-01-02T03:04:05.678Z",
        "1969-12-31T23:59:59.999Z",
        "2000-02-29T00:00:00.000Z",
    ] {
        let ms = encode_ts(t).expect("well formed");
        assert_eq!(format_ts(ms), t);
    }
    for t in [
        "2020-02-30T00:00:00.000Z",
        "2020-01-02T03:04:05Z",
        "2020-01-02 03:04:05.678Z",
    ] {
        assert_eq!(encode_ts(t), None, "{t}");
    }
}

#[test]
fn every_normalization_code_round_trips() {
    for (v, n) in [
        ("10.1/ABC", "10.1/ABC"),
        ("10.1/ABC", "10.1/abc"),
        ("2101.00001", "arXiv:2101.00001"),
        ("PMC12345", "12345"),
        ("12345678", "1234-5678"),
        ("1234-5678", "12345678"),
        (" 10.1/X ", "10.1/x"),
        ("abc", "something else"),
    ] {
        let (k, nx) = nk_encode(Some(v), Some(n));
        assert_eq!(
            nk_decode(k, Some(v), nx.as_deref()).as_deref(),
            Some(n),
            "{v} {n} {k}"
        );
    }
    assert_eq!(nk_encode(Some("x"), None), (0, None));
}

#[test]
fn external_id_elements_round_trip_through_templates_and_exceptions() {
    let t = templates();
    let elems = [
        Elem {
            ty: Some("doi".into()),
            value: Some("10.1/x".into()),
            normalized: Some("10.1/x".into()),
            tr: Some(true),
            url: Some("https://doi.org/10.1/x".into()),
            rel: Some("self".into()),
            ..Elem::default()
        },
        Elem {
            ty: Some("eid".into()),
            value: Some("2-s2".into()),
            normalized: Some("2-s2".into()),
            tr: None,
            ec: Some("E".into()),
            em: None,
            et: Some(false),
            url: Some("http://elsewhere/".into()),
            ..Elem::default()
        },
        Elem {
            ty: Some("isbn".into()),
            value: Some("x".into()),
            ec: Some("E".into()),
            em: Some("Cannot normalize identifier value isbn:x".into()),
            et: Some(true),
            ..Elem::default()
        },
    ];
    for e in &elems {
        assert_eq!(&decode_elem(&encode_elem(e, &t), &t), e);
    }
    let x = encode_elem(&elems[0], &t);
    assert_eq!((x.nk, x.ut, x.tr_x, x.ux), (1, 1, None, None));
    let y = encode_elem(&elems[1], &t);
    assert_eq!((y.xn, y.ut), (3, u16::MAX));
}

#[test]
fn serialized_lists_round_trip_and_sort_like_their_values() {
    let a = vec![Elem {
        ty: Some("doi".into()),
        value: Some("a\0b".into()),
        ..Elem::default()
    }];
    let b = vec![Elem {
        ty: Some("doi".into()),
        value: Some("ab".into()),
        ..Elem::default()
    }];
    assert_eq!(de_list(&ser_list(&a)), Some(a.clone()));
    assert_eq!(de_list(&ser_list(&[])), Some(Vec::new()));
    assert!(ser_list(&[]) < ser_list(&a));
    assert!(ser_list(&a) < ser_list(&b));
}

#[test]
fn item_tables_round_trip_with_exceptions_and_drop_orcid_source_names() {
    let t = table("affiliations");
    let mut odd = client(item(B, "education", 9));
    set(&mut odd, "section", s("education"));
    set(&mut odd, "group", u(1));
    set(&mut odd, "path", s("/elsewhere"));
    set(&mut odd, "created", s("2020-02-30T00:00:00.000Z"));
    set(&mut odd, "start_year", u(999));
    set(&mut odd, "start_year_raw", s("0999"));
    set(&mut odd, "start_month", u(3));
    set(&mut odd, "start_month_raw", s("3"));
    set(&mut odd, "start_day", u(4));
    set(
        &mut odd,
        "external_ids",
        Value::List(vec![ext(
            "doi",
            "10.1/x",
            Some("10.1/x"),
            Some("https://doi.org/10.1/x"),
        )]),
    );
    let mut plain = item(A, "employment", 5);
    set(&mut plain, "section", s("employment"));
    set(&mut plain, "group", u(0));
    set(&mut plain, "start_year", u(2001));
    set(&mut plain, "start_year_raw", s("2001"));
    set(&mut plain, "external_ids", Value::List(Vec::new()));
    let src = fixture(T::Affiliations, &[plain, odd]);
    let tp = templates();
    let enc = through_parquet(
        &t,
        &encode(&t, &src, &none_ctx(&tp), &Side::None).expect("encode"),
    );
    let names: Vec<String> = enc
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert!(names.contains(&"oid".to_owned()) && !names.contains(&"orcid".to_owned()));
    let source_name = enc.column_by_name("source_name").expect("source_name");
    assert_eq!(source_name.null_count(), 1);
    let dctx = DecodeCtx {
        templates: &tp,
        journals: None,
    };
    let dec = decode(&t, &enc, &dctx, &Side::None).expect("decode");
    assert_decoded(&t, &src, &dec.cols, &[]);
}

#[test]
fn persons_round_trip_with_derived_containers_and_without_names() {
    let t = table("persons");
    let person = |o: &str| -> Vec<(&'static str, Value)> {
        vec![
            ("orcid", s(o)),
            ("path", s(&format!("/{o}"))),
            ("orcid_uri", s(&format!("https://orcid.org/{o}"))),
            ("orcid_host", s("orcid.org")),
            ("person_path", s(&format!("/{o}/person"))),
            ("given_names", s("Jane")),
            ("family_name", s("Person")),
            ("credit_name", s("J. Person")),
            ("biography", s("I study things.")),
            ("name_created", s("2019-01-01T00:00:00.000Z")),
            ("name_last_modified", s("2019-01-02T00:00:00.000Z")),
            ("name_path", s(o)),
            ("submission_date", s("2018-01-01T00:00:00.000Z")),
            ("last_modified_date", s("2022-01-01T00:00:00.000Z")),
            ("activities_path", s(&format!("/{o}/activities"))),
            ("activities_last_modified", s("2022-01-01T00:00:00.001Z")),
            ("n_works", u(1)),
        ]
        .into_iter()
        .chain(crate::tables::COUNTS.iter().skip(1).map(|c| (*c, u(0))))
        .collect()
    };
    let mut odd = person(B);
    set(&mut odd, "orcid_host", s("prod.orcid.org"));
    set(
        &mut odd,
        "orcid_uri",
        s(&format!("https://prod.orcid.org/{B}")),
    );
    let src = fixture(T::Persons, &[person(A), odd]);
    let works = fixture(
        T::Works,
        &[{
            let mut w = item(A, "work", 1);
            set(&mut w, "group", u(0));
            w
        }],
    );
    let mut containers = Vec::new();
    for o in [A, B] {
        for c in spec::CONTAINERS {
            let lm = match (o, c) {
                (A, "works") => Some("2021-01-02T03:04:05.006Z"),
                (_, "emails") => Some("2017-05-05T05:05:05.555Z"),
                (B, "keywords") => Some("2016-01-01T00:00:00.000Z"),
                _ => None,
            };
            containers.push(vec![
                ("orcid", s(o)),
                ("container", s(c)),
                ("path", s(&spec::container_path(o, c))),
                ("last_modified", lm.map_or(Value::Null, s)),
            ]);
        }
    }
    let containers = fixture(T::Containers, &containers);
    let mut side = PersonSide::default();
    add_containers(&mut side, &Cols::from_batch(&containers)).expect("containers");
    add_maxima(&mut side, "works", &Cols::from_batch(&works)).expect("maxima");
    let tp = templates();
    let enc = through_parquet(
        &t,
        &encode(&t, &src, &none_ctx(&tp), &Side::Persons(side)).expect("encode"),
    );
    for gone in ["given_names", "family_name", "credit_name", "biography"] {
        assert!(enc.column_by_name(gone).is_none(), "{gone}");
    }
    let literal = enc.column_by_name("containers_x").expect("containers_x");
    assert_eq!(literal.null_count(), 1);
    let mut dside = PersonSide::default();
    add_maxima(&mut dside, "works", &Cols::from_batch(&works)).expect("maxima");
    let dctx = DecodeCtx {
        templates: &tp,
        journals: None,
    };
    let dec = decode(&t, &enc, &dctx, &Side::Persons(dside)).expect("decode");
    assert_decoded(&t, &src, &dec.cols, &[]);
    let got = dec.containers.expect("containers decoded");
    assert_decoded(&Table::plain("containers"), &containers, &got, &[]);
}

fn dictionary(dir: &std::path::Path, values: Vec<Vec<u8>>) -> (Lookup, Vec<Vec<u8>>) {
    let b = DictBuilder::new(dir).expect("dict");
    b.add(values).expect("add");
    let mut out = Vec::new();
    let lookup = b
        .seal()
        .expect("seal")
        .finish(|v| {
            out.push(v.to_vec());
            Ok(())
        })
        .expect("finish");
    (lookup, out)
}

#[test]
fn works_and_groups_round_trip_through_dictionaries_and_member_references() {
    let dir = tempfile::tempdir().expect("temp dir");
    let doi = |v: &str| ext("doi", v, Some(v), Some(&format!("https://doi.org/{v}")));
    let mut w1 = item(A, "work", 1);
    set(&mut w1, "group", u(0));
    set(&mut w1, "title", s("Beta"));
    set(&mut w1, "journal_title", s("J"));
    set(&mut w1, "url", s("https://doi.org/10.1/b"));
    set(
        &mut w1,
        "external_ids",
        Value::List(vec![doi("10.1/a"), doi("10.1/b")]),
    );
    let mut w2 = client(item(A, "work", 2));
    set(&mut w2, "group", u(0));
    set(&mut w2, "title", s("Alpha"));
    set(&mut w2, "url", s("http://other"));
    set(&mut w2, "external_ids", Value::List(vec![doi("10.1/b")]));
    let mut w3 = item(B, "work", 3);
    set(&mut w3, "group", u(0));
    set(&mut w3, "title", s("Beta"));
    let works = fixture(T::Works, &[w1, w2, w3]);
    let rows = read_raw_elems(works.column_by_name("external_ids").expect("ids")).expect("elems");
    let titles = ["Beta", "Alpha", "Beta"]
        .map(|x| x.as_bytes().to_vec())
        .to_vec();
    let (tl, tv) = dictionary(&dir.path().join("t"), titles);
    let (jl, jv) = dictionary(&dir.path().join("j"), vec![b"J".to_vec()]);
    let (ll, lv) = dictionary(
        &dir.path().join("l"),
        rows.iter().flatten().map(|l| ser_list(l)).collect(),
    );
    assert_eq!(tv, vec![b"Alpha".to_vec(), b"Beta".to_vec()]);
    let tp = templates();
    let ctx = Ctx {
        templates: &tp,
        titles: Some(&tl),
        journals: Some(&jl),
        lists: Some(&ll),
    };
    let wt = table("works");
    let enc = through_parquet(
        &wt,
        &encode(&wt, &works, &ctx, &Side::None).expect("encode works"),
    );
    let journals: Vec<String> = jv
        .iter()
        .map(|b| String::from_utf8(b.clone()).expect("utf8"))
        .collect();
    let dctx = DecodeCtx {
        templates: &tp,
        journals: Some(&journals),
    };
    let dec = decode(&wt, &enc, &dctx, &Side::None).expect("decode works");
    assert_decoded(&wt, &works, &dec.cols, &["title", "external_ids", "url"]);
    let tid = dec
        .cols
        .get("title_id")
        .expect("title_id")
        .as_primitive::<UInt32Type>();
    let ids = dec
        .cols
        .get("ids_id")
        .expect("ids_id")
        .as_primitive::<UInt32Type>();
    let src_titles = works
        .column_by_name("title")
        .expect("title")
        .as_string::<i32>();
    for i in 0..3 {
        assert_eq!(tv[tid.value(i) as usize], src_titles.value(i).as_bytes());
        match &rows[i] {
            Some(l) => assert_eq!(de_list(&lv[ids.value(i) as usize]).as_ref(), Some(l)),
            None => assert!(ids.is_null(i)),
        }
    }
    let k = dec
        .cols
        .get("url_k")
        .expect("url_k")
        .as_primitive::<arrow_array::types::UInt8Type>();
    let put = works
        .column_by_name("put_code")
        .expect("put_code")
        .as_primitive::<arrow_array::types::UInt64Type>();
    for i in 0..3 {
        let want = match put.value(i) {
            1 => Some(2),
            _ => None,
        };
        assert_eq!(
            k.is_valid(i).then(|| k.value(i)),
            want,
            "put code {}",
            put.value(i)
        );
    }

    let group = |o: &str, ids: Vec<Vec<Value>>| -> Vec<(&'static str, Value)> {
        vec![
            ("orcid", s(o)),
            ("section", s("work")),
            ("group", u(0)),
            ("last_modified", s("2021-01-02T03:04:05.006Z")),
            ("external_ids", Value::List(ids)),
        ]
    };
    let gsrc = fixture(
        T::Groups,
        &[
            group(
                A,
                vec![doi("10.1/b"), doi("10.1/a"), ext("isbn", "1", None, None)],
            ),
            group(B, Vec::new()),
        ],
    );
    let mut side = GroupSide::default();
    add_members(&mut side, "works", &Cols::from_batch(&works)).expect("members");
    let gt = table("groups");
    let genc = through_parquet(
        &gt,
        &encode(&gt, &gsrc, &ctx, &Side::Groups(side)).expect("encode groups"),
    );
    let mut dside = GroupSide::default();
    add_members(&mut dside, "works", &dec.cols).expect("decoded members");
    assert!(
        dside
            .members
            .values()
            .flatten()
            .all(|m| matches!(m.elems, Members::Dict(_)))
    );
    let gdec = decode(&gt, &genc, &dctx, &Side::Groups(dside)).expect("decode groups");
    assert_decoded(&gt, &gsrc, &gdec.cols, &["external_ids"]);
    let resolved: Vec<Option<Vec<Elem>>> = gdec
        .groups
        .expect("group elements")
        .into_iter()
        .map(|r| {
            r.map(|l| {
                l.into_iter()
                    .map(|g| match g {
                        GElem::Known(e) => e,
                        GElem::Deferred(id, p) => {
                            de_list(&lv[id as usize]).expect("list")[usize::from(p) - 1].clone()
                        }
                        GElem::Broken => panic!("broken reference"),
                    })
                    .collect()
            })
        })
        .collect();
    assert_eq!(
        resolved,
        read_raw_elems(gsrc.column_by_name("external_ids").expect("ids")).expect("elems")
    );
}

#[test]
fn unavailable_messages_hide_the_orcid_and_come_back() {
    let t = table("unavailable");
    let msg = format!("{A} is locked; ask {A}");
    let src = fixture(
        T::Unavailable,
        &[vec![
            ("orcid", s(A)),
            ("response_code", u(409)),
            ("developer_message", s(&msg)),
            ("error_code", u(9018)),
        ]],
    );
    let tp = templates();
    let enc = through_parquet(
        &t,
        &encode(&t, &src, &none_ctx(&tp), &Side::None).expect("encode"),
    );
    let hidden = enc.column_by_name("developer_message_t").expect("t");
    assert!(!hidden.as_string::<i32>().value(0).contains(A));
    let dctx = DecodeCtx {
        templates: &tp,
        journals: None,
    };
    let dec = decode(&t, &enc, &dctx, &Side::None).expect("decode");
    assert_decoded(&t, &src, &dec.cols, &[]);
}

#[test]
fn the_writer_accepts_every_encoding_it_is_given() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut cols = Cols::new(4);
    cols.push(
        "a",
        Arc::new(arrow_array::UInt64Array::from(vec![1, 2, 3, 4])),
    );
    cols.push(
        "b",
        Arc::new(arrow_array::UInt32Array::from(vec![
            Some(1),
            None,
            Some(3),
            Some(4),
        ])),
    );
    cols.push(
        "c",
        Arc::new(arrow_array::BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
        ])),
    );
    cols.push(
        "d",
        Arc::new(arrow_array::StringArray::from(vec![
            Some("x"),
            Some("xy"),
            None,
            Some("xyz"),
        ])),
    );
    cols.push(
        "e",
        Arc::new(arrow_array::StringArray::from(vec![
            Some("x"),
            Some("xy"),
            None,
            Some("xyz"),
        ])),
    );
    cols.push(
        "f",
        Arc::new(arrow_array::Int64Array::from(vec![-1, 0, 1, 2])),
    );
    cols.push(
        "g",
        Arc::new(arrow_array::UInt8Array::from(vec![1, 2, 3, 4])),
    );
    let b = cols.batch().expect("batch");
    let specs = [
        ("a", "T22"),
        ("b", "B19"),
        ("c", "R19"),
        ("d", "A22"),
        ("e", "L19"),
        ("f", "P19"),
        ("g", "D19"),
    ]
    .map(|(n, c)| col_spec(n, c));
    let path = dir.path().join("x.parquet");
    let mut sink = Sink::create(&path, b.schema(), &specs, 1).expect("sink");
    sink.push(b.clone()).expect("push");
    assert_eq!(sink.finish().expect("finish").0, 4);
    let back = read_parquet(&path, None).expect("read");
    for (i, name) in ["a", "b", "c", "d", "e", "f", "g"].iter().enumerate() {
        assert_eq!(b.column(i).as_ref(), back.column(i).as_ref(), "{name}");
    }
    let mut seen = BTreeMap::new();
    seen.insert("rows", back.num_rows());
    assert_eq!(seen["rows"], 4);
}

#[test]
fn a_person_without_container_rows_is_not_mistaken_for_the_standard_seventeen() {
    let t = table("persons");
    let src = fixture(
        T::Persons,
        &[vec![
            ("orcid", s(A)),
            ("path", s(&format!("/{A}"))),
            ("orcid_uri", s(&format!("https://orcid.org/{A}"))),
            ("orcid_host", s("orcid.org")),
            ("person_path", s(&format!("/{A}/person"))),
            ("activities_path", s(&format!("/{A}/activities"))),
        ]
        .into_iter()
        .chain(crate::tables::COUNTS.iter().map(|c| (*c, u(0))))
        .collect::<Vec<_>>()],
    );
    let tp = templates();
    let enc = through_parquet(
        &t,
        &encode(
            &t,
            &src,
            &none_ctx(&tp),
            &Side::Persons(PersonSide::default()),
        )
        .expect("encode"),
    );
    assert_eq!(
        enc.column_by_name("containers_x")
            .expect("containers_x")
            .null_count(),
        0
    );
    let dctx = DecodeCtx {
        templates: &tp,
        journals: None,
    };
    let dec = decode(&t, &enc, &dctx, &Side::Persons(PersonSide::default())).expect("decode");
    assert_decoded(&t, &src, &dec.cols, &[]);
    assert_eq!(dec.containers.expect("containers").rows, 0);
}

#[test]
fn the_sample_keeps_one_in_sixty_four_codes_by_the_top_bits_so_every_shard_is_represented() {
    let codes: Vec<u64> = (0..1u64 << 16).map(|k| k * 16 + 7).collect();
    let kept: Vec<u64> = codes.iter().copied().filter(|&c| in_sample(c)).collect();
    assert!(kept.iter().all(|&c| mix(c) >> 58 == 0));
    let share = kept.len() as f64 / codes.len() as f64;
    assert!((share - 1.0 / 64.0).abs() < 1.0 / 256.0, "{share}");
    let shards: std::collections::BTreeSet<usize> = kept.iter().map(|&c| shard_of(c, 8)).collect();
    assert_eq!(shards.len(), 8);
}

const SOURCE_TABLES: [(&str, T); 12] = [
    ("persons", T::Persons),
    ("containers", T::Containers),
    ("works", T::Works),
    ("affiliations", T::Affiliations),
    ("fundings", T::Fundings),
    ("peer_reviews", T::PeerReviews),
    ("research_resources", T::ResearchResources),
    ("person_addresses", T::Addresses),
    ("person_external_ids", T::ExternalIds),
    ("person_keywords", T::Keywords),
    ("groups", T::Groups),
    ("unavailable", T::Unavailable),
];

fn write_source(dir: &std::path::Path, name: &str, b: &RecordBatch) {
    std::fs::create_dir_all(dir.join(name)).expect("table dir");
    let file = std::fs::File::create(dir.join(name).join("000.parquet")).expect("create");
    let mut w = parquet::arrow::ArrowWriter::try_new(file, b.schema(), None).expect("writer");
    w.write(b).expect("write");
    w.close().expect("close");
}

fn tiny_release(dir: &std::path::Path) {
    let doi = |v: &str| ext("doi", v, Some(v), Some(&format!("https://doi.org/{v}")));
    let mut rows: BTreeMap<&str, Vec<Vec<(&'static str, Value)>>> = BTreeMap::new();
    for (k, o) in [A, B].iter().enumerate() {
        let mut person = vec![
            ("orcid", s(o)),
            ("path", s(&format!("/{o}"))),
            ("orcid_uri", s(&format!("https://orcid.org/{o}"))),
            ("orcid_host", s("orcid.org")),
            ("person_path", s(&format!("/{o}/person"))),
            ("given_names", s("Jane")),
            ("biography", s("Hello.")),
            ("submission_date", s("2018-01-01T00:00:00.000Z")),
            ("last_modified_date", s("2022-01-01T00:00:00.000Z")),
            ("activities_path", s(&format!("/{o}/activities"))),
        ];
        person.extend(crate::tables::COUNTS.iter().map(|c| (*c, u(1))));
        rows.entry("persons").or_default().push(person);
        let mut w = item(o, "work", 10 + k as u64);
        set(&mut w, "group", u(0));
        set(&mut w, "title", s(if k == 0 { "Beta" } else { "Alpha" }));
        set(&mut w, "journal_title", s("J"));
        set(&mut w, "url", s("https://doi.org/10.1/a"));
        set(
            &mut w,
            "external_ids",
            Value::List(vec![doi("10.1/a"), doi(&format!("10.1/{k}"))]),
        );
        rows.entry("works").or_default().push(w);
        let mut f = client(item(o, "funding", 20 + k as u64));
        set(&mut f, "group", u(0));
        set(&mut f, "title", s("Grant"));
        set(&mut f, "external_ids", Value::List(vec![doi("10.1/a")]));
        rows.entry("fundings").or_default().push(f);
        let mut kw = item(o, "keywords", 30 + k as u64);
        set(&mut kw, "content", s("graphs"));
        rows.entry("person_keywords").or_default().push(kw);
        rows.entry("groups").or_default().push(vec![
            ("orcid", s(o)),
            ("section", s("work")),
            ("group", u(0)),
            ("last_modified", s("2021-01-02T03:04:05.006Z")),
            ("external_ids", Value::List(vec![doi("10.1/a")])),
        ]);
        for c in spec::CONTAINERS {
            let lm = match c {
                "works" | "fundings" | "keywords" => Some("2021-01-02T03:04:05.006Z"),
                _ => None,
            };
            rows.entry("containers").or_default().push(vec![
                ("orcid", s(o)),
                ("container", s(c)),
                ("path", s(&spec::container_path(o, c))),
                ("last_modified", lm.map_or(Value::Null, s)),
            ]);
        }
    }
    for (name, t) in SOURCE_TABLES {
        let b = fixture(t, rows.get(name).map_or(&[][..], Vec::as_slice));
        write_source(dir, name, &b);
    }
    let errors = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("member", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("error", arrow_schema::DataType::Utf8, false),
        ])),
        vec![
            Arc::new(arrow_array::StringArray::from(Vec::<&str>::new())),
            Arc::new(arrow_array::StringArray::from(Vec::<&str>::new())),
        ],
    )
    .expect("errors");
    let file = std::fs::File::create(dir.join("errors.parquet")).expect("errors file");
    let mut w = parquet::arrow::ArrowWriter::try_new(file, errors.schema(), None).expect("w");
    w.write(&errors).expect("write");
    w.close().expect("close");
    std::fs::write(dir.join("audit.json"), b"{}\n").expect("audit");
    std::fs::write(dir.join("extract-summary.json"), b"{\"blocks\": 1}\n").expect("summary");
}

fn outputs(dir: &std::path::Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .expect("out dir")
        .map(|e| {
            let p = e.expect("entry").path();
            (
                p.file_name().expect("name").to_string_lossy().into_owned(),
                std::fs::read(&p).expect("read"),
            )
        })
        .collect()
}

#[test]
fn a_rerun_skips_complete_files_and_rebuilds_missing_ones_byte_for_byte() {
    let dir = tempfile::tempdir().expect("temp dir");
    let source = dir.path().join("source");
    tiny_release(&source);
    let o = Options {
        source,
        out: dir.path().join("out"),
        spill: dir.path().join("spill"),
        sharded: vec!["works".to_owned()],
        sample: false,
    };
    let log_path = dir.path().join("log");
    let report_path = dir.path().join("report.json");
    let verified = || -> serde_json::Value {
        run(&o, true, &report_path, &log_path).expect("verify");
        assert!(!o.spill.exists());
        serde_json::from_slice::<serde_json::Value>(&std::fs::read(&report_path).expect("report"))
            .expect("json")["verify"]
            .clone()
    };
    let log = crate::io::Log::open(&log_path).expect("log");
    pack(&o, &log).expect("first pack");
    let first = outputs(&o.out);
    assert!(first.contains_key("works-7.parquet") && first.contains_key("persons.parquet"));
    assert!(!first.keys().any(|k| k.ends_with(".tmp")));
    assert!(!o.spill.join("encoded").exists());
    let report = verified();
    assert_eq!(report["ok"], serde_json::json!(true), "{report:#}");
    assert_eq!(
        report["tables"]["persons"]["rows_source"],
        serde_json::json!(2)
    );
    let stand_in = first["unavailable.parquet"].clone();
    std::fs::write(o.out.join("person_keywords.parquet"), &stand_in).expect("stand-in");
    for gone in ["work_titles.parquet", "fundings.parquet", "works-3.parquet"] {
        std::fs::remove_file(o.out.join(gone)).expect("remove");
    }
    pack(&o, &log).expect("second pack");
    let second = outputs(&o.out);
    assert_eq!(second["person_keywords.parquet"], stand_in);
    for (name, bytes) in &first {
        if name != "person_keywords.parquet" && name != "schema.json" {
            assert_eq!(&second[name], bytes, "{name}");
        }
    }
    std::fs::write(
        o.out.join("person_keywords.parquet"),
        &first["person_keywords.parquet"],
    )
    .expect("restore");
    pack(&o, &log).expect("third pack");
    assert_eq!(outputs(&o.out), first);
    let again = verified();
    assert_eq!(again["ok"], serde_json::json!(true), "{again:#}");
}
