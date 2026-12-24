use super::forms::Parser;
use super::org::{
    CandRuns, Cands, P, cand_runs, coalesce, coded, codes_of, distribute, keys, list_texts,
    load_cands, null_equal, ror_codes, ror_ids, ror_lists, ror_text, subset, texts_of,
};
use super::topic::{Trow, Vectors, permutation, segment};
use super::union::{Pw, Sums, distinct_persons, distinct_years, topic_counts, work_attrs};
use super::*;
use crate::evidence::decode;
use crate::mention::mix;

fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = mix(x);
            let m = (x >> 11) as f64 / (1u64 << 53) as f64;
            let e = ((x & 63) as i32) - 48;
            m * 2f64.powi(e)
        })
        .collect()
}

fn dist(n: usize, seed: u64) -> Vec<f64> {
    let v = values(n, seed);
    let s: f64 = v.iter().sum();
    v.iter().map(|x| x / s).collect()
}

#[test]
fn rounding_keeps_fourteen_mantissa_bits_within_the_relative_bound() {
    for x in values(1 << 16, 7) {
        let r = r14(x);
        assert_eq!(r.to_bits() & 0x1FF, 0, "{x}");
        assert!((f64::from(r) - x).abs() <= BOUND * x.abs(), "{x} {r}");
    }
    assert_eq!(r14(0.0), 0.0);
    assert_eq!(r14(1.0), 1.0);
    let tie = f32::from_bits(0x3F80_0100);
    assert_eq!(r14(f64::from(tie)).to_bits(), 0x3F80_0000);
    let up = f32::from_bits(0x3F80_0300);
    assert_eq!(r14(f64::from(up)).to_bits(), 0x3F80_0400);
}

#[test]
fn rounding_twice_changes_nothing() {
    for x in values(1 << 12, 9) {
        let r = r14(x);
        assert_eq!(r14(f64::from(r)).to_bits(), r.to_bits());
    }
}

#[test]
fn the_remainder_keeps_every_distribution_at_one_and_never_negative_clamping_only_rounding_overshoot()
 {
    for seed in 0..256 {
        let d = dist(1 + (seed as usize % 32), seed);
        let (last, head) = d.split_last().unwrap_or((&0.0, &[]));
        let rounded: Vec<f32> = head.iter().map(|&x| r14(x)).collect();
        let other = rest(rounded.iter().map(|&x| f64::from(x)).sum());
        assert!(other >= 0.0);
        let total: f64 = rounded.iter().map(|&x| f64::from(x)).sum::<f64>() + f64::from(other);
        let eps = 1.0 / (1u64 << 23) as f64;
        if other > 0.0 {
            assert!((total - 1.0).abs() <= eps, "{total}");
        } else {
            assert!(total - 1.0 <= BOUND && total - 1.0 >= -eps, "{total}");
        }
        assert!((f64::from(other) - last).abs() <= BOUND, "{other} {last}");
    }
}

#[test]
fn orcid_codes_round_trip_and_pick_one_of_eight_shards() {
    for text in [
        "0000-0002-1825-0097",
        "0000-0001-5109-3700",
        "0000-0002-1694-233X",
        "0000-0000-0000-0000",
    ] {
        let c = code(text).unwrap_or(NONE);
        assert_eq!(decode(c), text);
        assert!(shard(c) < SHARDS);
    }
    assert!(code("0000-0002-1825-009").is_err());
}

fn cand_batch(rows: &[(&str, u64, [Option<f32>; 4])]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("orcid", DataType::Utf8, false),
        Field::new("table", DataType::Utf8, false),
        Field::new("put_code", DataType::UInt64, true),
        Field::new("host_index", DataType::UInt16, true),
        Field::new("p", DataType::Float32, false),
        Field::new("p_internal", DataType::Float32, false),
        Field::new("p_masked", DataType::Float32, true),
        Field::new("p_masked_internal", DataType::Float32, true),
    ]));
    let col = |k: usize| f32a(rows.iter().map(|r| r.2[k]).collect());
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec!["affiliations"; rows.len()])),
            u64a(rows.iter().map(|r| Some(r.1)).collect()),
            u16a(vec![None; rows.len()]),
            col(0),
            col(1),
            col(2),
            col(3),
        ],
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

type MentionRow<'a> = (&'a str, u64, u8, Option<f32>, [Option<f32>; 4]);

fn mention_batch(rows: &[MentionRow]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("orcid", DataType::Utf8, false),
        Field::new("table", DataType::Utf8, false),
        Field::new("put_code", DataType::UInt64, true),
        Field::new("host_index", DataType::UInt16, true),
        Field::new("n_candidates", DataType::UInt8, false),
        Field::new("own_trust", DataType::Float32, true),
        Field::new("p_none", DataType::Float32, true),
        Field::new("p_none_internal", DataType::Float32, true),
        Field::new("p_none_masked", DataType::Float32, true),
        Field::new("p_none_masked_internal", DataType::Float32, true),
    ]));
    let col = |k: usize| f32a(rows.iter().map(|r| r.4[k]).collect());
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec!["affiliations"; rows.len()])),
            u64a(rows.iter().map(|r| Some(r.1)).collect()),
            u16a(vec![None; rows.len()]),
            u8a(rows.iter().map(|r| Some(r.2)).collect()),
            f32a(rows.iter().map(|r| r.3).collect()),
            col(0),
            col(1),
            col(2),
            col(3),
        ],
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn dropped_candidates_are_exactly_those_below_the_threshold_and_their_mass_enters_other() {
    let a = "0000-0002-1825-0097";
    let tiny = DROP / 4.0;
    let step = 1.0 / 4096.0;
    let m = mention_batch(&[
        (
            a,
            1,
            3,
            Some(0.5),
            [Some(0.25), Some(0.25), Some(0.125), Some(0.125)],
        ),
        (a, 2, 0, None, [Some(1.0), Some(1.0), None, None]),
        (a, 3, 2, None, [Some(0.5), Some(0.5), None, None]),
    ]);
    let c = cand_batch(&[
        (a, 1, [Some(0.75 - step), Some(0.5), Some(0.875), Some(0.5)]),
        (
            a,
            1,
            [Some(tiny), Some(0.25 - tiny), Some(tiny), Some(0.375)],
        ),
        (a, 1, [Some(tiny), Some(tiny), Some(0.0), Some(0.0)]),
        (a, 3, [Some(tiny), Some(tiny), None, None]),
        (a, 3, [Some(0.5 - step), Some(0.5 - step), None, None]),
    ]);
    let s = shard(code(a).unwrap_or(0));
    let (runs, keep) = cand_runs(&c, s).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        keep.iter().map(|x| x == Some(true)).collect::<Vec<_>>(),
        [true, true, false, false, true]
    );
    assert_eq!(runs.len(), 2);
    assert_eq!((runs[0].total, runs[0].kept), (3, 2));
    let cands = Cands {
        runs,
        rows: filter(&c, &keep).unwrap_or_else(|e| panic!("{e}")),
    };
    let k = keys(&m).unwrap_or_default();
    let d = distribute(&m, &k, &cands).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d.n_kept, [2, 0, 1]);
    assert_eq!(d.labelled, [true, false, false]);
    let other0 = d.other[0][0].unwrap_or(f32::NAN);
    assert!((f64::from(other0) - f64::from(step - tiny)).abs() < 1e-9);
    assert_eq!(d.other[2][1], None);
    assert!((f64::from(d.other[0][2].unwrap_or(f32::NAN)) - f64::from(step)).abs() < 1e-9);
    for v in 0..4 {
        let mut row = 0;
        for i in 0..3 {
            let n = d.n_kept[i] as usize;
            let s: f64 = (row..row + n)
                .map(|j| f64::from(d.cand[v][j].unwrap_or(0.0)))
                .sum();
            row += n;
            if let (Some(a), Some(b)) = (d.none[v][i], d.other[v][i]) {
                assert!((s + f64::from(a) + f64::from(b) - 1.0).abs() <= SUM);
                assert!(b >= 0.0);
            }
        }
    }
}

#[test]
fn candidate_runs_taken_in_pieces_equal_the_runs_read_whole() {
    let ids = [
        "0000-0002-1825-0097",
        "0000-0001-5109-3700",
        "0000-0002-1694-233X",
        "0000-0000-0000-0000",
    ];
    let tiny = DROP / 4.0;
    let mut rows = Vec::new();
    for (k, put, n) in [
        (0, 1, 3),
        (1, 1, 2),
        (0, 1, 1),
        (2, 2, 2),
        (0, 3, 4),
        (3, 1, 1),
        (1, 4, 5),
        (0, 3, 1),
        (2, 5, 3),
    ] {
        for j in 0..n {
            let p = if (k + put as usize + j).is_multiple_of(3) {
                tiny
            } else {
                0.25
            };
            rows.push((ids[k], put, [Some(p), Some(p), None, None]));
        }
    }
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let path = dir.path().join("c.parquet");
    let b = cand_batch(&rows);
    let props = parquet::file::properties::WriterProperties::builder()
        .set_max_row_group_row_count(Some(2))
        .build();
    let mut w = ArrowWriter::try_new(
        File::create(&path).unwrap_or_else(|e| panic!("{e}")),
        b.schema(),
        Some(props),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    w.write(&b).unwrap_or_else(|e| panic!("{e}"));
    w.close().unwrap_or_else(|e| panic!("{e}"));
    let flat = |r: &super::org::Run| (r.key, r.total, r.kept, r.dropped.map(f64::to_bits));
    for s in 0..SHARDS {
        if !ids.iter().any(|o| shard(code(o).unwrap_or(0)) == s) {
            continue;
        }
        let whole = load_cands(&path, &P, s).unwrap_or_else(|e| panic!("{e}"));
        for step in [1, 2, 3] {
            let mut stream = CandRuns::new(&path, &P, s).unwrap_or_else(|e| panic!("{e}"));
            let mut runs = Vec::new();
            let mut parts = Vec::new();
            loop {
                let c = stream.take(step).unwrap_or_else(|e| panic!("{e}"));
                if c.runs.is_empty() {
                    break;
                }
                runs.extend(c.runs.iter().map(flat));
                parts.push(c.rows);
            }
            assert!(stream.rest().unwrap_or_default().is_empty());
            assert_eq!(
                runs,
                whole.runs.iter().map(flat).collect::<Vec<_>>(),
                "{s} {step}"
            );
            let got =
                concat_batches(&whole.rows.schema(), &parts).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(got, whole.rows, "{s} {step}");
        }
        let mut stream = CandRuns::new(&path, &P, s).unwrap_or_else(|e| panic!("{e}"));
        let first = stream.take(1).unwrap_or_else(|e| panic!("{e}"));
        let left = stream.rest().unwrap_or_default();
        assert_eq!(first.runs.len() + left.len(), whole.runs.len());
    }
}

#[test]
fn topic_weight_sums_fed_in_pieces_equal_the_sums_over_the_whole_column() {
    let nt = [2u16, 0, 3, 1, 0, 2];
    let whole = |dw: &[f32]| -> Acc {
        let mut acc = Acc::default();
        let mut q = 0usize;
        for &n in &nt {
            let e = (q + n as usize).min(dw.len());
            if n > 0 {
                acc.dev(
                    dw[q.min(e)..e].iter().map(|&x| f64::from(x)).sum::<f64>() - 1.0,
                    SUM,
                );
            }
            q += n as usize;
        }
        acc
    };
    let full = [0.5f32, 0.5, 0.25, 0.25, 0.5, 1.0, 0.75, 0.25];
    for dw in [
        &full[..],
        &full[..5],
        &full[..0],
        &[0.5f32, 0.5, 0.2, 0.25, 0.5, 1.0, 0.75, 0.25, 0.5][..],
    ] {
        let want = whole(dw);
        let mut sums = Sums::new(&nt);
        for x in dw {
            sums.feed(f64::from(*x));
        }
        let got = sums.finish();
        assert_eq!((got.values, got.failures), (want.values, want.failures));
        assert_eq!(got.max.to_bits(), want.max.to_bits());
    }
}

#[test]
fn null_when_equal_columns_decode_back_by_coalesce() {
    let base = vec![Some(0.5f32), Some(0.25), Some(0.125), None];
    let masked = vec![Some(0.5f32), Some(0.375), None, None];
    let labelled = vec![true, true, false, false];
    let stored = null_equal(&masked, &base, &labelled);
    assert_eq!(stored, [None, Some(0.375), None, None]);
    assert_eq!(coalesce(&stored, &base, &labelled), masked);
}

#[test]
fn a_mention_order_permutation_restores_org_order() {
    let org = vec![(5, 1, 0), (3, 2, 1), (5, 0, 2)];
    let src = vec![(3, 2, 1), (5, 0, 2), (5, 1, 0)];
    let p = permutation(&org, &src).unwrap_or_default();
    assert_eq!(p, [2, 0, 1]);
    assert!(permutation(&org, &src[..2]).is_err());
    assert!(permutation(&org, &[(3, 2, 1), (5, 0, 2), (9, 9, 9)]).is_err());
}

#[test]
fn a_topic_segment_ends_in_one_remainder_row_recomputed_from_the_rest() {
    let row = |topic, p, pi| Trow {
        rank: 1,
        topic,
        p,
        pi,
    };
    let (p, pi) = segment(&[
        row(Some(4), 0.6, 0.5),
        row(Some(9), 0.3, 0.4),
        row(None, 0.1, 0.1),
    ])
    .unwrap_or_default();
    assert_eq!(p.len(), 3);
    assert!((p.iter().map(|&x| f64::from(x)).sum::<f64>() - 1.0).abs() < 1e-7);
    assert!((pi.iter().map(|&x| f64::from(x)).sum::<f64>() - 1.0).abs() < 1e-7);
    assert!(segment(&[row(Some(4), 1.0, 1.0)]).is_err());
    assert!(segment(&[row(None, 0.5, 0.5), row(None, 0.5, 0.5)]).is_err());
}

#[test]
fn role_vectors_are_numbered_by_first_appearance_after_rounding() {
    let mut v = Vectors::new();
    let a = [0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0];
    let mut b = a;
    b[0] += 1e-9;
    let c = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(v.code(&a), 0);
    assert_eq!(v.code(&c), 1);
    assert_eq!(v.code(&b), 0);
    assert_eq!(v.list.len(), 2);
    assert_eq!(v.list[1][7], 1.0);
}

#[test]
fn union_keys_follow_the_work_rows() {
    let pw = |code, year| Pw {
        code,
        year,
        work: 1,
        kind: 0,
        n: 1,
        rank: None,
        position: None,
        openalex: true,
        orcid_doi: false,
    };
    let rows = [pw(7, 2001), pw(7, 2001), pw(7, 2003), pw(2, 1999)];
    let years = distinct_years(&rows);
    assert_eq!(years, [(7, 2001), (7, 2003), (2, 1999)]);
    assert_eq!(distinct_persons(&rows), [7, 2]);
    assert_eq!(
        topic_counts(&years, &[((7, 2001), 3), ((2, 1999), 1)]).unwrap_or_default(),
        [3, 0, 1]
    );
    assert!(topic_counts(&years, &[((2, 1999), 1), ((7, 2001), 3)]).is_err());
}

#[test]
fn role_forms_blocks_parse_into_forms_and_values() {
    let sec = "invited-position";
    let ms = measures(index(&crate::mention::SECTIONS, sec).unwrap_or(0));
    let n = ms.len() * 8 * 2;
    let schema = Arc::new(Schema::new(vec![
        Field::new("role_id", DataType::UInt32, true),
        Field::new("section", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("mentions", DataType::UInt32, false),
        Field::new("labelled", DataType::UInt32, false),
        Field::new("measure", DataType::Utf8, false),
        Field::new("bin", DataType::UInt8, false),
        Field::new("count", DataType::UInt32, false),
        Field::new("p", DataType::Float64, false),
    ]));
    let form = |i: usize| i / (ms.len() * 8);
    let b = RecordBatch::try_new(
        schema,
        vec![
            u32a((0..n).map(|i| (form(i) == 0).then_some(3)).collect()),
            Arc::new(StringArray::from(vec![sec; n])),
            Arc::new(StringArray::from(
                (0..n)
                    .map(|i| (form(i) == 0).then_some("dean"))
                    .collect::<Vec<_>>(),
            )),
            u32a((0..n).map(|i| Some(form(i) as u32 + 1)).collect()),
            u32a(vec![Some(0); n]),
            Arc::new(StringArray::from(
                (0..n)
                    .map(|i| crate::role::MEASURES[ms[(i / 8) % ms.len()]])
                    .collect::<Vec<_>>(),
            )),
            u8a((0..n).map(|i| Some((i % 8) as u8)).collect()),
            u32a((0..n).map(|i| Some(i as u32)).collect()),
            Arc::new(PrimitiveArray::<Float64Type>::from(vec![0.125; n])),
        ],
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut p = Parser::default();
    let first = p.feed(&b.slice(0, 5)).unwrap_or_else(|e| panic!("{e}"));
    let rest = p.feed(&b.slice(5, n - 5)).unwrap_or_else(|e| panic!("{e}"));
    assert!(p.closed());
    assert_eq!(first.forms.len() + rest.forms.len(), 2);
    assert_eq!(rest.forms[0].text, None);
    assert_eq!(first.count.len() + rest.count.len(), n);
    let mut bad = Parser::default();
    assert!(bad.feed(&b.slice(1, 8)).is_err());
}

#[test]
fn a_sink_writes_every_encoding_across_row_groups_and_reads_back_equal() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let path = dir.path().join("t.parquet");
    let cols = vec![
        col("a", DataType::UInt64, Enc::Delta, 19, ""),
        col("b", DataType::UInt8, Enc::Delta, 22, ""),
        col("c", DataType::Float32, Enc::Bss, 22, ""),
        col("d", DataType::Float32, Enc::Plain, 19, ""),
        col("e", DataType::Utf8, Enc::Dict, 19, ""),
        col("f", DataType::Utf8, Enc::DeltaBytes, 22, ""),
        col("g", list_u32(), Enc::Dict, 19, ""),
        col("h", DataType::Boolean, Enc::Dict, 19, ""),
        col("i", DataType::UInt32, Enc::Plain, 19, ""),
    ];
    let layout = Layout {
        group: 4,
        page: 1 << 10,
    };
    let mut sink = Sink::new(&path, &cols, layout).unwrap_or_else(|e| panic!("{e}"));
    let batch = |lo: u64, n: u64| -> Vec<ArrayRef> {
        let r = lo..lo + n;
        let mut g =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::UInt32Builder::new())
                .with_field(Arc::new(Field::new("element", DataType::UInt32, false)));
        for x in r.clone() {
            for y in 0..x % 3 {
                g.values().append_value(y as u32);
            }
            g.append(x % 5 != 0);
        }
        vec![
            u64a(r.clone().map(|x| Some(x * 1000)).collect()),
            u8a(r.clone().map(|x| (x % 4 != 0).then_some(x as u8)).collect()),
            f32a(r.clone().map(|x| Some(x as f32 / 3.0)).collect()),
            f32a(
                r.clone()
                    .map(|x| (x % 2 == 0).then_some(x as f32))
                    .collect(),
            ),
            Arc::new(StringArray::from(
                r.clone()
                    .map(|x| Some(format!("v{}", x % 3)))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                r.clone()
                    .map(|x| (x % 7 != 0).then(|| format!("text {x}")))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(g.finish()),
            boola(r.clone().map(|x| Some(x % 2 == 1)).collect()),
            u32a(r.map(|x| Some(x as u32)).collect()),
        ]
    };
    let parts = [batch(0, 3), batch(3, 7), batch(10, 2)];
    for p in parts.iter().cloned() {
        sink.push(p).unwrap_or_else(|e| panic!("{e}"));
    }
    let w = sink.finish().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(w.rows, 12);
    let names: Vec<&str> = cols.iter().map(|c| c.name.as_str()).collect();
    let back = load_all(std::slice::from_ref(&path), &names).unwrap_or_else(|e| panic!("{e}"));
    for (k, c) in cols.iter().enumerate() {
        let want: Vec<&dyn Array> = parts.iter().map(|p| p[k].as_ref()).collect();
        let want = concat(&want).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(back.column(k).as_ref(), want.as_ref(), "{}", c.name);
    }
    let mut r = Reader::new(vec![path], &["a"]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(r.take(5).map(|b| b.num_rows()).unwrap_or(0), 5);
    assert_eq!(r.take(7).map(|b| b.num_rows()).unwrap_or(0), 7);
    assert!(r.done().unwrap_or(false));
    assert!(r.take(1).is_err());
}

#[test]
fn a_report_fails_on_any_mismatch_and_passes_otherwise() {
    let mut r = Report::new("t");
    r.exact("x", [1, 2, 3], [1, 2, 3]);
    r.rounded(
        "y",
        [Some(1.0), None, Some(0.0)],
        [Some(1.0 + BOUND / 2.0), None, Some(0.0)],
    );
    assert_eq!(r.failures(), 0);
    r.rounded("z", [Some(1.0)], [Some(1.0 + 4.0 * BOUND)]);
    r.exact("w", [1, 2], [1]);
    assert_eq!(r.failures(), 2);
}

#[test]
fn ror_and_section_codes_decode_to_the_source_text() {
    let ror = vec![
        "https://ror.org/00a".to_string(),
        "https://ror.org/01b".to_string(),
        "https://ror.org/02c".to_string(),
    ];
    let ids = ror_ids(&ror);
    let src: Vec<Option<&str>> = vec![
        Some("https://ror.org/02c"),
        None,
        Some("https://ror.org/00a"),
    ];
    let codes = ror_codes(&StringArray::from(src.clone()), &ids).unwrap_or_else(|e| panic!("{e}"));
    let back = ror_text(&codes, &ror).unwrap_or_default();
    assert_eq!(
        back,
        src.iter()
            .map(|x| x.map(str::to_string))
            .collect::<Vec<_>>()
    );
    let mut lists =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
    lists.values().append_value("https://ror.org/01b");
    lists.values().append_value("https://ror.org/00a");
    lists.append(true);
    lists.append(false);
    lists.append(true);
    let lists = lists.finish();
    let coded_lists = ror_lists(&lists, &ids).unwrap_or_else(|e| panic!("{e}"));
    let src_arr: ArrayRef = Arc::new(lists);
    assert_eq!(
        list_texts(&coded_lists, Some(&ror)).unwrap_or_default(),
        list_texts(&src_arr, None).unwrap_or_default()
    );
    assert!(ror_codes(&StringArray::from(vec![Some("https://ror.org/zzz")]), &ids).is_err());
    let sections = StringArray::from(vec![Some("employment"), None, Some("education")]);
    let c = codes_of(&sections, &crate::mention::SECTIONS).unwrap_or_else(|e| panic!("{e}"));
    let src_arr: ArrayRef = Arc::new(sections);
    assert_eq!(
        coded(&c, &crate::mention::SECTIONS).unwrap_or_default(),
        texts_of(&src_arr).unwrap_or_default()
    );
}

#[test]
fn place_mentions_are_the_org_rows_flagged_has_place_in_order() {
    let org = [(1, 0, 5, 0), (1, 0, 6, 0), (2, 1, 7, 3), (3, 0, 8, 0)];
    let place = [(1, 0, 6, 0), (3, 0, 8, 0)];
    let has = subset(&org, &place).unwrap_or_default();
    assert_eq!(has, [false, true, false, true]);
    let back: Vec<_> = org
        .iter()
        .zip(&has)
        .filter(|x| *x.1)
        .map(|x| *x.0)
        .collect();
    assert_eq!(back, place);
    assert!(subset(&org, &[(3, 0, 8, 0), (1, 0, 6, 0)]).is_err());
}

#[test]
fn the_role_vector_dictionary_decodes_every_cell_and_rebuilds_after_a_restart() {
    let cells: Vec<[f64; 8]> = (0..64u64)
        .map(|i| {
            let d = dist(8, i % 5);
            std::array::from_fn(|b| d[b])
        })
        .collect();
    let mut v = Vectors::new();
    let first: Vec<u32> = cells[..32].iter().map(|c| v.code(c)).collect();
    let cut = v.list.len();
    let rest: Vec<u32> = cells[32..].iter().map(|c| v.code(c)).collect();
    for (c, id) in cells.iter().zip(first.iter().chain(&rest)) {
        let back = v.list[*id as usize];
        for b in 0..8 {
            assert_eq!(back[b].to_bits(), r14(c[b]).to_bits());
        }
    }
    let schema = Arc::new(Schema::new(
        (0..8)
            .map(|b| Field::new(format!("p{b}"), DataType::Float32, true))
            .collect::<Vec<_>>(),
    ));
    let mut w = Vectors::new();
    w.load(&RecordBatch::try_new(schema.clone(), v.arrays(0)).unwrap_or_else(|e| panic!("{e}")))
        .unwrap_or_else(|e| panic!("{e}"));
    let mut fresh = Vectors::new();
    fresh
        .load(
            &RecordBatch::try_new(schema, {
                let mut x = Vectors::new();
                for c in &cells[..32] {
                    x.code(c);
                }
                x.arrays(0)
            })
            .unwrap_or_else(|e| panic!("{e}")),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(fresh.list.len(), cut);
    let again: Vec<u32> = cells[32..].iter().map(|c| fresh.code(c)).collect();
    assert_eq!(again, rest);
    assert_eq!(w.list.len(), v.list.len());
}

#[test]
fn work_attributes_merge_and_reject_a_work_with_two_types() {
    let ok = work_attrs(vec![vec![(5, 1, 3), (2, 0, 1)], vec![(5, 1, 3), (9, 2, 2)]])
        .unwrap_or_default();
    assert_eq!(ok, [(2, 0, 1), (5, 1, 3), (9, 2, 2)]);
    assert!(work_attrs(vec![vec![(5, 1, 3)], vec![(5, 1, 4)]]).is_err());
}

fn options(dir: &Path) -> Options {
    Options {
        align: dir.join("align"),
        union: dir.join("union"),
        roots: Vec::new(),
        out: dir.join("out"),
        parts: Vec::new(),
        sample: false,
    }
}

#[test]
fn a_rerun_skips_finished_shards_and_assembles_one_file_with_shard_aligned_row_groups() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let o = options(dir.path());
    let log = Log::open(&dir.path().join("log")).unwrap_or_else(|e| panic!("{e}"));
    let layout = Layout {
        group: 4,
        page: 1 << 10,
    };
    let single = Table::new(
        "single",
        vec![col("x", DataType::UInt32, Enc::Plain, 19, "")],
        layout,
        false,
    );
    let split = Table::new(
        "split",
        vec![col("x", DataType::UInt32, Enc::Plain, 19, "")],
        layout,
        true,
    );
    let rows = |s: usize| -> Vec<Option<u32>> {
        (0..(s as u32 * 3 + 1))
            .map(|i| Some(s as u32 * 100 + i))
            .collect()
    };
    let run = |fail: Option<usize>, calls: &mut Vec<usize>| {
        shards(
            &o,
            &log,
            "demo",
            |s| {
                calls.push(s);
                if Some(s) == fail {
                    bail!("stopped");
                }
                let mut a = single.sink(&o, s)?;
                a.push(vec![u32a(rows(s))])?;
                let aw = a.finish()?;
                let mut b = split.sink(&o, s)?;
                b.push(vec![u32a(rows(s))])?;
                let bw = b.finish()?;
                Ok(json!({"rows": rows_note(&[(&single, &aw), (&split, &bw)])}))
            },
            |_| Ok(()),
        )
    };
    let mut calls = Vec::new();
    assert!(run(Some(3), &mut calls).is_err());
    assert_eq!(calls, [0, 1, 2, 3]);
    let mut calls = Vec::new();
    let notes = run(None, &mut calls).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(calls, [3, 4, 5, 6, 7]);
    let w = assemble(&o, &log, &single, &notes).unwrap_or_else(|e| panic!("{e}"));
    let want: Vec<u64> = (0..SHARDS).map(|s| rows(s).len() as u64).collect();
    assert_eq!(w[0].shards, want);
    let all: Vec<Option<u32>> = (0..SHARDS).flat_map(rows).collect();
    let back = load_all(&[file_path(&o.out, "single")], &["x"]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(back.column(0).as_ref(), u32a(all).as_ref());
    let mut r =
        Reader::new(vec![file_path(&o.out, "single")], &["x"]).unwrap_or_else(|e| panic!("{e}"));
    for s in 0..SHARDS {
        let b = r.take(rows(s).len()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(b.column(0).as_ref(), u32a(rows(s)).as_ref());
    }
    assert!(r.done().unwrap_or(false));
    let split_files = assemble(&o, &log, &split, &notes).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(split_files.iter().map(|x| x.rows).collect::<Vec<_>>(), want);
    let modified = std::fs::metadata(file_path(&o.out, "single"))
        .and_then(|m| m.modified())
        .ok();
    let mut calls = Vec::new();
    let again = run(None, &mut calls).unwrap_or_else(|e| panic!("{e}"));
    assert!(calls.is_empty());
    assemble(&o, &log, &single, &again).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        std::fs::metadata(file_path(&o.out, "single"))
            .and_then(|m| m.modified())
            .ok(),
        modified
    );
}

fn write_parquet(path: &Path, cols: Vec<(&str, ArrayRef)>) {
    let b = RecordBatch::try_from_iter(cols).unwrap_or_else(|e| panic!("{e}"));
    let mut w = ArrowWriter::try_new(
        File::create(path).unwrap_or_else(|e| panic!("{e}")),
        b.schema(),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    w.write(&b).unwrap_or_else(|e| panic!("{e}"));
    w.close().unwrap_or_else(|e| panic!("{e}"));
}

fn texts(v: Vec<Option<&str>>) -> ArrayRef {
    Arc::new(StringArray::from(v))
}

#[test]
fn release_two_organisation_files_pack_and_verify_with_the_matcher_scores_and_without_the_text_id()
{
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let o = options(dir.path());
    std::fs::create_dir_all(&o.align).unwrap_or_else(|e| panic!("{e}"));
    let log = Log::open(&dir.path().join("log")).unwrap_or_else(|e| panic!("{e}"));
    let (a, b) = ("0000-0002-1825-0097", "0000-0001-5109-3700");
    let (r1, r2, r3) = (
        "https://ror.org/01aaaaa01",
        "https://ror.org/02bbbbb02",
        "https://ror.org/03ccccc03",
    );
    let tiny = 1.0 / (1u64 << 20) as f32;
    let mut own =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
    own.values().append_value(r1);
    own.append(true);
    own.append(true);
    let both = |x: f32, y: f32| f32a(vec![Some(x), Some(y)]);
    let labelled = |x: f32| f32a(vec![Some(x), None]);
    let keys = |n: usize, rows: &[&str]| -> Vec<(&'static str, ArrayRef)> {
        vec![
            ("orcid", texts(rows.iter().map(|x| Some(*x)).collect())),
            ("put_code", u64a((1..=n as u64).map(Some).collect())),
            ("host_index", u16a(vec![None; n])),
            ("table", texts(vec![Some("affiliations"); n])),
        ]
    };
    let mut m = keys(2, &[a, b]);
    m.extend([
        ("section", texts(vec![Some("employment"); 2])),
        ("form", texts(vec![Some("univ a"), Some("univ b")])),
        ("country", texts(vec![Some("IT"), None])),
        ("city_norm", texts(vec![Some("trento"), Some("")])),
        ("region_norm", texts(vec![Some(""), Some("")])),
        ("text_id", u32a(vec![Some(7), Some(9)])),
        ("disambiguated_id", texts(vec![Some("1234"), None])),
        ("disambiguation_source", texts(vec![Some("RINGGOLD"), None])),
        ("own_status", texts(vec![Some("mapped"), Some("absent")])),
        ("own_rors", Arc::new(own.finish()) as ArrayRef),
        ("own_reliability", labelled(0.625)),
        ("own_reliability_internal", labelled(0.625)),
        ("own_trust", labelled(0.5)),
        ("own_trust_internal", labelled(0.5)),
        ("window_start", u16a(vec![Some(2010), None])),
        ("window_end", u16a(vec![Some(2026), None])),
        ("undated", boola(vec![Some(false), Some(true)])),
        ("fold", u8a(vec![Some(3), Some(5)])),
        ("holdout", boola(vec![Some(false); 2])),
        ("calibration", boola(vec![Some(false); 2])),
        ("n_candidates", u8a(vec![Some(3), Some(1)])),
        ("top_ror", texts(vec![Some(r1), Some(r2)])),
        ("p_top", both(0.75, 0.5)),
        ("p_none", both(0.125 - tiny, 0.5)),
        ("p_other", both(0.0, 0.0)),
        ("p_none_internal", both(0.125 - tiny, 0.75)),
        ("p_other_internal", both(0.0, 0.0)),
        ("p_none_masked", labelled(0.25 - 2.0 * tiny)),
        ("p_other_masked", labelled(0.0)),
        ("p_none_masked_internal", labelled(0.125 - 2.0 * tiny)),
        ("p_other_masked_internal", labelled(0.0)),
    ]);
    write_parquet(&o.align.join("org_mentions.parquet"), m);
    let p = f32a(vec![Some(0.75), Some(0.125), Some(tiny), Some(0.5)]);
    let masked = f32a(vec![Some(0.5), Some(0.25), Some(2.0 * tiny), None]);
    let mut c = keys(4, &[a, a, a, b]);
    c[1].1 = u64a(vec![Some(1), Some(1), Some(1), Some(2)]);
    c.extend([
        ("rank", u8a(vec![Some(1), Some(2), Some(3), Some(1)])),
        ("ror", texts(vec![Some(r1), Some(r2), Some(r3), Some(r2)])),
        ("p", p),
        (
            "p_internal",
            f32a(vec![Some(0.75), Some(0.125), Some(tiny), Some(0.25)]),
        ),
        ("p_masked", masked),
        (
            "p_masked_internal",
            f32a(vec![Some(0.625), Some(0.25), Some(2.0 * tiny), None]),
        ),
        (
            "own",
            boola(vec![Some(true), Some(false), Some(false), Some(false)]),
        ),
        (
            "matcher_chooser",
            f32a(vec![None, Some(0.375), Some(0.001), Some(0.3)]),
        ),
        (
            "matcher_student",
            f32a(vec![Some(0.9876), None, Some(0.0123), Some(0.6)]),
        ),
    ]);
    write_parquet(&o.align.join("org_candidates.parquet"), c);
    write_parquet(&o.align.join("place_mentions.parquet"), keys(1, &[a]));
    let doc = super::org::pack_org(&o, &log).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(doc[2]["rows"], 3);
    assert!(doc[1]["notes"]["dropped_columns"]["text_id"].is_string());
    let reports = super::org::verify_org(&o, &log).unwrap_or_else(|e| panic!("{e}"));
    for r in &reports {
        assert_eq!(r.failures(), 0, "{}", r.line());
    }
    let packed = load_all(
        &[file_path(&o.out, "org_candidates")],
        &["matcher_chooser", "matcher_student"],
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(packed.column(0).null_count(), 1);
    assert_eq!(packed.column(1).null_count(), 1);
    let mentions = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        File::open(file_path(&o.out, "org_mentions")).unwrap_or_else(|e| panic!("{e}")),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(mentions.schema().field_with_name("text_id").is_err());
    assert!(mentions.schema().field_with_name("has_place").is_ok());
}
