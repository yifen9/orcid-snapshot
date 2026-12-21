use super::codec::{
    Elem, Enc, SPLIT_MARK, Templates, decode_elem, encode_elem, encode_ts, format_ts, pack_orcid,
    ser_list, unpack_orcid,
};
use super::dict::Lookup;
use super::spec::{
    CONTAINERS, Part, Rule, STORED, Table, Tr, container_path, group_section, member_container,
};
use anyhow::{Context, Result, bail};
use arrow_array::builder::UInt16Builder;
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Int64Type, TimestampMillisecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int64Array, ListArray, PrimitiveArray, RecordBatch, StringArray,
    StructArray, TimestampMillisecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Fields, Schema};
use std::collections::HashMap;
use std::sync::Arc;

pub const RAW_FIELDS: [(&str, bool); 9] = [
    ("type", false),
    ("value", false),
    ("normalized", false),
    ("normalized_transient", true),
    ("normalized_error_code", false),
    ("normalized_error_message", false),
    ("normalized_error_transient", true),
    ("url", false),
    ("relationship", false),
];

pub const ENC_FIELDS: [(&str, &str); 12] = [
    ("type", "s"),
    ("value", "s"),
    ("nk", "u8"),
    ("nx", "s"),
    ("tr_x", "b"),
    ("ec", "s"),
    ("em_x", "s"),
    ("et_x", "b"),
    ("ut", "u16"),
    ("ux", "s"),
    ("rel", "s"),
    ("xn", "u8"),
];

pub struct Cols {
    pub rows: usize,
    names: Vec<String>,
    arrays: Vec<ArrayRef>,
}

impl Cols {
    pub fn new(rows: usize) -> Self {
        Self {
            rows,
            names: Vec::new(),
            arrays: Vec::new(),
        }
    }

    pub fn from_batch(b: &RecordBatch) -> Self {
        Self {
            rows: b.num_rows(),
            names: b
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect(),
            arrays: b.columns().to_vec(),
        }
    }

    pub fn get(&self, name: &str) -> Result<&ArrayRef> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.arrays[i])
            .with_context(|| format!("missing column {name}"))
    }

    pub fn opt(&self, name: &str) -> Option<&ArrayRef> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.arrays[i])
    }

    pub fn text(&self, name: &str) -> Result<&StringArray> {
        self.get(name)?
            .as_any()
            .downcast_ref::<StringArray>()
            .with_context(|| format!("column {name} is not text"))
    }

    pub fn push(&mut self, name: impl Into<String>, a: ArrayRef) {
        let name = name.into();
        if let Some(i) = self.names.iter().position(|n| *n == name) {
            self.arrays[i] = a;
        } else {
            self.names.push(name);
            self.arrays.push(a);
        }
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn batch(&self) -> Result<RecordBatch> {
        let fields: Vec<Field> = self
            .names
            .iter()
            .zip(&self.arrays)
            .map(|(n, a)| Field::new(n, a.data_type().clone(), true))
            .collect();
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            self.arrays.clone(),
        )?)
    }
}

pub fn opt_text(a: &StringArray, i: usize) -> Option<&str> {
    a.is_valid(i).then(|| a.value(i))
}

fn strings<S: AsRef<str>>(v: impl IntoIterator<Item = Option<S>>) -> ArrayRef {
    Arc::new(StringArray::from_iter(v))
}

pub fn numbers(a: &ArrayRef) -> Result<Vec<Option<u64>>> {
    Ok(match a.data_type() {
        DataType::UInt8 => a
            .as_primitive::<UInt8Type>()
            .iter()
            .map(|v| v.map(u64::from))
            .collect(),
        DataType::UInt16 => a
            .as_primitive::<UInt16Type>()
            .iter()
            .map(|v| v.map(u64::from))
            .collect(),
        DataType::UInt32 => a
            .as_primitive::<UInt32Type>()
            .iter()
            .map(|v| v.map(u64::from))
            .collect(),
        DataType::UInt64 => a.as_primitive::<UInt64Type>().iter().collect(),
        t => bail!("not an unsigned column: {t}"),
    })
}

enum Cell<'a> {
    S(&'a StringArray),
    N(Vec<Option<u64>>),
}

impl Cell<'_> {
    fn put(&self, i: usize, out: &mut String) -> bool {
        match self {
            Cell::S(a) => {
                if a.is_null(i) {
                    return false;
                }
                out.push_str(a.value(i));
            }
            Cell::N(v) => match v[i] {
                Some(n) => out.push_str(&n.to_string()),
                None => return false,
            },
        }
        true
    }

    fn valid(&self, i: usize) -> bool {
        match self {
            Cell::S(a) => a.is_valid(i),
            Cell::N(v) => v[i].is_some(),
        }
    }
}

fn cell<'a>(cols: &'a Cols, name: &str) -> Result<Cell<'a>> {
    let a = cols.get(name)?;
    Ok(match a.data_type() {
        DataType::Utf8 => Cell::S(a.as_string::<i32>()),
        _ => Cell::N(numbers(a)?),
    })
}

pub fn predict(rule: &Rule, cols: &Cols) -> Result<Vec<Option<String>>> {
    let n = cols.rows;
    Ok(match rule {
        Rule::Cat(when, parts) => {
            let when = when.as_deref().map(|w| cell(cols, w)).transpose()?;
            let cells = parts
                .iter()
                .map(|p| match p {
                    Part::Lit(_) => Ok(None),
                    Part::Col(c) => cell(cols, c).map(Some),
                })
                .collect::<Result<Vec<_>>>()?;
            (0..n)
                .map(|i| {
                    if when.as_ref().is_some_and(|w| !w.valid(i)) {
                        return None;
                    }
                    let mut s = String::new();
                    for (p, c) in parts.iter().zip(&cells) {
                        match (p, c) {
                            (Part::Lit(l), _) => s.push_str(l),
                            (_, Some(c)) => {
                                if !c.put(i, &mut s) {
                                    return None;
                                }
                            }
                            _ => return None,
                        }
                    }
                    Some(s)
                })
                .collect()
        }
        Rule::Coalesce(a, b) => {
            let a = cols.text(a)?;
            let b = cols.text(b)?;
            (0..n)
                .map(|i| opt_text(a, i).or(opt_text(b, i)).map(str::to_owned))
                .collect()
        }
        Rule::Pad(c, w) => numbers(cols.get(c)?)?
            .into_iter()
            .map(|v| v.map(|v| format!("{v:0w$}", w = *w)))
            .collect(),
    })
}

fn base_ms(base: Option<&StringArray>, i: usize) -> i64 {
    base.and_then(|b| opt_text(b, i))
        .and_then(encode_ts)
        .unwrap_or(0)
}

pub fn raw_struct_fields() -> Fields {
    RAW_FIELDS
        .iter()
        .map(|(n, b)| {
            Field::new(
                *n,
                if *b {
                    DataType::Boolean
                } else {
                    DataType::Utf8
                },
                true,
            )
        })
        .collect()
}

fn enc_struct_fields() -> Fields {
    ENC_FIELDS
        .iter()
        .map(|(n, t)| {
            let dt = match *t {
                "s" => DataType::Utf8,
                "b" => DataType::Boolean,
                "u8" => DataType::UInt8,
                _ => DataType::UInt16,
            };
            Field::new(*n, dt, true)
        })
        .collect()
}

fn list_of(fields: Fields, children: Vec<ArrayRef>, lens: &[Option<usize>]) -> Result<ArrayRef> {
    let structs = StructArray::try_new(fields.clone(), children, None)?;
    let nulls = NullBuffer::from(lens.iter().map(Option::is_some).collect::<Vec<_>>());
    let item = Arc::new(Field::new_list_field(DataType::Struct(fields), false));
    Ok(Arc::new(ListArray::try_new(
        item,
        OffsetBuffer::from_lengths(lens.iter().map(|l| l.unwrap_or(0))),
        Arc::new(structs),
        (nulls.null_count() > 0).then_some(nulls),
    )?))
}

fn child<'a>(s: &'a StructArray, name: &str) -> Result<&'a ArrayRef> {
    s.column_by_name(name)
        .with_context(|| format!("struct has no field {name}"))
}

fn sv(s: &StructArray, name: &str) -> Result<Vec<Option<String>>> {
    Ok(child(s, name)?
        .as_string::<i32>()
        .iter()
        .map(|v| v.map(str::to_owned))
        .collect())
}

fn bv(s: &StructArray, name: &str) -> Result<Vec<Option<bool>>> {
    Ok(child(s, name)?.as_boolean().iter().collect())
}

fn split<T>(list: &ListArray, items: Vec<T>) -> Vec<Option<Vec<T>>> {
    let offsets = list.value_offsets();
    let mut it = items.into_iter();
    (0..list.len())
        .map(|i| {
            let len = (offsets[i + 1] - offsets[i]) as usize;
            let chunk: Vec<T> = it.by_ref().take(len).collect();
            list.is_valid(i).then_some(chunk)
        })
        .collect()
}

fn struct_values(list: &ListArray) -> Result<StructArray> {
    let first = list.value_offsets()[0] as usize;
    let last = list.value_offsets()[list.len()] as usize;
    Ok(list.values().slice(first, last - first).as_struct().clone())
}

pub fn read_raw_elems(a: &ArrayRef) -> Result<Vec<Option<Vec<Elem>>>> {
    let list = a.as_list::<i32>();
    let s = struct_values(list)?;
    let elems = raw_elems_of(&s)?;
    Ok(split(list, elems))
}

pub fn raw_elems_of(s: &StructArray) -> Result<Vec<Elem>> {
    let ty = sv(s, "type")?;
    let value = sv(s, "value")?;
    let normalized = sv(s, "normalized")?;
    let tr = bv(s, "normalized_transient")?;
    let ec = sv(s, "normalized_error_code")?;
    let em = sv(s, "normalized_error_message")?;
    let et = bv(s, "normalized_error_transient")?;
    let url = sv(s, "url")?;
    let rel = sv(s, "relationship")?;
    Ok((0..s.len())
        .map(|i| Elem {
            ty: ty[i].clone(),
            value: value[i].clone(),
            normalized: normalized[i].clone(),
            tr: tr[i],
            ec: ec[i].clone(),
            em: em[i].clone(),
            et: et[i],
            url: url[i].clone(),
            rel: rel[i].clone(),
        })
        .collect())
}

pub fn raw_children(elems: &[&Elem]) -> Vec<ArrayRef> {
    let s = |f: fn(&Elem) -> Option<&str>| strings(elems.iter().map(|e| f(e)));
    let b = |f: fn(&Elem) -> Option<bool>| -> ArrayRef {
        Arc::new(BooleanArray::from(
            elems.iter().map(|e| f(e)).collect::<Vec<_>>(),
        ))
    };
    vec![
        s(|e| e.ty.as_deref()),
        s(|e| e.value.as_deref()),
        s(|e| e.normalized.as_deref()),
        b(|e| e.tr),
        s(|e| e.ec.as_deref()),
        s(|e| e.em.as_deref()),
        b(|e| e.et),
        s(|e| e.url.as_deref()),
        s(|e| e.rel.as_deref()),
    ]
}

pub fn raw_list_array(rows: &[Option<Vec<Elem>>]) -> Result<ArrayRef> {
    let elems: Vec<&Elem> = rows.iter().flatten().flatten().collect();
    let lens: Vec<Option<usize>> = rows.iter().map(|r| r.as_ref().map(Vec::len)).collect();
    list_of(raw_struct_fields(), raw_children(&elems), &lens)
}

pub fn enc_list_array(rows: &[Option<Vec<Enc>>]) -> Result<ArrayRef> {
    let e: Vec<&Enc> = rows.iter().flatten().flatten().collect();
    let lens: Vec<Option<usize>> = rows.iter().map(|r| r.as_ref().map(Vec::len)).collect();
    let s = |f: fn(&Enc) -> Option<&str>| strings(e.iter().map(|x| f(x)));
    let b = |f: fn(&Enc) -> Option<bool>| -> ArrayRef {
        Arc::new(BooleanArray::from(
            e.iter().map(|x| f(x)).collect::<Vec<_>>(),
        ))
    };
    let children: Vec<ArrayRef> = vec![
        s(|x| x.ty.as_deref()),
        s(|x| x.value.as_deref()),
        Arc::new(UInt8Array::from_iter_values(e.iter().map(|x| x.nk))),
        s(|x| x.nx.as_deref()),
        b(|x| x.tr_x),
        s(|x| x.ec.as_deref()),
        s(|x| x.em_x.as_deref()),
        b(|x| x.et_x),
        Arc::new(UInt16Array::from_iter_values(e.iter().map(|x| x.ut))),
        s(|x| x.ux.as_deref()),
        s(|x| x.rel.as_deref()),
        Arc::new(UInt8Array::from_iter(
            e.iter().map(|x| (x.xn != 0).then_some(x.xn)),
        )),
    ];
    list_of(enc_struct_fields(), children, &lens)
}

pub fn read_enc_elems(a: &ArrayRef) -> Result<Vec<Option<Vec<Enc>>>> {
    let list = a.as_list::<i32>();
    let s = struct_values(list)?;
    let nk = child(&s, "nk")?.as_primitive::<UInt8Type>();
    let ut = child(&s, "ut")?.as_primitive::<UInt16Type>();
    let xn = child(&s, "xn")?.as_primitive::<UInt8Type>();
    let ty = sv(&s, "type")?;
    let value = sv(&s, "value")?;
    let nx = sv(&s, "nx")?;
    let tr = bv(&s, "tr_x")?;
    let ec = sv(&s, "ec")?;
    let em = sv(&s, "em_x")?;
    let et = bv(&s, "et_x")?;
    let ux = sv(&s, "ux")?;
    let rel = sv(&s, "rel")?;
    let items = (0..s.len())
        .map(|i| Enc {
            ty: ty[i].clone(),
            value: value[i].clone(),
            nk: nk.value(i),
            nx: nx[i].clone(),
            tr_x: tr[i],
            ec: ec[i].clone(),
            em_x: em[i].clone(),
            et_x: et[i],
            ut: ut.value(i),
            ux: ux[i].clone(),
            rel: rel[i].clone(),
            xn: if xn.is_valid(i) { xn.value(i) } else { 0 },
        })
        .collect();
    Ok(split(list, items))
}

pub struct Ctx<'a> {
    pub templates: &'a Templates,
    pub titles: Option<&'a Lookup>,
    pub journals: Option<&'a Lookup>,
    pub lists: Option<&'a Lookup>,
}

#[derive(Default)]
pub struct PersonSide {
    pub containers: HashMap<String, Vec<[Option<String>; 3]>>,
    pub maxima: HashMap<String, [Option<String>; 17]>,
}

#[derive(Debug, Clone)]
pub enum Members {
    Inline(Vec<Elem>),
    Dict(Option<u32>),
}

#[derive(Debug, Clone)]
pub struct Member {
    pub lm: Option<String>,
    pub elems: Members,
}

pub type GroupKey = (String, String, u32, Option<u32>);

#[derive(Default)]
pub struct GroupSide {
    pub members: HashMap<GroupKey, Vec<Member>>,
}

pub enum Side {
    None,
    Persons(PersonSide),
    Groups(GroupSide),
}

fn bump(slot: &mut Option<String>, v: &str) {
    if slot.as_deref().is_none_or(|s| v > s) {
        *slot = Some(v.to_owned());
    }
}

pub fn add_maxima(side: &mut PersonSide, table: &str, cols: &Cols) -> Result<()> {
    let orcid = cols.text("orcid")?;
    let lm = cols.text("last_modified")?;
    let section = cols.opt("section").map(|a| a.as_string::<i32>());
    for i in 0..cols.rows {
        let sec = section.and_then(|s| opt_text(s, i));
        let Some(name) = member_container(table, sec) else {
            continue;
        };
        let k = CONTAINERS.iter().position(|c| *c == name).unwrap_or(0);
        let slots = side
            .maxima
            .entry(orcid.value(i).to_owned())
            .or_insert_with(|| std::array::from_fn(|_| None));
        if let Some(v) = opt_text(lm, i) {
            bump(&mut slots[k], v);
        }
    }
    Ok(())
}

pub fn add_containers(side: &mut PersonSide, cols: &Cols) -> Result<()> {
    let orcid = cols.text("orcid")?;
    let name = cols.text("container")?;
    let path = cols.text("path")?;
    let lm = cols.text("last_modified")?;
    for i in 0..cols.rows {
        side.containers
            .entry(orcid.value(i).to_owned())
            .or_default()
            .push([
                Some(name.value(i).to_owned()),
                opt_text(path, i).map(str::to_owned),
                opt_text(lm, i).map(str::to_owned),
            ]);
    }
    Ok(())
}

pub fn add_members(side: &mut GroupSide, table: &str, cols: &Cols) -> Result<()> {
    let orcid = cols.text("orcid")?;
    let group = cols.get("group")?.as_primitive::<UInt32Type>();
    let lm = cols.text("last_modified")?;
    let section = cols.opt("section").map(|a| a.as_string::<i32>());
    let subgroup = cols.opt("subgroup").map(|a| a.as_primitive::<UInt32Type>());
    let review = cols.opt("review_group_id").map(|a| a.as_string::<i32>());
    let elems: Vec<Members> = if let Some(ids) = cols.opt("ids_id") {
        ids.as_primitive::<UInt32Type>()
            .iter()
            .map(Members::Dict)
            .collect()
    } else {
        read_raw_elems(cols.get("external_ids")?)?
            .into_iter()
            .map(|l| Members::Inline(l.unwrap_or_default()))
            .collect()
    };
    let fixed = group_section(table);
    for (i, members) in elems.into_iter().enumerate() {
        let sec = match (fixed, section) {
            (Some(f), _) => f.to_owned(),
            (None, Some(s)) => s.value(i).to_owned(),
            _ => bail!("{table} has no section"),
        };
        let o = orcid.value(i).to_owned();
        let g = group.value(i);
        let lmv = opt_text(lm, i).map(str::to_owned);
        if let (Some(sub), Some(rev)) = (subgroup, review) {
            let synthetic = Elem {
                ty: Some("peer-review".to_owned()),
                value: opt_text(rev, i).map(str::to_owned),
                ..Elem::default()
            };
            side.members
                .entry((o.clone(), sec.clone(), g, None))
                .or_default()
                .push(Member {
                    lm: lmv.clone(),
                    elems: Members::Inline(vec![synthetic]),
                });
            side.members
                .entry((o, sec, g, sub.is_valid(i).then(|| sub.value(i))))
                .or_default()
                .push(Member {
                    lm: lmv,
                    elems: members,
                });
        } else {
            side.members
                .entry((o, sec, g, None))
                .or_default()
                .push(Member {
                    lm: lmv,
                    elems: members,
                });
        }
    }
    Ok(())
}

struct Xn {
    bits: Vec<u32>,
    next: u32,
}

impl Xn {
    fn take(&mut self) -> u32 {
        let b = 1 << self.next;
        self.next += 1;
        b
    }
}

fn derived_x(
    source: &StringArray,
    predicted: &[Option<String>],
    bit: u32,
    xn: &mut [u32],
) -> ArrayRef {
    strings((0..source.len()).map(|i| {
        let s = opt_text(source, i);
        let p = predicted[i].as_deref();
        if s == p {
            None
        } else if s.is_none() {
            xn[i] |= bit;
            None
        } else {
            s
        }
    }))
}

fn private(kind: &StringArray, name: &StringArray) -> ArrayRef {
    strings((0..name.len()).map(|i| {
        if opt_text(kind, i) == Some("orcid") {
            None
        } else {
            opt_text(name, i)
        }
    }))
}

pub fn private_expected(kind: &StringArray, name: &StringArray) -> ArrayRef {
    private(kind, name)
}

pub fn encode(t: &Table, src: &RecordBatch, ctx: &Ctx, side: &Side) -> Result<RecordBatch> {
    let s = Cols::from_batch(src);
    let n = s.rows;
    let mut out = Cols::new(n);
    let mut xn = Xn {
        bits: vec![0; n],
        next: 0,
    };
    let orcid = s.text("orcid")?;
    for tr in &t.trs {
        match tr {
            Tr::Orcid => {
                let codes = (0..n)
                    .map(|i| {
                        pack_orcid(orcid.value(i))
                            .with_context(|| format!("malformed orcid {}", orcid.value(i)))
                    })
                    .collect::<Result<Vec<u64>>>()?;
                out.push("oid", Arc::new(UInt64Array::from(codes)));
            }
            Tr::Keep(c) => out.push(c.clone(), s.get(c)?.clone()),
            Tr::Ts(c, base) => {
                let src = s.text(c)?;
                let base = base.as_deref().map(|b| s.text(b)).transpose()?;
                let mut x = Vec::with_capacity(n);
                let v: Vec<Option<i64>> = (0..n)
                    .map(|i| {
                        let v = opt_text(src, i);
                        let ms = v.and_then(encode_ts);
                        x.push(if ms.is_none() { v } else { None });
                        ms.map(|m| m - base_ms(base, i))
                    })
                    .collect();
                if base.is_some() {
                    out.push(format!("{c}_d"), Arc::new(Int64Array::from(v)));
                } else {
                    out.push(
                        c.clone(),
                        Arc::new(TimestampMillisecondArray::from(v).with_timezone("UTC")),
                    );
                }
                out.push(format!("{c}_x"), strings(x));
            }
            Tr::Derived(c, rule) => {
                let p = predict(rule, &s)?;
                let bit = xn.take();
                out.push(
                    format!("{c}_x"),
                    derived_x(s.text(c)?, &p, bit, &mut xn.bits),
                );
            }
            Tr::SrcOid(p) => {
                let src = s.text(&format!("{p}_orcid"))?;
                let mut v = Vec::with_capacity(n);
                let mut x = Vec::with_capacity(n);
                for i in 0..n {
                    let (code, lit) = match opt_text(src, i) {
                        None => (None, None),
                        Some(o) if o == orcid.value(i) => (Some(0), None),
                        Some(o) => match pack_orcid(o).filter(|&c| c != 0) {
                            Some(c) => (Some(c), None),
                            None => (None, Some(o)),
                        },
                    };
                    v.push(code);
                    x.push(lit);
                }
                out.push(format!("{p}_oid"), Arc::new(UInt64Array::from(v)));
                out.push(format!("{p}_orcid_x"), strings(x));
            }
            Tr::Private(p) => {
                let kind = s.text(&format!("{p}_kind"))?;
                let name = s.text(&format!("{p}_name"))?;
                out.push(format!("{p}_name"), private(kind, name));
            }
            Tr::Ids => {
                let rows = read_raw_elems(s.get("external_ids")?)?;
                let enc: Vec<Option<Vec<Enc>>> = rows
                    .iter()
                    .map(|r| {
                        r.as_ref()
                            .map(|l| l.iter().map(|e| encode_elem(e, ctx.templates)).collect())
                    })
                    .collect();
                out.push("external_ids", enc_list_array(&enc)?);
            }
            Tr::TitleId => out.push("title_id", ids_of(s.text("title")?, ctx.titles, "title")?),
            Tr::JournalId => out.push(
                "journal_id",
                ids_of(s.text("journal_title")?, ctx.journals, "journal_title")?,
            ),
            Tr::IdsId => {
                let lookup = ctx.lists.context("no external-id list dictionary")?;
                let rows = read_raw_elems(s.get("external_ids")?)?;
                let ids = rows
                    .iter()
                    .map(|r| {
                        r.as_ref()
                            .map(|l| {
                                lookup
                                    .get(&ser_list(l))
                                    .context("external-id list missing from dictionary")
                            })
                            .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                out.push("ids_id", Arc::new(UInt32Array::from(ids)));
            }
            Tr::UrlK => {
                let url = s.text("url")?;
                let rows = read_raw_elems(s.get("external_ids")?)?;
                let mut k = Vec::with_capacity(n);
                let mut x = Vec::with_capacity(n);
                for (i, r) in rows.iter().enumerate() {
                    let u = opt_text(url, i);
                    let pos = u.and_then(|u| {
                        r.as_ref()?
                            .iter()
                            .position(|e| e.url.as_deref() == Some(u))
                            .filter(|&p| p < usize::from(u8::MAX))
                    });
                    k.push(pos.map(|p| (p + 1) as u8));
                    x.push(if pos.is_some() { None } else { u });
                }
                out.push("url_k", Arc::new(UInt8Array::from(k)));
                out.push("url_x", strings(x));
            }
            Tr::DevMsg => {
                let m = s.text("developer_message")?;
                let mut x = Vec::with_capacity(n);
                let mut tv = Vec::with_capacity(n);
                for i in 0..n {
                    match opt_text(m, i) {
                        Some(v) if v.contains(SPLIT_MARK) => {
                            tv.push(None);
                            x.push(Some(v.to_owned()));
                        }
                        v => {
                            tv.push(v.map(|v| v.replace(orcid.value(i), &SPLIT_MARK.to_string())));
                            x.push(None);
                        }
                    }
                }
                out.push("developer_message_t", strings(tv));
                out.push("developer_message_x", strings(x));
            }
            Tr::Containers => {
                let Side::Persons(side) = side else {
                    bail!("persons need container side data");
                };
                encode_containers(&mut out, orcid, side)?;
            }
            Tr::GroupLm => {
                let Side::Groups(side) = side else {
                    bail!("groups need member side data");
                };
                let p = group_lm(&s, side)?;
                let bit = xn.take();
                out.push(
                    "last_modified_x",
                    derived_x(s.text("last_modified")?, &p, bit, &mut xn.bits),
                );
            }
            Tr::GroupIds => {
                let Side::Groups(side) = side else {
                    bail!("groups need member side data");
                };
                out.push("external_ids", encode_group_ids(&s, side)?);
            }
        }
    }
    if xn.next > 0 {
        out.push(
            "xn",
            Arc::new(UInt32Array::from_iter(
                xn.bits.iter().map(|&b| (b != 0).then_some(b)),
            )),
        );
    }
    out.batch()
}

fn ids_of(a: &StringArray, lookup: Option<&Lookup>, what: &str) -> Result<ArrayRef> {
    let lookup = lookup.with_context(|| format!("no {what} dictionary"))?;
    let v = (0..a.len())
        .map(|i| {
            opt_text(a, i)
                .map(|t| {
                    lookup
                        .get(t.as_bytes())
                        .with_context(|| format!("{what} missing from dictionary"))
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(UInt32Array::from(v)))
}

fn literal_containers(rows: &[Option<Vec<[Option<String>; 3]>>]) -> Result<ArrayRef> {
    let flat: Vec<&[Option<String>; 3]> = rows.iter().flatten().flatten().collect();
    let lens: Vec<Option<usize>> = rows.iter().map(|r| r.as_ref().map(Vec::len)).collect();
    let fields: Fields = ["container", "path", "last_modified"]
        .iter()
        .map(|n| Field::new(*n, DataType::Utf8, true))
        .collect();
    let children: Vec<ArrayRef> = (0..3)
        .map(|k| strings(flat.iter().map(|r| r[k].as_deref())))
        .collect();
    list_of(fields, children, &lens)
}

fn encode_containers(out: &mut Cols, orcid: &StringArray, side: &PersonSide) -> Result<()> {
    let n = orcid.len();
    let mut stored: Vec<Vec<Option<i64>>> = vec![Vec::with_capacity(n); STORED.len()];
    let mut literal = Vec::with_capacity(n);
    let empty = Vec::new();
    for i in 0..n {
        let o = orcid.value(i);
        let rows = side.containers.get(o).unwrap_or(&empty);
        let maxima = side.maxima.get(o);
        let standard = rows.len() == CONTAINERS.len()
            && rows.iter().zip(CONTAINERS).all(|(r, name)| {
                r[0].as_deref() == Some(name)
                    && r[1].as_deref() == Some(container_path(o, name).as_str())
                    && match STORED.iter().position(|(c, _)| *c == name) {
                        Some(_) => r[2].as_deref().is_none_or(|v| encode_ts(v).is_some()),
                        None => {
                            let k = CONTAINERS.iter().position(|c| *c == name).unwrap_or(0);
                            r[2] == maxima.and_then(|m| m[k].clone())
                        }
                    }
            });
        for (j, (name, _)) in STORED.iter().enumerate() {
            let v = if standard {
                let k = CONTAINERS.iter().position(|c| c == name).unwrap_or(0);
                rows[k][2].as_deref().and_then(encode_ts)
            } else {
                None
            };
            stored[j].push(v);
        }
        literal.push((!standard).then(|| rows.clone()));
    }
    for (j, (_, col)) in STORED.iter().enumerate() {
        out.push(
            *col,
            Arc::new(
                TimestampMillisecondArray::from(std::mem::take(&mut stored[j]))
                    .with_timezone("UTC"),
            ),
        );
    }
    out.push("containers_x", literal_containers(&literal)?);
    Ok(())
}

fn group_key(s: &Cols, i: usize) -> Result<GroupKey> {
    let sub = s.get("subgroup")?.as_primitive::<UInt32Type>();
    Ok((
        s.text("orcid")?.value(i).to_owned(),
        s.text("section")?.value(i).to_owned(),
        s.get("group")?.as_primitive::<UInt32Type>().value(i),
        sub.is_valid(i).then(|| sub.value(i)),
    ))
}

fn group_lm(s: &Cols, side: &GroupSide) -> Result<Vec<Option<String>>> {
    (0..s.rows)
        .map(|i| {
            let mut best = None;
            if let Some(ms) = side.members.get(&group_key(s, i)?) {
                for m in ms {
                    if let Some(v) = &m.lm {
                        bump(&mut best, v);
                    }
                }
            }
            Ok(best)
        })
        .collect()
}

pub type Ref = (Option<u16>, Option<u16>, Option<Elem>);

fn encode_group_ids(s: &Cols, side: &GroupSide) -> Result<ArrayRef> {
    let rows = read_raw_elems(s.get("external_ids")?)?;
    let none = Vec::new();
    let mut out: Vec<Option<Vec<Ref>>> = Vec::with_capacity(rows.len());
    for (i, r) in rows.into_iter().enumerate() {
        let members = side.members.get(&group_key(s, i)?).unwrap_or(&none);
        out.push(r.map(|list| {
            list.into_iter()
                .map(|e| {
                    let found = members.iter().enumerate().find_map(|(m, mem)| {
                        let Members::Inline(es) = &mem.elems else {
                            return None;
                        };
                        es.iter().position(|x| *x == e).map(|p| (m, p + 1))
                    });
                    match found {
                        Some((m, p)) if m < 1 << 16 && p < 1 << 16 => {
                            (Some(m as u16), Some(p as u16), None)
                        }
                        _ => (None, None, Some(e)),
                    }
                })
                .collect()
        }));
    }
    ref_list_array(&out)
}

pub fn ref_fields() -> Fields {
    vec![
        Field::new("m", DataType::UInt16, true),
        Field::new("p", DataType::UInt16, true),
        Field::new("lit", DataType::Struct(raw_struct_fields()), true),
    ]
    .into()
}

fn ref_list_array(rows: &[Option<Vec<Ref>>]) -> Result<ArrayRef> {
    let flat: Vec<&Ref> = rows.iter().flatten().flatten().collect();
    let lens: Vec<Option<usize>> = rows.iter().map(|r| r.as_ref().map(Vec::len)).collect();
    let default = Elem::default();
    let lits: Vec<&Elem> = flat
        .iter()
        .map(|r| r.2.as_ref().unwrap_or(&default))
        .collect();
    let lit_nulls = NullBuffer::from(flat.iter().map(|r| r.2.is_some()).collect::<Vec<_>>());
    let lit = StructArray::try_new(
        raw_struct_fields(),
        raw_children(&lits),
        (lit_nulls.null_count() > 0).then_some(lit_nulls),
    )?;
    let mut m = UInt16Builder::with_capacity(flat.len());
    let mut p = UInt16Builder::with_capacity(flat.len());
    for r in &flat {
        m.append_option(r.0);
        p.append_option(r.1);
    }
    list_of(
        ref_fields(),
        vec![Arc::new(m.finish()), Arc::new(p.finish()), Arc::new(lit)],
        &lens,
    )
}

pub fn read_refs(a: &ArrayRef) -> Result<Vec<Option<Vec<Ref>>>> {
    let list = a.as_list::<i32>();
    let s = struct_values(list)?;
    let m = child(&s, "m")?.as_primitive::<UInt16Type>();
    let p = child(&s, "p")?.as_primitive::<UInt16Type>();
    let lit = child(&s, "lit")?.as_struct();
    let lits = raw_elems_of(lit)?;
    let items = lits
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            (
                m.is_valid(i).then(|| m.value(i)),
                p.is_valid(i).then(|| p.value(i)),
                lit.is_valid(i).then_some(e),
            )
        })
        .collect();
    Ok(split(list, items))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GElem {
    Known(Elem),
    Deferred(u32, u16),
    Broken,
}

pub struct Decoded {
    pub cols: Cols,
    pub containers: Option<Cols>,
    pub groups: Option<Vec<Option<Vec<GElem>>>>,
}

pub struct DecodeCtx<'a> {
    pub templates: &'a Templates,
    pub journals: Option<&'a [String]>,
}

fn prim<T: arrow_array::ArrowPrimitiveType>(p: &Cols, name: &str) -> Result<PrimitiveArray<T>> {
    Ok(p.get(name)?.as_primitive::<T>().clone())
}

fn resolve_str(x: Option<&str>, predicted: Option<String>, bit: u32, xn: u32) -> Option<String> {
    if xn & bit != 0 {
        None
    } else if let Some(x) = x {
        Some(x.to_owned())
    } else {
        predicted
    }
}

pub fn decode(t: &Table, pkg: &RecordBatch, ctx: &DecodeCtx, side: &Side) -> Result<Decoded> {
    let p = Cols::from_batch(pkg);
    let n = p.rows;
    let mut out = Cols::new(n);
    let xn: Vec<u32> = match p.opt("xn") {
        Some(a) => a
            .as_primitive::<UInt32Type>()
            .iter()
            .map(|v| v.unwrap_or(0))
            .collect(),
        None => vec![0; n],
    };
    let mut next = 0u32;
    let mut containers = None;
    let mut groups = None;
    for tr in &t.trs {
        match tr {
            Tr::Orcid => {
                let oid = prim::<UInt64Type>(&p, "oid")?;
                out.push("orcid", strings(oid.iter().map(|v| v.map(unpack_orcid))));
            }
            Tr::Keep(c) => out.push(c.clone(), p.get(c)?.clone()),
            Tr::Ts(c, base) => {
                let x = p.text(&format!("{c}_x"))?;
                let decoded: Vec<Option<String>> = if let Some(b) = base {
                    let d = prim::<Int64Type>(&p, &format!("{c}_d"))?;
                    let base = out.text(b)?;
                    (0..n)
                        .map(|i| {
                            opt_text(x, i).map(str::to_owned).or_else(|| {
                                d.is_valid(i)
                                    .then(|| format_ts(d.value(i) + base_ms(Some(base), i)))
                            })
                        })
                        .collect()
                } else {
                    let v = prim::<TimestampMillisecondType>(&p, c)?;
                    (0..n)
                        .map(|i| {
                            opt_text(x, i)
                                .map(str::to_owned)
                                .or_else(|| v.is_valid(i).then(|| format_ts(v.value(i))))
                        })
                        .collect()
                };
                out.push(c.clone(), strings(decoded));
            }
            Tr::Derived(c, rule) => {
                let pred = predict(rule, &out)?;
                let x = p.text(&format!("{c}_x"))?;
                let bit = 1 << next;
                next += 1;
                let v: Vec<Option<String>> = pred
                    .into_iter()
                    .enumerate()
                    .map(|(i, pv)| resolve_str(opt_text(x, i), pv, bit, xn[i]))
                    .collect();
                out.push(c.clone(), strings(v));
            }
            Tr::SrcOid(pre) => {
                let oid = prim::<UInt64Type>(&p, &format!("{pre}_oid"))?;
                let x = p.text(&format!("{pre}_orcid_x"))?;
                let orcid = out.text("orcid")?;
                let v: Vec<Option<String>> = (0..n)
                    .map(|i| {
                        opt_text(x, i).map(str::to_owned).or_else(|| {
                            oid.is_valid(i).then(|| match oid.value(i) {
                                0 => orcid.value(i).to_owned(),
                                c => unpack_orcid(c),
                            })
                        })
                    })
                    .collect();
                out.push(format!("{pre}_orcid"), strings(v));
            }
            Tr::Private(pre) => {
                let c = format!("{pre}_name");
                out.push(c.clone(), p.get(&c)?.clone());
            }
            Tr::Ids => {
                let rows = read_enc_elems(p.get("external_ids")?)?;
                let raw: Vec<Option<Vec<Elem>>> = rows
                    .iter()
                    .map(|r| {
                        r.as_ref()
                            .map(|l| l.iter().map(|e| decode_elem(e, ctx.templates)).collect())
                    })
                    .collect();
                out.push("external_ids", raw_list_array(&raw)?);
            }
            Tr::TitleId => out.push("title_id", p.get("title_id")?.clone()),
            Tr::JournalId => {
                let ids = prim::<UInt32Type>(&p, "journal_id")?;
                let dict = ctx.journals.context("no journal dictionary")?;
                let v = ids
                    .iter()
                    .map(|id| id.map(|k| dict.get(k as usize).cloned().unwrap_or_default()))
                    .collect::<Vec<_>>();
                out.push("journal_title", strings(v));
            }
            Tr::IdsId => out.push("ids_id", p.get("ids_id")?.clone()),
            Tr::UrlK => {
                out.push("url_k", p.get("url_k")?.clone());
                out.push("url", p.get("url_x")?.clone());
            }
            Tr::DevMsg => {
                let tv = p.text("developer_message_t")?;
                let x = p.text("developer_message_x")?;
                let orcid = out.text("orcid")?;
                let v: Vec<Option<String>> = (0..n)
                    .map(|i| {
                        opt_text(x, i).map(str::to_owned).or_else(|| {
                            opt_text(tv, i).map(|t| t.replace(SPLIT_MARK, orcid.value(i)))
                        })
                    })
                    .collect();
                out.push("developer_message", strings(v));
            }
            Tr::Containers => {
                let Side::Persons(side) = side else {
                    bail!("persons need member maxima");
                };
                containers = Some(decode_containers(&p, &out, side)?);
            }
            Tr::GroupLm => {
                let Side::Groups(side) = side else {
                    bail!("groups need member side data");
                };
                let pred = group_lm(&out, side)?;
                let x = p.text("last_modified_x")?;
                let bit = 1 << next;
                next += 1;
                let v: Vec<Option<String>> = pred
                    .into_iter()
                    .enumerate()
                    .map(|(i, pv)| resolve_str(opt_text(x, i), pv, bit, xn[i]))
                    .collect();
                out.push("last_modified", strings(v));
            }
            Tr::GroupIds => {
                let Side::Groups(side) = side else {
                    bail!("groups need member side data");
                };
                let refs = read_refs(p.get("external_ids")?)?;
                let none = Vec::new();
                let mut v = Vec::with_capacity(n);
                for (i, r) in refs.into_iter().enumerate() {
                    let members = side.members.get(&group_key(&out, i)?).unwrap_or(&none);
                    v.push(r.map(|list| {
                        list.into_iter()
                            .map(|(m, pp, lit)| match (lit, m, pp) {
                                (Some(e), _, _) => GElem::Known(e),
                                (None, Some(m), Some(pp)) => match members.get(usize::from(m)) {
                                    Some(Member {
                                        elems: Members::Inline(es),
                                        ..
                                    }) => es
                                        .get(usize::from(pp).wrapping_sub(1))
                                        .cloned()
                                        .map_or(GElem::Broken, GElem::Known),
                                    Some(Member {
                                        elems: Members::Dict(Some(id)),
                                        ..
                                    }) => GElem::Deferred(*id, pp),
                                    _ => GElem::Broken,
                                },
                                _ => GElem::Broken,
                            })
                            .collect()
                    }));
                }
                groups = Some(v);
            }
        }
    }
    Ok(Decoded {
        cols: out,
        containers,
        groups,
    })
}

fn decode_containers(p: &Cols, out: &Cols, side: &PersonSide) -> Result<Cols> {
    let orcid = out.text("orcid")?;
    let literal = p.get("containers_x")?.as_list::<i32>();
    let stored: Vec<PrimitiveArray<TimestampMillisecondType>> = STORED
        .iter()
        .map(|(_, c)| prim::<TimestampMillisecondType>(p, c))
        .collect::<Result<_>>()?;
    let mut o = Vec::new();
    let mut name = Vec::new();
    let mut path = Vec::new();
    let mut lm = Vec::new();
    for i in 0..p.rows {
        let id = orcid.value(i);
        if literal.is_valid(i) {
            let rows = literal.value(i);
            let s = rows.as_struct();
            let cs: Vec<&StringArray> = ["container", "path", "last_modified"]
                .iter()
                .map(|f| child(s, f).map(|a| a.as_string::<i32>()))
                .collect::<Result<_>>()?;
            for k in 0..s.len() {
                o.push(Some(id.to_owned()));
                name.push(opt_text(cs[0], k).map(str::to_owned));
                path.push(opt_text(cs[1], k).map(str::to_owned));
                lm.push(opt_text(cs[2], k).map(str::to_owned));
            }
            continue;
        }
        let maxima = side.maxima.get(id);
        for (k, c) in CONTAINERS.iter().enumerate() {
            o.push(Some(id.to_owned()));
            name.push(Some((*c).to_owned()));
            path.push(Some(container_path(id, c)));
            lm.push(match STORED.iter().position(|(s, _)| s == c) {
                Some(j) => stored[j].is_valid(i).then(|| format_ts(stored[j].value(i))),
                None => maxima.and_then(|m| m[k].clone()),
            });
        }
    }
    let mut c = Cols::new(o.len());
    c.push("orcid", strings(o));
    c.push("container", strings(name));
    c.push("path", strings(path));
    c.push("last_modified", strings(lm));
    Ok(c)
}
