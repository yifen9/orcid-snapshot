use md5::{Digest, Md5};
use std::collections::HashMap;

pub const SPLIT_MARK: char = '\u{2}';
pub const LITERAL_URL: u16 = u16::MAX;
pub const NK_ORDER: [u8; 7] = [1, 2, 4, 5, 6, 7, 8];
pub const NK_LITERAL: u8 = 3;

pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn shard_of(oid: u64, shards: usize) -> usize {
    (mix(oid) & (shards as u64 - 1)) as usize
}

pub fn pack_orcid(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.len() != 19 {
        return None;
    }
    let mut digits = 0u64;
    for (k, &c) in b.iter().enumerate().take(18) {
        if k % 5 == 4 {
            if c != b'-' {
                return None;
            }
        } else if c.is_ascii_digit() {
            digits = digits * 10 + u64::from(c - b'0');
        } else {
            return None;
        }
    }
    let check = match b[18] {
        c @ b'0'..=b'9' => u64::from(c - b'0'),
        b'X' => 10,
        _ => return None,
    };
    Some(digits * 16 + check)
}

pub fn unpack_orcid(code: u64) -> String {
    let d = format!("{:015}", code / 16);
    let check = match code % 16 {
        10 => 'X',
        c => char::from(b'0' + c as u8),
    };
    format!(
        "{}-{}-{}-{}{check}",
        &d[0..4],
        &d[4..8],
        &d[8..12],
        &d[12..15]
    )
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn digits(b: &[u8]) -> Option<i64> {
    b.iter().try_fold(0i64, |acc, &c| {
        c.is_ascii_digit().then(|| acc * 10 + i64::from(c - b'0'))
    })
}

fn parse_ts(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 24 {
        return None;
    }
    for (k, c) in [
        (4, b'-'),
        (7, b'-'),
        (10, b'T'),
        (13, b':'),
        (16, b':'),
        (19, b'.'),
        (23, b'Z'),
    ] {
        if b[k] != c {
            return None;
        }
    }
    let y = digits(&b[0..4])?;
    let mo = digits(&b[5..7])?;
    let d = digits(&b[8..10])?;
    let h = digits(&b[11..13])?;
    let mi = digits(&b[14..16])?;
    let se = digits(&b[17..19])?;
    let ms = digits(&b[20..23])?;
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) {
        return None;
    }
    let day = days_from_civil(y, mo, d);
    Some(((day * 24 + h) * 60 + mi) * 60_000 + se * 1000 + ms)
}

pub fn format_ts(ms: i64) -> String {
    let day = ms.div_euclid(86_400_000);
    let rest = ms.rem_euclid(86_400_000);
    let (y, m, d) = civil_from_days(day);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        rest / 3_600_000,
        rest / 60_000 % 60,
        rest / 1000 % 60,
        rest % 1000
    )
}

pub fn encode_ts(s: &str) -> Option<i64> {
    parse_ts(s).filter(|&ms| format_ts(ms) == s)
}

fn is_space(c: char) -> bool {
    c.is_ascii_whitespace()
}

pub fn nk_apply(k: u8, value: &str) -> Option<String> {
    match k {
        1 => Some(value.to_owned()),
        2 => Some(value.to_ascii_lowercase()),
        4 => Some(format!("arXiv:{value}")),
        5 => value.strip_prefix("PMC").map(str::to_owned),
        6 => {
            let head: String = value.chars().take(4).collect();
            let tail: String = value.chars().skip(4).take(4).collect();
            Some(format!("{head}-{tail}"))
        }
        7 => Some(value.replace('-', "")),
        8 => Some(value.trim_matches(is_space).to_ascii_lowercase()),
        _ => None,
    }
}

pub fn nk_encode(value: Option<&str>, normalized: Option<&str>) -> (u8, Option<String>) {
    let Some(n) = normalized else {
        return (0, None);
    };
    if let Some(v) = value {
        for k in NK_ORDER {
            if nk_apply(k, v).as_deref() == Some(n) {
                return (k, None);
            }
        }
    }
    (NK_LITERAL, Some(n.to_owned()))
}

pub fn nk_decode(k: u8, value: Option<&str>, nx: Option<&str>) -> Option<String> {
    match k {
        0 => None,
        NK_LITERAL => nx.map(str::to_owned),
        _ => value.and_then(|v| nk_apply(k, v)),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tpl {
    pub mode: u8,
    pub pre: String,
    pub suf: String,
}

pub fn template_of<'a>(
    url: &'a str,
    value: Option<&str>,
    normalized: Option<&str>,
) -> Option<(u8, &'a str, &'a str)> {
    for (mode, part) in [(b'V', value), (b'N', normalized)] {
        if let Some(p) = part
            && let Some(i) = url.find(p)
        {
            return Some((mode, &url[..i], &url[i + p.len()..]));
        }
    }
    None
}

pub fn template_key(mode: u8, pre: &str, suf: &str) -> u128 {
    let mut b = vec![mode];
    put_str(&mut b, Some(pre));
    put_str(&mut b, Some(suf));
    digest(&b)
}

pub struct Templates {
    pub list: Vec<Tpl>,
    index: HashMap<u128, u16>,
}

impl Templates {
    pub fn new(list: Vec<Tpl>) -> Self {
        let index = list
            .iter()
            .enumerate()
            .map(|(i, t)| (template_key(t.mode, &t.pre, &t.suf), (i + 1) as u16))
            .collect();
        Self { list, index }
    }

    pub fn id(&self, mode: u8, pre: &str, suf: &str) -> Option<u16> {
        let id = *self.index.get(&template_key(mode, pre, suf))?;
        let t = &self.list[usize::from(id) - 1];
        (t.mode == mode && t.pre == pre && t.suf == suf).then_some(id)
    }

    pub fn get(&self, id: u16) -> Option<&Tpl> {
        self.list.get(usize::from(id).checked_sub(1)?)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Elem {
    pub ty: Option<String>,
    pub value: Option<String>,
    pub normalized: Option<String>,
    pub tr: Option<bool>,
    pub ec: Option<String>,
    pub em: Option<String>,
    pub et: Option<bool>,
    pub url: Option<String>,
    pub rel: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Enc {
    pub ty: Option<String>,
    pub value: Option<String>,
    pub nk: u8,
    pub nx: Option<String>,
    pub tr_x: Option<bool>,
    pub ec: Option<String>,
    pub em_x: Option<String>,
    pub et_x: Option<bool>,
    pub ut: u16,
    pub ux: Option<String>,
    pub rel: Option<String>,
    pub xn: u8,
}

fn predicted_message(ty: Option<&str>, value: Option<&str>, ec: Option<&str>) -> Option<String> {
    match (ec, ty, value) {
        (Some(_), Some(t), Some(v)) => Some(format!("Cannot normalize identifier value {t}:{v}")),
        _ => None,
    }
}

fn exception<T: PartialEq + Clone>(
    source: &Option<T>,
    predicted: &Option<T>,
    bit: u8,
    xn: &mut u8,
) -> Option<T> {
    if source == predicted {
        None
    } else if source.is_none() {
        *xn |= bit;
        None
    } else {
        source.clone()
    }
}

fn resolve<T: Clone>(x: &Option<T>, predicted: Option<T>, bit: u8, xn: u8) -> Option<T> {
    if xn & bit != 0 {
        None
    } else if x.is_some() {
        x.clone()
    } else {
        predicted
    }
}

pub fn encode_elem(e: &Elem, templates: &Templates) -> Enc {
    let (nk, nx) = nk_encode(e.value.as_deref(), e.normalized.as_deref());
    let mut xn = 0u8;
    let tr_x = exception(&e.tr, &e.normalized.as_ref().map(|_| true), 1, &mut xn);
    let em_x = exception(
        &e.em,
        &predicted_message(e.ty.as_deref(), e.value.as_deref(), e.ec.as_deref()),
        2,
        &mut xn,
    );
    let et_x = exception(&e.et, &e.ec.as_ref().map(|_| true), 4, &mut xn);
    let (ut, ux) = match &e.url {
        None => (0, None),
        Some(u) => match template_of(u, e.value.as_deref(), e.normalized.as_deref())
            .and_then(|(m, p, s)| templates.id(m, p, s))
        {
            Some(id) => (id, None),
            None => (LITERAL_URL, Some(u.clone())),
        },
    };
    Enc {
        ty: e.ty.clone(),
        value: e.value.clone(),
        nk,
        nx,
        tr_x,
        ec: e.ec.clone(),
        em_x,
        et_x,
        ut,
        ux,
        rel: e.rel.clone(),
        xn,
    }
}

pub fn decode_elem(x: &Enc, templates: &Templates) -> Elem {
    let normalized = nk_decode(x.nk, x.value.as_deref(), x.nx.as_deref());
    let tr = resolve(&x.tr_x, normalized.as_ref().map(|_| true), 1, x.xn);
    let em = resolve(
        &x.em_x,
        predicted_message(x.ty.as_deref(), x.value.as_deref(), x.ec.as_deref()),
        2,
        x.xn,
    );
    let et = resolve(&x.et_x, x.ec.as_ref().map(|_| true), 4, x.xn);
    let url = match x.ut {
        0 => None,
        LITERAL_URL => x.ux.clone(),
        id => templates.get(id).and_then(|t| {
            let middle = if t.mode == b'V' {
                x.value.as_deref()
            } else {
                normalized.as_deref()
            };
            middle.map(|m| format!("{}{m}{}", t.pre, t.suf))
        }),
    };
    Elem {
        ty: x.ty.clone(),
        value: x.value.clone(),
        normalized,
        tr,
        ec: x.ec.clone(),
        em,
        et,
        url,
        rel: x.rel.clone(),
    }
}

pub fn put_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        None => out.push(1),
        Some(s) => {
            out.push(2);
            for &b in s.as_bytes() {
                if b == 0 {
                    out.extend_from_slice(&[0, 0xFF]);
                } else {
                    out.push(b);
                }
            }
            out.extend_from_slice(&[0, 1]);
        }
    }
}

pub fn put_bool(out: &mut Vec<u8>, b: Option<bool>) {
    match b {
        None => out.push(1),
        Some(v) => out.extend_from_slice(&[2, u8::from(v)]),
    }
}

fn take_str(b: &[u8], at: &mut usize) -> Option<Option<String>> {
    let tag = *b.get(*at)?;
    *at += 1;
    if tag == 1 {
        return Some(None);
    }
    let mut out = Vec::new();
    loop {
        let c = *b.get(*at)?;
        *at += 1;
        if c != 0 {
            out.push(c);
            continue;
        }
        let next = *b.get(*at)?;
        *at += 1;
        if next == 1 {
            return String::from_utf8(out).ok().map(Some);
        }
        out.push(0);
    }
}

fn take_bool(b: &[u8], at: &mut usize) -> Option<Option<bool>> {
    let tag = *b.get(*at)?;
    *at += 1;
    if tag == 1 {
        return Some(None);
    }
    let v = *b.get(*at)?;
    *at += 1;
    Some(Some(v == 1))
}

pub fn put_elem(out: &mut Vec<u8>, e: &Elem) {
    put_str(out, e.ty.as_deref());
    put_str(out, e.value.as_deref());
    put_str(out, e.normalized.as_deref());
    put_bool(out, e.tr);
    put_str(out, e.ec.as_deref());
    put_str(out, e.em.as_deref());
    put_bool(out, e.et);
    put_str(out, e.url.as_deref());
    put_str(out, e.rel.as_deref());
}

pub fn ser_list(list: &[Elem]) -> Vec<u8> {
    let mut out = Vec::new();
    for e in list {
        put_elem(&mut out, e);
    }
    out
}

pub fn ser_elem(e: &Elem) -> Vec<u8> {
    let mut out = Vec::new();
    put_elem(&mut out, e);
    out
}

pub fn de_list(b: &[u8]) -> Option<Vec<Elem>> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < b.len() {
        out.push(Elem {
            ty: take_str(b, &mut at)?,
            value: take_str(b, &mut at)?,
            normalized: take_str(b, &mut at)?,
            tr: take_bool(b, &mut at)?,
            ec: take_str(b, &mut at)?,
            em: take_str(b, &mut at)?,
            et: take_bool(b, &mut at)?,
            url: take_str(b, &mut at)?,
            rel: take_str(b, &mut at)?,
        });
    }
    Some(out)
}

pub fn digest(b: &[u8]) -> u128 {
    u128::from_le_bytes(Md5::digest(b).into())
}
