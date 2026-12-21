use super::codec::Elem;
use super::codec::{Tpl, digest, template_key, template_of};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const PARTS: usize = 1 << 6;
const MASK: u128 = !((1u128 << 32) - 1);
const BUFFER: usize = 1 << 20;

pub struct Lookup {
    entries: Vec<u128>,
}

impl Lookup {
    pub fn from_digests(digests: Vec<u128>) -> Self {
        let mut entries: Vec<u128> = digests
            .into_iter()
            .enumerate()
            .map(|(i, h)| (h & MASK) | i as u128)
            .collect();
        entries.par_sort_unstable();
        Self { entries }
    }

    pub fn get(&self, b: &[u8]) -> Option<u32> {
        let h = digest(b) & MASK;
        let i = self.entries.partition_point(|e| e & MASK < h);
        self.entries
            .get(i)
            .filter(|e| *e & MASK == h)
            .map(|e| *e as u32)
    }
}

struct Part {
    seen: HashSet<u128>,
    out: BufWriter<File>,
}

pub struct DictBuilder {
    dir: PathBuf,
    parts: Vec<Mutex<Part>>,
}

fn write_record(w: &mut impl Write, h: u128, b: &[u8]) -> Result<()> {
    w.write_all(&h.to_le_bytes())?;
    w.write_all(&(b.len() as u32).to_le_bytes())?;
    w.write_all(b)?;
    Ok(())
}

fn read_record(r: &mut impl Read) -> Result<Option<(u128, Vec<u8>)>> {
    let mut h = [0u8; 16];
    match r.read_exact(&mut h) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let mut l = [0u8; 4];
    r.read_exact(&mut l)?;
    let mut b = vec![0u8; u32::from_le_bytes(l) as usize];
    r.read_exact(&mut b)?;
    Ok(Some((u128::from_le_bytes(h), b)))
}

fn lock<T>(m: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>> {
    m.lock().map_err(|_| anyhow::anyhow!("lock poisoned"))
}

impl DictBuilder {
    pub fn new(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let parts = (0..PARTS)
            .map(|p| -> Result<Mutex<Part>> {
                let path = dir.join(format!("in-{p}"));
                Ok(Mutex::new(Part {
                    seen: HashSet::new(),
                    out: BufWriter::with_capacity(
                        BUFFER,
                        File::create(&path)
                            .with_context(|| format!("creating {}", path.display()))?,
                    ),
                }))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            dir: dir.to_path_buf(),
            parts,
        })
    }

    pub fn add(&self, values: Vec<Vec<u8>>) -> Result<()> {
        let mut by: Vec<Vec<(u128, Vec<u8>)>> = (0..PARTS).map(|_| Vec::new()).collect();
        for v in values {
            let h = digest(&v);
            by[(h as usize) & (PARTS - 1)].push((h, v));
        }
        for (p, items) in by.into_iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let mut part = lock(&self.parts[p])?;
            for (h, v) in items {
                if part.seen.insert(h) {
                    write_record(&mut part.out, h, &v)?;
                }
            }
        }
        Ok(())
    }

    pub fn seal(self) -> Result<Sealed> {
        for part in self.parts {
            let part = part
                .into_inner()
                .map_err(|_| anyhow::anyhow!("lock poisoned"))?;
            drop(part.seen);
            part.out
                .into_inner()
                .map_err(|e| e.into_error())?
                .sync_all()?;
        }
        Ok(Sealed { dir: self.dir })
    }
}

pub struct Sealed {
    dir: PathBuf,
}

impl Sealed {
    pub fn finish(self, mut emit: impl FnMut(&[u8]) -> Result<()>) -> Result<Lookup> {
        let dir = self.dir.clone();
        (0..PARTS).into_par_iter().try_for_each(|p| -> Result<()> {
            let input = dir.join(format!("in-{p}"));
            let mut r = BufReader::with_capacity(BUFFER, File::open(&input)?);
            let mut items = Vec::new();
            while let Some(rec) = read_record(&mut r)? {
                items.push(rec);
            }
            items.sort_unstable_by(|a, b| a.1.cmp(&b.1));
            let mut w =
                BufWriter::with_capacity(BUFFER, File::create(dir.join(format!("run-{p}")))?);
            for (h, b) in &items {
                write_record(&mut w, *h, b)?;
            }
            w.into_inner().map_err(|e| e.into_error())?;
            std::fs::remove_file(&input)?;
            Ok(())
        })?;
        let mut readers = (0..PARTS)
            .map(|p| -> Result<BufReader<File>> {
                Ok(BufReader::with_capacity(
                    BUFFER,
                    File::open(dir.join(format!("run-{p}")))?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut heap = BinaryHeap::new();
        for (p, r) in readers.iter_mut().enumerate() {
            if let Some((h, b)) = read_record(r)? {
                heap.push(Reverse((b, h, p)));
            }
        }
        let mut entries = Vec::new();
        while let Some(Reverse((b, h, p))) = heap.pop() {
            emit(&b)?;
            entries.push((h & MASK) | entries.len() as u128);
            if let Some((h2, b2)) = read_record(&mut readers[p])? {
                heap.push(Reverse((b2, h2, p)));
            }
        }
        drop(readers);
        std::fs::remove_dir_all(&dir)?;
        entries.par_sort_unstable();
        Ok(Lookup { entries })
    }
}

type Counts = HashMap<u128, (u64, Tpl)>;

#[derive(Default)]
pub struct TemplateCounter {
    counts: Mutex<Counts>,
}

impl TemplateCounter {
    pub fn add(&self, elems: &[Elem]) -> Result<()> {
        let mut local: Counts = HashMap::new();
        for e in elems {
            let Some(url) = &e.url else {
                continue;
            };
            let Some((mode, pre, suf)) =
                template_of(url, e.value.as_deref(), e.normalized.as_deref())
            else {
                continue;
            };
            local
                .entry(template_key(mode, pre, suf))
                .or_insert_with(|| {
                    (
                        0,
                        Tpl {
                            mode,
                            pre: pre.to_owned(),
                            suf: suf.to_owned(),
                        },
                    )
                })
                .0 += 1;
        }
        let mut g = lock(&self.counts)?;
        for (k, (c, t)) in local {
            g.entry(k).or_insert((0, t)).0 += c;
        }
        Ok(())
    }

    pub fn finish(self) -> Result<(Vec<Tpl>, u64, u64)> {
        let counts = self
            .counts
            .into_inner()
            .map_err(|_| anyhow::anyhow!("lock poisoned"))?;
        let distinct = counts.len() as u64;
        let total: u64 = counts.values().map(|v| v.0).sum();
        let mut kept: Vec<(u64, Tpl)> = counts.into_values().filter(|v| v.0 >= 2).collect();
        kept.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        kept.truncate(usize::from(u16::MAX) - 1);
        Ok((kept.into_iter().map(|v| v.1).collect(), distinct, total))
    }
}
