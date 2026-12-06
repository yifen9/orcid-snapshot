use crate::config::{Config, Release};
use crate::io::{Log, write_bytes, write_json};
use crate::record::{self, Outcome, ParseStats, Parsed, Samples, UNPARSED_SAMPLES};
use crate::tables::{self, ALL, Row, RowStats, TABLES};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, bounded};
use md5::{Digest, Md5};
use serde::Serialize;
use sha2::Sha256;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const JOB_QUEUE: usize = 1 << 10;
const EVENT_QUEUE: usize = 1 << 10;
const WRITE_QUEUE: usize = 1 << 1;
const READ_BUFFER: usize = 1 << 20;
const PROGRESS: u64 = 1 << 16;
const MIB: f64 = (1u64 << 20) as f64;

struct Job {
    seq: u64,
    block: usize,
    member: String,
    stem: String,
    bytes: Vec<u8>,
}

enum Event {
    Opened {
        block: usize,
        name: String,
    },
    Closed {
        block: usize,
        members: u64,
    },
    Parsed {
        block: usize,
        member: String,
        outcome: std::result::Result<Parsed, String>,
    },
}

struct Block {
    name: String,
    expected: Option<u64>,
    received: u64,
    tables: Vec<Vec<Row>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileEntry {
    pub path: String,
    pub rows: u64,
    pub sha256: String,
}

#[derive(Serialize)]
struct Manifest<'a> {
    release: &'a str,
    #[serde(flatten)]
    entry: &'a Release,
    files: &'a [FileEntry],
}

struct Counter<R> {
    inner: R,
    bytes: Arc<AtomicU64>,
    md5: Option<Md5>,
}

impl<R: Read> Read for Counter<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if let Some(md5) = &mut self.md5 {
            md5.update(&buf[..n]);
        }
        self.bytes.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

#[derive(Default)]
struct ReaderReport {
    members: u64,
    skipped_entries: BTreeMap<String, u64>,
    blocks: u64,
    reappeared: Vec<String>,
    dir_mismatches: Samples<UNPARSED_SAMPLES>,
    errors: Vec<(String, String)>,
    failure: Option<String>,
    md5: Option<String>,
    trailing_inflated_bytes: u64,
    trailing_compressed_bytes: u64,
    seconds: f64,
}

#[derive(Debug, Serialize)]
struct Audit<'a> {
    unmapped_total: u64,
    unmapped: &'a BTreeMap<String, Samples<{ record::UNMAPPED_SAMPLES }>>,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub release: String,
    pub doi: String,
    pub archive: String,
    pub out: String,
    pub git_rev: String,
    pub config_sha256: String,
    pub threads: usize,
    pub members_read: u64,
    pub records_parsed: u64,
    pub unavailable_records: u64,
    pub errors: u64,
    pub unmapped_total: u64,
    pub skipped_entries: BTreeMap<String, u64>,
    pub blocks: u64,
    pub reappeared_dirs: Vec<String>,
    #[serde(flatten)]
    pub row_stats: RowStats,
    pub unparsed: BTreeMap<String, Samples<UNPARSED_SAMPLES>>,
    pub orcid_mismatches: Samples<UNPARSED_SAMPLES>,
    pub dir_mismatches: Samples<UNPARSED_SAMPLES>,
    pub archive_md5: Option<String>,
    pub expected_md5: Option<String>,
    pub md5_ok: Option<bool>,
    pub compressed_bytes: u64,
    pub inflated_bytes: u64,
    pub trailing_compressed_bytes: u64,
    pub trailing_inflated_bytes: u64,
    pub reader_seconds: f64,
    pub inflate_mib_per_second: f64,
    pub wall_seconds: f64,
    pub failure: Option<String>,
}

fn member_parts(path: &str) -> Option<(String, String)> {
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    let [_, dir, file] = parts.as_slice() else {
        return None;
    };
    let stem = file.strip_suffix(".xml")?;
    let safe = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    };
    (safe(dir) && safe(stem)).then(|| ((*dir).to_owned(), stem.to_owned()))
}

fn entry_kind(kind: tar::EntryType) -> String {
    format!("{kind:?}").to_ascii_lowercase()
}

struct Reader<'a> {
    jobs: Sender<Job>,
    events: Sender<Event>,
    log: &'a Log,
    compressed: Arc<AtomicU64>,
    inflated: Arc<AtomicU64>,
    size: u64,
    start: Instant,
    report: ReaderReport,
    current: Option<(usize, String, u64)>,
    seen: HashMap<String, u32>,
}

impl Reader<'_> {
    fn close(&mut self) -> Result<()> {
        if let Some((block, _, members)) = self.current.take() {
            self.events.send(Event::Closed { block, members })?;
        }
        Ok(())
    }

    fn entry<R: Read>(&mut self, entry: std::io::Result<tar::Entry<R>>) -> Result<()> {
        let mut entry = entry?;
        let member = String::from_utf8_lossy(&entry.path_bytes()).into_owned();
        let kind = entry.header().entry_type();
        if !kind.is_file() {
            *self
                .report
                .skipped_entries
                .entry(entry_kind(kind))
                .or_default() += 1;
            return Ok(());
        }
        let seq = self.report.members;
        self.report.members += 1;
        if self.report.members.is_multiple_of(PROGRESS) {
            let seconds = self.start.elapsed().as_secs_f64();
            let compressed = self.compressed.load(Ordering::Relaxed) as f64;
            self.log.line(&format!(
                "read {} members, {:.2}% of archive, inflate {:.0} MiB/s",
                self.report.members,
                100.0 * compressed / self.size.max(1) as f64,
                self.inflated.load(Ordering::Relaxed) as f64 / MIB / seconds.max(1e-9),
            ));
        }
        let Some((dir, stem)) = member_parts(&member) else {
            self.report
                .errors
                .push((member, "unexpected member path".to_owned()));
            return Ok(());
        };
        let tail = stem.len().saturating_sub(dir.len());
        if !stem[tail..].eq_ignore_ascii_case(&dir) {
            self.report.dir_mismatches.add(&stem, &member);
        }
        let mut bytes = Vec::with_capacity(usize::try_from(entry.size()).unwrap_or(0));
        entry
            .read_to_end(&mut bytes)
            .with_context(|| format!("reading {member}"))?;
        if self.current.as_ref().is_none_or(|(_, d, _)| *d != dir) {
            self.close()?;
            let block = self.report.blocks as usize;
            self.report.blocks += 1;
            let k = self.seen.entry(dir.clone()).or_default();
            let name = if *k == 0 {
                dir.clone()
            } else {
                format!("{dir}-{k}")
            };
            if *k > 0 {
                self.report.reappeared.push(name.clone());
            }
            *k += 1;
            self.events.send(Event::Opened { block, name })?;
            self.current = Some((block, dir, 0));
        }
        let Some((block, _, members)) = &mut self.current else {
            bail!("no open block");
        };
        *members += 1;
        self.jobs.send(Job {
            seq,
            block: *block,
            member,
            stem,
            bytes,
        })?;
        Ok(())
    }
}

fn read(
    archive: &Path,
    jobs: Sender<Job>,
    events: Sender<Event>,
    log: &Log,
    compressed: Arc<AtomicU64>,
    inflated: Arc<AtomicU64>,
) -> ReaderReport {
    let start = Instant::now();
    let mut reader = Reader {
        jobs,
        events,
        log,
        compressed: Arc::clone(&compressed),
        inflated: Arc::clone(&inflated),
        size: 0,
        start,
        report: ReaderReport::default(),
        current: None,
        seen: HashMap::new(),
    };
    let result = (|| -> Result<()> {
        let file = File::open(archive).with_context(|| format!("opening {}", archive.display()))?;
        reader.size = file.metadata()?.len();
        let hashed = Counter {
            inner: file,
            bytes: compressed,
            md5: Some(Md5::new()),
        };
        let gz = flate2::bufread::GzDecoder::new(BufReader::with_capacity(READ_BUFFER, hashed));
        let mut tar = tar::Archive::new(Counter {
            inner: gz,
            bytes: Arc::clone(&inflated),
            md5: None,
        });
        for entry in tar.entries()? {
            reader.entry(entry)?;
        }
        reader.close()?;
        let mut gz = tar.into_inner().inner;
        reader.report.trailing_inflated_bytes = std::io::copy(&mut gz, &mut std::io::sink())?;
        let mut buffered = gz.into_inner();
        reader.report.trailing_compressed_bytes =
            std::io::copy(&mut buffered, &mut std::io::sink())?;
        let hashed = buffered.into_inner();
        reader.report.md5 = hashed.md5.map(|m| format!("{:x}", m.finalize()));
        Ok(())
    })();
    if let Err(e) = result {
        let _ = reader.close();
        let text = format!("{e:#}");
        reader
            .report
            .errors
            .push((archive.display().to_string(), text.clone()));
        reader.report.failure = Some(text);
    }
    reader.report.seconds = start.elapsed().as_secs_f64();
    reader.report
}

fn work(jobs: Receiver<Job>, events: Sender<Event>) -> ParseStats {
    let mut stats = ParseStats::default();
    for job in jobs {
        let outcome =
            record::parse(&job.stem, &job.bytes, job.seq, &mut stats).map_err(|e| format!("{e:#}"));
        if events
            .send(Event::Parsed {
                block: job.block,
                member: job.member,
                outcome,
            })
            .is_err()
        {
            break;
        }
    }
    stats
}

#[derive(Default)]
struct Collected {
    records: u64,
    unavailable: u64,
    errors: Vec<(String, String)>,
}

fn collect(events: Receiver<Event>, blocks_out: Sender<Block>) -> Collected {
    let mut blocks: HashMap<usize, Block> = HashMap::new();
    let mut collected = Collected::default();
    for event in events {
        let id = match event {
            Event::Opened { block, name } => {
                blocks.insert(
                    block,
                    Block {
                        name,
                        expected: None,
                        received: 0,
                        tables: ALL.iter().map(|_| Vec::new()).collect(),
                    },
                );
                block
            }
            Event::Closed { block, members } => {
                if let Some(b) = blocks.get_mut(&block) {
                    b.expected = Some(members);
                }
                block
            }
            Event::Parsed {
                block,
                member,
                outcome,
            } => {
                if let Some(b) = blocks.get_mut(&block) {
                    b.received += 1;
                    match outcome {
                        Ok(parsed) => {
                            match parsed.outcome {
                                Outcome::Record => collected.records += 1,
                                Outcome::Unavailable => collected.unavailable += 1,
                            }
                            for (into, rows) in b.tables.iter_mut().zip(parsed.rows) {
                                into.extend(rows);
                            }
                        }
                        Err(text) => collected.errors.push((member, text)),
                    }
                }
                block
            }
        };
        if blocks
            .get(&id)
            .is_some_and(|b| b.expected == Some(b.received))
            && let Some(b) = blocks.remove(&id)
            && blocks_out.send(b).is_err()
        {
            break;
        }
    }
    collected
}

fn hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_table(out: &Path, path: String, batch: &arrow_array::RecordBatch) -> Result<FileEntry> {
    let bytes = tables::encode(batch)?;
    write_bytes(&out.join(&path), &bytes)?;
    Ok(FileEntry {
        path,
        rows: batch.num_rows() as u64,
        sha256: hex(&bytes),
    })
}

fn write_block(out: &Path, mut block: Block, stats: &mut RowStats) -> Result<Vec<FileEntry>> {
    let name = &block.name;
    ALL.iter()
        .zip(block.tables.iter_mut())
        .map(|(t, rows)| {
            let batch = tables::batch(*t, rows, stats)?;
            write_table(
                out,
                format!("{}/{name}.parquet", tables::table(*t).name),
                &batch,
            )
        })
        .collect()
}

fn write(
    out: &Path,
    blocks: Receiver<Block>,
    log: &Log,
) -> (Vec<FileEntry>, RowStats, Vec<String>) {
    let mut files = Vec::new();
    let mut stats = RowStats::default();
    let mut failures = Vec::new();
    for block in blocks {
        let name = block.name.clone();
        let persons = block.tables[0].len();
        match write_block(out, block, &mut stats) {
            Ok(written) => {
                files.extend(written);
                log.line(&format!("wrote {name}: {persons} persons"));
            }
            Err(e) => {
                let text = format!("writing {name}: {e:#}");
                log.line(&text);
                failures.push(text);
            }
        }
    }
    (files, stats, failures)
}

fn clear(out: &Path) -> Result<()> {
    for table in &*TABLES {
        let dir = out.join(table.name);
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.ends_with(".parquet") || name.ends_with(".parquet.tmp") {
                std::fs::remove_file(&path)
                    .with_context(|| format!("removing {}", path.display()))?;
            }
        }
    }
    Ok(())
}

pub fn run(config: &Config, archive: Option<PathBuf>, out: Option<PathBuf>) -> Result<Summary> {
    let wall = Instant::now();
    let expected_md5 = archive.is_none().then(|| config.entry().md5.clone());
    let archive = archive.unwrap_or_else(|| config.raw_path());
    let out = out.unwrap_or_else(|| config.out_dir());
    let log = Log::open(&config.log_path("extract"))?;
    log.line(&format!(
        "extract {} from {} into {} with {} threads, rev {}",
        config.release,
        archive.display(),
        out.display(),
        config.threads,
        env!("GIT_REV")
    ));
    clear(&out)?;
    let compressed = Arc::new(AtomicU64::new(0));
    let inflated = Arc::new(AtomicU64::new(0));
    let writers = (config.threads / 4).max(1);
    let (report, collected, parse_stats, written) = std::thread::scope(|scope| {
        let (job_tx, job_rx) = bounded::<Job>(JOB_QUEUE);
        let (event_tx, event_rx) = bounded::<Event>(EVENT_QUEUE);
        let (block_tx, block_rx) = bounded::<Block>(WRITE_QUEUE);
        let reader = {
            let event_tx = event_tx.clone();
            let (log, archive) = (&log, &archive);
            let (compressed, inflated) = (Arc::clone(&compressed), Arc::clone(&inflated));
            scope.spawn(move || read(archive, job_tx, event_tx, log, compressed, inflated))
        };
        let workers: Vec<_> = (0..config.threads)
            .map(|_| {
                let (job_rx, event_tx) = (job_rx.clone(), event_tx.clone());
                scope.spawn(move || work(job_rx, event_tx))
            })
            .collect();
        drop((job_rx, event_tx));
        let collector = scope.spawn(move || collect(event_rx, block_tx));
        let writer_handles: Vec<_> = (0..writers)
            .map(|_| {
                let (block_rx, log, out) = (block_rx.clone(), &log, &out);
                scope.spawn(move || write(out, block_rx, log))
            })
            .collect();
        drop(block_rx);
        let report = reader.join().expect("reader thread panicked");
        let mut parse_stats = ParseStats::default();
        for w in workers {
            parse_stats.merge(w.join().expect("worker thread panicked"));
        }
        let collected = collector.join().expect("collector thread panicked");
        let written: Vec<_> = writer_handles
            .into_iter()
            .map(|w| w.join().expect("writer thread panicked"))
            .collect();
        (report, collected, parse_stats, written)
    });
    let mut files = Vec::new();
    let mut row_stats = RowStats::default();
    row_stats.ensure();
    let mut failures = Vec::new();
    for (f, s, e) in written {
        files.extend(f);
        row_stats.merge(s);
        failures.extend(e);
    }
    let mut errors = report.errors;
    errors.extend(collected.errors);
    let error_count = errors.len() as u64;
    let batch = tables::errors(&mut errors, &mut row_stats)?;
    files.push(write_table(&out, "errors.parquet".to_owned(), &batch)?);
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let unmapped_total = parse_stats.unmapped_total();
    write_json(
        &out.join("audit.json"),
        &Audit {
            unmapped_total,
            unmapped: &parse_stats.unmapped,
        },
    )?;
    write_json(
        &out.join("manifest.json"),
        &Manifest {
            release: &config.release,
            entry: config.entry(),
            files: &files,
        },
    )?;
    let compressed_bytes = compressed.load(Ordering::Relaxed);
    let inflated_bytes = inflated.load(Ordering::Relaxed);
    let md5_ok = match (&report.md5, &expected_md5) {
        (Some(actual), Some(expected)) => Some(actual.eq_ignore_ascii_case(expected)),
        _ => None,
    };
    let summary = Summary {
        release: config.release.clone(),
        doi: config.entry().doi.clone(),
        archive: archive.display().to_string(),
        out: out.display().to_string(),
        git_rev: env!("GIT_REV").to_owned(),
        config_sha256: config.sha256.clone(),
        threads: config.threads,
        members_read: report.members,
        records_parsed: collected.records,
        unavailable_records: collected.unavailable,
        errors: error_count,
        unmapped_total,
        skipped_entries: report.skipped_entries,
        blocks: report.blocks,
        reappeared_dirs: report.reappeared,
        row_stats,
        unparsed: parse_stats.unparsed,
        orcid_mismatches: parse_stats.orcid_mismatches,
        dir_mismatches: report.dir_mismatches,
        archive_md5: report.md5,
        expected_md5,
        md5_ok,
        compressed_bytes,
        inflated_bytes,
        trailing_compressed_bytes: report.trailing_compressed_bytes,
        trailing_inflated_bytes: report.trailing_inflated_bytes,
        reader_seconds: report.seconds,
        inflate_mib_per_second: inflated_bytes as f64 / MIB / report.seconds.max(1e-9),
        wall_seconds: wall.elapsed().as_secs_f64(),
        failure: report.failure.clone(),
    };
    write_json(&out.join("extract-summary.json"), &summary)?;
    log.line(&format!(
        "done: members {} records {} unavailable {} errors {} unmapped {} rows {:?} in {:.1}s",
        summary.members_read,
        summary.records_parsed,
        summary.unavailable_records,
        summary.errors,
        summary.unmapped_total,
        summary.row_stats.rows,
        summary.wall_seconds
    ));
    if let Some(failure) = report.failure {
        bail!("archive read failed: {failure}");
    }
    if !failures.is_empty() {
        bail!("{} parts failed to write: {}", failures.len(), failures[0]);
    }
    if md5_ok == Some(false) {
        bail!(
            "archive md5 {} does not match {}",
            summary.archive_md5.as_deref().unwrap_or(""),
            summary.expected_md5.as_deref().unwrap_or("")
        );
    }
    if unmapped_total > 0 {
        log.line(&format!(
            "UNMAPPED AUDIT TOTAL {unmapped_total}: see {}",
            out.join("audit.json").display()
        ));
        bail!("unmapped audit total is {unmapped_total}, not zero");
    }
    Ok(summary)
}
