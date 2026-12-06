use crate::config::Config;
use crate::io::Log;
use anyhow::{Context, Result, bail};
use md5::{Digest, Md5};
use reqwest::StatusCode;
use reqwest::blocking::Client;
use reqwest::header::RANGE;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::thread::sleep;
use std::time::{Duration, Instant};

const ATTEMPTS: u32 = 1 << 5;
const BUFFER: usize = 1 << 20;
const PROGRESS: u64 = 1 << 30;
const STALL: Duration = Duration::from_secs(1 << 6);
const CONNECT: Duration = Duration::from_secs(1 << 5);
const BACKOFF_CAP: u64 = 1 << 8;
const USER_AGENT: &str = concat!("orcid-snapshot/", env!("CARGO_PKG_VERSION"));

fn md5_file(path: &Path, log: &Log) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut md5 = Md5::new();
    let mut buffer = vec![0u8; BUFFER];
    let start = Instant::now();
    let mut done = 0u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        md5.update(&buffer[..n]);
        done += n as u64;
        if done % PROGRESS < n as u64 {
            log.line(&format!(
                "md5 {} GiB in {:.0}s",
                done >> 30,
                start.elapsed().as_secs_f64()
            ));
        }
    }
    Ok(format!("{:x}", md5.finalize()))
}

fn verify(path: &Path, size: u64, md5: &str, log: &Log) -> Result<()> {
    let actual_size = std::fs::metadata(path)?.len();
    if actual_size != size {
        bail!(
            "{} has {actual_size} bytes, expected {size}",
            path.display()
        );
    }
    let actual = md5_file(path, log)?;
    if !actual.eq_ignore_ascii_case(md5) {
        bail!("{} has md5 {actual}, expected {md5}", path.display());
    }
    log.line(&format!(
        "verified {} ({size} bytes, md5 {actual})",
        path.display()
    ));
    Ok(())
}

fn attempt(client: &Client, url: &str, part: &Path, size: u64, log: &Log) -> Result<()> {
    let offset = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if offset > size {
        bail!("{} is larger than {size} bytes", part.display());
    }
    if offset == size {
        return Ok(());
    }
    let mut request = client.get(url);
    if offset > 0 {
        request = request.header(RANGE, format!("bytes={offset}-"));
    }
    let mut response = request.send()?;
    let status = response.status();
    let mut written = offset;
    let file = match status {
        StatusCode::PARTIAL_CONTENT if offset > 0 => OpenOptions::new().append(true).open(part)?,
        StatusCode::OK => {
            written = 0;
            File::create(part)?
        }
        other => bail!("{url} answered {other}"),
    };
    log.line(&format!("downloading {url} from byte {written} ({status})"));
    let mut writer = BufWriter::with_capacity(BUFFER, file);
    let mut buffer = vec![0u8; BUFFER];
    let start = Instant::now();
    let first = written;
    loop {
        let n = response.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buffer[..n])?;
        if (written + n as u64) / PROGRESS != written / PROGRESS {
            log.line(&format!(
                "{:.2}% at {:.1} MiB/s",
                100.0 * (written + n as u64) as f64 / size as f64,
                (written + n as u64 - first) as f64
                    / f64::from(1u32 << 20)
                    / start.elapsed().as_secs_f64().max(1e-9)
            ));
        }
        written += n as u64;
    }
    writer
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    if written != size {
        bail!("stream ended at {written} of {size} bytes");
    }
    Ok(())
}

pub fn run(config: &Config) -> Result<()> {
    let entry = config.entry();
    let path = config.raw_path();
    let log = Log::open(&config.log_path("fetch"))?;
    if path.exists() {
        log.line(&format!("{} exists, verifying", path.display()));
        return verify(&path, entry.size, &entry.md5, &log);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    let part = PathBuf::from(path.parent().unwrap_or(Path::new("."))).join(name);
    let client = Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT)
        .timeout(STALL)
        .build()?;
    let mut tries = 0;
    loop {
        match attempt(&client, &entry.url, &part, entry.size, &log) {
            Ok(()) => break,
            Err(e) => {
                tries += 1;
                log.line(&format!("attempt {tries} failed: {e:#}"));
                if tries >= ATTEMPTS {
                    bail!("giving up after {tries} attempts: {e:#}");
                }
                sleep(Duration::from_secs((1u64 << tries.min(8)).min(BACKOFF_CAP)));
            }
        }
    }
    verify(&part, entry.size, &entry.md5, &log)?;
    std::fs::rename(&part, &path).with_context(|| format!("renaming to {}", path.display()))?;
    log.line(&format!("fetched {}", path.display()));
    Ok(())
}
