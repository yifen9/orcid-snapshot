use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub release: String,
    pub threads: usize,
    pub releases: BTreeMap<String, Release>,
    #[serde(skip)]
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Release {
    pub archive: String,
    pub url: String,
    pub size: u64,
    pub md5: String,
    pub doi: String,
}

impl Config {
    pub fn load(path: &Path, release: Option<String>) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text, release).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn parse(text: &str, release: Option<String>) -> Result<Self> {
        let mut config: Config = toml::from_str(text)?;
        config.sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
        if let Some(release) = release {
            config.release = release;
        }
        if !config.releases.contains_key(&config.release) {
            bail!("release {} is not in the config", config.release);
        }
        if config.threads == 0 {
            bail!("threads must be positive");
        }
        Ok(config)
    }

    pub fn entry(&self) -> &Release {
        &self.releases[&self.release]
    }

    pub fn root(&self) -> PathBuf {
        match (self.root.strip_prefix("~"), std::env::var_os("HOME")) {
            (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
            _ => self.root.clone(),
        }
    }

    pub fn raw_path(&self) -> PathBuf {
        self.root()
            .join("raw")
            .join(&self.release)
            .join(&self.entry().archive)
    }

    pub fn out_dir(&self) -> PathBuf {
        self.root().join(&self.release)
    }

    pub fn log_path(&self, task: &str) -> PathBuf {
        self.root()
            .join("log")
            .join(format!("{}-{task}.log", self.release))
    }
}
