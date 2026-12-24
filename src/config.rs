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
    #[serde(rename = "ref")]
    pub reference: Reference,
    pub openalex: OpenAlex,
    #[serde(default)]
    pub align: Option<Align>,
    #[serde(default)]
    pub matcher: Option<Matcher>,
    #[serde(default)]
    pub package: Option<Package>,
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub ror: PathBuf,
    pub ror_version: String,
    pub geonames: PathBuf,
    pub geonames_date: String,
    pub ringgold: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAlex {
    pub root: PathBuf,
    pub release: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Align {
    pub dir: PathBuf,
    #[serde(default)]
    pub residuals: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Matcher {
    pub dir: PathBuf,
    pub repo: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub dir: PathBuf,
}

fn home(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), std::env::var_os("HOME")) {
        (Ok(rest), Some(dir)) => PathBuf::from(dir).join(rest),
        _ => path.to_path_buf(),
    }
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
        home(&self.root)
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

    pub fn ror_dir(&self) -> PathBuf {
        home(&self.reference.ror).join(&self.reference.ror_version)
    }

    pub fn geonames_dir(&self) -> PathBuf {
        home(&self.reference.geonames).join(&self.reference.geonames_date)
    }

    pub fn ringgold_path(&self) -> PathBuf {
        home(&self.reference.ringgold)
    }

    pub fn ref_dir(&self) -> PathBuf {
        self.root().join("ref")
    }

    pub fn openalex_root(&self) -> PathBuf {
        home(&self.openalex.root)
    }

    pub fn snapshot_dir(&self) -> PathBuf {
        self.openalex_root().join(&self.openalex.release)
    }

    pub fn align_dir(&self) -> Result<PathBuf> {
        self.align
            .as_ref()
            .map(|a| self.out_dir().join(&a.dir))
            .context("the config has no [align] section")
    }

    pub fn version(&self) -> Result<String> {
        self.package
            .as_ref()
            .map(|p| p.dir.to_string_lossy().into_owned())
            .context("the config has no [package] section")
    }

    pub fn package_dir(&self, sample: bool) -> Result<PathBuf> {
        let mut name = self.version()?;
        if sample {
            name.push_str("-sample");
        }
        Ok(self.root().join("release").join(name))
    }

    pub fn institutions_path(&self) -> PathBuf {
        self.snapshot_dir().join("institutions.parquet")
    }

    pub fn release_year(&self) -> Result<u16> {
        self.release
            .get(..4)
            .and_then(|y| y.parse().ok())
            .with_context(|| format!("release {} does not start with a year", self.release))
    }

    pub fn residuals(&self) -> Vec<String> {
        self.align
            .as_ref()
            .map(|a| a.residuals.clone())
            .unwrap_or_default()
    }

    pub fn matcher_dir(&self) -> Result<PathBuf> {
        self.matcher
            .as_ref()
            .map(|m| self.out_dir().join(&m.dir))
            .context("the config has no [matcher] section")
    }

    pub fn evidence_dir(&self) -> PathBuf {
        self.root()
            .join(format!("openalex-{}", self.openalex.release))
    }
}
