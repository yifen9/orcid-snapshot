mod align;
mod config;
mod evidence;
mod extract;
mod fetch;
mod geo;
mod io;
mod logit;
mod mention;
mod norm;
mod oa;
mod place;
mod record;
mod refdata;
mod role;
mod ror;
mod table;
mod tables;
mod union;

#[cfg(test)]
mod tests;

use anyhow::Result;
use clap::{Parser, Subcommand};
use config::Config;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "orcid-snapshot")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Extract {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        archive: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    Fetch {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
    },
    Ref {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        ror: Option<PathBuf>,
        #[arg(long)]
        ringgold: Option<PathBuf>,
        #[arg(long)]
        geonames: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    Evidence {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        snapshot: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        buckets: u32,
        #[arg(long)]
        union: bool,
        #[arg(long)]
        works: Option<PathBuf>,
    },
    AlignOrg {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
    },
    AlignPlace {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
    },
    AlignRole {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        embed: Option<PathBuf>,
    },
}

fn pool(config: &Config, threads: Option<usize>) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.unwrap_or(config.threads))
        .build_global()?;
    Ok(())
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Extract {
            config,
            release,
            archive,
            out,
        } => {
            extract::run(&Config::load(&config, release)?, archive, out)?;
            Ok(())
        }
        Command::Fetch { config, release } => fetch::run(&Config::load(&config, release)?),
        Command::Ref {
            config,
            threads,
            ror,
            ringgold,
            geonames,
            out,
        } => {
            let config = Config::load(&config, None)?;
            pool(&config, threads)?;
            refdata::run(&refdata::Options {
                ror: ror.unwrap_or_else(|| config.ror_dir()),
                ringgold: ringgold.unwrap_or_else(|| config.ringgold_path()),
                geonames: geonames.unwrap_or_else(|| config.geonames_dir()),
                out: out.unwrap_or_else(|| config.ref_dir()),
            })
        }
        Command::Evidence {
            config,
            threads,
            snapshot,
            out,
            buckets,
            union,
            works,
        } => {
            let config = Config::load(&config, None)?;
            pool(&config, threads)?;
            let snapshot = snapshot.unwrap_or_else(|| config.snapshot_dir());
            let out = out.unwrap_or_else(|| config.evidence_dir());
            if union {
                union::run(&union::Options {
                    snapshot,
                    works: works.unwrap_or_else(|| config.out_dir().join("works")),
                    out: out.join("union"),
                    buckets,
                })
            } else {
                evidence::run(&evidence::Options {
                    snapshot,
                    out,
                    buckets,
                })
            }
        }
        Command::AlignOrg {
            config,
            release,
            threads,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            align::run(&align::Options {
                snapshot: config.out_dir(),
                ror: config
                    .ref_dir()
                    .join(format!("ror-{}", config.reference.ror_version)),
                geonames: config
                    .ref_dir()
                    .join(format!("geonames-{}", config.reference.geonames_date)),
                evidence: config.evidence_dir(),
                out: config.align_dir(),
                release: config.release_year()?,
                release_name: config.release.clone(),
                log: config.log_path("align-org"),
            })
        }
        Command::AlignPlace {
            config,
            release,
            threads,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            place::run(&place::Options {
                snapshot: config.out_dir(),
                ror: config
                    .ref_dir()
                    .join(format!("ror-{}", config.reference.ror_version)),
                geonames: config
                    .ref_dir()
                    .join(format!("geonames-{}", config.reference.geonames_date)),
                evidence: config.evidence_dir(),
                institutions: config.institutions_path(),
                out: config.align_dir(),
                release: config.release_year()?,
                release_name: config.release.clone(),
                log: config.log_path("align-place"),
            })
        }
        Command::AlignRole {
            config,
            release,
            threads,
            embed,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            role::run(&role::Options {
                snapshot: config.out_dir(),
                union: config.evidence_dir().join("union"),
                embed: embed.unwrap_or_else(|| config.root().join("embed/bge-m3/v2")),
                out: config.align_dir(),
                release: config.release_year()?,
                release_name: config.release.clone(),
                log: config.log_path("align-role"),
                clusters: role::CLUSTERS,
                min_labelled: role::MIN_LABELLED,
                parts: role::PARTS,
                rescore: role::RESCORE,
            })
        }
    }
}
