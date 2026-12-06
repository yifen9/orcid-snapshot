mod config;
mod evidence;
mod extract;
mod fetch;
mod io;
mod norm;
mod record;
mod refdata;
mod table;
mod tables;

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
        } => {
            let config = Config::load(&config, None)?;
            pool(&config, threads)?;
            evidence::run(&evidence::Options {
                snapshot: snapshot.unwrap_or_else(|| config.snapshot_dir()),
                out: out.unwrap_or_else(|| config.evidence_dir()),
                buckets,
            })
        }
    }
}
