mod config;
mod extract;
mod fetch;
mod io;
mod record;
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
    }
}
