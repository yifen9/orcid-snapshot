mod agg;
mod align;
mod config;
mod evidence;
mod extract;
mod fetch;
mod fit;
mod geo;
mod io;
mod logit;
mod matcher;
mod mention;
mod mlp;
mod norm;
mod oa;
mod pack;
mod pack_aln;
mod pack_ext;
mod place;
mod record;
mod refdata;
mod role;
mod ror;
mod table;
mod tables;
mod topic;
mod trust;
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

#[derive(Debug, clap::Args)]
struct PackageArgs {
    #[arg(long, default_value = "config/snapshot.toml")]
    config: PathBuf,
    #[arg(long)]
    release: Option<String>,
    #[arg(long)]
    threads: Option<usize>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, value_delimiter = ',')]
    parts: Vec<String>,
    #[arg(long)]
    sample: bool,
}

fn package_run(args: PackageArgs) -> Result<pack::Run> {
    let config = Config::load(&args.config, args.release)?;
    pool(&config, args.threads)?;
    let out = match args.out {
        Some(d) => d,
        None => config.package_dir(args.sample)?,
    };
    Ok(pack::Run {
        release: config.release.clone(),
        version: config.version()?,
        source: config.out_dir(),
        align: config.align_dir()?,
        union: config.evidence_dir().join("union"),
        roots: vec![config.root(), config.openalex_root()],
        out,
        parts: args.parts,
        sample: args.sample,
    })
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
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        keys: Option<PathBuf>,
    },
    AlignPlace {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        org: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        keys: Option<PathBuf>,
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
    AlignTopic {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        org: Option<PathBuf>,
        #[arg(long)]
        embed: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        spill: Option<PathBuf>,
        #[arg(long)]
        hide: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        sample_shift: u32,
    },
    MatcherTexts {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    MatcherPairs {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
    },
    Package(PackageArgs),
    VerifyPackage(PackageArgs),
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
            out,
            keys,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let out = match out {
                Some(d) => d,
                None => config.align_dir()?,
            };
            let matcher = config.matcher_dir()?;
            align::run(&align::Options {
                snapshot: config.out_dir(),
                ror: config
                    .ref_dir()
                    .join(format!("ror-{}", config.reference.ror_version)),
                texts: matcher.join("texts.parquet"),
                scores: matcher.join("scores"),
                pairs: matcher.join("pairs.parquet"),
                pair_scores: matcher.join("pairs"),
                log: out.join("align-org.log"),
                out,
                keys,
                release: config.release_year()?,
                release_name: config.release.clone(),
                residuals: config.residuals(),
            })
        }
        Command::AlignPlace {
            config,
            release,
            threads,
            org,
            out,
            keys,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let out = match out {
                Some(d) => d,
                None => config.align_dir()?,
            };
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
                org: org.unwrap_or_else(|| out.clone()),
                log: out.join("align-place.log"),
                out,
                keys,
                release: config.release_year()?,
                release_name: config.release.clone(),
                residuals: config.residuals(),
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
            let out = config.align_dir()?;
            role::run(&role::Options {
                snapshot: config.out_dir(),
                union: config.evidence_dir().join("union"),
                embed: embed.unwrap_or_else(|| config.root().join("embed/bge-m3/v2")),
                log: out.join("align-role.log"),
                out,
                release: config.release_year()?,
                release_name: config.release.clone(),
                clusters: role::CLUSTERS,
                min_labelled: role::MIN_LABELLED,
                parts: role::PARTS,
                rescore: role::RESCORE,
            })
        }
        Command::AlignTopic {
            config,
            release,
            threads,
            org,
            embed,
            out,
            spill,
            hide,
            sample_shift,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let out = match out {
                Some(d) => d,
                None => config.align_dir()?,
            };
            topic::run(&topic::Options {
                affiliations: config.out_dir().join("affiliations"),
                union: config.evidence_dir().join("union"),
                topics: config.snapshot_dir().join("topics.parquet"),
                fields: config.snapshot_dir().join("fields.parquet"),
                embed: embed
                    .unwrap_or_else(|| config.root().join("embed").join("bge-m3").join("v2")),
                org: match org {
                    Some(d) => d,
                    None => config.align_dir()?,
                },
                spill: spill.unwrap_or_else(|| out.join(".topic-spill")),
                log: out.join("align-topic.log"),
                out,
                hide,
                release: config.release_year()?,
                sample_shift,
            })
        }
        Command::MatcherTexts {
            config,
            release,
            threads,
            out,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            matcher::run(&matcher::Options {
                snapshot: config.out_dir(),
                ror: config
                    .ref_dir()
                    .join(format!("ror-{}", config.reference.ror_version)),
                out: match out {
                    Some(p) => p,
                    None => config.matcher_dir()?.join("texts.parquet"),
                },
                log: config.log_path("matcher-texts"),
            })
        }
        Command::MatcherPairs {
            config,
            release,
            threads,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let matcher = config.matcher_dir()?;
            align::pairs_run(&align::PairOptions {
                snapshot: config.out_dir(),
                ror: config
                    .ref_dir()
                    .join(format!("ror-{}", config.reference.ror_version)),
                texts: matcher.join("texts.parquet"),
                scores: matcher.join("scores"),
                out: matcher.join("pairs.parquet"),
                log: config.log_path("matcher-pairs"),
            })
        }
        Command::Package(args) => pack::package(&package_run(args)?),
        Command::VerifyPackage(args) => pack::verify(&package_run(args)?),
    }
}
