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
mod mention;
mod mlp;
mod norm;
mod oa;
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
    PackExt {
        #[arg(long, default_value = "config/snapshot.toml")]
        config: PathBuf,
        #[arg(long)]
        release: Option<String>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        spill: Option<PathBuf>,
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long, value_delimiter = ',', default_value = "works")]
        sharded: Vec<String>,
        #[arg(long)]
        verify_only: bool,
        #[arg(long)]
        sample: bool,
        #[arg(long)]
        log: Option<PathBuf>,
    },
    PackAln {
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
        verify: bool,
        #[arg(long)]
        sample: bool,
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
            out,
            keys,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let log = match &out {
                Some(d) => d.join("align-org.log"),
                None => config.log_path("align-org"),
            };
            align::run(&align::Options {
                snapshot: config.out_dir(),
                ror: config
                    .ref_dir()
                    .join(format!("ror-{}", config.reference.ror_version)),
                geonames: config
                    .ref_dir()
                    .join(format!("geonames-{}", config.reference.geonames_date)),
                evidence: config.evidence_dir(),
                names: config.names_path(),
                neighbours: config.neighbours_path(),
                out: out.unwrap_or_else(|| config.align_dir()),
                keys,
                release: config.release_year()?,
                release_name: config.release.clone(),
                residuals: config.residuals(),
                log,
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
            let out = out.unwrap_or_else(|| config.align_dir());
            let log = if out == config.align_dir() {
                config.log_path("align-place")
            } else {
                out.join("align-place.log")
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
                out,
                keys,
                release: config.release_year()?,
                release_name: config.release.clone(),
                residuals: config.residuals(),
                log,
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
            let out = out.unwrap_or_else(|| config.align_dir());
            topic::run(&topic::Options {
                affiliations: config.out_dir().join("affiliations"),
                union: config.evidence_dir().join("union"),
                topics: config.snapshot_dir().join("topics.parquet"),
                fields: config.snapshot_dir().join("fields.parquet"),
                embed: embed
                    .unwrap_or_else(|| config.root().join("embed").join("bge-m3").join("v2")),
                org: org.unwrap_or_else(|| config.align_dir()),
                spill: spill.unwrap_or_else(|| out.join(".topic-spill")),
                out,
                hide,
                release: config.release_year()?,
                sample_shift,
                log: config.log_path("align-topic"),
            })
        }
        Command::PackExt {
            config,
            release,
            threads,
            out,
            spill,
            source,
            sharded,
            verify_only,
            sample,
            log,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let task = if sample {
                "pack-ext-sample"
            } else {
                "pack-ext"
            };
            let out = out.unwrap_or_else(|| {
                let name = if sample {
                    format!("{}-sample", config.release)
                } else {
                    config.release.clone()
                };
                config.root().join("release").join(name)
            });
            let spill = spill.unwrap_or_else(|| out.with_extension("pack-ext-spill"));
            let report = out.with_extension("pack-ext-report.json");
            let log = log.unwrap_or_else(|| config.log_path(task));
            pack_ext::run(
                &pack_ext::Options {
                    source: source.unwrap_or_else(|| config.out_dir()),
                    out,
                    spill,
                    sharded,
                    sample,
                },
                verify_only,
                &report,
                &log,
            )
        }
        Command::PackAln {
            config,
            release,
            threads,
            out,
            parts,
            verify,
            sample,
        } => {
            let config = Config::load(&config, release)?;
            pool(&config, threads)?;
            let out = out.unwrap_or_else(|| {
                config.root().join("release").join(if sample {
                    format!("{}-sample", config.release)
                } else {
                    config.release.clone()
                })
            });
            let options = pack_aln::Options {
                align: config.align_dir(),
                union: config.evidence_dir().join("union"),
                log: pack_aln::side(&out).join(if verify { "verify.log" } else { "pack.log" }),
                out,
                parts,
                sample,
            };
            if verify {
                pack_aln::verify(&options)
            } else {
                pack_aln::pack(&options)
            }
        }
    }
}
