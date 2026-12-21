set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

lint:
    cargo fmt --check
    cargo clippy --locked --all-targets -- -D warnings

test:
    cargo test --locked

check: lint test

extract *args:
    cargo run --release --locked --quiet -- extract {{args}}

fetch *args:
    cargo run --release --locked --quiet -- fetch {{args}}

ref *args:
    cargo run --release --locked --quiet -- ref {{args}}

evidence *args:
    cargo run --release --locked --quiet -- evidence {{args}}

align-org *args:
    cargo run --release --locked --quiet -- align-org {{args}}

align-place *args:
    cargo run --release --locked --quiet -- align-place {{args}}

align-role *args:
    cargo run --release --locked --quiet -- align-role {{args}}

align-topic *args:
    cargo run --release --locked --quiet -- align-topic {{args}}

pack-ext *args:
    cargo run --release --locked --quiet -- pack-ext {{args}}

align *args:
    just align-org {{args}}
    just align-place {{args}}
    just align-role {{args}}
    just align-topic {{args}}

pack-aln *args:
    cargo run --release --locked --quiet -- pack-aln {{args}}

verify-aln *args:
    cargo run --release --locked --quiet -- pack-aln --verify {{args}}
