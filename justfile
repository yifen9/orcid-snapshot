set shell := ["bash", "-euo", "pipefail", "-c"]

token := "~/Documents/data/huggingface-token"
matcher_install := "~/Documents/data/scholar-orcid/openalex-matcher"

default:
    @just --list

lint:
    cargo fmt --check
    cargo clippy --locked --all-targets -- -D warnings
    ruff check decode jobs
    ruff format --check decode jobs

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

align *args:
    just align-org {{args}}
    just align-place {{args}}
    just align-role {{args}}
    just align-topic {{args}}

matcher-texts *args:
    cargo run --release --locked --quiet -- matcher-texts {{args}}

matcher-pairs *args:
    cargo run --release --locked --quiet -- matcher-pairs {{args}}

matcher-score-pairs *args:
    PYTHONHASHSEED=0 HF_HOME={{matcher_install}}/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 {{matcher_install}}/venv/bin/python jobs/matcher.py --step pairs --local {{matcher_install}} {{args}}

matcher *args:
    HF_TOKEN="$(cat {{token}})" HF_HUB_DISABLE_PROGRESS_BARS=1 uv run jobs/matcher_ctl.py {{args}}

matcher-fetch *args:
    HF_TOKEN="$(cat {{token}})" HF_HUB_DISABLE_PROGRESS_BARS=1 uv run jobs/matcher_ctl.py fetch {{args}}

package *args:
    cargo run --release --locked --quiet -- package {{args}}

verify-package *args:
    cargo run --release --locked --quiet -- verify-package {{args}}
