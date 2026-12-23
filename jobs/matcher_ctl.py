# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub>=1.0",
#     "numpy>=2.0",
#     "pyarrow>=21",
# ]
# ///
import argparse
import json
import os
import shutil
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import matcher as job

IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"
LIVE = {"RUNNING", "SCHEDULING"}
LISTS = ("inst", "ror", "student", "score")
STREAMS = 8


class Repo:
    def __init__(self, config):
        raw = tomllib.loads(Path(config).read_text())
        root = Path(raw["root"]).expanduser()
        self.dir = root / raw["release"] / raw["matcher"]["dir"]
        self.repo = raw["matcher"]["repo"]
        self.api = HfApi(token=os.environ["HF_TOKEN"])

    def files(self):
        return set(self.api.list_repo_files(self.repo, repo_type="dataset"))

    def plan(self, run):
        return json.loads((self.dir / "runs" / f"{run}.json").read_text())


def parts(rows, shard, shards):
    count = -(-rows // job.PART)
    return range(shard * count // shards, (shard + 1) * count // shards)


def name(run, step, j):
    return f"{job.key(run, step, j)}.parquet"


def upload(repo, args):
    table = pq.read_table(args.file, columns=["id", "text"])
    if table.column("id").to_pylist() != sorted(set(table.column("id").to_pylist())):
        raise SystemExit(f"{args.file}: ids are not unique and ascending")
    repo.api.create_repo(repo.repo, repo_type="dataset", private=True, exist_ok=True)
    repo.api.upload_file(
        path_or_fileobj=args.file,
        path_in_repo=f"inputs/{args.name}.parquet",
        repo_id=repo.repo,
        repo_type="dataset",
        commit_message=f"input {args.name}",
    )
    print(f"inputs/{args.name}.parquet: {table.num_rows} texts")


def states(repo, plan, step, present):
    out = []
    for shard in range(plan["shards"]):
        expected = parts(plan["rows"], shard, plan["shards"])
        done = sum(name(plan["run"], step, j) in present for j in expected)
        ident = plan["jobs"][step].get(str(shard))
        stage = repo.api.inspect_job(job_id=ident).status.stage if ident else "NONE"
        if done == len(expected):
            state = "done"
        elif stage in LIVE:
            state = "running"
        elif ident:
            state = "failed"
        else:
            state = "unsubmitted"
        out.append((shard, state, done, len(expected), ident, stage))
    return out


def submit(repo, args):
    path = repo.dir / "runs" / f"{args.run}.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if (plan["input"], plan["shards"]) != (args.input, args.shards):
            raise SystemExit(
                f"{path} has input {plan['input']} and {plan['shards']} shards"
            )
    else:
        local = hf_hub_download(
            repo.repo, f"inputs/{args.input}.parquet", repo_type="dataset"
        )
        commit = repo.api.upload_file(
            path_or_fileobj=str(HERE / "matcher.py"),
            path_in_repo="code/matcher.py",
            repo_id=repo.repo,
            repo_type="dataset",
            commit_message=f"code for {args.run}",
        )
        plan = {
            "run": args.run,
            "input": args.input,
            "shards": args.shards,
            "rows": pq.ParquetFile(local).metadata.num_rows,
            "texts_sha256": job.sha256(local),
            "revision": commit.oid,
            "jobs": {step: {} for step in job.STEPS},
        }
    revision = plan["revision"]
    url = f"https://huggingface.co/datasets/{repo.repo}/resolve/{revision}/code/matcher.py"
    present = repo.files()
    earlier = job.STEPS[: job.STEPS.index(args.step)]
    blocked = {
        shard
        for step in earlier
        for shard, state, *_ in states(repo, plan, step, present)
        if state not in ("done", "unsubmitted")
    }
    for shard, state, *_ in states(repo, plan, args.step, present):
        if state not in ("failed", "unsubmitted") or shard in blocked:
            continue
        command = (
            f'curl -sfL -H "Authorization: Bearer $HF_TOKEN" {url} -o /tmp/matcher.py'
            f" && uv run /tmp/matcher.py --step {args.step} --repo {repo.repo}"
            f" --revision {revision} --input {args.input} --run {args.run}"
            f" --shard {shard} --shards {args.shards}"
        )
        info = repo.api.run_job(
            image=IMAGE,
            command=["bash", "-c", command],
            env={"PYTHONHASHSEED": "0", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
            secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
            flavor=args.flavor,
            timeout=args.timeout,
            name=f"orcid-matcher-{args.run}-{args.step}-{shard:03d}",
            labels={"run": args.run, "step": args.step, "shard": str(shard)},
        )
        plan["jobs"][args.step][str(shard)] = info.id
        print(f"{args.step} {shard:03d} submitted {info.id}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(plan, indent=1) + "\n")
        temporary.rename(path)


def status(repo, args):
    plan = repo.plan(args.run)
    present = repo.files()
    finished = True
    for step in job.STEPS:
        for shard, state, done, expected, ident, stage in states(
            repo, plan, step, present
        ):
            print(f"{step} {shard:03d} {state} {done}/{expected} {ident} {stage}")
            finished &= step != "score" or state == "done"
    return 0 if finished else 1


def fetch(repo, args):
    plan = repo.plan(args.run)
    local = repo.dir / "texts.parquet"
    digest = job.sha256(local)
    if plan["texts_sha256"] != digest:
        raise SystemExit(f"run {args.run} scored other texts than {local}")
    texts = pq.ParquetFile(local).metadata.num_rows
    present = repo.files()
    scores = repo.dir / "scores"
    staging = repo.dir / ".fetch"
    scores.mkdir(parents=True, exist_ok=True)
    wanted = [
        (j, name(args.run, "score", j), scores / f"{j * job.PART:08d}.parquet")
        for j in parts(texts, 0, 1)
    ]
    absent = [(n, target) for _, n, target in wanted if not target.exists()]
    missing = [n for n, _ in absent if n not in present]

    def pull(item):
        n, target = item
        stem = n.removesuffix(".parquet")
        for suffix in (".json", ".parquet"):
            hf_hub_download(
                repo.repo, stem + suffix, repo_type="dataset", local_dir=staging
            )
        (staging / f"{stem}.json").rename(target.with_suffix(".json"))
        (staging / n).rename(target)

    with ThreadPoolExecutor(STREAMS) as pool:
        list(pool.map(pull, [x for x in absent if x[0] in present]))
    for j, _, target in wanted:
        if not target.exists():
            continue
        meta = json.loads(target.with_suffix(".json").read_text())
        source = (meta["revision"], meta["input"], meta["texts_sha256"])
        if source != (plan["revision"], plan["input"], digest):
            raise SystemExit(f"{target} comes from {source}")
        table = pq.read_table(target)
        ids = table.column("id").to_numpy()
        start = j * job.PART
        if not np.array_equal(ids, np.arange(start, min(start + job.PART, texts))):
            raise SystemExit(f"{target} does not hold ids {start}..")
        lengths = [pc.list_value_length(table.column(c)) for c in LISTS]
        if any(not pc.all(pc.equal(lengths[0], x)).as_py() for x in lengths[1:]):
            raise SystemExit(f"{target} has lists of unequal length")
    shutil.rmtree(staging, ignore_errors=True)
    if missing:
        raise SystemExit(f"{len(missing)} parts not scored yet, first {missing[0]}")
    print(f"{scores}: ids 0..{texts - 1} each once")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE.parent / "config/snapshot.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("upload")
    p.add_argument("name")
    p.add_argument("file")
    p = commands.add_parser("submit")
    p.add_argument("--step", required=True, choices=job.STEPS)
    p.add_argument("--input", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--flavor", required=True)
    p.add_argument("--timeout", required=True)
    p = commands.add_parser("status")
    p.add_argument("--run", required=True)
    p = commands.add_parser("fetch")
    p.add_argument("--run", required=True)
    args = parser.parse_args()
    repo = Repo(args.config)
    action = {"upload": upload, "submit": submit, "status": status, "fetch": fetch}
    sys.exit(action[args.command](repo, args) or 0)


main()
