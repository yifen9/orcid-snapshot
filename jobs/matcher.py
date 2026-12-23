# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface_hub==0.36.2",
#     "numpy==2.5.5",
#     "pyarrow>=21",
#     "sentence-transformers==5.7.0",
#     "sentencepiece==0.2.3",
#     "tokenizers==0.22.2",
#     "torch==2.6.0",
#     "transformers==4.57.6",
# ]
# ///
import argparse
import gc
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sys
import tarfile
import threading
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    hf_hub_download,
    snapshot_download,
)

COMMIT = "722ee0867d84ba17e6cc08a91ce893cd3b920150"
SOURCE = f"https://codeload.github.com/ourresearch/openalex-affiliation-matcher/tar.gz/{COMMIT}"
STUDENT = "https://github.com/ourresearch/openalex-affiliation-matcher/releases/download/v3.0.0/student_model.tar.gz"
STUDENT_SHA256 = "8180d696be44667da2e8426369489fc23903eff57bdf12717fb4efdb19ec3599"
MODEL_SHA256 = "54bfbe3f0905cddb7df65a5cc5a54f50744412ba6373010ffc3371513dc2172f"
BASE = "intfloat/multilingual-e5-base"
BASE_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
IGNORE = ["onnx/*", "openvino/*", "*.bin", "*.onnx", "*.h5", "*.msgpack"]
STEPS = ("lex2", "score")
PAIRS = "pairs"
GENERATORS = ["lex2", "dense_me5b_chunks"]
EMPTY = ["neighbour", "top5"]
CHOOSER = "chooser_student.json"
DEVICE = "cuda:0"
PART = 1 << 14
PAIR_PART = 1 << 12
LEX_TASK = 1 << 5
CHOOSER_TASK = 1 << 8
STUDENT_BATCH = 1 << 9
LOADERS = 1
ATTEMPTS = 8
UPLOAD = 1 << 10
WORK = Path("/tmp/matcher")
STATE = {}


def log(message):
    print(f"[{time.time() - STATE['t0']:8.1f}s] {message}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path):
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except OSError as e:
            log(f"fetch {url} failed: {e}")
            time.sleep(2**attempt)
    raise SystemExit(f"could not fetch {url}")


def key(run, step, j):
    return f"outputs/{run}/{step}/{j * PART:08d}"


def install():
    repo = WORK / "repo"
    archive = WORK / "source.tar.gz"
    fetch(SOURCE, archive)
    with tarfile.open(archive) as t:
        t.extractall(WORK / "source", filter="data")
    (top,) = (WORK / "source").iterdir()
    top.rename(repo)
    return check_repo(repo)


def check_repo(repo):
    manifest = json.loads((repo / "models/MANIFEST.json").read_text())
    for name, entry in manifest["files"].items():
        if "sha256" in entry and sha256(repo / "models" / name) != entry["sha256"]:
            raise SystemExit(f"models/{name} does not match MANIFEST.json")
    sys.path.insert(0, str(repo))
    return repo


def install_student():
    tarball = WORK / "student_model.tar.gz"
    fetch(STUDENT, tarball)
    if sha256(tarball) != STUDENT_SHA256:
        raise SystemExit("student_model.tar.gz has the wrong sha256")
    with tarfile.open(tarball) as t:
        t.extractall(WORK, filter="data")
    tarball.unlink()
    return check_student(WORK / "student_model")


def check_student(directory):
    if sha256(directory / "model.pt") != MODEL_SHA256:
        raise SystemExit("model.pt has the wrong sha256")
    return directory


def cpus():
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
    except OSError:
        pass
    return len(os.sched_getaffinity(0))


def ror_map(cards):
    out = {}
    with gzip.open(cards, "rt") as f:
        for line in f:
            r = json.loads(line)
            ror = (r.get("ror") or "").rstrip("/").rsplit("/", 1)[-1]
            out[int(r["id"])] = ror or None
    return out


def lex_task(texts):
    start = time.process_time()
    out = [STATE["cg"].lex2(STATE["ix"], s) for s in texts]
    return out, time.process_time() - start


def stored_task(args, j, wanted):
    path = hf_hub_download(
        args.repo, f"{key(args.run, 'lex2', j)}.parquet", repo_type="dataset"
    )
    meta = json.loads(
        Path(
            hf_hub_download(
                args.repo, f"{key(args.run, 'lex2', j)}.json", repo_type="dataset"
            )
        ).read_text()
    )
    if meta["texts_sha256"] != STATE["meta"]["texts_sha256"]:
        raise RuntimeError(f"stored ranks of part {j} come from other texts")
    data = pq.read_table(path)
    if data.column("id").to_pylist() != wanted:
        raise RuntimeError(f"stored ranks of part {j} hold other ids")
    return data.column("lex2").to_pylist(), 0.0


def chooser_task(items):
    start = time.process_time()
    chooser = STATE["chooser"]
    rows, spans = [], []
    for s, js, ranks in items:
        found = chooser.F.rows(s, js, ranks, chooser.m["no_p"], chooser.fset)
        if [i for i, _ in found] != list(js):
            raise RuntimeError(f"chooser rows differ from the pool of {s!r}")
        spans.append((len(rows), len(rows) + len(found)))
        rows.extend(f for _, f in found)
    raw = chooser.m["clf"].raw(np.asarray(rows, dtype=float)) if rows else np.zeros(0)
    return [raw[a:b].tolist() for a, b in spans], time.process_time() - start


def chunks(values, size):
    return [values[k : k + size] for k in range(0, len(values), size)]


def score_part(texts, lexed, clock):
    import torch

    cg, ix = STATE["cg"], STATE["ix"]
    start = time.time()
    dense, STATE["names"] = cg.dense_chunks_all(
        texts,
        STATE["dense_names"],
        model_name=STATE["base"],
        device=DEVICE,
        name_emb=STATE.get("names"),
    )
    torch.cuda.synchronize()
    clock["dense"] = time.time() - start
    start = time.time()
    ranks = [
        {"lex2": a, "dense_me5b_chunks": b, "neighbour": [], "top5": []}
        for a, b in zip(lexed, dense, strict=True)
    ]
    pools = [cg.candidates(ix, r) for r in ranks]
    pairs = [
        (k, s, i)
        for k, (s, pool) in enumerate(zip(texts, pools, strict=True))
        for i in pool
    ]
    rounded = STATE["student"].p_for(STATE["model"], ix, pairs, workers=LOADERS)
    clock["student"] = time.time() - start
    js = [{i: rounded[(k, i)] for i in pool} for k, pool in enumerate(pools)]
    keep = {g: n for g, n in STATE["pool_sizes"]}
    items = [
        (s, j, {g: r[g][: keep[g]] for g in r})
        for s, j, r in zip(texts, js, ranks, strict=True)
    ]
    clock["pairs"] = len(pairs)
    return pools, js, items


def table(ids, pools, js, scores):
    ror = STATE["ror"]
    return pa.table(
        {
            "id": pa.array(ids, pa.uint32()),
            "inst": pa.array(pools, pa.list_(pa.int64())),
            "ror": pa.array(
                [[ror.get(i) for i in pool] for pool in pools], pa.list_(pa.string())
            ),
            "student": pa.array(
                [[j[i] for i in pool] for pool, j in zip(pools, js, strict=True)],
                pa.list_(pa.float64()),
            ),
            "score": pa.array(scores, pa.list_(pa.float64())),
        }
    )


class Uploads:
    def __init__(self, api, args):
        self.api, self.args = api, args
        self.pending = []
        self.lock = threading.Lock()
        self.thread = ThreadPoolExecutor(1)
        self.sent = []
        self.last = time.time()

    def add(self, j, data, clock):
        pq.write_table(data, WORK / "out" / f"{j}.parquet", compression="zstd")
        meta = json.dumps({**STATE["meta"], **clock}, indent=1)
        (WORK / "out" / f"{j}.json").write_text(meta + "\n")
        with self.lock:
            self.pending.append(j)
        if time.time() - self.last >= UPLOAD:
            self.last = time.time()
            self.sent.append(self.thread.submit(self.commit))

    def commit(self):
        with self.lock:
            batch, self.pending = self.pending, []
        if not batch:
            return True
        try:
            self.api.create_commit(
                repo_id=self.args.repo,
                repo_type="dataset",
                operations=[
                    CommitOperationAdd(
                        f"{key(self.args.run, self.args.step, j)}{suffix}",
                        str(WORK / "out" / f"{j}{suffix}"),
                    )
                    for j in batch
                    for suffix in (".json", ".parquet")
                ],
                commit_message=f"{self.args.run} {self.args.step} parts {batch}",
            )
        except OSError as e:
            log(f"commit of parts {batch} failed: {e}")
            with self.lock:
                self.pending = batch + self.pending
            return False
        log(f"uploaded parts {batch}")
        return True

    def close(self):
        for future in self.sent:
            future.result()
        for attempt in range(ATTEMPTS):
            if self.commit():
                return
            time.sleep(min(2 ** (attempt + 4), UPLOAD))
        raise RuntimeError(f"could not upload parts {self.pending}")


def setup(repo=None):
    repo = repo or install()
    from matcher import candidates as cg
    from matcher.retrieve import Index

    cards = repo / "models" / "institutions.jsonl.gz"
    STATE.update(cg=cg, ix=Index(str(cards)))
    return repo, cards


def lex_step(api, args, ids, texts, todo, span):
    setup()
    STATE["meta"]["generator"] = GENERATORS[0]
    STATE["meta"]["workers"] = cpus()
    gc.collect()
    gc.freeze()
    pool = multiprocessing.get_context("fork").Pool(cpus())
    log(f"matcher {COMMIT} installed, cards loaded, {cpus()} workers")
    uploads = Uploads(api, args)
    for j in todo:
        start = time.time()
        rows = span(j)
        results = pool.map(
            lex_task, chunks(texts[rows.start : rows.stop], LEX_TASK), chunksize=1
        )
        clock = {
            "rows": len(rows),
            "lex2_cpu": sum(c for _, c in results),
            "seconds": time.time() - start,
            "finished_at": time.time() - STATE["t0"],
        }
        data = pa.table(
            {
                "id": pa.array(ids[rows.start : rows.stop], pa.uint32()),
                "lex2": pa.array(
                    [r for chunk, _ in results for r in chunk], pa.list_(pa.int64())
                ),
            }
        )
        uploads.add(j, data, clock)
        log(f"part {j}: {json.dumps({k: round(v, 3) for k, v in clock.items()})}")
    uploads.close()
    pool.close()
    pool.join()


def score_step(api, args, ids, texts, todo, span, present):
    repo, cards = setup()
    import torch
    import transformers
    from matcher import student
    from matcher.decider import POOL, Features
    from matcher.gbt import load_decider

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = repo / "models"
    chooser_path = models / CHOOSER
    fset = json.loads(chooser_path.read_text()).get("fset", "v1")
    features = Features(
        STATE["ix"],
        str(models / "lineage.jsonl.gz"),
        ror_rel=str(models / "ror_rel.jsonl.gz") if fset == "ror" else None,
    )
    STATE.update(
        student=student,
        chooser=load_decider(str(chooser_path), features),
        ror=ror_map(cards),
        dense_names=STATE["cg"].names_for_dense(STATE["ix"]),
        pool_sizes=POOL,
        base=snapshot_download(BASE, revision=BASE_REVISION, ignore_patterns=IGNORE),
    )
    workers = max(1, cpus() - 1 - LOADERS)
    log(f"matcher {COMMIT} installed, cards and chooser loaded, {workers} workers")
    gc.collect()
    gc.freeze()
    pool = multiprocessing.get_context("fork").Pool(workers)
    STATE["model"] = student.load(str(install_student()), STATE["base"])
    STATE["meta"].update(
        {
            "model_pt_sha256": MODEL_SHA256,
            "base_model": BASE,
            "base_revision": BASE_REVISION,
            "generators": GENERATORS,
            "generators_empty": EMPTY,
            "chooser": CHOOSER,
            "chooser_fset": fset,
            "dense_device": DEVICE,
            "student_dtype": "bfloat16 autocast",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
            "workers": workers,
        }
    )
    start = time.time()
    _, STATE["names"] = STATE["cg"].dense_chunks_all(
        [""], STATE["dense_names"], model_name=STATE["base"], device=DEVICE
    )
    STATE["meta"]["names_seconds"] = time.time() - start
    STATE["meta"]["setup_seconds"] = time.time() - STATE["t0"]
    log(f"student on {STATE['model'][2]}, {STATE['meta']['gpu']}, names embedded")

    def submit_lex(j):
        rows = span(j)
        if f"{key(args.run, 'lex2', j)}.parquet" in present:
            wanted = ids[rows.start : rows.stop]
            return pool.starmap_async(stored_task, [(args, j, wanted)])
        return pool.map_async(
            lex_task, chunks(texts[rows.start : rows.stop], LEX_TASK), chunksize=1
        )

    lex = {j: submit_lex(j) for j in todo[:2]}
    uploads = Uploads(api, args)
    pending = None

    def finish(state):
        j, pools, js, decided, clock = state
        start = time.time()
        results = decided.get()
        clock["wait_chooser"] = time.time() - start
        clock["chooser_cpu"] = sum(c for _, c in results)
        scores = [s for chunk, _ in results for s in chunk]
        clock["seconds"] = time.time() - clock.pop("begin")
        clock["finished_at"] = time.time() - STATE["t0"]
        rows = span(j)
        data = table(ids[rows.start : rows.stop], pools, js, scores)
        uploads.add(j, data, clock)
        log(f"part {j}: {json.dumps({k: round(v, 3) for k, v in clock.items()})}")

    for n, j in enumerate(todo):
        clock = {"begin": time.time(), "rows": len(span(j))}
        clock["stored_ranks"] = int(f"{key(args.run, 'lex2', j)}.parquet" in present)
        start = time.time()
        results = lex.pop(j).get()
        clock["wait_lex"] = time.time() - start
        clock["lex2_cpu"] = sum(c for _, c in results)
        if n + 2 < len(todo):
            lex[todo[n + 2]] = submit_lex(todo[n + 2])
        rows = span(j)
        lexed = [r for chunk, _ in results for r in chunk]
        pools, js, items = score_part(texts[rows.start : rows.stop], lexed, clock)
        decided = pool.map_async(chooser_task, chunks(items, CHOOSER_TASK), chunksize=1)
        if pending:
            finish(pending)
        pending = (j, pools, js, decided, clock)
    finish(pending)
    uploads.close()
    pool.close()
    pool.join()


def matcher_dir(args):
    if args.dir:
        return Path(args.dir).expanduser()
    raw = tomllib.loads(Path(args.config).read_text())
    return Path(raw["root"]).expanduser() / raw["release"] / raw["matcher"]["dir"]


def atomic(path, write, value):
    temporary = path.with_name(path.name + ".tmp")
    write(value, temporary)
    temporary.replace(path)


def pair_path(out, j):
    return out / f"{j * PAIR_PART:08d}.parquet"


def done(target, stamp):
    side = target.with_suffix(".json")
    if not (target.exists() and side.exists()):
        return False
    meta = json.loads(side.read_text())
    return all(meta.get(k) == v for k, v in stamp.items())


def pairs_step(args):
    directory = matcher_dir(args)
    source = directory / "pairs.parquet"
    texts_path = (
        Path(args.texts).expanduser() if args.texts else directory / "texts.parquet"
    )
    out = directory / "pairs"
    out.mkdir(exist_ok=True)
    data = pq.read_table(source, columns=["text_id", "text", "record", "rors"])
    rows = data.num_rows
    count = -(-rows // PAIR_PART)
    stamp = {"pairs_sha256": sha256(source), "texts_sha256": sha256(texts_path)}
    names = {pair_path(out, j).stem for j in range(count)}
    stale = [
        f
        for f in out.iterdir()
        if f.suffix in (".parquet", ".json") and f.stem not in names
    ]
    for f in stale:
        f.unlink()
    todo = [j for j in range(count) if not done(pair_path(out, j), stamp)]
    log(
        f"{PAIRS}: {rows:,} pairs in {source}, {count} parts, {len(todo)} to do, "
        f"{len(stale)} files beyond the list removed"
    )
    if not todo:
        return
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local = Path(args.local).expanduser()
    _, cards = setup(check_repo(local / "repo"))
    from matcher import student

    base = snapshot_download(BASE, revision=BASE_REVISION, ignore_patterns=IGNORE)
    model = student.load(str(check_student(local / "student_model")), base)
    ix = STATE["ix"]
    byror = {}
    for i, ror in ror_map(cards).items():
        if ror and i in ix.inst:
            byror.setdefault(ror.strip().lower(), []).append(i)
    meta = {
        **stamp,
        "repo_commit": COMMIT,
        "model_pt_sha256": MODEL_SHA256,
        "base_model": BASE,
        "base_revision": BASE_REVISION,
        "device": str(model[2]),
        "dtype": "bfloat16 autocast" if model[2].type == "cuda" else "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": args.threads,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
        "pairs": rows,
    }
    log(
        f"matcher {COMMIT} checked, student on {meta['device']}, {len(byror):,} ROR ids"
    )
    ids = data.column("text_id").to_pylist()
    strings = [t or "" for t in data.column("text").to_pylist()]
    records = data.column("record").to_pylist()
    rors = data.column("rors").to_pylist()
    for j in todo:
        start = time.time()
        span = range(j * PAIR_PART, min((j + 1) * PAIR_PART, rows))
        found = [
            sorted({i for r in rors[k] for i in byror.get(r.strip().lower(), [])})
            for k in span
        ]
        triples = [
            (k, strings[k], i)
            for k, insts in zip(span, found, strict=True)
            for i in insts
        ]
        p = student.p_for(model, ix, triples, workers=LOADERS) if triples else {}
        scores = [
            max((p[(k, i)] for i in insts), default=None)
            for k, insts in zip(span, found, strict=True)
        ]
        table = pa.table(
            {
                "text_id": pa.array(ids[span.start : span.stop], pa.uint32()),
                "record": pa.array(records[span.start : span.stop], pa.string()),
                "student": pa.array(scores, pa.float64()),
            }
        )
        clock = {
            "start": span.start,
            "rows": len(span),
            "institution_pairs": len(triples),
            "unknown": sum(x is None for x in scores),
            "seconds": time.time() - start,
        }
        target = pair_path(out, j)
        text = json.dumps({**meta, **clock}, indent=1) + "\n"
        atomic(target, lambda v, t: pq.write_table(v, t, compression="zstd"), table)
        atomic(target.with_suffix(".json"), lambda v, t: t.write_text(v), text)
        log(f"pairs part {j}: {json.dumps({k: round(v, 3) for k, v in clock.items()})}")


def main():
    STATE["t0"] = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", required=True, choices=(*STEPS, PAIRS))
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--input")
    parser.add_argument("--run")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--local")
    parser.add_argument("--dir")
    parser.add_argument("--texts")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent.parent / "config/snapshot.toml"),
    )
    parser.add_argument("--threads", type=int, default=cpus())
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("PYTHONHASHSEED must be 0")
    if args.step == PAIRS:
        if not args.local:
            parser.error("--step pairs needs --local")
        pairs_step(args)
        log("done")
        return
    absent = [n for n in ("repo", "revision", "input", "run") if not getattr(args, n)]
    if absent:
        parser.error(f"--step {args.step} needs --{', --'.join(absent)}")
    shutil.rmtree(WORK, ignore_errors=True)
    (WORK / "out").mkdir(parents=True)
    api = HfApi()
    local = hf_hub_download(
        args.repo,
        f"inputs/{args.input}.parquet",
        repo_type="dataset",
        revision=args.revision,
    )
    source = pq.read_table(local, columns=["id", "text"])
    ids = source.column("id").to_pylist()
    texts = [t or "" for t in source.column("text").to_pylist()]
    STATE["meta"] = {
        "run": args.run,
        "step": args.step,
        "input": args.input,
        "revision": args.revision,
        "shard": args.shard,
        "shards": args.shards,
        "texts": len(texts),
        "texts_sha256": sha256(local),
        "repo_commit": COMMIT,
        "cpus": cpus(),
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
    }
    parts = -(-len(texts) // PART)
    mine = range(
        args.shard * parts // args.shards, (args.shard + 1) * parts // args.shards
    )
    present = set(api.list_repo_files(args.repo, repo_type="dataset"))
    todo = [j for j in mine if f"{key(args.run, args.step, j)}.parquet" not in present]
    log(
        f"{args.step}: {len(texts):,} texts, parts {mine.start}..{mine.stop} of {parts}, {len(todo)} to do"
    )
    if not todo:
        return

    def span(j):
        return range(j * PART, min((j + 1) * PART, len(texts)))

    if args.step == "lex2":
        lex_step(api, args, ids, texts, todo, span)
    else:
        score_step(api, args, ids, texts, todo, span, present)
    log("done")


if __name__ == "__main__":
    main()
