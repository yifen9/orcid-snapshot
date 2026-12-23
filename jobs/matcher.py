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
import time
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
GENERATORS = ["lex2", "dense_me5b_chunks"]
EMPTY = ["neighbour", "top5"]
CHOOSER = "chooser_student.json"
DEVICE = "cuda:0"
PART = 1 << 14
LEX_TASK = 1 << 5
CHOOSER_TASK = 1 << 8
STUDENT_BATCH = 1 << 9
LOADERS = 1
ATTEMPTS = 8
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


def install():
    repo = WORK / "repo"
    archive = WORK / "source.tar.gz"
    fetch(SOURCE, archive)
    with tarfile.open(archive) as t:
        t.extractall(WORK / "source", filter="data")
    (top,) = (WORK / "source").iterdir()
    top.rename(repo)
    manifest = json.loads((repo / "models/MANIFEST.json").read_text())
    for name, entry in manifest["files"].items():
        if "sha256" in entry and sha256(repo / "models" / name) != entry["sha256"]:
            raise SystemExit(f"models/{name} does not match MANIFEST.json")
    tarball = WORK / "student_model.tar.gz"
    fetch(STUDENT, tarball)
    if sha256(tarball) != STUDENT_SHA256:
        raise SystemExit("student_model.tar.gz has the wrong sha256")
    with tarfile.open(tarball) as t:
        t.extractall(WORK, filter="data")
    tarball.unlink()
    if sha256(WORK / "student_model/model.pt") != MODEL_SHA256:
        raise SystemExit("model.pt has the wrong sha256")
    return repo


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


def predict32(model, tok, records, dev, maxlen):
    import torch

    student = STATE["student"]
    model.eval()
    order = sorted(
        range(len(records)), key=lambda i: len(records[i]["s"]) + len(records[i]["c"])
    )
    out = [0.0] * len(records)
    batches = student._Batches(tok, records, order, STUDENT_BATCH, maxlen)
    loader = torch.utils.data.DataLoader(
        batches,
        batch_size=None,
        num_workers=LOADERS,
        prefetch_factor=8,
        collate_fn=lambda x: x,
    )
    with torch.no_grad():
        for idx, e in loader:
            z = model(e["input_ids"].to(dev), e["attention_mask"].to(dev))
            for j, p in zip(idx, torch.sigmoid(z.float()).cpu().tolist()):
                out[j] = p
    return out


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
    records = [{"s": s[:1500], "c": ix.card(i)} for _, s, i in pairs]
    model, tok, dev, maxlen = STATE["model"]
    p = predict32(model, tok, records, dev, maxlen)
    torch.cuda.synchronize()
    clock["student"] = time.time() - start
    rounded = {(k, i): round(q, 4) for (k, _, i), q in zip(pairs, p)}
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


def upload(api, args, name, data, clock):
    path = WORK / "out" / f"{name}.parquet"
    pq.write_table(data, path, compression="zstd")
    meta = WORK / "out" / f"{name}.json"
    meta.write_text(json.dumps({**STATE["meta"], **clock}, indent=1) + "\n")
    prefix = f"outputs/{args.run}/{name}"
    for attempt in range(ATTEMPTS):
        try:
            api.create_commit(
                repo_id=args.repo,
                repo_type="dataset",
                operations=[
                    CommitOperationAdd(f"{prefix}.json", str(meta)),
                    CommitOperationAdd(f"{prefix}.parquet", str(path)),
                ],
                commit_message=f"{args.run} {name}",
            )
            log(f"uploaded {prefix}")
            return
        except OSError as e:
            log(f"upload {prefix} failed: {e}")
            time.sleep(2**attempt)
    raise RuntimeError(f"could not upload {prefix}")


def main():
    STATE["t0"] = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("PYTHONHASHSEED must be 0")
    shutil.rmtree(WORK, ignore_errors=True)
    (WORK / "out").mkdir(parents=True)
    api = HfApi()
    source = pq.read_table(
        hf_hub_download(
            args.repo,
            f"inputs/{args.input}.parquet",
            repo_type="dataset",
            revision=args.revision,
        ),
        columns=["id", "text"],
    )
    ids = source.column("id").to_pylist()
    texts = [t or "" for t in source.column("text").to_pylist()]
    parts = -(-len(texts) // PART)
    mine = range(
        args.shard * parts // args.shards, (args.shard + 1) * parts // args.shards
    )
    present = set(api.list_repo_files(args.repo, repo_type="dataset"))
    todo = [
        j for j in mine if f"outputs/{args.run}/{j * PART:08d}.parquet" not in present
    ]
    log(
        f"{len(texts):,} texts, parts {mine.start}..{mine.stop} of {parts}, {len(todo)} to do"
    )
    if not todo:
        return
    repo = install()
    sys.path.insert(0, str(repo))
    import torch
    import transformers
    from matcher import candidates as cg
    from matcher import student
    from matcher.decider import POOL, Features
    from matcher.gbt import load_decider
    from matcher.retrieve import Index

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = repo / "models"
    cards = models / "institutions.jsonl.gz"
    ix = Index(str(cards))
    chooser_path = models / CHOOSER
    fset = json.loads(chooser_path.read_text()).get("fset", "v1")
    features = Features(
        ix,
        str(models / "lineage.jsonl.gz"),
        ror_rel=str(models / "ror_rel.jsonl.gz") if fset == "ror" else None,
    )
    STATE.update(
        cg=cg,
        ix=ix,
        student=student,
        chooser=load_decider(str(chooser_path), features),
        ror=ror_map(cards),
        dense_names=cg.names_for_dense(ix),
        pool_sizes=POOL,
        base=snapshot_download(BASE, revision=BASE_REVISION, ignore_patterns=IGNORE),
    )
    workers = max(1, cpus() - 1 - LOADERS)
    log(f"matcher {COMMIT} installed, cards and chooser loaded, {workers} workers")
    gc.collect()
    gc.freeze()
    pool = multiprocessing.get_context("fork").Pool(workers)
    STATE["model"] = student.load(str(WORK / "student_model"), STATE["base"])
    STATE["meta"] = {
        "run": args.run,
        "input": args.input,
        "revision": args.revision,
        "shard": args.shard,
        "shards": args.shards,
        "texts": len(texts),
        "repo_commit": COMMIT,
        "model_pt_sha256": MODEL_SHA256,
        "base_model": BASE,
        "base_revision": BASE_REVISION,
        "generators": GENERATORS,
        "generators_empty": EMPTY,
        "chooser": CHOOSER,
        "chooser_fset": fset,
        "dense_device": DEVICE,
        "student_dtype": "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cpus": cpus(),
        "workers": workers,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
    }
    start = time.time()
    _, STATE["names"] = cg.dense_chunks_all(
        [""], STATE["dense_names"], model_name=STATE["base"], device=DEVICE
    )
    STATE["meta"]["names_seconds"] = time.time() - start
    STATE["meta"]["setup_seconds"] = time.time() - STATE["t0"]
    log(f"student on {STATE['model'][2]}, {STATE['meta']['gpu']}, names embedded")

    def span(j):
        return range(j * PART, min((j + 1) * PART, len(texts)))

    def submit_lex(j):
        rows = span(j)
        return pool.map_async(
            lex_task, chunks(texts[rows.start : rows.stop], LEX_TASK), chunksize=1
        )

    lex = {j: submit_lex(j) for j in todo[:2]}
    uploads = ThreadPoolExecutor(1)
    sent = []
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
        sent.append(uploads.submit(upload, api, args, f"{j * PART:08d}", data, clock))
        log(f"part {j}: {json.dumps({k: round(v, 3) for k, v in clock.items()})}")

    for n, j in enumerate(todo):
        clock = {"begin": time.time(), "rows": len(span(j))}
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
    for future in sent:
        future.result()
    pool.close()
    pool.join()
    log("done")


if __name__ == "__main__":
    main()
