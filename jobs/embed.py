# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub>=1.0",
#     "numpy>=2.0",
#     "pyarrow>=21",
#     "sentence-transformers>=5.1",
#     "torch>=2.8",
# ]
# ///
import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-m3"
MAX_TOKENS = 128
CHUNK = 1 << 16
BUDGET = 1 << 17
MAX_BATCH = 1 << 11
QUERY_BLOCK = 1 << 13
CANDIDATE_BLOCK = 1 << 17
ORG_COUNTRY_K = 16
ORG_GLOBAL_K = 4
NEIGHBOUR_K = 16
WORK = Path("/tmp/embed")
INPUTS = ("org_names", "ror_names", "role_titles", "departments")
PREFIX = "v2"


class Clock:
    def __init__(self):
        self.seconds = {}

    def stage(self, name, start):
        torch.cuda.synchronize()
        self.seconds[name] = round(self.seconds.get(name, 0.0) + time.time() - start, 3)
        print(f"{name} {self.seconds[name]:.1f}s", flush=True)


class Embedder:
    def __init__(self, path):
        self.model = SentenceTransformer(
            path, device="cuda", model_kwargs={"torch_dtype": torch.float16}
        )
        self.model.max_seq_length = MAX_TOKENS
        self.model.eval()
        self.dim = self.model.get_sentence_embedding_dimension()
        self.tokenizer = self.model.tokenizer.backend_tokenizer
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad = self.model.tokenizer.pad_token_id
        self.eos = self.model.tokenizer.eos_token_id

    def prepare(self, texts):
        ids = [e.ids for e in self.tokenizer.encode_batch(texts)]
        lengths = np.fromiter((len(i) for i in ids), dtype=np.int64, count=len(ids))
        truncated = int((lengths > MAX_TOKENS).sum())
        clipped = np.minimum(lengths, MAX_TOKENS)
        order = np.argsort(clipped, kind="stable")
        batches = []
        start = 0
        while start < len(order):
            width = int(clipped[order[min(start + MAX_BATCH, len(order)) - 1]])
            size = max(1, min(MAX_BATCH, BUDGET // width))
            rows = order[start : start + size]
            width = int(clipped[rows[-1]])
            tokens = np.full((len(rows), width), self.pad, dtype=np.int64)
            mask = np.zeros((len(rows), width), dtype=np.int64)
            for r, row in enumerate(rows):
                seq = ids[row]
                if len(seq) > MAX_TOKENS:
                    seq = seq[: MAX_TOKENS - 1] + [self.eos]
                tokens[r, : len(seq)] = seq
                mask[r, : len(seq)] = 1
            batches.append(
                (
                    torch.from_numpy(rows),
                    torch.from_numpy(tokens),
                    torch.from_numpy(mask),
                )
            )
            start += len(rows)
        return (
            batches,
            truncated,
            int(clipped.sum()),
            sum(int(t.numel()) for _, t, _ in batches),
        )

    @torch.inference_mode()
    def embed(self, strings, path):
        unique = pc.unique(strings)
        unique = unique.take(pc.sort_indices(pc.utf8_length(unique)))
        index = (
            pc.index_in(strings, value_set=unique)
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
        )
        texts = unique.to_pylist()
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(len(texts), self.dim)
        )
        stats = {
            "rows": len(strings),
            "embedded": len(texts),
            "chars": int(pc.sum(pc.utf8_length(unique)).as_py() or 0),
        }
        stats.update(truncated=0, tokens=0, padded_tokens=0)
        starts = list(range(0, len(texts), CHUNK))
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.prepare, texts[:CHUNK])
            for n, lo in enumerate(starts):
                batches, truncated, tokens, padded = pending.result()
                if n + 1 < len(starts):
                    pending = pool.submit(
                        self.prepare, texts[starts[n + 1] : starts[n + 1] + CHUNK]
                    )
                stats["truncated"] += truncated
                stats["tokens"] += tokens
                stats["padded_tokens"] += padded
                chunk = torch.empty(
                    (min(CHUNK, len(texts) - lo), self.dim),
                    dtype=torch.float16,
                    device="cuda",
                )
                for rows, tokens_, mask in batches:
                    features = {
                        "input_ids": tokens_.cuda(non_blocking=True),
                        "attention_mask": mask.cuda(non_blocking=True),
                    }
                    vectors = self.model(features)["sentence_embedding"].float()
                    chunk[rows.cuda()] = torch.nn.functional.normalize(
                        vectors, dim=1
                    ).half()
                out[lo : lo + len(chunk)] = chunk.cpu().numpy()
        out.flush()
        return index, stats


def load(path, rows):
    table = pq.read_table(path)
    return table.slice(0, rows) if rows else table


def gather(emb, unique_rows):
    out = torch.empty(
        (len(unique_rows), emb.shape[1]), dtype=torch.float16, device="cuda"
    )
    for lo in range(0, len(unique_rows), 1 << 18):
        piece = np.ascontiguousarray(emb[unique_rows[lo : lo + (1 << 18)]])
        out[lo : lo + len(piece)] = torch.from_numpy(piece).cuda()
    return out


def top(queries, candidates, k):
    k = min(k, len(candidates))
    best_v = best_i = None
    for lo in range(0, len(candidates), CANDIDATE_BLOCK):
        scores = queries @ candidates[lo : lo + CANDIDATE_BLOCK].T
        v, i = scores.topk(min(k, scores.shape[1]), dim=1)
        i += lo
        if best_v is not None:
            v = torch.cat([best_v, v], dim=1)
            i = torch.cat([best_i, i], dim=1)
            v, j = v.topk(k, dim=1)
            i = i.gather(1, j)
        best_v, best_i = v, i
    return best_v.float().cpu().numpy(), best_i.cpu().numpy()


def search(emb, index, query_rows, candidates, candidate_rows, k, exclude_self):
    query_rows = query_rows[np.argsort(index[query_rows], kind="stable")]
    for lo in range(0, len(query_rows), QUERY_BLOCK):
        q = query_rows[lo : lo + QUERY_BLOCK]
        v, i = top(gather(emb, index[q]), candidates, k + exclude_self)
        nb = candidate_rows[i]
        keep = np.ones(nb.shape, dtype=bool)
        if exclude_self:
            is_self = nb == q[:, None]
            order = np.argsort(is_self, axis=1, kind="stable")
            v = np.take_along_axis(v, order, 1)
            nb = np.take_along_axis(nb, order, 1)
            keep = ~np.take_along_axis(is_self, order, 1)
            keep[:, k:] = False
        rank = np.broadcast_to(np.arange(1, nb.shape[1] + 1, dtype=np.uint8), nb.shape)
        qid = np.broadcast_to(q[:, None], nb.shape)
        yield qid[keep], rank[keep], nb[keep], v[keep]


def first_k(groups, k):
    order = np.argsort(groups, axis=1, kind="stable")
    ordered = np.take_along_axis(groups, order, 1)
    new = np.ones(ordered.shape, dtype=bool)
    new[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    first = np.empty_like(new)
    np.put_along_axis(first, order, new, 1)
    return first.sum(1) >= k, np.argsort(~first, axis=1, kind="stable")[:, :k]


def top_distinct(queries, candidates, groups, k, stats):
    width = min(4 * k, len(candidates))
    values = np.empty((len(queries), k), dtype=np.float32)
    rows = np.empty((len(queries), k), dtype=np.int64)
    pending = np.arange(len(queries))
    while len(pending):
        v, i = top(queries[torch.from_numpy(pending).cuda()], candidates, width)
        enough, pick = first_k(groups[i], k)
        done = enough | (width >= len(candidates))
        values[pending[done]] = np.take_along_axis(v[done], pick[done], 1)
        rows[pending[done]] = np.take_along_axis(i[done], pick[done], 1)
        pending = pending[~done]
        stats["widened"] += len(pending)
        width = min(2 * width, len(candidates))
    return values, rows


def search_distinct(emb, index, query_rows, candidates, groups, k, stats):
    query_rows = query_rows[np.argsort(index[query_rows], kind="stable")]
    k = min(k, len(np.unique(groups)))
    for lo in range(0, len(query_rows), QUERY_BLOCK):
        q = query_rows[lo : lo + QUERY_BLOCK]
        v, i = top_distinct(gather(emb, index[q]), candidates, groups, k, stats)
        rank = np.broadcast_to(np.arange(1, i.shape[1] + 1, dtype=np.uint8), i.shape)
        qid = np.broadcast_to(q[:, None], i.shape)
        yield qid.ravel(), rank.ravel(), i.ravel(), v.ravel()


def explode(table, column):
    lists = table.column(column).combine_chunks()
    return pc.list_parent_indices(lists).to_numpy().astype(np.int64), pc.list_flatten(
        lists
    )


def org_stage(embedder, tables, clock, stats, out):
    start = time.time()
    ror_index, stats["ror_names"] = embedder.embed(
        tables["ror_names"].column("text"), WORK / "ror.npy"
    )
    clock.stage("embed_ror_names", start)
    start = time.time()
    org_index, stats["org_names"] = embedder.embed(
        tables["org_names"].column("text"), WORK / "org.npy"
    )
    clock.stage("embed_org_names", start)
    start = time.time()
    ror_emb = np.load(WORK / "ror.npy", mmap_mode="r")
    org_emb = np.load(WORK / "org.npy", mmap_mode="r")
    ror_ids = tables["ror_names"].column("id").to_numpy().astype(np.int64)
    org_ids = tables["org_names"].column("id").to_numpy().astype(np.int64)
    ror_strings = tables["ror_names"].column("ror").combine_chunks()
    ror_groups = pc.dictionary_encode(ror_strings).indices.to_numpy().astype(np.int64)
    candidates = gather(ror_emb, ror_index)
    schema = pa.schema(
        [
            ("org_id", pa.uint32()),
            ("country", pa.string()),
            ("rank", pa.uint8()),
            ("ror", pa.string()),
            ("best_name_id", pa.uint32()),
            ("cosine", pa.float32()),
            ("scope", pa.string()),
        ]
    )
    result = {"rows": 0, "pairs": {"country": 0, "global": 0}, "widened": 0}
    with pq.ParquetWriter(
        out / "org_neighbours.parquet", schema, compression="zstd"
    ) as writer:

        def write(q, rank, nb, v, country, scope):
            n = len(q)
            writer.write_table(
                pa.table(
                    [
                        pa.array(org_ids[q].astype(np.uint32)),
                        pa.array([country] * n, pa.string()),
                        pa.array(rank),
                        ror_strings.take(pa.array(nb)),
                        pa.array(ror_ids[nb].astype(np.uint32)),
                        pa.array(np.clip(v, -1, 1).astype(np.float32)),
                        pa.array([scope] * n, pa.string()),
                    ],
                    schema=schema,
                )
            )
            result["rows"] += n

        all_rows = np.arange(len(org_ids))
        all_ror = np.arange(len(ror_ids))
        result["pairs"]["global"] = len(all_rows) * len(all_ror)
        for q, rank, i, v in search_distinct(
            org_emb, org_index, all_rows, candidates, ror_groups, ORG_GLOBAL_K, result
        ):
            write(q, rank, all_ror[i], v, None, "global")
        org_parent, org_country = explode(tables["org_names"], "countries")
        ror_parent, ror_country = explode(tables["ror_names"], "countries")
        org_codes = org_country.to_numpy(zero_copy_only=False)
        ror_codes = ror_country.to_numpy(zero_copy_only=False)
        by_country = {}
        for code, parent in zip(ror_codes, ror_parent):
            by_country.setdefault(code, []).append(parent)
        query_order = np.argsort(org_codes, kind="stable")
        codes, first = np.unique(org_codes[query_order], return_index=True)
        bounds = list(first) + [len(query_order)]
        for c, code in enumerate(codes):
            if code not in by_country:
                continue
            query_rows = org_parent[query_order[bounds[c] : bounds[c + 1]]]
            candidate_rows = np.array(by_country[code], dtype=np.int64)
            result["pairs"]["country"] += len(query_rows) * len(candidate_rows)
            local = candidates[torch.from_numpy(candidate_rows).cuda()]
            for q, rank, i, v in search_distinct(
                org_emb,
                org_index,
                query_rows,
                local,
                ror_groups[candidate_rows],
                ORG_COUNTRY_K,
                result,
            ):
                write(q, rank, candidate_rows[i], v, str(code), "country")
            del local
    del candidates
    torch.cuda.empty_cache()
    (WORK / "ror.npy").unlink()
    (WORK / "org.npy").unlink()
    clock.stage("neighbours_org", start)
    return result


def labelled_stage(embedder, table, key, id_name, partition, clock, stats, out):
    start = time.time()
    index, stats[key] = embedder.embed(table.column("text"), WORK / f"{key}.npy")
    clock.stage(f"embed_{key}", start)
    start = time.time()
    emb = np.load(WORK / f"{key}.npy", mmap_mode="r")
    ids = table.column("id").to_numpy().astype(np.int64)
    labelled = table.column("labelled").to_numpy(zero_copy_only=False)
    groups = (
        table.column(partition).to_numpy(zero_copy_only=False)
        if partition
        else np.zeros(len(ids), dtype=np.int8)
    )
    schema = pa.schema(
        [
            (id_name, pa.uint32()),
            ("rank", pa.uint8()),
            (f"neighbour_{id_name}", pa.uint32()),
            ("cosine", pa.float32()),
        ]
    )
    pairs = 0
    rows = 0
    name = id_name.removesuffix("_id")
    with pq.ParquetWriter(
        out / f"{name}_neighbours.parquet", schema, compression="zstd"
    ) as writer:
        for group in sorted(set(groups.tolist()), key=str):
            in_group = groups == group
            query_rows = np.flatnonzero(in_group)
            candidate_rows = np.flatnonzero(in_group & labelled)
            if len(candidate_rows) == 0:
                continue
            pairs += len(query_rows) * len(candidate_rows)
            ordered = candidate_rows[np.argsort(index[candidate_rows], kind="stable")]
            candidates = gather(emb, index[ordered])
            for q, rank, nb, v in search(
                emb, index, query_rows, candidates, ordered, NEIGHBOUR_K, 1
            ):
                writer.write_table(
                    pa.table(
                        [
                            pa.array(ids[q].astype(np.uint32)),
                            pa.array(rank),
                            pa.array(ids[nb].astype(np.uint32)),
                            pa.array(np.clip(v, -1, 1).astype(np.float32)),
                        ],
                        schema=schema,
                    )
                )
                rows += len(q)
            del candidates
            torch.cuda.empty_cache()
    (WORK / f"{key}.npy").unlink()
    clock.stage(f"neighbours_{name}", start)
    return {"rows": rows, "pairs": pairs}


@torch.inference_mode()
def probe(embedder):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.nn.functional.normalize(
        torch.randn(QUERY_BLOCK, embedder.dim, device="cuda", generator=g), dim=1
    ).half()
    c = torch.nn.functional.normalize(
        torch.randn(CANDIDATE_BLOCK, embedder.dim, device="cuda", generator=g), dim=1
    ).half()
    top(q, c, NEIGHBOUR_K + 1)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(8):
        top(q, c, NEIGHBOUR_K + 1)
    torch.cuda.synchronize()
    block = (time.time() - start) / 8
    rows = BUDGET // MAX_TOKENS
    features = {
        "input_ids": torch.randint(
            5, 200000, (rows, MAX_TOKENS), device="cuda", generator=g
        ),
        "attention_mask": torch.ones(
            (rows, MAX_TOKENS), dtype=torch.int64, device="cuda"
        ),
    }
    embedder.model(features)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(8):
        embedder.model(features)
    torch.cuda.synchronize()
    batch = (time.time() - start) / 8
    del q, c, features
    torch.cuda.empty_cache()
    return {
        "block_pairs": QUERY_BLOCK * CANDIDATE_BLOCK,
        "block_seconds": round(block, 5),
        "full_width_tokens": rows * MAX_TOKENS,
        "full_width_seconds": round(batch, 5),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    clock = Clock()
    begin = time.time()
    shutil.rmtree(WORK, ignore_errors=True)
    out = WORK / "out"
    out.mkdir(parents=True)
    start = time.time()
    tables = {
        name: load(
            hf_hub_download(
                args.repo, f"{PREFIX}/inputs/{name}.parquet", repo_type="dataset"
            ),
            args.limit,
        )
        for name in INPUTS
    }
    path = snapshot_download(
        MODEL,
        revision=args.revision,
        ignore_patterns=["onnx/*", "imgs/*", "*.jpg", "*.pt"],
    )
    clock.stage("download", start)
    start = time.time()
    embedder = Embedder(path)
    clock.stage("load_model", start)
    start = time.time()
    rates = probe(embedder)
    clock.stage("probe", start)
    stats = {}
    outputs = {"org_neighbours": org_stage(embedder, tables, clock, stats, out)}
    outputs["role_neighbours"] = labelled_stage(
        embedder,
        tables["role_titles"],
        "role_titles",
        "role_id",
        "section",
        clock,
        stats,
        out,
    )
    outputs["department_neighbours"] = labelled_stage(
        embedder,
        tables["departments"],
        "departments",
        "department_id",
        None,
        clock,
        stats,
        out,
    )
    run = {
        "run": args.run,
        "limit": args.limit,
        "model": MODEL,
        "revision": Path(path).name,
        "max_seq_length": MAX_TOKENS,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "probe": rates,
        "inputs": stats,
        "outputs": outputs,
        "seconds": clock.seconds,
        "wall_seconds": round(time.time() - begin, 3),
        "disk_free_gb": round(shutil.disk_usage(WORK).free / 2**30, 1),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run), flush=True)
    HfApi().upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=out,
        path_in_repo=f"{PREFIX}/outputs/{args.run}",
    )
    print("uploaded", flush=True)


main()
