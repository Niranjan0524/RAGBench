"""Compare BM25, MiniLM and reciprocal rank fusion on one development chunk map."""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import random
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from . import chunking, cli, evaluate
from .gold import validate_gold
from .ingest import ingest
from .retrieval import dense, fusion, lexical

SIZE = 180
SEED = 42
PASSES = 5
METHODS = ("bm25", "dense", "hybrid")


def peak_memory_bytes():
    """Peak resident memory of this worker, including libraries and model loading."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError()
        return counters.peak_working_set
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _ms(start):
    return (perf_counter_ns() - start) / 1e6


def _percentiles(samples, key):
    median, tail = np.percentile([sample[key] for sample in samples], [50, 95])
    return {"p50": float(median), "p95": float(tail)}


def measure(queries, encode, search, *, hybrid=False):
    """One excluded first request followed by five paired, shuffled passes."""
    def request(text):
        start = perf_counter_ns()
        query = encode(text)
        encoded = perf_counter_ns()
        hits = search(query, cli.LIMIT)
        searched = perf_counter_ns()
        if hybrid:
            hits = fusion.fuse(*hits, limit=cli.LIMIT)
        end = perf_counter_ns() if hybrid else searched
        return hits, {
            "encode_ms": (encoded - start) / 1e6, "search_ms": (searched - encoded) / 1e6,
            "fusion_ms": (end - searched) / 1e6,
            "total_ms": (end - start) / 1e6, "candidates": len(hits),
        }

    _, cold = request(next(iter(queries.values())))
    rng = random.Random(SEED)
    samples, rankings = [], {}
    for number in range(1, PASSES + 1):
        order = list(queries)
        rng.shuffle(order)
        for key in order:
            hits, timing = request(queries[key])
            samples.append({"pass": number, "id": key, **timing})
            if rankings.setdefault(key, hits) != hits:
                raise ValueError(f"Unstable ranking or score for {key} on pass {number}")
    stats = {
        "first_request": cold, "warm_requests": len(samples),
        "warm_ms": {k: _percentiles(samples, k)
                    for k in ("encode_ms", "search_ms", "fusion_ms", "total_ms")},
        "candidate_counts": dict(sorted(Counter(s["candidates"] for s in samples).items())),
    }
    return {key: [asdict(hit) for hit in rankings[key]] for key in queries}, samples, stats


def worker(method, folder, chunks, queries):
    """A fresh process per method. Only text and IDs are needed for retrieval."""
    folder.mkdir()
    index_dir = folder / "index"
    index_dir.mkdir()
    stats = {"load_ms": 0.0, "embed_ms": 0.0, "build_ms": 0.0,
             "encoded_passages": 0, "reranked_pairs": 0}
    if method not in METHODS:
        raise ValueError("Unknown retrieval method")
    if method in ("bm25", "hybrid"):
        start = perf_counter_ns()
        bm25 = lexical.BM25(chunks)
        stats["build_ms"] = _ms(start)
        encode, search = lexical.terms, bm25.search_terms
        bm25.index.save(str(index_dir), allow_pickle=False)
    if method in ("dense", "hybrid"):
        start = perf_counter_ns()
        encoder = dense.MiniLM()
        stats["load_ms"] = _ms(start)
        start = perf_counter_ns()
        vectors = np.stack([encoder.encode(c.text) for c in chunks])
        stats.update(embed_ms=_ms(start), encoded_passages=len(chunks))
        start = perf_counter_ns()
        index = dense.DenseIndex([c.id for c in chunks], vectors)
        stats["build_ms"] += _ms(start)
        encode, search = encoder.encode, index.search_vector
        np.save(index_dir / "vectors.npy", index.vectors, allow_pickle=False)
    if method == "hybrid":
        def encode(text):
            return lexical.terms(text), encoder.encode(text)

        def search(query, limit):
            return bm25.search_terms(query[0], limit), index.search_vector(query[1], limit)

    rankings, samples, timing = measure(queries, encode, search, hybrid=method == "hybrid")
    stats.update(timing, peak_memory_bytes=peak_memory_bytes(),
                 index_bytes=sum(p.stat().st_size for p in index_dir.iterdir()))
    cli.write_json(folder / "rankings.json", rankings)
    cli.write_json(folder / "timings.json", samples)
    cli.write_json(folder / "stats.json", stats)


def _compare(questions, grades, stats):
    pairs = (("bm25", "dense"), ("bm25", "hybrid"), ("dense", "hybrid"))
    changes = {f"{b}-{a}": evaluate.compare(grades[a], grades[b]) for a, b in pairs}
    means = {name: evaluate.averages(arm) for name, arm in grades.items()}
    lines = [
        "# Development retrieval comparison", "",
        f"Scored {sum(q.answerable for q in questions)} answerable questions. Timed all "
        f"{len(questions)} questions over {PASSES} passes on one CPU thread.", "",
        "| Metric | BM25 | MiniLM | Hybrid |", "|---|---:|---:|---:|",
    ]
    for key in means["bm25"]:
        values = " | ".join(f"{means[m][key]:.4f}" for m in METHODS)
        lines.append(f"| {key} | {values} |")
    multi = [q.id for q in questions if len(q.evidence_groups) > 1]
    if multi:
        rates = [evaluate.averages({qid: grades[m][qid] for qid in multi})["Complete@5"]
                 for m in METHODS]
        lines.append(f"| Complete@5 ({len(multi)} multi-fact) | " +
                     " | ".join(f"{rate:.1%}" for rate in rates) + " |")
    lines.extend(["", "| Recall@5 comparison | Change | Wins | Ties | Losses |",
                  "|---|---:|---|---:|---|"])
    for a, b in pairs:
        delta = {k: v["Recall@5"] for k, v in changes[f"{b}-{a}"].items()}
        wins = ", ".join(k for k, v in delta.items() if v > 0) or "none"
        losses = ", ".join(k for k, v in delta.items() if v < 0) or "none"
        lines.append(f"| {b} minus {a} | {means[b]['Recall@5']-means[a]['Recall@5']:+.4f} "
                     f"| {wins} | {sum(v == 0 for v in delta.values())} | {losses} |")
    lines.extend(["", "## Where the top five fell short", "",
                  "Each entry names a question and one-based fact number. Only the middle "
                  "column can be recovered by reranking the existing pool.", "",
                  "| Method | At ranks 6–20 | Outside the top 20 |", "|---|---|---|"])
    for method in METHODS:
        late, absent = [], []
        for qid, row in grades[method].items():
            if row is None:
                continue
            for fact, rank in enumerate(row["first_ranks"].values(), 1):
                if rank is None:
                    absent.append(f"{qid} #{fact}")
                elif rank > 5:
                    late.append(f"{qid} #{fact} (rank {rank})")
        lines.append(f"| {method} | {', '.join(late) or 'none'} | {', '.join(absent) or 'none'} |")
    lines.extend(["", "## Warm requests", "",
                  "| Method | Requests | p50 ms | p95 ms | Peak MiB | Index bytes |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, row in stats.items():
        total = row["warm_ms"]["total_ms"]
        lines.append(f"| {name} | {row['warm_requests']} | {total['p50']:.3f} | {total['p95']:.3f} "
                     f"| {row['peak_memory_bytes']/2**20:.1f} | {row['index_bytes']} |")
    lines.extend(["", "Index sizes exclude the shared chunks and model weights. Peak memory "
                  "includes each worker's imports, index and model. Repeated requests measure "
                  "timing variability on the same questions.", "",
                  "| Method | Load ms | Embed ms | Build ms | First request ms |",
                  "|---|---:|---:|---:|---:|"])
    for name, row in stats.items():
        lines.append(f"| {name} | {row['load_ms']:.1f} | {row['embed_ms']:.1f} | "
                     f"{row['build_ms']:.1f} | {row['first_request']['total_ms']:.3f} |")
    lines.extend(["", "## First matching rank per fact", "",
                  "A dash means no match in the top 20. Facts follow the gold label order.", "",
                  "| Question | Category | BM25 | MiniLM | Hybrid |", "|---|---|---|---|---|"])
    for q in questions:
        if q.answerable:
            ranks = [", ".join(str(r or "-") for r in grades[m][q.id]["first_ranks"].values())
                     for m in METHODS]
            lines.append(f"| {q.id} | {q.category} | " + " | ".join(ranks) + " |")
    return changes, "\n".join(lines) + "\n"


def benchmark(data: Path, output: Path):
    dense.verify_model()
    start = perf_counter_ns()
    ingest(data / "manifest.json", expanded=True)
    parse_ms = _ms(start)
    corpus, labels, passages, blocks = validate_gold(data, expanded=True)
    questions = [q for q in labels if q.split == "dev"]
    queries = {q.id: q.question for q in questions}
    tokenizer = chunking.load_tokenizer(dense.MODEL_PATH / "tokenizer.json")
    start = perf_counter_ns()
    chunks = chunking.fixed_windows(blocks.values(), tokenizer, SIZE, cli.OVERLAP)
    chunk_ms = _ms(start)
    by_id = {c.id: c for c in chunks}
    output.mkdir(parents=True, exist_ok=False)
    cli.write_json(output / "chunks.json", [asdict(c) for c in chunks])

    stats, grades, saved = {}, {}, {}
    for method in METHODS:
        folder = output / method
        process = multiprocessing.get_context("spawn").Process(
            target=worker, args=(method, folder, chunks, queries)
        )
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"{method} worker failed with exit code {process.exitcode}")
        stats[method] = json.loads((folder / "stats.json").read_bytes())
        rankings = json.loads((folder / "rankings.json").read_bytes())
        if method == "hybrid":
            for key in queries:
                components = [[lexical.Hit(**h) for h in saved[m][key]] for m in ("bm25", "dense")]
                replay = fusion.fuse(*components, limit=cli.LIMIT)
                if rankings[key] != [asdict(h) for h in replay]:
                    raise ValueError(f"{key}: fusion differs from independent rankings")
        saved[method] = rankings
        grades[method] = {
            q.id: evaluate.grade(q, [by_id[h["chunk_id"]] for h in rankings[q.id]], passages)
            for q in questions
        }
        cli.write_json(folder / "grades.json", grades[method])

    inputs = ["manifest.json", "gold/v1/corpus.json", "gold/v1/splits.json",
              "gold/v1/questions.jsonl", "gold/v1/evidence.jsonl"]
    means = {name: evaluate.averages(rows) for name, rows in grades.items()}
    manifest = cli.run_manifest(data, corpus, "dev", inputs, {SIZE: len(chunks)}, means)
    manifest.update({
        "methods": METHODS, "rrf_k": fusion.RRF_K, "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "threads": 1, "batch_size": 1, "seed": SEED, "passes": PASSES,
        "parse_ms": parse_ms, "chunk_ms": chunk_ms, "stats": stats,
        "chunks_sha256": hashlib.sha256((output / "chunks.json").read_bytes()).hexdigest(),
        "model": chunking.MODEL, "model_sha256": dense.FILES, "dimensions": dense.DIMENSIONS,
        "packages": {p: version(p) for p in ("torch", "sentence-transformers", "numpy")},
    })
    cli.write_json(output / "manifest.json", manifest)
    changes, report = _compare(questions, grades, stats)
    cli.write_json(output / "deltas.json", changes)
    (output / "comparison.md").write_text(report, encoding="utf-8")
    print(report, f"Saved to {output}", sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Download and check MiniLM files")
    if parser.parse_args().prepare:
        dense.verify_model(download=True)
        print(f"Verified {dense.MODEL_PATH}")
        return
    # Spawned workers inherit these settings before importing NumPy, tokenizers or torch.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONHASHSEED=str(SEED))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    benchmark(Path("data"), Path("runs") / f"retrieval-{stamp}")


if __name__ == "__main__":
    main()
