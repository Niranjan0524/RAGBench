"""Rescore the frozen development candidate lists without changing their membership."""

import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

from . import benchmark, chunking, cli, evaluate
from .gold import validate_gold
from .retrieval import dense, fusion, lexical

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MODEL_PATH = Path("models/ms-marco-MiniLM-L6-v2") / REVISION
FILES = {
    "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    "vocab.txt": dense.FILES["vocab.txt"],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def development(folder, data=Path("data")):
    """Verify the saved chunk map against the actual v1 source blocks."""
    manifest = read(folder / "manifest.json")
    corpus, labels, passages, blocks = validate_gold(data, expanded=True)
    if (manifest["corpus"] != corpus.model_dump() or manifest["split"] != "dev"
            or manifest["scoring_version"] != evaluate.SCORING_VERSION
            or manifest["chunks_sha256"] != digest(folder / "chunks.json")
            or manifest["inputs_sha256"]["gold/v1/splits.json"] != digest(data / "gold/v1/splits.json")):
        raise ValueError("Incompatible retrieval run")
    tokenizer = chunking.load_tokenizer(dense.MODEL_PATH / "tokenizer.json")
    chunks = chunking.fixed_windows(blocks.values(), tokenizer, benchmark.SIZE, cli.OVERLAP)
    if json.loads(json.dumps([asdict(c) for c in chunks])) != read(folder / "chunks.json"):
        raise ValueError("Saved chunks differ from the frozen corpus")
    return {q.id: q for q in labels if q.split == "dev"}, passages, {c.id: c for c in chunks}


class CrossEncoder:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH, local_files_only=True, use_safetensors=True
        ).eval()
        self.inference = torch.inference_mode

    def __call__(self, question, passage):
        pair = self.tokenizer(question, passage, truncation=False, return_tensors="pt")
        if pair["input_ids"].shape[1] > self.model.config.max_position_embeddings:
            raise ValueError("Pair exceeds the cross-encoder window")
        with self.inference():
            return self.model(**pair).logits.item()


def rescore(question, candidates, chunks, score):
    ids = [h["chunk_id"] for h in candidates]
    if len(ids) != len(set(ids)) or not set(ids).issubset(chunks):
        raise ValueError("Duplicate or unknown candidate")
    ranked = [lexical.Hit(key, score(question, chunks[key].text)) for key in ids]
    if not all(math.isfinite(hit.score) for hit in ranked):
        raise ValueError("Non-finite cross-encoder score")
    return [asdict(h) for h in sorted(ranked, key=lambda h: (-h.score, h.chunk_id))]


def run(folder):
    questions, passages, chunks = development(folder)
    saved = {m: read(folder / m / "rankings.json") for m in benchmark.METHODS}
    if any(rows.keys() != questions.keys() for rows in saved.values()):
        raise ValueError("Expected exactly the development IDs")
    for key in questions:
        components = [[lexical.Hit(**h) for h in saved[m][key]] for m in ("bm25", "dense")]
        if [asdict(h) for h in fusion.fuse(*components, limit=cli.LIMIT)] != saved["hybrid"][key]:
            raise ValueError("Hybrid candidates differ from the original component rankings")

    start = perf_counter_ns()
    scorer = CrossEncoder()
    load_ms = benchmark._ms(start)
    queries = {key: q.question for key, q in questions.items()}
    first = next(iter(queries))
    start = perf_counter_ns()
    rescore(queries[first], saved["hybrid"][first], chunks, scorer)
    cold_ms = benchmark._ms(start)
    ranks, samples = {}, []
    rng = random.Random(benchmark.SEED)
    for number in range(1, benchmark.PASSES + 1):
        order = list(queries)
        rng.shuffle(order)
        for key in order:
            start = perf_counter_ns()
            hits = rescore(queries[key], saved["hybrid"][key], chunks, scorer)
            samples.append({"pass": number, "id": key, "rerank_ms": benchmark._ms(start),
                            "pairs": len(hits)})
            if ranks.setdefault(key, hits) != hits:
                raise ValueError(f"{key}: unstable cross-encoder result")
        print(f"Completed pass {number}", flush=True)
    grades = {k: evaluate.grade(q, [chunks[h["chunk_id"]] for h in ranks[k]], passages)
              for k, q in questions.items()}
    stats = {"model": MODEL, "revision": REVISION, "sha256": FILES, "git": cli.git_revision(),
             "hybrid_sha256": digest(folder / "hybrid/rankings.json"),
             "load_ms": load_ms, "first_ms": cold_ms, "peak_memory_bytes": benchmark.peak_memory_bytes(),
             "rerank_ms": benchmark._percentiles(samples, "rerank_ms"),
             "pairs": sum(row["pairs"] for row in samples), "means": evaluate.averages(grades)}
    deltas = {m: evaluate.compare(read(folder / m / "grades.json"), grades)
              for m in ("hybrid", "bm25")}
    if any(item["Recall@20"] for item in deltas["hybrid"].values()):
        raise ValueError("Candidate coverage changed")
    out = folder / "reranked"
    out.mkdir(exist_ok=False)
    for name, rows in [("rankings", ranks), ("grades", grades), ("stats", stats),
                       ("timings", samples), ("deltas", deltas)]:
        cli.write_json(out / f"{name}.json", rows)
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if not args.run and not args.prepare:
        parser.error("Provide a retrieval run directory or --prepare")
    dense.verify_files(MODEL_PATH, MODEL, REVISION, FILES, download=args.prepare)
    if args.run:
        os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                          HF_HUB_DISABLE_PROGRESS_BARS="1")
        run(args.run)


if __name__ == "__main__":
    main()
