"""Read-only views of v1 development results. No model or SDK imports."""

import hashlib
import json
from pathlib import Path
from statistics import mean

from . import evaluate
from .gold import load_labels

METHODS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "reranked": "Hybrid + reranker"}
INVALID = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels(data):
    _, questions, _ = load_labels(data, expanded=True)
    return {q.id: q for q in questions if q.split == "dev"}


def verify(folder, data):
    meta = read(folder / "manifest.json")
    if (meta["split"] != "dev" or meta["scoring_version"] != evaluate.SCORING_VERSION
            or meta["inputs_sha256"]["gold/v1/splits.json"] != digest(data / "gold/v1/splits.json")
            or meta["budget"] != 900 or meta["overlap"] != 30):
        raise ValueError("Incompatible development run")
    return meta


def retrieval(folder, data, questions):
    """Project only ranks and times for the shareable report."""
    meta = verify(folder, data)
    if digest(folder / "chunks.json") != meta["chunks_sha256"]:
        raise ValueError("Chunk map changed")
    result = {}
    for method in METHODS:
        path = folder / method
        if method == "reranked" and not path.exists():
            continue
        grades = read(path / "grades.json")
        stats = read(path / "stats.json")
        if grades.keys() != questions.keys():
            raise ValueError("Unexpected question set")
        if method == "reranked":
            if stats["hybrid_sha256"] != digest(folder / "hybrid/rankings.json"):
                raise ValueError("Hybrid ranking changed")
            times = stats["rerank_ms"]
        else:
            times = stats["warm_ms"]["total_ms"]
        ranks = {}
        for key, q in questions.items():
            if q.answerable:
                values = [grades[key]["first_ranks"][g.fact] for g in q.evidence_groups]
                if any(v is not None and (type(v) is not int or not 1 <= v <= 20) for v in values):
                    raise ValueError("Invalid evidence rank")
                ranks[key] = values
        result[method] = {"ranks": ranks, "ms": {k: float(times[k]) for k in ("p50", "p95")}}
    return result


def metrics(ranks, k):
    hits = [r for r in ranks if r and r <= k]
    return {"Recall": len(hits)/len(ranks), "Hit": float(bool(hits)),
            "Complete": float(len(hits) == len(ranks)), "MRR": 1/min(hits) if hits else 0.0}


def aggregate(report, ids, k):
    result = {}
    for method, arm in report.items():
        rows = [metrics(arm["ranks"][i], k) for i in ids]
        result[method] = {key: mean(r[key] for r in rows) for key in rows[0]}
    return result


def chunking(folder, data):
    meta = verify(folder, data)
    return {size: {"chunks": meta["chunk_counts"][size], **meta["means"][size]}
            for size in ("120", "180")}


def answers(folder, challenger, questions):
    path = folder / f"answers-{challenger}"
    config = read(path / "manifest.json")
    methods = ["bm25", challenger]
    if (config["chunks"] != digest(folder / "chunks.json")
            or any(config["rankings"][m] != digest(folder / m / "rankings.json") for m in methods)):
        raise ValueError("Generation inputs changed")
    outputs = {m: read(path / f"{m}.json") for m in methods if (path / f"{m}.json").exists()}
    if any(not rows.keys() <= questions.keys() for rows in outputs.values()):
        raise ValueError("Unexpected answer IDs")
    for rubric in sorted(path.glob("*/rubric.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            spec = read(rubric)
            if spec["generation"] != digest(path / "manifest.json") or any(
                    spec["inputs"][m] != digest(path / f"{m}.json") for m in methods):
                continue
            scores = {m: read(rubric.parent / f"{m}.json") for m in methods
                      if (rubric.parent / f"{m}.json").exists()}
            if all(rows.keys() <= outputs[m].keys() for m, rows in scores.items()):
                return outputs, scores, spec["rubric"]
        except INVALID:
            continue
    return outputs, {}, None
