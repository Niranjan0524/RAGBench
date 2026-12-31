"""Replay frozen regression rankings, then gate paired retrieval changes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from . import evaluate
from .chunking import Chunk, SourceRange
from .gold import load_labels

METRICS = ("Recall@5", "MRR@5", "Complete@5")


def compare(before, after, categories, sources):
    if not before or before.keys() != after.keys() or before.keys() != categories.keys():
        raise ValueError("Incomplete comparison")
    for row in [*before.values(), *after.values()]:
        for key in METRICS:
            value = row["metrics"][key]
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError("Invalid metric")
    changes = evaluate.compare(before, after)
    lines, failed = [], False
    for key in METRICS:
        values = [item[key] for item in changes.values()]
        delta = mean(values)
        wins = sum(d > 0 for d in values)
        losses = sum(d < 0 for d in values)
        lines.append(f"{key} {delta:+.6f} (wins {wins}, ties {len(values)-wins-losses}, losses {losses})")
        if key != "Complete@5" and delta < -0.05 - 1e-12:
            failed = True
    for k, row in changes.items():
        if categories[k] == "cross_document" and row["Complete@5"] < 0:
            failed = True
            lines.append(f"{k} lost complete cross-document coverage")
        for i, (fact, rank) in enumerate(before[k]["first_ranks"].items(), 1):
            current = after[k]["first_ranks"][fact]
            if rank and rank <= 5 and (current is None or current > 5):
                lines.append(f"{k} lost fact {i} at 5")
    for group in sorted(set(categories.values()) | set().union(*sources.values())):
        ids = [k for k in changes if categories[k] == group or group in sources[k]]
        lines.append(f"{group} n={len(ids)} " + " ".join(
            f"{m} {mean(changes[k][m] for k in ids):+.4f}" for m in METRICS))
    return int(failed), "\n\n".join(["FAIL" if failed else "PASS", *lines])


def replay(folder, data, corpus, questions, evidence):
    meta = json.loads((folder / "manifest.json").read_bytes())
    if (meta["corpus"] != corpus.model_dump() or meta["split"] != "regression"
            or meta["scoring_version"] != evaluate.SCORING_VERSION
            or meta["budget"] != evaluate.BUDGET or meta["cutoffs"] != list(evaluate.CUTOFFS)
            or meta["limit"] != 20):
        raise ValueError("Incompatible split or scoring")
    for name in ("manifest.json", "gold/v1/corpus.json", "gold/v1/splits.json",
                 "gold/v1/questions.jsonl", "gold/v1/evidence.jsonl"):
        if meta["inputs_sha256"][name] != hashlib.sha256((data / name).read_bytes()).hexdigest():
            raise ValueError("Incompatible inputs")

    def rows(name):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["artifacts_sha256"][name]:
            raise ValueError("Artifact changed")
        return [json.loads(line) for line in raw.splitlines()]

    chunks = {}
    for c in rows("chunks.jsonl"):
        spans = tuple(SourceRange(**r) for r in c["ranges"])
        if (c["id"] in chunks or not spans or not 0 < c["tokens"] <= 180
                or any(not 0 <= r.start < r.end for r in spans)):
            raise ValueError("Invalid chunk")
        chunks[c["id"]] = Chunk(c["id"], "", c["tokens"], spans)
    grades = {}
    for row in rows("results.jsonl"):
        k = row["id"]
        hits = row["ranking"]
        if (k in grades or len(hits) > 20 or len({h["chunk_id"] for h in hits}) != len(hits)
                or any(not math.isfinite(h["score"]) for h in hits)):
            raise ValueError("Duplicate question or invalid ranking")
        g = evaluate.grade(questions[k], [chunks[h["chunk_id"]] for h in hits], evidence)
        if (row["metrics"] != (g["metrics"] if g else None)
                or row["first_ranks"] != (list(g["first_ranks"].values()) if g else [])):
            raise ValueError("Grade does not replay")
        grades[k] = g
    if grades.keys() != questions.keys():
        raise ValueError("Missing questions")
    return chunks, {k: v for k, v in grades.items() if v}


def check(base, candidate, data=Path("data")):
    corpus, labels, evidence = load_labels(data, expanded=True)
    questions = {q.id: q for q in labels if q.split == "regression"}
    a, before = replay(base, data, corpus, questions, evidence)
    b, after = replay(candidate, data, corpus, questions, evidence)
    if a != b:
        raise ValueError("Unresolved or changed chunk ranges")
    categories = {k: questions[k].category for k in before}
    sources = {k: {evidence[p].document_id for g in questions[k].evidence_groups for p in g.any_of}
               for k in before}
    return compare(before, after, categories, sources)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--base", type=Path, default=Path("baselines/bm25-v1"))
    args = parser.parse_args(argv)
    try:
        code, report = check(args.base, args.candidate)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError):
        code, report = 2, "INVALID — verify inputs, IDs, ranges and scoring versions"
    print(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
