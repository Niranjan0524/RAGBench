"""Replay the published v1 rankings offline using only source ranges and labels."""

import hashlib
import json
import math
from pathlib import Path

from ragbench import evaluate
from ragbench.chunking import Chunk, SourceRange
from ragbench.gold import load_labels


def test_bm25_reference_replays_without_private_text():
    root = Path(__file__).parents[1]
    data = root / "data"
    folder = root / "baselines/bm25-v1"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    corpus, labels, evidence = load_labels(data, expanded=True)
    questions = [q for q in labels if q.split == "regression"]
    assert manifest["corpus"] == corpus.model_dump()
    assert manifest["split"] == "regression"
    assert manifest["scoring_version"] == evaluate.SCORING_VERSION
    assert manifest["cutoffs"] == list(evaluate.CUTOFFS)
    assert manifest["budget"] == evaluate.BUDGET
    for name, digest in manifest["inputs_sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == digest

    def rows(name):
        payload = (folder / name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == manifest["artifacts_sha256"][name]
        return [json.loads(line) for line in payload.splitlines()]

    chunks = {}
    for c in rows("chunks.jsonl"):
        assert set(c) == {"id", "tokens", "ranges"}
        assert c["id"] not in chunks and 0 < c["tokens"] <= 180
        ranges = tuple(SourceRange(**r) for r in c["ranges"])
        chunks[c["id"]] = Chunk(c["id"], "", c["tokens"], ranges)
    assert len(chunks) == manifest["chunk_counts"]["180"]

    results = rows("results.jsonl")
    grades = {}
    for q, row in zip(questions, results, strict=True):
        assert set(row) == {"id", "ranking", "first_ranks", "metrics"}
        assert row["id"] == q.id
        hits = row["ranking"]
        assert len({h["chunk_id"] for h in hits}) == len(hits) <= manifest["limit"]
        assert all(math.isfinite(h["score"]) and h["score"] > 0 for h in hits)
        assert hits == sorted(hits, key=lambda h: (-h["score"], h["chunk_id"]))
        graded = evaluate.grade(q, [chunks[h["chunk_id"]] for h in hits], evidence)
        grades[q.id] = graded
        assert row["metrics"] == (graded["metrics"] if graded else None)
        assert row["first_ranks"] == (list(graded["first_ranks"].values()) if graded else [])

    assert manifest["answerable"] == sum(q.answerable for q in questions) == 16
    assert manifest["unanswerable"] == sum(not q.answerable for q in questions) == 4
    assert manifest["means"]["180"] == evaluate.averages(grades)
    multi = {q.id: grades[q.id] for q in questions if len(q.evidence_groups) > 1}
    assert manifest["multi_fact"] == {"count": len(multi), "means": evaluate.averages(multi)}
