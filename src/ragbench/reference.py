"""Verify duplicate BM25 runs and export a text-free regression reference."""

import hashlib
import json
from pathlib import Path

from .evaluate import averages
from .schemas import Question


def _write_rows(path: Path, rows) -> str:
    payload = b"".join(
        (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
        for row in rows
    )
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def verify_and_export(output: Path, questions: list[Question]) -> dict:
    """Compare full local files before selecting the fields eligible for publication."""
    runs = {}
    for name in ("chunks", "rankings", "grades"):
        filename = f"{name}.json"
        payload = (output / "first" / filename).read_bytes()
        if payload != (output / "repeat" / filename).read_bytes():
            raise ValueError(f"BM25 repeat differs in {filename}")
        runs[name] = json.loads(payload)

    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)) or any(q.split != "regression" for q in questions):
        raise ValueError("Expected unique regression questions")
    grades, rankings = runs["grades"], runs["rankings"]
    if list(grades) != ids or list(rankings) != ids:
        raise ValueError("Incomplete or unexpected regression results")
    for q in questions:
        if (grades[q.id] is not None) != q.answerable:
            raise ValueError(f"{q.id}: inconsistent answerability")

    multi = {q.id: grades[q.id] for q in questions if len(q.evidence_groups) > 1}
    stats = {
        "identical_runs": 2,
        "answerable": sum(q.answerable for q in questions),
        "unanswerable": sum(not q.answerable for q in questions),
        "means": averages(grades),
        "multi_fact": {"count": len(multi), "means": averages(multi) if multi else None},
    }
    # Fact descriptions can contain the answer. Keep ranks in evidence-group order.
    chunks = (
        {"id": c["id"], "tokens": c["tokens"], "ranges": c["ranges"]}
        for c in runs["chunks"]
    )
    results = (
        {
            "id": q.id,
            "ranking": [{"chunk_id": h["chunk_id"], "score": h["score"]} for h in rankings[q.id]],
            "first_ranks": [grades[q.id]["first_ranks"][g.fact] for g in q.evidence_groups],
            "metrics": grades[q.id]["metrics"] if q.answerable else None,
        }
        for q in questions
    )
    folder = output / "verified"
    folder.mkdir()
    stats["artifacts_sha256"] = {
        "chunks.jsonl": _write_rows(folder / "chunks.jsonl", chunks),
        "results.jsonl": _write_rows(folder / "results.jsonl", results),
    }
    return stats
