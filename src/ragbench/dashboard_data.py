"""Read-only views of v1 development results. No model or SDK imports."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from . import evaluate
from .chunking import Chunk, SourceRange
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
            or meta["corpus"] != read(data / "gold/v1/corpus.json")
            or meta["budget"] != 900 or meta["overlap"] != 30 or meta["limit"] != 20):
        raise ValueError("Incompatible development run")
    return meta


def chunk_map(path, expected, size):
    chunks = {}
    for row in read(path):
        spans = tuple(SourceRange(**r) for r in row["ranges"])
        if (row["id"] in chunks or not 0 < row["tokens"] <= size or not spans
                or any(not 0 <= r.start < r.end for r in spans)):
            raise ValueError("Invalid chunk map")
        chunks[row["id"]] = Chunk(row["id"], row["text"], row["tokens"], spans)
    if len(chunks) != expected:
        raise ValueError("Missing chunks")
    return chunks


def replay(path, questions, evidence, chunks, expected):
    rankings, saved = read(path / "rankings.json"), read(path / "grades.json")
    if rankings.keys() != questions.keys() or saved.keys() != questions.keys():
        raise ValueError("Unexpected question set")
    grades = {}
    for key, q in questions.items():
        hits = rankings[key]
        ids = [hit["chunk_id"] for hit in hits]
        if (len(ids) > 20 or len(set(ids)) != len(ids)
                or any(not math.isfinite(hit["score"]) for hit in hits)
                or hits != sorted(hits, key=lambda h: (-h["score"], h["chunk_id"]))):
            raise ValueError("Invalid ranking")
        grades[key] = evaluate.grade(q, [chunks[i] for i in ids], evidence)
        if grades[key] != saved[key]:
            raise ValueError(f"Evidence mismatch for {key}")
    if evaluate.averages(grades) != expected:
        raise ValueError("Reported means do not match the evidence")
    return grades


def timing(path, questions, expected, field):
    samples = read(path / "timings.json")
    if Counter((r["id"], r["pass"]) for r in samples) != Counter(
            (key, n) for key in questions for n in range(1, 6)):
        raise ValueError("Missing timing samples")
    values = [s[field] for s in samples]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid timing")
    if not (math.isclose(median(values), expected["p50"])
            and math.isclose(quantiles(values, n=100, method="inclusive")[94], expected["p95"])):
        raise ValueError("Timing summary does not match samples")
    return {k: float(expected[k]) for k in ("p50", "p95")}


def retrieval(folder, data, questions):
    """Project only ranks and times for the shareable report."""
    meta = verify(folder, data)
    if digest(folder / "chunks.json") != meta["chunks_sha256"]:
        raise ValueError("Chunk map changed")
    chunks = chunk_map(folder / "chunks.json", meta["chunk_counts"]["180"], 180)
    evidence = load_labels(data, expanded=True)[2]
    result = {}
    for method in METHODS:
        path = folder / method
        if method == "reranked" and not path.exists():
            continue
        stats = read(path / "stats.json")
        if method == "reranked":
            if stats["hybrid_sha256"] != digest(folder / "hybrid/rankings.json"):
                raise ValueError("Hybrid ranking changed")
            original = read(folder / "hybrid/rankings.json")
            reranked = read(path / "rankings.json")
            for key in questions:
                if {h["chunk_id"] for h in original[key]} != {h["chunk_id"] for h in reranked[key]}:
                    raise ValueError("Reranking changed the candidate pool")
            times = timing(path, questions, stats["rerank_ms"], "rerank_ms")
            expected = stats["means"]
        else:
            times = timing(path, questions, stats["warm_ms"]["total_ms"], "total_ms")
            expected = meta["means"][method]
        grades = replay(path, questions, evidence, chunks, expected)
        ranks = {}
        for key, q in questions.items():
            if q.answerable:
                values = [grades[key]["first_ranks"][g.fact] for g in q.evidence_groups]
                if any(v is not None and (type(v) is not int or not 1 <= v <= 20) for v in values):
                    raise ValueError("Invalid evidence rank")
                ranks[key] = values
        result[method] = {"ranks": ranks, "ms": times}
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


def published(path, data, questions):
    snapshot = read(path)
    if (snapshot["split_sha256"] != digest(data / "gold/v1/splits.json")
            or snapshot["methods"].keys() != METHODS.keys()):
        raise ValueError("Incompatible published results")
    ids = {k for k, q in questions.items() if q.answerable}
    for arm in snapshot["methods"].values():
        if arm["ranks"].keys() != ids:
            raise ValueError("Missing development questions")
        for key, ranks in arm["ranks"].items():
            if len(ranks) != len(questions[key].evidence_groups) or any(
                    r is not None and (type(r) is not int or not 1 <= r <= 20) for r in ranks):
                raise ValueError("Invalid published ranks")
        if not 0 <= arm["ms"]["p50"] <= arm["ms"]["p95"] < math.inf:
            raise ValueError("Invalid response times")
    for size in ("120", "180"):
        row = snapshot["windows"][size]
        if row["chunks"] <= 0 or any(not 0 <= v <= 1 for k, v in row.items() if k != "chunks"):
            raise ValueError("Invalid chunking scores")
    for k in (1, 3, 5, 20):
        for metric, score in aggregate(snapshot["methods"], ids, k)["bm25"].items():
            name = f"{metric}@{k}"
            window = snapshot["windows"]["180"]
            if name in window and score != window[name]:
                raise ValueError("BM25 reports disagree")
    return snapshot


def chunking(folder, data):
    meta = verify(folder, data)
    _, labels_v1, evidence = load_labels(data, expanded=True)
    questions = {q.id: q for q in labels_v1 if q.split == "dev"}
    rows = {}
    for size in ("120", "180"):
        path = folder / size
        chunks = chunk_map(path / "chunks.json", meta["chunk_counts"][size], int(size))
        grades = replay(path, questions, evidence, chunks, meta["means"][size])
        rows[size] = {"chunks": len(chunks), **evaluate.averages(grades)}
    return rows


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
    chunks = {row["id"]: row["text"] for row in read(folder / "chunks.json")}
    for method, rows in outputs.items():
        rankings = read(folder / method / "rankings.json")
        for key, row in rows.items():
            ids = row["ids"]
            context = "".join(f"[{n}] {chunks[c]}\n" for n, c in enumerate(ids, 1))
            if (len(ids) > 5 or ids != [h["chunk_id"] for h in rankings[key][:len(ids)]]
                    or context != row["context"]
                    or row["prompt"] != f"{context}\nQuestion: {questions[key].question}"
                    or ("output" in row) == ("error" in row)):
                raise ValueError("Answer does not match the question or ranking")
            if "output" in row:
                answer = row["output"]
                citations = answer["citations"]
                if (type(answer["abstain"]) is not bool
                        or bool(citations) == answer["abstain"]
                        or bool(answer["answer"].strip()) == answer["abstain"]
                        or len(set(citations)) != len(citations)
                        or any(type(i) is not int or not 1 <= i <= len(ids) for i in citations)):
                    raise ValueError("Invalid answer or citation")
    for rubric in sorted(path.glob("*/rubric.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            spec = read(rubric)
            if spec["generation"] != digest(path / "manifest.json") or any(
                    spec["inputs"][m] != digest(path / f"{m}.json") for m in methods):
                continue
            scores = {m: read(rubric.parent / f"{m}.json") for m in methods
                      if (rubric.parent / f"{m}.json").exists()}
            if not all(rows.keys() <= outputs[m].keys() for m, rows in scores.items()):
                continue
        except INVALID:
            continue
        for m, rows in scores.items():
            for key, grade in rows.items():
                scores_by_name = grade["metrics"]
                if (scores_by_name.keys() != {"correctness", "groundedness", "relevancy"}
                        or any(v is not None and (type(v) not in (int, float) or not 0 <= v <= 1)
                               for v in scores_by_name.values())
                        or grade["coverage"] != outputs[m][key]["coverage"]
                        or grade.get("abstain") != outputs[m][key].get("output", {}).get("abstain")):
                    raise ValueError("Invalid answer grade")
        return outputs, scores, spec["rubric"]
    return outputs, {}, None


def review_notes(q, row, grade):
    """Point out possible judge disagreements without rewriting saved scores."""
    output = row["output"]
    if not q.answerable or output["abstain"]:
        return []
    notes = []
    answer = output["answer"].strip()
    metrics = grade["metrics"]
    ref = q.expected_answer
    if metrics["correctness"] == 0:
        if grade.get("points", {}).get("contradiction"):
            notes.append("The judge reported a contradiction. Compare each required fact with the answer.")
        if hasattr(ref, "period") and ref.period.casefold() not in answer.casefold():
            notes.append("The numeric rule requires the period and unit in the answer itself.")
        elif hasattr(ref, "aliases"):
            words = set(re.findall(r"\w+", answer.casefold()))
            for alias in [ref.text, *ref.aliases]:
                if set(re.findall(r"\w+", alias.casefold())) <= words:
                    notes.append("A reference phrase appears in this zero-scored answer. Check the wording.")
                    break
    if metrics["groundedness"] == 0 and answer:
        passages = re.split(r"(?m)^\[\d+\] ", row["context"])[1:]
        matches = [str(i) for i, p in enumerate(passages, 1) if answer.casefold() in p.casefold()]
        if matches:
            notes.append(f"Zero support score, but the answer text appears in passage {', '.join(matches)}. "
                         "Check the surrounding context.")
    if grade.get("citation_issue"):
        notes.append("The judge flagged a possible citation mismatch.")
    return notes
