"""Evidence coverage is measured against block offsets, independently of chunk IDs."""

from statistics import mean

from .chunking import Chunk
from .schemas import Passage, Question

SCORING_VERSION = "evidence-v1"
CUTOFFS = (1, 3, 5)
BUDGET = 900


def covers(chunk: Chunk, passage: Passage) -> bool:
    return any(
        span.block_id == passage.block_id
        and span.start <= passage.start and span.end >= passage.end
        for span in chunk.ranges
    )


def grade(q: Question, ranked: list[Chunk], passages: dict[str, Passage]) -> dict | None:
    if not q.answerable:
        return None
    # Count each fact once, even if several alternatives or overlapping windows hit.
    first_ranks, matches = {}, {}
    for group in q.evidence_groups:
        first_ranks[group.fact] = None
        for rank, chunk in enumerate(ranked, 1):
            keys = [key for key in group.any_of if covers(chunk, passages[key])]
            if keys:
                first_ranks[group.fact] = rank
                matches[group.fact] = {"chunk_id": chunk.id, "passage_ids": keys}
                break

    ranks = [r for r in first_ranks.values() if r is not None]
    total = len(first_ranks)
    metrics = {}
    for k in CUTOFFS:
        found = sum(rank <= k for rank in ranks)
        metrics[f"Recall@{k}"] = found / total
        metrics[f"Hit@{k}"] = int(found > 0)
        metrics[f"Complete@{k}"] = int(found == total)
    first = min(ranks, default=None)
    metrics["MRR@5"] = 1 / first if first and first <= 5 else 0
    metrics["Recall@20"] = sum(r <= 20 for r in ranks) / total

    used = count = 0
    for chunk in ranked:
        if used + chunk.tokens > BUDGET:
            break
        used += chunk.tokens
        count += 1
    metrics[f"Recall@{BUDGET}tokens"] = sum(r <= count for r in ranks) / total
    return {"first_ranks": first_ranks, "matches": matches, "budget_tokens": used, "metrics": metrics}


def averages(grades: dict) -> dict:
    eligible = [g["metrics"] for g in grades.values() if g is not None]
    if not eligible:
        raise ValueError("No answerable questions to score")
    return {key: mean(row[key] for row in eligible) for key in eligible[0]}


def compare(reference: dict, candidate: dict) -> dict:
    if reference.keys() != candidate.keys():
        raise ValueError("Cannot compare different question sets")
    deltas = {}
    for qid, before in reference.items():
        after = candidate[qid]
        if (before is None) != (after is None):
            raise ValueError(f"{qid}: inconsistent answerability")
        if before is not None:
            deltas[qid] = {
                key: after["metrics"][key] - value
                for key, value in before["metrics"].items()
            }
    return deltas
