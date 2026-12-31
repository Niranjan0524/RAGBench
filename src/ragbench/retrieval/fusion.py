"""Rank-only fusion of the two independent candidate lists."""

from .lexical import Hit

RRF_K = 60


def fuse(lexical: list[Hit], dense: list[Hit], limit: int = 20) -> list[Hit]:
    """Each ranker contributes once per candidate, starting at rank one."""
    if limit <= 0:
        return []
    scores = {}
    for hits in (lexical, dense):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            if hit.chunk_id in seen:
                raise ValueError("Duplicate candidate in a ranking")
            seen.add(hit.chunk_id)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (RRF_K + rank)
    return [Hit(key, scores[key]) for key in sorted(scores, key=lambda k: (-scores[k], k))[:limit]]
