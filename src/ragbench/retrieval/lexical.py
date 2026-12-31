"""BM25 over the original text of each window."""

import re
from dataclasses import dataclass

import bm25s

from ..chunking import Chunk

SETTINGS = {"method": "lucene", "k1": 1.5, "b": 0.75, "backend": "numpy"}
TERMS = re.compile(r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)|\w+")
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it of on or "
    "that the this to was were what when where which who why with".split()
)


def terms(text: str) -> list[str]:
    return [word for word in TERMS.findall(text.casefold()) if word not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float


class BM25:
    def __init__(self, chunks: list[Chunk]):
        self.ids = [chunk.id for chunk in chunks]
        if len(set(self.ids)) != len(chunks):
            raise ValueError("Duplicate chunk IDs")
        tokens = [terms(chunk.text) for chunk in chunks]
        if not any(tokens):
            raise ValueError("No searchable tokens")
        self.index = bm25s.BM25(**SETTINGS)
        self.index.index(tokens, show_progress=False)

    def search(self, question: str, limit: int = 20) -> list[Hit]:
        return self.search_terms(terms(question), limit)

    def search_terms(self, query: list[str], limit: int = 20) -> list[Hit]:
        if not query or limit <= 0:
            return []
        scores = self.index.get_scores(query)
        hits = [Hit(key, float(score)) for key, score in zip(self.ids, scores) if score > 0]
        # Resolve ties before cutting off, including ties at the final rank.
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))[:limit]
