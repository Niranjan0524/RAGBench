"""Public fixture gate. Run this file from the trusted checkout with each package."""

import json
import sys
from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup

from ragbench.chunking import Chunk
from ragbench.retrieval.lexical import BM25

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "express": ("express orders delivery window", ["guide2"]),
    "harbor": ("Harbor depot Q2 deliveries", ["table0"]),
    "both": ("Harbor depot east district Q2", ["table0", "guide0"]),
}


def retrieve():
    folder = ROOT / "tests/fixtures"
    guide = BeautifulSoup((folder / "dispatch.html").read_bytes(), "html.parser")
    passages = {f"guide{i}": p.get_text(strip=True) for i, p in enumerate(guide.select("article p"))}
    with pdfplumber.open(folder / "deliveries.pdf") as pdf:
        header, *rows = pdf.pages[0].extract_table()
        for i, row in enumerate(rows):
            passages[f"table{i}"] = " ".join(f"{k} {v}" for k, v in zip(header, row, strict=True))
    index = BM25([Chunk(k, text, len(text.split()), ()) for k, text in passages.items()])
    return {k: [h.chunk_id for h in index.search(query, 5)] for k, (query, _) in CASES.items()}


def grades(rows):
    if rows.keys() != CASES.keys():
        raise ValueError("Fixture ID mismatch")
    results = {}
    for k, hits in rows.items():
        if len(set(hits)) != len(hits) or len(hits) > 5:
            raise ValueError("Invalid ranking")
        ranks = {f: hits.index(f)+1 if f in hits else None for f in CASES[k][1]}
        found = [n for n in ranks.values() if n]
        results[k] = {"first_ranks": ranks, "metrics": {
            "MRR@5": 1/min(found) if found else 0, "Recall@5": len(found)/len(ranks),
            "Complete@5": int(len(found) == len(ranks))}}
    return results


if __name__ == "__main__":
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(json.dumps(retrieve()))
    else:
        from ragbench.regression import compare

        baseline, candidate = [grades(json.loads(Path(p).read_bytes())) for p in sys.argv[1:]]
        code, report = compare(baseline, candidate,
                               {k: "cross_document" if k == "both" else "factual" for k in CASES},
                               {k: {f[:-1] for f in facts} for k, (_, facts) in CASES.items()})
        print("### Public fixture only\n")
        print(report)
        sys.exit(code)
