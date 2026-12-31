"""Run the two local BM25 development experiments and compare saved rankings."""

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import chunking, evaluate
from .gold import validate_gold
from .ingest import ingest
from .retrieval import lexical

SIZES = (180, 120)
OVERLAP = 30
LIMIT = 20


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_arm(folder, chunks, questions, passages):
    folder.mkdir()
    by_id = {chunk.id: chunk for chunk in chunks}
    index = lexical.BM25(chunks)
    rankings = {
        q.id: [asdict(hit) for hit in index.search(q.question, LIMIT)] for q in questions
    }
    write_json(folder / "chunks.json", [asdict(c) for c in chunks])
    write_json(folder / "rankings.json", rankings)
    grades = {}
    for q in questions:
        ranked = [by_id[hit["chunk_id"]] for hit in rankings[q.id]]
        grades[q.id] = evaluate.grade(q, ranked, passages)
    write_json(folder / "grades.json", grades)
    return grades


def report(questions, counts, reference, candidate, deltas):
    negatives = [q.id for q in questions if not q.answerable]
    multi = [q.id for q in questions if len(q.evidence_groups) > 1]
    before, after = evaluate.averages(reference), evaluate.averages(candidate)
    lines = [
        "# BM25 development comparison", "",
        f"Scored {len(deltas)} answerable development questions. Both runs use 30 tokens of overlap. "
        "Change is the 120-token score minus the 180-token score.", "",
        f"Unanswerable questions ({', '.join(negatives) or 'none'}) are listed only in the rankings. "
        "This measures retrieval, with no generation or abstention decision.", "",
        f"| Metric | 180 tokens ({counts[180]} chunks) | 120 tokens ({counts[120]} chunks) | Change |",
        "|---|---:|---:|---:|",
    ]
    for key, value in before.items():
        lines.append(f"| {key} | {value:.4f} | {after[key]:.4f} | {after[key]-value:+.4f} |")
    if multi:
        rates = [
            evaluate.averages({key: arm[key] for key in multi})["Complete@5"]
            for arm in (reference, candidate)
        ]
        lines.extend(["", f"Multi-fact Complete@5 ({len(multi)} questions) went from "
                      f"{rates[0]:.1%} to {rates[1]:.1%}."])
    lines.extend(["", "## First matching rank for each required fact", "",
                  "Lower ranks are better. A dash means no complete match in the returned candidates. "
                  "Each grades.json records the matching passage and chunk IDs.", "",
                  "| Question | Fact | 180 tokens | 120 tokens |", "|---|---|---:|---:|"])
    for qid in deltas:
        for fact, rank in reference[qid]["first_ranks"].items():
            other = candidate[qid]["first_ranks"][fact]
            lines.append(f"| {qid} | {fact} | {rank or '-'} | {other or '-'} |")
    return "\n".join(lines) + "\n"


def pilot(data: Path, output: Path, tokenizer):
    corpus, labels, passages, blocks = validate_gold(data)
    questions = [q for q in labels if q.split == "dev"]
    if not any(q.answerable for q in questions):
        raise ValueError("No answerable development questions")
    output.mkdir(parents=True, exist_ok=False)
    counts, grades = {}, {}
    for size in SIZES:
        chunks = chunking.fixed_windows(blocks.values(), tokenizer, size, OVERLAP)
        counts[size] = len(chunks)
        grades[size] = run_arm(output / str(size), chunks, questions, passages)

    deltas = evaluate.compare(grades[180], grades[120])
    write_json(output / "deltas.json", deltas)
    inputs = ["manifest.json", "gold/questions.jsonl", "gold/evidence.jsonl"]
    write_json(output / "manifest.json", {
        "git_commit": git_revision(), "python": platform.python_version(),
        "platform": platform.platform(), "device": "cpu",
        "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "corpus": corpus.model_dump(), "split": "dev",
        "inputs_sha256": {f: hashlib.sha256((data / f).read_bytes()).hexdigest() for f in inputs},
        "tokenizer": chunking.MODEL, "revision": chunking.REVISION,
        "tokenizer_sha256": chunking.TOKENIZER_SHA256,
        "sizes": SIZES, "overlap": OVERLAP, "chunk_counts": counts,
        "bm25s": version("bm25s"), "bm25": lexical.SETTINGS,
        "term_pattern": lexical.TERMS.pattern, "stopwords": sorted(lexical.STOPWORDS),
        "limit": LIMIT, "cutoffs": evaluate.CUTOFFS, "budget": evaluate.BUDGET,
        "means": {size: evaluate.averages(arm) for size, arm in grades.items()},
    })
    summary = report(questions, counts, grades[180], grades[120], deltas)
    (output / "comparison.md").write_text(summary, encoding="utf-8")
    print(summary, f"Saved to {output}", sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "pilot"])
    args = parser.parse_args()
    if args.command == "prepare":
        chunking.load_tokenizer(download=True)
        print(f"Verified {chunking.TOKENIZER_PATH}")
        return
    tokenizer = chunking.load_tokenizer()
    ingest(Path("data/manifest.json"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    pilot(Path("data"), Path("runs") / f"pilot-{stamp}", tokenizer)


if __name__ == "__main__":
    main()
