"""Prepare the corpus, compare pilot runs and reproduce the BM25 reference."""

import argparse
import hashlib
import json
import platform
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from . import chunking, evaluate, reference
from .gold import load_labels, validate_gold
from .ingest import ingest
from .retrieval import lexical

SIZES = (180, 120)
OVERLAP = 30
LIMIT = 20


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_manifest(data, corpus, split, inputs, counts, means):
    return {
        "git_commit": git_revision(), "python": platform.python_version(),
        "platform": platform.platform(), "device": "cpu",
        "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "corpus": corpus.model_dump(), "split": split,
        "scoring_version": evaluate.SCORING_VERSION,
        "inputs_sha256": {f: hashlib.sha256((data / f).read_bytes()).hexdigest() for f in inputs},
        "tokenizer": chunking.MODEL, "revision": chunking.REVISION,
        "tokenizer_sha256": chunking.TOKENIZER_SHA256,
        "sizes": list(counts), "overlap": OVERLAP, "chunk_counts": counts,
        "bm25s": version("bm25s"), "bm25": lexical.SETTINGS,
        "term_pattern": lexical.TERMS.pattern, "stopwords": sorted(lexical.STOPWORDS),
        "limit": LIMIT, "cutoffs": evaluate.CUTOFFS, "budget": evaluate.BUDGET,
        "means": means,
    }


def run_arm(folder, chunks, questions, passages, *, trace=False):
    folder.mkdir()
    by_id = {chunk.id: chunk for chunk in chunks}
    index = lexical.BM25(chunks)
    rankings, grades, timings = {}, {}, {}
    for q in questions:
        start = datetime.now(timezone.utc)
        before = perf_counter_ns()
        hits = index.search(q.question, LIMIT)
        searched = perf_counter_ns()
        grades[q.id] = evaluate.grade(q, [by_id[hit.chunk_id] for hit in hits], passages)
        graded = perf_counter_ns()
        rankings[q.id] = [asdict(hit) for hit in hits]
        if trace:
            timings[q.id] = {
                "start": start.isoformat(), "search_ms": (searched - before) / 1e6,
                "grading_ms": (graded - searched) / 1e6,
            }
    write_json(folder / "chunks.json", [asdict(c) for c in chunks])
    write_json(folder / "rankings.json", rankings)
    write_json(folder / "grades.json", grades)
    if trace:
        write_json(folder / "timings.json", timings)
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
    development(data, output, tokenizer, expanded=False)


def development(data: Path, output: Path, tokenizer, *, expanded=True):
    corpus, labels, passages, blocks = validate_gold(data, expanded=expanded)
    questions = [q for q in labels if q.split == "dev"]
    if not any(q.answerable for q in questions):
        raise ValueError("No answerable development questions")
    output.mkdir(parents=True, exist_ok=False)
    counts, grades = {}, {}
    for size in SIZES:
        chunks = chunking.fixed_windows(blocks.values(), tokenizer, size, OVERLAP)
        counts[size] = len(chunks)
        grades[size] = run_arm(output / str(size), chunks, questions, passages, trace=expanded)

    deltas = evaluate.compare(grades[180], grades[120])
    write_json(output / "deltas.json", deltas)
    gold = "gold/v1" if expanded else "gold"
    inputs = ["manifest.json", f"{gold}/questions.jsonl", f"{gold}/evidence.jsonl"]
    if expanded:
        inputs.extend(["gold/v1/corpus.json", "gold/v1/splits.json"])
    means = {size: evaluate.averages(arm) for size, arm in grades.items()}
    write_json(output / "manifest.json", run_manifest(data, corpus, "dev", inputs, counts, means))
    summary = report(questions, counts, grades[180], grades[120], deltas)
    (output / "comparison.md").write_text(summary, encoding="utf-8")
    print(summary, f"Saved to {output}", sep="\n")


def baseline(data: Path, output: Path, tokenizer):
    """Run the frozen regression split twice. Never overwrite an accepted reference."""
    corpus, labels, passages, blocks = validate_gold(data, expanded=True)
    questions = [q for q in labels if q.split == "regression"]
    if not any(q.answerable for q in questions):
        raise ValueError("No answerable regression questions")
    output.mkdir(parents=True, exist_ok=False)
    size = 180
    for name in ("first", "repeat"):
        chunks = chunking.fixed_windows(blocks.values(), tokenizer, size, OVERLAP)
        run_arm(output / name, chunks, questions, passages)

    inputs = ["manifest.json", "gold/v1/corpus.json", "gold/v1/splits.json",
              "gold/v1/questions.jsonl", "gold/v1/evidence.jsonl"]
    stats = reference.verify_and_export(output, questions)
    means = stats.pop("means")
    manifest = run_manifest(data, corpus, "regression", inputs, {size: len(chunks)}, {size: means})
    write_json(output / "verified/manifest.json", manifest | stats)
    print(f"Identical results for {len(questions)} regression queries across two runs.")
    print(json.dumps(means, indent=2), f"Saved to {output}", sep="\n")


def expand(data: Path, tokenizer):
    """Profile the candidate corpus without applying the pilot's old judgments."""
    path = ingest(data / "manifest.json", expanded=True)
    payload = path.read_bytes()
    blocks = [json.loads(line) for line in payload.splitlines()]
    docs = {}
    for block in blocks:
        stats = docs.setdefault(block["document_id"], Counter())
        stats["blocks"] += 1
        # Exclude standalone bullets and table delimiters from the word count.
        stats["words"] += sum(any(c.isalnum() for c in word) for word in block["text"].split())
        if block["kind"] == "table_row":
            stats["rows"] += 1
            stats["cells"] += len(block["cells"])

    _, labels, _ = load_labels(data)
    queries = [q for q in labels if q.split == "dev"]
    profile = {
        "blocks_sha256": hashlib.sha256(payload).hexdigest(),
        "documents": docs, "candidate_limit": LIMIT, "windows": {},
    }
    source_by_block = {block["block_id"]: block["document_id"] for block in blocks}
    for size in SIZES:
        chunks = chunking.fixed_windows(blocks, tokenizer, size, OVERLAP)
        index = lexical.BM25(chunks)
        # Profile with the original pilot questions only.
        counts = {q.id: len(index.search(q.question, len(chunks))) for q in queries}
        profile["windows"][size] = {
            "chunks": len(chunks),
            "positive_matches": counts,
            "queries_over_limit": sum(n > LIMIT for n in counts.values()),
        }
        for chunk in chunks:
            docs[source_by_block[chunk.ranges[0].block_id]][f"chunks_{size}"] += 1
    profile["totals"] = sum(docs.values(), Counter())
    write_json(path.parent / "profile.json", profile)
    print(json.dumps(profile, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "pilot", "expand", "baseline", "dev"])
    args = parser.parse_args()
    if args.command == "prepare":
        chunking.load_tokenizer(download=True)
        print(f"Verified {chunking.TOKENIZER_PATH}")
        return
    tokenizer = chunking.load_tokenizer()
    if args.command == "expand":
        expand(Path("data"), tokenizer)
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.command == "dev":
        ingest(Path("data/manifest.json"), expanded=True)
        development(Path("data"), Path("runs") / f"dev-{stamp}", tokenizer)
        return
    if args.command == "baseline":
        ingest(Path("data/manifest.json"), expanded=True)
        baseline(Path("data"), Path("runs") / f"baseline-{stamp}", tokenizer)
        return
    ingest(Path("data/manifest.json"))
    pilot(Path("data"), Path("runs") / f"pilot-{stamp}", tokenizer)


if __name__ == "__main__":
    main()
