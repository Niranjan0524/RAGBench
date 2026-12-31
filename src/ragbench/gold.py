"""Validate the golden dataset against frozen source blocks, offline."""

import argparse
import hashlib
import json
from pathlib import Path

from .evaluate import SCORING_VERSION
from .schemas import Corpus, Passage, Question
from .verify_sources import load_documents


def _check_snapshot(data: Path, include_holdout: bool) -> dict[str, list[str]]:
    snapshot = json.loads((data / "gold/v1/splits.json").read_bytes())
    if snapshot["scoring_version"] != SCORING_VERSION:
        raise ValueError("Scoring version differs from the frozen benchmark")
    files = ["manifest.json", "gold/v1/corpus.json", "gold/v1/questions.jsonl",
             "gold/v1/evidence.jsonl"]
    if include_holdout:
        files.extend(["gold/v1/holdout/questions.jsonl", "gold/v1/holdout/evidence.jsonl"])
    for name in files:
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != snapshot["sha256"][name]:
            raise ValueError(f"Frozen input changed: {name}")
    splits = snapshot["splits"]
    ids = [key for keys in splits.values() for key in keys]
    if set(splits) != {"dev", "regression", "holdout"} or len(ids) != len(set(ids)):
        raise ValueError("Invalid split manifest or duplicate question ID")
    return splits


def _read_partition(
    folder: Path, corpus: Corpus, documents: set[str], *, private: bool
) -> tuple[list[Question], dict[str, Passage]]:
    passages = {}
    for line in (folder / "evidence.jsonl").read_bytes().splitlines():
        passage = Passage.model_validate_json(line)
        if passage.id in passages:
            raise ValueError(f"Duplicate passage ID: {passage.id}")
        if passage.document_id not in documents:
            raise ValueError(f"{passage.id}: unknown document {passage.document_id}")
        passages[passage.id] = passage

    questions = []
    used = set()
    for line in (folder / "questions.jsonl").read_bytes().splitlines():
        q = Question.model_validate_json(line)
        if (q.split == "holdout") != private:
            raise ValueError(f"{q.id}: wrong holdout partition")
        if q.review.status != "verified" or q.corpus_version != corpus.version:
            raise ValueError(f"{q.id}: unverified question or wrong corpus version")
        sources = set()
        for group in q.evidence_groups:
            for key in group.any_of:
                if key not in passages:
                    raise ValueError(f"{q.id}: unknown evidence {key}")
                used.add(key)
            if q.category == "cross_document":
                alternatives = {passages[key].document_id for key in group.any_of}
                if len(alternatives) != 1:
                    raise ValueError(f"{q.id}: each comparison fact must specify one source")
                sources.update(alternatives)
        if q.category == "cross_document" and len(sources) < 2:
            raise ValueError(f"{q.id}: comparison needs at least two documents")
        questions.append(q)
    if not questions:
        raise ValueError("Empty question set")
    if used != passages.keys():
        raise ValueError("Unreferenced evidence in registry")
    return questions, passages


def load_labels(
    data: Path, *, expanded: bool = False, include_holdout: bool = False
) -> tuple[Corpus, list[Question], dict[str, Passage]]:
    """Check labels without local source text. Private labels require explicit opt-in."""
    gold = data / "gold"
    if include_holdout and not expanded:
        raise ValueError("Holdout requires the expanded benchmark")
    if expanded:
        gold = gold / "v1"
        splits = _check_snapshot(data, include_holdout)
    documents = {doc["id"] for doc in load_documents(data / "manifest.json", expanded=expanded)}
    corpus = Corpus.model_validate_json((gold / "corpus.json").read_bytes())
    questions, passages = _read_partition(gold, corpus, documents, private=False)
    if include_holdout:
        extra, evidence = _read_partition(gold / "holdout", corpus, documents, private=True)
        if passages.keys() & evidence.keys():
            raise ValueError("Duplicate passage ID across partitions")
        questions.extend(extra)
        passages.update(evidence)

    ids = set()
    families = {}
    prompts = set()
    for q in questions:
        if q.id in ids:
            raise ValueError(f"Duplicate question ID: {q.id}")
        ids.add(q.id)
        if families.setdefault(q.family_id, q.split) != q.split:
            raise ValueError(f"{q.id}: family {q.family_id} crosses splits")
        prompt = " ".join(q.question.casefold().split())
        if prompt in prompts:
            raise ValueError(f"{q.id}: duplicate question text")
        prompts.add(prompt)
    if expanded:
        for split, expected in splits.items():
            if split == "holdout" and not include_holdout:
                continue
            if [q.id for q in questions if q.split == split] != expected:
                raise ValueError(f"Question IDs differ from the frozen {split} split")
    return corpus, questions, passages


def resolve_span(passage: Passage, blocks: dict[str, dict]) -> str:
    """Return the verified evidence text using Python character offsets."""
    block = blocks.get(passage.block_id)
    if block is None or block["document_id"] != passage.document_id:
        raise ValueError(f"{passage.id}: missing block or wrong document")
    text = block["text"]
    if passage.end > len(text):
        raise ValueError(f"{passage.id}: span exceeds block length")
    span = text[passage.start:passage.end]
    if not span.strip() or hashlib.sha256(span.encode()).hexdigest() != passage.span_sha256:
        raise ValueError(f"{passage.id}: evidence text mismatch")
    return span


def validate_gold(
    data: Path, *, expanded: bool = False, include_holdout: bool = False
) -> tuple[Corpus, list[Question], dict[str, Passage], dict[str, dict]]:
    corpus, questions, passages = load_labels(
        data, expanded=expanded, include_holdout=include_holdout
    )
    folder = data / "processed"
    if expanded:
        folder = folder / "expanded"
    payload = (folder / "blocks.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != corpus.blocks_sha256:
        raise ValueError("Corpus changed. Review evidence and negatives before relabeling.")
    blocks = {}
    for line in payload.splitlines():
        block = json.loads(line)
        if block["block_id"] in blocks:
            raise ValueError(f"Duplicate block: {block['block_id']}")
        blocks[block["block_id"]] = block
    for passage in passages.values():
        resolve_span(passage, blocks)
    positives = sum(q.answerable for q in questions)
    print(
        f"{corpus.version}: {positives} answerable, {len(questions) - positives} "
        f"unanswerable, {len(passages)} evidence spans verified"
    )
    return corpus, questions, passages, blocks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Check the public v1 labels")
    parser.add_argument("--include-holdout", action="store_true",
                        help="Also verify the private v1 files during a dataset audit")
    args = parser.parse_args()
    if args.include_holdout and not args.expanded:
        parser.error("--include-holdout requires --expanded")
    validate_gold(Path("data"), expanded=args.expanded, include_holdout=args.include_holdout)
