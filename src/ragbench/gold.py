"""Validate the golden dataset against frozen source blocks, offline."""

import hashlib
import json
from pathlib import Path

from .schemas import Corpus, Passage, Question
from .verify_sources import load_documents


def load_labels(data: Path) -> tuple[Corpus, list[Question], dict[str, Passage]]:
    """Check all references that can be checked without the local document text."""
    gold = data / "gold"
    corpus = Corpus.model_validate_json((gold / "corpus.json").read_bytes())
    documents = {doc["id"] for doc in load_documents(data / "manifest.json")}
    passages = {}
    for line in (gold / "evidence.jsonl").read_bytes().splitlines():
        passage = Passage.model_validate_json(line)
        if passage.id in passages:
            raise ValueError(f"Duplicate passage ID: {passage.id}")
        if passage.document_id not in documents:
            raise ValueError(f"{passage.id}: unknown document {passage.document_id}")
        passages[passage.id] = passage

    questions = []
    ids = set()
    families = {}
    for line in (gold / "questions.jsonl").read_bytes().splitlines():
        q = Question.model_validate_json(line)
        if q.id in ids:
            raise ValueError(f"Duplicate question ID: {q.id}")
        ids.add(q.id)
        if q.review.status != "verified" or q.corpus_version != corpus.version:
            raise ValueError(f"{q.id}: unverified question or wrong corpus version")
        if families.setdefault(q.family_id, q.split) != q.split:
            raise ValueError(f"{q.id}: family {q.family_id} crosses splits")
        sources = set()
        for group in q.evidence_groups:
            for key in group.any_of:
                if key not in passages:
                    raise ValueError(f"{q.id}: unknown evidence {key}")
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


def validate_gold(data: Path) -> tuple[Corpus, list[Question], dict[str, Passage], dict[str, dict]]:
    corpus, questions, passages = load_labels(data)
    payload = (data / "processed" / "blocks.jsonl").read_bytes()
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
    validate_gold(Path("data"))
