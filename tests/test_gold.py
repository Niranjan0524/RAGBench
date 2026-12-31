import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragbench.gold import load_labels, validate_gold
from ragbench.schemas import Question


def test_pilot_labels_without_private_snapshots():
    _, questions, passages = load_labels(Path(__file__).parents[1] / "data")
    assert {q.split for q in questions} == {"dev"}
    assert sum(q.answerable for q in questions) == 8
    assert sum(not q.answerable for q in questions) == 2
    assert any(len(q.evidence_groups) > 1 for q in questions)
    groups = [g for q in questions for g in q.evidence_groups]
    assert any(len(g.any_of) > 1 for g in groups)
    assert {key for group in groups for key in group.any_of} == set(passages)


def write_jsonl(path, *rows):
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))


@pytest.fixture
def sample(tmp_path):
    gold = tmp_path / "gold"
    gold.mkdir()
    processed = tmp_path / "processed"
    processed.mkdir()
    write_jsonl(tmp_path / "manifest.json", {"documents": [{"id": "depot"}]})
    block = {"document_id": "depot", "block_id": "depot:e1", "text": "Café — East"}
    path = processed / "blocks.jsonl"
    write_jsonl(path, block)
    write_jsonl(gold / "corpus.json", {
        "version": "sample", "blocks_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    })
    passage = {
        "id": "east", "document_id": "depot", "block_id": "depot:e1",
        "start": 7, "end": 11, "span_sha256": hashlib.sha256(b"East").hexdigest(),
    }
    question = {
        "id": "one", "family_id": "district", "split": "dev", "corpus_version": "sample",
        "category": "factual", "tags": [], "question": "Which district?", "answerable": True,
        "expected_answer": {"text": "East"},
        "evidence_groups": [{"fact": "district", "any_of": ["east"]}],
        "review": {"status": "verified", "date": "2026-01-01", "reviewer": "fixture",
                   "notes": "Checked the district."},
    }
    write_jsonl(gold / "questions.jsonl", question)
    write_jsonl(gold / "evidence.jsonl", passage)
    return tmp_path, question, passage


def test_character_offsets_and_corpus_change(sample):
    data, _, _ = sample
    validate_gold(data)
    (data / "processed/blocks.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corpus changed"):
        validate_gold(data)


@pytest.mark.parametrize(("edit", "error"), [
    ({"document_id": "other"}, "unknown document"),
    ({"block_id": "missing"}, "missing block"),
    ({"start": -1}, "greater than or equal"),
    ({"start": 11}, "nonempty"),
    ({"end": 12}, "exceeds block"),
    ({"start": 6}, "text mismatch"),
])
def test_invalid_passage(sample, edit, error):
    data, _, passage = sample
    write_jsonl(data / "gold/evidence.jsonl", passage | edit)
    with pytest.raises(ValueError, match=error):
        validate_gold(data)


@pytest.mark.parametrize(("edit", "error"), [
    ({"evidence_groups": [{"fact": "area", "any_of": ["missing"]}]}, "unknown evidence"),
    ({"evidence_groups": []}, "require an answer"),
    ({"expected_answer": None}, "require an answer"),
    ({"category": "cross_document"}, "two documents"),
    ({"category": "numerical"}, "value, unit and period"),
    ({"category": "unanswerable", "answerable": False}, "Negatives require"),
    ({"corpus_version": "old"}, "wrong corpus version"),
])
def test_invalid_label(sample, edit, error):
    data, question, _ = sample
    write_jsonl(data / "gold/questions.jsonl", question | edit)
    with pytest.raises(ValueError, match=error):
        validate_gold(data)


def test_ids_and_family_isolation(sample):
    data, q, p = sample
    write_jsonl(data / "gold/evidence.jsonl", p, p)
    with pytest.raises(ValueError, match="Duplicate passage"):
        load_labels(data)
    write_jsonl(data / "gold/evidence.jsonl", p)
    write_jsonl(data / "gold/questions.jsonl", q, q)
    with pytest.raises(ValueError, match="Duplicate question"):
        load_labels(data)
    write_jsonl(data / "gold/questions.jsonl", q, q | {"id": "two", "split": "regression"})
    with pytest.raises(ValueError, match="crosses splits"):
        load_labels(data)


def test_missing_fields_and_drafts(sample):
    data, question, _ = sample
    with pytest.raises(ValidationError):
        Question.model_validate_json("{}")
    question["review"]["status"] = "draft"
    write_jsonl(data / "gold/questions.jsonl", question)
    with pytest.raises(ValueError, match="unverified"):
        validate_gold(data)
