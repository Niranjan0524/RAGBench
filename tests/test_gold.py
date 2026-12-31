import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragbench.evaluate import SCORING_VERSION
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


def test_public_v1_without_sources_or_holdout():
    data = Path(__file__).parents[1] / "data"
    corpus, questions, passages = load_labels(data, expanded=True)
    assert corpus.version == "v1"
    assert Counter(q.split for q in questions) == {"dev": 20, "regression": 20}
    assert Counter(q.split for q in questions if not q.answerable) == {"dev": 4, "regression": 4}
    assert sum(q.category == "cross_document" for q in questions) == 4
    pilot = {q.id for q in load_labels(data)[1]}
    assert pilot <= {q.id for q in questions if q.split == "dev"}
    assert len(passages) == 58
    snapshot = json.loads((data / "gold/v1/splits.json").read_bytes())
    assert len(snapshot["splits"]["holdout"]) == 10


@pytest.fixture
def frozen(sample):
    data, question, _ = sample
    gold = data / "gold"
    folder = gold / "v1"
    private = folder / "holdout"
    private.mkdir(parents=True)
    for name in ("corpus.json", "questions.jsonl", "evidence.jsonl"):
        (folder / name).write_bytes((gold / name).read_bytes())
    processed = data / "processed/expanded"
    processed.mkdir()
    (processed / "blocks.jsonl").write_bytes((data / "processed/blocks.jsonl").read_bytes())
    hidden = question | {
        "id": "two", "split": "holdout", "family_id": "fuel", "question": "Fuel cost?",
        "category": "unanswerable", "answerable": False, "expected_answer": None,
        "evidence_groups": [],
    }
    write_jsonl(private / "questions.jsonl", hidden)
    write_jsonl(private / "evidence.jsonl")
    files = [data / "manifest.json", folder / "corpus.json", *folder.rglob("*.jsonl")]
    snapshot = {
        "scoring_version": SCORING_VERSION,
        "splits": {"dev": ["one"], "regression": [], "holdout": ["two"]},
        "sha256": {f.relative_to(data).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in files},
    }
    write_jsonl(folder / "splits.json", snapshot)
    return data, snapshot, hidden


def test_holdout_requires_explicit_audit(frozen):
    data, _, _ = frozen
    with pytest.raises(ValueError, match="expanded"):
        load_labels(data, include_holdout=True)
    _, questions, _, _ = validate_gold(data, expanded=True, include_holdout=True)
    assert [q.id for q in questions] == ["one", "two"]
    (data / "gold/v1/holdout/questions.jsonl").write_bytes(b"changed")
    assert len(validate_gold(data, expanded=True)[1]) == 1
    with pytest.raises(ValueError, match="Frozen input changed"):
        load_labels(data, expanded=True, include_holdout=True)


@pytest.mark.parametrize(("change", "error"), [
    ({"family_id": "district"}, "crosses splits"),
    ({"question": "WHICH   district?"}, "duplicate question text"),
    ({"split": "dev"}, "wrong holdout partition"),
])
def test_private_partition_isolation(frozen, change, error):
    data, snapshot, hidden = frozen
    name = "gold/v1/holdout/questions.jsonl"
    write_jsonl(data / name, hidden | change)
    snapshot["sha256"][name] = hashlib.sha256((data / name).read_bytes()).hexdigest()
    write_jsonl(data / "gold/v1/splits.json", snapshot)
    with pytest.raises(ValueError, match=error):
        load_labels(data, expanded=True, include_holdout=True)


@pytest.mark.parametrize("name", ["manifest.json", "gold/v1/corpus.json",
                                  "gold/v1/questions.jsonl", "gold/v1/evidence.jsonl"])
def test_changed_frozen_inputs(frozen, name):
    data, _, _ = frozen
    (data / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen input changed"):
        load_labels(data, expanded=True)


def test_scoring_and_split_manifest(frozen):
    data, snapshot, _ = frozen
    path = data / "gold/v1/splits.json"
    write_jsonl(path, snapshot | {"scoring_version": "unknown"})
    with pytest.raises(ValueError, match="Scoring version"):
        load_labels(data, expanded=True)
    snapshot["splits"]["dev"] = ["wrong"]
    write_jsonl(path, snapshot)
    with pytest.raises(ValueError, match="frozen dev split"):
        load_labels(data, expanded=True)
    snapshot["splits"]["dev"] = ["two"]
    write_jsonl(path, snapshot)
    with pytest.raises(ValueError, match="duplicate question ID"):
        load_labels(data, expanded=True)
