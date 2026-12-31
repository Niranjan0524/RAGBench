"""Synthetic checks need neither the private snapshots nor a tokenizer download."""

import hashlib
import json
import shutil

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from ragbench.chunking import Chunk, SourceRange, fixed_windows, load_tokenizer
from ragbench import cli, reference
from ragbench.cli import pilot
from ragbench.ingest import ingest
from ragbench.retrieval.lexical import BM25, terms
from ragbench.schemas import Corpus, Passage, Question


@pytest.fixture
def tokenizer():
    model = models.WordPiece({"[UNK]": 0, "blue": 1, "red": 2}, unk_token="[UNK]")
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tokenizer


def block(key, text, doc="doc", page=1):
    return {"document_id": doc, "block_id": key, "locator": {"page": page}, "text": text}


def test_chunk_ranges_preserve_repeated_text_and_unicode(tokenizer):
    blocks = [block("a", "red café red"), block("b", "blue red blue")]
    chunks = fixed_windows(blocks, tokenizer, size=4, overlap=2)
    assert [c.text for c in chunks] == ["red café red\nblue", "red\nblue red blue"]
    assert chunks[1].ranges == (SourceRange("a", 9, 12), SourceRange("b", 0, 13))
    assert fixed_windows(blocks, tokenizer, 4, 2) == chunks


@pytest.mark.parametrize(("size", "lengths"), [(180, [180, 180, 31]), (120, [120, 120, 120, 61])])
def test_short_final_window_and_overlap(tokenizer, size, lengths):
    blocks = [block("a", "blue " * 330 + "red")]
    chunks = fixed_windows(blocks, tokenizer, size, 30)
    assert [c.tokens for c in chunks] == lengths
    assert chunks[-1].text.endswith("red")
    assert chunks[0].ranges[0].end - chunks[1].ranges[0].start == len("blue " * 30) - 1


def test_page_and_document_boundaries(tokenizer):
    blocks = [block("a", "red"), block("b", "red", page=2), block("c", "red", "other", 2)]
    chunks = fixed_windows(blocks, tokenizer, 120, 30)
    assert len({c.id for c in chunks}) == 3
    assert [c.ranges[0].block_id for c in chunks] == ["a", "b", "c"]


def test_standalone_wordpiece_recount_preserves_tail():
    vocab = {"[UNK]": 0, "a": 1, "##bc": 2, "b": 3, "##c": 4, "x": 5}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    chunks = fixed_windows([block("a", "x abc x x x")], tokenizer, 3, 1)
    assert [c.text for c in chunks] == ["x abc", "bc x", "x x x"]
    assert all(c.tokens == len(tokenizer.encode(c.text).ids) <= 3 for c in chunks)


def test_table_rows_are_never_fragmented_or_duplicated(tokenizer):
    blocks = [block(str(i), "red blue") for i in range(5)]
    for i, b in enumerate(blocks, 1):
        b["locator"]["page_block"] = i
    for row in blocks[1:4]:
        row["locator"]["table"] = 1
    chunks = fixed_windows(blocks, tokenizer, 4, 1)
    assert len({c.id for c in chunks}) == 4
    assert [c.tokens for c in chunks] == [2, 4, 2, 2]
    assert [r.block_id for c in chunks for r in c.ranges] == ["0", "1", "2", "3", "4"]
    with pytest.raises(ValueError, match="row exceeds"):
        fixed_windows(blocks, tokenizer, 1, 0)


@pytest.mark.parametrize(("size", "overlap"), [(2, 2), (120, -1), (257, 30)])
def test_invalid_windows(tokenizer, size, overlap):
    with pytest.raises(ValueError):
        fixed_windows([], tokenizer, size, overlap)


def test_corrupt_tokenizer_is_rejected_offline(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_tokenizer(path)


def test_bm25_preserves_financial_terms_and_breaks_ties_before_cutoff():
    assert terms("In Q4 FY26, GOV was -1.1%") == ["q4", "fy26", "gov", "-1.1%"]
    index = BM25([Chunk(key, "blue harbor", 2, ()) for key in ("c", "a", "b")])
    assert [hit.chunk_id for hit in index.search("Harbor", 2)] == ["a", "b"]
    assert index.search("unknown") == index.search("the") == index.search("") == []


def test_bm25_ranks_specific_matches_and_returns_only_positive_scores():
    chunks = [Chunk(key, text, 2, ()) for key, text in [
        ("a", "north depot"), ("b", "south depot"), ("c", "blue harbor")
    ]]
    hits = BM25(chunks).search("south depot")
    assert [h.chunk_id for h in hits] == ["b", "a"]
    assert hits[0].score > hits[1].score > 0


def test_pilot_from_html_to_report_keeps_answers_out_of_retrieval(tmp_path, tokenizer):
    raw, gold = tmp_path / "raw", tmp_path / "gold"
    raw.mkdir()
    gold.mkdir()
    html = b"<article><p>Red depot</p></article>"
    (raw / "guide.html").write_bytes(html)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": [{
        "id": "guide", "filename": "guide.html", "format": "html",
        "selector": "article", "sha256": hashlib.sha256(html).hexdigest(),
    }]}), encoding="utf-8")
    blocks = ingest(manifest)
    (gold / "corpus.json").write_text(json.dumps({
        "version": "tiny", "blocks_sha256": hashlib.sha256(blocks.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    (gold / "evidence.jsonl").write_text(json.dumps({
        "id": "color", "document_id": "guide", "block_id": "guide:e1",
        "start": 0, "end": 3, "span_sha256": hashlib.sha256(b"Red").hexdigest(),
    }), encoding="utf-8")
    question = {
        "id": "q", "question": "What color is the depot?", "corpus_version": "tiny",
        "family_id": "colors", "split": "dev", "category": "factual", "tags": [],
        "answerable": True, "evidence_groups": [{"fact": "color", "any_of": ["color"]}],
        "review": {"status": "verified", "reviewer": "fixture", "date": "2026-01-01",
                   "notes": "Test only"},
    }
    for answer in ["red", "blue"]:
        question["expected_answer"] = {"text": answer}
        (gold / "questions.jsonl").write_text(json.dumps(question), encoding="utf-8")
        pilot(tmp_path, tmp_path / answer, tokenizer)
    for size in ("120", "180"):
        original = tmp_path / "red" / size
        assert (original / "rankings.json").read_bytes() == (
            tmp_path / "blue" / size / "rankings.json"
        ).read_bytes()
        grades = json.loads((original / "grades.json").read_bytes())
        assert grades["q"]["matches"]["color"]["passage_ids"] == ["color"]
    assert "Recall@5" in (tmp_path / "red/comparison.md").read_text(encoding="utf-8")


@pytest.fixture
def regression_run(tmp_path, tokenizer, monkeypatch):
    # Use synthetic inputs so this test never needs private sources or a network.
    corpus = Corpus(version="sample", blocks_sha256="0" * 64)
    text = "Blue depot"
    blocks = {"b": block("b", text)}
    passage = Passage(id="p", document_id="doc", block_id="b", start=0, end=4,
                      span_sha256=hashlib.sha256(b"Blue").hexdigest())
    question = Question.model_validate_json(json.dumps({
        "id": "one", "corpus_version": "sample", "split": "regression", "family_id": "colors",
        "question": "Depot color?", "answerable": True, "category": "factual", "tags": [],
        "expected_answer": {"text": "Blue"},
        "evidence_groups": [{"fact": "Blue is the color", "any_of": ["p"]}],
        "review": {"status": "verified", "date": "2026-01-01", "reviewer": "fixture",
                   "notes": "Private annotation"},
    }))
    negative = question.model_copy(update={
        "id": "two", "question": "Depot age?", "family_id": "age", "category": "unanswerable",
        "answerable": False, "expected_answer": None, "evidence_groups": [],
    })
    dev = question.model_copy(update={"id": "dev", "split": "dev"})
    regression = [question, negative]

    def labels(data, *, expanded):
        assert expanded
        return corpus, [dev, *regression], {"p": passage}, blocks

    monkeypatch.setattr(cli, "validate_gold", labels)
    (tmp_path / "gold/v1").mkdir(parents=True)
    for name in ("manifest.json", "gold/v1/corpus.json", "gold/v1/splits.json",
                 "gold/v1/questions.jsonl", "gold/v1/evidence.jsonl"):
        (tmp_path / name).write_bytes(b"fixture")
    output = tmp_path / "run"
    cli.baseline(tmp_path, output, tokenizer)
    return output, regression


def test_baseline_exports_only_regression_ranges_and_scores(regression_run):
    output, questions = regression_run
    folder = output / "verified"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert manifest["split"] == "regression"
    assert manifest["sizes"] == [180]
    assert manifest["identical_runs"] == 2
    assert manifest["answerable"] == manifest["unanswerable"] == 1
    assert manifest["means"]["180"]["Recall@5"] == 1
    for name, digest in manifest["artifacts_sha256"].items():
        payload = (folder / name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == digest
        assert b"Blue" not in payload and b"Depot" not in payload and b"annotation" not in payload
    chunk = json.loads((folder / "chunks.jsonl").read_bytes())
    assert chunk["ranges"] == [{"block_id": "b", "start": 0, "end": 10}]
    rows = list(map(json.loads, (folder / "results.jsonl").read_bytes().splitlines()))
    assert [r["id"] for r in rows] == [q.id for q in questions]
    assert rows[0]["ranking"][0]["chunk_id"] == chunk["id"]
    assert rows[0]["first_ranks"] == [1]
    assert rows[1]["ranking"] and rows[1]["metrics"] is None


@pytest.mark.parametrize("name", ["chunks", "rankings", "grades"])
def test_repeat_drift_prevents_export(regression_run, tmp_path, name):
    output, questions = regression_run
    changed = tmp_path / "changed"
    for run in ("first", "repeat"):
        shutil.copytree(output / run, changed / run)
    path = changed / "repeat" / f"{name}.json"
    payload = path.read_bytes()
    if name == "rankings":
        # A change in a raw retrieval score can leave all aggregate grades unchanged.
        rankings = json.loads(payload)
        rankings["one"][0]["score"] += 0.1
        cli.write_json(path, rankings)
    else:
        path.write_bytes(b"{}")
    with pytest.raises(ValueError, match=f"repeat differs in {name}"):
        reference.verify_and_export(changed, questions)
    assert not (changed / "verified").exists()
