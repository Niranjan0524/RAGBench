"""Small exact examples run without MiniLM, private documents or a network."""

import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ragbench import benchmark
from ragbench.chunking import Chunk
from ragbench.retrieval import dense, fusion, lexical


def test_exact_cosine_normalizes_and_breaks_ties_before_cutoff():
    # Cosines with east are 1, 3/5, 3/5, 0 and -1, regardless of magnitude.
    index = dense.DenseIndex(
        ["west", "z", "north", "east", "a"],
        np.array([[-1, 0], [3, 4], [0, 2], [2, 0], [6, 8]]),
    )
    assert index.vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(index.vectors, axis=1), 1)
    hits = index.search_vector(np.array([10, 0]))
    assert [h.chunk_id for h in hits] == ["east", "a", "z", "north", "west"]
    assert [h.score for h in hits] == pytest.approx([1, 0.6, 0.6, 0, -1])
    assert index.search_vector(np.array([1, 0]), 2) == hits[:2]
    assert index.search_vector(np.array([1, 0]), 0) == []


@pytest.mark.parametrize("bad", [[0, 0], [np.inf, 0], [np.nan, 1]])
def test_rejects_invalid_embeddings(bad):
    with pytest.raises(ValueError, match="nonzero"):
        dense.DenseIndex(["a"], np.array([bad]))
    index = dense.DenseIndex(["a"], np.array([[1, 0]]))
    with pytest.raises(ValueError, match="nonzero"):
        index.search_vector(np.array(bad))


def test_rejects_bad_ids_shapes_and_truncation():
    with pytest.raises(ValueError, match="unique"):
        dense.DenseIndex(["a", "a"], np.eye(2))
    with pytest.raises(ValueError, match="one vector"):
        dense.DenseIndex(["a"], np.eye(2))
    index = dense.DenseIndex(["a", "b"], np.eye(2))
    with pytest.raises(ValueError, match="dimension"):
        index.search_vector(np.ones(3))
    encoder = dense.MiniLM.__new__(dense.MiniLM)

    def tokenize(text, *, truncation, return_tensors):
        assert not truncation
        return {"input_ids": np.zeros((1, 257))}

    encoder.model = SimpleNamespace(tokenizer=tokenize, max_seq_length=256)
    with pytest.raises(ValueError, match="257 tokens"):
        encoder.encode("long")


def test_model_setup_is_explicit_and_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "FILES", {"model": hashlib.sha256(b"expected").hexdigest()})
    monkeypatch.setattr(dense, "urlopen", lambda *a, **kw: pytest.fail("Network access"))
    with pytest.raises(FileNotFoundError, match="prepare"):
        dense.verify_model(tmp_path)
    path = tmp_path / "model"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        dense.verify_model(tmp_path)
    path.write_bytes(b"expected")
    dense.verify_model(tmp_path)


def test_rejects_bad_download_before_install(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "FILES", {"model": hashlib.sha256(b"expected").hexdigest()})
    monkeypatch.setattr(dense, "urlopen", lambda *a, **kw: io.BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="checksum"):
        dense.verify_model(tmp_path, download=True)
    assert not (tmp_path / "model").exists()
    monkeypatch.setattr(dense, "urlopen", lambda *a, **kw: io.BytesIO(b"expected"))
    dense.verify_model(tmp_path, download=True)
    assert (tmp_path / "model").read_bytes() == b"expected"


def test_paired_passes_encode_every_request_and_exclude_warmup():
    queries = {str(i): f"query {i}" for i in range(10)}
    calls = []

    def encode(text):
        calls.append(text)
        return text

    def search(text, limit):
        return [lexical.Hit("a", 1.0)] if text.endswith("0") else []

    rankings, samples, stats = benchmark.measure(queries, encode, search)
    assert list(rankings) == list(queries)
    assert len(calls) == 51 and stats["warm_requests"] == len(samples) == 50
    assert stats["candidate_counts"] == {0: 45, 1: 5}
    assert all(0 <= p["p50"] <= p["p95"] for p in stats["warm_ms"].values())
    for number in range(1, 6):
        assert sorted(s["id"] for s in samples if s["pass"] == number) == sorted(queries)
    again = benchmark.measure(queries, encode, search)[1]
    assert [s["id"] for s in samples] == [s["id"] for s in again]


def test_unstable_scores_fail_a_pass():
    scores = iter(range(10))
    with pytest.raises(ValueError, match="Unstable ranking"):
        benchmark.measure({"q": "text"}, str, lambda q, k: [lexical.Hit("c", next(scores))])


def test_workers_share_chunks_and_save_candidate_counts(tmp_path, monkeypatch):
    class TinyEncoder:
        def encode(self, text):
            return np.array([1, 0]) if text == "east" else np.array([0, 1])

    monkeypatch.setattr(dense, "MiniLM", TinyEncoder)
    chunks = [Chunk("a", "east", 1, ()), Chunk("b", "north", 1, ())]
    for method, count in (("bm25", 1), ("dense", 2), ("hybrid", 2)):
        folder = tmp_path / method
        benchmark.worker(method, folder, chunks, {"q": "east"})
        stats = json.loads((folder / "stats.json").read_bytes())
        assert stats["candidate_counts"] == {str(count): 5}
        assert stats["peak_memory_bytes"] > 0 and stats["index_bytes"] > 0
        hits = json.loads((folder / "rankings.json").read_bytes())["q"]
        assert hits[0]["chunk_id"] == "a"
        if method == "hybrid":
            assert hits[0]["score"] == pytest.approx(2/61)
            assert stats["warm_ms"]["fusion_ms"]["p50"] > 0


def test_fusion_uses_ranks_handles_missing_and_breaks_ties():
    # b is shared. a and c are each first in one list, tied before truncation.
    left = [lexical.Hit("c", 1000), lexical.Hit("b", 50)]
    right = [lexical.Hit("a", 0.8), lexical.Hit("b", 0.7)]
    hits = fusion.fuse(left, right)
    assert [h.chunk_id for h in hits] == ["b", "a", "c"]
    assert [h.score for h in hits] == pytest.approx([2/62, 1/61, 1/61])
    assert fusion.fuse(right, left, 2) == hits[:2]
    assert fusion.fuse([], right)[1].score == pytest.approx(1/62)
    assert fusion.fuse([], []) == fusion.fuse(left, right, 0) == []
    with pytest.raises(ValueError, match="Duplicate"):
        fusion.fuse(left * 2, right)


def test_report_identifies_recovered_lost_and_missing_facts():
    def grade(rank):
        return {"metrics": {"Recall@5": int(rank is not None and rank <= 5),
                            "Complete@5": int(rank is not None and rank <= 5)},
                "first_ranks": {"fact": rank}}

    questions = [SimpleNamespace(id=q, answerable=True, evidence_groups=[1], category="factual")
                 for q in ("a", "b")]
    arms = {"bm25": {"a": grade(1), "b": grade(None)},
            "dense": {"a": grade(6), "b": grade(1)},
            "hybrid": {"a": grade(2), "b": grade(2)}}
    deltas, report = benchmark._compare(questions, arms, {})
    assert deltas["dense-bm25"]["a"]["Recall@5"] == -1
    assert deltas["hybrid-bm25"]["b"]["Recall@5"] == 1
    assert "| dense minus bm25 | +0.0000 | b | 0 | a |" in report
    assert "| b | factual | - | 1 | 2 |" in report
    assert "| dense | a #1 (rank 6) | none |" in report
    assert "| bm25 | none | b #1 |" in report
