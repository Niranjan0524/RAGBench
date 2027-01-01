import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragbench import dashboard_data as db


def test_snapshot_uses_public_dev_ranks_and_reproduces_results():
    snapshot = db.published(Path("reports/dashboard-v1.json"), Path("data"), db.labels(Path("data")))
    assert snapshot["split_sha256"] == db.digest(Path("data/gold/v1/splits.json"))
    qs = db.labels(Path("data"))
    keys = {k for k, q in qs.items() if q.answerable}
    methods = snapshot["methods"]
    assert len(keys) == 16 and methods.keys() == db.METHODS.keys()
    for arm in methods.values():
        assert set(arm) == {"ranks", "ms"}
        assert arm["ranks"].keys() == keys
        assert all(len(arm["ranks"][k]) == len(qs[k].evidence_groups) for k in keys)
    scores = db.aggregate(methods, keys, 5)
    assert scores["bm25"]["Recall"] == scores["reranked"]["Recall"] == .96875
    assert scores["hybrid"]["Recall"] == .9375
    assert scores["reranked"]["MRR"] == .9375
    assert snapshot["windows"]["120"]["Recall@900tokens"] == .96875


def test_rank_filter_respects_cutoff_and_missing_facts():
    assert db.metrics([6, 1], 5) == {"Recall": .5, "Complete": 0, "Hit": 1, "MRR": 1}
    assert db.metrics([6, 1], 20)["Complete"] == 1
    assert db.metrics([None, 3], 1)["MRR"] == 0


def test_wrong_split_is_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text('{"split":"holdout"}')
    with pytest.raises(ValueError):
        db.verify(tmp_path, Path("data"))


def test_overview_without_private_files():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    app.selectbox[0].select("Published v1").run()
    assert not app.exception and not app.error
    assert [v.value for v in app.metric] == ["96.88%", "0.938", "93.75%", "100.00%"]


def test_snapshot_rejects_inconsistent_window_scores(tmp_path):
    report = db.read(Path("reports/dashboard-v1.json"))
    report["windows"]["180"]["Recall@5"] = 0.2
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="disagree"):
        db.published(path, Path("data"), db.labels(Path("data")))


def test_timing_requires_all_passes_and_correct_percentiles(tmp_path):
    rows = [{"id": "q", "pass": i, "ms": i} for i in range(1, 6)]
    file = tmp_path / "timings.json"
    file.write_text(json.dumps(rows))
    expected = {"p50": 3, "p95": 4.8}
    assert db.timing(tmp_path, ["q"], expected, "ms") == expected
    with pytest.raises(ValueError, match="summary"):
        db.timing(tmp_path, ["q"], dict(expected, p50=4), "ms")
    file.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="Missing"):
        db.timing(tmp_path, ["q"], expected, "ms")


def test_replay_rejects_a_stale_grade(tmp_path):
    (tmp_path / "rankings.json").write_text('{"q":[]}')
    (tmp_path / "grades.json").write_text('{"q":{"first_ranks":{}}}')
    with pytest.raises(ValueError, match="Evidence mismatch"):
        db.replay(tmp_path, {"q": SimpleNamespace(answerable=False)}, {}, {}, {})


def test_review_notes_leave_judge_scores_intact():
    q = db.labels(Path("data"))["q004"]
    row = {"output": {"answer": "2014", "abstain": False}, "context": "[1] Founded in 2014."}
    grade = {"metrics": {"correctness": 1, "groundedness": 0}}
    assert "passage 1" in db.review_notes(q, row, grade)[0]
    assert grade["metrics"]["groundedness"] == 0


def test_contradiction_penalty_is_visible():
    q = db.labels(Path("data"))["q008"]
    row = {"output": {"answer": "LDA and cosine similarity", "abstain": False}}
    grade = {"metrics": {"correctness": 0, "groundedness": 1},
             "points": {"contradiction": True}}
    assert "contradiction" in db.review_notes(q, row, grade)[0]


def test_local_reports_reproduce_published_dashboard():
    """Run a deeper audit when the original local reports are available."""
    data = Path("data")
    qs = db.labels(data)
    snapshot = db.published(Path("reports/dashboard-v1.json"), data, qs)
    folder = Path("runs") / snapshot["run"]
    windows = Path("runs") / snapshot["windows_run"]
    if not folder.exists() or not windows.exists():
        pytest.skip("Local source runs are not included in Git")
    assert db.retrieval(folder, data, qs) == snapshot["methods"]
    assert db.chunking(windows, data) == snapshot["windows"]
    if (folder / "answers-reranked").exists():
        outputs, grades, _ = db.answers(folder, "reranked", qs)
        for m in ("bm25", "reranked"):
            assert outputs[m].keys() == qs.keys()
            assert [k for k, row in outputs[m].items() if "error" in row] == ["q039"]
            assert sum(not qs[k].answerable and not row["output"]["abstain"]
                       for k, row in outputs[m].items()) == 4
            for grade in grades.get(m, {}).values():
                claims = grade.get("claims")
                if claims:
                    assert grade["metrics"]["groundedness"] == (
                        sum(c["status"] == "supported" for c in claims) / len(claims))
