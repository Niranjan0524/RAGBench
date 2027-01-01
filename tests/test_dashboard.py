from pathlib import Path

import pytest

from ragbench import dashboard_data as db


def test_snapshot_uses_public_dev_ranks_and_reproduces_results():
    snapshot = db.read(Path("reports/dashboard-v1.json"))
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
    assert [int(v.value) for v in app.metric] == [4, 50, 20, 4]
