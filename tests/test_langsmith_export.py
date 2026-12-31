"""Exercise the export boundary without credentials, network access or private files."""

import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from ragbench import langsmith_export as export

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake-credential")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")


def test_preview_never_loads_sdk_even_with_tracing_enabled(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "langsmith", None)
    export.main([])
    preview = json.loads(capsys.readouterr().out)
    assert preview["dataset"].startswith("ragbench-fixture-v1-")
    assert [row["reference_outputs"]["answer"] for row in preview["examples"]] == [
        "20 minutes", "1,240", None,
    ]
    assert "fake-credential" not in json.dumps(preview)


def test_public_datasets_keep_only_ids_and_reject_private_membership():
    splits = json.loads((DATA / "gold/v1/splits.json").read_bytes())["splits"]
    plans = [export.plan_dataset(DATA, split) for split in ("dev", "regression")]
    assert plans[0].name != plans[1].name
    for plan in plans:
        assert list(plan.ids) == splits[plan.split]
        for key in plan.ids:
            assert plan.example(key) == {"inputs": {"question_id": key}}
        with pytest.raises(ValueError, match="outside"):
            plan.example(splits["holdout"][0])
    with pytest.raises(ValueError, match="Only fixture"):
        export.plan_dataset(DATA, "holdout")


@pytest.fixture
def trace():
    row = {
        "stage": "search", "question_id": "q001", "split": "dev", "duration_ms": 2,
        "ranking": [{"chunk_id": "c1", "score": 2.5, "text": "private source"}],
        "inputs": {"api_key": "fake-credential"}, "expected_answer": "private answer",
        "metadata": {"labels": ["private label"]}, "outputs": {"prompt": "private question"},
    }
    return {**row, "stage": "retrieval", "children": [row], "metrics": {"Recall@5": 0}}


def test_recursive_projection_preserves_zeros_and_missing_grades(trace):
    plan = export.plan_dataset(DATA, "dev")
    clean = export.safe_trace(plan, trace, {"c1"})
    assert "private" not in json.dumps(clean)
    assert "fake-credential" not in json.dumps(clean)
    assert clean["metrics"]["Recall@5"] == 0
    assert clean["children"][0]["metrics"] is None
    assert clean["children"][0]["ranking"] == [{"chunk_id": "c1", "score": 2.5}]


@pytest.mark.parametrize("change", [
    {"split": "holdout"}, {"split": "regression"}, {"question_id": "q002"},
    {"duration_ms": float("nan")}, {"metrics": {"private label": 1}},
    {"metrics": {"Recall@5": "fake-credential"}},
    {"ranking": [{"chunk_id": "fake-credential", "score": 1}]},
])
def test_unsafe_nested_fields_reject_entire_trace(trace, change):
    trace["children"][0].update(change)
    with pytest.raises(ValueError) as error:
        export.safe_trace(export.plan_dataset(DATA, "dev"), trace, {"c1"})
    assert "fake-credential" not in str(error.value)


class FakeClient:
    def __init__(self):
        self.dataset = None
        self.rows = {}
        self.batches = []
        self.interrupt = False
        self.closed = False

    def has_dataset(self, *, dataset_name):
        return self.dataset is not None and self.dataset.name == dataset_name

    def create_dataset(self, *, dataset_name):
        assert self.dataset is None
        self.dataset = SimpleNamespace(id=uuid4(), name=dataset_name)
        return self.dataset

    def read_dataset(self, *, dataset_name):
        assert self.dataset.name == dataset_name
        return self.dataset

    def list_examples(self, *, dataset_id):
        assert dataset_id == self.dataset.id
        return iter(self.rows.values())

    def create_examples(self, *, dataset_id, examples):
        assert dataset_id == self.dataset.id
        self.batches.append(len(examples))
        for example in examples:
            uid = example["id"]
            assert uid not in self.rows
            self.rows[uid] = SimpleNamespace(
                id=uid, inputs=example["inputs"], outputs=example.get("reference_outputs")
            )
            if self.interrupt:
                self.interrupt = False
                raise ConnectionError("fake-credential")

    def close(self):
        self.closed = True


def test_failed_upload_resumes_without_duplicates_or_data_loss(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "runs/baseline/results.jsonl"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"preserve")
    client = FakeClient()
    client.interrupt = True

    def connect(**settings):
        assert settings["api_key"] == "fake-credential"
        assert settings["auto_batch_tracing"] is False
        return client

    monkeypatch.setitem(sys.modules, "langsmith", SimpleNamespace(Client=connect))
    with pytest.raises(SystemExit) as error:
        export.main(["--upload"])
    assert error.value.code == 1 and client.closed
    assert "fake-credential" not in capsys.readouterr().err
    assert not (tmp_path / "runs/langsmith").exists()
    export.main(["--upload"])
    path, = (tmp_path / "runs/langsmith").glob("*.json")
    mapping = path.read_bytes()
    export.main(["--upload"])
    assert path.read_bytes() == mapping
    assert set(json.loads(mapping)["examples"].values()) == {str(uid) for uid in client.rows}
    assert client.batches == [3, 2]
    assert local.read_bytes() == b"preserve"


def test_missing_key_stops_before_import(monkeypatch, capsys):
    monkeypatch.delenv("LANGSMITH_API_KEY")
    monkeypatch.setitem(sys.modules, "langsmith", None)
    with pytest.raises(SystemExit) as error:
        export.main(["--upload"])
    assert error.value.code == 1
    assert "LANGSMITH_API_KEY" in capsys.readouterr().err


def test_missing_sdk_reports_install_command(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "langsmith", None)
    with pytest.raises(SystemExit) as error:
        export.main(["--upload"])
    assert error.value.code == 1
    assert "uv sync --locked --extra langsmith" in capsys.readouterr().err


def test_changed_fixture_gets_a_new_dataset_name(monkeypatch):
    original = export.plan_dataset(DATA, "fixture")
    monkeypatch.setitem(export.FIXTURE, "express", ("Updated question", "20 minutes"))
    revised = export.plan_dataset(DATA, "fixture")
    assert revised.ids == original.ids
    assert revised.name != original.name


def test_conflicting_hosted_example_is_never_overwritten():
    plan = export.plan_dataset(DATA, "fixture")
    client = FakeClient()
    export.sync_dataset(client, plan)
    next(iter(client.rows.values())).inputs = {"changed": True}
    with pytest.raises(ValueError, match="differs"):
        export.sync_dataset(client, plan)
    assert client.batches == [3]
