"""Exercise the export boundary without credentials, network access or private files."""

import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from ragbench import cli, experiments
from ragbench import langsmith_export as export
from ragbench.schemas import Corpus, Passage, Question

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


def test_answer_feedback_private_resumable_and_missing():
    from ragbench import answer_eval as ae

    plan = ae.plan_dataset(Path("data"), "dev")
    answers = {k: {"context_ms": 1, "generation_ms": 2, "ids": ["secret"],
                   "context": "secret", "output": {"answer": "secret"}} for k in plan.ids}
    rows = {k: {"ms": 1, "metrics": dict(zip(ae.KEYS, [0, None, 1]))} for k in plan.ids}
    args = ("bm25", answers, rows, "0"*64, "2026-01-01T10:00:00+00:00")
    project = ae.experiment(*args)
    assert "secret" not in json.dumps(project)
    client = ExperimentClient()
    for _ in range(2):
        ae.experiments.sync_experiments(client, plan, [project])
    assert len(client.feedback) == 2*len(plan.ids)
    assert len(client.runs) == 4*len(plan.ids)
    rows[plan.ids[0]]["metrics"]["secret"] = 1
    with pytest.raises(ValueError):
        ae.experiment(*args)


class ExperimentClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.projects = {}
        self.runs = {}
        self.feedback = {}
        self.disconnect = None

    def has_project(self, *, project_name):
        return project_name in self.projects

    def read_project(self, *, project_name):
        return self.projects[project_name]

    def create_project(self, *, project_name, reference_dataset_id, metadata):
        assert reference_dataset_id == self.dataset.id
        project = SimpleNamespace(id=uuid4(), name=project_name, end_time=None,
                                  reference_dataset_id=reference_dataset_id, metadata=metadata)
        self.projects[project_name] = project
        return project

    def update_project(self, *, project_id, metadata, end_time):
        project = next(p for p in self.projects.values() if p.id == project_id)
        assert metadata == project.metadata
        project.end_time = end_time

    def create_run(self, **row):
        assert row["id"] not in self.runs
        self.runs[row["id"]] = SimpleNamespace(**row)
        if self.disconnect == "run":
            self.disconnect = None
            raise ConnectionError("fake-credential")

    def list_runs(self, *, project_id):
        return [r for r in self.runs.values() if self.projects[r.project_name].id == project_id]

    def create_feedback(self, *, run_id, session_id, trace_id, start_time, key, score, feedback_id):
        assert feedback_id not in self.feedback
        assert session_id == self.projects[self.runs[run_id].project_name].id
        assert trace_id == run_id and start_time == self.runs[run_id].start_time
        assert self.runs[run_id].reference_example_id in self.rows
        self.feedback[feedback_id] = SimpleNamespace(run_id=run_id, key=key, score=round(score, 4))
        if self.disconnect == "feedback":
            self.disconnect = None
            raise ConnectionError("fake-credential")

    def list_feedback(self, *, run_ids, feedback_key):
        return [f for f in self.feedback.values() if f.run_id in run_ids and f.key in feedback_key]


@pytest.fixture
def paired(tmp_path, monkeypatch):
    # The query matches the beginning. Only a 180-token window also covers the answer.
    tokenizer = Tokenizer(models.WordPiece({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    text = "Depot " + "parcel " * 150 + "Blue"
    blocks = {"b": {"document_id": "guide", "block_id": "b", "locator": {}, "text": text}}
    corpus = Corpus(version="v1", blocks_sha256="0" * 64)
    passage = Passage(id="p", document_id="guide", block_id="b", start=len(text)-4,
                      end=len(text), span_sha256="0" * 64)
    q = Question.model_validate_json(json.dumps({
        "id": "q001", "corpus_version": "v1", "family_id": "color", "split": "dev",
        "category": "factual", "tags": [], "question": "Depot color?", "answerable": True,
        "expected_answer": {"text": "Blue"},
        "evidence_groups": [{"fact": "Blue is the color", "any_of": ["p"]}],
        "review": {"status": "verified", "reviewer": "fixture", "date": "2026-01-01",
                   "notes": "Private label"},
    }))
    negative = q.model_copy(update={"id": "q009", "answerable": False, "family_id": "fuel",
                                    "category": "unanswerable", "question": "Depot fuel?",
                                    "expected_answer": None, "evidence_groups": []})

    def labels(data, *, expanded):
        assert expanded
        return corpus, [q, negative], {"p": passage}, blocks

    plan = export.Dataset("ragbench-dev-test", "dev", (q.id, negative.id))
    monkeypatch.setattr(experiments, "plan_dataset", lambda data, split: plan)
    monkeypatch.setattr(experiments, "validate_gold", labels)
    monkeypatch.setattr(cli, "validate_gold", labels)
    monkeypatch.setattr(cli, "git_revision", lambda: "a" * 40)
    run_id = "dev-20261231T000000000000Z"
    folder = tmp_path / "runs" / run_id
    cli.development(DATA, folder, tokenizer)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiments.chunking, "load_tokenizer", lambda: tokenizer)
    prepare = experiments.prepare
    monkeypatch.setattr(experiments, "prepare", lambda data, path, tok: prepare(DATA, path, tok))
    return folder


def test_trace_preview_and_missing_key_preserve_local_run(paired, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "langsmith", None)
    experiments.main([paired.name])
    traces = (paired / "traces.json").read_bytes()
    assert b"Blue" not in traces and b"Depot" not in traces and b"fake-credential" not in traces
    arms = json.loads(traces)
    assert [a["traces"][0]["metrics"]["Recall@5"] for a in arms] == [1, 0]
    assert all(a["traces"][1]["metrics"] is None for a in arms)
    monkeypatch.delenv("LANGSMITH_API_KEY")
    with pytest.raises(SystemExit, match="1"):
        experiments.main([paired.name, "--upload"])
    assert "LANGSMITH_API_KEY" in capsys.readouterr().err
    assert (paired / "traces.json").read_bytes() == traces
    assert not (paired / "langsmith.json").exists()


@pytest.mark.parametrize("failure", ["run", "feedback"])
def test_resume_experiment_and_verify_scores(paired, monkeypatch, capsys, failure):
    client = ExperimentClient()
    client.disconnect = failure
    monkeypatch.setitem(sys.modules, "langsmith", SimpleNamespace(Client=lambda **kw: client))
    args = [paired.name, "--upload"]
    saved = {p: p.read_bytes() for p in paired.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match="1"):
        experiments.main(args)
    assert "fake-credential" not in capsys.readouterr().err
    assert not (paired / "langsmith.json").exists()
    experiments.main(args)
    experiments.main(args)
    assert all(path.read_bytes() == before for path, before in saved.items())
    assert len(client.projects) == 2 and len(client.rows) == 2
    assert len(client.runs) == 12 and len(client.feedback) == 2 * len(experiments.FEEDBACK)
    roots = [r for r in client.runs.values() if r.name == "retrieval"]
    assert len(roots) == 4
    for root in roots:
        assert root.reference_example_id in client.rows
        assert root.trace_id == root.id
        children = [r for r in client.runs.values() if r.parent_run_id == root.id]
        assert [child.name for child in children] == ["search", "grading"]
        assert all(r.dotted_order.startswith(root.dotted_order + ".") for r in children)
        assert root.outputs["ranking"][0]["rank"] == 1
        assert root.extra["metadata"]["local_run_id"] == paired.name
    scores = [f.score for f in client.feedback.values() if f.key == "Recall@5"]
    assert scores == [1, 0]
    next(iter(client.feedback.values())).score = 0.125
    with pytest.raises(SystemExit, match="1"):
        experiments.main(args)
    assert "differs from the local score" in capsys.readouterr().err


def test_modified_rankings_rejected_before_upload(paired):
    path = paired / "120/rankings.json"
    rankings = json.loads(path.read_bytes())
    rankings["q001"][0]["chunk_id"] = "private label"
    cli.write_json(path, rankings)
    with pytest.raises(ValueError, match="Unknown chunk"):
        experiments.main([paired.name, "--upload"])


def test_feedback_rounding_only_applies_to_hosted_feedback():
    client = ExperimentClient()
    uid = uuid4()
    metrics = dict.fromkeys(experiments.FEEDBACK, 1.0)
    metrics["MRR@5"] = 1 / 3
    roots = {uid: {"outputs": {"metrics": metrics}}}
    client.feedback[uid] = SimpleNamespace(run_id=uid, key="MRR@5", score=0.3333)
    assert (uid, "MRR@5") not in experiments._missing_scores(client, roots)
    assert metrics["MRR@5"] == 1 / 3
    client.feedback[uid].score = 0.3334
    with pytest.raises(export.VerificationError, match="differs"):
        experiments._missing_scores(client, roots)
