"""Preview a versioned dataset locally or explicitly sync it to LangSmith."""

import argparse
import hashlib
import json
import os
import re
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid5

from pydantic import BaseModel, ConfigDict, Field

from .evaluate import BUDGET, CUTOFFS
from .gold import load_labels


# Only these original Parcel Finch examples may include free text.
FIXTURE = {
    "express": ("How long is the express delivery window?", "20 minutes"),
    "east-q2": ("How many deliveries did the east district depot complete in Q2?", "1,240"),
    "fuel": ("What did the east district depot spend on fuel?", None),
}
METRICS = {
    f"{metric}@{k}" for metric in ("Hit", "Recall", "Complete") for k in CUTOFFS
} | {"MRR@5", "Recall@20", f"Recall@{BUDGET}tokens"}


class VerificationError(ValueError):
    """A read-back failure with a fixed message safe for the command line."""


@dataclass(frozen=True)
class Dataset:
    name: str
    split: str
    ids: tuple[str, ...]

    def example(self, key: str) -> dict:
        if key not in self.ids:
            raise ValueError("Question is outside the selected dataset")
        example = {"inputs": {"question_id": key}}
        if self.split == "fixture":
            question, answer = FIXTURE[key]
            example["inputs"]["question"] = question
            example["reference_outputs"] = {"answer": answer, "answerable": answer is not None}
        return example


def plan_dataset(data: Path, split: str) -> Dataset:
    """Derive membership locally. Never accept export rows from a saved trace or preview."""
    if split == "fixture":
        ids = tuple(FIXTURE)
        payload = json.dumps(FIXTURE, sort_keys=True).encode()
    elif split in ("dev", "regression"):
        _, questions, _ = load_labels(data, expanded=True)
        ids = tuple(q.id for q in questions if q.split == split)
        if not ids or any(not re.fullmatch(r"q[0-9]{3}", key) for key in ids):
            raise ValueError("Invalid public question IDs")
        # The frozen manifest pins the exact questions, evidence and corpus.
        payload = (data / "gold/v1/splits.json").read_bytes()
    else:
        raise ValueError("Only fixture, dev and regression datasets can be exported")
    revision = hashlib.sha256(payload).hexdigest()[:16]
    return Dataset(f"ragbench-{split}-v1-{revision}", split, ids)


class _ExportFields(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False,
                              hide_input_in_errors=True)


class _Hit(_ExportFields):
    chunk_id: str
    score: float


class _Stage(_ExportFields):
    stage: Literal["retrieval", "search", "grading"]
    question_id: str
    split: Literal["fixture", "dev", "regression"]
    duration_ms: float = Field(ge=0)
    ranking: list[_Hit] = Field(default_factory=list)
    metrics: dict[str, float] | None = None
    children: list["_Stage"] = Field(default_factory=list)


def safe_trace(plan: Dataset, trace: dict, chunk_ids: set[str]) -> dict:
    """Project each stage onto allowed fields. IDs must come from the local dataset and index."""
    try:
        root = _Stage.model_validate(trace)
    except ValueError:
        raise ValueError("Invalid trace fields or private split") from None
    if root.question_id not in plan.ids:
        raise ValueError("Question is outside the selected dataset")
    pending = [root]
    while pending:
        node = pending.pop()
        if node.question_id != root.question_id or node.split != plan.split:
            raise ValueError("Trace mixes questions or splits")
        if any(hit.chunk_id not in chunk_ids for hit in node.ranking):
            raise ValueError("Unknown chunk ID")
        if any(k not in METRICS or not 0 <= v <= 1 for k, v in (node.metrics or {}).items()):
            raise ValueError("Invalid retrieval metrics")
        pending.extend(node.children)
    return root.model_dump()


def sync_dataset(client, plan: Dataset) -> dict:
    """Reconcile deterministic example IDs, including after an interrupted upload."""
    if client.has_dataset(dataset_name=plan.name):
        dataset = client.read_dataset(dataset_name=plan.name)
    else:
        dataset = client.create_dataset(dataset_name=plan.name)
    ids = {key: uuid5(dataset.id, key) for key in plan.ids}
    expected = {uid: plan.example(key) for key, uid in ids.items()}

    def missing():
        remaining = expected.copy()
        for row in client.list_examples(dataset_id=dataset.id):
            example = remaining.pop(row.id, None)
            if (example is None or row.inputs != example["inputs"]
                    or (row.outputs or {}) != example.get("reference_outputs", {})):
                raise VerificationError("Hosted dataset differs from the local version")
        return remaining

    pending = missing()
    if pending:
        client.create_examples(
            dataset_id=dataset.id,
            examples=[{"id": uid, **example} for uid, example in pending.items()],
        )
        if missing():
            raise VerificationError("Hosted dataset is incomplete. Retry the same command.")
    return {
        "dataset_id": str(dataset.id),
        "examples": {key: str(uid) for key, uid in ids.items()},
    }


@contextmanager
def hosted_client():
    key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set LANGSMITH_API_KEY in the environment to upload.")
    try:
        from langsmith import Client
    except ImportError:
        raise RuntimeError("Install the SDK with uv sync --locked --extra langsmith.") from None
    try:
        client = Client(api_key=key, auto_batch_tracing=False, omit_traced_runtime_info=True)
        with closing(client):
            yield client
    except VerificationError as exc:
        raise RuntimeError(str(exc)) from None
    except Exception:
        # Server responses and SDK exception strings can contain input or account data.
        raise RuntimeError(
            "LangSmith sync failed. Check credentials, connectivity and dataset contents. "
            "Local results are unchanged. Retry the same command to resume."
        ) from None


def upload(plan: Dataset) -> dict:
    with hosted_client() as client:
        return sync_dataset(client, plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", choices=("fixture", "dev", "regression"), default="fixture")
    parser.add_argument("--upload", action="store_true", help="Sync this dataset to LangSmith")
    args = parser.parse_args(argv)
    plan = plan_dataset(Path("data"), args.dataset)
    if not args.upload:
        print(json.dumps({"dataset": plan.name, "examples": [plan.example(k) for k in plan.ids]},
                         indent=2))
        return
    try:
        mapping = upload(plan)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    folder = Path("runs/langsmith")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{plan.name}.json"
    path.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(plan.ids)} examples in {plan.name}. Saved mapping to {path}")


if __name__ == "__main__":
    main()
