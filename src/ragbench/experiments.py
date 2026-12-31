"""Prepare or sync paired BM25 development experiments from a completed local run."""

import argparse
import hashlib
import json
import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid5

from . import chunking, cli, evaluate
from .gold import validate_gold
from .langsmith_export import VerificationError, hosted_client, plan_dataset, safe_trace, sync_dataset
from .retrieval import lexical

FEEDBACK = ("Recall@5", "Hit@5", "Complete@5", "MRR@5", "Recall@900tokens")


def _read(path):
    return json.loads(path.read_bytes())


def _prepare_arm(folder, plan, questions, passages, chunks, means):
    """Regrade saved IDs against trusted ranges before projecting the trace fields."""
    rankings = _read(folder / "rankings.json")
    grades = _read(folder / "grades.json")
    timings = _read(folder / "timings.json")
    if any(tuple(rows) != plan.ids for rows in (rankings, grades, timings)):
        raise ValueError("Incomplete or unexpected question set")
    by_id = {c.id: c for c in chunks}
    traces = []
    for q in questions:
        timing = timings[q.id]
        start = datetime.fromisoformat(timing["start"])
        if start.tzinfo is None:
            raise ValueError("Missing time zone")
        search, grading = timing["search_ms"], timing["grading_ms"]
        hits = rankings[q.id]
        common = {"question_id": q.id, "split": plan.split}
        trace = safe_trace(plan, {
            **common, "stage": "retrieval", "duration_ms": search + grading,
            "ranking": hits, "metrics": grades[q.id]["metrics"] if q.answerable else None,
            "children": [
                {**common, "stage": "search", "duration_ms": search, "ranking": hits},
                {**common, "stage": "grading", "duration_ms": grading,
                 "metrics": grades[q.id]["metrics"] if q.answerable else None},
            ],
        }, by_id.keys())
        ranking = trace["ranking"]
        ids = [hit["chunk_id"] for hit in ranking]
        if (len(set(ids)) != len(ids) or len(ids) > cli.LIMIT
                or any(h["score"] <= 0 for h in ranking)
                or ranking != sorted(ranking, key=lambda h: (-h["score"], h["chunk_id"]))):
            raise ValueError(f"{q.id}: invalid ranking")
        grade = evaluate.grade(q, [by_id[key] for key in ids], passages)
        if grade != grades[q.id]:
            raise ValueError(f"{q.id}: grades differ from saved ranks")
        trace["start"] = start.astimezone(timezone.utc).isoformat()
        traces.append(trace)
    if evaluate.averages(grades) != means:
        raise ValueError("Aggregate metrics differ from local report")
    return traces


def prepare(data: Path, folder: Path, tokenizer):
    """Only the frozen v1 development comparison is eligible for trace export."""
    if not re.fullmatch(r"dev-[0-9]{8}T[0-9]{12}Z", folder.name):
        raise ValueError("Expected a dev run ID")
    plan = plan_dataset(data, "dev")
    corpus, labels, passages, blocks = validate_gold(data, expanded=True)
    questions = [q for q in labels if q.split == "dev"]
    manifest = _read(folder / "manifest.json")
    commit = manifest["git_commit"]
    expected = {
        "split": "dev", "corpus": corpus.model_dump(), "scoring_version": evaluate.SCORING_VERSION,
        "sizes": list(cli.SIZES), "overlap": cli.OVERLAP, "limit": cli.LIMIT,
        "cutoffs": list(evaluate.CUTOFFS), "budget": evaluate.BUDGET,
        "bm25": lexical.SETTINGS, "tokenizer_sha256": chunking.TOKENIZER_SHA256,
        "stopwords": sorted(lexical.STOPWORDS), "term_pattern": lexical.TERMS.pattern,
    }
    if (any(manifest[k] != v for k, v in expected.items())
            or not re.fullmatch("[a-f0-9]{40}", commit or "")):
        raise ValueError("Incompatible development manifest or missing Git revision")
    for name in ("manifest.json", "gold/v1/corpus.json", "gold/v1/questions.jsonl",
                 "gold/v1/evidence.jsonl", "gold/v1/splits.json"):
        digest = hashlib.sha256((data / name).read_bytes()).hexdigest()
        if manifest["inputs_sha256"][name] != digest:
            raise ValueError("Frozen dataset differs from this run")
    experiments = []
    for size in cli.SIZES:
        chunks = chunking.fixed_windows(blocks.values(), tokenizer, size, cli.OVERLAP)
        traces = _prepare_arm(folder / str(size), plan, questions, passages, chunks,
                              manifest["means"][str(size)])
        metadata = {
            "local_run_id": folder.name, "git_commit": commit, "dataset": plan.name,
            "corpus_version": corpus.version, "blocks_sha256": corpus.blocks_sha256,
            "scoring_version": evaluate.SCORING_VERSION, "window": size, "overlap": cli.OVERLAP,
            "limit": cli.LIMIT, "budget": evaluate.BUDGET, "bm25": lexical.SETTINGS,
            "tokenizer_revision": chunking.REVISION,
        }
        experiments.append({"name": f"ragbench-{folder.name}-bm25-{size}",
                            "metadata": metadata, "traces": traces})
    return plan, experiments


def _runs(project, experiment, examples):
    """Use the measured timeline and stable IDs even when resuming an interrupted sync."""
    runs = {}
    for trace in experiment["traces"]:
        qid = trace["question_id"]
        root = uuid5(project.id, qid)
        start = datetime.fromisoformat(trace["start"])
        for stage in [trace, *trace["children"]]:
            name = stage["stage"]
            is_root = name == "retrieval"
            uid = root if is_root else uuid5(root, name)
            end = start + timedelta(milliseconds=stage["duration_ms"])
            order = start.strftime("%Y%m%dT%H%M%S%fZ") + str(uid)
            outputs = {}
            if "ranking" in stage:
                outputs["ranking"] = [dict(hit, rank=i) for i, hit in enumerate(stage["ranking"], 1)]
            if "metrics" in stage:
                outputs["metrics"] = stage["metrics"]
            if "counts" in stage:
                outputs["counts"] = stage["counts"]
            runs[uid] = {
                "id": uid, "trace_id": root, "name": name, "run_type": "chain",
                "project_name": experiment["name"], "inputs": {"question_id": qid},
                "outputs": outputs, "start_time": start, "end_time": end,
                "extra": {"metadata": {**experiment["metadata"], "duration_ms": stage["duration_ms"]}},
                "parent_run_id": None if is_root else root,
                "reference_example_id": UUID(examples[qid]) if is_root else None,
                "dotted_order": order if is_root else runs[root]["dotted_order"] + "." + order,
            }
            if not is_root:
                start = end
    return runs


def _missing_runs(client, project, expected):
    missing = expected.copy()
    for run in client.list_runs(project_id=project.id):
        row = missing.pop(run.id, None)
        if row is None or any(getattr(run, field) != row[field] for field in (
            "name", "trace_id", "parent_run_id", "reference_example_id", "inputs", "outputs"
        )):
            raise VerificationError("Hosted run differs from the local trace")
    return missing


def _missing_scores(client, roots, keys=FEEDBACK):
    missing = {
        (uid, key): row["outputs"]["metrics"][key]
        for uid, row in roots.items() if row["outputs"]["metrics"] is not None
        for key in keys if row["outputs"]["metrics"].get(key) is not None
    }
    for item in client.list_feedback(run_ids=list(roots), feedback_key=list(keys)):
        score = missing.pop((item.run_id, item.key), None)
        # The pinned SDK rounds feedback to four places. Trace outputs retain full precision.
        if (score is None or item.score is None
                or not math.isclose(item.score, round(score, 4), abs_tol=1e-6)):
            raise VerificationError("Hosted feedback differs from the local score")
    return missing


def _confirm(read_missing, resource):
    # Allow newly written records to become visible without resending any writes.
    for delay in (0, 0.5, 1, 2):
        if delay:
            time.sleep(delay)
        if not read_missing():
            return
    raise VerificationError(f"Hosted {resource} incomplete. Retry the same run ID.")


def sync_experiments(client, plan, experiments):
    mapping = sync_dataset(client, plan)
    dataset_id = UUID(mapping["dataset_id"])
    projects = {}
    for experiment in experiments:
        name = experiment["name"]
        if client.has_project(project_name=name):
            project = client.read_project(project_name=name)
        else:
            project = client.create_project(
                project_name=name, reference_dataset_id=dataset_id, metadata=experiment["metadata"]
            )
        if project.reference_dataset_id != dataset_id:
            raise VerificationError("Experiment points to another dataset")
        runs = _runs(project, experiment, mapping["examples"])
        for row in _missing_runs(client, project, runs).values():
            client.create_run(**row)
        _confirm(lambda: _missing_runs(client, project, runs), "traces")
        roots = {uid: row for uid, row in runs.items() if row["parent_run_id"] is None}
        keys = experiment.get("feedback", FEEDBACK)
        for (uid, key), score in _missing_scores(client, roots, keys).items():
            client.create_feedback(run_id=uid, session_id=project.id, trace_id=uid,
                                   start_time=roots[uid]["start_time"], key=key, score=score,
                                   feedback_id=uuid5(uid, key))
        _confirm(lambda: _missing_scores(client, roots, keys), "feedback")
        if project.end_time is None:
            client.update_project(project_id=project.id, metadata=experiment["metadata"],
                                  end_time=datetime.now(timezone.utc))
        projects[name] = str(project.id)
    return {**mapping, "projects": projects}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run_id", help="Directory name from ragbench.cli dev")
    parser.add_argument("--upload", action="store_true", help="Sync and verify both experiments")
    args = parser.parse_args(argv)
    if Path(args.run_id).name != args.run_id:
        parser.error("Provide the run ID only")
    folder = Path("runs") / args.run_id
    plan, experiments = prepare(Path("data"), folder, chunking.load_tokenizer())
    cli.write_json(folder / "traces.json", experiments)
    print(f"Prepared {len(plan.ids)} paired traces in {folder / 'traces.json'}")
    if args.upload:
        try:
            with hosted_client() as client:
                receipt = sync_experiments(client, plan, experiments)
        except RuntimeError as exc:
            parser.exit(1, f"{exc}\n")
        cli.write_json(folder / "langsmith.json", receipt)
        print("Verified both hosted experiments and feedback against the local scores.")


if __name__ == "__main__":
    main()
