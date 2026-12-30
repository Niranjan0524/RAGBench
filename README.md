# RAGBench

RAGBench is a Python project for testing how retrieval changes affect evidence quality, answer correctness, groundedness and relevance.

The current setup includes a Python package, a locked environment and two fictional documents for offline tests. The retrieval pipeline, generation and LangSmith integration are planned. See the [implementation plan](PLAN.md) and [task checklist](TASKS.md).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root.

```sh
uv sync --locked
uv run --locked pytest -q
```

The first sync uses Python 3.11 and creates an isolated `.venv` with the versions in `uv.lock`. After setup, run `uv run --offline --locked pytest -q` without network access. No model downloads, API keys or LangSmith account are needed for these tests.

## Sample documents

The [dispatch guide](tests/fixtures/dispatch.html) maps service areas to depots. The [quarterly report](tests/fixtures/deliveries.pdf) lists deliveries by depot and quarter. Both are original, fictional test inputs.

Try checking these examples by hand.

| Question | Expected evidence |
|---|---|
| How long is the express delivery window? | The guide says 20 minutes. The 30-minute window applies to standard orders. |
| How many deliveries did the east district depot complete in Q2? | The guide identifies Harbor. The report lists 1,240 deliveries for Harbor in Q2. |
| What did the east district depot spend on fuel? | Neither document provides fuel costs. |

## Local files

| Directory | Purpose |
|---|---|
| `src/ragbench/` | Python package |
| `tests/fixtures/` | Small, shareable documents used by the tests |
| `data/raw/` and `data/processed/` | Local source snapshots and extracted content |
| `data/gold/` | Reviewed questions and evidence labels. Keep holdout files under `data/gold/holdout/`. |
| `runs/` | Local experiment outputs |

Git ignores raw and processed documents, holdout files, model caches, local runs and environment secrets. Review staged files before committing new datasets.
