# Reranking and answer evaluation

## Development comparison

All systems used the same 180-token windows and 30-token overlap. The cross-encoder scored exactly the hybrid top 20 in five shuffled passes. Rankings were identical on each pass. We timed 2,000 question–passage pairs, including four negative questions per pass. Retrieval means cover 16 answerable questions.

| Retrieval | Recall@5 | MRR@5 | Recall@20 |
|---|---:|---:|---:|
| BM25 | 0.96875 | 0.80208 | 1 |
| Hybrid | 0.93750 | 0.71875 | 1 |
| Hybrid + cross-encoder | 0.96875 | 0.93750 | 1 |

On q038 the missing restaurant-network fact moved from rank 6 to 4. On q033 the second fact moved from 7 to 6 and stayed outside the generation window. Both facts were present in whole chunks. No boundary change was needed for these misses.

Keep BM25 as the fast reference. Use reranked hybrid as the answer challenger because it matched BM25 coverage and improved first-hit ranking. The reranker alone added 2.28 s median and 17.00 s p95 per query on this machine, with about 479 MiB peak process memory. Local generation overlapped part of this run. Treat these timings as indicative and remeasure in isolation before making latency claims.

## What happened after retrieval

On the 20 development questions, each strategy produced 19 valid responses and one generation error on q039. Both retrieved the two required facts for q039. Both answered all four unanswerable questions, so abstention needs more work. On q038, reranking recovered both required facts but the generator still gave an incorrect partner count. This is why we measure answer quality separately from retrieval.

These observations use saved responses. We have not established calibrated aggregate answer scores. The evaluator splits answers into short claims and asks the judge to identify supporting or contradicting passages for each. This keeps the judge from changing the answer it is grading. A sentence can still contain several facts.

## Reproduce locally

First [prepare the corpus and dense benchmark](../README.md#compare-lexical-dense-and-hybrid-retrieval). Keep the resulting development directory and replace RUN below with its path. The reranker verifies pinned model files and candidate membership. It will refuse to overwrite a rerank result.

```sh
uv sync --locked --extra dense --extra langsmith
uv run --no-sync python -m ragbench.rerank --prepare
uv run --no-sync python -m ragbench.rerank RUN
```

Install the [llama.cpp b6500 CPU server](https://github.com/ggml-org/llama.cpp/releases/tag/b6500) under `.cache/llama-b6500/` or supply `--server PATH` to each command below. The Windows x64 CPU ZIP used here has SHA-256 `73e00267e852e666a6fce2c3fb7a2603dd1934a37259f3f45c2c1b6983fa605a`. Save the [pinned Qwen2.5 0.5B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) at `models/qwen2.5-0.5b/q4_k_m.gguf`. The runner checks its SHA-256 and starts a temporary loopback server. No hosted LLM key is needed.

```sh
uv run --no-sync python -m ragbench.generate RUN --challenger reranked
uv run --no-sync python -m ragbench.answer_eval RUN --challenger reranked
```

Use `hybrid` instead of `reranked` in both commands to measure fusion alone. The generator supplies the question and up to five whole passages within 900 WordPiece tokens. It checks the complete chat prompt against the model window. Only after generation does it look up coverage. One-based citation numbers map to the ordered chunk IDs saved with the prompt.

Local results live under `RUN/answers-reranked/`. Each arm has a per-question JSON file. The rubric subdirectory contains judgments, paired means in `summary.json`, and a redacted trace preview. A missing score is null. Compare the paired count alongside each mean. Invalid answers and failed judges are counted separately. Negative questions have their own false-answer count. An abstention on a positive scores zero for correctness and relevancy and has no groundedness grade.

| Dimension | What is available to the scorer |
|---|---|
| Correctness | Expected value, unit, period and tolerance for numbers. Normalized exact text or aliases for facts. For explanations, the reference and required facts with a contradiction check. |
| Groundedness | Only the answer and supplied passages. Score the fraction of factual claims supported, flag citation mismatches and retain evidence IDs locally. |
| Relevancy | Only the question and answer. A direct wrong answer can still be relevant. |

These scores are advisory. The same small local model generates and judges answers in separate calls. It can make correlated mistakes. Review its claim labels and disagreements against human grades before treating scores as calibrated. The holdout remains separate.

## Optional LangSmith sync

Set `LANGSMITH_API_KEY` privately in the current environment and repeat the evaluation command with `--upload`. The SDK syncs the public development IDs and two experiments with stage timings, counts and available numeric feedback. It verifies the hosted records and writes a local `langsmith.json` receipt on success. Raw text, prompts, claims, references and answers stay local. A missing receipt means hosted verification is unconfirmed.

## Regression policy

```sh
uv run --locked python -m ragbench.cli baseline
uv run --locked python -m ragbench.regression runs/baseline-TIMESTAMP/verified
```

The local gate replays each saved ranking against the committed v1 evidence. It requires matching chunk maps. Exit 0 means pass, 1 means a drop greater than 0.05 in mean Recall@5 or MRR@5, or lost complete cross-document coverage at five. Exit 2 means an invalid comparison. A change of exactly 0.05 is allowed. Source groups overlap for multi-source questions.

GitHub Actions runs offline tests, replays the committed reference and searches fictional HTML and PDF documents. On pull requests the base revision supplies the fixture and gate. The full corpus stays local. The workflow uploads only a fixture summary. Generative scores and variable runtime never block a pull request.

For promotion, inspect every lost fact and the category and source breakdowns. Reproduce the candidate twice. Submit a separate review with the verified metadata, ranges, rankings and rationale under a new baseline directory. Keep `baselines/bm25-v1` intact. Pass `--base PATH` to compare against another accepted compatible reference.
