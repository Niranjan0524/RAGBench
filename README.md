# RAGBench

RAGBench is a Python project for testing how retrieval changes affect evidence quality, answer correctness, groundedness and relevance.

The [v1 benchmark](#check-the-v1-golden-dataset) has 50 AI-reviewed questions across four documents. The [BM25 baseline](#reproduce-the-bm25-baseline) measures retrieval on 20 regression questions. The [CPU comparison](#compare-lexical-dense-and-hybrid-retrieval) tests BM25, MiniLM and hybrid search on 20 separate development questions. LangSmith export is opt-in. The [answer pipeline](reports/answer-pipeline.md) adds cross-encoder reranking, local generation, three answer scores and a GitHub Actions regression gate. See the [implementation plan](PLAN.md) and [task checklist](TASKS.md).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root.

```sh
uv sync --locked
uv run --locked pytest -q
```

The first sync uses Python 3.11 and creates an isolated `.venv` with the versions in `uv.lock`. After setup, run `uv run --offline --locked pytest -q` without network access. No model downloads, API keys or LangSmith account are needed for these tests.

## Explore the results in Streamlit

From the repository root, run

```sh
uv run --locked --extra dashboard streamlit run streamlit_app.py
```

Open [the local dashboard](http://127.0.0.1:8501). The dashboard reads reports without starting inference or uploading data. The first launch installs the dashboard dependencies. Use `--all-extras` in place of `--extra dashboard` to keep the model dependencies installed too.

- **Overview** shows the method with the highest MRR@5, its difference from BM25, evidence recall at four cutoffs and a comparison of all methods.
- **Retrieval** compares methods at different cutoffs and by question category. Expand CPU timing to see the reranker's additional cost.
- **Chunking** compares 120 and 180 tokens with five results and with a shared 900-token budget.
- **Question explorer** shows the first matching rank per fact. Start with q038 to see the change from rank six to four.
- **Answer evaluation** displays output failures, false answers on negatives and grading progress separately. It flags possible disagreements between the automated judge and the passages. Inspect the original scores and citations before drawing conclusions.

For local runs the dashboard replays retrieval grades against the frozen evidence, checks the candidate pool and recomputes timing percentiles. It checks answer contexts and citations against their original rankings. These checks establish consistency with saved inputs. They cannot establish whether a judge correctly interpreted an answer. Run `uv run --locked --extra dashboard pytest tests/test_dashboard.py -q` to compare local results with the published snapshot when the original reports are present.

The [published snapshot](reports/dashboard-v1.json) includes development fact ranks, timings and BM25 window summaries. It works on a fresh clone without source files or model weights. A local `runs/retrieval-*` directory adds passage text and, when available, [generated answers and grades](reports/answer-pipeline.md). The newest local retrieval run is selected by default. Choose **Published v1** to return to the shared results. Local text may be sensitive, so keep the server on the loopback address.

## Optional LangSmith datasets

Benchmark runs stay local. Even when the environment contains a LangSmith API key or tracing flag, RAGBench requires an explicit `--upload` to sync examples. Preview the payload without the SDK, credentials or original snapshots.

```sh
uv run --offline --locked python -m ragbench.langsmith_export
uv run --offline --locked python -m ragbench.langsmith_export --dataset regression
```

| Dataset | Uploaded example fields |
|---|---|
| `fixture` (default) | Three original Parcel Finch question IDs, questions, reference answers and answerability flags |
| `dev` | The 20 public development question IDs only |
| `regression` | The 20 public regression question IDs only |

The fixture covers express deliveries, a question requiring the dispatch guide and quarterly report, and a missing fuel cost. The exporter rejects holdout selection. It builds fresh examples from the selected dataset and never uploads a file supplied on the command line.

To sync the fixture, review the [LangSmith workspace usage and retention settings](https://docs.langchain.com/langsmith/usage-and-billing), set `LANGSMITH_API_KEY` in your shell environment and run the following commands. Keep the key out of source files, command arguments and Git.

```sh
uv sync --locked --extra langsmith
uv run --locked --extra langsmith python -m ragbench.langsmith_export --dataset fixture --upload
```

Each split has a separate versioned dataset name. The revision comes from the fictional examples or the frozen v1 manifest. The [exporter](src/ragbench/langsmith_export.py) uses the [LangSmith dataset API](https://docs.langchain.com/langsmith/manage-datasets-programmatically) to check existing examples and create only missing IDs. It stops on conflicting content. After a successful read-back, `runs/langsmith/` stores the dataset ID and example ID mapping locally. If a connection drops, retry the same command. Existing local benchmarks remain available throughout.

## Compare development runs

With the [four snapshots](#profile-the-expanded-corpus) and [tokenizer](#run-the-bm25-pilot) available, run both window sizes locally. Replace `DEV_RUN_ID` with the printed directory name beginning with `dev-`, without the `runs/` prefix.

```sh
uv run --offline --locked python -m ragbench.cli dev
uv run --offline --locked python -m ragbench.experiments DEV_RUN_ID
```

The first command saves the comparison, rankings, grades and per-question timings. The second rebuilds the chunk map from the frozen blocks, checks the saved grades and writes a filtered preview to `runs/DEV_RUN_ID/traces.json`. Neither command contacts LangSmith. Each question has a retrieval trace with search and grading steps. Times measure individual calls and exclude index construction. Use repeated warm runs to compare latency.

### Development results

Both windows use 30 tokens of overlap. Scores average over the same 16 answerable development questions. The other four have rankings and no grades.

| Metric | 180 tokens | 120 tokens |
|---|---:|---:|
| Recall@1 | 53.125% | 65.625% |
| Recall@5 | 96.875% | 87.5% |
| Complete@5 | 15/16 | 13/16 |
| MRR@5 | 0.8021 | 0.8229 |
| Recall@20 | 100% | 100% |
| Recall within 900 tokens | 96.875% | 96.875% |

For q011 the workplace-meal passage ranked third at 180 tokens and seventh at 120. For q039 the feed experiment evidence moved from fourth to thirteenth. Both chunk maps contained each labeled development passage intact. The top-five misses came from ranking. With a 900-token budget the smaller windows recovered q011 and both facts for q038, but still missed one fact for q039. The larger windows missed one fact for q038. Equal averages can therefore hide different failures.

### Optional LangSmith comparison

After checking the preview and [configuring the SDK and key](#optional-langsmith-datasets), use the same run ID to upload or resume.

```sh
uv run --locked --extra langsmith python -m ragbench.experiments DEV_RUN_ID --upload
```

This creates two experiments on the same versioned development dataset. It sends question IDs, ranked chunk IDs and scores, stage timings, retrieval metrics and configuration metadata. Original documents, question text, reference answers and review notes stay local. The command rebuilds the preview before each upload. It never reads the preview as upload input.

The exporter reads back traces and five feedback measures per scored question (Recall@5, Hit@5, Complete@5, MRR@5 and recall within 900 tokens). The locked SDK rounds feedback to four decimal places. Local scores and trace outputs retain full precision. A verified sync writes project and example IDs to `langsmith.json` in the run directory. After an interruption, retry the same command to fill missing records. Conflicting results stop verification.

In the [LangSmith comparison view](https://docs.langchain.com/langsmith/compare-experiment-results), select the two experiments ending in `bm25-180` and `bm25-120` for the same run. Open q011 and compare the search ranks and Recall@5 feedback. The local comparison and simulated uploads have been tested. Live workspace verification is pending.

## Compare lexical, dense and hybrid retrieval

BM25 led on this development set. All three methods reached 100% candidate Recall@20. The [full report](reports/retrieval-v1.md) shows which facts ranked below fifth, the cost of each method and the first matching ranks per question.

| Method | Recall@5 | Complete@5 | MRR@5 | Median query | p95 query |
|---|---:|---:|---:|---:|---:|
| BM25 | 96.875% | 15/16 | 0.8021 | 0.078 ms | 0.372 ms |
| MiniLM | 71.875% | 11/16 | 0.5542 | 10.956 ms | 17.296 ms |
| Hybrid | 93.750% | 14/16 | 0.7188 | 10.833 ms | 15.464 ms |

The [CPU benchmark](src/ragbench/benchmark.py) uses the same 180-token chunks and all 20 development questions for each method. The [four original snapshots](#profile-the-expanded-corpus) must be available. Install the optional dependencies and prepare the model once from the repository root.

```sh
uv sync --locked --extra dense
uv run --locked --extra dense python -m ragbench.benchmark --prepare
uv run --offline --locked --extra dense python -m ragbench.benchmark
```

Setup downloads [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) into the ignored `models/` directory. RAGBench checks the weights, tokenizer and configuration against pinned SHA-256 digests. Only the preparation step downloads model files. Normal runs use local inference and do not export to LangSmith.

- **BM25** scores keyword matches and returns up to 20 positive results.
- **MiniLM** embeds each passage and query as a normalized 384-dimensional float32 vector. NumPy computes exact cosine similarity against every passage. The encoder rejects overlong inputs.
- **Hybrid** runs both searches for each request. Each candidate earns `1 / (60 + rank)` from each list it appears in. Ranks start at one, ties break by chunk ID and the best 20 survive. The runner replays fusion from the independent rankings to verify the result.

Open `runs/retrieval-<timestamp>/comparison.md` for the paired scores, question IDs, first matching ranks and costs. The report distinguishes facts at ranks 6–20 from those absent from the pool. The latter require changing the candidate set before a reranker can recover them.

Each method runs in a fresh CPU process with one compute thread and batch size one. One first query warms the index. The same five seeded shuffles then give 100 measured requests per method. Query time includes encoding, search and any fusion. Loading, initial passage embedding, index construction, disk writes and grading are outside the warm timings. The four unanswerable queries count toward timing only.

The manifest pins the inputs and records machine details. Each method saves its index, rankings, grades, request timings and summary statistics. Peak memory covers the entire worker process. Index sizes exclude the shared chunk file and model weights. Timings describe this machine and repeated requests on the same 20 questions.

## Reproduce the BM25 baseline

The v1 reference uses 180-token chunks, 30 tokens of prose overlap and the [BM25 comparison rules](#comparison-rules). Two CPU runs produced byte-identical chunk maps, ranked IDs, BM25 scores and grades. Each run searched 86 chunks for 20 regression questions. The four unanswerable questions have rankings and no retrieval grades.

| Metric | All 16 answerable questions | 4 requiring multiple facts |
|---|---:|---:|
| Evidence Recall@5 | 87.50% | 75% |
| Hit Rate@5 | 93.75% | 100% |
| Complete@5 | 81.25% | 50% |
| MRR@5 | 0.6844 | 0.7083 |
| Candidate Recall@20 | 100% | 100% |
| Recall within 900 tokens | 87.50% | 75% |

BM25 found at least one fact for 15 of 16 questions in the top five. It found every required fact for 13. For q041, the evidence from the feed article ranked third and the ETA definition ranked eighth. That earns half credit for evidence recall at five. The other incomplete cases were q035 (one fact at rank eight) and q032 (first hit at rank eleven). All three had complete evidence in the top 20. These results measure retrieval on a small fixed set. Answer quality and abstention are separate evaluations.

**Replay the scores** using only the files in Git. The [replay test](tests/test_reference.py) checks the saved ranges against the public evidence labels and recomputes per-question and aggregate metrics.

```sh
uv run --offline --locked pytest -q tests/test_reference.py
```

**Rebuild the rankings** with the [four original snapshots](#profile-the-expanded-corpus) and the [cached tokenizer](#run-the-bm25-pilot).

```sh
uv run --offline --locked python -m ragbench.cli baseline
```

The command checks the snapshots and public labels, then rebuilds the chunks and index twice. Local files stay in `runs/baseline-<timestamp>/first/` and `repeat/`. A mismatch stops the command before it creates `verified/`. The command never replaces the committed reference.

The [reference manifest](baselines/bm25-v1/manifest.json) records the source commit, input hashes, environment, scoring version, settings and aggregate scores. Compare its `artifacts_sha256` values with the new `verified/manifest.json` to check exact reproduction. The [chunk map](baselines/bm25-v1/chunks.jsonl) contains token counts and source offsets. Each [result](baselines/bm25-v1/results.jsonl) lists ranked IDs with raw scores, first matching ranks in evidence-group order and retrieval metrics. Document text and answer descriptions stay out of these files.

## Run the BM25 pilot

The benchmark requires the [exact pilot snapshots](#pilot-sources). Once they are in place, cache the pinned MiniLM tokenizer with the first command. It checks the downloaded JSON against a SHA-256 digest. No model weights are required. The second command runs offline.

```sh
uv run --locked python -m ragbench.cli prepare
uv run --offline --locked python -m ragbench.cli pilot
```

Each pilot run verifies and ingests the snapshots, checks the gold labels, builds both indexes and searches using only the question text. Open `runs/pilot-<timestamp>/comparison.md` for scores and first matching ranks. The run manifest records the settings and input hashes. Each size has its own chunk map, ranked IDs with BM25 scores and per-question grades. Use the passage IDs in `grades.json` to look up the original block and offsets in the evidence registry.

### First development results

| Metric | 180 tokens | 120 tokens |
|---|---:|---:|
| Chunks | 25 | 40 |
| Evidence Recall@1 | 68.75% | 81.25% |
| Evidence Recall@3 | 100% | 87.5% |
| Evidence Recall@5 | 100% | 100% |
| MRR@5 | 0.875 | 0.90625 |
| Recall under 900 tokens | 100% | 100% |

Both configurations found all required facts within five results on the eight answerable questions in `pilot-v1`. The other two questions have rankings but no retrieval scores. The sample is small and AI-reviewed. These figures measure evidence coverage on the development set and say nothing about final answer accuracy.

For q001 the first result containing the complete growth figure came from the first page of the release in both runs. It ranked second at 180 tokens and fourth at 120. For q003 the first match improved from second to first. An aggregate Recall@5 tie hides both changes.

### Comparison rules

- Split each PDF page and HTML document separately, using 30 WordPieces of overlap. Windows can start or end within a word. Each chunk retains its covered character ranges. Count repeated text against the 900-token budget and stop before the next whole chunk would exceed it.
- BM25S uses Lucene scoring with k1 = 1.5 and b = 0.75. The [lexical analyzer](src/ragbench/retrieval/lexical.py) case-folds terms, preserves signed decimals and removes a fixed list of common words. Return up to 20 positive matches with ties ordered by chunk ID.
- Credit a fact once when one returned chunk contains an entire acceptable passage. Never join partial spans from different chunks. Average scores across answerable queries with equal weight per query. `deltas.json` reports the 120-token score minus the 180-token score for each question.

## Pilot sources

The [manifest](data/manifest.json) records the public URLs, document IDs, retrieval dates, selected content and SHA-256 checksums. The original files stay local. The offline tests below use fictional data and run without these downloads.

| Source | Local snapshot | Selection |
|---|---|---|
| [Swiggy Q4 FY26 press release](https://www.swiggy.com/corporate/wp-content/uploads/2026/05/Press-release_Q4FY26.pdf) | `data/raw/q4_fy26_release.pdf` | Physical pages 1 and 2 |
| [Swiggy Bytes feed-ranking article](https://medium.com/swiggy-bytes/evolution-of-and-experiments-with-feed-ranking-at-swiggy-17204769e79f) | `data/raw/feed_ranking.html` | Text inside the article element |

Save the PDF directly. For Medium, open the public page in a browser and use **Save as → Webpage, complete**. Keep the HTML file for text extraction. The browser’s companion assets are unnecessary. From the project root, verify the files offline.

```sh
uv run --offline --locked python -m ragbench.verify_sources
```

The command exits with a failure if either file is missing, unreadable or changed. It never downloads or overwrites files. Browser-generated HTML can change between saves even if the article reads the same. For identical runs, reuse the original snapshots. Treat different bytes as a new snapshot and review the content before updating the manifest.

## Profile the expanded corpus

The manifest's `pilot_ids` keeps the original two-document benchmark reproducible. The `expand` command uses all four snapshots. Save these additional sources using the same PDF and browser download steps.

| Source | Local snapshot | Scope |
|---|---|---|
| [Shareholders’ letter](https://www.swiggy.com/corporate/wp-content/uploads/2026/05/Q4-FY2026-Shareholder-letter.pdf) | `data/raw/q4_fy26_letter.pdf` | Physical pages 1–10, including seven text tables on pages 5–9 |
| [Regional consistency of delivery ETA](https://medium.com/swiggy-bytes/solving-regional-consistency-of-delivery-eta-with-a-deep-probabilistic-framework-8d82d6abdf41) | `data/raw/delivery_eta.html` | Article text from the title through references |

With the tokenizer already cached, run the following from the repository root.

```sh
uv run --offline --locked python -m ragbench.cli expand
```

The command verifies all four files and writes `blocks.jsonl`, `blocks.meta.json` and `profile.json` under `data/processed/expanded/`. It leaves the pilot blocks and labels untouched. The profile counts whitespace-separated terms containing at least one letter or digit, including repeated table context.

| Source | Blocks | Words | 180-token chunks | 120-token chunks |
|---|---:|---:|---:|---:|
| Press release | 23 | 890 | 10 | 15 |
| Feed ranking | 44 | 1,629 | 15 | 25 |
| Shareholders’ letter | 81 | 2,210 | 38 | 53 |
| Delivery ETA | 86 | 2,427 | 23 | 39 |
| **Total** | **234** | **7,156** | **86** | **132** |

For the 180-token index, 9 of 10 pilot questions produced more than 20 positive BM25 matches. All 10 did for the 120-token index. A top-20 cutoff therefore removes candidates for most queries. This supports keeping the corpus at four sources. Positive scores measure keyword matches only.

### Table extraction and limits

The letter uses single-column prose and multi-column tables. The manifest records the reviewed vertical bounds and section of each table. The parser reads rows top to bottom, pairs cells left to right with quarter headers, and checks row counts and horizontal alignment. Each record retains the label, unit, signed values, physical page, row, header and cell coordinates. Growth rows carry the parent metric. Table regions are excluded from prose.

Table chunks pack complete rows from one table without overlap. Oversized rows fail explicitly. Prose windows use the requested overlap in source tokens and are recounted independently to handle WordPiece boundaries. The image-only cover, metric cards, charts and article figures are excluded. Other layouts will need separate review.

## Check the v1 golden dataset

After running `expand`, validate the [public questions](data/gold/v1/questions.jsonl) and [evidence](data/gold/v1/evidence.jsonl) against the extracted blocks.

```sh
uv run --offline --locked python -m ragbench.gold --expanded
```

| Split | Answerable | Unanswerable | Use |
|---|---:|---:|---|
| Development | 16 | 4 | Tune retrieval, including all ten pilot questions |
| Regression | 16 | 4 | Check changes against the same reference |
| Private holdout | 8 | 2 | Evaluate once after the design is frozen |

The 50 questions include 10 factual, 10 numerical, 8 semantic, 7 technical, 5 cross-document and 10 unanswerable cases. Codex performed a second source review. Human review is still pending. Each negative records what was searched and what the sources leave out.

The public check verifies 58 evidence spans. For example, q001 accepts three passages from the release and three from the letter for the same fact. Any one earns full credit. For q038 the restaurant network size comes from the release and the monthly transacting partner count comes from the letter. Both facts are required.

The [split manifest](data/gold/v1/splits.json) pins question IDs, file checksums and the scoring version. The [corpus record](data/gold/v1/corpus.json) pins all 234 blocks. A change to any source or label requires review before publishing a new version. Keep related questions in the same split.

The private questions and evidence live only in `data/gold/v1/holdout/`. Git stores their IDs and file checksums. Keep a separate private backup because cloning the repository cannot restore them. For a dataset audit only, adding `--include-holdout` to the validation command checks all 70 spans and verifies family separation across all three splits. It performs no retrieval or scoring. Routine checks and CI use public labels only.

## Extract the pilot text

After saving both snapshots, run the following from the repository root.

```sh
uv run --offline --locked python -m ragbench.ingest
```

The command verifies the source hashes, then writes two local files under `data/processed/`.

- `blocks.jsonl` contains one record per text block in document order. Each has a document ID, block ID, position, kind, normalized text, text checksum and source locator.
- `blocks.meta.json` records the source settings, parser versions, block count and checksum of the complete JSONL file.

### Trace a passage back to its source

| Example block | How to locate the original |
|---|---|
| `q4_fy26_release:p1-b2` | Open physical PDF page 1 and look at its second block. The bounding box uses PDF points in left, top, right, bottom order measured from the top left. Pass it directly to `pdfplumber`'s `page.crop()`. |
| `feed_ranking:e14` | In the saved article, look up the locator's HTML anchor ID. The fallback is the 14th heading, paragraph or list item counted together in original document order before filtering, starting at 1. |

The pilot PDF reader joins wrapped lines and separates bullets. The reviewed `footer_top` cutoff excludes the repeated corporate footer. Table extraction is enabled only for explicitly marked regions in the expanded corpus.

For the saved Medium page, the manifest selects author content, excludes page controls and requires at least 1,000 body characters to catch truncated downloads. The reader treats fully bold paragraphs as section headings and skips captions and image-only material. Questions must be supported by extracted text.

IDs describe locations within a frozen snapshot. Before reusing labels after a source or parser change, compare the block text hashes. Later evidence offsets will refer to the stored text, which has whitespace runs replaced by single spaces.

## Check the pilot questions

The [question set](data/gold/questions.jsonl) contains eight answerable questions and two unanswerable ones. All ten are for development. Codex checked the labels against the two local sources in a second pass. The review fields identify this as an AI review. Human review is still outstanding.

After ingestion, check the labels against the exact pilot snapshot.

```sh
uv run --offline --locked python -m ragbench.gold
```

The [corpus record](data/gold/corpus.json) pins the complete block file by checksum. Even a change outside a labeled passage could make an unanswerable question answerable. Review the labels before accepting a new snapshot. A fresh clone without local sources can still run pytest to check the committed records and exercise the validator on synthetic blocks.

- Each question has an ID, category, fact family, split, expected answer and review notes. A numerical answer includes its unit and period. For explanations, the group descriptions list the required answer points.
- Each group represents one required fact. Any one of its listed passages is sufficient. For example, q001 has three alternatives for the same fact. For q008, a complete answer needs both the model and the similarity measure.
- The [evidence registry](data/gold/evidence.jsonl) links each passage to a document and block. Read its text with `block["text"][start:end]` using zero-based character offsets and an exclusive end. The block supplies the original page or HTML location. The validator checks the span checksum.
- Negatives have a null answer, no evidence groups and a note documenting the search. They are unanswerable only within this snapshot.

Keep reference answers, evidence groups and review notes out of retrieval inputs. The retriever should see only question text and the document index.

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
| `data/gold/` | Pilot labels and the versioned `v1/` benchmark. Keep private labels under `data/gold/v1/holdout/`. |
| `baselines/bm25-v1/` | Committed regression reference with scores and chunk locations |
| `runs/` | Local experiment outputs |

Git ignores raw and processed documents, holdout files, model caches, local runs and environment secrets. Review staged files before committing new datasets.
