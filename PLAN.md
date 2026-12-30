# RAGBench — Automated RAG Evaluation & Regression Testing Platform

**Hybrid implementation plan** · [Eight-phase task checklist](TASKS.md)

**Core question** — When a retrieval change finds better evidence, does the LLM use it to produce a correct, grounded answer that addresses the question? Measure each step separately so a failure can be traced to the parser, retriever, context selection or generator.

| Responsibility | Implementation |
|---|---|
| Reproducible benchmark | Local Python owns the frozen corpus, golden JSONL, retrieval strategies, scoring rules, run files, baselines and GitHub Actions decisions. |
| Experiment tracking | Integrate the LangSmith Python SDK for traces, side-by-side run comparison, evaluator feedback and failure inspection. Cloud export is opt-in. |
| Generation and judging | Use a local model through Ollama by default. Version the generator prompt and judge rubrics in Git. Run judges locally and attach their results to LangSmith experiments when enabled. |

This division of work is independent of **hybrid search**, the separate experiment that combines BM25 and dense retrieval.

The [repository](https://github.com/Niranjan0524/RAGBench) contained no implementation at initial inspection. All proposed sizes, thresholds and estimates are provisional. No results have been measured.

## 1. Scope and first deliverable

Start with **two sources, ten reviewed questions, fixed windows and BM25**. Run a second window size against the same questions. Save ranked evidence, metrics and a query-by-query comparison. Repeating the same run should give identical rankings and quality scores. Prove that a deliberately degraded result triggers the comparison test.

Then grow to four sources and roughly 50 questions. Test whether dense search helps paraphrases, whether hybrid search preserves exact matches, and whether a cross-encoder earns its latency. Keep the simplest configuration that meets the agreed quality and resource goals. A negative experiment is useful if the failures are explained.

The full release adds a controlled generation experiment and three answer evaluations. Use LangSmith as the first experiment viewer and retain a local Markdown report. Defer the chatbot, a dedicated dashboard, hosted inference and model training.

## 2. Corpus selection and source checks

Checked the [reports catalogue](https://www.swiggy.com/corporate/investor-relations/reports-and-publications/), [financial results](https://www.swiggy.com/corporate/investor-relations/financial-results/) and [Swiggy Bytes](https://medium.com/swiggy-bytes). These checks establish availability at review time. Extraction quality still needs a visual check during ingestion.

| Source | What was verified | Proposed use |
|---|---|---|
| [Q4 FY26 press release](https://www.swiggy.com/corporate/wp-content/uploads/2026/05/Press-release_Q4FY26.pdf) | Two-page PDF, text readable | Pilot. Both pages for exact names, segment, quarter and unit tests. |
| [Feed ranking experiments](https://medium.com/swiggy-bytes/evolution-of-and-experiments-with-feed-ranking-at-swiggy-17204769e79f) | HTML article text readable, including ranking metrics | Pilot. Technical vocabulary and paraphrases. |
| [Q4 FY26 shareholder letter](https://www.swiggy.com/corporate/wp-content/uploads/2026/05/Q4-FY2026-Shareholder-letter.pdf) | 42-page PDF, narrative and quarterly tables readable in the opening pages | Add PDF pages 1–10 only. Repeated facts and similar period columns create realistic distractors. |
| [Delivery ETA consistency](https://medium.com/swiggy-bytes/solving-regional-consistency-of-delivery-eta-with-a-deep-probabilistic-framework-8d82d6abdf41) | HTML article text readable, including metric definitions | Add a second technical domain for explanation and comparison questions. |
| [FY 2024–25 report](https://www.swiggy.com/corporate/wp-content/uploads/2025/07/Swiggy-Annual-Report-FY-2024-25.pdf), [FY 2025–26 report](https://www.swiggy.com/corporate/wp-content/uploads/2026/07/annual-report-2025-26.pdf) and [final IPO prospectus](https://www.swiggy.com/corporate/wp-content/uploads/2025/01/Swiggy-Limited-Prospectus-Final-filing-version-1.pdf) | All listed by Swiggy. Each returned HTTP 200 with PDF headers. The reader could not inspect the full files. | Defer. If year confusion is too easy, select matching sections from both years after visual review. Keep the prospectus for a later stress test. |
| [Refund and cancellation](https://www.swiggy.com/refund-policy) and [terms](https://www.swiggy.com/terms-and-conditions) | Page titles resolved, direct text extraction returned empty bodies | Defer until a dated, readable snapshot can be captured and checked. Never index an empty page. |
| [Graph recommendations](https://medium.com/swiggy-bytes/enhancing-food-recommendations-using-graph-methods-part-1-344dd489b74d) and [Instamart search](https://medium.com/swiggy-bytes/search-that-gets-you-inside-instamarts-llm-powered-search-b95b6a93ed60) | Article text readable | Reserve if the initial sources cannot support enough distinct questions. |

**Target v1** — 12 PDF pages and two article bodies. Count extracted words, tables and chunks after parsing. If the whole corpus fits in the candidate pool, expand with one reserve article before freezing v1. Prefer fewer defensible questions to padding the set with paraphrases. Treat each later corpus expansion as a new benchmark version and recheck negatives and alternate evidence.

## 3. Architecture and data flow

```text
Frozen sources → checked blocks → chunk map → lexical / dense indexes
                                                       ↓
Question → retrieve → optional fusion and reranking → saved rankings
                                                       ├─→ evidence scoring
                                                       └─→ context selection → LLM
                                                                             ↓
                                                       saved context + cited answer
                                                                             ↓
                                                         three answer evaluations

Local run files → paired comparison → Markdown report + GitHub Actions
Selected runs   → LangSmith adapter → traces + comparisons + evaluator feedback
```

Retrieval receives the question and index. Generation receives the question and selected text with source IDs. Only evaluators can read gold labels. Join artifacts by run ID and question ID so a judge can rescore saved answers without repeating generation. A LangSmith outage must leave the local report usable.

### Preserve evidence before chunking

1. **Snapshot once.** Record a stable document ID, title, canonical URL, retrieval date, format, selected pages or sections, local filename and SHA-256 of the downloaded bytes. Keep raw files local. Record parser versions, extraction settings, manual corrections and a digest of the ordered normalized blocks. Never refetch live pages during evaluation.
2. **Read PDFs by page.** Use [pdfplumber](https://github.com/jsvine/pdfplumber) for words, bounding boxes and tables. Store the one-based physical PDF page and printed label separately. Inspect a sample of each layout. For multiple columns, split by observed gutters, read each column top to bottom, and handle spanning headings separately. Remove repeated headers and footers only after inspection.
3. **Handle tables explicitly.** Exclude table regions from prose. Represent each record with table title, segment, row label, period, value, sign, scale and unit. Preserve page, table, row and column coordinates. Carry over verified multi-level headers. Compare every labeled cell with the rendered page. For a broken table, use a small reviewed transcription linked to the original cells or exclude it and document the omission. Defer OCR until an essential scanned page requires it.
4. **Read HTML by article.** Keep heading paths, paragraph and list order, canonical URL and block ordinal. Strip navigation, promotions and comments. Record figure exclusions. Reject login shells, empty bodies and suspiciously short extracts. Use a manually saved readable copy where permitted if automated parsing fails.
5. **Freeze canonical blocks.** Assign each block a document ID, locator, normalized text and text digest. Define evidence spans with zero-based, half-open character offsets in that text. Keep a mapping back to page boxes or HTML paragraphs. A chunk carries all contributing block ranges. A parser change that shifts offsets requires label validation and a new snapshot if content changes.
6. **Build reproducibly.** Cache chunks by block digest and chunker config, then indexes by chunk digest, tokenizer, model revision and retrieval settings. Save a run manifest with Git commit, dependency lock digest, corpus and label versions, split, complete configuration, model revisions, seed, device and runtime details. Rebuild stale caches.

## 4. Golden dataset

Use one JSON object per question in JSONL, validated with Pydantic. Keep a small evidence registry keyed by stable passage IDs. Each passage resolves to a document ID, source locator, block ID, start and end offsets, and a digest of the exact supporting text. For tables the passage must include the row and column context needed to interpret the value. Resolve the URL through the manifest. Chunk IDs are specific to a run and never serve as gold labels.

**Example record for review.** The [release, PDF page 1](https://www.swiggy.com/corporate/wp-content/uploads/2026/05/Press-release_Q4FY26.pdf#page=1) and [letter, PDF page 2](https://www.swiggy.com/corporate/wp-content/uploads/2026/05/Q4-FY2026-Shareholder-letter.pdf#page=2) both support this fact. The passage IDs below illustrate the schema. Bind them to checked spans and look for further valid occurrences before accepting the record.

```json
{
  "id": "q001",
  "corpus_version": "v1",
  "family_id": "food-gov-growth-q4-fy26",
  "split": "dev",
  "category": "numerical",
  "tags": ["quarter", "percentage"],
  "question": "By what percentage did Swiggy Food Delivery GOV grow year over year in Q4 FY26?",
  "answerable": true,
  "expected_answer": {"value": 22.6, "unit": "percent", "period": "Q4 FY26"},
  "evidence_groups": [
    {"fact": "food_gov_yoy", "any_of": ["release-p1-food-growth", "letter-p2-food-growth"]}
  ],
  "review": {"status": "draft", "reviewer": null, "date": null, "notes": ""}
}
```

- **One group per required fact.** Any listed passage can satisfy that group. A result counts if its source ranges cover the full minimal passage. Repeated hits on the same fact earn no extra credit. Keep each passage independently sufficient for its fact. Split genuinely separate requirements into separate groups.
- **Multiple documents.** Require all groups for complete coverage. For a comparison across two sources, specify one group per source and restrict its alternatives accordingly. A repeated statistic like the example above is one fact with alternatives. If chunking cuts a fact in half, report a boundary failure. Track combined coverage across chunks separately if this becomes common.
- **Answer fields.** Allow a text answer with accepted aliases or a numerical answer with unit, period and optional rounding tolerance. Store the derivation for computed answers and label every operand. For explanations, write a short checklist of required answer points aligned with evidence groups. Keep answers and checklists out of the index and generator prompt.
- **Unanswerable within this snapshot.** Require a null answer, empty groups and a review note describing what was checked. Use plausible near misses such as an absent period or breakdown. Search synonyms and inspect likely sources before accepting. Exclude ambiguous questions.

### Sampling and review

Target 10 factual, 10 numerical, 8 semantic paraphrases, 7 technical, 5 genuinely multi-document and 10 unanswerable questions. Assign one primary category and add overlapping tags such as table, acronym or confusing year. Adjust counts if evidence is weak.

Use about **20 development / 20 regression / 10 final holdout** questions with roughly 20% negatives in each. Keep related facts, template variants and paraphrases in one split. The pilot belongs to development. Balance sources and categories where possible. Freeze the split manifest before tuning.

Write natural questions without copying long source phrases. In a second pass, answer from the source without looking at the draft answer. Check every locator, unit, year and alternative. Ask a peer to review ambiguous cases if available. Record who checked each item and when. Only verified items may be scored. If a system finds valid unlabeled evidence, adjudicate it, version the labels and rescore both runs.

Tune on development only. Treat the visible regression set as a recurring engineering check. Keep the final questions out of tuning, CI and dashboard inspection until the design is frozen. Report final results once with sample counts. With so few examples, conclusions are specific to this corpus.

## 5. Controlled retrieval experiments

**Default chunks.** Use fixed windows of 180 WordPiece tokens with 30 tokens of overlap, bounded by document and PDF page. Use the same pinned MiniLM tokenizer with offset mapping for every method, including BM25. Keep table records intact, repeat their headers and split oversized rows by period. Count headings and special tokens against the encoder limit. Log overflows and reject silent truncation. The [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) specifies 384 dimensions and truncation beyond 256 word pieces by default.

| Run | Change | Compare with | Question |
|---|---|---|---|
| A | Fixed chunks, [BM25S](https://github.com/xhluca/bm25s) Lucene variant, k1 = 1.5, b = 0.75 | Reference | How far do lexical matches get us on terms and numbers? |
| A-small | 120 tokens, same overlap and BM25 settings | A | Do narrower windows lose essential context? |
| B | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), normalized float32 embeddings and exact NumPy dot products | A | Does semantic similarity help differently worded questions? |
| C | Fuse A and B with reciprocal rank fusion (RRF) | A and B | Does combining the two recover complementary misses? |
| D | Rescore C's top 20 with [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | C on those same 20 | Does a joint query-passage model move evidence nearer the top? |
| E, optional | Pack complete sentences within sections up to the same cap | A with matching overlap policy | Are boundary errors frequent enough to justify smarter splitting? |

For BM25, lowercase and preserve decimal values, period identifiers and domain abbreviations. Pin tokenization and stopword rules. For C, take up to 20 unique chunks per ranker. Sum `1 / (60 + rank)` over lists containing each chunk using one-based ranks. A missing item contributes zero. Keep the best 20 after fusion. RRF avoids treating cosine and BM25 scores as directly comparable. Use ascending chunk ID to break ties throughout. Record the extra work of searching both indexes.

**Controls.** Freeze queries, evidence, source text, preprocessing, cutoffs, tie policy and hardware within each comparison. Reuse the identical chunk map for A through D. Keep exact duplicate IDs out of the results, but leave overlapping chunks visible since they consume ranking slots. When comparing chunkers, report both top-K and coverage under a shared 900-token context budget, taking whole chunks in rank order until the next would overflow. Include repeated text in the cost.

Run E only after inspecting boundary misses. Compare sentence packing with fixed windows at zero overlap in both arms if necessary. If it still merges unrelated topics, try splitting on adjacent sentence embedding similarity drops with the same size cap. Tune the threshold on development only. This isolates the value of semantic splitting from the simpler effect of respecting sentence boundaries.

## 6. Evaluation and cost

### Retrieval quality

Score raw rankings on **answerable queries** at K = 1, 3 and 5. Use macro averages so each question has equal weight. Define G as the number of required evidence groups and H(K) as the number satisfied by the first K results. Record first-hit rank r, starting at 1.

| Metric | Per-query calculation | Interpretation |
|---|---|---|
| **Evidence Recall@5** (primary) | H(5) / G | Fraction of facts available to answer the question |
| Hit Rate@K | 1 if H(K) > 0, else 0 | Was any useful passage found? |
| Complete@K | 1 if H(K) = G, else 0 | Could the retrieved evidence support the entire answer? |
| MRR@5 | 1 / r if r ≤ 5, else 0, averaged across queries | How early does the first useful passage appear? |
| Candidate Recall@20 | H(20) / G before reranking | Upper bound on what a reranker can recover from that pool |

For a synthetic two-fact question with hits on fact A at ranks 2 and 3 and fact B at rank 5, Recall@3 is 0.5, Hit@3 is 1, Complete@3 is 0 and reciprocal rank is 0.5. At rank 5 both facts are covered. Single-fact questions make recall, hit and complete identical at a given K. Always show the multi-fact slice separately.

**Unanswerable queries.** Inspect returned passages separately. A nearest match alone cannot establish answerability. Measure the generator’s abstention on these questions in phase 6. A separate retriever score threshold is a later experiment if enough negatives become available.

**Paired analysis.** Join results by question ID. Show baseline, candidate, absolute delta, wins/ties/losses, newly missed IDs and counts per source, category and tag. Inspect both gains and losses. For a larger set, bootstrap paired differences by question family with a fixed seed. Avoid significance claims from tiny slices.

**Measure the actual work.** Separate parsing, embedding, index build, model load and cold start from warm query time. On the same CPU with fixed thread count and batch size one, warm each model, then run five seeded, shuffled passes. Time query encoding, search, fusion and reranking with a monotonic clock. Report end-to-end p50/p95 across warm requests, sample count, peak process memory, index bytes, number of encoded passages and reranked pairs. Disable query-result caches. Report machine details and note that repeated timings do not increase the number of independent questions. Compare quality gains with added milliseconds and memory. No paid inference is required.

### Controlled answer generation

Begin with BM25 and the strongest development challenger. Replay saved rankings using a single local instruction model that fits the available hardware. Select and pin its exact digest after a short development smoke test. Hold the prompt, model, decoding settings, output limit and context policy fixed across retrieval arms. Compare generator changes separately by replaying identical saved contexts.

Pack at most five whole chunks in rank order under the same 900-token evidence budget as the retrieval comparison. Include source labels in the budget and verify the full prompt plus output allowance fits the generator’s context window. Record exactly what the model received. Recompute evidence coverage for those passages so we can identify a fact lost during packing.

Ask for a short answer, cited chunk IDs and an explicit abstention flag when evidence is insufficient. Validate citations against the supplied IDs. Record model and prompt versions, answer, citations, abstention, timings, token counts when available and execution errors. Measure generation and grading time separately from retrieval. A timeout is a failed request, never an abstention.

### Three independent answer scores

Use the [LangSmith RAG evaluation guide](https://docs.langchain.com/langsmith/evaluate-rag-tutorial) as a reference for evaluator inputs. Define each rubric locally. Avoid blending the four dimensions into a single score.

| Dimension | Inputs | Rule |
|---|---|---|
| Answer correctness | Question, generated answer, reviewed reference and required points | Check normalized aliases or numerical value, sign, unit, period and declared tolerance in Python. For open answers, have a judge check all required points and contradictions. Pass only if all required points are correct. |
| Groundedness | Generated claims and **exact context sent to the generator** | Break the response into factual claims. Record supporting chunk IDs or mark each claim unsupported or contradicted. Score supported claims divided by all factual claims. Separately flag missing or misleading citations. |
| Answer relevancy | Question and generated answer | Judge whether the answer directly addresses all requested parts. A direct answer can be relevant even when the number is wrong. Record pass/fail and a short reason. |

**Denominators.** Report correctness and relevancy pass rates over answerable questions with completed responses, counting abstentions as failures. Average groundedness per response with factual claims. Mark claim-free answers as inapplicable and show the eligible count. For unanswerable items, report false answers divided by completed negatives. For answerable items, report abstentions divided by completed positives. Show totals, failures and missing grades for every arm. Compare only matched graded questions and flag incomplete runs.

**Judge reliability.** Use a versioned rubric and structured output. Prefer a separate local judge model if feasible. Hide the strategy name and withhold the reference from relevance and grounding judges. Calibrate on manually graded development examples, including a correct guess without evidence, a supported answer about the wrong period and an irrelevant answer. Repeat grading three times on a small fixed development subset, report disagreement and inspect exceptions. Record the model digest, prompt hash and settings. If the judge is unreliable, use human review for the disputed cases and report the automated and reviewed results separately.

## 7. Regression policy and GitHub Actions

Keep two concepts separate. **A** is the permanent scientific reference. The **accepted baseline** is a versioned run of the configuration currently protected by CI. Start with A. An experimental run does not automatically replace it.

1. **Establish a baseline.** On a reviewed commit, run the frozen regression set twice on CPU and verify identical rankings and metrics. Store a compact manifest, ranked IDs, per-question scores and aggregate results under `baselines/`. Keep the source commit, label and corpus digests, evaluator version, split, cutoffs, environment and approved configuration. Exclude document bodies, answer text and local paths from public artifacts.
2. **On pull requests**, run unit tests plus an offline end-to-end test using a tiny self-authored fixture with a table, similar numbers and a multi-source case. Run the real BM25 regression job when a permitted frozen input bundle is available. Prefer a versioned, checksum-verified bundle of normalized blocks and questions if redistribution is allowed. Otherwise run it on a trusted local machine against the same snapshots, and label hosted CI as fixture-only. Never silently substitute the fixture for a required full run. Do not expose credentials to PR code.
3. **Run the candidate** from the PR with the locked environment and same reference inputs. Read baseline and policy from the trusted base revision. Use the base comparison logic to score both saved rankings against the same labels and chunk maps. Keep the candidate's own map if its chunker changed. Save full configuration differences. Cache pinned model files for full neural experiments on manual dispatch or a scheduled run when inputs are available. Once a neural system is promoted, its real check must run before release.
4. **Validate before comparing.** Reject duplicate or missing query IDs, unresolved evidence, invalid ranks, non-finite metrics, mismatched corpus, labels, split, scoring rules or cutoffs. Treat these as invalid runs. If inputs or scoring change intentionally, rerun the accepted implementation and candidate on the new protocol and review a new baseline separately. Never compare across benchmark versions.
5. **Publish the decision.** Write a Markdown job summary with counts, deltas, failed conditions and changed query IDs. Use [GitHub Actions artifacts](https://docs.github.com/en/actions/tutorials/store-and-share-data) to retain sanitized run manifests, per-query JSONL, ranked IDs, comparison and timing report for 14 days, even on failure. Exit nonzero on invalid input or a blocking regression. Keep the durable baseline in Git so artifact expiry cannot change the reference.

### Two kinds of checks

- **Blocking on pull requests** — deterministic retrieval thresholds, input validation and offline tests of generation contracts, citation validation and scoring with fixed model responses. Require neither a LangSmith key nor a live LLM.
- **Advisory on trusted runs** — replay baseline and candidate with the same generator and judge settings. Report per-question correctness, groundedness, relevancy, abstention, errors and timing deltas. Flag differing prompt or model revisions explicitly. Treat live model scores as advisory even when a numerical answer is scored deterministically. A missing judge result or a failed export must be visible separately from quality.

### Suggested initial thresholds

Compute Δ = candidate − baseline on unrounded values. These are provisional policy choices to test on development runs before enabling the gate.

| Condition | Action |
|---|---|
| Evidence Recall@5 drops by **more than 0.05 absolute**, or MRR@5 by **more than 0.05 absolute** | Fail. Exactly 0.05 is allowed, subject to the next rule. |
| Any previously complete multi-document regression question loses full coverage at 5 | Fail and show the missing fact. Aggregate gains can conceal this loss. |
| Other newly missed queries, category drops or p95 increase above 25% on comparable hardware | Warn and list affected IDs or measurements. Timings on shared runners are informational. |
| Required inputs are missing or incompatible | Fail as an invalid run and explain what must be rebuilt. |

With 16 answerable regression questions, one full single-fact loss with no offsetting gains costs 1/16 = 0.0625. That is enough to fail. Show the raw counts so reviewers understand this sensitivity. Validate the policy against identical runs and deliberate test degradations. Promote a new baseline only in a reviewed change with a linked run, an explanation of losses and a cost comparison. Keep the previous version available in Git.

## 8. Stack and interface

| Decision | Reason and trade-off |
|---|---|
| Python 3.11, uv lockfile, argparse, TOML experiment files, Pydantic and pytest | Small CLI with explicit inputs. Lock transitive dependencies and model revisions separately. Python functions suffice for orchestration, fusion, metrics and comparisons. LangChain adds little to the experiment controls. |
| pdfplumber, Beautiful Soup and a pinned Hugging Face tokenizer | Keep extraction inspectable. The tokenizer supplies source offsets and makes chunk budgets comparable before dense retrieval is introduced. Cache it locally for offline runs. |
| BM25S, NumPy, then Sentence Transformers with CPU PyTorch | Use tested implementations for ranking and neural inference. Exact search avoids approximate-index tuning. MiniLM is a small English baseline. Treat finance terminology and precise numerical distinctions as open questions. |
| NumPy files plus a JSONL chunk map | Easy to rebuild and inspect. Consider FAISS only if measured search latency warrants indexing. Chroma adds persistence features we do not yet need. PostgreSQL with pgvector becomes useful for shared mutable data and SQL filtering. |
| Ollama and locally defined evaluators | Keep generation and grading separate. Use simple Python rules where answers are structured. Defer RAGAS and DeepEval while the three rubrics remain manageable. |
| LangSmith Python SDK plus local Markdown and JSONL | Use hosted experiment comparison and trace inspection without a LangChain dependency. Keep every result reproducible from saved local inputs. |

### LangSmith integration

1. **Create a versioned experiment dataset.** Local JSONL is authoritative. Start with the original synthetic fixture. For permitted development and regression examples, map stable question IDs to hosted example IDs and reuse the mapping across runs. Keep splits separate and the holdout local. Version the mapping when questions or evidence change.
2. **Trace a question.** Use one root trace per question and child steps for search, fusion, reranking, context selection, generation and grading where applicable. Tag the run with local run ID, Git revision, dataset version and configuration. Attach local per-question scores and judge feedback to the corresponding examples. Keep missing grades distinct from zeros.
3. **Compare runs.** Use [LangSmith’s comparison view](https://docs.langchain.com/langsmith/compare-experiment-results) to inspect changed questions and timings. Confirm the hosted scores agree with the local report. Follow a trace from candidate ranks to supplied context and cited answer. If the required evidence reached the generator, review how the answer used it.
4. **Control data and cost.** Keep credentials in environment variables. Turn export off by default. Allow only selected fields, using IDs, scores and timings by default. Use original fixture text for a full demonstration. Keep raw documents, private labels and unrestricted prompt or answer text out of traces. Check the [usage and retention settings](https://docs.langchain.com/langsmith/usage-and-billing) before enabling uploads. Buffer local results first and make retries safe against duplicate examples.

Defer Streamlit unless a missing evidence view justifies it. Add FastAPI only if another client needs a service.

## 9. Proposed repository layout

```text
RAGBench/
├── PLAN.md
├── TASKS.md
├── README.md                      # Reproduction instructions and limitations
├── pyproject.toml
├── uv.lock
├── configs/                       # Named experiments and comparison policy
├── data/
│   ├── manifest.json              # Sources, scope and digests
│   ├── gold/                      # Evidence registry, questions and splits
│   ├── raw/                       # Local snapshots, ignored
│   └── processed/                 # Blocks, chunk maps and indexes, ignored
├── src/ragbench/
│   ├── cli.py                     # Stage entry points
│   ├── schemas.py                 # File contracts and validation
│   ├── ingest.py                  # PDF and HTML extraction
│   ├── chunking.py
│   ├── retrieval/                 # Lexical, dense, fusion and reranking
│   ├── evaluate.py                # Evidence matching and retrieval metrics
│   ├── generate.py                # Context selection and local model calls
│   ├── answer_eval.py             # Correctness, groundedness and relevancy
│   ├── langsmith_export.py        # Opt-in tracing, examples and feedback
│   ├── compare.py                 # Paired differences and gate
│   └── runs.py                    # Manifests, timings and serialization
├── baselines/                     # Reviewed compact references
├── runs/                          # Local experiment output, ignored
├── tests/                         # Unit, integration and offline fixtures
├── prompts/                       # Versioned generator prompt and judge rubrics
└── .github/workflows/evaluate.yml
```

Keep holdout labels and credentials outside the public tree. Split modules only when multiple implementations justify it.

## 10. Implementation roadmap

Use [TASKS.md](TASKS.md) for individual checkboxes and exit tests. The pilot follows phase 1 and phase 2 on ten questions before expanding to the full benchmark. Estimates are focused work days and include manual review.

| Phase | Deliverable | Days |
|---|---|---|
| 1. Ingestion and golden dataset | Verify two pilot sources and ten questions first. After the pilot works, expand to four sources and about 50 reviewed questions, then freeze splits. | 4–6 |
| 2. Retrieval and scoring | Compare two BM25 windows, test evidence matching, reproduce rankings and save the frozen reference. | 2–3 |
| 3. LangSmith integration | Trace two pilot configurations and compare scores against local files. Demonstrate offline fallback. | 1–2 |
| 4. Retrieval experiments | Compare dense, hybrid and reranked results under controlled conditions. Choose a challenger on development data. | 3–5 |
| 5. Generation | Replay saved baseline and challenger contexts through a fixed local LLM. Capture citations and abstentions. | 1–2 |
| 6. Answer evaluation | Score correctness, groundedness and relevancy separately. Calibrate judges and inspect disagreements. | 2–4 |
| 7. Regression automation | Demonstrate a pass, a deliberate failure and incompatible inputs. Separate advisory model results from required CI checks. | 1–2 |
| 8. Failure analysis and demo | Freeze the candidate, evaluate the untouched holdout once, document limitations and rehearse a trace-based demo. | 2–3 |

**Estimated total** — 16–27 focused days. If time is tight, reduce the number of experimental configurations and judge repetitions outside the calibration sample. Keep all four evaluation dimensions.

## 11. Test plan

| Layer | Cases to cover |
|---|---|
| Source and schema | Empty HTML, two-column reading order, negative table values, repeated headers, page numbering, out-of-range spans, duplicate IDs, unresolved alternatives, unverified labels and family leakage across splits. |
| Chunking and search | Boundaries, overlap, offset round trips, no silent truncation, duplicate text on different pages, deterministic ties, zero matches, fewer than K results, exact cosine ordering, RRF with missing candidates and reranking restricted to the supplied pool. |
| Metrics | First and last possible hits, no hit, repeated hits, alternate passages, one chunk covering two facts, partial multi-source coverage, empty result list, excluded negatives and a split with zero eligible queries. Report undefined metrics explicitly and reject an empty required evaluation. |
| Generation | Check the packed budget, prompt isolation from gold labels, citation IDs, abstention, malformed outputs and timeouts with a fake model. |
| Answer scoring | Test sign, unit, period, tolerance, correct but unsupported claims, relevant wrong answers, partial answers, no claims and missing judge output. |
| LangSmith | Use a fake client to test redaction, split isolation, matching question IDs, retry behavior and local score parity with export off or unavailable. |
| Integration | Run a tiny authored PDF and HTML fixture from ingestion through comparison offline. Check that the right source spans survive rechunking and that changing the expected answer cannot alter rankings. Run a separate pinned-model smoke test when models are available. |
| Regression | Equal runs, exact threshold, just beyond threshold, offsetting wins that hide a multi-source loss, changed digest, missing query, invalid score and a timing-only warning. Verify exit status and report generation on failure. |

Use hand-calculated expectations for small synthetic tests. Derive every real benchmark outcome from reviewed evidence and saved rankings. Never encode a preferred winning configuration.

## 12. Interview demonstration

1. Show the same question under two chunk sizes. Trace a source span back to its page and explain why a stable evidence label survives both runs.
2. Compare exact terminology with paraphrases. Find a measured win and a loss if both exist. Explain where lexical and dense rankings disagree and what fusion costs.
3. Show a candidate-pool miss beside a ranking miss. Explain why increasing reranker capacity cannot recover a passage it never sees.
4. Walk through a failing check, the changed queries and the decision to accept or reject the trade-off. Explain the limits of a small, single-company corpus, repeated evaluation and CPU timing noise.
5. Open a LangSmith trace for a shareable fixture. Compare the evidence retrieved with the context actually passed to the generator, then explain why correctness, groundedness and relevancy can disagree.
