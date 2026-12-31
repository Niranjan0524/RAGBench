# RAGBench task checklist

See [PLAN.md](PLAN.md) for the hybrid architecture, source links, scoring rules and phase estimates. Keep the benchmark and its decisions local. Use LangSmith for traces, evaluator feedback and experiment comparison.

**First working pilot** — complete 1.1–1.11, then 2.1–2.6 on ten questions. Return to 1.12–1.21 to expand the corpus, then finish 2.7–2.8 on the frozen dataset. This tests evidence matching before spending time on all 50 labels.

| Phase | Depends on | Deliverable | Focused days |
|---|---|---|---|
| 1. Ingestion and golden dataset | Pilot first, then expand after 2.6 | Reviewed and versioned questions | 4–6 |
| 2. Retrieval and scoring | Pilot inputs, then frozen v1 | BM25 comparison and baseline | 2–3 |
| 3. LangSmith integration | Local run files | Traces and hosted comparison with offline fallback | 1–2 |
| 4. Retrieval experiments | Frozen inputs and evaluator | Measured challenger to BM25 | 3–5 |
| 5. Generation | Saved rankings | Cited answers and abstentions | 1–2 |
| 6. Answer evaluation | Saved answers and exact contexts | Three calibrated answer scores | 2–4 |
| 7. Regression automation | Reference and evaluator tests | Blocking checks and advisory results | 1–2 |
| 8. Failure analysis and demo | Frozen candidate | Holdout report, README and demo | 2–3 |

## 1. Ingest documents and create the golden dataset

### Set up the project

- [x] **1.1** Connect the local workspace to the supplied GitHub repository. Confirm the remote and working branch before making changes.
- [x] **1.2** Set up Python 3.11, a dependency lockfile, pytest and the minimal source, data, test and run directories. Ignore raw downloads, model caches, local results and holdout files.
- [x] **1.3** Create a tiny original PDF and HTML test fixture with known facts, a distractor and one missing fact. Keep it small enough to check by hand.

### Ingest two pilot sources

- [x] **1.4** Save the Q4 FY26 release and feed-ranking article locally. Record document IDs, URLs, retrieval dates, selected pages and file hashes in a manifest.
- [x] **1.5** Extract PDF text with physical page numbers and coordinates. Compare reading order against both original pages.
- [x] **1.6** Extract article headings, paragraphs and lists. Check that navigation, comments and promotions are absent. Reject empty extractions.
- [x] **1.7** Save ordered text blocks with stable IDs, source locators and text hashes. Verify that a selected passage resolves back to the original page or paragraph.

### Create ten development questions

- [x] **1.8** Define the question and evidence records from [PLAN.md §4](PLAN.md#4-golden-dataset). Validate required fields, unique IDs, document references and character offsets.
- [x] **1.9** Write eight answerable questions across both documents. For each, record the answer, required points for explanations, category, fact family, smallest sufficient evidence span and acceptable alternatives.
- [x] **1.10** Write two plausible unanswerable questions. Search the corpus for synonyms and record why each answer is missing.
- [x] **1.11** Re-answer all ten from the sources in a separate review pass. Correct ambiguous wording and verify every span before marking a question ready.

The pilot received a second source check by Codex. It still needs human review before being described as manually verified.

**Pilot checkpoint** — switch to 2.1–2.6 before expanding the dataset.

### Expand the corpus

- [x] **1.12** Add PDF pages 1–10 of the shareholder letter and the ETA article. Update the manifest, verify the selected boundaries and count extracted blocks, words and chunks.
- [x] **1.13** Check multi-column reading order. Extract tables separately with row labels, periods, signs, units and page coordinates. Inspect every cell used as evidence against the PDF.
- [x] **1.14** Check that the corpus is large enough to make top-20 retrieval meaningful. If needed, add one reserve article before freezing the source set.

The [expanded corpus profile](README.md#profile-the-expanded-corpus) supports keeping four documents. Recheck evidence alternatives and negatives before scoring this version.

### Label and review in batches

The targets include the pilot questions. Count each question once by its primary category. Use tags to capture overlaps. Prefer a smaller verified set if the documents cannot support enough distinct questions.

- [x] **1.15** Reach 10 factual and 10 numerical questions. Check that every financial answer identifies the right segment, period and unit.
- [x] **1.16** Reach 8 semantic and 7 technical questions. Check that paraphrases preserve the original meaning and technical answers have sufficient supporting text.
- [x] **1.17** Create 5 cross-document questions. Require distinct evidence from both sources and confirm that one source alone cannot answer the whole question.
- [x] **1.18** Reach 10 unanswerable questions. Recheck pilot negatives against the expanded corpus and replace any that have become answerable.
- [x] **1.19** Review every question against the source again. Find alternate evidence, confirm offsets and record reviewer, date and status. Remove duplicates and unresolved cases.
- [x] **1.20** Group related questions by fact family. Assign approximately 20 development, 20 regression and 10 holdout questions, with roughly 20% negatives per split. Keep the pilot in development.
- [x] **1.21** Validate that no family crosses splits, no draft enters scoring and all evidence resolves. Freeze the corpus, labels, split manifest and scoring version. Keep the holdout outside routine runs.

The [v1 golden dataset](README.md#check-the-v1-golden-dataset) passed AI source review and a local integrity audit. The 10 private questions have never been scored. Human review is pending.

**Done when** every scored question has verified evidence or an explicit negative review, and related facts stay within one split.

## 2. Build retrieval and scoring

### Retrieve, score and compare

- [x] **2.1** Implement fixed windows of 180 and 120 tokens with 30-token overlap. Map each chunk back to source ranges and test boundaries, repeated text and the last short window.
- [x] **2.2** Build BM25 search with deterministic tie-breaking. Save ranked chunk IDs and scores using only the question text as input.
- [x] **2.3** Match retrieved ranges to evidence groups. Test that an alternate passage earns credit, overlap earns no duplicate credit and separate required facts receive separate credit.
- [x] **2.4** Calculate Evidence Recall, Hit Rate and Complete at 1, 3 and 5, plus MRR@5. Check against hand-calculated fixture results. Report negatives separately.
- [x] **2.5** Connect ingestion, indexing, retrieval, scoring and comparison through a local CLI. Save settings, input hashes, rankings, per-question metrics and a readable summary.
- [x] **2.6** Run both window sizes against the pilot. Repeat one run to confirm identical rankings and scores. Remove a known hit from a fixture result and confirm the comparison identifies the affected question.

**Pilot checkpoint** — explain a score from the original page under both chunk sizes. Complete 1.12–1.21 before establishing the v1 baseline.

### Establish the baseline

- [x] **2.7** Test partial coverage, one chunk covering two facts, zero hits, fewer than K results, negative-only inputs and evidence split across boundaries.
- [x] **2.8** Run the 180-token BM25 reference twice on the regression split. Verify reproducibility and save the reviewed configuration, hashes, chunk map, ranked IDs and scores.

The [v1 reference](README.md#reproduce-the-bm25-baseline) reproduced exactly across both runs. The offline replay test checks all 20 regression results from the committed files.

**Done when** every scored question has a review trail and a repeat run reproduces the reference scores using the frozen inputs.

## 3. Integrate LangSmith

- [x] **3.1** Add the SDK behind an explicit export setting. Load credentials from the environment. Test that the default path makes no hosted calls.
- [x] **3.2** Define which fields can leave the machine. Test redaction of raw text, credentials, private labels and holdout examples, including nested traces.
- [x] **3.3** Map the original fixture to a versioned LangSmith dataset. Reuse stable local-to-hosted example IDs on repeat runs. Keep permitted development and regression exports separate.
- [x] **3.4** Trace retrieval per question. Attach configuration, local run ID, source version, stage timings, ranks and per-query retrieval metrics.
- [ ] **3.5** Compare both BM25 configurations on the same examples in LangSmith. Check local and hosted scores against each other and identify a changed query.
- [x] **3.6** Simulate missing credentials, failed uploads and retries. Verify that local results survive and retries avoid duplicate examples.

The [development comparison](README.md#compare-development-runs) covers 20 paired questions. The SDK and simulated service reproduced the scores for both configurations. Task 3.5 still needs a live LangSmith workspace check.

**Done when** one question can be traced across two experiments and the local benchmark still runs with export disabled.

## 4. Compare retrieval strategies

Use development questions for tuning. Keep the same corpus, labels, cutoffs and machine. Record the exact configuration for every run.

- [x] **4.1** Set up repeatable CPU timing. Separate model loading and indexing from warm queries. Record p50/p95, memory, index size and candidate counts over five shuffled passes.
- [x] **4.2** Compare 120- and 180-token BM25 runs at fixed K and under the same 900-token context budget. Inspect whether missing facts fall across chunk boundaries.
- [x] **4.3** Encode the 180-token chunks with pinned all-MiniLM-L6-v2. Normalize vectors and verify exact NumPy search on a hand-checkable example.
- [x] **4.4** Compare dense retrieval with BM25 on identical chunks. Identify which queries each method recovers or loses.
- [x] **4.5** Fuse the two top-20 lists with reciprocal rank fusion. Test missing candidates and ties. Compare hybrid retrieval against each component.
- [x] **4.6** Inspect candidate Recall@20 and first-hit ranks. Separate cases where evidence never entered the pool from cases where useful evidence ranked too low.
- [x] **4.7** If ranking is the bottleneck, rerank the same hybrid candidates with the planned cross-encoder. Compare quality gains against added latency. Record the reason if skipped.
- [x] **4.8** If boundaries cause losses, compare sentence-aware packing with fixed windows under matching size and overlap rules. Try semantic splitting only if simpler boundaries still fail.
- [x] **4.9** Choose a configuration using development quality, latency and memory. Record the trade-offs, freeze the challenger and save both its rankings and BM25 rankings for generation.

The [v1 CPU comparison](reports/retrieval-v1.md) found all required facts in the top 20 for each method. The hybrid misses for q033 and q038 ranked seventh and sixth. The [reranking comparison](reports/answer-pipeline.md) recovered q038. Both misses had intact spans, so the conditional boundary experiment was skipped.

**Done when** each claimed improvement is backed by a paired comparison, measured cost and a concrete query example. Keep the simpler system if the extra work buys little.


## 5. Generate answers from frozen retrieval runs

- [x] **5.1** Smoke-test a local instruction model through llama.cpp on development examples. Pin its digest, prompt, decoding parameters and output limit.
- [x] **5.2** Select up to five whole passages within the shared 900-token evidence budget. Save their exact text, order, IDs and coverage. Check the model’s full context limit.
- [x] **5.3** Ask for an answer, cited IDs and explicit abstention. Validate that all cited IDs were supplied. Test missing evidence, fabricated IDs, malformed responses and timeouts.
- [x] **5.4** Generate answers for BM25 and the development challenger with identical settings. Verify that changing gold labels cannot change the model input.
- [x] **5.5** Save answers, errors, abstentions, timing and available token counts locally. Add context and generation steps to the trace using the export policy.

**Done when** each answer can be linked to its exact context and rescored without calling the generator again.

## 6. Evaluate the three answer dimensions

- [x] **6.1** Validate the required points for open-ended references against the frozen schema. Keep any corrections in a new dataset version.
- [x] **6.2** Score correctness with normalized aliases, numerical units, period, sign and tolerance. Judge explanations against the required points and check for contradictions.
- [x] **6.3** Score groundedness claim by claim using only the supplied context. Return supporting passage IDs and flag unsupported claims or misleading citations.
- [x] **6.4** Score relevancy using only the question and answer. Test a direct but wrong answer and a true statement that fails to address the question.
- [x] **6.5** Report false answers on negatives, abstentions on positives, claim-free responses, missing grades and execution errors with explicit denominators.
- [ ] **6.6** Calibrate a versioned judge on manually graded development examples. Hide strategy names, repeat a fixed subset three times, inspect disagreements and record human corrections separately.
- [ ] **6.7** Attach the three scores to the matching LangSmith examples when enabled. Compare paired runs locally and in the hosted view. Identify where retrieval and answer scores diverge.

**Done when** the report distinguishes an unsupported correct guess, a grounded but irrelevant response and a relevant wrong answer.

## 7. Automate regression detection

- [x] **7.1** Join baseline and candidate by question ID. Reject missing or duplicate queries, invalid scores, unresolved ranges and incompatible data, splits or scoring versions.
- [x] **7.2** Report absolute metric changes, wins, ties, losses and newly missed facts. Include a breakdown by category and source with sample counts.
- [ ] **7.3** Test the proposed policy on development runs. Fail on a drop greater than 0.05 in Recall@5 or MRR@5, or loss of previously complete cross-document coverage at 5. Warn on timing changes.
- [x] **7.4** Add tests for equality, exactly 0.05, just beyond 0.05, a hidden multi-document loss and a changed corpus. Verify the exit code and report for each.
- [x] **7.5** Run unit tests and the offline fixture end to end on pull requests. Load the baseline and policy from the trusted base revision.
- [x] **7.6** Run the real regression set with frozen inputs locally. Enable the hosted version if a permitted, checksum-verified input bundle is available. Label fixture-only checks clearly.
- [ ] **7.7** Publish a job summary and sanitized artifacts even on failure. Demonstrate a passing run, a real detected loss in a controlled fixture and an invalid comparison.
- [x] **7.8** Document how to review and promote an accepted baseline separately from an experimental run. Keep BM25 as the permanent scientific reference.
- [x] **7.9** Run offline generation and evaluator contract tests using fixed responses in PR checks. Verify that live LLMs and LangSmith credentials are unnecessary.
- [ ] **7.10** Produce a separate advisory report for trusted live runs. Show paired answer scores, abstentions, missing judgments, model revisions and export status. Confirm fluctuations cannot fail the deterministic gate.

**Done when** a deliberate fixture regression fails the check and the report identifies the lost evidence. A missing required benchmark must never appear as a pass.

## 8. Analyze failures and prepare the demo

- [ ] **8.1** Trace two or three failures from source extraction through retrieval, packing, generation and judging. Identify the first failing stage and propose a follow-up experiment.
- [ ] **8.2** Freeze retrieval, generator, prompts and evaluators. Run reference and candidate once on the untouched holdout locally. Report all four dimensions, eligible counts, timing and limitations.
- [ ] **8.3** Write the README with setup, source acquisition, offline fixture, local model requirements, optional hosted export, CI scope and measured results. Verify it from a clean environment.
- [ ] **8.4** Prepare a demo showing one LangSmith trace, a local comparison and a controlled failing regression check. Explain why a correct answer can still be ungrounded.

**Done when** another person can reproduce the offline demo and distinguish fixture results from the real benchmark.

## Optional follow-ups

- [ ] **9.1** If more negative questions become available, test a retrieval confidence threshold separately from generator abstention.
- [ ] **9.2** If year confusion needs a harder test, add matching sections from both annual reports as a new corpus version. Revalidate labels and rerun both systems.
- [ ] **9.3** Consider a small Streamlit viewer only if local reports and LangSmith leave a specific inspection need unresolved.
