# Development retrieval comparison

[Run 045556a](https://github.com/Niranjan0524/RAGBench/commit/045556a0edf9dded143f3cb9e76eb14b38a234fb) used the four frozen v1 sources, 86 shared chunks, 180 tokens per window and 30 tokens of prose overlap. The [benchmark instructions](../README.md#compare-lexical-dense-and-hybrid-retrieval) describe how to reproduce this comparison.

BM25 retrieved all the required evidence for 15 questions in the top five. Hybrid covered 14 and MiniLM covered 11. All three found every required fact within 20 results. Keep BM25 as the reference and test reranking the same hybrid candidates before choosing a challenger.

Scored 16 answerable questions. Timed all 20 questions over 5 passes on one CPU thread.

| Metric | BM25 | MiniLM | Hybrid |
|---|---:|---:|---:|
| Recall@1 | 0.5312 | 0.3750 | 0.4688 |
| Hit@1 | 0.6250 | 0.4375 | 0.5625 |
| Complete@1 | 0.4375 | 0.3125 | 0.3750 |
| Recall@3 | 0.9375 | 0.6250 | 0.8125 |
| Hit@3 | 1.0000 | 0.6875 | 0.8750 |
| Complete@3 | 0.8750 | 0.5625 | 0.7500 |
| Recall@5 | 0.9688 | 0.7188 | 0.9375 |
| Hit@5 | 1.0000 | 0.7500 | 1.0000 |
| Complete@5 | 0.9375 | 0.6875 | 0.8750 |
| MRR@5 | 0.8021 | 0.5542 | 0.7188 |
| Recall@20 | 1.0000 | 1.0000 | 1.0000 |
| Recall@900tokens | 0.9688 | 0.7188 | 0.9375 |
| Complete@5 (5 multi-fact) | 80.0% | 60.0% | 60.0% |

| Recall@5 comparison | Change | Wins | Ties | Losses |
|---|---:|---|---:|---|
| dense minus bm25 | -0.2500 | none | 12 | q005, q011, q027, q033 |
| hybrid minus bm25 | -0.0312 | none | 15 | q033 |
| hybrid minus dense | +0.2188 | q005, q011, q027, q033 | 12 | none |

## Where the top five fell short

- For q033, BM25 found the loss function and its independence from business metrics at ranks two and three. MiniLM ranked those facts sixth and thirteenth. Fusion recovered the loss function in third place and left the other fact seventh.
- For q038, the average number of monthly transacting restaurant partners ranked first in all three lists. The passage giving the size of the overall restaurant network ranked sixth or seventh.
- On the three semantic questions, MiniLM moved q003 from second to first, but dropped q027 from first to eighth. Hybrid recovered q027 at rank three. The sample is too small for a general conclusion about paraphrases.

Each entry names a question and one-based fact number. Only the middle column can be recovered by reranking the existing pool.

| Method | At ranks 6–20 | Outside the top 20 |
|---|---|---|
| bm25 | q038 #1 (rank 6) | none |
| dense | q005 #1 (rank 13), q011 #1 (rank 8), q027 #1 (rank 8), q033 #1 (rank 6), q033 #2 (rank 13), q038 #1 (rank 7) | none |
| hybrid | q033 #2 (rank 7), q038 #1 (rank 6) | none |

## Warm requests

Measured on Windows build 26300, Intel family 6 model 154, CPU PyTorch 2.16.0, Sentence Transformers 5.7.0 and NumPy 2.4.6. The 100 requests per method cover 20 distinct question IDs. The order changed on each pass and was shared across methods. Four questions have no reference answer. BM25 returned 20 candidates on 95 requests and 18 on the other five. Both other methods returned 20 every time.

MiniLM encoding accounted for most of the dense and hybrid query time. The median fusion step took 0.029 ms. The small difference between total dense and hybrid times in this run can reflect measurement variability.

| Method | Requests | p50 ms | p95 ms | Peak MiB | Index bytes |
|---|---:|---:|---:|---:|---:|
| bm25 | 100 | 0.078 | 0.372 | 71.6 | 97334 |
| dense | 100 | 10.956 | 17.296 | 523.7 | 132224 |
| hybrid | 100 | 10.833 | 15.464 | 526.1 | 229558 |

Index sizes exclude the shared chunks and model weights. Peak memory includes each worker's imports, index and model. Repeated requests measure timing variability on the same questions.

| Method | Load ms | Embed ms | Build ms | First request ms |
|---|---:|---:|---:|---:|
| bm25 | 0.0 | 0.0 | 25.2 | 0.242 |
| dense | 13064.3 | 4110.4 | 0.2 | 12.387 |
| hybrid | 11222.2 | 4715.3 | 15.9 | 10.547 |

## First matching rank per fact

A dash means no match in the top 20. Facts follow the gold label order.

| Question | Category | BM25 | MiniLM | Hybrid |
|---|---|---|---|---|
| q001 | numerical | 2 | 1 | 1 |
| q002 | numerical | 1 | 1 | 1 |
| q003 | semantic | 2 | 1 | 2 |
| q004 | factual | 2 | 3 | 1 |
| q005 | factual | 1 | 13 | 4 |
| q006 | technical | 1, 1 | 1, 1 | 1, 1 |
| q007 | semantic | 1 | 5 | 2 |
| q008 | technical | 1, 2 | 2, 3 | 1, 2 |
| q011 | factual | 3 | 8 | 4 |
| q012 | factual | 1 | 1 | 1 |
| q019 | numerical | 2 | 3 | 3 |
| q020 | numerical | 1 | 2 | 1 |
| q027 | semantic | 1 | 8 | 3 |
| q033 | technical | 2, 3 | 6, 13 | 3, 7 |
| q038 | cross_document | 6, 1 | 7, 1 | 6, 1 |
| q039 | cross_document | 4, 1 | 5, 1 | 3, 1 |
