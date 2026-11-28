# Retrieval evaluation

Queries: 24 (data/eval/retrieval_qrels.json, author-curated, graded 0/1/2). Corpus: 701 verses. Embedding model: sentence-transformers/all-MiniLM-L6-v2.

| Experiment | P@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| Legacy: original app (Sanskrit full_text embeddings) | 0.017 | 0.030 | 0.077 | 0.022 |
| Baseline: semantic search on English corpus | 0.183 | 0.165 | 0.403 | 0.198 |
| A: emotion-enriched query (predicted emotion) | 0.150 | 0.164 | 0.324 | 0.170 |
| B: emotion-aware re-ranking (predicted emotion) | 0.183 | 0.165 | 0.402 | 0.196 |
| C: hybrid BM25 + semantic | 0.183 | 0.191 | 0.378 | 0.212 |
| Keyword-only BM25 (fallback path) | 0.108 | 0.102 | 0.259 | 0.133 |
| A*: emotion-enriched query (gold emotion) | 0.183 | 0.194 | 0.374 | 0.199 |
| B*: emotion-aware re-ranking (gold emotion) | 0.200 | 0.165 | 0.410 | 0.200 |
| Baseline, translated verses only | 0.183 | 0.159 | 0.419 | 0.195 |
| B, translated verses only (app default) | 0.200 | 0.164 | 0.423 | 0.196 |
| C, translated verses only | 0.175 | 0.170 | 0.330 | 0.186 |

Emotion classifier agreed with the query's annotated emotion on 67% of queries (stress/loneliness queries can never match because the model has no such labels).

## Re-ranking sensitivity to beta (alpha = 1 - beta, predicted emotion)

Default beta = 0.2 was set before evaluation; this sweep is on the same queries and is not a tuning result.

| beta | nDCG@10 |
|---|---|
| 0.000 | 0.198 |
| 0.100 | 0.198 |
| 0.200 | 0.196 |
| 0.300 | 0.191 |
| 0.500 | 0.209 |
