# Corpus-text variants (semantic baseline)

Experiment: which verse text should be embedded? (semantic baseline, same queries)

Variants (all with the configured MiniLM model unless --model is given):
  translation          verified translation, else word-meaning glosses   (current index)
  translation+gloss    translation followed by the English glosses
  translation+purport  translation followed by the first ~2 sentences of the purport (commentary)

Results go to results/corpus_variants.md. This is exploratory: the query set is small
and was also used for the main comparison, so differences of a few points are noise.

| Model | Embedded text | P@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | translation | 0.183 | 0.165 | 0.403 | 0.198 |
| sentence-transformers/all-MiniLM-L6-v2 | translation+gloss | 0.200 | 0.192 | 0.382 | 0.209 |
| sentence-transformers/all-MiniLM-L6-v2 | translation+purport | 0.108 | 0.132 | 0.268 | 0.158 |
| BAAI/bge-small-en-v1.5 | translation | 0.092 | 0.099 | 0.224 | 0.117 |
| BAAI/bge-small-en-v1.5 | translation+gloss | 0.100 | 0.117 | 0.247 | 0.139 |
| BAAI/bge-small-en-v1.5 | translation+purport | 0.125 | 0.093 | 0.197 | 0.113 |
