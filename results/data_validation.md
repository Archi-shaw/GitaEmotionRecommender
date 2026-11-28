# Data validation

| Check | Result | Detail |
|---|---|---|
| csv exists | PASS | 701 rows, 11 columns |
| csv required columns | PASS | all present |
| csv no empty required values | PASS | none empty |
| csv unique (chapter, verse) | PASS | 0 duplicates |
| csv integer identifiers | PASS | 0 invalid |
| csv chapters 1..18 | PASS | chapters=[1, 2, 3]..[16, 17, 18] |
| csv Devanagari present | PASS | 701/701 rows contain Devanagari |
| translation json exists | PASS | 627 entries |
| translation json unique ids | PASS | 0 duplicates |
| translation json translations present | PASS | 0 missing translation, 31 missing purport |
| corpus unique verse_id | PASS | 701 verses |
| corpus translation coverage | PASS | 620/701 verses have a verified translation; 81 fall back to word-meaning glosses for retrieval |
| corpus one translation per verse | PASS | 0 reused |
| corpus retrieval text non-empty | PASS | ok |
| corpus source-row repairs documented | PASS | repaired: ['10.33', '11.19'] |
| corpus alignment threshold respected | PASS | 0 below threshold |
| embeddings 2-D | PASS | shape=(701, 384) |
| embeddings row count matches corpus | PASS | 701 rows vs 701 verses |
| embeddings dimension matches metadata | PASS | 384 vs 384 |
| embeddings verse-id order matches corpus | PASS | explicit id mapping verified |
| embeddings finite | PASS |  |
| embeddings L2-normalised | PASS | norm range 1.0000–1.0000 |
| legacy embeddings row count | PASS | (701, 384); encodes CSV `full_text` (Devanagari) in CSV row order; kept for baseline only |
