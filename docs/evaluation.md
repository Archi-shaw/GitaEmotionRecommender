# Evaluation

Every number below was produced by the scripts in this repository on 2026-11-28 (CPU, Python 3.12). Raw outputs are in `results/`.

```bash
python scripts/validate_dataset.py          # results/data_validation.md
python scripts/evaluate.py retrieval        # results/retrieval_metrics.md, retrieval_per_query.csv
python scripts/evaluate.py checkins         # results/emotion_checkins.md, emotion_checkins_predictions.csv
python scripts/evaluate.py goemotions       # results/emotion_goemotions.md (≈15 min on CPU)
python scripts/experiment_corpus_variants.py  # results/corpus_variants.md
python scripts/qualitative_examples.py      # results/qualitative_examples.md
```

## 1. Emotion classification

### 1a. GoEmotions test split (held-out, independent of this project)

There are 5,427 Reddit comments. The 4,864 whose gold labels map to exactly one app category are kept. Prediction is the argmax over app categories.

| Classifier | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| **SamLowe/roberta-base-go_emotions (selected)** | **0.754** | **0.672** | **0.688** | **0.678** |
| j-hartmann/emotion-english-distilroberta-base | 0.564 | 0.310 | 0.381 | 0.324 |
| Keyword fallback (rule-based) | 0.519 | 0.597 | 0.338 | 0.333 |

Caveats:
- The selected model was trained on the GoEmotions train split, so this is an in-domain test. Reddit comments are not first-person check-ins.
- The comparison model has no anxiety, confusion or gratitude labels.
- Anxiety has only 12 test examples (F1 0.54); confusion is the weakest class with more support (F1 0.43).
- Per-class tables and confusion matrices are in `results/emotion_goemotions.md`.

### 1b. App-style check-ins (56 items, written for this project)

| Classifier | Accuracy | Macro-F1 | plain | short | context | negation | mixed |
|---|---|---|---|---|---|---|---|
| **Selected model** | **0.827** | **0.821** | 1.00 | 0.88 | 0.64 | 0.50 | 0.50 |
| Comparison model | 0.538 | 0.405 | 0.64 | 0.63 | 0.55 | 0.00 | 0.25 |
| Keyword fallback | 0.846 | 0.874 | 0.88 | 1.00 | 0.55 | 1.00 | 1.00 |

The keyword fallback looks best here, but this result is **circular**: the same author wrote its lexicon and these sentences. On independent data (1a) it scores 0.333 macro-F1. The 4 stress/loneliness items are excluded because no model has those labels.

**Error analysis (selected model):**
- **Negation.** Two of the four negation items are read as the negated emotion: "I am not afraid of what comes next" → fear (0.49), and "I don't feel anxious about the exam anymore" → anxiety (0.27). The other two come out neutral, but with low scores.
- **Short input.** "nervous" on its own → neutral (0.95). Single words are out of distribution for a model trained on Reddit sentences.
- **Implicit anxiety.** "My heart races every time I think about the interview" → joy (0.49). "What if everything goes wrong…" → confusion. "I keep overthinking…" → neutral. Anxiety stated without an emotion word is the weakest area.
- **Mixed emotions.** Three of the four mixed items have both feelings in the model's top three. "Grateful for the help but still worried about money" → gratitude 0.91, with the worry missed. The gold labels for mixed items are judgement calls.
- **Missing categories.** All four stress/loneliness items → sadness (0.42–0.83). This is why those two categories are manual-only and the UI invites correction.

## 2. Retrieval

**Relevance set:** 24 queries (2–3 per emotion plus neutral questions), each with 6–9 graded verses (2 = directly addresses, 1 = related). The judgments were drafted with AI assistance from widely cited thematic verses and checked against the dataset text (`scripts/check_qrels.py`). They were written before system rankings were inspected and are not expert-reviewed. Metrics are means over queries.

| Experiment | P@5 | R@10 | MRR@10 | nDCG@10 | nDCG wins / ties / losses vs baseline |
|---|---|---|---|---|---|
| Legacy: original app (Sanskrit `full_text` embeddings) | 0.017 | 0.030 | 0.077 | 0.022 | 2 / 6 / 16 |
| **Baseline: semantic search on English corpus** | 0.183 | 0.165 | 0.403 | 0.198 | — |
| A: emotion-enriched query (predicted emotion) | 0.150 | 0.164 | 0.324 | 0.170 | 6 / 7 / 11 |
| B: emotion-aware re-ranking (predicted emotion) | 0.183 | 0.165 | 0.402 | 0.196 | 4 / 14 / 6 |
| C: hybrid BM25 + semantic | 0.183 | 0.191 | 0.378 | 0.212 | 9 / 5 / 10 |
| Keyword-only BM25 (fallback path) | 0.108 | 0.102 | 0.259 | 0.133 | 5 / 5 / 14 |
| A\*: emotion-enriched query (gold emotion) | 0.183 | 0.194 | 0.374 | 0.199 | 8 / 6 / 10 |
| B\*: re-ranking (gold emotion) | 0.200 | 0.165 | 0.410 | 0.200 | 5 / 17 / 2 |
| Baseline, translated verses only | 0.183 | 0.159 | 0.419 | 0.195 | 3 / 19 / 2 |
| **B, translated verses only (app default)** | **0.200** | **0.164** | **0.423** | **0.196** | 7 / 11 / 6 |

**Findings:**
1. **The biggest gain is a data fix, not a model change.** The original index embedded Devanagari script with an English-only model. Embedding verified English translations raised nDCG@10 from 0.022 to 0.198, about 9×.
2. **The emotion-aware variants show no measurable gain on this set.**
   - Appending an emotion description to the query (A) *hurts* (MRR 0.40 → 0.32), because it dilutes the user's specific situation.
   - Re-ranking (B) is on par with the baseline. With gold emotions (B\*) it is marginally better, which suggests classifier errors cost a little.
   - Hybrid (C) has the best nDCG and recall but lower MRR, with mixed per-query results.
   - With 24 queries, none of these differences is reliable.
3. **App default.** The app uses B with translated verses only. It matches the baseline, exposes a separate, inspectable "emotion fit" signal, and only recommends verses that can be shown with a translation. The app does not claim that emotion-awareness improves retrieval.
4. **Beta sensitivity.** nDCG@10 for β ∈ {0, 0.1, 0.2, 0.3, 0.5} is {0.198, 0.198, 0.196, 0.191, 0.209}. The sweep is flat or noisy, and the default (β = 0.2) was fixed before evaluation.
5. **Absolute quality is modest.** 7 of 24 queries have nDCG@10 = 0 even for the baseline (exam worry, revenge, hopelessness, guilt, self-doubt, pride, craving). Users phrase situations very differently from 2,500-year-old verse translations.

### Corpus-text and embedding-model variants (semantic baseline)

| Model | Embedded text | P@5 | R@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | translation (current) | 0.183 | 0.165 | 0.403 | 0.198 |
| all-MiniLM-L6-v2 | translation + glosses | 0.200 | 0.192 | 0.382 | 0.209 |
| all-MiniLM-L6-v2 | translation + purport opening | 0.108 | 0.132 | 0.268 | 0.158 |
| bge-small-en-v1.5 | translation | 0.092 | 0.099 | 0.224 | 0.117 |

- The commentary (purport) dilutes the verse's own meaning.
- bge-small was run without its recommended query prefix, so this is not a fair verdict on that model.
- The +0.011 for translation + glosses is within noise, so the corpus was not changed.

## 3. Qualitative review (human judgment, separate from metrics)

Top-3 results for eight representative check-ins (`results/qualitative_examples.md`), judged by the author. "Relevant" means a reader in that situation would plausibly find the verse's teaching applicable.

| Situation | Predicted emotion | Relevant of top 3 | Notes |
|---|---|---|---|
| Anxiety about the future | anxiety 0.60 | 1 | 12.11 (giving up results of work) fits; 2.52 is tangential; 11.24 *describes* a perturbed mind |
| Fear of failing exams | fear 0.83 | 1–2 | 18.58 and 4.42 partly fit; 7.25 does not |
| Anger at a friend's betrayal | anger 0.82 | 0 | **Failure.** Matches the words "friend" and "enemies" instead of teachings on anger (2.62–63 and 16.21 are missing) |
| Grief after a parent's death | sadness 0.92 | 2–3 | 2.11 and 2.25 are classic consolation verses |
| Quit job or stay | confusion 0.94 | 3 | 5.1, 3.8 and 5.2 address exactly this question |
| Lonely among people | sadness 0.83 (stress/loneliness not in model) | 2 | 6.30 and 9.29 fit; 7.12 does not |
| Gratitude for family | gratitude 0.99 | 2 | 10.10 and 10.9 fit; 17.20 (charity) is tangential |
| Nature of the self (neutral) | neutral 0.61 | 2–3 | 13.30 and 14.5 fit |

**Explanations.** The template notes quote the dataset translation verbatim. They never mention any verse other than the one shown (this is checked by tests), and they are labelled as application-generated. Their theme detection is keyword-based, so the "why it may relate" sentence can be generic. The notes are phrased with hedges ("whether its teaching fits your situation is for you to judge") instead of asserting relevance.

## 4. What was not evaluated

- **The LLM explanation path.** It is implemented and unit-tested with a mocked client, but it was not run against the live API in this environment (no key available).
- **Calibration** of classifier scores. No probability claims are made.
- **Latency under load** and **cold start** on a hosted platform. Locally, warm queries take about 0.1 s for classification and under 0.1 s for retrieval; a cold start (model load) takes 10–15 s with cached models.
