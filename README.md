<div align="center">

# GitaEmotionRecommender

**Find clarity through the wisdom of the Bhagavad Gita.**
An emotion-aware NLP recommender that reads how you feel, retrieves relevant verses, and explains them while keeping source text and generated notes apart.

![Python](https://img.shields.io/badge/Python-3.12-1B2340?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-9A6A14?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-1B2340?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HF%20Transformers-RoBERTa%20GoEmotions-9A6A14)
![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-MiniLM--L6--v2-1B2340)
![Tests](https://img.shields.io/badge/tests-88%20passing-2E7D32)

<img src="docs/screenshots/02_emotion_check_in.jpg" width="760" alt="Emotion check-in with model scores and recommended verse">

</div>

---

## Overview

You describe a situation in your own words, for example *"I'm terrified of failing my exams and letting everyone down"*. The app then:

1. **classifies the emotion** with a transformer (RoBERTa fine-tuned on GoEmotions), shows its raw scores, and lets you correct it;
2. **retrieves verses** by semantic similarity over 701 verses, re-ranked by an explicit emotion-fit signal;
3. **shows each verse as published in the dataset** (Devanagari, transliteration, translation, word meanings, commentary);
4. **adds reflection notes** grounded only in that verse. These come from a template by default, or from Claude when an API key is configured, and are always labelled *application-generated, not scripture*.

> This application provides educational and spiritual reflections inspired by the Bhagavad Gita. It is not a medical or mental-health diagnostic service and does not replace professional care.

### Problem

The original prototype (one Streamlit file) embedded the **Devanagari** `full_text` column with an **English-only** sentence model, so English questions were compared against script the model cannot read. It also had no emotion understanding, no translation shown, and no evaluation. Measured on the relevance set below, its nDCG@10 is **0.022**.

### Objectives

- Understand a free-text emotional check-in with a real NLP model and say how sure it is.
- Retrieve verses by **meaning**, with correct chapter/verse references and the dataset's own text.
- Explain each recommendation without inventing scripture, keeping source and generated text visibly apart.
- Measure the classifier and the retriever against baselines, and report the results even when they are unflattering.
- Ship as a reproducible, tested app that runs on free hosting.

## Key features

| | |
|---|---|
| **Emotion detection** | `SamLowe/roberta-base-go_emotions` (pinned revision). 28 labels mapped to 8 app emotions; confidence, top-5 scores, low-confidence and ambiguity flags; manual override. *Stress* and *Loneliness* are manual-only (the model has no such labels). |
| **Semantic retrieval** | `all-MiniLM-L6-v2` over **verified English translations**, with cosine similarity, configurable top-k (1–10) and no duplicates |
| **Emotion-aware ranking** | `0.8 · semantic + 0.2 · emotion-fit`, min–max normalised over the top-50 candidates. The signals are shown separately on every card. |
| **Grounded explanations** | Template notes quote the dataset translation verbatim. Optional Claude notes see only the retrieved verse, return structured JSON, and fall back to the template on any failure. |
| **Data integrity** | Two malformed source rows repaired; translations aligned by transliteration (not by number) with a 0.70 threshold; embeddings stored with a verse-id list and corpus SHA-256 |
| **Responsible defaults** | Crisis-phrase detection with helpline information; no stored text unless session history is switched on; disclaimer on every page |
| **Low-relevance notice** | If the best match scores below 0.25 cosine similarity (true for 10 of 12 off-topic test inputs and none of the 24 evaluation queries), the results are labelled as loosely related |
| **Graceful degradation** | Keyword fallback for emotions and BM25 for retrieval, each clearly labelled when active |

## Technology stack

Python 3.12 · Streamlit 1.67 · PyTorch (CPU) · Hugging Face Transformers 5 · Sentence-Transformers 6 · NumPy · Anthropic SDK (optional) · pytest · Docker

## System architecture

```mermaid
flowchart LR
    U[Check-in text] --> V[Validate] --> C[RoBERTa GoEmotions]
    C -->|failure| F[Keyword fallback]
    C --> M[Map to app emotions]
    M --> R[Resolve emotion<br/>manual override wins]
    F --> R
    R --> Q[MiniLM query embedding]
    Q --> K[Top-50 cosine candidates]
    K --> RR[Re-rank<br/>0.8 semantic + 0.2 emotion fit]
    RR --> E[Grounded notes<br/>template or Claude]
    E --> UI[Verse cards]
    V --> S{Crisis phrases?} -->|yes| H[Support message first]
```

Details: [docs/architecture.md](docs/architecture.md)

### Emotion detection workflow

```mermaid
flowchart TD
    T[Text] --> P[Trim, cap at 2000 chars, reject empty or non-text]
    P --> RB[RoBERTa: 28 sigmoid scores]
    RB --> MP[Max-pool into 8 app emotions]
    MP --> FL{Top score below 0.35?}
    FL -->|yes| LC[Low-confidence notice, suggest manual choice]
    MP --> AM{Top-2 gap below 0.10?}
    AM -->|yes| MX[Mixed-emotion notice]
    MP --> OUT[Predicted emotion and scores]
    OUT --> OV[User may override, incl. stress and loneliness]
```

### Semantic recommendation pipeline

The corpus is built offline (`scripts/build_corpus.py`):
- raw CSV (Sanskrit, transliteration, word meanings) + translation JSON
- → repair malformed rows
- → align translations by transliteration similarity
- → `data/processed/verses.jsonl` (620 translated + 81 gloss-only verses)
- → `scripts/generate_embeddings.py` → 701 × 384 normalised vectors with id list and hash.

At query time, one embedding plus one matrix–vector product is enough; no vector database is needed for 701 verses.

### RAG and explanation methodology

- **Source text is never generated.** Sanskrit, transliteration, translation and purport are rendered verbatim from the dataset with their source named.
- **Template explainer (default).** A short verbatim excerpt of the translation; a keyword theme shared by the verse and the check-in; and a reflection question used only when that theme fits the emotion. Tests check that it never mentions any verse other than the one shown.
- **LLM explainer (optional, `ANTHROPIC_API_KEY`).** The prompt contains only the retrieved verse's translation and a purport excerpt, with structured JSON output and explicit rules against quoting other verses or diagnosing. Refusals, errors and verses without a translation fall back to the template. It is implemented and unit-tested with a mocked client, but **not verified against the live API**.

## Dataset

| | |
|---|---|
| Verses | 701 (18 chapters), CSV with Devanagari, transliteration and word meanings |
| Translations | 620 verified by alignment from *Bhagavad-gītā As It Is* (A.C. Bhaktivedanta Swami Prabhupāda). 81 verses have none. |
| Validation | 23 automated checks, all passing ([results/data_validation.md](results/data_validation.md)) |

Provenance, licensing caveats and every processing step: [docs/data_provenance.md](docs/data_provenance.md).

## Screenshots

These come from the running app.

| Home | Manual override (low confidence) |
|---|---|
| <img src="docs/screenshots/01_home.jpg" width="400"> | <img src="docs/screenshots/03_manual_override.jpg" width="400"> |
| **Verse card with labelled notes** | **Explore and search** |
| <img src="docs/screenshots/04_verse_card.jpg" width="400"> | <img src="docs/screenshots/05_explore_search.jpg" width="400"> |

<img src="docs/screenshots/06_mobile.jpg" width="220" alt="Mobile layout">

## Evaluation

All numbers come from `scripts/evaluate.py`. Full tables, caveats and error analysis are in [docs/evaluation.md](docs/evaluation.md).

**Emotion classification, GoEmotions test split** (4,864 held-out comments mapped to app emotions):

| Classifier | Accuracy | Macro-F1 |
|---|---|---|
| **roberta-base-go_emotions (used)** | **0.754** | **0.678** |
| emotion-english-distilroberta-base | 0.564 | 0.324 |
| keyword fallback | 0.519 | 0.333 |

**Retrieval** on 24 queries with graded, author-curated relevance judgments (not expert-reviewed):

| Method | P@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| Original app (Sanskrit-script embeddings) | 0.017 | 0.077 | 0.022 |
| Semantic baseline (English translations) | 0.183 | 0.403 | 0.198 |
| Emotion-enriched query | 0.150 | 0.324 | 0.170 |
| Emotion-aware re-ranking | 0.183 | 0.402 | 0.196 |
| Hybrid BM25 + semantic | 0.183 | 0.378 | 0.212 |
| **Re-ranking, translated verses only (app default)** | **0.200** | **0.423** | **0.196** |

**The honest takeaway.** Fixing the data (embedding English translations instead of Devanagari) gave a ~9× gain. The emotion-aware variants are **on par** with plain semantic search, with no measurable improvement on this small set. The app keeps re-ranking for its transparent emotion-fit signal, not for a claimed accuracy gain.

## Repository structure

```
app.py                      Streamlit app (Check-in · Explore · Saved · History · About)
gita_search_app.py          Backward-compatible entry point -> app.py
src/
  config.py                 pinned models, paths, ranking constants
  pipeline.py               RecommenderService (used by app, scripts, tests)
  data/                     loader (repair + alignment), validator, preprocessing
  emotion/                  classifier, taxonomy mapping, keyword fallback, safety
  retrieval/                embeddings index, retriever, ranking, BM25, query builder
  generation/               template + Claude explainers, prompt
  ui/                       CSS + escaped HTML components
  evaluation.py             IR and classification metrics
data/
  raw/                      original CSV / JSON (unchanged)
  processed/verses.jsonl    aligned corpus
  embeddings/               new index + metadata; legacy index kept for the baseline
  curated/                  draft emotion-to-verse map for human review
  eval/                     retrieval qrels, emotion check-in set
scripts/                    build_corpus, generate_embeddings, validate_dataset, evaluate, experiments
tests/                      pytest suite (unit, Streamlit AppTest, integration)
docs/                       architecture, evaluation, data provenance, screenshots
results/                    generated evaluation outputs
models/model_metadata.json  model ids, revisions, licenses, thresholds
notebooks/                  earlier unrelated RNN experiment (kept as-is)
```

## Installation

```bash
git clone https://github.com/Archi-shaw/GitaEmotionRecommender.git
cd GitaEmotionRecommender
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU-only torch
```

## Running the application

```bash
streamlit run app.py
```

The first run downloads the two pinned models (about 600 MB) into the Hugging Face cache. After that you can set `HF_HUB_OFFLINE=1` to run offline.

### Environment variables

All variables are optional; see [.env.example](.env.example). On Streamlit Cloud, set them as root-level *Secrets*.

| Variable | Default | Effect |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Enables Claude-generated, verse-grounded reflection notes (template notes otherwise) |
| `GITA_LLM_MODEL` | `claude-opus-5-5` | Model used for those notes |
| `GITA_EMOTION_MODEL` / `GITA_EMOTION_REVISION` | RoBERTa GoEmotions @ pinned sha | Emotion classifier |
| `GITA_EMBEDDING_MODEL` / `GITA_EMBEDDING_REVISION` | MiniLM-L6-v2 @ pinned sha | Embedding model (rebuild the index if changed) |
| `GITA_DISABLE_TRANSFORMER` | `0` | `1` = use the labelled keyword fallback instead of RoBERTa (low-memory hosts, tests) |
| `HF_HUB_OFFLINE` | unset | `1` = never contact the Hugging Face Hub (models must be cached) |

### Python API

There is no HTTP API. The UI, the scripts and the tests all go through one service class:

```python
from src.pipeline import RecommenderService

svc = RecommenderService.from_disk()            # loads corpus, index and models once
emotion = svc.classify("I keep worrying I will fail")
print(emotion.label, emotion.confidence, emotion.source)   # anxiety 0.4856… transformer

result = svc.recommend("I keep worrying I will fail", emotion_result=emotion,
                       manual_emotion=None, top_k=5, method="emotion_rerank")
for rec, notes in result.items:
    print(rec.verse.verse_id, rec.final_score, rec.semantic_similarity, rec.verse.translation[:60])
print(result.low_relevance, result.support_message)
```

`method` is one of `emotion_rerank` (default), `semantic`, `emotion_query`, `hybrid` or `lexical`.

## Reproducing the corpus, embeddings and evaluation

```bash
python scripts/build_corpus.py               # raw -> data/processed/verses.jsonl
python scripts/generate_embeddings.py        # skips if the current index is valid; --force to rebuild
python scripts/validate_dataset.py           # 23 checks -> results/data_validation.md
python scripts/evaluate.py all               # all metrics -> results/
```

## Running tests

```bash
pip install -r requirements-dev.txt
pytest                   # 86 unit, pipeline and Streamlit AppTest tests (fake models / keyword fallback)
pytest -m integration    # 2 tests with the real downloaded models
```

## Docker

```bash
docker build -t gita-emotion-recommender .
docker run --rm -p 8501:8501 gita-emotion-recommender
# optional: -e ANTHROPIC_API_KEY=...   |   build with --build-arg PRELOAD_MODELS=0 for a smaller image
```

The image bakes in the pinned models, so containers start without network access. This was verified locally: the image is 3.77 GB (1.9 GB of Python/torch dependencies plus 0.6 GB of models), the container reports healthy after about 6 s, and with `HF_HUB_OFFLINE=1` it classifies and retrieves through the transformer path.

## Deployment (free: Streamlit Community Cloud)

Community Cloud is free with a GitHub sign-in and needs no card. Step-by-step instructions, the host comparison and troubleshooting are in **[docs/deployment.md](docs/deployment.md)**. In short:

1. Sign in at share.streamlit.io with GitHub and choose **Create app**.
2. Select repo `Archi-shaw/GitaEmotionRecommender`, branch `main`, main file `app.py`.
3. Under *Advanced settings*, choose **Python 3.12**. The CPU-only torch wheel is pinned for 3.12.
4. Optionally add `ANTHROPIC_API_KEY` under *Secrets*, then click Deploy.

The running app measured 948 MB resident memory locally, which is under the documented ~2.7 GB per-app cap. **Status: not yet deployed.** Creating the app needs the owner's GitHub sign-in, so no live URL has been tested.

## Limitations

- Retrieval quality is modest (nDCG@10 ≈ 0.2). Situation words can outweigh emotional meaning: for example, "betrayed by a friend" retrieves verses about *friends* instead of verses about anger.
- The classifier was trained on Reddit comments. It handles negation, implicit anxiety and single words poorly. Its scores are uncalibrated.
- Stress and loneliness are manual-only.
- 81 verses have no English translation in the dataset. By default they are excluded from recommendations but remain browsable.
- The relevance judgments and check-in labels are small and author-curated.
- The translation and commentary are copyrighted by their publisher (see the provenance doc).

## Roadmap

| Area | Item | Status |
|---|---|---|
| Core | Emotion classification, semantic retrieval, emotion-aware ranking, verse presentation, grounded template notes | Done |
| Core | Claude-generated grounded notes | Implemented and mock-tested; live API not verified |
| Evaluation | GoEmotions + check-in metrics, retrieval metrics vs. baselines, qualitative review | Done |
| Evaluation | Expert-reviewed relevance judgments; larger query set; significance testing | Planned |
| Product | Saved verses (session + JSON export), Explore/search, mobile layout, opt-in history | Done |
| Product | Persistent saves; multilingual (Hindi) support | Planned |
| Research | Negation-aware, anxiety-focused emotion fine-tuning; stress/loneliness labels | Planned |
| Research | Better hybrid retrieval and instruction-tuned embedders; relevance from user feedback | Planned |

## Acknowledgements

- [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020) and the `SamLowe/roberta-base-go_emotions` model
- [Sentence-Transformers](https://www.sbert.net/) `all-MiniLM-L6-v2`
- Verse data in the schema of the open-source *gita/gita* project; translation and purports from *Bhagavad-gītā As It Is*

## Author

**Archi Shaw**. GitHub: [@Archi-shaw](https://github.com/Archi-shaw)

## License

No license has been chosen for the code yet. The Bhagavad Gita translation and commentary in `data/raw/` are third-party copyrighted text included for educational use; see [docs/data_provenance.md](docs/data_provenance.md).
# Archi-shaw-GitaEmotionRecommender
