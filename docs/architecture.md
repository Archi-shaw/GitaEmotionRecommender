# Architecture

```mermaid
flowchart LR
    U[User check-in text] --> V[Validation<br/>src/emotion/preprocessing.py]
    V --> S{Crisis phrases?<br/>src/emotion/safety.py}
    S -- yes --> H[Support message<br/>shown first]
    V --> C[Emotion classifier<br/>RoBERTa GoEmotions<br/>src/emotion/classifier.py]
    C -- load/inference failure --> F[Keyword fallback<br/>labelled, not ML]
    C --> M[Map 28 labels → app categories<br/>src/emotion/taxonomy.py]
    F --> R
    M --> R[Resolve emotion<br/>manual override wins]
    R --> Q[Query embedding<br/>MiniLM-L6-v2]
    Q --> K[Cosine top-50 candidates<br/>src/retrieval/retriever.py]
    K --> RR[Re-rank: 0.8·semantic + 0.2·emotion fit<br/>src/retrieval/ranking.py]
    RR --> E[Grounded notes<br/>template or Claude<br/>src/generation/explanation.py]
    E --> UI[Verse cards<br/>source text ≠ generated notes]
    subgraph Offline
      RAW[raw CSV + translation JSON] --> AL[Repair + verified alignment<br/>src/data/loader.py] --> CORPUS[(verses.jsonl)]
      CORPUS --> EMB[(verse embeddings<br/>+ id list + corpus hash)]
    end
    CORPUS -.-> K
    EMB -.-> K
```

## Modules

| Path | Responsibility |
|---|---|
| `app.py` | Streamlit UI: Check-in, Explore, Saved, History and About pages. Models are cached with `st.cache_resource`. |
| `src/config.py` | Paths, pinned model ids and revisions, and ranking constants. Overridable with environment variables. |
| `src/pipeline.py` | `RecommenderService`: the single entry point used by the app, the scripts and the tests. |
| `src/data/loader.py` | Row repair, transliteration-based alignment, corpus build/save/load (`Verse` dataclass). |
| `src/data/validator.py` | Structured validation report for the raw files, the corpus and the embedding index. |
| `src/emotion/` | Input validation, taxonomy and mapping, transformer classifier, keyword fallback, crisis-phrase detection. |
| `src/retrieval/` | Embedding index (with id and hash checks), BM25, query builder, ranking formula, retriever. |
| `src/generation/` | Template explainer (default) and optional Claude explainer (RAG over the retrieved verse only). |
| `src/ui/` | CSS and HTML fragments (all dataset and user text is escaped). |
| `src/evaluation.py` | Metric implementations (P@k, R@k, MRR, nDCG, classification report). |
| `scripts/` | Corpus build, embedding generation, validation, evaluation, experiments, model pre-download. |

## Key design decisions

- **Stable identity over row order.** The embeddings file is stored with its `verse_ids` list and a SHA-256 of the embedded text. `load_index` refuses to serve vectors that don't match the current corpus.
- **Separate scores.** Classifier confidence, semantic similarity, emotion fit and the final ranking score are kept and displayed separately. None of them is presented as a probability.
- **Manual-only categories.** Stress and loneliness are offered in the UI, but the transformer never claims them, because GoEmotions has no such labels.
- **No invented labels.** The emotion→verse map is a draft for human review and affects ranking only for rows marked `reviewed`. Emotion fit is computed (verse ↔ emotion-description similarity), not annotated.
- **Graceful degradation.** If the emotion model is missing, the keyword fallback is used and labelled. If the embedding model is missing, BM25 keyword retrieval is used and labelled. If the LLM is missing or fails, template notes are used and the reason is noted.
- **Privacy.** Check-in text is kept in Streamlit session state only. History is opt-in, session-only and never written to disk.
- **Performance.** Models load once per process. Queries need one embedding and one 701×384 matrix-vector product (no vector database needed). The emotion model is pinned to at most 4 CPU threads.

## Runtime footprint (measured locally, CPU)

| Item | Size or time |
|---|---|
| Corpus + embeddings | ≈ 3 MB |
| all-MiniLM-L6-v2 | ≈ 90 MB |
| roberta-base-go_emotions (safetensors) | ≈ 500 MB |
| Cold start with cached models | ≈ 10–15 s |
| Warm classification + retrieval | ≈ 0.1–0.2 s |
| Streamlit server RSS, both models loaded | 948 MB (measured) |
