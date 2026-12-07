"""Central configuration: paths, model identifiers and pinned revisions.

Every value can be overridden with an environment variable so the same code
runs locally, in Docker and on Streamlit Community Cloud without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    raw_csv: Path = ROOT / "data" / "raw" / "gita_dataset.csv"
    raw_json: Path = ROOT / "data" / "raw" / "gita.json"
    raw_full_json: Path = ROOT / "data" / "raw" / "gita_full.json"
    processed_verses: Path = ROOT / "data" / "processed" / "verses.jsonl"
    embeddings: Path = ROOT / "data" / "embeddings" / "verse_embeddings_minilm.npy"
    embeddings_meta: Path = ROOT / "data" / "embeddings" / "verse_embeddings_minilm.meta.json"
    legacy_embeddings: Path = ROOT / "data" / "embeddings" / "gita_embeddings.npy"
    emotion_verse_map: Path = ROOT / "data" / "curated" / "emotion_verse_map.csv"
    eval_dir: Path = ROOT / "data" / "eval"
    results_dir: Path = ROOT / "results"
    model_metadata: Path = ROOT / "models" / "model_metadata.json"


@dataclass(frozen=True)
class ModelConfig:
    # Sentence embedding model (unchanged from the original app).
    embedding_model: str = _env("GITA_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_revision: str = _env("GITA_EMBEDDING_REVISION", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    # Emotion classifier: RoBERTa-base fine-tuned on GoEmotions (28 labels, multi-label, sigmoid head).
    emotion_model: str = _env("GITA_EMOTION_MODEL", "SamLowe/roberta-base-go_emotions")
    emotion_revision: str = _env("GITA_EMOTION_REVISION", "d75048347613a25d77de8cf6412eaae9fa7b26be")
    # Optional LLM for grounded explanations. Disabled unless a key is present.
    llm_provider: str = _env("GITA_LLM_PROVIDER", "anthropic")
    llm_model: str = _env("GITA_LLM_MODEL", "claude-opus-5-5")
    # Set GITA_DISABLE_TRANSFORMER=1 to force the keyword fallback (useful for tests / tiny hosts).
    disable_transformer: bool = _env("GITA_DISABLE_TRANSFORMER", "0") == "1"


@dataclass(frozen=True)
class RetrievalConfig:
    default_top_k: int = 5
    max_top_k: int = 10
    candidate_pool: int = 50  # semantic candidates considered by the re-ranker
    # Final score = alpha * semantic + beta * emotion_relevance (both min-max normalised over the pool)
    alpha: float = 0.8
    beta: float = 0.2
    # Hybrid retrieval weight for BM25 (lexical) vs semantic, used only by the "hybrid" method.
    hybrid_lexical_weight: float = 0.3
    # Classifier thresholds (raw sigmoid scores, NOT calibrated probabilities).
    low_confidence: float = 0.35
    ambiguity_margin: float = 0.10
    # Retrieval: if the best cosine similarity among results is below this, the results are flagged as
    # only loosely related. Chosen from measurements: all 24 evaluation queries had a top-1 similarity
    # >= 0.259, while 10 of 12 off-topic inputs (recipes, weather, gibberish) scored below 0.25.
    low_relevance: float = 0.25


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)


SETTINGS = Settings()
