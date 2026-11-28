"""Sentence-embedding model loading and the persisted verse-embedding index."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import SETTINGS
from src.data.loader import Verse

log = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    pass


def corpus_fingerprint(verses: list[Verse]) -> str:
    h = hashlib.sha256()
    for v in verses:
        h.update(v.verse_id.encode())
        h.update(b"\x00")
        h.update(v.retrieval_text.encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def load_sentence_model(model_name: str | None = None, revision: str | None = None):
    """Load the SentenceTransformer. Raises EmbeddingError with a readable message on failure."""
    cfg = SETTINGS.models
    if model_name is None:  # the pinned revision belongs to the configured model only
        model_name, revision = cfg.embedding_model, revision or cfg.embedding_revision
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name, revision=revision, device="cpu")
    except Exception as exc:  # network failure, missing package, corrupt cache …
        raise EmbeddingError(f"Could not load embedding model '{model_name or cfg.embedding_model}': {exc}") from exc


def encode(model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                        show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def build_index(model, verses: list[Verse]) -> tuple[np.ndarray, dict]:
    embeddings = encode(model, [v.retrieval_text for v in verses])
    cfg = SETTINGS.models
    meta = {
        "model": cfg.embedding_model,
        "revision": cfg.embedding_revision,
        "text_field": "retrieval_text (verified translation, else English word-meaning glosses)",
        "normalized": True,
        "dimension": int(embeddings.shape[1]),
        "count": int(embeddings.shape[0]),
        "corpus_sha256": corpus_fingerprint(verses),
        "verse_ids": [v.verse_id for v in verses],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return embeddings, meta


def save_index(embeddings: np.ndarray, meta: dict, path: Path | None = None, meta_path: Path | None = None) -> None:
    path = path or SETTINGS.paths.embeddings
    meta_path = meta_path or SETTINGS.paths.embeddings_meta
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_index(verses: list[Verse], path: Path | None = None, meta_path: Path | None = None) -> np.ndarray:
    """Load embeddings and verify they belong to *this* corpus, row by row."""
    path = path or SETTINGS.paths.embeddings
    meta_path = meta_path or SETTINGS.paths.embeddings_meta
    if not path.exists() or not meta_path.exists():
        raise EmbeddingError(f"Embedding index not found ({path.name}); run scripts/generate_embeddings.py")
    embeddings = np.load(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if embeddings.ndim != 2 or embeddings.shape[0] != len(verses):
        raise EmbeddingError(f"Embedding rows ({embeddings.shape}) do not match corpus size ({len(verses)})")
    if embeddings.shape[1] != meta.get("dimension"):
        raise EmbeddingError("Embedding dimension does not match metadata")
    if meta.get("verse_ids") != [v.verse_id for v in verses]:
        raise EmbeddingError("Embedding verse-id order does not match corpus; regenerate embeddings")
    if meta.get("corpus_sha256") != corpus_fingerprint(verses):
        raise EmbeddingError("Corpus text changed since embeddings were built; regenerate embeddings")
    if meta.get("model") != SETTINGS.models.embedding_model:
        raise EmbeddingError(f"Index was built with {meta.get('model')}, configured model is "
                             f"{SETTINGS.models.embedding_model}")
    return embeddings.astype(np.float32, copy=False)
