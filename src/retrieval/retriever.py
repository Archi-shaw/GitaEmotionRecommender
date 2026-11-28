"""Semantic / emotion-aware / hybrid verse retrieval."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from src.config import SETTINGS
from src.data.loader import Verse
from src.emotion.taxonomy import EMOTION_DESCRIPTORS
from src.retrieval.embeddings import encode
from src.retrieval.lexical import BM25
from src.retrieval.query_builder import build_query
from src.retrieval.ranking import CURATED_BONUS, combine, minmax, top_k_indices

log = logging.getLogger(__name__)

METHODS = {
    "semantic": "Semantic search (baseline): cosine similarity between the raw query and verse embeddings.",
    "emotion_query": "Emotion-enriched query: the detected emotion's descriptor is appended before embedding.",
    "emotion_rerank": "Emotion-aware re-ranking: top semantic candidates re-scored with emotion relevance.",
    "hybrid": "Hybrid: min–max fused semantic similarity and BM25 keyword score.",
    "lexical": "Keyword-only BM25 (used automatically when the embedding model is unavailable).",
}


@dataclass
class Recommendation:
    verse: Verse
    rank: int
    method: str
    final_score: float  # ranking score in [0, 1] for fused methods; cosine for pure semantic
    semantic_similarity: float | None  # cosine(query, verse); None when no embedding model
    emotion_relevance: float | None = None  # cosine(verse, emotion prototype)
    lexical_score: float | None = None  # raw BM25 score
    curated: bool = False


class Retriever:
    def __init__(self, verses: list[Verse], embeddings: np.ndarray | None, model=None,
                 curated_map: dict[str, set[str]] | None = None):
        if embeddings is not None and embeddings.shape[0] != len(verses):
            raise ValueError("embeddings and verses are misaligned")
        self.verses = verses
        self.embeddings = embeddings
        self.model = model
        self.curated_map = curated_map or {}
        self.bm25 = BM25([v.retrieval_text for v in verses])
        self._id_to_idx = {v.verse_id: i for i, v in enumerate(verses)}
        self._translated_mask = np.array([v.has_translation for v in verses], dtype=bool)
        self._prototypes: dict[str, np.ndarray] = {}

    @property
    def semantic_available(self) -> bool:
        return self.model is not None and self.embeddings is not None

    # -------------------------------------------------------------- primitives
    def embed(self, text: str) -> np.ndarray:
        return encode(self.model, [text])[0]

    def cosine(self, query_vec: np.ndarray) -> np.ndarray:
        # Embeddings are L2-normalised, so the dot product IS the cosine similarity.
        return self.embeddings @ query_vec

    def prototype(self, emotion: str) -> np.ndarray:
        if emotion not in self._prototypes:
            self._prototypes[emotion] = self.embed(EMOTION_DESCRIPTORS[emotion])
        return self._prototypes[emotion]

    def index_of(self, verse_id: str) -> int | None:
        return self._id_to_idx.get(verse_id)

    # ------------------------------------------------------------------ search
    def search(self, query: str, emotion: str | None = None, method: str = "emotion_rerank",
               top_k: int | None = None, translated_only: bool = False) -> list[Recommendation]:
        """Rank verses for ``query``.

        ``translated_only`` restricts results to verses with a verified English translation
        (verses without one can be matched only through word-meaning glosses and cannot be
        presented or explained as fully).
        """
        rcfg = SETTINGS.retrieval
        top_k = max(1, min(int(rcfg.default_top_k if top_k is None else top_k), rcfg.max_top_k))
        if method not in METHODS:
            raise ValueError(f"Unknown retrieval method: {method}")
        if not self.semantic_available:
            method = "lexical"
        if emotion in (None, "neutral") and method in ("emotion_query", "emotion_rerank"):
            method = "semantic"  # nothing emotional to add

        eligible = self._translated_mask if translated_only else None

        def masked(scores: np.ndarray) -> np.ndarray:
            return scores if eligible is None else np.where(eligible, scores, -np.inf)

        if method == "lexical":
            lex = self.bm25.scores(query)
            if eligible is not None:
                lex = np.where(eligible, lex, 0.0)
            idx = top_k_indices(lex, top_k)
            norm = minmax(lex)
            hits = [i for i in idx if lex[i] > 0]
            return [Recommendation(self.verses[i], r + 1, method, float(norm[i]), None, lexical_score=float(lex[i]))
                    for r, i in enumerate(hits)]

        if method == "semantic":
            sem = self.cosine(self.embed(query))
            return self._package(top_k_indices(masked(sem), top_k), method, sem, sem, eligible)

        if method == "emotion_query":
            sem = self.cosine(self.embed(build_query(query, emotion)))
            return self._package(top_k_indices(masked(sem), top_k), method, sem, sem, eligible)

        if method == "hybrid":
            sem = self.cosine(self.embed(query))
            lex = self.bm25.scores(query)
            w = rcfg.hybrid_lexical_weight
            final = (1 - w) * minmax(sem) + w * minmax(lex)
            return self._package(top_k_indices(masked(final), top_k), method, sem, final, eligible, lexical=lex)

        # emotion_rerank
        sem = self.cosine(self.embed(query))
        pool = top_k_indices(masked(sem), rcfg.candidate_pool)
        if eligible is not None:
            pool = pool[eligible[pool]]
        emo = self.embeddings[pool] @ self.prototype(emotion)
        final = combine(sem[pool], emo, rcfg.alpha, rcfg.beta)
        curated = np.array([self.verses[i].verse_id in self.curated_map.get(emotion, ()) for i in pool])
        final = final + CURATED_BONUS * curated
        order = top_k_indices(final, top_k)
        recs = []
        for r, j in enumerate(order):
            i = int(pool[j])
            recs.append(Recommendation(self.verses[i], r + 1, method, float(final[j]), float(sem[i]),
                                       emotion_relevance=float(emo[j]), curated=bool(curated[j])))
        return recs

    def _package(self, idx, method, sem, final, eligible=None, lexical=None) -> list[Recommendation]:
        out, seen = [], set()
        for i in idx:
            if eligible is not None and not eligible[int(i)]:
                continue  # fewer eligible verses than top_k
            v = self.verses[int(i)]
            if v.verse_id in seen:  # defensive: ids are unique, but never show a verse twice
                continue
            seen.add(v.verse_id)
            out.append(Recommendation(v, len(out) + 1, method, float(final[i]), float(sem[i]),
                                      lexical_score=float(lexical[i]) if lexical is not None else None))
        return out

    # ----------------------------------------------------------------- browse
    def keyword_search(self, query: str, limit: int = 50) -> list[Verse]:
        """Exact-substring search across translation, transliteration and word meanings."""
        q = (query or "").strip().lower()
        if not q:
            return []
        hits = [v for v in self.verses
                if q in v.translation.lower() or q in v.word_meanings.lower() or q in v.transliteration.lower()]
        return hits[:limit]
