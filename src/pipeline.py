"""End-to-end recommendation pipeline used by the app, scripts and tests.

    text -> validation -> emotion classification -> (manual override) -> query construction
         -> embedding -> retrieval & ranking -> grounded explanation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from src.config import SETTINGS
from src.data.loader import Verse, load_corpus
from src.emotion.classifier import EmotionClassifier, EmotionResult, resolve_emotion
from src.emotion.preprocessing import validate_input
from src.emotion.safety import needs_support
from src.generation.explanation import Explanation, TemplateExplainer, get_explainer
from src.retrieval.embeddings import EmbeddingError, load_index, load_sentence_model
from src.retrieval.ranking import load_curated_map
from src.retrieval.retriever import Recommendation, Retriever

log = logging.getLogger(__name__)


@dataclass
class RecommendationSet:
    query: str
    emotion: str
    emotion_origin: str  # "model_predicted" | "user_selected" | "keyword_fallback" | "default"
    method: str
    items: list[tuple[Recommendation, Explanation]] = field(default_factory=list)
    support_message: bool = False
    warnings: list[str] = field(default_factory=list)
    top_similarity: float | None = None  # best cosine similarity among results (None for keyword retrieval)
    low_relevance: bool = False  # top_similarity below SETTINGS.retrieval.low_relevance


class RecommenderService:
    def __init__(self, verses: list[Verse], retriever: Retriever, classifier: EmotionClassifier,
                 explainer=None, warnings: list[str] | None = None):
        self.verses = verses
        self.retriever = retriever
        self.classifier = classifier
        self.explainer = explainer or TemplateExplainer()
        self.startup_warnings = warnings or []

    @classmethod
    def from_disk(cls, load_emotion_model: bool = True, prefer_llm: bool = True) -> "RecommenderService":
        warnings: list[str] = []
        verses = load_corpus()
        model = embeddings = None
        try:
            model = load_sentence_model()
            embeddings = load_index(verses)
        except EmbeddingError as exc:
            warnings.append(f"Semantic search unavailable, using keyword (BM25) retrieval: {exc}")
            model = embeddings = None
        retriever = Retriever(verses, embeddings, model, load_curated_map(SETTINGS.paths.emotion_verse_map))
        classifier = EmotionClassifier()
        if load_emotion_model and not classifier.load():
            warnings.append(f"Emotion model unavailable, keyword fallback active: {classifier.load_error}")
        return cls(verses, retriever, classifier, get_explainer(prefer_llm), warnings)

    def classify(self, text: str) -> EmotionResult:
        return self.classifier.predict(text)

    def recommend(self, text: str, emotion_result: EmotionResult | None = None, manual_emotion: str | None = None,
                  top_k: int | None = None, method: str = "emotion_rerank", explainer=None,
                  translated_only: bool = True) -> RecommendationSet:
        explainer = explainer or self.explainer
        clean = validate_input(text)
        if emotion_result is None and not manual_emotion:
            emotion_result = self.classify(clean.text)
        emotion, origin = resolve_emotion(emotion_result, manual_emotion)
        recs = self.retriever.search(clean.text, emotion=emotion, method=method, top_k=top_k,
                                     translated_only=translated_only)
        result = RecommendationSet(clean.text, emotion, origin, recs[0].method if recs else method,
                                   support_message=needs_support(clean.text))
        if not self.retriever.semantic_available:
            result.warnings.append("Keyword retrieval is active because the embedding model could not be loaded.")
        sims = [r.semantic_similarity for r in recs if r.semantic_similarity is not None]
        if sims:
            result.top_similarity = max(sims)
            result.low_relevance = result.top_similarity < SETTINGS.retrieval.low_relevance
        for rec in recs:
            result.items.append((rec, explainer.explain(rec.verse, clean.text, emotion)))
        return result
