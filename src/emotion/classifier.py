"""Transformer emotion classifier with a clearly-labelled keyword fallback."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from src.config import SETTINGS
from src.emotion.fallback import keyword_scores
from src.emotion.preprocessing import MODEL_MAX_TOKENS, CleanInput, validate_input
from src.emotion.taxonomy import APP_EMOTIONS, map_goemotions

log = logging.getLogger(__name__)

SOURCE_TRANSFORMER = "transformer"
SOURCE_FALLBACK = "keyword_fallback"


@dataclass
class EmotionResult:
    label: str  # top app-level category
    confidence: float  # raw score of that category (sigmoid / keyword share) — NOT calibrated
    scores: dict[str, float]  # app category -> score, sorted descending
    source: str  # "transformer" | "keyword_fallback"
    model_id: str | None = None
    raw_labels: list[tuple[str, float]] = field(default_factory=list)  # top GoEmotions labels
    low_confidence: bool = False
    ambiguous: bool = False
    secondary: str | None = None
    truncated: bool = False
    short_input: bool = False
    error: str | None = None  # why the fallback was used, if it was

    @property
    def is_fallback(self) -> bool:
        return self.source == SOURCE_FALLBACK

    def top(self, n: int = 3) -> list[tuple[str, float]]:
        return list(self.scores.items())[:n]


def resolve_emotion(result: EmotionResult | None, manual: str | None) -> tuple[str, str]:
    """Return (emotion, origin). A manual selection always overrides the prediction."""
    if manual and manual in APP_EMOTIONS:
        return manual, "user_selected"
    if result is None:
        return "neutral", "default"
    return result.label, "model_predicted" if not result.is_fallback else "keyword_fallback"


class EmotionClassifier:
    """Lazy-loading wrapper around ``SamLowe/roberta-base-go_emotions``.

    The model is loaded on first use (or explicitly with :meth:`load`). If loading or
    inference fails, predictions come from the keyword fallback and carry the error.
    """

    def __init__(self, model_id: str | None = None, revision: str | None = None,
                 disable_transformer: bool | None = None):
        cfg = SETTINGS.models
        self.model_id = model_id or cfg.emotion_model
        self.revision = revision or cfg.emotion_revision
        if disable_transformer is None:
            disable_transformer = cfg.disable_transformer or os.environ.get("GITA_DISABLE_TRANSFORMER") == "1"
        self.disabled = disable_transformer
        self._tokenizer = None
        self._model = None
        self._labels: list[str] = []
        self.load_error: str | None = "Transformer disabled by configuration" if self.disabled else None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    @property
    def available(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        if self._model is not None or self.disabled:
            return self._model is not None
        with self._lock:
            if self._model is not None:
                return True
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
                model = AutoModelForSequenceClassification.from_pretrained(self.model_id, revision=self.revision)
                model.eval()
                self._labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
                self._model = model
                self.load_error = None
                return True
            except Exception as exc:  # network, disk, incompatible package …
                self.load_error = f"{type(exc).__name__}: {exc}"
                log.warning("Emotion model unavailable, using keyword fallback: %s", self.load_error)
                return False

    # ---------------------------------------------------------------- inference
    def raw_scores(self, texts: list[str]) -> list[dict[str, float]]:
        """GoEmotions label -> sigmoid score for each text (requires the transformer)."""
        import torch

        if not self.load():
            raise RuntimeError(self.load_error or "model not loaded")
        enc = self._tokenizer(texts, truncation=True, max_length=MODEL_MAX_TOKENS, padding=True,
                              return_tensors="pt")
        with torch.inference_mode():
            logits = self._model(**enc).logits
        probs = torch.sigmoid(logits).cpu().numpy()
        return [dict(zip(self._labels, map(float, row))) for row in probs]

    def predict(self, text: str) -> EmotionResult:
        clean = validate_input(text)  # raises InvalidInput for empty / non-text input
        if self.load():
            try:
                raw = self.raw_scores([clean.text])[0]
                return self._from_transformer(raw, clean)
            except Exception as exc:
                self.load_error = f"Inference failed: {type(exc).__name__}: {exc}"
                log.exception("Emotion inference failed")
        return self._from_fallback(clean, self.load_error)

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[EmotionResult]:
        cleans = [validate_input(t) for t in texts]
        if not self.load():
            return [self._from_fallback(c, self.load_error) for c in cleans]
        out: list[EmotionResult] = []
        for i in range(0, len(cleans), batch_size):
            chunk = cleans[i:i + batch_size]
            for raw, c in zip(self.raw_scores([c.text for c in chunk]), chunk):
                out.append(self._from_transformer(raw, c))
        return out

    # ------------------------------------------------------------------ helpers
    def _finalise(self, scores: dict[str, float], clean: CleanInput, **kw) -> EmotionResult:
        ordered = dict(sorted(scores.items(), key=lambda kv: (-kv[1], APP_EMOTIONS.index(kv[0]))))
        items = list(ordered.items())
        label, conf = items[0]
        second_label, second = items[1] if len(items) > 1 else (None, 0.0)
        rcfg = SETTINGS.retrieval
        ambiguous = second_label is not None and (conf - second) < rcfg.ambiguity_margin and second >= 0.2
        return EmotionResult(
            label=label,
            confidence=float(conf),
            scores={k: float(v) for k, v in ordered.items()},
            low_confidence=conf < rcfg.low_confidence,
            ambiguous=ambiguous,
            secondary=second_label if ambiguous else None,
            truncated=clean.truncated,
            short_input=clean.is_short,
            **kw,
        )

    def _from_transformer(self, raw: dict[str, float], clean: CleanInput) -> EmotionResult:
        top_raw = sorted(raw.items(), key=lambda kv: -kv[1])[:5]
        return self._finalise(map_goemotions(raw), clean, source=SOURCE_TRANSFORMER, model_id=self.model_id,
                              raw_labels=[(k, float(v)) for k, v in top_raw])

    def _from_fallback(self, clean: CleanInput, error: str | None) -> EmotionResult:
        return self._finalise(keyword_scores(clean.text), clean, source=SOURCE_FALLBACK, error=error)


def scores_to_array(result: EmotionResult) -> np.ndarray:
    return np.array([result.scores.get(e, 0.0) for e in APP_EMOTIONS], dtype=np.float32)
