"""Contextual query construction."""

from __future__ import annotations

from src.data.preprocessing import normalise_query
from src.emotion.taxonomy import EMOTION_DESCRIPTORS


def build_query(text: str, emotion: str | None = None) -> str:
    """Emotion-enriched query: the user's words followed by a short emotion descriptor.

    ``neutral`` (or no emotion) leaves the query unchanged so that factual questions
    are not pushed towards an emotional reading.
    """
    base = normalise_query(text)
    if not emotion or emotion == "neutral" or emotion not in EMOTION_DESCRIPTORS:
        return base
    return f"{base}. Feeling: {EMOTION_DESCRIPTORS[emotion]}."
