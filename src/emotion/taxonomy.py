"""Application emotion taxonomy and its documented mapping from the model's GoEmotions labels.

The classifier (``SamLowe/roberta-base-go_emotions``) predicts the 28 GoEmotions labels
(Demszky et al., 2020). The app works with a smaller, reflection-oriented taxonomy.
Each app category's model score is the MAX of the sigmoid scores of the GoEmotions
labels mapped to it (the head is multi-label, so summing sigmoids would be meaningless).

Two app categories have NO GoEmotions counterpart and are therefore never predicted
by the model: ``stress`` and ``loneliness``. They can be chosen manually, and the
keyword fallback can suggest them, but the transformer path never claims them.
"""

from __future__ import annotations

APP_EMOTIONS: tuple[str, ...] = (
    "anxiety",
    "fear",
    "sadness",
    "anger",
    "confusion",
    "stress",
    "loneliness",
    "joy",
    "gratitude",
    "neutral",
)

DISPLAY_NAMES = {e: e.capitalize() for e in APP_EMOTIONS}

# GoEmotions label -> app category. ``desire`` is deliberately unmapped: in this
# context it can signal craving, longing or simple wanting, none of which fit one bucket.
GOEMOTIONS_TO_APP: dict[str, str] = {
    "nervousness": "anxiety",
    "fear": "fear",
    "sadness": "sadness",
    "grief": "sadness",
    "disappointment": "sadness",
    "remorse": "sadness",
    "embarrassment": "sadness",
    "anger": "anger",
    "annoyance": "anger",
    "disgust": "anger",
    "disapproval": "anger",
    "confusion": "confusion",
    "joy": "joy",
    "amusement": "joy",
    "excitement": "joy",
    "love": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "admiration": "joy",
    "caring": "joy",
    "gratitude": "gratitude",
    "neutral": "neutral",
    "approval": "neutral",
    "realization": "neutral",
    "curiosity": "neutral",
    "surprise": "neutral",
}
UNMAPPED_GOEMOTIONS = ("desire",)

MODEL_SUPPORTED: tuple[str, ...] = tuple(sorted(set(GOEMOTIONS_TO_APP.values()), key=APP_EMOTIONS.index))
MANUAL_ONLY: tuple[str, ...] = tuple(e for e in APP_EMOTIONS if e not in MODEL_SUPPORTED)

# Short natural-language descriptors used for (a) emotion-enriched query construction and
# (b) the emotion "prototype" embedding used by the re-ranker. They describe the emotional
# situation, not any particular verse, so they do not encode verse labels.
EMOTION_DESCRIPTORS: dict[str, str] = {
    "anxiety": "worry and anxiety about the future, outcomes and results; a restless, uneasy mind",
    "fear": "fear, being afraid of loss, failure or death; needing courage and protection",
    "sadness": "sorrow, grief and lamentation; feeling dejected and losing heart",
    "anger": "anger, resentment and frustration arising from unfulfilled desire",
    "confusion": "confusion and doubt about what is right; uncertain which duty or path to choose",
    "stress": "overwhelmed by duties, work and pressure; burdened by responsibilities",
    "loneliness": "feeling alone, isolated and unsupported; longing for connection and a true friend",
    "joy": "happiness, contentment and inner peace; satisfaction within oneself",
    "gratitude": "gratitude and devotion; offering thanks with love",
    "neutral": "seeking wisdom and understanding about life and the self",
}


def map_goemotions(scores: dict[str, float]) -> dict[str, float]:
    """Aggregate GoEmotions sigmoid scores into app categories (max-pooling)."""
    out = {e: 0.0 for e in MODEL_SUPPORTED}
    for label, score in scores.items():
        app = GOEMOTIONS_TO_APP.get(label)
        if app is not None and score > out[app]:
            out[app] = float(score)
    return out
