"""Rule-based keyword fallback used ONLY when the transformer cannot be loaded.

This is not a machine-learning model and is never presented as one. Its output is
tagged ``source="keyword_fallback"`` and the UI labels it as such.
"""

from __future__ import annotations

import re

from src.emotion.taxonomy import APP_EMOTIONS

LEXICON: dict[str, tuple[str, ...]] = {
    "anxiety": ("anxious", "anxiety", "worry", "worried", "worrying", "nervous", "uneasy", "restless", "panic",
                "what if", "overthink", "tense"),
    "fear": ("afraid", "scared", "fear", "frightened", "terrified", "dread", "fearful"),
    "sadness": ("sad", "unhappy", "depressed", "grief", "grieving", "heartbroken", "cry", "crying", "hopeless",
                "miserable", "lost someone", "down", "low", "disappointed", "regret"),
    "anger": ("angry", "anger", "furious", "mad at", "rage", "irritated", "annoyed", "resent", "frustrated",
              "hate"),
    "confusion": ("confused", "confusion", "unsure", "uncertain", "don't know what", "do not know what",
                  "can't decide", "cannot decide", "dilemma", "torn between", "which path", "doubt"),
    "stress": ("stress", "stressed", "overwhelmed", "pressure", "burnout", "burned out", "exhausted",
               "too much work", "deadline", "overloaded"),
    "loneliness": ("lonely", "alone", "isolated", "no one", "nobody", "left out", "no friends", "abandoned"),
    "joy": ("happy", "joy", "joyful", "excited", "delighted", "glad", "content", "peaceful", "wonderful"),
    "gratitude": ("grateful", "thankful", "gratitude", "blessed", "thank"),
}
NEGATIONS = ("not", "no", "never", "n't", "hardly", "without")
_WORD = re.compile(r"[a-z']+")


def _negated(text: str, start: int) -> bool:
    window = _WORD.findall(text[max(0, start - 25):start])[-3:]
    return any(w in NEGATIONS or w.endswith("n't") for w in window)


def keyword_scores(text: str) -> dict[str, float]:
    """Return match-count based scores in [0, 1]. Negated cues (\"not angry\") are ignored."""
    low = " " + text.lower() + " "
    counts = {e: 0 for e in APP_EMOTIONS}
    for emotion, cues in LEXICON.items():
        for cue in cues:
            for m in re.finditer(r"(?<![a-z])" + re.escape(cue) + r"(?![a-z])", low):
                if not _negated(low, m.start()):
                    counts[emotion] += 1
    total = sum(counts.values())
    if total == 0:
        return {e: (1.0 if e == "neutral" else 0.0) for e in APP_EMOTIONS}
    return {e: counts[e] / total for e in APP_EMOTIONS}
