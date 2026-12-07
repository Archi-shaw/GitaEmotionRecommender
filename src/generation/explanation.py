"""Grounded explanations for recommended verses.

Two providers:

* ``TemplateExplainer`` (default, deterministic). Builds the explanation from the
  verse's own translation plus a small theme lexicon. It is NOT a language model and
  is labelled "template" in the UI.
* ``LLMExplainer`` (optional). Retrieval-augmented generation with Claude via the
  Anthropic SDK, enabled only when ``ANTHROPIC_API_KEY`` is set. The prompt contains
  only the retrieved verse. Any failure falls back to the template explainer.

Source text (Sanskrit, translation, commentary) is never produced here; it is always
shown verbatim from the dataset, separately from these generated notes.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

from src.config import SETTINGS
from src.data.loader import Verse
from src.emotion.taxonomy import DISPLAY_NAMES
from src.generation.prompts import OUTPUT_SCHEMA, SYSTEM_PROMPT, USER_TEMPLATE
from src.retrieval.lexical import tokenize

log = logging.getLogger(__name__)

# theme -> (cue words in the verse/query, short description, reflection prompt)
THEMES: dict[str, tuple[tuple[str, ...], str, str]] = {
    "action without attachment to results": (
        ("fruit", "fruits", "result", "results", "duty", "duties", "work", "action", "activities", "prescribed"),
        "action and attachment to its results",
        "Which part of this situation is your action, and which part is the outcome you cannot control?"),
    "steadiness of mind": (
        ("mind", "restless", "steady", "equanimity", "equipoised", "control", "controlled", "senses", "peace",
         "tranquil", "calm", "worry", "anxious", "overwhelmed", "pressure"),
        "the mind and its steadiness",
        "What is one small practice that could steady your mind today, even for a few minutes?"),
    "enduring change": (
        ("happiness", "distress", "pleasure", "pain", "heat", "cold", "tolerate", "temporary", "appearance",
         "disappearance", "dualities"),
        "pleasure, pain and their passing nature",
        "If this feeling is temporary, how might you carry it more patiently?"),
    "fear and courage": (
        ("fear", "fearless", "afraid", "courage", "weakness", "impotence", "faint", "heart", "scared", "failure",
         "failing"),
        "fear, weakness of heart and courage",
        "What would you do next if fear had a little less say in the decision?"),
    "anger and desire": (
        ("anger", "angry", "wrath", "lust", "desire", "desires", "greed", "attachment", "frustrated", "resentment"),
        "desire and anger",
        "What desire or expectation sits underneath the anger you feel?"),
    "grief and the self": (
        ("grieve", "lament", "lamentation", "sorrow", "death", "dies", "soul", "eternal", "body", "birth", "loss",
         "sad", "grief"),
        "death, grief and the enduring self",
        "What in you, or in the person you miss, feels larger than this moment of loss?"),
    "doubt and clear duty": (
        ("doubt", "confused", "confusion", "bewildered", "perplexed", "decide", "decision", "knowledge", "wisdom",
         "duty", "dharma", "path"),
        "doubt, knowledge and one's own duty",
        "Setting aside what others expect, what does your own sense of duty suggest here?"),
    "friendship and support": (
        ("friend", "friends", "alone", "lonely", "well-wisher", "dear", "love", "devotee", "shelter", "refuge"),
        "friendship, love and refuge",
        "How could you be a better friend to yourself this week?"),
    "devotion and gratitude": (
        ("devotion", "devotional", "offer", "offering", "worship", "surrender", "grateful", "thankful", "love"),
        "devotion and offering",
        "What could you offer today, with gratitude, without expecting anything back?"),
    "contentment": (
        ("satisfied", "content", "joy", "happy", "happiness", "self", "bliss", "peaceful", "satisfaction"),
        "inner happiness and contentment",
        "What already gives you a quiet sense of enough?"),
}


# Which themes plausibly speak to each emotion (used only to pick a fitting reflection).
EMOTION_THEMES: dict[str, tuple[str, ...]] = {
    "anxiety": ("action without attachment to results", "steadiness of mind", "fear and courage", "enduring change"),
    "fear": ("fear and courage", "grief and the self", "action without attachment to results", "steadiness of mind"),
    "sadness": ("grief and the self", "enduring change", "fear and courage", "friendship and support"),
    "anger": ("anger and desire", "steadiness of mind"),
    "confusion": ("doubt and clear duty", "action without attachment to results"),
    "stress": ("action without attachment to results", "steadiness of mind", "enduring change"),
    "loneliness": ("friendship and support", "devotion and gratitude", "steadiness of mind"),
    "joy": ("contentment", "enduring change", "devotion and gratitude"),
    "gratitude": ("devotion and gratitude", "contentment"),
    "neutral": tuple(),
}
GENERIC_REFLECTION = "Read the verse slowly once more. Which phrase stands out to you, and why?"


@dataclass
class Explanation:
    teaching: str
    relevance: str
    reflection: str
    provider: str  # "template" | "llm:<model>"
    themes: list[str]
    grounded_quote: str  # verbatim excerpt from the dataset translation, or "" if none
    note: str | None = None  # e.g. why the LLM was not used


def _first_sentences(text: str, max_chars: int = 260) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out = ""
    for s in sentences:
        if len(out) + len(s) > max_chars and out:
            break
        out = (out + " " + s).strip()
    return out


def detect_themes(text: str, limit: int = 2) -> list[str]:
    toks = set(tokenize(text))
    scored = []
    for name, (cues, _, _) in THEMES.items():
        hits = sum(1 for c in cues if c in toks)
        if hits:
            scored.append((hits, name))
    scored.sort(key=lambda x: (-x[0], list(THEMES).index(x[1])))
    return [n for _, n in scored[:limit]]


class TemplateExplainer:
    provider = "template"

    def explain(self, verse: Verse, query: str, emotion: str) -> Explanation:
        source_text = verse.translation or verse.retrieval_text
        verse_themes = detect_themes(source_text, limit=3)
        query_themes = set(detect_themes(query, limit=3))
        shared = [t for t in verse_themes if t in query_themes]
        fitting = [t for t in verse_themes if t in EMOTION_THEMES.get(emotion, ())]
        themes = shared or fitting or verse_themes
        emotion_name = DISPLAY_NAMES.get(emotion, emotion).lower()

        if verse.translation:
            quote = _first_sentences(verse.translation)
            teaching = f"In the dataset translation of {verse.verse_id}: “{quote}”"
            if themes:
                teaching += f" Its wording touches on the theme of {THEMES[themes[0]][1]}."
        else:
            quote = ""
            teaching = ("This dataset has no English translation for this verse; it was matched using its "
                        "word-by-word meanings, shown below. Read those meanings directly rather than relying "
                        "on a summary.")

        if shared:
            relevance = (f"You described feeling {emotion_name}, and both your words and this verse relate to "
                         f"{THEMES[shared[0]][1]}. Whether its teaching fits your situation is for you to judge.")
        elif themes:
            relevance = (f"This verse was ranked close in meaning to what you wrote while feeling {emotion_name}. "
                         f"It relates to {THEMES[themes[0]][1]}; consider whether that applies to your situation.")
        else:
            relevance = (f"This verse was ranked close in meaning to what you wrote while feeling {emotion_name}. "
                         "No specific shared theme was detected, so its relevance may be indirect.")

        # Only use a theme's reflection question when the theme genuinely connects to the reader.
        reflection = THEMES[themes[0]][2] if (shared or fitting) else GENERIC_REFLECTION
        return Explanation(teaching, relevance, reflection, self.provider, themes[:2], quote)


class LLMExplainer:
    """Claude-backed grounded explanation. Constructed only when an API key is configured."""

    def __init__(self, model: str | None = None, client=None):
        self.model = model or SETTINGS.models.llm_model
        self.provider = f"llm:{self.model}"
        self._client = client
        self._fallback = TemplateExplainer()

    @staticmethod
    def configured() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(timeout=30.0, max_retries=1)
        return self._client

    def explain(self, verse: Verse, query: str, emotion: str) -> Explanation:
        if not verse.translation:
            exp = self._fallback.explain(verse, query, emotion)
            exp.note = "No translation in the dataset to ground an LLM explanation; template used."
            return exp
        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
                messages=[{"role": "user", "content": USER_TEMPLATE.format(
                    emotion=emotion, query=query[:1500], verse_id=verse.verse_id,
                    translation=verse.translation, commentary=_first_sentences(verse.purport, 1200))}],
            )
            if response.stop_reason != "end_turn":
                raise RuntimeError(f"stop_reason={response.stop_reason}")
            text = next(b.text for b in response.content if b.type == "text")
            data = json.loads(text)
            themes = detect_themes(verse.translation)
            return Explanation(data["teaching"].strip(), data["relevance"].strip(), data["reflection"].strip(),
                               self.provider, themes, _first_sentences(verse.translation))
        except Exception as exc:  # network, auth, rate limit, malformed output …
            log.warning("LLM explanation failed, using template: %s", exc)
            exp = self._fallback.explain(verse, query, emotion)
            exp.note = f"LLM unavailable ({type(exc).__name__}); template explanation shown."
            return exp


def get_explainer(prefer_llm: bool = True):
    if prefer_llm and LLMExplainer.configured():
        return LLMExplainer()
    return TemplateExplainer()
