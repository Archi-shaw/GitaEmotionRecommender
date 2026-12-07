"""Input validation for free-text emotion check-ins."""

from __future__ import annotations

from dataclasses import dataclass

from src.data.preprocessing import normalise_query

MIN_CHARS = 3
MAX_CHARS = 2000  # hard cap on user input; longer input is truncated, not rejected
MODEL_MAX_TOKENS = 128  # RoBERTa token budget used at inference


@dataclass
class CleanInput:
    text: str
    truncated: bool
    word_count: int

    @property
    def is_short(self) -> bool:
        return self.word_count < 3


class InvalidInput(ValueError):
    pass


def validate_input(text: str | None) -> CleanInput:
    cleaned = normalise_query(text or "")
    if not cleaned:
        raise InvalidInput("Please describe how you are feeling.")
    if not any(ch.isalpha() for ch in cleaned):
        raise InvalidInput("Please describe how you are feeling in words.")
    if len(cleaned) < MIN_CHARS:
        raise InvalidInput("Please write a little more so the feeling can be understood.")
    truncated = len(cleaned) > MAX_CHARS
    if truncated:
        cleaned = cleaned[:MAX_CHARS].rsplit(" ", 1)[0]
    return CleanInput(text=cleaned, truncated=truncated, word_count=len(cleaned.split()))
