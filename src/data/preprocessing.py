"""Text normalisation helpers for verse records."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"[ \t]+")
_MULTI_NL = re.compile(r"\n{2,}")
_VERSE_MARK = re.compile(r"।।\s*\d+\.\d+\s*।।")


def clean_multiline(text: str | None) -> str:
    """Strip trailing spaces and collapse blank lines while keeping line breaks."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n")
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    return _MULTI_NL.sub("\n", "\n".join(lines)).strip()


_HALF_VERSE = re.compile(r"।(?=[^\s।])")


def clean_sanskrit(text: str | None) -> str:
    """Devanagari verse text without the trailing ``।।1.1।।`` marker.

    Some source rows omit the line break after the half-verse danda (``।``); one is
    inserted there for display. Only whitespace changes; the characters are untouched.
    """
    text = _VERSE_MARK.sub("", text or "")
    return clean_multiline(_HALF_VERSE.sub("।\n", text))


def transliteration_key(text: str | None) -> str:
    """Scheme-insensitive key used to align two romanisations of the same verse.

    The CSV uses a simplified scheme (``kṣhetre``, ``uvācha``) while the
    translation JSON uses IAST (``kṣetre``, ``uvāca``). Stripping diacritics and
    the letter ``h`` makes the two comparable.
    """
    s = unicodedata.normalize("NFD", (text or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("sh", "s").replace("ch", "c").replace("h", "")
    return re.sub(r"[^a-z]", "", s)


def gloss_english(word_meanings: str | None) -> str:
    """Extract the English side of ``sanskrit—english; ...`` word-meaning pairs."""
    if not word_meanings:
        return ""
    parts = []
    for chunk in str(word_meanings).replace("\n", " ").split(";"):
        if "—" in chunk:
            parts.append(chunk.split("—", 1)[1].strip())
    return ", ".join(p for p in parts if p)


def normalise_query(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return _WS.sub(" ", text.replace("\n", " ")).strip()
