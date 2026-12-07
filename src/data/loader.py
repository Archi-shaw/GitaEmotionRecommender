"""Load the raw sources, align them on verified verse identity, and build the corpus.

Sources (see docs/data_provenance.md):

* ``data/raw/gita_dataset.csv`` — 701 verses: Devanagari text, transliteration and
  word-by-word meanings. No English translation.
* ``data/raw/gita_full.json`` — 627 entries with an English translation and purport
  from a different edition, whose verse numbering differs in places (e.g. chapter 1
  is shifted by one verse after 1.36) and which merges some verses.

Translations are therefore attached only after a *verified* alignment: for each CSV
verse we pick the entry in the same chapter whose transliteration is most similar,
and accept it only if the similarity is at least ``ALIGNMENT_THRESHOLD``.
"""

from __future__ import annotations

import csv
import difflib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from src.config import SETTINGS
from src.data.preprocessing import (
    clean_multiline,
    clean_sanskrit,
    gloss_english,
    transliteration_key,
)

ALIGNMENT_THRESHOLD = 0.70
REQUIRED_CSV_COLUMNS = ("chapter_number", "verse_number", "text", "transliteration", "word_meanings")
TRANSLATION_SOURCE = "gita_full.json (A.C. Bhaktivedanta Swami Prabhupāda, Bhagavad-gītā As It Is)"


class DataError(RuntimeError):
    """Raised when a dataset file is missing or structurally invalid."""


@dataclass
class Verse:
    verse_id: str  # stable identifier "chapter.verse" in the CSV's numbering
    chapter: int
    verse: int
    sanskrit: str
    transliteration: str
    word_meanings: str
    translation: str  # "" when no verified translation exists
    purport: str  # "" when absent
    translation_ref: str  # verse id of the aligned entry in gita_full.json, "" if none
    alignment_score: float
    retrieval_text: str  # English text that is embedded for semantic search
    retrieval_text_source: str  # "translation" | "word_meanings"
    data_notes: str = ""  # repairs applied to malformed source rows, if any

    @property
    def has_translation(self) -> bool:
        return bool(self.translation)

    def to_dict(self) -> dict:
        return asdict(self)


def _is_devanagari_line(line: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in line)


def repair_row(row: dict) -> tuple[dict, str]:
    """Fix the known column-shift defects in the CSV and describe what was changed.

    * A Devanagari fragment inside ``transliteration`` (e.g. 10.33) is removed.
    * If ``word_meanings`` has no ``word—meaning`` pairs and ``transliteration`` held only
      Devanagari (e.g. 11.19), the romanised text found in ``word_meanings`` is moved to
      ``transliteration`` and word meanings are marked as unavailable.
    """
    row = dict(row)
    notes = []
    translit = row.get("transliteration") or ""
    if any(_is_devanagari_line(line) for line in translit.split("\n")):
        kept = "\n".join(line for line in translit.split("\n") if not _is_devanagari_line(line)).strip()
        meanings = row.get("word_meanings") or ""
        if not kept and "—" not in meanings and meanings.strip() and not _is_devanagari_line(meanings):
            row["transliteration"], row["word_meanings"] = meanings, ""
            notes.append("Source row had transliteration in the word-meanings column; moved it. "
                         "Word meanings are unavailable for this verse.")
        else:
            row["transliteration"] = kept
            notes.append("Removed a stray Devanagari fragment from the source transliteration.")
    return row, " ".join(notes)


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise DataError(f"Dataset not found: {path}")
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise DataError(f"{path.name} is missing required columns: {missing}")
        return list(reader)


def read_translation_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise DataError(f"{path.name} must contain a JSON list")
    return data


def _align(rows: list[dict], translations: list[dict]) -> dict[str, tuple[dict, float]]:
    """Return {csv_verse_id: (translation_entry, similarity)} for verified matches only."""
    by_chapter: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    for entry in translations:
        try:
            by_chapter[int(entry["chapter"])].append((transliteration_key(entry.get("sanskrit")), entry))
        except (KeyError, TypeError, ValueError):
            continue

    matches: dict[str, tuple[dict, float]] = {}
    used: dict[str, str] = {}
    for row in rows:
        try:
            chapter = int(row["chapter_number"])
        except (TypeError, ValueError):
            continue  # reported as a DataError by build_corpus
        key = transliteration_key(row.get("transliteration"))
        if not key or chapter not in by_chapter:
            continue
        best_score, best_entry = 0.0, None
        for cand_key, entry in by_chapter[chapter]:
            if not cand_key:
                continue
            score = difflib.SequenceMatcher(None, key, cand_key, autojunk=False).ratio()
            if score > best_score:
                best_score, best_entry = score, entry
        if best_entry is None or best_score < ALIGNMENT_THRESHOLD:
            continue
        vid = f"{chapter}.{row['verse_number']}"
        ref = str(best_entry.get("verse_id"))
        if ref in used:  # never attach one translation to two different verses
            prev = used[ref]
            if matches[prev][1] >= best_score:
                continue
            del matches[prev]
        used[ref] = vid
        matches[vid] = (best_entry, round(best_score, 4))
    return matches


def build_corpus(csv_path: Path | None = None, translation_path: Path | None = None) -> list[Verse]:
    """Build the aligned verse corpus from the raw files (deterministic, CSV order)."""
    paths = SETTINGS.paths
    repaired = [repair_row(r) for r in read_csv_rows(csv_path or paths.raw_csv)]
    rows = [r for r, _ in repaired]
    notes_by_row = [n for _, n in repaired]
    translations = read_translation_json(translation_path or paths.raw_full_json)
    matches = _align(rows, translations)

    verses: list[Verse] = []
    seen: set[str] = set()
    for row, note in zip(rows, notes_by_row):
        try:
            chapter, verse_no = int(row["chapter_number"]), int(row["verse_number"])
        except (TypeError, ValueError) as exc:
            raise DataError(f"Invalid chapter/verse identifier in row {row.get('id')}") from exc
        vid = f"{chapter}.{verse_no}"
        if vid in seen:  # de-duplicate on the stable identifier
            continue
        seen.add(vid)
        entry, score = matches.get(vid, ({}, 0.0))
        translation = clean_multiline(entry.get("translation"))
        word_meanings = clean_multiline(row.get("word_meanings"))
        if translation:
            retrieval_text, source = translation, "translation"
        else:
            retrieval_text, source = gloss_english(word_meanings), "word_meanings"
        verses.append(
            Verse(
                verse_id=vid,
                chapter=chapter,
                verse=verse_no,
                sanskrit=clean_sanskrit(row.get("text")),
                transliteration=clean_multiline(row.get("transliteration")),
                word_meanings=word_meanings,
                translation=translation,
                purport=clean_multiline(entry.get("purport")) if translation else "",
                translation_ref=str(entry.get("verse_id", "")) if translation else "",
                alignment_score=score if translation else 0.0,
                retrieval_text=retrieval_text,
                retrieval_text_source=source,
                data_notes=note,
            )
        )
    return verses


def save_corpus(verses: list[Verse], path: Path | None = None) -> Path:
    path = path or SETTINGS.paths.processed_verses
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for v in verses:
            fh.write(json.dumps(v.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_corpus(path: Path | None = None, rebuild_if_missing: bool = True) -> list[Verse]:
    """Load the processed corpus, rebuilding it from raw files if necessary."""
    path = path or SETTINGS.paths.processed_verses
    if not path.exists():
        if not rebuild_if_missing:
            raise DataError(f"Processed corpus not found: {path}")
        verses = build_corpus()
        save_corpus(verses, path)
        return verses
    verses = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                verses.append(Verse(**json.loads(line)))
    if not verses:
        raise DataError(f"Processed corpus is empty: {path}")
    return verses


def chapters(verses: list[Verse]) -> list[int]:
    return sorted({v.chapter for v in verses})
