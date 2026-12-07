"""Build data/processed/verses.jsonl from the raw sources (verified alignment)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import build_corpus, save_corpus  # noqa: E402


def main() -> None:
    verses = build_corpus()
    path = save_corpus(verses)
    src = Counter(v.retrieval_text_source for v in verses)
    print(f"Wrote {len(verses)} verses to {path}")
    print(f"Retrieval text source: {dict(src)}")
    shifted = [(v.verse_id, v.translation_ref) for v in verses if v.translation_ref and v.translation_ref != v.verse_id]
    print(f"Verses whose aligned translation id differs from their own id: {shifted}")


if __name__ == "__main__":
    main()
