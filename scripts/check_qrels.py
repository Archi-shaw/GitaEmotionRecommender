"""Print the dataset text behind every judged verse so a human can audit the qrels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SETTINGS  # noqa: E402
from src.data.loader import load_corpus  # noqa: E402


def main() -> int:
    verses = {v.verse_id: v for v in load_corpus()}
    qrels = json.loads((SETTINGS.paths.eval_dir / "retrieval_qrels.json").read_text(encoding="utf-8"))
    missing = 0
    for q in qrels["queries"]:
        print(f"\n## {q['qid']} [{q['emotion']}] {q['query']}")
        for vid, grade in q["relevant"].items():
            v = verses.get(vid)
            if v is None:
                missing += 1
                print(f"  !! {vid} not in corpus")
                continue
            text = v.translation or "[gloss] " + v.retrieval_text
            print(f"  {grade} {vid:6s} {text[:150]}")
    print(f"\nmissing ids: {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
