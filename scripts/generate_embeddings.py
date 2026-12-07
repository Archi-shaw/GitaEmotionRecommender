"""Generate the English verse-embedding index (+ metadata) reproducibly.

Usage:
    python scripts/generate_embeddings.py            # build only if missing or stale
    python scripts/generate_embeddings.py --force    # rebuild unconditionally

The legacy file data/embeddings/gita_embeddings.npy is never overwritten.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SETTINGS  # noqa: E402
from src.data.loader import build_corpus, load_corpus, save_corpus  # noqa: E402
from src.retrieval.embeddings import (  # noqa: E402
    EmbeddingError,
    build_index,
    load_index,
    load_sentence_model,
    save_index,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if the current index is valid")
    ap.add_argument("--rebuild-corpus", action="store_true", help="rebuild verses.jsonl from raw files first")
    args = ap.parse_args()

    if args.rebuild_corpus or not SETTINGS.paths.processed_verses.exists():
        save_corpus(build_corpus())
    verses = load_corpus()

    if not args.force:
        try:
            load_index(verses)
            print("Existing embedding index is valid for the current corpus; nothing to do (use --force).")
            return 0
        except EmbeddingError as exc:
            print(f"Rebuilding index: {exc}")

    model = load_sentence_model()
    embeddings, meta = build_index(model, verses)
    save_index(embeddings, meta)
    load_index(verses)  # round-trip validation
    print(f"Saved {embeddings.shape} embeddings to {SETTINGS.paths.embeddings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
