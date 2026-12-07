"""Validate raw data, the aligned corpus and the embedding index; write results/data_validation.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.config import SETTINGS  # noqa: E402
from src.data.loader import load_corpus  # noqa: E402
from src.data.validator import (  # noqa: E402
    ValidationReport,
    validate_corpus,
    validate_embeddings,
    validate_raw_csv,
    validate_translation_json,
)


def main() -> int:
    p = SETTINGS.paths
    report = ValidationReport()
    validate_raw_csv(p.raw_csv, report)
    validate_translation_json(p.raw_full_json, report)
    verses = load_corpus()
    validate_corpus(verses, report)
    if p.embeddings.exists() and p.embeddings_meta.exists():
        validate_embeddings(np.load(p.embeddings), json.loads(p.embeddings_meta.read_text()), verses, report)
    else:
        report.add("embedding index exists", False, "run scripts/generate_embeddings.py")
    legacy = np.load(p.legacy_embeddings)
    report.add("legacy embeddings row count", legacy.shape[0] == len(verses),
               f"{legacy.shape}; encodes CSV `full_text` (Devanagari) in CSV row order; kept for baseline only")
    md = "# Data validation\n\n" + report.as_markdown() + "\n"
    p.results_dir.mkdir(exist_ok=True)
    (p.results_dir / "data_validation.md").write_text(md, encoding="utf-8")
    print(md)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
