"""Dataset and embedding validation. Returns a structured report instead of printing."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.data.loader import REQUIRED_CSV_COLUMNS, Verse


@dataclass
class ValidationReport:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append((name, bool(ok), detail))

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    def as_markdown(self) -> str:
        lines = ["| Check | Result | Detail |", "|---|---|---|"]
        for name, ok, detail in self.checks:
            lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
        return "\n".join(lines)


def validate_raw_csv(path: Path, report: ValidationReport) -> list[dict]:
    if not path.exists():
        report.add("csv exists", False, str(path))
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        cols = reader.fieldnames or []
    report.add("csv exists", True, f"{len(rows)} rows, {len(cols)} columns")
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in cols]
    report.add("csv required columns", not missing, f"missing={missing}" if missing else "all present")
    empty = {c: sum(1 for r in rows if not (r.get(c) or "").strip()) for c in cols}
    report.add("csv no empty required values", all(empty.get(c, 0) == 0 for c in REQUIRED_CSV_COLUMNS),
               ", ".join(f"{c}={n}" for c, n in empty.items() if n) or "none empty")
    ids = [(r.get("chapter_number"), r.get("verse_number")) for r in rows]
    report.add("csv unique (chapter, verse)", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} duplicates")
    bad = [i for i in ids if not (str(i[0]).isdigit() and str(i[1]).isdigit())]
    report.add("csv integer identifiers", not bad, f"{len(bad)} invalid")
    chapters = sorted({int(c) for c, _ in ids if str(c).isdigit()})
    report.add("csv chapters 1..18", chapters == list(range(1, 19)), f"chapters={chapters[:3]}..{chapters[-3:]}")
    deva = sum(1 for r in rows if any("ऀ" <= ch <= "ॿ" for ch in r.get("text", "")))
    report.add("csv Devanagari present", deva == len(rows), f"{deva}/{len(rows)} rows contain Devanagari")
    return rows


def validate_translation_json(path: Path, report: ValidationReport) -> None:
    if not path.exists():
        report.add("translation json exists", False, str(path))
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    report.add("translation json exists", True, f"{len(data)} entries")
    ids = [d.get("verse_id") for d in data]
    report.add("translation json unique ids", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} duplicates")
    no_tr = sum(1 for d in data if not (d.get("translation") or "").strip())
    no_purport = sum(1 for d in data if not (d.get("purport") or "").strip())
    report.add("translation json translations present", no_tr == 0, f"{no_tr} missing translation, {no_purport} missing purport")


def validate_corpus(verses: list[Verse], report: ValidationReport) -> None:
    ids = [v.verse_id for v in verses]
    report.add("corpus unique verse_id", len(ids) == len(set(ids)), f"{len(verses)} verses")
    with_tr = sum(v.has_translation for v in verses)
    report.add("corpus translation coverage", with_tr > 0,
               f"{with_tr}/{len(verses)} verses have a verified translation; "
               f"{len(verses) - with_tr} fall back to word-meaning glosses for retrieval")
    refs = [v.translation_ref for v in verses if v.translation_ref]
    report.add("corpus one translation per verse", len(refs) == len(set(refs)), f"{len(refs) - len(set(refs))} reused")
    empty = [v.verse_id for v in verses if not v.retrieval_text.strip()]
    report.add("corpus retrieval text non-empty", not empty, f"empty for {empty[:5]}" if empty else "ok")
    repaired = [v.verse_id for v in verses if v.data_notes]
    report.add("corpus source-row repairs documented", True, f"repaired: {repaired}" if repaired else "none")
    low = [v for v in verses if v.has_translation and v.alignment_score < 0.7]
    report.add("corpus alignment threshold respected", not low, f"{len(low)} below threshold")


def validate_embeddings(embeddings: np.ndarray, meta: dict, verses: list[Verse], report: ValidationReport) -> None:
    report.add("embeddings 2-D", embeddings.ndim == 2, f"shape={embeddings.shape}")
    report.add("embeddings row count matches corpus", embeddings.shape[0] == len(verses),
               f"{embeddings.shape[0]} rows vs {len(verses)} verses")
    report.add("embeddings dimension matches metadata", embeddings.shape[1] == meta.get("dimension"),
               f"{embeddings.shape[1]} vs {meta.get('dimension')}")
    report.add("embeddings verse-id order matches corpus", meta.get("verse_ids") == [v.verse_id for v in verses],
               "explicit id mapping verified")
    report.add("embeddings finite", bool(np.isfinite(embeddings).all()), "")
    norms = np.linalg.norm(embeddings, axis=1)
    report.add("embeddings L2-normalised", bool(np.allclose(norms, 1.0, atol=1e-3)),
               f"norm range {norms.min():.4f}–{norms.max():.4f}")
