"""Experiment: which verse text should be embedded? (semantic baseline, same queries)

Variants (all with the configured MiniLM model unless --model is given):
  translation          verified translation, else word-meaning glosses   (current index)
  translation+gloss    translation followed by the English glosses
  translation+purport  translation followed by the first ~2 sentences of the purport (commentary)

Results go to results/corpus_variants.md. This is exploratory: the query set is small
and was also used for the main comparison, so differences of a few points are noise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SETTINGS  # noqa: E402
from src.data.loader import load_corpus  # noqa: E402
from src.data.preprocessing import gloss_english  # noqa: E402
from src.evaluation import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from src.retrieval.embeddings import encode, load_sentence_model  # noqa: E402
from src.retrieval.ranking import top_k_indices  # noqa: E402


def first_sentences(text: str, n: int = 2) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:n])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=None,
                    help="model id[@revision]; may repeat. Default: configured model")
    args = ap.parse_args()
    verses = load_corpus()
    qrels = json.loads((SETTINGS.paths.eval_dir / "retrieval_qrels.json").read_text(encoding="utf-8"))["queries"]
    variants = {
        "translation": [v.retrieval_text for v in verses],
        "translation+gloss": [(v.translation + " " + gloss_english(v.word_meanings)).strip()
                              if v.translation else v.retrieval_text for v in verses],
        "translation+purport": [(v.translation + " " + first_sentences(v.purport)).strip()
                                if v.translation else v.retrieval_text for v in verses],
    }
    models = args.model or [f"{SETTINGS.models.embedding_model}@{SETTINGS.models.embedding_revision}"]
    rows = []
    for spec in models:
        name, _, rev = spec.partition("@")
        model = load_sentence_model(name, rev or None)
        qv = encode(model, [q["query"] for q in qrels])
        for vname, texts in variants.items():
            emb = encode(model, texts)
            ms = []
            for q, vec in zip(qrels, qv):
                ranked = [verses[i].verse_id for i in top_k_indices(emb @ vec, 10)]
                ms.append([precision_at_k(ranked, q["relevant"], 5), recall_at_k(ranked, q["relevant"], 10),
                           reciprocal_rank(ranked, q["relevant"], 10), ndcg_at_k(ranked, q["relevant"], 10)])
            m = np.mean(ms, axis=0)
            rows.append(f"| {name} | {vname} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.3f} |")
            print(rows[-1])
    md = ["# Corpus-text variants (semantic baseline)", "", __doc__.strip(), "",
          "| Model | Embedded text | P@5 | R@10 | MRR@10 | nDCG@10 |", "|---|---|---|---|---|---|", *rows, ""]
    SETTINGS.paths.results_dir.mkdir(exist_ok=True)
    (SETTINGS.paths.results_dir / "corpus_variants.md").write_text("\n".join(md), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
