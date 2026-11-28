"""Score normalisation and the documented ranking formula.

    final_score = alpha * norm(semantic_similarity) + beta * norm(emotion_relevance) [+ curated_bonus]

* ``semantic_similarity``  cosine(query, verse) with L2-normalised MiniLM embeddings.
* ``emotion_relevance``    cosine(verse, emotion prototype), where the prototype is the
  embedding of the emotion descriptor in ``src/emotion/taxonomy.py``.
* ``norm``                 min–max over the candidate pool, so both terms lie in [0, 1].
* ``curated_bonus``        applies only to rows of ``data/curated/emotion_verse_map.csv``
  whose ``review_status`` is ``reviewed``. Draft rows never affect ranking.

The final score is a ranking score, not a probability.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

CURATED_BONUS = 0.10


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def combine(semantic: np.ndarray, emotion: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return alpha * minmax(semantic) + beta * minmax(emotion)


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, highest first; ties broken by lower index (stable)."""
    k = max(0, min(int(k), scores.shape[0]))
    if k == 0:
        return np.array([], dtype=int)
    order = np.lexsort((np.arange(scores.shape[0]), -scores))
    return order[:k]


def load_curated_map(path: Path, reviewed_only: bool = True) -> dict[str, set[str]]:
    """Return {emotion: {verse_id, ...}} from the human-review file."""
    if not path.exists():
        return {}
    out: dict[str, set[str]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if reviewed_only and (row.get("review_status") or "").strip().lower() != "reviewed":
                continue
            vid = f"{row['chapter'].strip()}.{row['verse'].strip()}"
            for emo in (row.get("emotions") or "").split("|"):
                emo = emo.strip().lower()
                if emo:
                    out.setdefault(emo, set()).add(vid)
    return out
