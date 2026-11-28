"""Metric implementations (kept dependency-light and unit-tested)."""

from __future__ import annotations

import math
from collections import Counter


def precision_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for v in ranked[:k] if relevant.get(v, 0) > 0) / k


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    total = sum(1 for g in relevant.values() if g > 0)
    if total == 0:
        return 0.0
    return sum(1 for v in ranked[:k] if relevant.get(v, 0) > 0) / total


def reciprocal_rank(ranked: list[str], relevant: dict[str, int], k: int | None = None) -> float:
    for i, v in enumerate(ranked[:k] if k else ranked, start=1):
        if relevant.get(v, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Graded nDCG with gain (2^rel - 1) and log2 discount."""
    def dcg(grades: list[int]) -> float:
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))

    actual = dcg([relevant.get(v, 0) for v in ranked[:k]])
    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def classification_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """Accuracy, per-class precision/recall/F1 and macro averages over ``labels``."""
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0
    per = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": sum(1 for t in y_true if t == lab)}
    present = [lab for lab in labels if per[lab]["support"] > 0]
    macro = {m: (sum(per[lab][m] for lab in present) / len(present) if present else 0.0)
             for m in ("precision", "recall", "f1")}
    return {"n": n, "accuracy": acc, "macro": macro, "per_class": per}


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> list[list[int]]:
    counts = Counter(zip(y_true, y_pred))
    return [[counts[(t, p)] for p in labels] for t in labels]
