import pytest

from src.evaluation import (
    classification_report,
    confusion_matrix,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

REL = {"a": 2, "b": 1, "c": 1}


def test_precision_recall_mrr():
    ranked = ["x", "a", "y", "b"]
    assert precision_at_k(ranked, REL, 2) == 0.5
    assert recall_at_k(ranked, REL, 4) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, REL) == 0.5
    assert reciprocal_rank(["x", "y"], REL) == 0.0


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k(["a", "b", "c"], REL, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y", "z"], REL, 3) == 0.0
    assert 0 < ndcg_at_k(["b", "a"], REL, 2) < 1


def test_classification_report_and_confusion():
    rep = classification_report(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert rep["accuracy"] == 0.75
    assert rep["per_class"]["a"]["recall"] == 0.5 and rep["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert confusion_matrix(["a", "a", "b"], ["a", "b", "b"], ["a", "b"]) == [[1, 1], [0, 1]]
