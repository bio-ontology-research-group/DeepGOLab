"""Independent checks on the TALE and CLEAN score conventions."""

from __future__ import annotations

import numpy as np
import pytest
from deepgolab.registry import resolve
from deepgolab.types import ProteinTermMatrix, TermSpace


def pair(scores, labels):
    proteins = [f"p{i}" for i in range(len(scores))]
    terms = TermSpace("test", ["A", "B", "C"])
    pred = ProteinTermMatrix(proteins, terms, scores)
    truth = ProteinTermMatrix(proteins, terms, labels, kind="labels")
    return pred.select_proteins(proteins[::-1]), truth


def test_tale_strict_threshold_and_empty_proteins():
    pred, truth = pair([[0.01, 0, 0], [0, 0.8, 0], [1, 1, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    # Only the second protein can get a prediction. Precision 1, recall 1/2.
    assert resolve("metric", "tale.fmax")(pred, truth)["all"] == pytest.approx(2 / 3)
    assert resolve("metric", "tale.auprc")(pred, truth)["all"] == pytest.approx(1)


def test_tale_trapezoid_with_implicit_zeros_and_ties():
    scores = [[0.3, 0, 0.3], [0.5, 0.5, 0]]
    labels = [[0, 1, 1], [0, 1, 0]]
    sk = pytest.importorskip("sklearn.metrics")
    pr, rc, _ = sk.precision_recall_curve(np.ravel(labels), np.ravel(scores))
    actual = resolve("metric", "tale.auprc")(*pair(scores, labels))["all"]
    assert actual == pytest.approx(sk.auc(rc, pr))


def test_clean_calls_are_weighted_by_support():
    weighted = resolve("metric", "flat.weighted_f1")
    pred, truth = pair([[1, 1, 0], [0, 1, 1]], [[1, 0, 0], [1, 1, 0]])
    assert weighted(pred, truth)["all"] == pytest.approx(2 / 3)
    pred.matrix.data[0] = 0.3
    with pytest.raises(ValueError, match="binary"):
        weighted(pred, truth)


def test_clean_weighted_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    calls = [[1, 0, 1], [1, 0, 0], [0, 1, 0]]
    labels = [[1, 1, 0], [1, 0, 0], [1, 0, 0]]
    actual = resolve("metric", "flat.weighted_f1")(*pair(calls, labels))["all"]
    assert actual == pytest.approx(sk.f1_score(labels, calls, average="weighted"))
