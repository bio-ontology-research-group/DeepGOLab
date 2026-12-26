"""Regression test: a prediction may live on a *subset* of the ground truth's terms.

Found by the recipe integration tests (``tests/integration``): DeepGOZero's ``evaluate.py`` scores a
prediction vector over ``terms.pkl`` against a ground truth that contains every term of the aspect,
so the prediction legitimately lacks columns that the truth has.  ``metrics._Aligned`` aligned the
prediction onto the union of both term spaces with ``missing="error"`` and raised a ``KeyError``
instead of treating the missing columns as "no prediction" (score 0).
"""
from __future__ import annotations

import numpy as np
import pytest
from metrics_conftest import hand_matrices
from protfunc.metrics import cafa_eval, deepgo_eval
from protfunc.types import ProteinTermMatrix, TermSpace

T = [None, "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005", "GO:0000006"]


def _drop_columns(m: ProteinTermMatrix, keep: list[str]) -> ProteinTermMatrix:
    space = TermSpace(m.terms.ontology, np.asarray(keep, dtype=object))
    return m.select_terms(space)


@pytest.mark.parametrize("fn", [cafa_eval, deepgo_eval])
def test_prediction_on_fewer_terms_than_the_truth(tiny_ont, fn):
    """GO:0000002 is in the truth but not in the prediction's term space -> counts as not predicted.

    Hand-computed (one protein, molecular function, threshold 0.5, roots excluded):
    truth = {GO:0000002, GO:0000004 propagated to GO:0000002}, prediction = {GO:0000004: 0.9}.
    After propagation the prediction implies GO:0000002 as well, but the prediction's term space
    does not contain that column, so at tau = 0.5 the predicted set is {GO:0000004}:
    tp = 1, fp = 0, fn = 1 (GO:0000002) -> precision 1.0, recall 0.5, F = 2/3.
    """
    pred, truth = hand_matrices(tiny_ont, {"P1": [T[2], T[4]]}, {"P1": {T[4]: 0.9}})
    narrow = _drop_columns(pred, [T[1], T[3], T[4], T[5], T[6]])  # no GO:0000002 column
    assert T[2] not in narrow.terms.terms.tolist()
    df = fn(narrow, truth, tiny_ont, thresholds=np.array([0.5]))
    row = df.filter(df["aspect"] == "molecular_function").row(0, named=True)
    assert row["precision"] == pytest.approx(1.0)
    assert row["recall"] == pytest.approx(0.5)
    assert row["fmax"] == pytest.approx(2 / 3)


def test_term_centric_with_a_narrower_prediction(tiny_ont):
    """The same for the flat/term-centric family, which aligns columns in ``_align_flat``.

    Two proteins, truth GO:0000002 for P1 and GO:0000004 for P2; the prediction has no GO:0000002
    column.  For GO:0000004 the scores are 0.9 (P2, positive) and 0.1 (P1, negative), so its AUROC
    is 1.0; GO:0000002 has one positive and one negative and no prediction at all (both scores 0),
    so its AUROC is 0.5 (a tie).  The macro mean over the two terms is 0.75.
    """
    pred, truth = hand_matrices(
        tiny_ont, {"P1": [T[2]], "P2": [T[4]]}, {"P1": {T[4]: 0.1}, "P2": {T[4]: 0.9}})
    narrow = _drop_columns(pred, [T[1], T[3], T[4], T[5], T[6]])
    from protfunc.metrics import term_centric, term_centric_macro

    df = term_centric(narrow, truth)
    auroc = dict(zip(df["term"].to_list(), df["auroc"].to_list()))
    assert auroc[T[4]] == pytest.approx(1.0)
    assert auroc[T[2]] == pytest.approx(0.5)
    assert term_centric_macro(narrow, truth)["auroc_macro"] == pytest.approx(0.75)
