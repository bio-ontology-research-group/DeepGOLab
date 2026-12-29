"""Oracle tests for the flat / term-centric / pair-centric metrics.

Two oracles:

* **scikit-learn** for ``term_centric`` (``roc_auc_score``, ``average_precision_score``) and for
  ``pair_aupr`` / ``macro_aupr``, which DeepFRI defines through scikit-learn:
  ``deepfrier/utils.py::_micro_aupr`` is literally
  ``average_precision_score(y_true, y_test, average='micro')``
  (https://github.com/flatironinstitute/DeepFRI, commit
  3bd6c7eae67894ccedbe1117e33b3abe544bca71).  The DeepFRI repository at that commit contains no
  function-centric (macro) AUPR of its own; the paper's function-centric AUPR is the per-GO-term
  average precision averaged over terms, i.e. ``average='macro'``, and that is what
  ``macro_aupr`` computes.

* **TorchDrug** for ``flat_fmax`` and ``pair_aupr``.  torch is not installed here, so
  ``torchdrug/metrics/metric.py`` (https://github.com/DeepGraphLearning/torchdrug, commit
  6066fbd82360abb5f270cba1eca560af01b8cc90) is restated below in numpy, line for line; the
  original is quoted in the docstrings so the transliteration can be checked by eye.
"""
from __future__ import annotations

import numpy as np
import pytest
from deepgolab.metrics import flat_fmax, macro_aupr, pair_aupr, term_centric

sklearn_metrics = pytest.importorskip("sklearn.metrics")


# ---------------------------------------------------------------------------------------------
# TorchDrug, transliterated
# ---------------------------------------------------------------------------------------------
def td_f1_max(pred: np.ndarray, target: np.ndarray) -> float:
    """``torchdrug.metrics.f1_max``, numpy transliteration.

    Original (torchdrug/metrics/metric.py, commit 6066fbd8)::

        order = pred.argsort(descending=True, dim=1)
        target = target.gather(1, order)
        precision = target.cumsum(1) / torch.ones_like(target).cumsum(1)
        recall = target.cumsum(1) / (target.sum(1, keepdim=True) + 1e-10)
        is_start = torch.zeros_like(target).bool()
        is_start[:, 0] = 1
        is_start = torch.scatter(is_start, 1, order, is_start)
        all_order = pred.flatten().argsort(descending=True)
        order = order + torch.arange(order.shape[0]).unsqueeze(1) * order.shape[1]
        order = order.flatten()
        inv_order = torch.zeros_like(order)
        inv_order[order] = torch.arange(order.shape[0])
        is_start = is_start.flatten()[all_order]
        all_order = inv_order[all_order]
        precision = precision.flatten()
        recall = recall.flatten()
        all_precision = precision[all_order] - torch.where(is_start, 0, precision[all_order - 1])
        all_precision = all_precision.cumsum(0) / is_start.cumsum(0)
        all_recall = recall[all_order] - torch.where(is_start, 0, recall[all_order - 1])
        all_recall = all_recall.cumsum(0) / pred.shape[0]
        all_f1 = 2 * all_precision * all_recall / (all_precision + all_recall + 1e-10)
        return all_f1.max()
    """
    order = np.argsort(-pred, axis=1, kind="stable")
    tgt = np.take_along_axis(target, order, axis=1)
    precision = np.cumsum(tgt, axis=1) / np.cumsum(np.ones_like(tgt), axis=1)
    recall = np.cumsum(tgt, axis=1) / (tgt.sum(axis=1, keepdims=True) + 1e-10)
    is_start = np.zeros_like(tgt, dtype=bool)
    is_start[:, 0] = True
    scattered = np.zeros_like(is_start)
    np.put_along_axis(scattered, order, is_start, axis=1)
    is_start = scattered

    all_order = np.argsort(-pred.flatten(), kind="stable")
    order = (order + np.arange(order.shape[0])[:, None] * order.shape[1]).flatten()
    inv_order = np.zeros_like(order)
    inv_order[order] = np.arange(order.shape[0])
    is_start = is_start.flatten()[all_order]
    all_order = inv_order[all_order]
    precision = precision.flatten()
    recall = recall.flatten()
    all_precision = precision[all_order] - np.where(is_start, 0.0, precision[all_order - 1])
    all_precision = np.cumsum(all_precision) / np.cumsum(is_start)
    all_recall = recall[all_order] - np.where(is_start, 0.0, recall[all_order - 1])
    all_recall = np.cumsum(all_recall) / pred.shape[0]
    return float(np.max(2 * all_precision * all_recall / (all_precision + all_recall + 1e-10)))


def td_area_under_prc(pred: np.ndarray, target: np.ndarray) -> float:
    """``torchdrug.metrics.area_under_prc``, numpy transliteration.

    Original::

        order = pred.argsort(descending=True)
        target = target[order]
        precision = target.cumsum(0) / torch.arange(1, len(target) + 1)
        auprc = precision[target == 1].sum() / ((target == 1).sum() + 1e-10)
    """
    order = np.argsort(-pred, kind="stable")
    tgt = target[order]
    precision = np.cumsum(tgt) / np.arange(1, len(tgt) + 1)
    return float(precision[tgt == 1].sum() / ((tgt == 1).sum() + 1e-10))


# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def dense(synth_ont):
    """A small benchmark with pairwise distinct scores, so no tie-breaking rule can differ."""
    from metrics_conftest import Synthetic

    data = Synthetic(synth_ont, n_proteins=60, seed=31, n_pred=(10, 30))
    p = np.asarray(data.pred.matrix.todense(), dtype=np.float64)
    t = np.asarray(data.truth.matrix.todense(), dtype=np.float64)
    assert len(np.unique(p[p > 0])) == int((p > 0).sum()), "scores must be distinct for this test"
    return data, p, t


@pytest.fixture(scope="session")
def distinct(synth_ont):
    """A *fully dense* score matrix: every pair has its own score, so there are no ties at all.

    TorchDrug works on dense tensors and breaks ties by position in the flattened tensor, which
    no sparse implementation can reproduce; with distinct scores the question does not arise.
    """
    import scipy.sparse as sp
    from deepgolab.types import ProteinTermMatrix, TermSpace

    rng = np.random.default_rng(99)
    n_prot, n_term = 20, 30
    terms = TermSpace(synth_ont.release_id, synth_ont.terms[:n_term])
    scores = (rng.permutation(n_prot * n_term).reshape(n_prot, n_term) + 1) / (n_prot * n_term + 1)
    labels = (rng.random((n_prot, n_term)) < 0.2).astype(np.float32)
    labels[0, 0] = 1.0
    names = [f"D{i:03d}" for i in range(n_prot)]
    pred = ProteinTermMatrix(names, terms, sp.csr_matrix(scores.astype(np.float32)), kind="scores")
    truth = ProteinTermMatrix(names, terms, sp.csr_matrix(labels), kind="labels")
    return pred, truth, scores, labels.astype(np.float64)


def test_flat_fmax_matches_torchdrug(distinct):
    pred, truth, p, t = distinct
    assert flat_fmax(pred, truth, thresholds=None) == pytest.approx(td_f1_max(p, t), abs=1e-9)


def test_flat_fmax_on_a_grid_is_at_most_the_torchdrug_value(distinct):
    pred, truth, p, t = distinct
    grid = flat_fmax(pred, truth, thresholds=np.arange(0, 1.01, 0.01))
    assert grid <= td_f1_max(p, t) + 1e-12


def test_pair_aupr_matches_torchdrug(distinct):
    pred, truth, p, t = distinct
    ours = pair_aupr(pred, truth)
    assert ours == pytest.approx(td_area_under_prc(p.flatten(), t.flatten()), abs=1e-9)
    assert ours == pytest.approx(
        sklearn_metrics.average_precision_score(t.flatten(), p.flatten()), abs=1e-12)


def test_pair_aupr_matches_sklearn_with_ties(dense):
    """With the implicit zeros of a sparse matrix the ties are grouped, the scikit-learn rule."""
    data, p, t = dense
    assert pair_aupr(data.pred, data.truth) == pytest.approx(
        sklearn_metrics.average_precision_score(t.flatten(), p.flatten()), abs=1e-12)


def test_term_centric_matches_sklearn(dense):
    data, p, t = dense
    df = term_centric(data.pred, data.truth)
    terms = data.space.terms.tolist()
    col = {x: j for j, x in enumerate(terms)}
    n = 0
    for row in df.iter_rows(named=True):
        j = col[row["term"]]
        y, s = t[:, j], p[:, j]
        assert row["n_pos"] == int(y.sum())
        assert row["aupr"] == pytest.approx(
            sklearn_metrics.average_precision_score(y, s), abs=1e-12), row["term"]
        if 0 < y.sum() < len(y):
            assert row["auroc"] == pytest.approx(
                sklearn_metrics.roc_auc_score(y, s), abs=1e-12), row["term"]
        else:
            assert row["auroc"] is None
        n += 1
    assert n > 50


def test_macro_aupr_matches_sklearn(dense):
    data, p, t = dense
    keep = t.sum(axis=0) > 0
    expected = float(np.mean([
        sklearn_metrics.average_precision_score(t[:, j], p[:, j]) for j in np.flatnonzero(keep)
    ]))
    assert macro_aupr(data.pred, data.truth) == pytest.approx(expected, abs=1e-12)
    assert macro_aupr(data.pred, data.truth) == pytest.approx(
        sklearn_metrics.average_precision_score(t[:, keep], p[:, keep], average="macro"), abs=1e-12)
