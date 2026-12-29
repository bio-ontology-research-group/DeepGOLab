"""Oracle tests against the evaluation code of the DeepGO papers.

The reference functions are imported from shallow clones under ``work/`` (not committed):

* ``work/deepgo2``  -- https://github.com/bio-ontology-research-group/deepgo2,
  commit 58bb521c4199119f5410c55e6bd643077b85cfad, ``deepgo/metrics.py::evaluate_annotations``
  (DeepGO-SE; byte-identical in substance to ``deepgozero/evaluate.py``).
* ``work/deepgoplus`` -- https://github.com/bio-ontology-research-group/deepgoplus,
  commit 8e8dcb1be7f1bfd5beed11893dacc4132213ea19, ``evaluate_deepgoplus.py::evaluate_annotations``
  (same function without the weighted part).

The tests skip when the clones are absent.  ``evaluate_annotations`` works on Python sets of GO
ids, so the oracle is driven directly from the propagated matrices; the per-threshold loop and
the AUPR aggregation of ``compute_metrics`` are restated here (``np.trapz`` is spelled
``np.trapezoid``, which is the same function under numpy >= 2).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from deepgolab.metrics import DEEPGO_THRESHOLDS, deepgo_eval

WORK = Path(__file__).resolve().parents[2] / "work"


def _load(path: Path, name: str):
    if not path.exists():
        pytest.skip(f"{path} not present (shallow clone not fetched)")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - missing torch/tensorflow etc.
        pytest.skip(f"cannot import {path}: {exc}")
    return mod


@pytest.fixture(scope="session")
def ref_evaluate_annotations():
    """``evaluate_annotations`` of deepgo2 without importing the whole package."""
    path = WORK / "deepgo2" / "deepgo" / "metrics.py"
    if not path.exists():
        pytest.skip("work/deepgo2 not present")
    src = path.read_text()
    # the module imports torch-dependent siblings at the top; take only what we need
    start = src.index("def evaluate_annotations(")
    ns: dict = {"math": math, "np": np}
    exec(compile(src[start:], str(path), "exec"), ns)  # noqa: S102 - reference code, test only
    return ns["evaluate_annotations"]


class _Go:
    """The two IC accessors that ``evaluate_annotations`` uses."""

    def __init__(self, ic: dict[str, float]):
        self.ic = ic
        self.ic_norm = max(ic.values()) if ic else 1.0

    def get_ic(self, go_id):
        return self.ic.get(go_id, 0.0)

    def get_norm_ic(self, go_id):
        return self.get_ic(go_id) / self.ic_norm


def _deepgo_ic(ont, truth_prop) -> dict[str, float]:
    """DeepGO's IC: ``log2(min_parents count(p) / count(t))`` over the propagated annotations."""
    m = truth_prop.matrix.tocsc()
    names = truth_prop.terms.terms.tolist()
    cnt = {t: int(m.indptr[j + 1] - m.indptr[j]) for j, t in enumerate(names)}
    ic = {}
    for t in names:
        n = cnt[t]
        if n == 0:
            continue  # DeepGO's Counter never sees the term, get_ic returns 0.0
        pars = ont._terms[t]["parents"]
        min_n = n if not pars else min(cnt.get(p, 0) for p in pars)
        ic[t] = math.log2(min_n / n) if min_n > 0 else 0.0
    return ic


def _reference_curves(ont, data, aspect, ic, evaluate_annotations, thresholds):
    """``compute_metrics``' threshold loop, for one aspect."""
    root = ont.namespaces()[aspect]
    go_set = {t for t in ont.terms if ont.namespace(t) == aspect and t != root}
    truth_prop = ont.propagate(data.truth, mode="max")
    pred_prop = ont.propagate(data.pred, mode="max")
    terms = truth_prop.terms.terms.tolist()
    labels = [set(r) & go_set for r in _rows(truth_prop, terms)]
    scores = pred_prop.matrix.tocsr()
    go = _Go(ic)
    out = []
    for tau in thresholds:
        preds = []
        for i in range(scores.shape[0]):
            s, e = scores.indptr[i], scores.indptr[i + 1]
            annots = {terms[j] for j, v in zip(scores.indices[s:e], scores.data[s:e]) if v >= tau}
            preds.append(annots & go_set)
        out.append(evaluate_annotations(go, labels, preds))
    return out


def _rows(m, terms):
    csr = m.matrix.tocsr()
    for i in range(csr.shape[0]):
        s, e = csr.indptr[i], csr.indptr[i + 1]
        yield [terms[j] for j in csr.indices[s:e]]


@pytest.fixture(scope="session")
def small_data(synth_ont):
    from metrics_conftest import Synthetic

    return Synthetic(synth_ont, n_proteins=120, seed=5, n_pred=(5, 25))


def test_matches_deepgo2(synth_ont, small_data, ref_evaluate_annotations):
    thresholds = DEEPGO_THRESHOLDS
    truth_prop = synth_ont.propagate(small_data.truth, mode="max")
    ic = _deepgo_ic(synth_ont, truth_prop)
    ia = np.array([ic.get(t, 0.0) for t in small_data.space.terms.tolist()])
    ours = deepgo_eval(small_data.pred, small_data.truth, synth_ont, ia=ia, thresholds=thresholds)

    for aspect in synth_ont.namespaces():
        ref = _reference_curves(synth_ont, small_data, aspect, ic, ref_evaluate_annotations, thresholds)
        f = np.array([r[0] for r in ref])
        pr = np.array([r[1] for r in ref])
        rc = np.array([r[2] for r in ref])
        s = np.array([r[3] for r in ref])
        wf = np.array([r[9] for r in ref])
        row = ours.filter(ours["aspect"] == aspect).row(0, named=True)

        fmax, tmax = 0.0, 0.0
        for t, v in zip(thresholds, f):  # DeepGO keeps the FIRST threshold reaching the maximum
            if fmax < v:
                fmax, tmax = v, t
        assert row["fmax"] == pytest.approx(fmax, abs=1e-9), aspect
        assert row["fmax_threshold"] == pytest.approx(tmax, abs=1e-12)
        assert row["smin"] == pytest.approx(s.min(), abs=1e-9)
        assert row["wfmax"] == pytest.approx(wf.max(), abs=1e-9)
        i = int(np.argmax(f))
        assert row["precision"] == pytest.approx(pr[i], abs=1e-9)
        assert row["recall"] == pytest.approx(rc[i], abs=1e-9)
        order = np.argsort(rc)
        assert row["aupr"] == pytest.approx(np.trapezoid(pr[order], rc[order]), abs=1e-9)


def test_matches_deepgoplus_threshold_grid(synth_ont, small_data, ref_evaluate_annotations):
    """``evaluate_deepgoplus.py`` sweeps ``range(1, 101)`` instead of ``range(0, 101)``."""
    thresholds = np.arange(1, 101) / 100.0
    ic = _deepgo_ic(synth_ont, synth_ont.propagate(small_data.truth, mode="max"))
    ref = _reference_curves(synth_ont, small_data, "molecular_function", ic,
                            ref_evaluate_annotations, thresholds)
    f = np.array([r[0] for r in ref])
    ours = deepgo_eval(small_data.pred, small_data.truth, synth_ont, thresholds=thresholds)
    row = ours.filter(ours["aspect"] == "molecular_function").row(0, named=True)
    assert row["fmax"] == pytest.approx(f.max(), abs=1e-9)


def test_deepgo_differs_from_cafa(synth_ont, small_data):
    """The two protocols genuinely give different numbers on the same input."""
    from deepgolab.metrics import cafa_eval

    d = deepgo_eval(small_data.pred, small_data.truth, synth_ont).sort("aspect")
    c = cafa_eval(small_data.pred, small_data.truth, synth_ont).sort("aspect")
    assert d["fmax"].to_list() != c["fmax"].to_list()
