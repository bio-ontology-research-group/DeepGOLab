"""Post-processing steps: registered callables ProteinTermMatrix -> ProteinTermMatrix.

    from deepgolab.postprocess import Propagate, Calibrate, TopK, Threshold, TaxonConstraints
    pred = Threshold(0.01)(TopK(50)(Propagate(ontology)(pred)))

Every step returns float32 scores in [0, 1] with the same proteins and TermSpace as its input and records
itself in ``meta["postprocess"]``. They use only the ontology functions `propagate(m, mode="max")`,
`namespace(term)` and `namespaces()`.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import scipy.sparse as sp

from .registry import register
from .types import ProteinTermMatrix

_EPS = 1e-7


def _derive(m: ProteinTermMatrix, matrix: sp.csr_matrix, step: dict[str, Any]) -> ProteinTermMatrix:
    meta = dict(m.meta)
    meta["postprocess"] = [*meta.get("postprocess", []), step]
    return ProteinTermMatrix(m.proteins, m.terms, matrix, kind="scores", meta=meta)


def _clip01(x: sp.csr_matrix) -> sp.csr_matrix:
    x = sp.csr_matrix(x, dtype=np.float32)
    np.clip(x.data, 0.0, 1.0, out=x.data)
    return x


@register("postprocess", "propagate")
class Propagate:
    """Propagate scores to ancestors: each term gets the max over itself and its descendants.

    This is the "true path rule" step of CAFA and of the DeepGOPlus predictor (main.py, "Propagate scores with
    ontology structure"). `ontology.propagate(m, mode="max")` does the work; the TermSpace of the input is kept.

    `full=True` propagates into the whole release instead (`ontology.term_space()`), which is what the
    DeepGO evaluation scripts do: their `get_anchestors` walks every relationship of the OBO file and so
    crosses namespaces, and the ancestors it reaches need not be columns of the input.  A predictor that
    scores a small term list (DeepGOCNN scores `terms.pkl`) loses ancestors without it -- on the CAFA3
    benchmark that is 0.003 Fmax and 0.016 AUPR in BP (tests/integration/probe_published_deepgoplus.py).
    """

    def __init__(self, ontology, mode: str = "max", full: bool = False):
        self.ontology, self.mode, self.full = ontology, mode, bool(full)

    def __call__(self, m: ProteinTermMatrix) -> ProteinTermMatrix:
        out = self.ontology.propagate(m, mode=self.mode, full=self.full)
        return _derive(out, _clip01(out.matrix), {"name": "propagate", "mode": self.mode, "full": self.full})


@register("postprocess", "top_k")
class TopK:
    """Keep the `k` highest-scoring terms of each protein (ties: smaller column index first)."""

    def __init__(self, k: int):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)

    def __call__(self, m: ProteinTermMatrix) -> ProteinTermMatrix:
        x = m.matrix
        n = x.shape[0]
        rows = np.repeat(np.arange(n), np.diff(x.indptr))
        order = np.lexsort((x.indices, -x.data, rows))
        rank = np.arange(x.nnz) - x.indptr[rows[order]]
        keep = np.zeros(x.nnz, dtype=bool)
        keep[order[rank < self.k]] = True
        counts = np.bincount(rows[keep], minlength=n)
        out = sp.csr_matrix(
            (x.data[keep], x.indices[keep], np.concatenate([[0], np.cumsum(counts)])), shape=x.shape
        )
        return _derive(m, out, {"name": "top_k", "k": self.k})


@register("postprocess", "threshold")
class Threshold:
    """Drop scores below `t` (a score equal to `t` stays, as the CAFA evaluation counts score >= threshold)."""

    def __init__(self, t: float):
        self.t = float(t)

    def __call__(self, m: ProteinTermMatrix) -> ProteinTermMatrix:
        x = m.matrix.copy()
        x.data[x.data < self.t] = 0.0
        x.eliminate_zeros()
        return _derive(m, x, {"name": "threshold", "t": self.t})


@register("postprocess", "taxon_constraints")
class TaxonConstraints:
    """Remove terms that cannot occur in a protein's taxon (GO taxon constraints "never_in_taxon").

    STUB: the constraints need the NCBI taxonomy and the GO taxon-constraint axioms, neither of which ships
    with deepgolab yet. Without data this raises NotImplementedError. With data the caller supplies
    `forbidden` (term -> collection of taxon ids in which the term never occurs, already expanded to all
    descendant taxa) and `taxa` (protein id -> taxon id); scores of forbidden (protein, term) pairs become 0.
    """

    def __init__(self, forbidden: Mapping[str, Collection[int]] | None = None, taxa: Mapping[str, int] | None = None):
        self.forbidden, self.taxa = forbidden, taxa

    def __call__(self, m: ProteinTermMatrix) -> ProteinTermMatrix:
        if self.forbidden is None or self.taxa is None:
            raise NotImplementedError(
                "TaxonConstraints needs `forbidden` (term -> taxa) and `taxa` (protein -> taxon); "
                "derivation from the GO taxon-constraint axioms and the NCBI taxonomy is not implemented"
            )
        tax = np.array([self.taxa.get(p, -1) for p in m.proteins.tolist()], dtype=np.int64)
        csc = m.matrix.tocsc(copy=True)
        ti = m.terms.index()
        n_removed = 0
        for term, bad in self.forbidden.items():
            j = ti.get(term)
            if j is None:
                continue
            lo, hi = csc.indptr[j], csc.indptr[j + 1]
            hit = np.isin(tax[csc.indices[lo:hi]], np.fromiter(bad, dtype=np.int64))
            csc.data[lo:hi][hit] = 0.0
            n_removed += int(hit.sum())
        csc.eliminate_zeros()
        return _derive(m, csc.tocsr(), {"name": "taxon_constraints", "removed": n_removed})


# ---- calibration --------------------------------------------------------------------------------------
def _entries(scores: ProteinTermMatrix, labels: ProteinTermMatrix):
    """(row, col, score, label) of every stored score; the label is 1 if (row, col) is annotated."""
    scores.terms.check_same_release(labels.terms)
    lab = labels.select_proteins(scores.proteins, missing="error").select_terms(scores.terms, missing="empty")
    s = scores.matrix
    rows = np.repeat(np.arange(s.shape[0]), np.diff(s.indptr))
    cols = s.indices.astype(np.int64)
    key_s = rows * s.shape[1] + cols
    lc = lab.matrix.tocoo()
    key_l = lc.row.astype(np.int64) * s.shape[1] + lc.col
    y = np.zeros(len(key_s), dtype=np.float64)
    hit = key_l[lc.data > 0]
    pos = np.searchsorted(key_s, hit)
    ok = pos < len(key_s)
    ok[ok] = key_s[pos[ok]] == hit[ok]
    y[pos[ok]] = 1.0
    return rows, cols, s.data.astype(np.float64), y


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    z = _logit(p)

    def nll(logT: float) -> float:
        a = z / np.exp(logT)
        # -[y log s(a) + (1-y) log(1-s(a))] = softplus(a) - y a
        return float(np.mean(np.logaddexp(0.0, a) - y * a))

    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


def _fit_isotonic(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators on the mean label per distinct score. Returns (x, f(x)) knots, f non-decreasing."""
    x, inv = np.unique(p, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    s = np.bincount(inv, weights=y)
    lo, hi, val, wt = [], [], [], []  # blocks: first/last x index, mean, weight
    for i in range(len(x)):
        lo.append(i), hi.append(i), val.append(s[i] / n[i]), wt.append(n[i])
        while len(val) > 1 and val[-2] >= val[-1]:
            w = wt[-2] + wt[-1]
            v = (val[-2] * wt[-2] + val[-1] * wt[-1]) / w
            h = hi[-1]
            for lst in (lo, hi, val, wt):
                lst.pop()
            hi[-1], val[-1], wt[-1] = h, v, w
    kx, kf = [], []
    for a, b, v in zip(lo, hi, val):
        kx += [x[a], x[b]] if b > a else [x[a]]
        kf += [v, v] if b > a else [v]
    return np.asarray(kx), np.asarray(kf)


@register("postprocess", "calibrate")
class Calibrate:
    """Calibrate scores per GO aspect on validation data: `fit(valid_scores, valid_labels)`, then call.

    method="temperature": p' = sigmoid(logit(p) / T_aspect), T fitted by minimising the log loss over the
        stored (non-zero) validation scores of the aspect, T in [0.05, 20]. Monotone, so rankings within an
        aspect do not change.
    method="isotonic": non-decreasing step function fitted by pool-adjacent-violators on (score, label), then
        interpolated linearly between knots and clamped outside them.
    Only STORED scores take part: an absent entry is a score of exactly 0 and stays 0 (so calibration cannot
    create predictions). Aspects come from `ontology.namespace(term)`; an aspect with no validation entries,
    or with a single label class, is left unchanged and listed in `meta`. Never call fit on test data.
    """

    def __init__(self, ontology, method: str = "temperature", per_aspect: bool = True):
        if method not in ("temperature", "isotonic"):
            raise ValueError("method must be 'temperature' or 'isotonic'")
        self.ontology, self.method, self.per_aspect = ontology, method, per_aspect
        self.params: dict[str, Any] = {}
        self.unchanged: list[str] = []

    def _aspects(self, m: ProteinTermMatrix) -> np.ndarray:
        if not self.per_aspect:
            return np.array(["all"] * len(m.terms))
        return np.array([self.ontology.namespace(t) or "" for t in m.terms.terms.tolist()], dtype=object)

    def fit(self, scores: ProteinTermMatrix, labels: ProteinTermMatrix) -> Calibrate:
        _rows, cols, p, y = _entries(scores, labels)
        all_aspects = self._aspects(scores)
        asp = all_aspects[cols]
        self.params, self.unchanged = {}, []
        for a in sorted(set(all_aspects.tolist())):
            sel = asp == a
            if sel.sum() == 0 or y[sel].min() == y[sel].max():
                self.unchanged.append(a)
                continue
            self.params[a] = (
                _fit_temperature(p[sel], y[sel]) if self.method == "temperature" else _fit_isotonic(p[sel], y[sel])
            )
        self.terms = scores.terms
        return self

    def __call__(self, m: ProteinTermMatrix) -> ProteinTermMatrix:
        if not hasattr(self, "terms"):
            raise RuntimeError("fit first")
        m.terms.check_same_release(self.terms)
        x = m.matrix.copy()
        cols = x.indices
        asp = self._aspects(m)[cols]
        for a, par in self.params.items():
            sel = asp == a
            v = x.data[sel].astype(np.float64)
            if self.method == "temperature":
                v = 1.0 / (1.0 + np.exp(-_logit(v) / par))
            else:
                v = np.interp(v, par[0], par[1])
            x.data[sel] = v.astype(np.float32)
        x = _clip01(x)
        x.eliminate_zeros()
        step = {"name": "calibrate", "method": self.method, "unchanged_aspects": list(self.unchanged),
                "temperature": {a: t for a, t in self.params.items()} if self.method == "temperature" else None}
        return _derive(m, x, step)
