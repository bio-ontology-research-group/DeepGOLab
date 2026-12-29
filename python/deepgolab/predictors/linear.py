"""Simple learned baselines on a fixed feature view: logistic regression and vector k-NN.

These are the "classical" learned baselines of the literature -- GOLabeler's ``LR-3mer`` and
``LR-InterPro`` (one logistic regression per GO term on k-mer frequencies or InterPro membership),
NetGO's and SPROF-GO's reuse of the same two, and the k-nearest-neighbour variants (MS-kNN) that
replace the regression by a similarity vote in the same feature space.  Both run on any ProteinSet
view that gives a vector per protein, dense (``embedding:<id>``) or sparse (``domains``).

Fitting one logistic regression per GO term is the only baseline in this part that is real training.
It stays within seconds on the toy fixtures and on a few thousand proteins; on Swiss-Prot scale
(5x10^5 proteins, 10^4 terms) it belongs on a cluster -- `reports/baselines.md` says so and no large
run was made on the workstation.
"""
from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, run_aggregate, save_state, scores_matrix

MODELS = ("logistic", "ridge")
_LOGISTIC_PARAMS: set[str] | None = None


def feature_matrix(proteins: ProteinSet, view: str, dense: bool = False):
    """The view's rows for ``proteins.ids`` as a 2-d array or CSR matrix."""
    v = proteins.views[view] if view in proteins.views else None
    if v is None:
        raise KeyError(f"view {view!r} not available; have {sorted(proteins.views)}")
    ids = list(proteins.ids)
    x = v.get(ids) if hasattr(v, "get") and not isinstance(v, dict) else [v[i] for i in ids]
    if sp.issparse(x):
        return np.asarray(x.todense(), dtype=np.float32) if dense else sp.csr_matrix(x, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"view {view!r} must give a 2-d array per protein list; got shape {x.shape}")
    return x


@register("predictor", "linear_probe")
class LinearProbe(Predictor):
    """One linear classifier per GO term on a fixed feature view (GOLabeler LR-3mer / LR-InterPro).

    Parameters
    ----------
    view : the feature view (``"domains"``, ``"embedding:<id>"``, ``"kmer:3"``, ...).
    model : ``"logistic"`` (scikit-learn ``LogisticRegression``, the published choice) or ``"ridge"``
        (``RidgeClassifier`` scores squashed by a logistic, much faster, used for smoke tests).
    C, max_iter, class_weight : passed to ``LogisticRegression``.
    min_positive : a term with fewer positive training examples is predicted by its training
        frequency instead of by a fitted model (a one-class problem has no decision function).
    """

    def __init__(
        self,
        view: str = "domains",
        *,
        model: str = "logistic",
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str | None = None,
        min_positive: int = 3,
        seed: int = 0,
    ):
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        if min_positive < 1:
            raise ValueError("min_positive must be >= 1")
        self.view, self.model, self.C, self.max_iter = view, model, float(C), int(max_iter)
        self.class_weight, self.min_positive, self.seed = class_weight, int(min_positive), int(seed)
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.coef: np.ndarray | None = None
        self.intercept: np.ndarray | None = None
        self.prior: np.ndarray | None = None
        self.fitted: np.ndarray | None = None
        self.term_space = None

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None,
            valid_labels=None) -> LinearProbe:
        from sklearn.linear_model import LogisticRegression, RidgeClassifier

        global _LOGISTIC_PARAMS
        if _LOGISTIC_PARAMS is None:
            _LOGISTIC_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)

        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        x = feature_matrix(train, self.view)
        if x.shape[0] != len(self.store):
            raise ValueError(f"view {self.view!r} gave {x.shape[0]} rows for {len(self.store)} proteins")
        y = self.store.matrix.tocsc()
        n_terms, n_feat = len(self.store.terms), x.shape[1]
        self.coef = np.zeros((n_terms, n_feat), dtype=np.float32)
        self.intercept = np.zeros(n_terms, dtype=np.float32)
        self.fitted = np.zeros(n_terms, dtype=bool)
        counts = np.diff(y.indptr).astype(np.float64)
        self.prior = (counts / max(len(self.store), 1)).astype(np.float32)
        for t in range(n_terms):
            pos = y.indices[y.indptr[t]:y.indptr[t + 1]]
            if len(pos) < self.min_positive or len(pos) == len(self.store):
                continue
            target = np.zeros(len(self.store), dtype=np.int8)
            target[pos] = 1
            if self.model == "logistic":
                # scikit-learn >= 1.10 renamed `C` to `alpha = 1/C`; both spellings are accepted here
                reg = ({"alpha": 1.0 / self.C} if "alpha" in _LOGISTIC_PARAMS else {"C": self.C})
                clf = LogisticRegression(max_iter=self.max_iter, class_weight=self.class_weight,
                                         random_state=self.seed, **reg)
            else:
                clf = RidgeClassifier(alpha=1.0 / self.C, class_weight=self.class_weight)
            clf.fit(x, target)
            self.coef[t] = np.asarray(clf.coef_, dtype=np.float32).ravel()
            self.intercept[t] = float(np.asarray(clf.intercept_).ravel()[0])
            self.fitted[t] = True
        self.n_fit_proteins = len(self.store)
        return self

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.coef is None:
            raise RuntimeError("fit first")
        x = feature_matrix(proteins, self.view)
        z = np.asarray(x @ self.coef.T) + self.intercept[None, :]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        p[:, ~self.fitted] = self.prior[None, ~self.fitted]
        m = sp.csr_matrix(np.where(p > 0, p, 0.0).astype(np.float32))
        meta = {"predictor": f"linear_probe:{self.model}", "view": self.view,
                "terms_fitted": int(self.fitted.sum()), "terms_by_prior": int((~self.fitted).sum()),
                "n_fit_proteins": self.n_fit_proteins, "n_features": int(self.coef.shape[1])}
        return ProteinTermMatrix(proteins.ids, self.store.terms, m, "scores", meta)

    def describe(self) -> dict[str, Any]:
        return {"name": getattr(self, "registry_name", "linear_probe"), "view": self.view,
                "model": self.model, "C": self.C, "max_iter": self.max_iter,
                "class_weight": self.class_weight, "min_positive": self.min_positive, "seed": self.seed}

    def save(self, path) -> None:
        save_state(path, {"view": self.view, "model": self.model, "C": self.C, "max_iter": self.max_iter,
                          "class_weight": self.class_weight, "min_positive": self.min_positive,
                          "seed": self.seed, "n_fit_proteins": self.n_fit_proteins}, self.store,
                   {"coef": self.coef, "intercept": self.intercept, "prior": self.prior,
                    "fitted": self.fitted})

    @classmethod
    def load(cls, path) -> LinearProbe:
        params, store, z = load_state(path)
        n = params.pop("n_fit_proteins")
        o = cls(params.pop("view"), **params)
        o.store, o.term_space, o.n_fit_proteins = store, store.terms, n
        o.coef, o.intercept, o.prior, o.fitted = z["coef"], z["intercept"], z["prior"], z["fitted"]
        return o


@register("predictor", "vector_knn")
class VectorKNN(Predictor):
    """k-nearest-neighbour label transfer by cosine similarity in any (also sparse) feature view.

    ``deepgolab.predictors.EmbeddingKNN`` is the goPredSim predictor (dense embeddings, Euclidean
    distance, reliability index).  ``VectorKNN`` is the plain similarity vote used on binary feature
    vectors (InterPro membership, k-mer counts): the neighbours are the ``k`` training proteins with
    the largest cosine similarity and the score of a term is

        sum_{v in kNN, f in T_v} sim(q, v) / sum_{v in kNN} sim(q, v)    (``normalise="weight_sum"``)

    or the plain vote fraction (``normalise="count"``).
    """

    def __init__(
        self,
        view: str = "domains",
        k: int = 5,
        *,
        normalise: str = "weight_sum",
        exclude_self: bool = False,
        block: int = 2048,
    ):
        if k < 1:
            raise ValueError("k must be >= 1")
        if normalise not in ("weight_sum", "count"):
            raise ValueError("normalise must be 'weight_sum' or 'count'")
        self.view, self.k, self.normalise = view, int(k), normalise
        self.exclude_self, self.block = bool(exclude_self), int(block)
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.base = None
        self.term_space = None

    @staticmethod
    def _l2(x):
        if sp.issparse(x):
            n = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
            inv = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
            return sp.diags(inv.astype(np.float32)) @ x.tocsr()
        n = np.linalg.norm(x, axis=1)
        inv = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
        return x * inv[:, None]

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None) -> VectorKNN:
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        self.base = self._l2(feature_matrix(train, self.view))
        return self

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.store is None:
            raise RuntimeError("fit first")
        q = self._l2(feature_matrix(proteins, self.view))
        own = {p: i for i, p in enumerate(self.store.ids.tolist())}
        rows, cols, sims = [], [], []
        for lo in range(0, q.shape[0], self.block):
            blk = q[lo:lo + self.block]
            prod = blk @ self.base.T
            s = np.asarray(prod.todense()) if sp.issparse(prod) else np.asarray(prod)
            if self.exclude_self:
                for i in range(s.shape[0]):
                    j = own.get(proteins.ids[lo + i], -1)
                    if j >= 0:
                        s[i, j] = -np.inf
            kk = min(self.k, s.shape[1])
            idx = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
            val = np.take_along_axis(s, idx, axis=1)
            keep = val > 0
            r = np.repeat(np.arange(s.shape[0]), kk).reshape(s.shape[0], kk)
            rows.append(r[keep] + lo)
            cols.append(idx[keep])
            sims.append(val[keep])
        row = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        col = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
        w = np.concatenate(sims) if sims else np.zeros(0, dtype=np.float64)
        norm = "sum_over_weight_sum" if self.normalise == "weight_sum" else "sum_over_count"
        m, st = run_aggregate(len(proteins), row.astype(np.int32), col.astype(np.int32), w,
                              self.store, norm, "keep", 0)
        meta = {"predictor": f"vector_knn:{self.normalise}", "view": self.view, "k": self.k,
                "neighbours_total": int(len(row)),
                "queries_without_neighbour": len(proteins) - int(st["queries_with_hits"])}
        return scores_matrix(proteins, self.store, m, meta)

    def describe(self) -> dict[str, Any]:
        return {"name": getattr(self, "registry_name", "vector_knn"), "view": self.view, "k": self.k,
                "normalise": self.normalise, "exclude_self": self.exclude_self}

    def save(self, path) -> None:
        base = self.base.tocsr() if sp.issparse(self.base) else sp.csr_matrix(self.base)
        save_state(path, {"view": self.view, "k": self.k, "normalise": self.normalise,
                          "exclude_self": self.exclude_self, "sparse": bool(sp.issparse(self.base))},
                   self.store, {"b_data": base.data, "b_indices": base.indices, "b_indptr": base.indptr,
                                "b_shape": np.asarray(base.shape)})

    @classmethod
    def load(cls, path) -> VectorKNN:
        params, store, z = load_state(path)
        sparse = params.pop("sparse")
        o = cls(params.pop("view"), params.pop("k"), **params)
        o.store, o.term_space = store, store.terms
        b = sp.csr_matrix((z["b_data"], z["b_indices"], z["b_indptr"]), shape=tuple(z["b_shape"]))
        o.base = b if sparse else np.asarray(b.todense(), dtype=np.float32)
        return o


class KmerCounts:
    """A ProteinSet view of k-mer frequency vectors, for GOLabeler's ``LR-3mer`` feature.

    ``LR-3mer`` counts "the frequency of amino acid trigram (3mer) in each protein resulting in
    8,000 (= 20^3) features" (You 2018, GOLabeler, Sec. 3.3).  This class builds exactly that from a
    sequence view: ``KmerCounts(sequence_view, k=3)``.  No dataset of this library exposes a k-mer
    view yet, so a recipe cannot name it; it is used from Python and in the tests.
    """

    ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

    def __init__(self, sequences, k: int = 3, normalise: bool = True):
        self.sequences, self.k, self.normalise = sequences, int(k), bool(normalise)
        self.code = {a: i for i, a in enumerate(self.ALPHABET)}
        self.vocab = [""] * (len(self.ALPHABET) ** self.k)
        for idx in range(len(self.vocab)):
            s, r = "", idx
            for _ in range(self.k):
                s = self.ALPHABET[r % len(self.ALPHABET)] + s
                r //= len(self.ALPHABET)
            self.vocab[idx] = s

    def get(self, ids) -> sp.csr_matrix:
        ids = list(ids)
        src = self.sequences
        seqs = ([src[i] for i in ids] if isinstance(src, dict)
                else src.get(ids) if hasattr(src, "get") else [src[i] for i in ids])
        n, d, base = len(ids), len(self.vocab), len(self.ALPHABET)
        rows, cols, vals = [], [], []
        for i, seq in enumerate(seqs):
            counts: dict[int, int] = {}
            total = 0
            for p in range(len(seq) - self.k + 1):
                idx, ok = 0, True
                for a in seq[p:p + self.k]:
                    c = self.code.get(a)
                    if c is None:
                        ok = False
                        break
                    idx = idx * base + c
                if ok:
                    counts[idx] = counts.get(idx, 0) + 1
                    total += 1
            for c, v in counts.items():
                rows.append(i)
                cols.append(c)
                vals.append(v / total if (self.normalise and total) else v)
        return sp.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, d))
