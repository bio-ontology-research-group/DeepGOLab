"""Combiners: predictors built from other predictors, with weights fitted on VALIDATION data only.

    comb = WeightedSum([DiamondScore(), nn_predictor], ontology=go, metric=my_fmax)
    comb.fit(train, labels, valid, valid_labels)      # components on train, alpha per aspect on valid
    pred = comb.predict(test_proteins)

A combiner never evaluates its metric or its stacking model on anything but the validation proteins handed to
`fit` (or to `from_scores`). With `fit_components=False` the components are taken as already fitted. With
`from_scores(valid_scores, valid_labels, ...)` no component objects are needed: the weights are fitted on
precomputed validation score matrices and applied with `combine(scores)`.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from .predictors_base import Predictor
from .registry import register
from .types import ProteinSet, ProteinTermMatrix, TermSpace

# alpha grid of DeepGOPlus alphas.py (`range(40, 70)` / 100). find_alphas.py uses `range(45, 75)` / 100.
DEEPGOPLUS_GRID = tuple(round(x, 2) for x in np.arange(40, 70) / 100.0)


# ---- helpers --------------------------------------------------------------------------------------------
def union_space(spaces: Sequence[TermSpace]) -> TermSpace:
    """Terms of the first space, then new terms of the others in order of appearance (same release only)."""
    first = spaces[0]
    seen = set(first.terms.tolist())
    terms = first.terms.tolist()
    for s in spaces[1:]:
        first.check_same_release(s)
        for t in s.terms.tolist():
            if t not in seen:
                seen.add(t)
                terms.append(t)
    return TermSpace(first.ontology, np.asarray(terms, dtype=object))


def align_to(m: ProteinTermMatrix, space: TermSpace) -> sp.csr_matrix:
    """Columns of `m` moved into `space` (a superset of m.terms in the same release)."""
    m.terms.check_same_release(space)
    if m.terms == space:
        return m.matrix
    ti = space.index()
    mp = np.array([ti[t] for t in m.terms.terms.tolist()], dtype=np.int64)
    x = m.matrix.tocoo()
    return sp.csr_matrix((x.data, (x.row, mp[x.col])), shape=(m.shape[0], len(space)), dtype=np.float32)


def _check_rows(scores: Sequence[ProteinTermMatrix]) -> None:
    for s in scores:
        if s.kind != "scores":
            raise ValueError("components must return kind='scores'")
        if len(s.proteins) != len(scores[0].proteins) or not np.all(s.proteins == scores[0].proteins):
            raise ValueError("component scores are not aligned on the same proteins")


def _lookup(y: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """y[rows, cols] > 0 for CSR `y` (sorted indices), without scipy fancy indexing."""
    key = rows.astype(np.int64) * y.shape[1] + cols
    if y.nnz == 0:
        return np.zeros(len(key), dtype=bool)
    ny = np.repeat(np.arange(y.shape[0], dtype=np.int64), np.diff(y.indptr)) * y.shape[1] + y.indices
    pos = np.minimum(np.searchsorted(ny, key), len(ny) - 1)
    return (ny[pos] == key) & (y.data[pos] > 0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _aspect_of_terms(ontology, space: TermSpace) -> np.ndarray:
    if ontology is None:
        return np.array(["all"] * len(space), dtype=object)
    return np.array([ontology.namespace(t) or "" for t in space.terms.tolist()], dtype=object)


class _Combiner(Predictor):
    """Shared plumbing: fit components on train, weights on valid, combine at predict time."""

    def __init__(self, components: Sequence[Predictor] = (), *, ontology=None, fit_components: bool = True):
        self.components = list(components)
        self.ontology = ontology
        self.fit_components = fit_components
        self.term_space: TermSpace | None = None
        self.fitted_on: dict[str, Any] = {}

    @property
    def required_views(self) -> tuple[str, ...]:  # type: ignore[override]
        v: list[str] = []
        for c in self.components:
            v += [x for x in c.required_views if x not in v]
        return tuple(v)

    @property
    def needs_validation(self) -> bool:
        """False when the weights are fixed, so no validation scores are needed (WeightedSum with `alpha`)."""
        return True

    # -- to implement
    def _fit_weights(self, scores: Sequence[ProteinTermMatrix], truth: ProteinTermMatrix) -> None:
        raise NotImplementedError

    def combine(self, scores: Sequence[ProteinTermMatrix]) -> ProteinTermMatrix:
        raise NotImplementedError

    # -- common
    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid: ProteinSet | None = None,
            valid_labels: ProteinTermMatrix | None = None):
        if not self.components:
            raise ValueError("no components; use from_scores() to fit on precomputed scores")
        if valid is None or valid_labels is None:
            raise ValueError(f"{type(self).__name__} fits its weights on validation data: pass valid and valid_labels")
        if self.fit_components:
            for c in self.components:
                c.fit(train, labels, valid, valid_labels)
        scores = [c.predict(valid) for c in self.components]
        self._fit_weights(scores, valid_labels)
        return self

    @classmethod
    def from_scores(cls, valid_scores: Sequence[ProteinTermMatrix], valid_labels: ProteinTermMatrix, **kw):
        o = cls((), **kw)
        o._fit_weights(list(valid_scores), valid_labels)
        return o

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if not self.components:
            raise ValueError("this combiner was built with from_scores(); use combine(scores)")
        return self.combine([c.predict(proteins) for c in self.components])

    def _prepare(self, scores: Sequence[ProteinTermMatrix], truth: ProteinTermMatrix | None = None):
        scores = list(scores)
        _check_rows(scores)
        space = union_space([s.terms for s in scores] + ([truth.terms] if truth is not None else []))
        mats = [align_to(s, space) for s in scores]
        y = None
        if truth is not None:
            t = truth.select_proteins(scores[0].proteins, missing="error")
            y = align_to(t, space)
        return space, mats, y

    def _out(self, scores, mat, space, name, extra=None) -> ProteinTermMatrix:
        mat = sp.csr_matrix(mat, dtype=np.float32)
        np.clip(mat.data, 0.0, 1.0, out=mat.data)
        meta = {"predictor": name, "components": [s.meta.get("predictor") for s in scores], **(extra or {})}
        return ProteinTermMatrix(scores[0].proteins, space, mat, "scores", meta)


# ---- weighted sum (DeepGOPlus) -----------------------------------------------------------------------------
@register("combiner", "weighted_sum")
class WeightedSum(_Combiner):
    """S = alpha * S_first + (1 - alpha) * S_second, alpha per GO aspect, tuned on validation data.

    DeepGOPlus (Kulmanov & Hoehndorf 2020, "weighted sum model"; deepgoplus/main.py): for every term f,
    ``S(f) = alpha[ns(f)] * S_DiamondScore(f) + (1 - alpha[ns(f)]) * S_DeepGOCNN(f)``, a term missing from one
    component counts as 0 there, alpha is chosen separately for MF, BP and CC. `first` is the similarity
    component, `second` the learned one. `min_score_second` drops entries of the second component below it
    before combining (DeepGOPlus main.py uses 0.01; default 0 = off). Propagation is NOT included here (main.py
    propagates the combined scores with max; use postprocess.Propagate).

    alpha search (alphas.py of DeepGOPlus): for each aspect, evaluate `metric(pred, truth)` (higher is better, or
    lower if maximize=False) on the validation proteins restricted to the aspect's terms, for alpha in `grid`
    (default DEEPGOPLUS_GRID = 0.40 .. 0.69 step 0.01) and keep the best; ties go to the smaller alpha.
    `alpha` may be given instead (a float, or {aspect: float}) to skip the search; terms of an aspect without
    alpha use `default_alpha` (0.5, the default of main.py).
    """

    def __init__(
        self,
        components: Sequence[Predictor] = (),
        *,
        ontology=None,
        metric: Callable[[ProteinTermMatrix, ProteinTermMatrix], float] | None = None,
        grid: Sequence[float] = DEEPGOPLUS_GRID,
        maximize: bool = True,
        alpha: float | dict[str, float] | None = None,
        default_alpha: float = 0.5,
        min_score_second: float = 0.0,
        fit_components: bool = True,
    ):
        super().__init__(components, ontology=ontology, fit_components=fit_components)
        if components and len(components) != 2:
            raise NotImplementedError("WeightedSum combines exactly two components; nest combiners for more")
        grid = [float(a) for a in grid]
        if any(a < 0 or a > 1 for a in grid):
            raise ValueError("alpha grid values must be in [0, 1]")
        self.metric, self.grid, self.maximize = metric, grid, maximize
        self.default_alpha, self.min_score_second = float(default_alpha), float(min_score_second)
        self._fixed = alpha
        self.alphas: dict[str, float] = {}
        self.search: dict[str, list[tuple[float, float]]] = {}
        if alpha is not None:
            self.alphas = {"*": float(alpha)} if not isinstance(alpha, dict) else {k: float(v) for k, v in alpha.items()}

    @property
    def needs_validation(self) -> bool:
        return self._fixed is None

    def _second(self, m: sp.csr_matrix) -> sp.csr_matrix:
        if self.min_score_second > 0:
            m = m.copy()
            m.data[m.data < self.min_score_second] = 0.0
            m.eliminate_zeros()
        return m

    def _alpha_vector(self, space: TermSpace) -> np.ndarray:
        if "*" in self.alphas:
            return np.full(len(space), self.alphas["*"])
        asp = _aspect_of_terms(self.ontology, space)
        return np.array([self.alphas.get(a, self.default_alpha) for a in asp.tolist()])

    def _fit_weights(self, scores, truth) -> None:
        if len(scores) != 2:
            raise ValueError("WeightedSum needs exactly two score matrices")
        space, (a, b), y = self._prepare(scores, truth)
        self.term_space = space
        if self._fixed is not None:
            return
        if self.metric is None:
            raise ValueError("WeightedSum needs `metric` (or a fixed `alpha`) to tune alpha on validation data")
        asp = _aspect_of_terms(self.ontology, space)
        b = self._second(b)
        self.alphas, self.search = {}, {}
        for name in sorted(set(asp.tolist())):
            cols = np.flatnonzero(asp == name)
            sub = TermSpace(space.ontology, space.terms[cols])
            truth_a = ProteinTermMatrix(scores[0].proteins, sub, y[:, cols], "labels")
            a_c, b_c = a[:, cols], b[:, cols]
            best, best_alpha, trace = None, None, []
            for al in self.grid:
                pred = ProteinTermMatrix(scores[0].proteins, sub, al * a_c + (1.0 - al) * b_c, "scores")
                val = float(self.metric(pred, truth_a))
                trace.append((al, val))
                better = best is None or (val > best if self.maximize else val < best)
                if better:
                    best, best_alpha = val, al
            self.alphas[name], self.search[name] = best_alpha, trace

    def combine(self, scores: Sequence[ProteinTermMatrix]) -> ProteinTermMatrix:
        if not self.alphas:
            raise RuntimeError("fit first")
        if len(scores) != 2:
            raise ValueError("WeightedSum needs exactly two score matrices")
        scores = list(scores)
        _check_rows(scores)
        space = union_space(([self.term_space] if self.term_space is not None else []) + [m.terms for m in scores])
        a, b = (align_to(m, space) for m in scores)
        al = self._alpha_vector(space)
        mat = a @ sp.diags(al.astype(np.float32)) + self._second(b) @ sp.diags((1.0 - al).astype(np.float32))
        return self._out(scores, mat, space, "weighted_sum", {"alpha": dict(self.alphas)})

    def describe(self) -> dict[str, Any]:
        return {"name": "weighted_sum", "alpha": dict(self.alphas), "grid": [self.grid[0], self.grid[-1], len(self.grid)],
                "min_score_second": self.min_score_second, "components": [c.describe() for c in self.components]}


# ---- stackers -----------------------------------------------------------------------------------------------
class _Stack(_Combiner):
    """Learn P(label | component scores) on candidate (protein, term) pairs, one model per GO aspect.

    Candidates are the pairs where at least one component stores a score; pairs without any score get 0. The
    pairs of the validation set are the training data of the stacker (the components are trained on train).
    `max_pairs` subsamples the training pairs per aspect (seeded).
    """

    def __init__(self, components: Sequence[Predictor] = (), *, ontology=None, fit_components: bool = True,
                 max_pairs: int | None = 5_000_000, seed: int = 0):
        super().__init__(components, ontology=ontology, fit_components=fit_components)
        self.max_pairs, self.seed = max_pairs, seed
        self.models: dict[str, Any] = {}
        self.n_components = 0

    def _features(self, mats: Sequence[sp.csr_matrix]):
        n, k = mats[0].shape
        keys = np.unique(np.concatenate([
            np.repeat(np.arange(n, dtype=np.int64), np.diff(m.indptr)) * k + m.indices for m in mats]))
        X = np.zeros((len(keys), len(mats)), dtype=np.float64)
        for j, m in enumerate(mats):
            mk = np.repeat(np.arange(n, dtype=np.int64), np.diff(m.indptr)) * k + m.indices
            X[np.searchsorted(keys, mk), j] = m.data
        return keys // k, keys % k, X

    def _extra_features(self, rows, cols, X, space) -> np.ndarray:
        return X

    def _fit_model(self, X: np.ndarray, y: np.ndarray):
        raise NotImplementedError

    def _predict_model(self, model, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _fit_weights(self, scores, truth) -> None:
        space, mats, y = self._prepare(scores, truth)
        self.term_space, self.n_components = space, len(mats)
        rows, cols, X = self._features(mats)
        X = self._extra_features(rows, cols, X, space)
        asp = _aspect_of_terms(self.ontology, space)[cols]
        lab = _lookup(y, rows, cols)
        rng = np.random.default_rng(self.seed)
        self.models, self.fit_info = {}, {}
        for name in sorted(set(asp.tolist())):
            sel = np.flatnonzero(asp == name)
            if self.max_pairs and len(sel) > self.max_pairs:
                sel = np.sort(rng.choice(sel, self.max_pairs, replace=False))
            yy = lab[sel].astype(np.float64)
            if len(sel) == 0 or yy.min() == yy.max():
                self.models[name] = ("const", float(yy.mean()) if len(sel) else 0.0)  # single class
                self.fit_info[name] = {"pairs": len(sel), "constant": float(yy.mean()) if len(sel) else 0.0}
                continue
            self.models[name] = self._fit_model(X[sel], yy)
            self.fit_info[name] = {"pairs": len(sel), "positives": int(yy.sum())}

    def combine(self, scores: Sequence[ProteinTermMatrix]) -> ProteinTermMatrix:
        if not self.models:
            raise RuntimeError("fit first")
        space, mats, _ = self._prepare(scores)
        if len(mats) != self.n_components:
            raise ValueError(f"expected {self.n_components} score matrices")
        if space != self.term_space:
            space = union_space([self.term_space, space])
            mats = [align_to(s, space) for s in scores]
        rows, cols, X = self._features(mats)
        X = self._extra_features(rows, cols, X, space)
        asp = _aspect_of_terms(self.ontology, space)[cols]
        p = np.zeros(len(rows), dtype=np.float64)  # aspects unseen at fit time stay 0
        for name in set(asp.tolist()):
            model = self.models.get(name)
            if model is None:
                continue
            sel = asp == name
            p[sel] = model[1] if isinstance(model, tuple) else self._predict_model(model, X[sel])
        mat = sp.csr_matrix((p, (rows, cols)), shape=mats[0].shape)
        return self._out(scores, mat, space, type(self).__name__.lower(), {"stack": self.fit_info})


@register("combiner", "logistic_stack")
class LogisticStack(_Stack):
    """L2-regularised logistic regression of the label on the component scores, one model per aspect.

    Features: the component scores (0 where a component has no entry). Fitted by Newton / IRLS (no external
    dependency); `l2` penalises the weights, not the intercept.
    """

    def __init__(self, components: Sequence[Predictor] = (), *, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-8, **kw):
        super().__init__(components, **kw)
        self.l2, self.max_iter, self.tol = float(l2), max_iter, tol

    def _fit_model(self, X, y):
        n, d = X.shape
        A = np.hstack([X, np.ones((n, 1))])
        w = np.zeros(d + 1)
        reg = np.diag([self.l2] * d + [0.0])
        for _ in range(self.max_iter):
            p = _sigmoid(A @ w)
            g = A.T @ (p - y) + reg @ w
            H = (A * (p * (1 - p))[:, None]).T @ A + reg + 1e-10 * np.eye(d + 1)
            step = np.linalg.solve(H, g)
            w -= step
            if np.max(np.abs(step)) < self.tol:
                break
        return w

    def _predict_model(self, model, X):
        return _sigmoid(X @ model[:-1] + model[-1])

    def describe(self) -> dict[str, Any]:
        return {"name": "logistic_stack", "l2": self.l2, "coef": {a: (m.tolist() if isinstance(m, np.ndarray) else m)
                                                               for a, m in self.models.items()}}


@register("combiner", "gbdt_stack")
class GBDTStack(_Stack):
    """Gradient-boosted trees (LightGBM, optional dependency) on the component scores, one model per aspect.

    Features per pair: the component scores, the per-protein maximum of each component, and (if `term_freq` is
    given: array over the TermSpace, e.g. training label frequencies) log10 of the term frequency.
    """

    def __init__(self, components: Sequence[Predictor] = (), *, term_freq: np.ndarray | None = None,
                 n_estimators: int = 200, learning_rate: float = 0.05, num_leaves: int = 31,
                 min_child_samples: int = 20, n_jobs: int | None = None, **kw):
        super().__init__(components, **kw)
        try:
            import lightgbm  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError("GBDTStack needs lightgbm (pip install deepgolab[ml])") from e
        self.term_freq = term_freq
        self.params = {"n_estimators": n_estimators, "learning_rate": learning_rate, "num_leaves": num_leaves,
                           "min_child_samples": min_child_samples, "n_jobs": n_jobs, "verbose": -1, "random_state": self.seed}

    def _extra_features(self, rows, cols, X, space):
        feats = [X]
        if len(rows):
            n = int(rows.max()) + 1
            mx = np.zeros((n, X.shape[1]))
            np.maximum.at(mx, rows, X)
            feats.append(mx[rows])
        else:
            feats.append(X)
        if self.term_freq is not None:
            tf = np.asarray(self.term_freq, dtype=np.float64)
            if len(tf) != len(space):
                raise ValueError("term_freq must have one value per term of the combined TermSpace")
            feats.append(np.log10(np.maximum(tf[cols], 1e-12))[:, None])
        return np.hstack(feats)

    def _fit_model(self, X, y):
        from lightgbm import LGBMClassifier

        return LGBMClassifier(objective="binary", **self.params).fit(X, y.astype(int))

    def _predict_model(self, model, X):
        return model.predict_proba(X)[:, 1]

    def describe(self) -> dict[str, Any]:
        return {"name": "gbdt_stack", **{k: v for k, v in self.params.items() if k != "verbose"}}
