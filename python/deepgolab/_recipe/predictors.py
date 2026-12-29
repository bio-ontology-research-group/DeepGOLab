"""Predictors that only exist because a published *script* differs from its paper.

``naive_deepgo`` reproduces ``evaluate_naive.py`` of DeepGOPlus, which normalises the term frequencies
by the frequency of the most frequent term instead of by the number of training proteins.  The paper's
Eq. (1) (``N_f / N_total``) is ``deepgolab.predictors.NaivePredictor`` (registry name ``naive``).
Both are run side by side in ``recipes/deepgoplus_cafa3_baselines.yaml``.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from deepgolab.features.store import Featurizer
from deepgolab.predictors._common import LabelStore, load_state, save_state
from deepgolab.predictors_base import Predictor
from deepgolab.registry import register
from deepgolab.types import ProteinSet, ProteinTermMatrix


@register("predictor", "naive_deepgo")
class NaiveMaxNorm(Predictor):
    """``S(f) = N_f / max_g N_g`` over the training labels -- DeepGOPlus ``evaluate_naive.py``.

    That script filters the training annotations to the terms of one aspect *without its root* before
    counting, so the root is never predicted and the maximum is taken over non-root terms;
    ``exclude_roots=True`` (the default) does the same.  The ontology is supplied by the runner.
    """

    required_views: tuple[str, ...] = ()

    def __init__(self, exclude_roots: bool = True, ontology: Any = None):
        self.exclude_roots = bool(exclude_roots)
        self.ontology = ontology
        self.freq: np.ndarray | None = None
        self.term_space = None
        self.n_train = 0
        self.max_count = 0

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None,
            valid_labels=None) -> NaiveMaxNorm:
        store = LabelStore.from_fit(train, labels)
        n = len(store)
        if n == 0:
            raise ValueError("no training proteins")
        counts = np.bincount(store.indices, minlength=len(store.terms)).astype(np.float64)
        if self.exclude_roots:
            roots = set(self.ontology.namespaces().values()) if self.ontology is not None else set()
            for i, t in enumerate(store.terms.terms.tolist()):
                if t in roots:
                    counts[i] = 0.0
        mx = counts.max() if len(counts) else 0.0
        if mx <= 0:
            raise ValueError("no training annotations outside the ontology roots")
        self.freq = (counts / mx).astype(np.float32)
        self.term_space = store.terms
        self.n_train, self.max_count = n, int(mx)
        return self

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.freq is None:
            raise RuntimeError("fit first")
        cols = np.flatnonzero(self.freq > 0).astype(np.int32)
        n, k = len(proteins), len(cols)
        indptr = np.arange(n + 1, dtype=np.int64) * k
        m = sp.csr_matrix(
            (np.tile(self.freq[cols], n), np.tile(cols, n), indptr), shape=(n, len(self.term_space))
        )
        return ProteinTermMatrix(
            proteins.ids, self.term_space, m, "scores",
            {"predictor": "naive_deepgo", "n_train": self.n_train, "max_count": self.max_count},
        )

    def describe(self) -> dict[str, Any]:
        return {"name": "naive_deepgo", "exclude_roots": self.exclude_roots,
                "n_train": self.n_train, "max_count": self.max_count}

    def save(self, path) -> None:
        store = LabelStore(np.array([], dtype=object), self.term_space,
                           sp.csr_matrix((0, len(self.term_space)), dtype=np.float32))
        save_state(path, {"exclude_roots": self.exclude_roots, "n_train": self.n_train,
                          "max_count": self.max_count}, store, {"freq": self.freq})

    @classmethod
    def load(cls, path) -> NaiveMaxNorm:
        params, store, z = load_state(path)
        o = cls(params["exclude_roots"])
        o.freq, o.term_space = z["freq"], store.terms
        o.n_train, o.max_count = params["n_train"], params["max_count"]
        return o


class _DenseView:
    """``get(ids) -> dense float32 [len(ids), d]`` around a sparse dataset view."""

    def __init__(self, view: Any):
        self.view = view

    def get(self, ids) -> np.ndarray:
        x = self.view.get(list(ids))
        if sp.issparse(x):
            x = x.toarray()
        return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


@register("featurizer", "view")
class ViewFeaturizer(Featurizer):
    """Features taken from an arbitrary ProteinSet view, densified.

    ``features.Precomputed`` only reads views named ``embedding:<id>``; the published datasets carry
    their feature views under other names (``domains`` holds the sparse InterPro membership of the
    DeepGOZero data).  ``ViewFeaturizer("domains", shape=[26406])`` is the DeepGOZero "MLP" input.
    """

    def __init__(self, view: str = "domains", shape: Sequence[int] = (1,)):
        self.view = view
        self.id = f"view:{view}"
        self.output_shape = tuple(int(x) for x in shape)

    @property
    def view_name(self) -> str:
        # deliberately not a name the dataset uses, so that `compute` is called and densifies
        return f"dense:{self.view}"

    def config(self) -> dict[str, Any]:
        return {"view": self.view, "shape": list(self.output_shape)}

    def compute(self, proteins: ProteinSet):
        if not proteins.has(self.view):
            raise KeyError(f"view {self.view!r} not available; have {sorted(proteins.views)}")
        return _DenseView(proteins.views[self.view])
