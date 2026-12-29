"""CAFA Naive baseline."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, save_state


@register("predictor", "naive")
class NaivePredictor(Predictor):
    """Every protein gets, for every term, the fraction of training proteins annotated with it.

    This is the CAFA "Naive" baseline (Radivojac 2013; Jiang 2016: "predicts the frequency of a term being
    annotated in a database") and the DeepGOPlus "Naive" (N_f / N_total, paper eq. 1). Labels are used as given:
    pass propagated labels for the CAFA behaviour. Terms with frequency below `min_frequency` are not emitted.
    """

    required_views: tuple[str, ...] = ()

    def __init__(self, min_frequency: float = 0.0):
        self.min_frequency = float(min_frequency)
        self.freq: np.ndarray | None = None
        self.term_space = None

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None) -> NaivePredictor:
        store = LabelStore.from_fit(train, labels)
        n = len(store)
        if n == 0:
            raise ValueError("no training proteins")
        counts = np.bincount(store.indices, minlength=len(store.terms)).astype(np.float64)
        self.freq = (counts / n).astype(np.float32)
        self.term_space = store.terms
        self.n_train = n
        return self

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.freq is None:
            raise RuntimeError("fit first")
        if self.min_frequency > 0:
            cols = np.flatnonzero(self.freq >= self.min_frequency).astype(np.int32)
        else:
            cols = np.flatnonzero(self.freq > 0).astype(np.int32)
        n, k = len(proteins), len(cols)
        indptr = np.arange(n + 1, dtype=np.int64) * k
        m = sp.csr_matrix((np.tile(self.freq[cols], n), np.tile(cols, n), indptr), shape=(n, len(self.term_space)))
        return ProteinTermMatrix(proteins.ids, self.term_space, m, "scores", {"predictor": "naive", "n_train": self.n_train})

    def describe(self):
        return {"name": "naive", "min_frequency": self.min_frequency}

    def save(self, path) -> None:
        store = LabelStore(np.array([], dtype=object), self.term_space, sp.csr_matrix((0, len(self.term_space))))
        save_state(path, {"min_frequency": self.min_frequency, "n_train": self.n_train}, store, {"freq": self.freq})

    @classmethod
    def load(cls, path) -> NaivePredictor:
        params, store, z = load_state(path)
        o = cls(params["min_frequency"])
        o.freq, o.term_space, o.n_train = z["freq"], store.terms, params["n_train"]
        return o
