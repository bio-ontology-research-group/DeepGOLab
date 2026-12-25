"""Embedding k-NN annotation transfer (goPredSim, Littmann et al. 2021)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, run_aggregate, save_state, scores_matrix

METRICS = ("euclidean", "cosine")
WEIGHTINGS = ("gopredsim", "uniform", "similarity", "max")


def _sqdist_block(q: np.ndarray, b: np.ndarray, qn: np.ndarray, bn: np.ndarray) -> np.ndarray:
    d = qn[:, None] + bn[None, :] - 2.0 * (q @ b.T)
    np.maximum(d, 0.0, out=d)
    return d


def knn_search(
    queries: np.ndarray,
    base: np.ndarray,
    k: int,
    metric: str = "euclidean",
    *,
    include_ties: bool = False,
    backend: str = "numpy",
    query_block: int = 1024,
    base_block: int = 32768,
    exclude: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact k nearest neighbours of each query among `base`.

    Returns (row, col, dist) triples, sorted by (row, dist, col); `dist` is the Euclidean distance or, for
    "cosine", 1 - cos. With include_ties=True every base vector whose distance equals the k-th distance is
    returned too (goPredSim: "all were considered, i.e. for a given k, more than k proteins might be
    considered"). `exclude[i]` (optional, int array of base positions, -1 = none) is removed for query i.
    Backends: "numpy" (blocked products, default), "torch" (CPU or GPU) and "faiss" (IndexFlat) if installed;
    the latter two do not return ties beyond k.
    """
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    base = np.ascontiguousarray(base, dtype=np.float32)
    nq, nb = len(queries), len(base)
    if k < 1:
        raise ValueError("k must be >= 1")
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    if metric == "cosine":
        queries = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
        base = base / np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    if backend == "faiss" or (backend == "torch"):
        if exclude is not None or include_ties:
            raise ValueError(f"backend {backend!r} supports neither exclude nor include_ties; use 'numpy'")
        return _search_other(queries, base, k, metric, backend, query_block)
    if backend != "numpy":
        raise ValueError("backend must be 'numpy', 'torch' or 'faiss'")
    bn = np.einsum("ij,ij->i", base, base)
    rows, cols, dists = [], [], []
    for lo in range(0, nq, query_block):
        q = queries[lo : lo + query_block]
        qn = np.einsum("ij,ij->i", q, q)
        R, C = [], []
        for blo in range(0, nb, base_block):
            d = _sqdist_block(q, base[blo : blo + base_block], qn, bn[blo : blo + base_block])
            if exclude is not None:
                ex = exclude[lo : lo + query_block] - blo
                ok = (ex >= 0) & (ex < d.shape[1])
                d[np.flatnonzero(ok), ex[ok]] = np.inf
            if d.shape[1] <= k:
                kth = np.full(len(q), np.inf, dtype=np.float32)
            else:
                kth = np.partition(d, k - 1, axis=1)[:, k - 1]
            # candidates of this block: everything up to the block's k-th distance (ties included)
            r, c = np.nonzero((d <= kth[:, None]) & np.isfinite(d))
            R.append(r)
            C.append(c + blo)
        r, c = np.concatenate(R), np.concatenate(C)
        # float32 products lose precision by cancellation (d(q, q) would not be 0): recompute exactly
        diff = q[r].astype(np.float64) - base[c].astype(np.float64)
        d = np.einsum("ij,ij->i", diff, diff)
        order = np.lexsort((c, d, r))
        r, c, d = r[order], c[order], d[order]
        start = np.searchsorted(r, np.arange(len(q) + 1))
        rank = np.arange(len(r)) - start[r]
        kth_dist = np.full(len(q), np.inf)
        sel = np.flatnonzero(start[1:] - start[:-1] >= k)
        kth_dist[sel] = d[start[sel] + k - 1]
        keep = (rank < k) | (include_ties & (d <= kth_dist[r]))
        rows.append(r[keep] + lo)
        cols.append(c[keep])
        dists.append(d[keep])
    row, col, d = np.concatenate(rows), np.concatenate(cols), np.concatenate(dists)
    # cosine: vectors are unit length, |a-b|^2 = 2 (1 - cos)
    d = np.sqrt(d) if metric == "euclidean" else d / 2.0
    return row, col, d.astype(np.float32)


def _search_other(queries, base, k, metric, backend, block):
    nb = len(base)
    k = min(k, nb)
    if backend == "faiss":
        import faiss  # optional

        index = faiss.IndexFlatL2(base.shape[1])
        index.add(base)
        d2, ix = index.search(queries, k)
    else:
        import torch  # optional

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        b = torch.from_numpy(base).to(dev)
        outd, outi = [], []
        for lo in range(0, len(queries), block):
            q = torch.from_numpy(queries[lo : lo + block]).to(dev)
            d = torch.cdist(q, b) ** 2
            v, i = torch.topk(d, k, dim=1, largest=False)
            outd.append(v.cpu().numpy())
            outi.append(i.cpu().numpy())
        d2, ix = np.concatenate(outd), np.concatenate(outi)
    d2 = np.maximum(d2, 0.0)
    row = np.repeat(np.arange(len(queries)), k)
    d = np.sqrt(d2.reshape(-1)) if metric == "euclidean" else d2.reshape(-1) / 2.0
    order = np.lexsort((ix.reshape(-1), d, row))
    return row[order], ix.reshape(-1)[order], d[order].astype(np.float32)


@register("predictor", "embedding_knn")
class EmbeddingKNN(Predictor):
    """k-nearest-neighbour label transfer in an embedding space (goPredSim and variants).

    goPredSim (Littmann et al. 2021, Methods) takes the k closest database proteins by Euclidean distance
    (Eqn. 4), transfers ALL their annotations ("instead of only the most frequent one"), includes ties at the
    k-th distance, and scores a term p by the reliability index (Eqn. 5)

        RI(p) = (1/k) * sum_{i=1..l} 0.5 / (0.5 + d(q, n_i))

    with k = number of hits, l = number of hits annotated with p, d = Euclidean distance. This is
    weighting="gopredsim" (default) with metric="euclidean". Other weightings (our extensions):
    "uniform" (w=1, divided by k: the vote fraction), "similarity" (w = 1/(1+d), divided by sum of w),
    "max" (max over neighbours of 0.5/(0.5+d)). For metric="cosine" d = 1 - cos(q, n) is used in the same formulas.

    Parameters: view "embedding:<id>" (float array [n, d]); k (default 1, the value goPredSim reports);
    include_ties (default True as in the paper); exclude_self drops a neighbour with the query's own id;
    backend "numpy" | "torch" | "faiss" (optional, no ties); dtype is float32.
    """

    def __init__(
        self,
        view: str = "embedding:default",
        k: int = 1,
        metric: str = "euclidean",
        weighting: str = "gopredsim",
        *,
        include_ties: bool = True,
        exclude_self: bool = False,
        backend: str = "numpy",
        query_block: int = 1024,
        base_block: int = 32768,
    ):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        if weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}")
        self.view, self.k, self.metric, self.weighting = view, int(k), metric, weighting
        self.include_ties, self.exclude_self, self.backend = bool(include_ties), bool(exclude_self), backend
        self.query_block, self.base_block = query_block, base_block
        if backend != "numpy":
            self.include_ties = False
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.base: np.ndarray | None = None
        self.term_space = None

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None) -> EmbeddingKNN:
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        x = np.asarray(train.view(self.view), dtype=np.float32)
        if x.ndim != 2 or len(x) != len(self.store):
            raise ValueError(f"view {self.view!r} must give [n_train, d]; got {x.shape}")
        self.base = np.ascontiguousarray(x)
        return self

    def neighbours(self, proteins: ProteinSet):
        """(row, col, dist) of the neighbours of each protein (rows index `proteins.ids`)."""
        x = np.asarray(proteins.view(self.view), dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.base.shape[1]:
            raise ValueError(f"query embeddings {x.shape} do not match training dimension {self.base.shape[1]}")
        exclude = None
        if self.exclude_self:
            idx = self.store.id_index()
            exclude = np.array([idx.get(p, -1) for p in proteins.ids.tolist()], dtype=np.int64)
        return knn_search(
            x, self.base, self.k, self.metric, include_ties=self.include_ties, backend=self.backend,
            query_block=self.query_block, base_block=self.base_block, exclude=exclude,
        )

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.store is None:
            raise RuntimeError("fit first")
        row, col, d = self.neighbours(proteins)
        d64 = d.astype(np.float64)
        if self.weighting == "uniform":
            w, norm = np.ones(len(d)), "sum_over_count"
        elif self.weighting == "similarity":
            w, norm = 1.0 / (1.0 + d64), "sum_over_weight_sum"
        else:
            w = 0.5 / (0.5 + d64)
            norm = "sum_over_count" if self.weighting == "gopredsim" else "max"
        m, _st = run_aggregate(len(proteins), row, col, w, self.store, norm, "keep", 0)
        n_nb = np.bincount(row, minlength=len(proteins)) if len(row) else np.zeros(len(proteins), dtype=int)
        meta = {
            "predictor": f"embedding_knn:{self.weighting}", "view": self.view, "k": self.k, "metric": self.metric,
            "include_ties": self.include_ties, "backend": self.backend,
            "neighbours_total": len(row), "neighbours_max_per_query": int(n_nb.max()) if len(n_nb) else 0,
        }
        return scores_matrix(proteins, self.store, m, meta)

    def describe(self) -> dict[str, Any]:
        return {
            "name": getattr(self, "registry_name", "embedding_knn"), "view": self.view, "k": self.k,
            "metric": self.metric, "weighting": self.weighting, "include_ties": self.include_ties,
            "exclude_self": self.exclude_self, "backend": self.backend,
        }

    def save(self, path) -> None:
        params = {"view": self.view, "k": self.k, "metric": self.metric, "weighting": self.weighting,
                      "include_ties": self.include_ties, "exclude_self": self.exclude_self, "backend": self.backend}
        save_state(path, params, self.store, {"base": self.base})

    @classmethod
    def load(cls, path) -> EmbeddingKNN:
        params, store, z = load_state(path)
        o = cls(**params)
        o.store, o.term_space, o.base = store, store.terms, z["base"]
        return o
