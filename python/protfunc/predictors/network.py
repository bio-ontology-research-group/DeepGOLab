"""Network baselines: weighted neighbour voting and label propagation on a graph view.

Two definitions, both used as baselines in the literature (`docs/baselines.md`):

* **neighbour voting** -- NetGO's Net-KNN: the weighted fraction of a protein's network neighbours
  that carry the term,

      S(q, f) = sum_{v in N(q)} I(f, v) w(q, v) / sum_{v in N(q)} w(q, v),

  which is BLAST-KNN with the edge weight in place of the bit-score.  This is also the
  "guilt-by-association" / GeneMANIA-style neighbour vote.
* **label propagation** -- the local-and-global-consistency diffusion of Zhou et al. that SPROF-GO
  applies to a DIAMOND homology network: ``F <- (1 - a) Y + a S F`` with ``S = D^-1/2 W D^-1/2``,
  started from the known training labels (and, optionally, another predictor's scores).

A graph view is a :class:`Graph`: node ids plus a symmetric non-negative weight matrix.  It follows
the ProteinSet view protocol (``get(ids)`` returns the graph itself), so a dataset can expose
``"network"`` or ``"network:string"`` and a recipe names it like any other view.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from ..hits import HitTable
from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, save_state

NORMALISATIONS = ("weight_sum", "count", "none")


class Graph:
    """An undirected weighted graph over protein ids, usable as a ProteinSet view.

    ``weights`` is a non-negative square sparse matrix over ``nodes``; it is symmetrised with the
    maximum of the two directions and its diagonal is removed.
    """

    def __init__(self, nodes, weights: sp.spmatrix):
        self.nodes = np.asarray(list(nodes), dtype=object)
        w = sp.csr_matrix(weights, dtype=np.float32)
        if w.shape != (len(self.nodes), len(self.nodes)):
            raise ValueError(f"weights {w.shape} do not match {len(self.nodes)} nodes")
        if w.nnz and w.data.min() < 0:
            raise ValueError("edge weights must be non-negative")
        w = w.maximum(w.T).tolil()
        w.setdiag(0)
        self.weights = sp.csr_matrix(w, dtype=np.float32)
        self.weights.eliminate_zeros()
        self.index = {p: i for i, p in enumerate(self.nodes.tolist())}

    def get(self, ids):
        """View protocol: the graph is global, so the whole graph is returned for any id list."""
        return self

    def rows(self, ids) -> sp.csr_matrix:
        """The adjacency rows of ``ids`` (unknown ids give an empty row)."""
        idx = np.array([self.index.get(p, -1) for p in list(ids)], dtype=np.int64)
        ext = sp.vstack([self.weights, sp.csr_matrix((1, len(self.nodes)), dtype=np.float32)]).tocsr()
        return ext[np.where(idx < 0, len(self.nodes), idx)]

    @classmethod
    def from_edges(cls, edges, weight: str = "weight") -> Graph:
        """Build from a table with columns ``source``, ``target`` and a weight column."""
        t = edges.table if isinstance(edges, HitTable) else edges
        src, dst = ("query", "target") if "query" in t.columns else ("source", "target")
        nodes = sorted(set(t[src].to_list()) | set(t[dst].to_list()))
        ix = {p: i for i, p in enumerate(nodes)}
        r = np.array([ix[p] for p in t[src].to_list()], dtype=np.int64)
        c = np.array([ix[p] for p in t[dst].to_list()], dtype=np.int64)
        w = t[weight].to_numpy().astype(np.float32)
        m = sp.coo_matrix((w, (r, c)), shape=(len(nodes), len(nodes))).tocsr()
        m.sum_duplicates()
        return cls(nodes, m)

    @classmethod
    def from_hits(cls, hits: HitTable, weight: str = "pident", scale: float | None = None) -> Graph:
        """A homology network from an alignment hit table (SPROF-GO builds one from DIAMOND).

        ``weight`` is the hit column used as the edge weight (``pident`` as in SPROF-GO, or
        ``bitscore``); ``scale`` divides it (default: 100 for ``pident``, the maximum for anything
        else), so that the weights land in [0, 1].
        """
        t = hits.table.filter(pl.col("query") != pl.col("target"))
        if scale is None:
            scale = 100.0 if weight == "pident" else max(float(t[weight].max() or 1.0), 1e-12)
        t = t.with_columns((pl.col(weight) / scale).alias("w"))
        t = t.group_by(["query", "target"]).agg(pl.col("w").max())
        return cls.from_edges(t, weight="w")


@register("predictor", "neighbour_voting")
class NeighbourVoting(Predictor):
    """Weighted neighbour voting on a graph view (NetGO Net-KNN, guilt-by-association).

    Parameters
    ----------
    view : name of the :class:`Graph` view (default ``"network"``).
    weighting : ``"weight"`` (the edge weight, Net-KNN) or ``"uniform"`` (plain vote).
    normalise : ``"weight_sum"`` (Net-KNN, Eq. 1 of You 2019), ``"count"`` (vote fraction over all
        neighbours) or ``"none"`` (requires weights <= 1).
    k : keep only the ``k`` neighbours with the largest weight.
    only_training_neighbours : ignore neighbours that are not training proteins (they have no labels
        and would otherwise sit in the denominator).  Net-KNN sums over the neighbours in the network
        and the unlabelled ones contribute 0 to the numerator, so the default is ``False``.
    """

    def __init__(
        self,
        view: str = "network",
        *,
        weighting: str = "weight",
        normalise: str = "weight_sum",
        k: int | None = None,
        only_training_neighbours: bool = False,
    ):
        if weighting not in ("weight", "uniform"):
            raise ValueError("weighting must be 'weight' or 'uniform'")
        if normalise not in NORMALISATIONS:
            raise ValueError(f"normalise must be one of {NORMALISATIONS}")
        if k is not None and k < 1:
            raise ValueError("k must be >= 1")
        self.view, self.weighting, self.normalise = view, weighting, normalise
        self.k, self.only_training = k, bool(only_training_neighbours)
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.term_space = None

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None,
            valid_labels=None) -> NeighbourVoting:
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        return self

    def _neighbour_rows(self, graph: Graph, ids) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """(weights of the neighbours that are training proteins, weights of all neighbours)."""
        adj = graph.rows(ids).tocsr()
        if self.weighting == "uniform":
            adj = adj.copy()
            adj.data = np.ones_like(adj.data)
        if self.k:
            adj = _top_k_rows(adj, self.k)
        cols = np.array([graph.index.get(p, -1) for p in self.store.ids.tolist()], dtype=np.int64)
        keep = cols >= 0
        pick = sp.csr_matrix(
            (np.ones(int(keep.sum()), dtype=np.float32),
             (cols[keep], np.flatnonzero(keep))), shape=(len(graph.nodes), len(self.store.ids))
        )
        return (adj @ pick).tocsr(), adj

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.store is None:
            raise RuntimeError("fit first")
        graph = proteins.views[self.view]
        train_w, all_w = self._neighbour_rows(graph, proteins.ids)
        num = (train_w @ self.store.matrix).tocsr()
        if self.normalise == "weight_sum":
            den = np.asarray((train_w if self.only_training else all_w).sum(axis=1)).ravel()
        elif self.normalise == "count":
            den = np.diff((train_w if self.only_training else all_w).indptr).astype(np.float64)
        else:
            den = np.ones(num.shape[0])
        inv = np.divide(1.0, den, out=np.zeros_like(den, dtype=np.float64), where=den > 0)
        out = sp.diags(inv.astype(np.float32)) @ num
        out = sp.csr_matrix(out, dtype=np.float32)
        out.data = np.clip(out.data, 0.0, 1.0)
        meta = {
            "predictor": f"neighbour_voting:{self.weighting}/{self.normalise}", "view": self.view,
            "nodes": len(graph.nodes), "edges": int(graph.weights.nnz // 2),
            "queries_in_network": int(sum(p in graph.index for p in proteins.ids.tolist())),
            "queries_without_labelled_neighbour": int((np.diff(train_w.indptr) == 0).sum()),
        }
        return ProteinTermMatrix(proteins.ids, self.store.terms, out, "scores", meta)

    def describe(self) -> dict[str, Any]:
        return {"name": getattr(self, "registry_name", "neighbour_voting"), "view": self.view,
                "weighting": self.weighting, "normalise": self.normalise, "k": self.k,
                "only_training_neighbours": self.only_training}

    def save(self, path) -> None:
        save_state(path, {"view": self.view, "weighting": self.weighting, "normalise": self.normalise,
                          "k": self.k, "only_training_neighbours": self.only_training}, self.store)

    @classmethod
    def load(cls, path) -> NeighbourVoting:
        params, store, _ = load_state(path)
        o = cls(params.pop("view"), **params)
        o.store, o.term_space = store, store.terms
        return o


@register("predictor", "label_propagation")
class LabelPropagation(Predictor):
    """Local-and-global-consistency label propagation on a graph view (Zhou et al.; SPROF-GO).

    ``F_0 = Y`` (the training labels, zero rows for unlabelled nodes), then ``n_iter`` times

        F <- (1 - alpha) Y + alpha S F,     S = D^-1/2 W D^-1/2.

    ``alpha`` in (0, 1) is the weight of the neighbourhood against the node's own label.  The result
    is clipped to [0, 1]; a node that no path connects to a labelled node keeps score 0.
    """

    def __init__(
        self,
        view: str = "network",
        *,
        alpha: float = 0.5,
        n_iter: int = 20,
        jaccard: bool = False,
    ):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        self.view, self.alpha, self.n_iter, self.jaccard = view, float(alpha), int(n_iter), bool(jaccard)
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.term_space = None

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None,
            valid_labels=None) -> LabelPropagation:
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        return self

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.store is None:
            raise RuntimeError("fit first")
        graph: Graph = proteins.views[self.view]
        w = graph.weights
        if self.jaccard:
            w = _weighted_jaccard(w)
        d = np.asarray(w.sum(axis=1)).ravel()
        inv = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0).astype(np.float32)
        s = sp.diags(inv) @ w @ sp.diags(inv)
        y = sp.lil_matrix((len(graph.nodes), len(self.store.terms)), dtype=np.float32)
        rows = np.array([graph.index.get(p, -1) for p in self.store.ids.tolist()], dtype=np.int64)
        keep = rows >= 0
        y[rows[keep]] = self.store.matrix[np.flatnonzero(keep)]
        y = sp.csr_matrix(y)
        f = y.copy()
        for _ in range(self.n_iter):
            f = ((1.0 - self.alpha) * y + self.alpha * (s @ f)).tocsr()
            f.eliminate_zeros()
        idx = np.array([graph.index.get(p, -1) for p in proteins.ids.tolist()], dtype=np.int64)
        ext = sp.vstack([f, sp.csr_matrix((1, f.shape[1]), dtype=np.float32)]).tocsr()
        out = sp.csr_matrix(ext[np.where(idx < 0, f.shape[0], idx)], dtype=np.float32)
        out.data = np.clip(out.data, 0.0, 1.0)
        meta = {
            "predictor": "label_propagation", "view": self.view, "alpha": self.alpha,
            "n_iter": self.n_iter, "jaccard": self.jaccard, "nodes": len(graph.nodes),
            "labelled_nodes": int(keep.sum()),
            "queries_not_in_network": int((idx < 0).sum()),
        }
        return ProteinTermMatrix(proteins.ids, self.store.terms, out, "scores", meta)

    def describe(self) -> dict[str, Any]:
        return {"name": getattr(self, "registry_name", "label_propagation"), "view": self.view,
                "alpha": self.alpha, "n_iter": self.n_iter, "jaccard": self.jaccard}

    def save(self, path) -> None:
        save_state(path, {"view": self.view, "alpha": self.alpha, "n_iter": self.n_iter,
                          "jaccard": self.jaccard}, self.store)

    @classmethod
    def load(cls, path) -> LabelPropagation:
        params, store, _ = load_state(path)
        o = cls(params.pop("view"), **params)
        o.store, o.term_space = store, store.terms
        return o


def _top_k_rows(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep the ``k`` largest entries of every row (ties: the smaller column index wins)."""
    m = m.tocsr()
    keep = np.zeros(m.nnz, dtype=bool)
    for i in range(m.shape[0]):
        lo, hi = m.indptr[i], m.indptr[i + 1]
        if hi - lo <= k:
            keep[lo:hi] = True
        else:
            order = np.lexsort((m.indices[lo:hi], -m.data[lo:hi]))[:k]
            keep[lo + order] = True
    out = sp.csr_matrix((m.data[keep], m.indices[keep], np.concatenate(
        [[0], np.cumsum([keep[m.indptr[i]:m.indptr[i + 1]].sum() for i in range(m.shape[0])])]
    )), shape=m.shape)
    return out


def _weighted_jaccard(w: sp.csr_matrix) -> sp.csr_matrix:
    """SPROF-GO Eq. (6): J_ij = sum_k min(W_ik, W_jk) / sum_k max(W_ik, W_jk), on the edges of ``w``.

    Computed as ``sum min = (W W^T)``-style only for the pairs that are already connected, so the
    result keeps the sparsity of ``w``; dense min/max over all pairs would be O(n^2).
    """
    w = w.tocsr()
    coo = sp.triu(w, k=1).tocoo()
    vals = np.zeros(len(coo.data), dtype=np.float32)
    rows = {i: (w.indices[w.indptr[i]:w.indptr[i + 1]], w.data[w.indptr[i]:w.indptr[i + 1]])
            for i in set(coo.row.tolist()) | set(coo.col.tolist())}
    for n, (i, j) in enumerate(zip(coo.row.tolist(), coo.col.tolist())):
        ci, vi = rows[i]
        cj, vj = rows[j]
        allc = np.union1d(ci, cj)
        a = np.zeros(len(allc), dtype=np.float32)
        b = np.zeros(len(allc), dtype=np.float32)
        a[np.searchsorted(allc, ci)] = vi
        b[np.searchsorted(allc, cj)] = vj
        den = np.maximum(a, b).sum()
        vals[n] = float(np.minimum(a, b).sum() / den) if den > 0 else 0.0
    j = sp.coo_matrix((vals, (coo.row, coo.col)), shape=w.shape).tocsr()
    return (j + j.T).tocsr()
