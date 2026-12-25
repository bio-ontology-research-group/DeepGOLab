"""Shared helpers of the transfer predictors: label store, calling the Rust kernel, save/load."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..types import ProteinSet, ProteinTermMatrix, TermSpace

NORMS = ("sum_over_weight_sum", "sum_over_count", "max", "max_over_max")
DUPS = ("keep", "last", "max", "sum")


def core():
    """The Rust extension submodule (imported late so that pure-Python users get a clear error)."""
    from .. import _core

    return _core.transfer


class LabelStore:
    """Training labels as CSR structure aligned to the training protein ids (stored entries = annotated)."""

    def __init__(self, ids: np.ndarray, terms: TermSpace, matrix: sp.csr_matrix):
        self.ids = np.asarray(ids, dtype=object)
        self.terms = terms
        m = sp.csr_matrix(matrix, dtype=np.float32)
        m.sum_duplicates()
        m.eliminate_zeros()
        m.sort_indices()
        self.matrix = m
        self.indptr = np.ascontiguousarray(m.indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(m.indices, dtype=np.int32)

    @classmethod
    def from_fit(cls, train: ProteinSet, labels: ProteinTermMatrix) -> LabelStore:
        if labels.kind != "labels":
            raise ValueError(f"fit needs kind='labels', got {labels.kind!r}")
        sel = labels.select_proteins(train.ids, missing="error")
        return cls(sel.proteins, labels.terms, sel.matrix)

    def __len__(self) -> int:
        return len(self.ids)

    def id_index(self) -> dict[str, int]:
        return {p: i for i, p in enumerate(self.ids.tolist())}


def run_aggregate(
    n_queries: int,
    q: np.ndarray,
    t: np.ndarray,
    w: np.ndarray,
    store: LabelStore,
    norm: str,
    dup: str = "keep",
    top_k: int = 0,
) -> tuple[sp.csr_matrix, dict[str, int]]:
    """Call the Rust kernel; returns the CSR score matrix (queries x terms) and the kernel statistics."""
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}")
    if dup not in DUPS:
        raise ValueError(f"dup must be one of {DUPS}")
    indptr, indices, data, stats = core().aggregate(
        int(n_queries),
        np.ascontiguousarray(q, dtype=np.int32),
        np.ascontiguousarray(t, dtype=np.int32),
        np.ascontiguousarray(w, dtype=np.float32),
        store.indptr,
        store.indices,
        len(store.terms),
        norm,
        dup,
        int(top_k),
    )
    m = sp.csr_matrix((data, indices, indptr), shape=(n_queries, len(store.terms)), dtype=np.float32)
    return m, dict(stats)


def scores_matrix(proteins: ProteinSet, store: LabelStore, m: sp.csr_matrix, meta: dict[str, Any]) -> ProteinTermMatrix:
    if m.nnz and (not np.isfinite(m.data).all() or m.data.min() < 0 or m.data.max() > 1):
        raise AssertionError("transfer produced scores outside [0, 1]")  # cannot happen; guards the contract
    return ProteinTermMatrix(proteins.ids, store.terms, m, kind="scores", meta=meta)


# ---- persistence ------------------------------------------------------------------------------------
def save_state(path: str | Path, params: dict[str, Any], store: LabelStore, extra: dict[str, np.ndarray] | None = None):
    path = Path(path).with_suffix(".npz")
    arrays = {
        "ids": np.asarray(store.ids.tolist(), dtype=str),
        "terms": np.asarray(store.terms.terms.tolist(), dtype=str),
        "indptr": store.indptr,
        "indices": store.indices,
        "header": np.asarray(json.dumps({"params": params, "ontology": store.terms.ontology}, default=str)),
    }
    arrays.update(extra or {})
    np.savez_compressed(path, **arrays)


def load_state(path: str | Path):
    z = np.load(Path(path).with_suffix(".npz"), allow_pickle=False)
    h = json.loads(str(z["header"]))
    n, k = len(z["ids"]), len(z["terms"])
    m = sp.csr_matrix((np.ones(len(z["indices"]), dtype=np.float32), z["indices"], z["indptr"]), shape=(n, k))
    store = LabelStore(z["ids"].astype(object), TermSpace(h["ontology"], z["terms"].astype(object)), m)
    return h["params"], store, z


def n_threads() -> int:
    v = os.environ.get("PROTFUNC_THREADS")
    return int(v) if v else (os.cpu_count() or 1)
