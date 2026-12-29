"""Stand-in for the Ontology of the ontology package (only what postprocess / combine use) and test helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from deepgolab.hits import HitTable
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "transfer"
RELEASE = "go:2026-01-01:deadbeef"
TERMS = ["T1", "T2", "T3", "T4", "T5"]
PARENTS = {"T2": ["T1"], "T3": ["T1"], "T5": ["T4"]}
NAMESPACE = {"T1": "molecular_function", "T2": "molecular_function", "T3": "molecular_function",
             "T4": "biological_process", "T5": "biological_process"}


class StandInOntology:
    """propagate(m, mode, full), namespace(term), namespaces(): the interface postprocess relies on."""

    def __init__(self, parents=PARENTS, namespace=NAMESPACE):
        self.parents, self._ns = parents, dict(namespace)

    def ancestors(self, t):
        out, todo = {t}, [t]
        while todo:
            for p in self.parents.get(todo.pop(), []):
                if p not in out:
                    out.add(p)
                    todo.append(p)
        return out

    def namespace(self, term):
        return self._ns.get(term, "")

    def namespaces(self):
        return {"molecular_function": "T1", "biological_process": "T4"}

    def propagate(self, m, mode="max", full=False):
        assert mode == "max"
        # `full=True` would widen the matrix to every term of the release; this stand-in has no
        # release beyond `TERMS`, so the tests that use it all propagate inside the given space.
        assert not full
        x = m.matrix.toarray()
        out = x.copy()
        ti = m.terms.index()
        for t, j in ti.items():
            for a in self.ancestors(t):
                if a in ti:
                    out[:, ti[a]] = np.maximum(out[:, ti[a]], x[:, j])
        return ProteinTermMatrix(m.proteins, m.terms, sp.csr_matrix(out), m.kind, dict(m.meta))


def space(terms=TERMS):
    return TermSpace(RELEASE, np.asarray(terms, dtype=object))


def read_labels(path=FIX / "labels.tsv", proteins=("t1", "t2", "t3", "t4")) -> ProteinTermMatrix:
    df = pl.read_csv(path, separator="\t")
    return ProteinTermMatrix.from_triples(list(proteins), space(), [(p, t, 1.0) for p, t in df.iter_rows()], kind="labels")


def read_hits(path=FIX / "hits.tsv") -> HitTable:
    return HitTable(pl.read_csv(path, separator="\t"), {"tool": "hand-made"})


def pset(ids, **views) -> ProteinSet:
    return ProteinSet(ids, views)


def dense(m: ProteinTermMatrix) -> np.ndarray:
    return m.matrix.toarray()


class ArrayView:
    """A ProteinSet view backed by an array: `get(ids)` returns the rows of `ids` (the view protocol)."""

    def __init__(self, ids, array):
        self.index = {p: i for i, p in enumerate(ids)}
        self.array = np.asarray(array)

    def get(self, ids):
        return self.array[[self.index[p] for p in ids]]
