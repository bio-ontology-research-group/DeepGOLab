"""Scoring recipes for labelled matrices. Scoring alone never certifies training."""

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .registry import resolve
from .types import ProteinTermMatrix, TermSpace


class ScoreRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: list[str] = Field(min_length=1)
    params: dict = Field(default_factory=dict)
    requires_ia: bool = False
    cafa_121: bool = False

    @classmethod
    def load(cls, path: Path, method: str):
        spec = cls.model_validate(yaml.safe_load(path.read_text())[method])
        for metric in spec.metrics:
            resolve("metric", metric)
        return spec

    def score(
        self, pred: ProteinTermMatrix, truth: ProteinTermMatrix, ontology=None, *, ia=None, ia_terms=None
    ):
        if pred.kind != "scores" or truth.kind != "labels":
            raise ValueError("Expected scores and labels")
        truth.terms.check_same_release(pred.terms)
        if not len(truth.proteins) or set(pred.proteins) != set(truth.proteins):
            raise ValueError("Test identifiers differ. Include empty rows for abstentions")
        values = pred.matrix.data
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError("Predictions must be probabilities or binary calls")
        if not truth.matrix.nnz or np.any(truth.matrix.data != 1):
            raise ValueError("Need nonempty binary labels")
        if self.cafa_121:
            if ontology is None:
                raise ValueError("CAFA-evaluator replay requires an ontology")
            pred = _cafa121_propagate(pred, ontology)
            truth = _cafa121_propagate(truth, ontology)
        kwargs = self.params.copy()
        if self.requires_ia:
            if ia is None or ia_terms is None:
                raise ValueError("Need information accretion weights and their term order")
            kwargs.update(ia=ia, ia_terms=ia_terms)
        return {name: resolve("metric", name)(pred, truth, ontology, **kwargs) for name in self.metrics}


def _cafa121_paths(go):
    """Reproduce CAFA-evaluator 1.2.1's single pass, including its duplicate-edge ordering.

    Graph.top_sort counts each child once but decrements separately for is_a and part_of.
    A parent may therefore run early. Its children still contribute their direct scores,
    but contributions arriving later don't propagate through it. Keep this out of the
    normal ontology closure. Terms retain OBO order within each namespace.
    """
    namespace = {t: go.namespace(t) for t in go.terms}
    parents = {
        t: [p for r, p in go.parents(t) if r in ("is_a", "part_of") and namespace.get(p) == ns]
        for t, ns in namespace.items()
    }
    children = {t: set() for t in parents}
    for term, edges in parents.items():
        for parent in edges:
            children[parent].add(term)
    remaining = {t: len(c) for t, c in children.items()}
    order = [t for t, count in remaining.items() if not count]
    for term in order:
        for parent in parents[term]:
            remaining[parent] -= 1
            if remaining[parent] == 0:
                order.append(parent)
    if len(order) != len(parents):
        raise ValueError("CAFA-evaluator requires an acyclic ontology")
    # Reverse the max updates to find all destinations of each original column.
    paths = {t: {t} for t in parents}
    for parent in reversed(order):
        for term in children[parent]:
            paths[term].update(paths[parent])
    return paths


def _cafa121_propagate(matrix, go):
    from scipy.sparse import csr_matrix

    from .ontology import _map_max

    go.term_space().check_same_release(matrix.terms)
    paths = go._cached("cafa121_paths", lambda: _cafa121_paths(go))
    rows = [paths[go.resolve(t)] for t in matrix.terms.terms]
    columns = TermSpace(go.release_id, sorted(set().union(*rows)))
    indices = columns.index()
    offsets = np.cumsum([0] + [len(row) for row in rows])
    targets = [indices[t] for row in rows for t in row]
    mapping = csr_matrix((np.ones(len(targets), bool), targets, offsets), shape=(len(rows), len(columns)))
    return ProteinTermMatrix(
        matrix.proteins, columns, _map_max(matrix.matrix, mapping, len(columns)), matrix.kind
    )


def maximum_separation(distances):
    """CLEAN's first large separation among the ten closest EC centres per row."""
    x = np.asarray(distances, dtype=float)
    if x.ndim != 2 or x.shape[1] < 10 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected at least ten finite, nonnegative distances per row")
    order = x.argsort(kind="stable", axis=1)[:, :10]
    top = np.take_along_axis(x, order, axis=1)
    centre = (top[:, 1:].sum(axis=1) + 10 * top[:, -1]) / 19
    gaps = np.abs(np.diff(np.abs(top - centre[:, None]), axis=1))
    first = (gaps > gaps.mean(axis=1, keepdims=True)).argmax(axis=1)
    count = np.where(first < 5, first + 1, 1)
    calls = np.zeros_like(x, dtype=bool)
    np.put_along_axis(calls, order, np.arange(10) < count[:, None], axis=1)
    return calls


def check_out_of_fold(ids, folds):
    """Check held-out IDs against each base learner's declared training IDs."""
    expected = set(ids)
    if not expected or len(expected) != len(ids):
        raise ValueError("Expected unique training identifiers")
    covered = set()
    for train, held in folds:
        train, held = list(train), list(held)
        if not train or not held or len(set(held)) != len(held) or set(train).intersection(held):
            raise ValueError("Empty fold, duplicate row or training leakage")
        if covered.intersection(held) or set(train).union(held) != expected:
            raise ValueError("Invalid fold membership")
        covered.update(held)
    if covered != expected:
        raise ValueError("Missing out-of-fold predictions")
