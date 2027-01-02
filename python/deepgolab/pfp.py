"""Protein function prediction as fit(train, valid) -> score(query).

A small Python entry point using the same data types and evaluation as fold
studies. No registration, configuration files or torch imports are required.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .bench.fitting import checked, subset
from .bench.scoring import evaluate, pool, summary
from .predictors_base import Predictor
from .types import ProteinSet, ProteinTermMatrix, Split, TermSpace


@dataclass(frozen=True)
class Examples:
    proteins: ProteinSet
    labels: ProteinTermMatrix
    ontology: Any = None

    @property
    def terms(self) -> TermSpace:
        return self.labels.terms


Score = Callable[[ProteinSet], ProteinTermMatrix | np.ndarray | sparse.spmatrix]
Fit = Callable[[Examples, Examples | None], Score]


@dataclass(frozen=True)
class Result:
    split: Split
    fitted: Score
    predict: Callable[[ProteinSet], ProteinTermMatrix]
    scores: ProteinTermMatrix
    report: dict


@dataclass(frozen=True)
class _Rows:
    """Keep ordinary view lookups within a partition, even after subset()."""

    source: ProteinSet
    name: str
    allowed: frozenset

    def get(self, ids):
        if not self.allowed.issuperset(ids):
            raise ValueError("View requested proteins outside this partition")
        return self.source.subset(ids).view(self.name)


def _rows(proteins, ids):
    allowed = frozenset(ids)
    return ProteinSet(ids, {k: _Rows(proteins, k, allowed) for k in proteins.views})


def _examples(proteins, labels, ontology):
    ids = proteins.ids
    y = labels.select_proteins(ids)
    # Free-form provenance can include counts or IDs from other folds.
    y.meta.clear()
    return Examples(_rows(proteins, ids), y, ontology)


def _check(scores, query, terms):
    if isinstance(scores, np.ndarray) or sparse.issparse(scores):
        scores = ProteinTermMatrix(query.ids, terms, scores)
    scores = checked(scores, query.ids, terms)
    if scores.terms != terms:
        raise ValueError("Expected scores in the declared output vocabulary and order")
    return scores


def run(
    proteins: ProteinSet,
    labels: ProteinTermMatrix,
    *,
    split: Split | Callable[[ProteinSet], Split],
    fit: Fit,
    ontology=None,
    terms: TermSpace | None = None,
    min_count: int = 1,
    postprocess: Callable[[ProteinTermMatrix], ProteinTermMatrix] | None = None,
    metrics=("fmax",),
) -> Result:
    """Fit and evaluate one inductive split. Pass an explicit TermSpace for zero-shot outputs.

    split receives inputs without annotations. fit receives only training and optional
    validation examples. Its return value may be a function or a callable model.
    The scorer returns a ProteinTermMatrix or an array in query and training-term order.
    """
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    if labels.kind != "labels" or not np.all(labels.matrix.data == 1):
        raise ValueError("Expected binary annotations of kind labels")
    if ontology is not None and ontology.release_id != labels.terms.ontology:
        raise ValueError("Ontology release differs from the labels")
    if len(set(proteins.ids)) != len(proteins):
        raise ValueError("Duplicate protein IDs")
    parts = split(proteins) if callable(split) else split
    if not isinstance(parts, Split):
        raise TypeError("A split must return a deepgolab.types.Split")
    if len(parts.proteins) != len(proteins) or set(parts.proteins) != set(proteins.ids):
        raise ValueError("Split must assign every input ID exactly once, including dropped rows")
    if set(parts.fold) - {"train", "valid", "test", "dropped"}:
        raise ValueError("Use train, valid, test or dropped for each protein")
    train, valid, test = (parts.ids(name) for name in ("train", "valid", "test"))
    if not len(train) or not len(test):
        raise ValueError("Need nonempty train and test groups")
    if not isinstance(min_count, int) or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    truth = labels.select_proteins(test)
    if terms is None:
        y = subset(labels, train, min_count)
        terms = y.terms
    else:
        if min_count != 1 or not len(terms):
            raise ValueError("Use a nonempty explicit vocabulary or min_count")
        y = labels.select_proteins(train).select_terms(terms, missing="empty")
    y.meta.clear()
    training = Examples(_rows(proteins, train), y, ontology)
    validation = None
    if len(valid):
        v = labels.select_proteins(valid).select_terms(terms, missing="empty")
        v.meta.clear()
        validation = Examples(_rows(proteins, valid), v, ontology)
    score = fit(training, validation)
    if not callable(score):
        raise TypeError("fit must return a callable score(query)")

    def predict(query):
        result = _check(score(query), query, terms)
        if postprocess is not None:
            result = checked(postprocess(result), query.ids, terms)
        return result

    pred = predict(_rows(proteins, test))
    report = evaluate(metrics, pred, truth, ontology, y)
    return Result(parts, score, predict, pred, report)


def cross_validate(proteins, labels, *, splits: Iterable[Split], fit: Fit, **kwargs):
    """Return out-of-fold scores and reports. Each protein must be tested exactly once.

    Discard fitted models after each fold. For a separate panel, refits and temporal
    evaluation, use FunctionalPredictor with the existing study runner.
    """
    splits = list(splits)
    if len(splits) < 2:
        raise ValueError("Need at least two folds")
    held = [p for split in splits for p in split.ids("test")]
    if len(held) != len(proteins) or set(held) != set(proteins.ids):
        raise ValueError("Test every protein exactly once across folds")
    predictions, rows = [], []
    for split in splits:
        result = run(proteins, labels, split=split, fit=fit, **kwargs)
        predictions.append(result.scores)
        rows.append(result.report)
        del result
    scores = pool(predictions).select_proteins(proteins.ids)
    return scores, dict(per_fold=rows, **summary(rows))


def from_predictor(factory: Callable[[], Predictor]) -> Fit:
    """Use an existing DGL predictor, constructing a fresh instance per fit."""

    def fit(train, valid):
        model = factory()
        model.fit(
            train.proteins, train.labels, valid.proteins if valid else None, valid.labels if valid else None
        )
        return model.predict

    return fit


class FunctionalPredictor(Predictor):
    """Use a Python fit function inside the existing study/recipe runners."""

    trains = True

    def __init__(self, fit: Fit, ontology=None):
        self.learn = fit
        self.ontology = ontology

    def fit(self, train, labels, valid=None, valid_labels=None):
        self.term_space = labels.terms
        validation = None if valid is None else _examples(valid, valid_labels, self.ontology)
        self.score = self.learn(_examples(train, labels, self.ontology), validation)
        return self

    def predict(self, proteins):
        return _check(self.score(_rows(proteins, proteins.ids)), proteins, self.term_space)
