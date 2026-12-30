"""Fold-local fitting and model selection. Only historical labels are accessible here."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..combine import union_space
from ..metrics import flat_fmax
from ..predictors_base import Predictor
from ..registry import resolve
from ..run import _build_with_ontology
from ..types import ProteinTermMatrix
from .study import component


def subset(labels, ids, minimum=1):
    """Select output columns *after* selecting fit rows."""
    y = labels.select_proteins(ids)
    terms = y.terms.terms[y.matrix.getnnz(axis=0) >= minimum]
    if not len(terms):
        raise ValueError(f"No terms meet min_count={minimum} for this fold")
    return y.select_terms(terms)


def tuning_metric(pred, truth):
    return flat_fmax(pred, truth, thresholds=np.arange(1, 101) / 100)


def checked(scores, ids, space):
    if not isinstance(scores, ProteinTermMatrix) or scores.kind != "scores":
        raise TypeError("Predictors must return ProteinTermMatrix scores")
    space.check_same_release(scores.terms)
    if len(scores.proteins) != len(ids) or set(scores.proteins) != set(ids):
        raise ValueError("Predictions must contain exactly the requested protein IDs")
    values = scores.matrix.data
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Expected finite probabilities")
    return scores.select_proteins(ids)


def _hits(train, query, settings):
    from ..tools import diamond

    with TemporaryDirectory(prefix="dgl-transfer-") as directory:
        root = Path(directory)
        for part, proteins in (("train", train), ("query", query)):
            with (root / f"{part}.fa").open("w") as f:
                for pid, seq in zip(proteins.ids, proteins.view("sequence"), strict=True):
                    f.write(f">{pid}\n{seq}\n")
        return diamond.search(
            root / "query.fa", root / "train.fa", root / "search", **settings
        ).without_self()


class Pipeline:
    def __init__(self, study, proteins, labels, ontology):
        self.study = study
        self.proteins = proteins
        self.labels = labels
        self.ontology = ontology
        self.specs, self.combine_spec, self.post = study.pipeline()
        self.models = []
        self.combiner = None
        self.selection = {}

    @property
    def needs_validation(self):
        return bool(
            self.combine_spec
            or self.study.training.trainer
            or any(
                s["name"] == "neural" or getattr(resolve("predictor", s["name"]), "needs_validation", False)
                for s in self.specs
            )
        )

    def _construct(self, kind, component_spec, **extra):
        return _build_with_ontology(
            kind, {"name": component_spec["name"], **component_spec["params"]}, self.ontology, **extra
        )

    def _fit(self, fit, valid, epochs):
        self.train = self.proteins.subset(fit)
        validation = self.proteins.subset(valid) if valid else None
        self.models = []
        self.spaces = []
        for i, raw in enumerate(self.specs):
            spec = copy.deepcopy(raw)
            if spec["name"] == "neural":
                cfg = spec["params"].setdefault("trainer", {})
                if cfg.get("valid_fraction", 0):
                    raise ValueError("Use the recipe split for validation")
                if not valid:
                    cfg["early_stopping"] = None
                    if i in epochs:
                        cfg["epochs"] = epochs[i]
            model = self._construct("predictor", spec)
            if os.environ.get("PROTFUNC_NO_TRAIN") and (
                getattr(model, "trains", False) or self.study.training.trainer
            ):
                raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
            y = subset(self.labels, fit, spec.get("min_count", 1))
            val = self.labels.select_proteins(valid).select_terms(y.terms) if valid else None
            if self.study.training.trainer:
                hook = component(self.study.training.trainer)
                model = resolve("trainer", hook["name"])(
                    model, self.train, y, validation, val, **hook["params"]
                )
            else:
                model.fit(self.train, y, validation, val)
            if valid and spec["name"] == "neural":
                epochs[i] = int(model.fit_info["best_epoch"]) + 1
            self.models.append(model)
            self.spaces.append(y.terms)

    def fit(self, ids, valid, *, refit):
        if not ids or set(ids) & set(valid):
            raise ValueError("Empty fitting set or overlapping validation")
        if self.needs_validation and not valid:
            raise ValueError("Tuning requires a separate validation group")
        epochs = {}
        self._fit(ids, valid, epochs)
        if self.combine_spec:
            scores = self._scores(self.proteins.subset(valid))
            cls = resolve("combiner", self.combine_spec["name"])
            kwargs = dict(self.combine_spec["params"])
            if self.combine_spec["name"] == "weighted_sum":
                kwargs["metric"] = tuning_metric
            self.combiner = cls.from_scores(
                scores, subset(self.labels, valid), ontology=self.ontology, **kwargs
            )
            self.selection["weights"] = getattr(self.combiner, "alphas", None)
        self.selection["epochs"] = epochs
        if refit and valid:
            # No outer-test labels enter this refit. Recompute the term list on
            # every outer-training row, including the inner validation group.
            self.models.clear()
            self._fit(ids + valid, [], epochs)
        self.selection.update(
            train=len(self.train.ids),
            validation=len(valid),
            term_counts=list(map(len, self.spaces)),
            refit=bool(refit and valid),
        )
        return self

    def _scores(self, query):
        scores = []
        for model, spec, space in zip(self.models, self.specs, self.spaces, strict=True):
            q = query.subset(query.ids)
            if spec.get("search") is not None:
                q.views["hits:diamond"] = _hits(self.train, q, spec["search"])
            result = checked(model.predict(q), q.ids, space)
            if set(result.terms.terms) - set(space.terms):
                raise ValueError("Predictor emitted terms outside its fitted vocabulary")
            scores.append(result)
        return scores

    def predict(self, query):
        scores = self._scores(query)
        m = self.combiner.combine(scores) if self.combiner else scores[0]
        if self.combiner:
            # Some combiners preserve obsolete inner-fold columns in their output.
            m = m.select_terms(union_space([v.terms for v in scores]), missing="empty")
        for spec in self.post:
            m = self._construct("postprocess", spec)(m)
        return checked(m, query.ids, self.labels.terms)

    def save(self, out):
        for i, model in enumerate(self.models):
            if getattr(type(model), "save", None) not in (None, Predictor.save):
                model.save(out / f"model-{i + 1}")
