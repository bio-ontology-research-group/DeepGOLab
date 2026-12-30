"""Fit on one frozen release and score in the evaluation release's vocabulary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from deepgolab.datasets import Dataset, SparseView
from deepgolab.features.store import EmbeddingView
from deepgolab.metrics import flat_fmax
from deepgolab.pretrained import digest
from deepgolab.registry import build
from deepgolab.types import ProteinTermMatrix, TermSpace

from .builder import verify


def datasets(path, aspect=None):
    manifest = verify(path)
    if manifest["kind"] == "native":
        raise ValueError("This benchmark uses its original method-specific reader")
    path = Path(path)
    train = Dataset.load(path / "start")
    test = Dataset.load(path / "end") if (path / "end").is_dir() else train
    report = manifest["report"]
    if not aspect and len(train.labels) == 1:
        aspect = next(iter(train.labels))
    if aspect not in train.labels:
        raise ValueError(f"Select one of {list(train.labels)}")
    key = report["splits"][aspect] if "splits" in report else report["split"]
    return train, test, aspect, key


def _align_features(start, end):
    """Keep the fit-time column order, even when the later release adds or loses domains."""
    from scipy.sparse import csr_matrix

    for name, old in start.proteins.views.items():
        new = end.proteins.views.get(name)
        if new is None or type(new) is not type(old):
            raise ValueError(f"Missing or incompatible end feature {name}")
        if isinstance(old, SparseView):
            lookup = {value: i for i, value in enumerate(old.vocab)}
            indices = [lookup.get(value, -1) for value in new.vocab]
            rows = np.flatnonzero(np.asarray(indices) >= 0)
            cols = np.asarray(indices, dtype=int)[rows]
            projection = csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(new.vocab), len(old.vocab))
            )
            end.proteins.views[name] = SparseView(new.ids, old.vocab, new.matrix @ projection)
        if isinstance(old, EmbeddingView) and old.store.encoder != new.store.encoder:
            raise ValueError(f"Encoder changed between releases for {name}")


def align(scores, truth, mapping, known):
    """Project old scores for evaluation only. Keep unpredictable truth in recall."""
    missing = set(truth.proteins) - set(scores.proteins)
    if missing:
        raise ValueError("Predictions missing test rows")
    if scores.matrix.nnz and (
        not np.isfinite(scores.matrix.data).all()
        or scores.matrix.data.min() < 0
        or scores.matrix.data.max() > 1
    ):
        raise ValueError("Scores must be finite probabilities")
    mapped = {t: mapping.get(t, [t]) for t in scores.terms.terms}
    vocabulary = sorted(set(truth.terms.terms) | {target for values in mapped.values() for target in values})
    space = TermSpace(truth.terms.ontology, vocabulary)
    mask = {p: set(ts) for p, ts in known.items()}
    pairs = (
        (p, new, v) for p, term, v in scores.triples() for new in mapped[term] if new not in mask.get(p, ())
    )
    return (
        ProteinTermMatrix.from_triples(truth.proteins, space, pairs),
        truth.select_terms(space, missing="empty"),
    )


def run(path, out, predictor="naive", aspect=None, params=None):
    path, out = Path(path), Path(out)
    start, end, aspect, split = datasets(path, aspect)
    spec = yaml.safe_load((path / "recipe.yaml").read_text())
    if "development" in spec:
        raise ValueError("Use deepgolab run RECIPE --benchmark-dir DIRECTORY for fold studies")
    selected = spec["split"]
    fold = start.splits[split]
    train_ids = [
        p for p, f in zip(fold.proteins, fold.fold, strict=True) if f in selected.get("fit_folds", ["train"])
    ]
    test_ids = end.splits[split].ids(selected.get("test_fold", "test"))
    train_labels = start.labels_propagated.get(aspect, start.labels[aspect])
    test_labels = end.labels_propagated.get(aspect, end.labels[aspect])
    have = set(test_labels.proteins)
    test_ids = [p for p in test_ids if p in have]
    if not train_ids or not test_ids:
        raise ValueError("Empty training or test set")
    if start is end and set(train_ids) & set(test_ids):
        raise ValueError("Overlapping folds")
    train = train_labels.select_proteins(train_ids, missing="empty").select_terms(
        start.term_space[aspect], missing="empty"
    )
    truth = test_labels.select_proteins(test_ids)
    if params and "name" in params:
        raise ValueError("Predictor name cannot be a parameter")
    model = build("predictor", {"name": predictor, **(params or {})})
    model.fit(start.proteins.subset(train_ids), train)
    if start is not end:
        _align_features(start, end)
    scores = model.predict(end.proteins.subset(test_ids))
    delta = json.loads((path / "changes.json").read_text()) if start is not end else {}
    pred, truth = align(scores, truth, delta.get("mapping", {}), delta.get("known", {}))
    result = dict(
        benchmark=digest(path / "manifest.json"),
        predictor=predictor,
        params=params or {},
        aspect=aspect,
        train=len(train_ids),
        test=len(test_ids),
        fit_terms=len(train.terms),
        evaluation_terms=len(truth.terms),
        train_ontology=train.terms.ontology,
        test_ontology=truth.terms.ontology,
        fmax=flat_fmax(pred, truth, thresholds=np.arange(1, 101) / 100),
    )
    out.mkdir(parents=True, exist_ok=False)
    pred.save(out / "scores.npz")
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
