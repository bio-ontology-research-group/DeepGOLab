"""Score fold-local vocabularies without losing unlearnable positives."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..combine import align_to, union_space
from ..metrics import deepgo_eval, flat_fmax, pair_aupr
from ..registry import resolve
from ..types import ProteinTermMatrix
from .fitting import checked
from .study import component


def pool(predictions):
    ids = [p for pred in predictions for p in pred.proteins]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated out-of-fold protein")
    space = union_space([p.terms for p in predictions])
    return ProteinTermMatrix(
        ids, space, sparse.vstack([align_to(m, space) for m in predictions], format="csr"), "scores"
    )


def ensemble(predictions, method):
    spec = component(method)
    ids = predictions[0].proteins
    if any(not np.array_equal(ids, m.proteins) for m in predictions):
        raise ValueError("Different test panels")
    space = union_space([p.terms for p in predictions])
    if spec["name"] not in ("mean", "available_mean", "max"):
        fn = resolve("ensemble", spec["name"])
        return checked(fn(predictions, **spec["params"]), ids, space)
    if spec["params"]:
        raise ValueError("Unexpected ensemble parameters")
    rows = sparse.csr_matrix((len(ids), len(space)), dtype=np.float32)
    counts = np.zeros(len(space), dtype=np.float32)
    idx = space.index()
    for scores in predictions:
        matrix = align_to(scores, space)
        rows = rows.maximum(matrix) if spec["name"] == "max" else rows + matrix
        counts[[idx[t] for t in scores.terms.terms]] += 1
    if spec["name"] == "mean":
        rows = rows / len(predictions)
    if spec["name"] == "available_mean":
        rows = rows @ sparse.diags(1 / counts)
    return ProteinTermMatrix(ids, space, rows, "scores")


def _go_scores(pred, truth, ontology, reference, requested):
    opts = {}
    if "smin" in requested:
        full = ontology.term_space()
        training = reference.select_terms(full, missing="empty")
        opts = {"ia": ontology.information_accretion(training), "ia_terms": full}
    table = deepgo_eval(pred, truth, ontology, propagate_pred=False, propagate_truth=False, **opts)
    return {f"{m}.{r['aspect']}": float(r[m]) for r in table.to_dicts() if r["n_proteins"] for m in requested}


def evaluate(metrics, pred, truth, ontology, reference):
    truth = truth.select_proteins(pred.proteins)
    space = union_space([pred.terms, truth.terms])
    available = set(pred.terms.terms)
    yt = truth.matrix.getnnz(axis=0)
    terms = {t for t, n in zip(truth.terms.terms, yt, strict=True) if n}
    pos = int(truth.matrix.nnz)
    if not pos:
        raise ValueError("No evaluable positives")
    coverage = dict(
        terms=len(terms),
        covered_terms=len(terms & available),
        positives=pos,
        covered_positives=int(sum(n for t, n in zip(truth.terms.terms, yt, strict=True) if t in available)),
        missing_terms=sorted(terms - available),
    )
    pred = pred.select_terms(space, missing="empty")
    truth = truth.select_terms(space, missing="empty")
    results = {}
    go = []
    for item in metrics:
        if callable(item):
            name = getattr(item, "__name__", type(item).__name__)
            metric, args = item, {}
        else:
            spec = component(item)
            name, args = spec["name"], spec["params"]
            metric = None
        if metric is None and name in ("fmax", "aupr", "smin"):
            if args:
                raise ValueError(f"Use a registered metric for extra {name} parameters")
            if ontology:
                go.append(name)
            elif name == "fmax":
                results[name] = flat_fmax(pred, truth, thresholds=np.arange(1, 101) / 100)
            elif name == "aupr":
                results[name] = pair_aupr(pred, truth)
            else:
                raise ValueError("smin requires a GO ontology")
            continue
        if metric is None:
            metric = resolve("metric", name)
        res = metric(pred, truth, ontology, **args)
        if isinstance(res, dict):
            for key, v in res.items():
                if v is not None:
                    results[f"{name}.{key}"] = float(v)
        else:
            results[name] = float(res)
    if go:
        results.update(_go_scores(pred, truth, ontology, reference, go))
    if not results or not all(np.isfinite(v) for v in results.values()):
        raise ValueError("Metrics returned no finite evaluation")
    return dict(proteins=len(pred.proteins), coverage=coverage, metrics=results)


def summary(rows):
    keys = sorted(set().union(*(r["metrics"] for r in rows)))
    vals = {k: [r["metrics"][k] for r in rows if k in r["metrics"]] for k in keys}
    return dict(
        mean={k: float(np.mean(v)) for k, v in vals.items()},
        std={k: float(np.std(v)) for k, v in vals.items()},
        folds_scored={k: len(v) for k, v in vals.items()},
    )
