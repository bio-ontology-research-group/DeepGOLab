"""Flat baselines without an ontology: the runner needs a GO `Ontology`, which the EC benchmark of DeepFRI does not
have (EC numbers are flat labels there).  This driver fits the registered predictors on the fitting folds of a
named split and scores the test fold with the flat metrics, which is what `deepgolab run` does for GO.

    python -m deepgolab._recipe.flat deepfri_ec --out runs/deepfri_ec_flat

It is used for `deepfri_ec` (all five identity subsets) and, as a cross-check of the runner, for `deepfri_go`.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from deepgolab import metrics as M
from deepgolab._recipe import predictors as _predictors  # noqa: F401  (registers naive_deepgo)
from deepgolab.datasets import build_dataset
from deepgolab.datasets.base import Dataset
from deepgolab.registry import build as build_part
from deepgolab.types import ProteinSet

PREDICTORS = (
    ("naive", {"name": "naive"}, ()),
    ("naive_max", {"name": "naive_deepgo"}, ()),
    ("blast_identity", {"name": "blast_knn"}, ("hits:diamond",)),
    ("blast_identity_e3", {"name": "blast_knn", "max_evalue": 1e-3}, ("hits:diamond",)),
    ("diamond_score", {"name": "diamond_score"}, ("hits:diamond",)),
    ("diamond_blast", {"name": "diamond_blast"}, ("hits:diamond",)),
)


def evaluate_split(
    ds: Dataset, aspect: str, split_name: str, fit_folds=("train", "valid"), test_fold="test"
) -> list[dict]:
    """One row per predictor and metric: flat Fmax, micro AUPR over all chain-term pairs, macro AUPR over terms.
    Fitting uses the chains of `fit_folds` that have a label in `aspect`; the truth is the labelled chains of
    `test_fold`."""
    labels = ds.labels_propagated.get(aspect) or ds.labels[aspect]
    split = ds.splits[split_name]
    have = set(labels.proteins.tolist())

    def ids(folds):
        sel = np.isin(split.fold.astype(str), list(folds))
        return [p for p in split.proteins[sel].tolist() if p in have]

    fit_ids, test_ids = ids(fit_folds), ids([test_fold])
    if set(fit_ids) & set(test_ids):
        raise RuntimeError("test chains in the fitting folds")
    fit_labels = labels.select_proteins(fit_ids)
    truth = labels.select_proteins(test_ids)
    rows = []
    for pid, spec, views in PREDICTORS:
        model = build_part("predictor", dict(spec))
        model.fit(ProteinSet(fit_ids, ds.proteins.views), fit_labels)
        pred = model.predict(ProteinSet(test_ids, ds.proteins.views))
        row = {
            "split": split_name,
            "aspect": aspect,
            "predictor": pid,
            "n_test": len(test_ids),
            "n_train": len(fit_ids),
            "n_terms": len(labels.terms),
            "fmax": M.flat_fmax(pred, truth),
            "aupr_micro": M.pair_aupr(pred, truth),
            "aupr_macro": M.term_centric_macro(pred, truth)["aupr_macro"],
        }
        rows.append(row)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=["deepfri_ec", "deepfri_go"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--aspects", default=None, help="comma separated (default: all of the dataset)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    ds = build_dataset(a.dataset, diamond_threads=a.threads)
    aspects = a.aspects.split(",") if a.aspects else list(ds.labels)
    rows = []
    for aspect in aspects:
        for c in (30, 40, 50, 70, 95):
            rows += evaluate_split(ds, aspect, f"identity_{c}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows)
    df.write_parquet(out / "metrics.parquet")
    (out / "metrics.md").write_text(
        df.to_pandas().to_markdown(index=False, floatfmt=".3f") if _has_tabulate() else str(df)
    )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": a.dataset,
                "meta": ds.meta,
                "hits": ds.proteins.views["hits:diamond"].meta,
                "term_counts": {k: len(v.terms) for k, v in ds.labels.items()},
                "split_counts": {k: v.counts() for k, v in ds.splits.items()},
            },
            indent=1,
            default=str,
        )
    )
    print(df)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
