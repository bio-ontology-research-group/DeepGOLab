"""Measure the effect of propagation and score truncation on DeepGOZero Table 8."""

import argparse
import json
from pathlib import Path

import numpy as np
from deepgolab.datasets._convert import frame_columns
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS, Recipe
from sklearn.metrics import roc_auc_score


def audit(root, predictions, aspect):
    go = Ontology.load(root / "go.obo", relations=DEEPGO_RELATIONS)
    terms = frame_columns(root / aspect / "terms.pkl")["gos"]
    data = frame_columns(
        predictions / aspect / "predictions_deepgozero.pkl", columns=["proteins", "preds", "prop_annotations"]
    )
    p = np.stack(data["preds"])
    if p.shape != (len(set(data["proteins"])), len(terms)):
        raise ValueError("Check term order and unique test IDs")
    report = {}
    recipe = Recipe.load(Path(__file__).resolve().parents[1] / "recipes/deepgozero_swissprot.yaml")
    for t in recipe.targets:
        if t.metric != "table8_auc" or t.aspect != aspect:
            continue
        term = t.column
        y = np.array([term in labels for labels in data["prop_annotations"]])
        descendants = go.descendants(term)
        cols = [i for i, s in enumerate(terms) if s in descendants and go.resolve(s) == s]
        raw = p[:, terms.index(term)]
        propagated = p[:, cols].max(axis=1)
        row = dict(published=t.value, positives=int(y.sum()), proteins=len(y), descendant_columns=len(cols))
        for label, values in (("raw", raw), ("propagated", propagated)):
            row[label] = roc_auc_score(y, values)
            row[label + "_floored"] = roc_auc_score(y, np.where(values < 0.01, 0, values))
        report[term] = row
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("predictions", type=Path)
    args = ap.parse_args()
    print(json.dumps({a: audit(args.root, args.predictions, a) for a in ("mf", "bp", "cc")}, indent=2))
