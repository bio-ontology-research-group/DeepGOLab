"""Bound the effect of restoring clipped CNN outputs on DeepGOPlus Fmax at fixed alpha."""

import argparse
import json
from pathlib import Path

import numpy as np
from deepgolab.combine import WeightedSum
from deepgolab.datasets import Dataset
from deepgolab.metrics import deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix


def bound(ds, go, run, a):
    m = json.loads((run / "manifest.json").read_text())
    weights = m["predictors"]["deepgoplus"][a]["weights"]
    pred = ProteinTermMatrix.load(run / "predictions" / f"deepgoplus__{a}__test.npz")
    truth = ds.labels_propagated[a].select_proteins(pred.proteins)

    def read(name):
        return ProteinTermMatrix.load(run / "predictions" / f"{name}__{a}__test.npz")

    sim, cnn = read("diamond_score"), read("deepgocnn")
    comb = WeightedSum(ontology=go, alpha=weights)

    def blend(network):
        return go.propagate(comb.combine([sim, network]), full=True).select_terms(pred.terms)

    stored = blend(cnn)
    np.testing.assert_array_equal(stored.proteins, pred.proteins)
    if (stored.matrix != pred.matrix).nnz:
        raise ValueError("Cannot reconstruct saved blend")
    # Where the CNN is nonzero its propagated maximum already exceeds the floor.
    # Where similarity is zero a restored score alone cannot reach 0.01.
    # Give every similarity hit the largest possible discarded CNN contribution.
    upper = sim.select_terms(cnn.terms, missing="empty").matrix.copy()
    upper.data.fill(0.01)
    lifted = ProteinTermMatrix(cnn.proteins, cnn.terms, cnn.matrix.maximum(upper))
    maximum = blend(lifted)
    out = {}
    for key in ("saved", "optimistic"):
        if key == "optimistic":
            # Raise only true pairs. Additional correct calls can only improve
            # precision and recall, including newly covered rows (precision one).
            labels = truth.select_terms(pred.terms, missing="empty")
            possible = (maximum.matrix - pred.matrix).multiply(labels.matrix.astype(bool))
            pred = ProteinTermMatrix(pred.proteins, pred.terms, pred.matrix + possible)
        scores = deepgo_eval(
            pred, truth, go, thresholds=np.arange(1, 101) / 100, propagate_pred=False, propagate_truth=False
        )
        namespace = {"mf": "molecular_function", "bp": "biological_process", "cc": "cellular_component"}[a]
        row = next(row for row in scores.iter_rows(named=True) if row["aspect"] == namespace)
        out[key] = dict(fmax=row["fmax"], threshold=row["fmax_threshold"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    ds = Dataset.load(args.dataset)
    go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
    report = {str(r): {a: bound(ds, go, r, a) for a in ("mf", "cc", "bp")} for r in args.runs}
    print(json.dumps(report, indent=2))
