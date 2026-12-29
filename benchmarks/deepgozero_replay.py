"""Score the archived DeepGOZero and InterPro baseline predictions with the paper's term spaces."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from deepgolab._recipe.weights import deepgo_ic_from_counts
from deepgolab.datasets import Dataset
from deepgolab.datasets._convert import frame_columns
from deepgolab.metrics import deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS, Recipe
from deepgolab.types import ProteinTermMatrix, TermSpace


def replay(dataset, root):
    ds = Dataset.load(dataset)
    go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
    report = {}
    for aspect in ("mf", "bp", "cc"):
        split = ds.splits["identity50_" + aspect]
        counts = Counter()
        for fold in ("train", "valid", "test"):
            counts.update(split.meta["propagated_counts"][fold])
        ts = ds.term_space[aspect]
        names = ts.terms
        primary = np.array([go.resolve(t) == t for t in names])
        space = TermSpace(ts.ontology, names[primary])
        ids = split.proteins[split.fold == "test"]
        truth = ds.labels_propagated[aspect].select_proteins(ids)
        ia, _ = deepgo_ic_from_counts(go, truth.terms, counts)
        result = {}
        for model in ("deepgozero", "mlp"):
            f = root / aspect / f"predictions_{model}.pkl"
            data = frame_columns(f, columns=["proteins", "preds"])
            np.testing.assert_array_equal(data["proteins"], ids)
            x = np.stack(data["preds"])[:, primary]
            del data
            # Every score below the first nonzero grid point contributes at zero only.
            x[x < 0.01] = 0
            pred = ProteinTermMatrix(ids, space, sp.csr_matrix(x))
            del x
            m = deepgo_eval(
                pred, truth, go, ia=ia, ia_terms=truth.terms, propagate_truth=False, dense_zero=True
            )
            row = m.row(0, named=True)
            recipe = "deepgozero_swissprot" + ("_baselines" if model == "mlp" else "")
            r = Recipe.load(Path(__file__).resolve().parents[1] / "recipes" / (recipe + ".yaml"))
            result[model] = {
                t.column: dict(reference=t.value, obtained=row[t.column])
                for t in r.targets
                if t.aspect == aspect and t.predictor == model and t.metric == "deepgo_eval"
            }
        report[aspect] = result
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(replay(args.dataset, args.root), indent=2))
