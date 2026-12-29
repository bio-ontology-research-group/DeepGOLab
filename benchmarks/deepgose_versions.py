"""Compare named baselines across the preprint and journal with one fixed evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
from deepgolab.metrics import deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix, TermSpace

REPORTS = Path(__file__).resolve().parents[1] / "reports"
JOURNAL = "https://www.nature.com/articles/s42256-024-00795-w/tables/"
# Table number, MLP and MLP (ESM2) in journal column order. No class AUC
# because the stored ESM2 matrices do not preserve all low probabilities.
ROWS = {
    "mf": (1, (0.321, 14.606, 0.195), (0.517, 12.197, 0.508)),
    "bp": (2, (0.295, 43.914, 0.210), (0.423, 39.721, 0.388)),
    "cc": (3, (0.620, 11.879, 0.552), (0.717, 9.489, 0.708)),
}
TOL = {"fmax": 0.005, "smin": 0.05, "aupr": 0.005}


def compare(values, targets):
    return {
        k: dict(observed=values[k], target=v, passed=bool(abs(values[k] - v) <= TOL[k]))
        for k, v in zip(TOL, targets, strict=True)
    }


def audit(base, run):
    result = {}
    for a, (table, interpro, esm) in ROWS.items():
        branch = "se-" + a
        old = json.loads((REPORTS / (branch + ".json")).read_text())["batch"]["scores"]
        values = {m: old[m]["value"] for m in TOL}
        inp = np.load(base / "data" / (branch + ".npz"))
        info = json.loads(str(inp["meta"]))
        go = Ontology.load(base / "audit" / (info["dataset"] + ".obo"), relations=DEEPGO_RELATIONS)
        truth = ProteinTermMatrix.load(base / "audit" / branch / "truth.npz")
        weights = np.load(base / "audit" / branch / "weights.npz")
        pred = ProteinTermMatrix.load(run / "predictions" / f"mlp_esm2__{a}__test.npz")
        np.testing.assert_array_equal(pred.proteins, inp["test"])
        np.testing.assert_array_equal(truth.proteins, inp["test"])
        if set(pred.terms.terms) != set(inp["terms"]) or go.release_id != info["ontology"]:
            raise ValueError("Incompatible term space")
        # Saved predictor matrices precede the recipe's propagation step.
        scores = deepgo_eval(
            go.propagate(pred),
            truth,
            go,
            ia=weights["ic"],
            ia_terms=weights["terms"],
            propagate_pred=False,
            propagate_truth=False,
            dense_zero=True,
        ).row(0, named=True)
        # Counterfactual: give every test protein the same all-zero feature vector.
        # A deterministic evaluation-mode network gives the same output on all
        # such rows. Use the first missing-input row, selected without its labels.
        blank = np.flatnonzero(np.bincount(inp["test_x_r"], minlength=len(pred.proteins)) == 0)
        run_dir = base / "runs" / branch
        selected = json.loads((run_dir / "result.json").read_text())["best"]["batch"]["epoch"]
        raw = np.load(run_dir / f"test-{selected}.npy", mmap_mode="r")
        if len(blank) == 0:
            raise ValueError("No missing-input control")
        template = raw[blank[0]].copy()
        if not all(np.allclose(raw[i], template, rtol=0, atol=1e-5) for i in blank):
            raise ValueError("Unequal predictions for blank rows")
        template[template < 0.01] = 0
        import scipy.sparse as sp

        flat = ProteinTermMatrix(
            pred.proteins,
            TermSpace(go.release_id, inp["terms"]),
            sp.kron(np.ones((len(pred.proteins), 1)), sp.csr_matrix(template), format="csr"),
        )
        null = deepgo_eval(
            go.propagate(flat),
            truth,
            go,
            ia=weights["ic"],
            ia_terms=weights["terms"],
            propagate_pred=False,
            propagate_truth=False,
            dense_zero=True,
        ).row(0, named=True)
        result[a] = dict(
            no_domain_rows=len(blank),
            no_input_control=compare(null, interpro),
            journal=JOURNAL + str(table),
            proteins=len(pred.proteins),
            preprint_interpro=compare(values, [old[m]["published"] for m in TOL]),
            journal_interpro=compare(values, interpro),
            journal_esm2=compare(scores, esm),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("run", type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2, allow_nan=False))
