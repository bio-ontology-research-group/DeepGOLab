"""Score deepFRI2 sequence predictions independently with deepgolab and CAFA-evaluator."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from cafaeval.evaluation import cafa_eval
from fri2_sequence import BRANCHES, HERE
from deepgolab.datasets._convert import sets_to_matrix
from deepgolab.ontology import Ontology
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinTermMatrix, TermSpace


def score(root, repo, *, predictions=None, aspect=None, retrained=False, stage="sequence"):
    obo = repo / "params/go_20250722.obo"
    audit = json.loads((HERE / "fri-coverage.json").read_text())
    if hashlib.sha256(obo.read_bytes()).hexdigest() != audit["obo_sha256"]:
        raise ValueError("Unexpected ontology")
    go = Ontology.load(obo)
    spec = ScoreRecipe.load(HERE.parent / "recipes/benchmarks/scores.yaml", "deepfri2")
    weights = spec.model_copy(update={"metrics": ["cafa.wfmax"], "requires_ia": True})
    ia = {k: float(v) for k, v in (line.split() for line in (root / "ia.tsv").read_text().splitlines())}
    targets = json.loads((HERE / "deepfri-targets.json").read_text())
    report = {"cafaeval": version("cafaeval"), "branches": {}}
    if stage not in ("sequence", "structure", "fusion") or (not retrained and stage != "sequence"):
        raise ValueError("Incorrect stage for this replay")
    if retrained and not aspect:
        raise ValueError("Retrained predictions must identify one branch")
    report["source"] = "retrained" if retrained else "released"
    with np.load(predictions or root / "predictions.npz") as data:
        ids = data["ids"].tolist()
        expected = set(json.loads((root / "stage/inputs.json").read_text()))
        if len(ids) != len(set(ids)) or (not retrained and set(ids) != expected):
            raise ValueError("Unexpected prediction IDs")
        for a in [aspect] if aspect else BRANCHES:
            gt = root / f"{a}.tsv"
            annotations = defaultdict(set)
            for line in gt.read_text().splitlines():
                key, label = line.split("\t")
                annotations[key].add(label)
            rows = [i for i, k in enumerate(ids) if k in annotations]
            proteins = [ids[i] for i in rows]
            if (
                len(rows) != len(annotations)
                or len(rows) != audit["branches"][a]["denominators"]["test_scored"]
            ):
                raise ValueError("Wrong test denominator")
            terms = json.loads((root / "stage/params" / a / "terms.json").read_text())
            actual = sorted(set.union(*annotations.values()))
            if retrained:
                if set(ids) != set(annotations) or not set(ids) <= expected:
                    raise ValueError("Unexpected retrained test IDs")
                if json.loads(str(data["recipe"]))["stage"] != stage:
                    raise ValueError("Wrong model stage")
                if str(data["aspect"]) != a or data["terms"].tolist() != terms:
                    raise ValueError("Wrong branch or term order")
                scores = data["scores"]
            else:
                scores = data[a][rows]
            pred = ProteinTermMatrix(proteins, TermSpace(go.release_id, terms), scores)
            truth = ProteinTermMatrix(
                proteins,
                TermSpace(go.release_id, actual),
                sets_to_matrix(proteins, annotations, actual),
                kind="labels",
            )

            def fmax(p, t):
                (f,) = spec.score(p, t, go)["cafa.fmax"].values()
                return f

            result = {
                "proteins": len(rows),
                "published": targets[a]["test_fmax"][f"deepFRI2 ({stage})"],
                "library": fmax(pred, truth),
            }
            (weighted,) = weights.score(pred, truth, go, ia=np.array(list(ia.values())), ia_terms=list(ia))[
                "cafa.wfmax"
            ].values()
            result["weighted"] = {
                "published": targets[a]["test_weighted_fmax"][f"deepFRI2 ({stage})"],
                "library": weighted,
            }
            result["within_tolerance"] = abs(result["published"] - result["library"]) <= 0.005
            result["weighted"]["within_tolerance"] = abs(weighted - result["weighted"]["published"]) <= 0.005
            print(a, result, flush=True)
            overlap = set(json.loads((root / f"{a}-overlap.json").read_text()))
            other = [k for k in proteins if k not in overlap]
            result["without_train_duplicates"] = {
                "proteins": len(other),
                "library": fmax(pred.select_proteins(other), truth.select_proteins(other)),
            }
            with tempfile.TemporaryDirectory(dir=root) as folder:
                with (Path(folder) / "preds.csv").open("w") as out:
                    for key, row in zip(proteins, scores):
                        # Max propagation and thresholds >= 0.01 make smaller values irrelevant.
                        for j in np.flatnonzero(row >= 0.01):
                            out.write(f"{key}\t{terms[j]}\t{float(row[j])}\n")
                _, best = cafa_eval(str(obo), folder, str(gt), n_cpu=2)
            (record,) = best["f"].reset_index().to_dict("records")
            result.update(reference=record["f"], threshold=record["tau"], coverage=record["cov"])
            report["branches"][a] = result
            print(a, result, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aspect", choices=BRANCHES)
    parser.add_argument("--stage", default="sequence")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            score(
                args.root,
                args.repo,
                predictions=args.predictions,
                aspect=args.aspect,
                stage=args.stage,
                retrained=args.retrained,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
