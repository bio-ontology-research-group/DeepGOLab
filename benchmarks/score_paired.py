"""CPU scoring for paired validation. Test labels stay in a separate directory."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from deepgolab._recipe.weights import deepgo_ic_from_counts, deepgo_information_content
from deepgolab.datasets import Dataset
from deepgolab.metrics import deepgo_eval, term_auroc
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS, Recipe
from deepgolab.types import ProteinTermMatrix, TermSpace


def prepare(ds, go, inputs, meta, out):
    a = meta["aspect"]
    zero = meta["predictor"] in ("deepgozero", "deepgozero_zero")
    split = ds.splits[("identity50_" if zero else "nohit_") + a]
    np.testing.assert_array_equal(split.ids("test"), inputs["test"])
    truth = ds.labels_propagated[a].select_proteins(inputs["test"])
    if zero:
        counts = Counter()
        for fold in ("train", "valid", "test"):
            counts.update(split.meta["propagated_counts"][fold])
        space = truth.terms
        ic, _ = deepgo_ic_from_counts(go, space, counts)
    else:
        ids = set(split.proteins)
        parts = [
            m.select_proteins(sorted(ids.intersection(m.proteins))) for m in ds.labels_propagated.values()
        ]
        space = TermSpace(go.release_id, sorted({t for m in parts for t in m.terms.terms}))
        ic, _ = deepgo_information_content(go, parts, space)
    out.mkdir(exist_ok=True, parents=True)
    truth.save(out / "truth.npz")
    np.savez(out / "weights.npz", terms=np.asarray(space.terms, str), ic=ic)


def evaluate(x, truth, go, terms, weights, targets):
    if x.shape != (len(truth.proteins), len(terms)) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid predictions")
    if not targets:
        raise ValueError("No evaluation targets")
    if all(t.metric == "zero_auc" for t in targets):
        if {t.column for t in targets} != set(terms.terms):
            raise ValueError("Unexpected zero-shot target set")
        # Direct embedding scores, without applying the 0.01 floor or propagating.
        values = term_auroc(ProteinTermMatrix(truth.proteins, terms, x), truth, terms=terms.terms.tolist())
        return comparisons(values, targets)
    keep = [terms.index()[t.column] for t in targets if t.metric == "table8_auc"]
    small = x[:, keep].copy()
    x[x < 0.01] = 0
    x[:, keep] = small
    pred = go.propagate(ProteinTermMatrix(truth.proteins, terms, x))
    m = deepgo_eval(
        pred,
        truth,
        go,
        ia=weights["ic"],
        ia_terms=weights["terms"],
        propagate_pred=False,
        propagate_truth=False,
        dense_zero=True,
    )
    values = m.row(0, named=True)
    if keep:
        values.update(term_auroc(pred, truth, terms=terms.terms[keep].tolist()))
    return comparisons(values, targets)


def comparisons(values, targets):
    return {
        t.column: dict(
            value=values[t.column],
            published=t.value,
            passed=bool(abs(values[t.column] - t.value) <= t.tolerance),
        )
        for t in targets
    }


def score(base, key):
    path = base / "data" / (key + ".npz")
    inputs = np.load(path)
    meta = json.loads(str(inputs["meta"]))
    work = base / "runs" / key
    result = json.loads((work / "result.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["digest"]:
        raise ValueError("Run did not use this dataset")
    recipe = base / "recipes" / (meta["recipe"] + ".yaml")
    if hashlib.sha256(recipe.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Recipe has changed")
    r = Recipe.load(recipe)
    public = base / "audit" / key
    go = Ontology.load(public.parent / (meta["dataset"] + ".obo"), relations=DEEPGO_RELATIONS)
    truth = ProteinTermMatrix.load(public / "truth.npz")
    weights = np.load(public / "weights.npz")
    np.testing.assert_array_equal(truth.proteins, inputs["test"])
    if meta["ontology"] != go.release_id:
        raise ValueError("Ontology release differs")
    terms = TermSpace(meta["ontology"], meta.get("held", inputs["terms"]))
    targets = [
        t
        for t in r.targets
        if t.aspect == meta["aspect"]
        and t.predictor == meta["predictor"]
        and t.metric in ("table8_auc", "deepgo_eval", "zero_auc")
    ]
    out = {}
    for rule in ("batch", "protein"):
        epoch = result["best"][rule]["epoch"]
        if epoch != min(result["history"], key=lambda h: h[rule])["epoch"]:
            raise ValueError("Inconsistent epoch")
        x = np.load(work / f"test-{epoch}.npy")
        out[rule] = dict(epoch=epoch, scores=evaluate(x, truth, go, terms, weights, targets))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--prepare", type=Path)
    args = p.parse_args()
    if args.prepare:
        import shutil

        dataset = Dataset.load(args.prepare)
        onto = Ontology.load(dataset.ontology_path, relations=DEEPGO_RELATIONS)
        for k in args.keys:
            data = np.load(args.base / "data" / (k + ".npz"))
            info = json.loads(str(data["meta"]))
            assert info["dataset"] == args.prepare.name
            prepare(dataset, onto, data, info, args.base / "audit" / k)
        shutil.copyfile(dataset.ontology_path, args.base / "audit" / (args.prepare.name + ".obo"))
    else:
        for k in args.keys:
            output = json.dumps(score(args.base, k), indent=2)
            (args.base / "audit" / (k + ".json")).write_text(output + "\n")
            print(output)
