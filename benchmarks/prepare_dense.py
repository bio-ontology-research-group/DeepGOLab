"""Export CPU-prepared recipe inputs for the paired validation experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from deepgolab.axioms import read_axioms
from deepgolab.datasets import Dataset
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import TermSpace

METHODS = {
    "held": ("deepgozero_swissprot_zeroshot", "deepgozero_zero"),
    "se": ("deepgose_baselines", "mlp_interpro"),
    "zero": ("deepgozero_swissprot", "deepgozero"),
}


def pack(data, key, matrix):
    x = matrix.tocoo()
    data[key + "_r"] = x.row
    data[key + "_c"] = x.col
    data[key + "_v"] = x.data.astype("f4")
    data[key + "_shape"] = x.shape


def prepare(directory, method, out, aspects):
    recipe, predictor = METHODS[method]
    raw = (Path(__file__).resolve().parents[1] / "recipes" / (recipe + ".yaml")).read_bytes()
    cfg = yaml.safe_load(raw)
    params = next(p["params"] for p in cfg["predictors"] if p["id"] == predictor)
    ds = Dataset.load(directory)
    if ds.name != (cfg["dataset"] if isinstance(cfg["dataset"], str) else cfg["dataset"]["name"]):
        raise ValueError(ds.name)
    go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
    for a in aspects:
        split = ds.splits[cfg["split"]["name"].format(aspect=a)]
        ts = ds.term_space[a]
        terms = TermSpace(ts.ontology, [t for t in ts.terms if go.resolve(t) == t])
        held = [t for t in params.get("hold_out", []) if t in terms.index()]
        if method == "held":
            expected = [t["column"] for t in cfg["targets"] if t["aspect"] == a]
            if not held or set(held) != set(expected):
                raise ValueError("Unexpected held-out labels")
            terms = TermSpace(ts.ontology, [t for t in terms.terms if t not in held])
        arrays = {"terms": np.asarray(terms.terms, dtype=str)}
        meta = dict(
            ontology=ts.ontology,
            recipe=recipe,
            sha256=hashlib.sha256(raw).hexdigest(),
            params=params,
            aspect=a,
            predictor=predictor,
            dataset=directory.name,
        )
        for fold in ("train", "valid", "test"):
            ids = split.proteins[split.fold == fold]
            arrays[fold] = np.asarray(ids, dtype=str)
            x = ds.proteins.views["domains"].get(ids.tolist())
            pack(arrays, fold + "_x", x)
            if fold != "test":
                y = ds.labels_propagated[a].select_proteins(ids).select_terms(terms).matrix
                pack(arrays, fold + "_y", y)
            print(method, a, fold, x.shape, len(terms), flush=True)
        if method in ("zero", "held"):
            sc = params["scorer"]
            ax = read_axioms(sc["axioms"], terms, ontology=go, sha256=sc["axioms_sha256"])
            if held:
                if not set(held) <= set(ax.classes):
                    raise ValueError("Unrepresented held-out classes")
                meta["held"] = held
            for key in ("nf1", "nf2", "nf3", "nf4"):
                arrays[key] = getattr(ax, key)
            meta["axioms"] = dict(classes=ax.classes, relations=ax.relations, n_terms=ax.n_terms)
        np.savez(out / f"{method}-{a}.npz", meta=json.dumps(meta), **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("method", choices=METHODS)
    p.add_argument("out", type=Path)
    p.add_argument("aspects", nargs="+", choices=("mf", "bp", "cc"))
    args = p.parse_args()
    prepare(args.dataset, args.method, args.out, args.aspects)
