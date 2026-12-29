"""Check the released DeepGO-SE annotation evaluator on cached InterPro predictions and IC weights."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
from deepgolab._recipe.weights import deepgo_information_content
from deepgolab.datasets import Dataset
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix, TermSpace


def compare(ds, run, aspect):
    from deepgo.metrics import evaluate_annotations
    from deepgo.utils import FUNC_DICT
    from deepgo.utils import Ontology as Reference

    go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
    ref = Reference(str(ds.ontology_path), with_rels=True)
    split = ds.splits["nohit_" + aspect]
    ids = set(split.proteins)
    parts = [m.select_proteins(sorted(ids.intersection(m.proteins))) for m in ds.labels_propagated.values()]
    space = TermSpace(go.release_id, sorted({t for m in parts for t in m.terms.terms}))
    ic, _ = deepgo_information_content(go, parts, space)
    ref.ic = dict(zip(space.terms, ic))
    ref.ic_norm = max(ic)
    p = ProteinTermMatrix.load(run / "predictions" / f"mlp_interpro__{aspect}__test.npz")
    t = ds.labels_propagated[aspect].select_proteins(p.proteins)
    truth = [set(t.terms.terms[row.indices]) - {FUNC_DICT[aspect]} for row in t.matrix]
    output = set(p.terms.terms) - {FUNC_DICT[aspect]}
    # At zero every protein has the same predictions. Compute this point once algebraically.
    valid = [y for y in truth if y]
    pr = [np.mean([len(y & output) / len(output) for y in valid])]
    rc = [np.mean([len(y & output) / len(y) for y in valid])]
    ru = np.mean([sum(ref.get_ic(v) for v in y - output) for y in valid])
    mi = sum(map(ref.get_ic, output)) - np.mean([sum(ref.get_ic(v) for v in y & output) for y in valid])
    distances = [np.hypot(ru, mi)]
    rows = list(p.matrix)
    for k in range(1, 101):
        preds = [set(p.terms.terms[row.indices[row.data >= k / 100]]) - {FUNC_DICT[aspect]} for row in rows]
        _, precision, recall, dist, *_ = evaluate_annotations(ref, truth, preds)
        pr.append(precision)
        rc.append(recall)
        distances.append(dist)
    order = np.argsort(rc)
    p, r = np.array(pr)[order], np.array(rc)[order]
    fmax = max(2 * x * y / (x + y) for x, y in zip(pr, rc) if x + y)
    got = dict(fmax=fmax, smin=min(distances), aupr=float(np.sum((p[1:] + p[:-1]) * np.diff(r) / 2)))
    metrics = pl.read_parquet(run / "metrics.parquet").to_dicts()
    ours = {
        m["column"]: m["value"]
        for m in metrics
        if m["predictor"] == "mlp_interpro" and m["metric"] == "deepgo_eval" and m["aspect"] == aspect
    }
    return {k: dict(upstream=v, library=ours[k]) for k, v in got.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    commit = "58bb521c4199119f5410c55e6bd643077b85cfad"
    subprocess.run(
        ["git", "-C", str(args.repo), "diff", "--exit-code", "--quiet", commit, "--", "deepgo"], check=True
    )
    sys.path.insert(0, str(args.repo.resolve()))
    ds = Dataset.load(args.dataset)
    print(json.dumps({a: compare(ds, args.run, a) for a in ("mf", "bp", "cc")}, indent=2))
