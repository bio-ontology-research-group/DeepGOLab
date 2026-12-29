"""Compare against the pinned PFresGO graph and threshold code on every prediction."""

import argparse
import ast
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import obonet
from check import pinned
from deepgolab.pfresgo import ASPECTS, annotations, checked, test_ids


def compare(repo, out, output):
    folder = repo / "Datasets"
    graph = obonet.read_obo(checked(folder / "go-basic.obo"))
    # Cache only a deterministic graph query. The evaluation graph is immutable.
    ns = dict(go_graph=graph, nx=SimpleNamespace(descendants=lru_cache(None)(nx.descendants)), np=np)
    tree = ast.parse(
        pinned(repo, "pfresgo", "evaluation.py").decode().replace("astype(np.int)", "astype(int)")
    )
    body = [node for node in tree.body if getattr(node, "name", None) in {"Method", "propagate_go_preds"}]
    exec(compile(ast.Module(body=body, type_ignores=[]), "pinned:evaluation.py", "exec"), ns)
    ids = test_ids(folder)
    results = {}
    for aspect in ASPECTS:
        dest = out / aspect
        data = np.load(dest / "predictions.npz")
        terms, truth = annotations(folder, aspect, ids)
        if terms != data["terms"].tolist() or ids != data["ids"].tolist():
            raise ValueError("Test order mismatch")
        method = ns["Method"].__new__(ns["Method"])
        method.goterms = terms
        method.ont = aspect
        method.Y_pred = data["scores"]
        method.Y_true = np.array([[t in truth[key] for t in terms] for key in ids])
        method._propagate_preds()
        values, _, _, grid = method._protein_centric_fmax()
        reference = float(max(values))
        result = json.loads((dest / "scores.json").read_text())
        result.update(original=reference, threshold=float(grid[np.argmax(values)]))
        print(aspect, result, flush=True)
        if abs(result["fmax"] - reference) > 1e-7:
            raise ValueError("Scorer disagreement")
        results[aspect] = result
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "out", "output"):
        p.add_argument(key, type=Path)
    compare(**vars(p.parse_args()))
