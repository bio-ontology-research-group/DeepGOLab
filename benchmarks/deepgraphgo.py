"""Check the DeepGraphGO graph and score a train-only neighbour control on every test row."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from deepgolab.datasets._convert import sets_to_matrix
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinTermMatrix, TermSpace
from score_matrix import RECIPES

ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}


def identifiers(path, key):
    ids = (path / (key + "_pid_list.txt")).read_text().splitlines()
    with (path / (key + ".fasta")).open() as f:
        fasta = [s[1:].split()[0] for s in f if s.startswith(">")]
    if ids != fasta or len(set(ids)) != len(ids):
        raise ValueError("Protein order or duplicates: " + key)
    return ids


def annotations(path, key):
    labels = defaultdict(set)
    with (path / (key + "_go.txt")).open() as f:
        for line in f:
            p, term, *_ = line.split()
            if term not in ROOTS:
                labels[p].add(term)
    return labels


def best_hits(path, index):
    hits = {}
    with path.open() as f:
        for line in f:
            query, target, score = line.split()
            if target not in index:
                raise ValueError(target)
            if query != target and (query not in hits or float(score) > hits[query][0]):
                hits[query] = (float(score), target)
    return {q: t for q, (_, t) in hits.items()}


def check(root, hits=None):
    ids = identifiers(root, "ppi")
    index = {p: i for i, p in enumerate(ids)}
    graph = sp.load_npz(root / "ppi_mat.npz").tocsr()
    features = sp.load_npz(root / "ppi_interpro.npz")
    if graph.shape != (len(ids), len(ids)) or features.shape[0] != len(ids):
        raise ValueError("Graph or feature index differs")
    fallback = best_hits(hits, index) if hits else {}
    report = dict(proteins=len(ids), edges=graph.nnz, domains=features.shape[1], similarity=hits is not None)
    recipe = ScoreRecipe.load(RECIPES, "deepgraphgo")
    for a in ("mf", "cc", "bp"):
        info = {}
        seen = set()
        for fold in ("train", "valid", "test"):
            key = a + "_" + fold
            proteins = identifiers(root, key)
            if seen.intersection(proteins):
                raise ValueError("Overlapping splits in " + a)
            seen.update(proteins)
            direct = sum(p in index for p in proteins)
            matched = sum(p not in index and p in fallback for p in proteins) if fold != "train" else 0
            info[fold] = dict(
                total=len(proteins),
                direct=direct,
                by_similarity=matched,
                outside=len(proteins) - direct - matched,
            )
        train, test = annotations(root, a + "_train"), annotations(root, a + "_test")
        if set(proteins) != set(test):
            raise ValueError("Test label rows differ")
        space = TermSpace("deepgraphgo-" + a, sorted(set().union(*train.values(), *test.values())))
        truth = ProteinTermMatrix(proteins, space, sets_to_matrix(proteins, test, space.terms), kind="labels")
        # A deliberately simple control using only train annotations on adjacent graph nodes.
        y = sets_to_matrix(ids, train, space.terms)
        endpoints = [index.get(p, index.get(fallback.get(p), -1)) for p in proteins]
        rows = graph[np.maximum(endpoints, 0)].astype(np.float32)
        den = np.asarray(rows @ (np.diff(y.indptr) > 0).astype("f4")).ravel()
        scale = np.divide(1, den, out=np.zeros_like(den), where=(den > 0) & (np.array(endpoints) >= 0))
        values = (rows @ y).multiply(scale[:, None]).tocsr()
        np.clip(values.data, 0, 1, out=values.data)
        pred = ProteinTermMatrix(proteins, space, values)
        info["neighbour_control"] = recipe.score(pred, truth)["deepgraphgo.fmax"]["all"]
        info["scored_rows"] = int(np.count_nonzero(np.diff(pred.matrix.indptr)))
        report[a] = info
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--hits", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.root, args.hits), indent=2))
