"""Check four network computations on a subgraph from a prepared DeepGraphGO split."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from deepgolab import deepnf, fastsinksource, genemania, mashup


def sample(directory):
    with np.load(directory / "split.npz") as split:
        mapped = split["train_nodes"]
        nodes, rows = np.unique(mapped, return_index=True)
        rows, nodes = rows[nodes >= 0], nodes[nodes >= 0]
        terms = split["terms"]
    if len(nodes) < 512:
        raise ValueError("At least 512 mapped nodes required")
    graph = sp.load_npz(directory / "graph.npz")[nodes, :][:, nodes]
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph = graph.maximum(graph.T)
    top = np.argsort(-np.diff(graph.indptr), kind="stable")[:512]
    weights = graph[top, :][:, top].toarray().astype(float)
    labels = sp.load_npz(directory / "train.npz")[rows[top]]
    counts = np.asarray(labels.sum(axis=0)).ravel()
    # Pick one roughly balanced label to exercise both boundary conditions.
    col = int(np.argmin(np.abs(counts - len(top) / 2)))
    return weights, str(terms[col]), labels[:, col].toarray().ravel().astype(bool)


def check(directory):
    w, term, labels = sample(directory)
    n = len(w)
    eye = np.eye(n)
    a = w.copy()
    isolated = a.sum(axis=0) == 0
    a[isolated, isolated] = 1
    transition = a / a.sum(axis=0)
    # Mashup solves a column-oriented fixed point. deepNF sums the first three row walks.
    q = mashup.rwr(w)
    step = 0.98 * transition.T + 0.02 * eye
    # Restart injects I at every step, rather than walking with self loops.
    second = 0.98 * step @ transition.T + 0.02 * eye
    reference = step + second + (0.98 * second @ transition.T + 0.02 * eye)
    walk = deepnf.rwr(w)
    m = reference.copy()
    np.fill_diagonal(m, 0)
    empty = m.sum(axis=0) == 0
    m[empty, empty] = 1
    m /= m.sum(axis=0)[:, None]
    with np.errstate(divide="ignore"):
        ppmi = np.maximum(0, np.log(m * m.sum() / np.outer(m.sum(1), m.sum(0))))

    known = np.arange(n) % 2 == 0
    pos, neg = np.where(known & labels)[0], np.where(known & ~labels)[0]
    graph = sp.csr_matrix(w)
    y = np.full(n, 2 * labels[known].mean() - 1)
    y[pos], y[neg] = 1, -1
    target = np.linalg.solve(eye + np.diag(w.sum(1)) - w, y)
    field, _, ok = genemania.propagate_labels(graph, pos, neg)
    # Test positive-only FastSinkSource with the recipe's sink weight and restart.
    result = fastsinksource.fastsinksource_single_term(graph, pos)
    unknown = np.setdiff1d(np.arange(n), pos)
    kernel = 0.95 * w / (w.sum(axis=1)[:, None] + 1.0)
    target_ss = np.ones(n)
    target_ss[unknown] = np.linalg.solve(
        (eye - kernel)[np.ix_(unknown, unknown)], kernel[np.ix_(unknown, pos)].sum(1)
    )
    if not ok or not result.converged or np.any(target_ss > result.upper_bounds + 1e-12):
        raise ValueError("Unconverged propagation or invalid upper bound")
    errors = dict(
        mashup_residual=np.abs(q - 0.5 * transition @ q - 0.5 * eye).max(),
        deepnf_walk=np.abs(walk - reference).max(),
        deepnf_ppmi=np.abs(deepnf.ppmi_matrix(walk) - ppmi).max(),
        genemania=np.abs(field - target).max(),
        fastsinksource=np.abs(result.scores - target_ss).max(),
    )
    if not all(error <= 1e-6 for error in errors.values()):
        raise ValueError(f"Network discrepancy: {errors}")
    return dict(
        proteins=n,
        edges=int(np.count_nonzero(w) // 2),
        term=term,
        positive=len(pos),
        negative=len(neg),
        maximum_absolute_error=errors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), indent=2, allow_nan=False))
