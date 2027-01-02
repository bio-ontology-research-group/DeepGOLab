"""EXPC biological process leave-one-species-out evaluation on the sequence-only network."""

import argparse
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from deepgolab.fastsinksource import build_transition_matrix, fastsinksource_single_term
from deepgolab.paper_profiles import profile
from scipy import sparse


def ancestry(path, terms):
    graph = {}
    for block in path.read_text().split("[Term]\n")[1:]:
        rows = block.split("\n\n", 1)[0].splitlines()
        graph[rows[0].split()[1]] = [r.split()[1] for r in rows if r.startswith("is_a: ")]

    @lru_cache(None)
    def above(term):
        return set().union(*({p} | above(p) for p in graph.get(term, ())))

    index = {s: i for i, s in enumerate(terms)}
    pairs = [(i, index[p]) for i, s in enumerate(terms) for p in above(s) if p in index]
    i, j = zip(*pairs, strict=True)
    return sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(terms), len(terms)))


def remove_shared_negatives(labels, parents):
    # Youngs filter in setup_sparse_networks.py, before limiting terms and species.
    pos = sparse.csr_matrix(labels > 0, dtype=np.int32)
    leaf = pos - pos.multiply((pos @ parents) > 0)
    shared = (leaf.T @ leaf) @ pos.T
    r, c = shared.nonzero()
    labels[c, r] = np.maximum(labels[c, r], 0)


def load(root):
    mapping = dict(line.split() for line in (root / "nodes.tsv").read_text().splitlines())
    genes = sorted(mapping)
    idx = {s: i for i, s in enumerate(genes)}
    taxa = np.asarray([mapping[s] for s in genes])
    src, dst, weight = [], [], []
    with (root / "edges.tsv").open() as f:
        for line in f:
            a, b, w = line.split()
            src.append(idx[a])
            dst.append(idx[b])
            weight.append(float(w))
    graph = sparse.csr_matrix((weight, (src, dst)), shape=(len(idx), len(idx)))
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    with gzip.open(root / "labels.tsv.gz", "rt") as f:
        terms = next(f).split()
        arrays = []
        rows = []
        for line in f:
            name, values = line.split("\t", 1)
            if "1" not in values:
                continue
            arrays.append(np.fromstring(values, sep="\t", dtype=np.int8))
            rows.append(idx.get(name, -1))
    arrays = np.stack(arrays)
    if arrays.shape[1] != len(terms) or not np.isin(arrays, [-1, 0, 1]).all():
        raise ValueError("Invalid label matrix")
    parents = ancestry(root / "ontology.obo", terms)
    remove_shared_negatives(arrays, parents)
    labels = np.zeros((len(genes), len(terms)), np.int8)
    rows = np.asarray(rows)
    labels[rows[rows >= 0]] = arrays[rows >= 0]
    return graph, taxa, labels, parents


def evaluate(root, recipe=None):
    cfg = profile("fastsinksource", recipe)
    graph, taxa, labels, parents = load(root)
    trans = build_transition_matrix(graph, lambda_sink=cfg.lambda_sink)
    pairs = []
    values = []
    tied = []
    count = (labels > 0).sum(0)
    neg = (labels < 0).sum(0)
    for taxon in np.unique(taxa):
        test = taxa == taxon
        n = (labels[test] > 0).sum(0)
        m = (labels[test] < 0).sum(0)
        keep = (n >= cfg.min_positives) & (count - n >= cfg.min_positives) & (m > 0) & (neg > m)
        ancestor = np.asarray(parents[keep].sum(0)).ravel() > 0
        for term in np.flatnonzero(keep & ~ancestor):
            y = labels[:, term]
            prediction = fastsinksource_single_term(
                graph,
                np.flatnonzero((y > 0) & ~test),
                np.flatnonzero((y < 0) & ~test),
                alpha=cfg.alpha,
                lambda_sink=cfg.lambda_sink,
                max_iters=cfg.max_iters,
                tol=cfg.tol,
                solver=cfg.solver,
                transition=trans,
            )
            known = test & (y != 0)
            s = prediction.scores[known]
            order = np.argsort(s)[::-1]
            truth = y[known][order] > 0
            f = 2 * np.cumsum(truth) / (truth.sum() + np.arange(1, len(truth) + 1))
            values.append(float(f.max()))
            tied.append(float(f[np.r_[np.diff(s[order]) != 0, True]].max()))
            pairs.append(term)
    return dict(
        network="SSN-T + SSN-C",
        mapped_proteins=len(taxa),
        nonisolated=int(np.count_nonzero(graph.getnnz(axis=1))),
        edges=graph.nnz // 2,
        species=len(np.unique(taxa)),
        terms=len(set(pairs)),
        pairs=len(pairs),
        paper_terms=242,
        paper_pairs=355,
        median_fmax=float(np.median(values)),
        median_grouped_ties=float(np.median(tied)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.recipe), indent=2, allow_nan=False))
