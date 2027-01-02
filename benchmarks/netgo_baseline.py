"""Evaluate the NetGO Table 1 Naive component from the 2019 benchmark release."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from deepgolab.golabeler import NaiveComponent
from deepgolab.ontology import Ontology
from deepgolab.paper_profiles import profile
from deepgolab.pretrained import digest
from scipy import sparse

ARCHIVE = "6783d787429a9d5eabd4d25750008b5d2eee38edc52b62d2f8bbb7a4adb9a694"
PAPER = {
    "bp": (0.255, 0.115, "GO:0008150"),
    "mf": (0.317, 0.169, "GO:0003674"),
    "cc": (0.604, 0.610, "GO:0005575"),
}


def frequency_metrics(truth, freq, top_k=100):
    # Naive assigns the same top 100 to every protein. Retain the full recall denominator.
    cols = np.argsort(-freq, kind="stable")[:top_k]
    cols = cols[freq[cols] > 0]
    totals = truth.getnnz(axis=1)
    valid = totals > 0
    if not valid.any() or not len(cols):
        raise ValueError("Empty test labels or training frequencies")
    hits = truth[valid][:, cols].toarray().cumsum(axis=1)
    ends = np.flatnonzero(np.r_[np.diff(freq[cols]) != 0, True])
    p = hits[:, ends].mean(0) / (ends + 1)
    r = (hits[:, ends] / totals[valid, None]).mean(0)
    f = 2 * p * r / np.maximum(p + r, 1e-30)
    # Non-interpolated micro AP. Zero-score pairs are omitted.
    dr = np.diff(np.r_[0, hits[:, ends].sum(0) / totals.sum()])
    counts = (freq[cols, None] >= np.arange(1, 101) / 100).sum(0)
    grid = np.isin(ends + 1, counts)
    metrics = dict(
        fmax_grid_001=float(f[grid].max(initial=0)),
        fmax=float(f.max()),
        threshold=float(freq[cols[ends[f.argmax()]]]),
        micro_ap=float(dr @ p),
        micro_trapezoid=float(dr @ ((np.r_[1.0, p[:-1]] + p) / 2)),
        evaluated=int(valid.sum()),
    )

    metrics[f"micro_ap_at_{top_k}"] = metrics.pop("micro_ap")
    metrics[f"micro_trapezoid_at_{top_k}"] = metrics.pop("micro_trapezoid")
    return metrics


def evaluate(path,recipe=None):
    cfg = profile("netgo",recipe)
    if digest(path) != ARCHIVE:
        raise ValueError("Unexpected NetGO benchmark.zip")
    report = {}
    with ZipFile(path) as z, TemporaryDirectory() as folder:
        obo = Path(folder) / "go.obo"
        obo.write_bytes(z.read("benchmark/gene_ontology_edit.obo.2017-11-01"))
        ont = Ontology.load(obo, relations=tuple(cfg.relations))

        @lru_cache(None)
        def closure(t, root):
            resolved = ont.resolve(t)
            return (
                {p for p in ont.ancestors(resolved) if p != root and ont.namespace(p) == ont.namespace(root)}
                if resolved
                else set()
            )

        data = defaultdict(lambda: defaultdict(set))
        for split in ("train", "test", "ltr"):
            for row in z.read(f"benchmark/{split}.txt").decode().splitlines():
                protein, term, aspect, _ = row.split()
                data[split, aspect][protein].add(term)
        for a, (fm, ap, root) in PAPER.items():

            def ids(split):
                return z.read(f"benchmark/{split}_{a}.seq").decode().split()

            train = sorted(data["train", a])
            test = ids("test")
            ltr = ids("ltr")
            index = {}

            def labels(split, proteins):
                i, j = [], []
                for row, protein in enumerate(proteins):
                    terms = set().union(*(closure(t, root) for t in data[split, a][protein]))
                    for t in sorted(terms):
                        i.append(row)
                        j.append(index.setdefault(t, len(index)))
                return i, j

            tr = labels("train", train)
            te = labels("test", test)

            def matrix(coords, n):
                return sparse.csr_matrix((np.ones(len(coords[0])), coords), shape=(n, len(index)))

            comp = NaiveComponent().fit(matrix(tr, len(train)))
            report[a] = dict(
                published_fmax=fm,
                published_aupr=ap,
                training=len(train),
                ranking=len(ltr),
                test=len(test),
                test_in_train=len(set(test) & set(train)),
                test_in_ranking=len(set(test) & set(ltr)),
                **frequency_metrics(matrix(te, len(test)), comp.freq, cfg.top_k),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--recipe",type=Path)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.archive,args.recipe), indent=2, allow_nan=False))
