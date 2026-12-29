"""Compare freshly rebuilt standard benchmarks with an independent DeepGO Lab cache."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from deepgolab._recipe.cache import content_key
from deepgolab.datasets import Dataset
from deepgolab.features.store import EmbeddingView
from deepgolab.hits import HitTable
from deepgolab.pretrained import digest
from deepgolab.recipe import Recipe
from deepgolab.run import LIBRARY_VERSION, Cache, _snapshot_path


def compare(left, right):
    errors = []

    def check(k, ok):
        if not ok:
            errors.append(k)

    def csr(a, b):
        return a.shape == b.shape and (a != b).nnz == 0

    check("ids", np.array_equal(left.proteins.ids, right.proteins.ids))
    check(
        "ontology",
        (digest(left.ontology_path) if left.ontology_path else None)
        == (digest(right.ontology_path) if right.ontology_path else None),
    )
    check("vocabulary", left.term_space == right.term_space)
    check("splits", left.splits.keys() == right.splits.keys())
    for k in left.splits.keys() & right.splits.keys():
        a, b = left.splits[k], right.splits[k]
        check(k, np.array_equal(a.proteins, b.proteins) and np.array_equal(a.fold, b.fold))
    for field in ("labels", "labels_propagated"):
        x, y = getattr(left, field), getattr(right, field)
        check(field, x.keys() == y.keys())
        for k in x.keys() & y.keys():
            a, b = x[k], y[k]
            check(
                f"{field}/{k}",
                a.terms == b.terms and np.array_equal(a.proteins, b.proteins) and csr(a.matrix, b.matrix),
            )
    x, y = left.proteins.views, right.proteins.views
    check("views", x.keys() == y.keys())
    for k in x.keys() & y.keys():
        a, b = x[k], y[k]
        if type(a) is not type(b):
            errors.append(k)
        elif isinstance(a, dict):
            check(k, a == b)
        elif isinstance(a, HitTable):
            check(k, a.table.equals(b.table))
        elif isinstance(a, EmbeddingView):
            check(k, a.id_to_key == b.id_to_key and a.store.encoder == b.store.encoder)
        else:
            check(
                k,
                np.array_equal(a.vocab, b.vocab) and np.array_equal(a.ids, b.ids) and csr(a.matrix, b.matrix),
            )
    return sorted(errors)


def audit(original, rebuilt):
    variants = {}
    for path in sorted(Path("recipes").rglob("*.yaml")):
        if path.parts[1] in {"methods", "tale", "pugo", "benchmarks"}:
            continue
        r = Recipe.load(path)
        payload = dict(
            v=1,
            dataset=r.dataset.name,
            params=r.dataset.params,
            lockfile_sha256=digest(_snapshot_path(r)),
            library=LIBRARY_VERSION,
        )
        key = content_key(payload)
        if key not in variants:
            old = Cache(original)._dir("dataset", key)
            new = Cache(rebuilt)._dir("dataset", key)
            if not (new / ".done").is_file():
                raise FileNotFoundError(new)
            reference = key
            if not (old / ".done").exists() and r.dataset.name == "deepfri_go" and not r.dataset.params:
                # Same release and search, different number of worker threads.
                reference = content_key({**payload, "params": {"diamond_threads": 8}})
                old = Cache(original)._dir("dataset", reference)
            a = Dataset.load(new)
            result = dict(
                name=a.name,
                proteins=len(a.proteins.ids),
                ontology=a.ontology_release(),
                splits=len(a.splits),
                reference=reference,
                compared=(old / ".done").exists(),
                differences=compare(a, Dataset.load(old)) if (old / ".done").exists() else None,
                recipes=[],
            )
            variants[key] = result
            del a
            gc.collect()
        variants[key]["recipes"].append(str(path))
    return variants


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("rebuilt", type=Path)
    args = p.parse_args()
    results = audit(args.original, args.rebuilt)
    print(json.dumps(results, indent=2))
    if not results or any(not r["compared"] or r["differences"] for r in results.values()):
        raise SystemExit(1)
