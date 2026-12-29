"""Replay the historical and repaired DeepGO-SE InterPro loader on identical test rows."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepgolab.datasets import Dataset

HISTORICAL = "c5401de8b45a94ced5c267898dd56171c0bb3e1bb0fe8dc7a997d5c56db98ac4"
REPAIRED = "345bd0e0cb6edfabf921b4b9b1e9ada28751ae9cdc1e6f2dd492b31816e8b0d6"


def loader(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected DeepGO-SE source")
    (fn,) = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == "get_data"]
    ns = {"th": torch}
    exec(compile(ast.Module([fn], type_ignores=[]), str(path), "exec"), ns)
    return ns["get_data"]


def check(dataset, historical, repaired):
    old = loader(historical, HISTORICAL)
    new = loader(repaired, REPAIRED)
    ds = Dataset.load(dataset)
    view = ds.proteins.views["domains"]
    vocab = {k: i for i, k in enumerate(view.vocab)}
    report = {}
    for aspect in ("mf", "bp", "cc"):
        ids = ds.splits["nohit_" + aspect].ids("test")
        matrix = view.get(ids)
        before = after = 0
        for start in range(0, len(ids), 256):
            rows = matrix[start : start + 256]
            frame = pd.DataFrame(
                dict(
                    interpros=[view.vocab[r.indices] for r in rows],
                    prop_annotations=[[] for _ in range(rows.shape[0])],
                )
            )
            args = (frame, vocab, {}, len(vocab), "interpros")
            x, _ = old(*args)
            y, _ = new(*args)
            before += int(x.any(dim=1).sum())
            after += int(y.any(dim=1).sum())
            np.testing.assert_array_equal(y.numpy(), rows.toarray())
        report[aspect] = dict(
            proteins=len(ids),
            historical_nonempty=before,
            repaired_nonempty=after,
            library_nonempty=int(np.count_nonzero(matrix.getnnz(1))),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "historical", "repaired"):
        parser.add_argument(name, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
