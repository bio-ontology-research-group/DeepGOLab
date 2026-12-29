"""Run reference checks from local upstream checkouts. No training or downloads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml
from deepgolab.registry import build
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace

HERE = Path(__file__).resolve().parent
PROTOCOLS = HERE.parent / "recipes/benchmarks/scores.yaml"
QUEUE = yaml.safe_load((HERE / "next.yaml").read_text())


def pinned(root, key, path):
    """Read committed bytes without trusting a dirty working tree."""
    return subprocess.check_output(
        ["git", "-C", str(root), "show", QUEUE[key]["commit"] + ":" + path],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )


class LabelsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Expected integer lists only")


def labels(raw, fold, terms, count):
    rows = LabelsOnly(io.BytesIO(raw)).load()
    if len(rows) != count:
        raise ValueError(f"{fold} has {len(rows)} rows, expected {count}")
    indices = np.array([i for row in rows for i in row], dtype=np.int32)
    if np.any(indices < 0) or np.any(indices >= len(terms)):
        raise ValueError("TALE label index out of bounds")
    offsets = np.cumsum([0] + [len(row) for row in rows])
    csr = sp.csr_matrix((np.ones(len(indices), np.float32), indices, offsets), shape=(count, len(terms)))
    csr.sum_duplicates()
    csr.data.fill(1)
    return ProteinTermMatrix([f"{fold}-{i}" for i in range(count)], terms, csr, kind="labels")


def tale(root):
    spec = QUEUE["tale"]
    results = {}
    for aspect, (n_train, n_test, width) in spec["counts"].items():
        terms = TermSpace(f"tale-ours-{aspect}", [str(i) for i in range(width)])
        train, test = [
            labels(pinned(root, "tale", f"data/ours/{fold}_label_{aspect}"), fold, terms, n)
            for fold, n in [("train", n_train), ("test", n_test)]
        ]
        model = build("predictor", {"name": "naive"})
        model.fit(ProteinSet(train.proteins), train)
        scores = model.predict(ProteinSet(test.proteins))
        results[aspect] = {}
        observed = ScoreRecipe.load(PROTOCOLS, "tale").score(scores, test)
        for name, expected in spec["control"].items():
            value = observed[name]["all"]
            results[aspect][name] = dict(
                value=value, target=expected[aspect], matches_rounding=round(value, 3) == expected[aspect]
            )
        del scores
    return results


def clean(root):
    def read(file):
        return pinned(root, "clean", "app/" + file).decode().splitlines()

    truth = [
        (r["Entry"], r["EC number"].split(";"))
        for r in csv.DictReader(read("data/datasets/price.csv"), delimiter="\t")
    ]
    calls = [
        (r[0], [c.split("/")[0].removeprefix("EC:") for c in r[1:]])
        for r in csv.reader(read("results/inputs/price_maxsep.csv"))
    ]
    if len(truth) != 149 or len(calls) != 149 or dict(truth).keys() != dict(calls).keys():
        raise ValueError("Expected matching Price identifiers")
    terms = TermSpace("price", sorted({c for _, cs in truth + calls for c in cs}))

    def matrix(rows, kind):
        return ProteinTermMatrix.from_triples(
            [p for p, _ in rows], terms, [(p, c, 1) for p, cs in rows for c in cs], kind=kind
        )

    result = ScoreRecipe.load(PROTOCOLS, "clean").score(matrix(calls, "scores"), matrix(truth, "labels"))
    score = result["flat.weighted_f1"]
    return {"n_price": len(calls), "weighted_f1": score["all"]}


def pfresgo(root):
    lock = yaml.safe_load((HERE.parent / "snapshots/deepfri.yaml").read_text())
    files = {r["filename"]: r["sha256"] for r in lock["resources"] if r["filename"].startswith("nrPDB-GO")}
    if len(files) != 6:
        raise ValueError("Expected six GO inputs")
    for name, expected in files.items():
        if hashlib.sha256(pinned(root, "pfresgo", "Datasets/" + name)).hexdigest() != expected:
            raise ValueError(f"Changed file: {name}")
    return {"matched_files": sorted(files)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    checks = {"clean": clean, "tale": tale, "pfresgo": pfresgo}
    for case in checks:
        ap.add_argument("--" + case, type=Path)
    paths = vars(ap.parse_args())
    if not any(paths.values()):
        ap.error("Supply at least one checkout path")
    print(json.dumps({k: checks[k](v) for k, v in paths.items() if v}, indent=2))
