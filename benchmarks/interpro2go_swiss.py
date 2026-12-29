"""Use the feature-only InterPro bundle on the held-out DeepGOZero proteins."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from deepgolab.datasets._unpickle import Unpickler
from deepgolab.features.domains import DomainStore
from deepgolab.interpro2go import run
from deepgolab.pretrained import digest

HASHES = {
    "mf/test_data.pkl": "4481027c1fb6e4e568608f2bba1b8fcdc6fe420b3210d404487af82d15707f9c",
    "mf/terms.pkl": "5dfa6627d52b1699d34db5de99cd0c429825a28d36ec74025995371667ee3e4c",
    "cc/test_data.pkl": "f932a1ccffeb41dcf41b4855b67b942d4b0b7b1374dcc9b33cbc66d8d67ce60b",
    "cc/terms.pkl": "4ee40170356f20cd03441e9f91cbbdccd9e157ca2266210cb84f6a0138c5ebfb",
    "bp/test_data.pkl": "bbbafafcf347edd310794f5290db8de9cd52a1b6a44531247d6167aeae30efad",
    "bp/terms.pkl": "2c79415a69c9d1cad4e1829331fcd0ba6446ae169e9d44efe5c8711c79a5d024",
}
MAPPING = "798f8fba9e2d98c4abec606e14d3b25e0f2a0cec71349e37be8de231721d91ab"
OBO = "0a6b4876004554c7bfa784bba6e6e8558b5711eb1d1abf85a751e6c70909af83"


def experiment(data, features, sha, mapping, out):
    if digest(mapping) != MAPPING or digest(data / "go.obo") != OBO:
        raise ValueError("Unexpected mapping or ontology")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data / "go.obo", out / "go.obo")
    shutil.copyfile(mapping, out / "interpro2go")
    store = DomainStore.load(features, sha)
    params = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "recipes/methods/interpro2go.yaml").read_text()
    )["params"]
    report = {}

    def read(name):
        if digest(data / name) != HASHES[name]:
            raise ValueError(name)
        with (data / name).open("rb") as f:
            return Unpickler(f).load()

    for a in ("mf", "cc", "bp"):
        frame = read(f"{a}/test_data.pkl")
        terms = read(f"{a}/terms.pkl").gos.tolist()
        ids = frame.proteins.tolist()
        seqs = frame.sequences.tolist()
        rows = store.rows(ids, seqs)
        for i, hits in enumerate(frame.interpros):
            if set(store.terms[rows.indices[rows.indptr[i] : rows.indptr[i + 1]]]) != set(hits):
                raise ValueError(f"Domain mismatch for {ids[i]}")
        store.write_hits(out / f"{a}_hits.tsv", ids, seqs)
        labels = np.zeros((len(ids), len(terms)), np.uint8)
        index = {t: i for i, t in enumerate(terms)}
        for row, annotations in enumerate(frame.prop_annotations):
            labels[row, [index[t] for t in annotations if t in index]] = 1
        np.savez_compressed(out / f"{a}_inputs.npz", ids=ids, terms=terms, labels=labels)
        dest = out / a
        dest.mkdir(exist_ok=True)
        run(out, dest, a, params)
        with np.load(dest / "predictions.npz") as d:
            if d["ids"].tolist() != ids:
                raise ValueError("Query order changed")
            pred = d["scores"] > 0
            tp = (pred & labels).sum(1)
            anypred = pred.any(1)
            p = float(np.mean(tp[anypred] / pred.sum(1)[anypred]))
            r = float(np.mean(tp / np.maximum(labels.sum(1), 1)))
            report[a] = dict(
                proteins=len(ids),
                domains_verified=len(ids),
                without_hits=int((np.diff(rows.indptr) == 0).sum()),
                terms=len(terms),
                called=int(anypred.sum()),
                precision=p,
                recall=r,
                f1=2 * p * r / (p + r),
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "mapping", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--sha", required=True)
    print(json.dumps(experiment(**vars(p.parse_args())), indent=2, allow_nan=False))
