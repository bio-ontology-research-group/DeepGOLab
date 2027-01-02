"""Original DeepGO Swiss-Prot split, journal Table 1. Run from the checkout."""

import argparse
import io
import json
import tarfile
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
from deepgo_table3 import METRICS, TARGETS, LegacyFrame, scores
from deepgolab.deepgo import DeepGONetwork, build_hierarchy, load_keras_weights
from deepgolab.pretrained import digest

FILES = {
    "train.tar.gz": "b2133fdc9820768aa911e0b2001b31f2b29f1f7cd9e434abfc05e1990acc74bd",
    "go.obo": "c7232040e4dddf921bc70a53fe06fddc0d5d13880f9c99138cf476c96829d443",
    "models/model_bp.h5": "fda5424316ebcd4c78f017c9305fc79517ebeeac4b5f0dcd91f79db9cc12abb9",
    "models/model_mf.h5": "a5b97d32895d392e45bcae069307ea77a9a215bffa989e2affa89f3317ade493",
    "models/model_cc.h5": "ef5e46e9ad148ea866e67f43bb52e86ec61ea70400b7e3a77d3f40196498fa8b",
}
PAPER = {
    "bp": [0.395, 0.412, 0.379, 0.896, 0.397],
    "mf": [0.470, 0.577, 0.397, 0.928, 0.438],
    "cc": [0.633, 0.643, 0.624, 0.967, 0.592],
}


def ontology(path):
    parents = {}
    for block in path.read_text().split("[Term]\n")[1:]:
        lines = block.split("\n\n", 1)[0].splitlines()
        if lines[0].startswith("id: GO:") and "is_obsolete: true" not in lines:
            parents[lines[0].split()[1]] = [line.split()[1] for line in lines if line.startswith("is_a: ")]

    @lru_cache(None)
    def ancestors(t):
        return {t}.union(*(ancestors(p) for p in parents.get(t, ())))

    return parents, ancestors


def released_layout(model, terms):
    layers = json.loads(model.attrs["model_config"])["config"]["layers"]
    output = layers[-1]["inbound_nodes"][0]
    if [i[0].split("_")[0] for i in output] != [t[3:] for t in terms]:
        raise ValueError("Checkpoint GO term order differs from label order")
    nodes = {t[3:] + "_out": {i} for i, t in enumerate(terms)}
    for layer in layers:
        if layer["class_name"] == "Merge" and layer["config"]["mode"] == "max":
            nodes[layer["config"]["name"]] = set.union(*(nodes[i[0]] for i in layer["inbound_nodes"][0]))
    return [sorted(nodes[i[0]]) for i in output]


def prepare(root, out):
    for name, sha in FILES.items():
        if digest(root / name) != sha:
            raise ValueError(f"Unexpected file: {name}")
    parents, ancestors = ontology(root / "go.obo")
    with tarfile.open(root / "train.tar.gz") as tar:

        def read(name):
            buf = io.BytesIO(tar.extractfile("train/" + name + ".pkl").read())
            return LegacyFrame(buf, encoding="latin1").load()

        for a in PAPER:
            root_id = TARGETS[a][0]
            terms = list(read(a).functions)
            vocab = set(terms)
            hierarchy = build_hierarchy(terms, parents_map=parents)
            with h5py.File(root / f"models/model_{a}.h5") as h:
                layout = released_layout(h, terms)
            np.savez(out / f"{a}_terms.npz", terms=terms, is_a_edges=hierarchy.edges_array())
            (out / f"{a}_merge.json").write_text(json.dumps(layout))
            seen = set()
            for split in ["train", "test"]:
                df = read(split + "-" + a)
                ids = list(df.accessions)
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError("Duplicate or overlapping accessions")
                seen.update(ids)
                ngrams = np.zeros((len(ids), 1000), np.int32)
                for i, tokens in enumerate(df.ngrams):
                    if len(tokens):
                        ngrams[i, -len(tokens) :] = tokens
                y = np.stack(df.labels).astype(np.uint8)
                ppi = np.stack(df.embeddings).astype(np.float32)
                if y.shape != (len(ids), len(terms)) or ppi.shape != (len(ids), 256):
                    raise ValueError("Unexpected label or embedding dimensions")
                if not np.isfinite(ppi).all() or ngrams.min() < 0 or ngrams.max() > 8000:
                    raise ValueError("Invalid DeepGO inputs")
                outside = []
                mismatch = 0
                for label, go in zip(y, df.gos, strict=True):
                    truth = set().union(*(ancestors(t) for t in go if root_id in ancestors(t))) - {root_id}
                    outside.append(len(truth - vocab))
                    mismatch += int(set(np.asarray(terms)[label.astype(bool)]) != truth & vocab)
                print(a, split, len(ids), len(terms), "ontology differences", mismatch, flush=True)
                np.savez(out / f"{a}_{split}.npz", ids=ids, ngrams=ngrams, ppi=ppi, labels=y, outside=outside)


def compare(a, x, labels, outside, *, rounded=True):
    if x.shape != labels.shape or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Expected one finite probability per test label")
    target = dict(zip(METRICS, PAPER[a], strict=True))
    values = scores(x, labels.astype(bool), outside, rounded=rounded)
    return dict(
        rows=len(x),
        terms=x.shape[1],
        published=target,
        obtained=values,
        within_005=sum(abs(values[k] - v) <= 0.005 for k, v in target.items()),
        matches_printed=sum(round(values[k], 3) == v for k, v in target.items()),
    )


@torch.inference_mode()
def replay(root, out, a, *, zero_ppi=False):
    with np.load(out / f"{a}_terms.npz") as data:
        hierarchy = build_hierarchy(data["terms"].tolist(), is_a_edges=data["is_a_edges"])
    model = DeepGONetwork(hierarchy).eval()
    path = root / f"models/model_{a}.h5"
    if digest(path) != FILES[f"models/model_{a}.h5"]:
        raise ValueError("Unexpected checkpoint")
    load_keras_weights(model, path)
    with np.load(out / f"{a}_test.npz") as d:
        x = torch.from_numpy(d["ngrams"]).long()
        p = torch.from_numpy(d["ppi"])
        if zero_ppi:
            p.zero_()
        raw = torch.cat(
            [model(s, v, return_raw=True)[1] for s, v in zip(x.split(128), p.split(128), strict=True)]
        ).numpy()
        layout = json.loads((out / f"{a}_merge.json").read_text())
        pred = np.column_stack([raw[:, cols].max(1) for cols in layout])
        return compare(a, pred, d["labels"], d["outside"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("prepare", "released", "score"))
    p.add_argument("--aspect", choices=list(PAPER), required=False)
    p.add_argument("--scores", type=Path)
    p.add_argument("--zero-ppi", action="store_true", help="Diagnostic for the released models only")
    p.add_argument("--unrounded", action="store_true")
    args = p.parse_args()
    if args.action == "score" and (args.aspect is None or args.scores is None):
        p.error("score requires --scores and --aspect")
    if args.zero_ppi and args.action != "released":
        p.error("--zero-ppi requires released")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == "prepare":
        prepare(args.root, args.out)
    elif args.action == "released":
        print(
            json.dumps(
                {
                    a: replay(args.root, args.out, a, zero_ppi=args.zero_ppi)
                    for a in ([args.aspect] if args.aspect else PAPER)
                },
                indent=2,
            )
        )
    else:
        with np.load(args.out / f"{args.aspect}_test.npz") as d:
            print(
                json.dumps(
                    compare(
                        args.aspect,
                        np.load(args.scores),
                        d["labels"],
                        d["outside"],
                        rounded=not args.unrounded,
                    ),
                    indent=2,
                )
            )
