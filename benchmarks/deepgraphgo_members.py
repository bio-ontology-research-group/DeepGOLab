"""Measure averaging and mapping coverage effects without changing the primary ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from deepgolab.interaction import labels, tensor_fmax


def controls(root, folder, aspect):
    data = np.load(folder / "split.npz")
    truth = labels(root / (aspect + "_test_go.txt"))
    terms = sorted(
        (set(data["terms"]) | set.union(*truth.values())) - {"GO:0003674", "GO:0008150", "GO:0005575"}
    )
    columns = {t: i for i, t in enumerate(terms)}
    original = data["terms"].tolist()
    ids = data["test_ids"]
    mapped = data["test_nodes"] >= 0
    y = np.zeros((len(ids), len(terms)), bool)
    for i, pid in enumerate(ids):
        y[i, [columns[t] for t in truth[pid] if t in columns]] = True
    src = [i for i, t in enumerate(original) if t in columns]
    dest = [columns[original[i]] for i in src]
    scores = np.zeros(y.shape, dtype="f8")
    singles = []
    for i in range(1, 4):
        values = np.load(folder / f"member-{i}.npz")["scores"][:, src]
        scores[:, dest] += values.astype(float) / 3
        single = np.zeros(y.shape, dtype="f4")
        single[:, dest] = values
        singles.append(tensor_fmax(torch.tensor(y), torch.tensor(single)))
    full = tensor_fmax(torch.tensor(y), torch.tensor(scores))
    reference = json.loads((folder / "scores.json").read_text())["fmax"]
    if abs(full - reference) > 1e-6:
        raise ValueError((full, reference))
    return dict(
        single_models=singles,
        mean_of_single_scores=float(np.mean(singles)),
        ensemble=full,
        mapped_only=tensor_fmax(torch.tensor(y[mapped]), torch.tensor(scores[mapped])),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(5)
    print(json.dumps({a: controls(args.root, args.out / a, a) for a in ("mf", "cc", "bp")}, indent=2))
