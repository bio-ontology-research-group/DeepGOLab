"""Check the trained ensemble against the official DeepGraphGO threshold sweep."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from check import pinned
from deepgolab.interaction import labels


def compare(repo, root, out, aspect, dest):
    namespace = {}
    source = pinned(repo, "deepgraphgo", "deepgraphgo/evaluation.py")
    exec(compile(source, "pinned:deepgraphgo/evaluation.py", "exec"), namespace)
    folder = out / aspect
    report = json.loads((folder / "scores.json").read_text())
    data = np.load(folder / "split.npz")
    truth = labels(root / (aspect + "_test_go.txt"))
    terms = sorted((set.union(*truth.values()) | set(data["terms"])) - namespace["ROOT_GO_TERMS"])
    cols = {t: i for i, t in enumerate(terms)}
    rows = np.asarray([(i, cols[t]) for i, k in enumerate(data["test_ids"]) for t in truth[k] if t in cols])
    shape = (len(truth), len(terms))
    labels_csr = sp.csr_matrix((np.ones(len(rows)), rows.T), shape=shape)
    scores = np.zeros(shape)
    mapped = data["test_nodes"] >= 0
    scores[mapped, :] = -1e100
    src = [i for i, t in enumerate(data["terms"]) if t in cols]
    target = [cols[data["terms"][i]] for i in src]
    mean = np.zeros((shape[0], len(src)))
    members = []
    for i in range(1, 4):
        with np.load(folder / f"member-{i}.npz") as result:
            members.append(dict(seed=int(result["seed"]), validation=float(result["validation"])))
            mean += result["scores"][:, src].astype(float) / 3
    scores[:, target] = np.where((mean == 0) & mapped[:, None], -1e100, mean)
    value, cut = namespace["fmax"](labels_csr, scores)
    if abs(report["fmax"] - value) > 1e-7:
        raise ValueError((report, value))
    report.update(
        aspect=aspect,
        mapped=int(mapped.sum()),
        members=members,
        original=float(value),
        threshold=cut,
        source="retrained",
    )
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "root", "out", "aspect", "dest"):
        p.add_argument(name, type=str if name == "aspect" else Path)
    compare(**vars(p.parse_args()))
