"""Compare DeepFRI 1 to GearNet Table 6 under each reported identity filter."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fri1_gear_controls import TARGETS
from score_fri_gearnet import grouped_fmax


def score(raw, path):
    check = json.loads(raw.read_text())
    report = {"parser": dict(Counter(check["parsed"].values())), "branches": {}}
    for a, target in TARGETS.items():
        data = np.load(path / f"{a}.npz")
        ids = data["ids"]
        pred = data["scores"]
        truth = data["labels"]
        flags = np.array([check["ids"][k] for k in ids]) == "1"
        valid = np.array([check["parsed"][k] == "identical" for k in ids])
        if set(ids) != set(check["parsed"]):
            raise ValueError("Parsing coverage mismatch")
        row = {}
        for j, name in enumerate(check["flags"]):
            keep = flags[:, j]
            row[name] = {
                "n": int(keep.sum()),
                "published": target[j],
                "grouped": grouped_fmax(pred[keep], truth[keep]),
            }
        row["exact_parser_subset"] = {
            "n": int(valid.sum()),
            "grouped": grouped_fmax(pred[valid], truth[valid]),
        }
        row["csv_control"] = grouped_fmax(np.where(pred >= 0.1, pred.round(5), 0), truth)
        report["branches"][a] = row
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    print(json.dumps(score(args.raw, args.path), indent=2))
