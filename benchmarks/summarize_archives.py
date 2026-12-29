"""Collect the DeepGO Table 1 comparisons and trial statistics on yeast MIPS."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def yeast(results):
    groups = defaultdict(dict)
    for path in sorted(results.glob("*/summary.json")):
        row = json.loads(path.read_text())
        method, level, trial = row["method"], row["level"], row["trial"]
        key = f"{method}-{level}"
        if trial in groups[key] or path.parent.name != f"{key}-{trial}":
            raise ValueError(f"Inconsistent trial {path}")
        groups[key][trial] = {
            k: row[k]
            for k in (
                "train",
                "test",
                "micro_aupr",
                "macro_aupr",
                "f1_top3",
                "accuracy_top1",
                "accuracy_subset",
                "gamma",
                "c",
                "mode",
            )
            if k in row
        }
    summaries = {}
    for key, rows in groups.items():
        metrics = {}
        for name in ("micro_aupr", "macro_aupr", "f1_top3", "accuracy_top1", "accuracy_subset"):
            if name not in next(iter(rows.values())):
                continue
            vals = [x[name] for x in rows.values()]
            metrics[name] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)))
        summaries[key] = dict(count=len(rows), metrics=metrics, trials=rows)
    return summaries


def swiss(root):
    rows = []
    for path in sorted((root / "fits").glob("*/eval.json")):
        run = json.loads((path.parent / "fit.json").read_text())
        run.update(json.loads(path.read_text()))
        if run["rows"] != run["held_out"]:
            raise ValueError(f"Inconsistent test size {path}")
        rows.append(run)
    return dict(
        released=json.loads((root / "dgreleased.json").read_text()),
        released_zero_ppi=json.loads((root / "zero.json").read_text()),
        retrained=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=("swiss", "yeast"))
    args = parser.parse_args()
    report = yeast(args.root / "results") if args.study == "yeast" else swiss(args.root)
    print(json.dumps(report, indent=2, allow_nan=False))
