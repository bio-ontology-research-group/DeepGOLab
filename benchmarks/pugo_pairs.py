"""Compare paired PU-GO and BCE retrainings with the same schedule on the similarity split."""

import argparse
import json
from pathlib import Path

import numpy as np
from pugo import HERE, score, test_inputs
from score_pugo_run import member


def audit(base, aspect):
    cfg, go, space, _, truth = test_inputs(base / "pugo/data", aspect)
    metadata = np.load(base / "pugo/frozen" / aspect / "data.npz")
    np.testing.assert_array_equal(metadata["terms"], space.terms)
    np.testing.assert_array_equal(metadata["test"], truth.proteins)
    ensemble = json.loads((HERE.parent / "reports" / f"pugo-{aspect}-ensemble.json").read_text())
    arms = (cfg["loss"], cfg["baseline"])
    assert ensemble["seeds"] == list(range(10))
    rows = []
    for seed in ensemble["seeds"]:
        row = dict(seed=seed)
        folder = base / "collected" / f"pugo-{aspect}-{seed}"
        for arm in arms:
            data, x = member(folder, aspect, seed, cfg, metadata, truth, space, arm)
            if ensemble[arm]["selected"][seed] != data["best"]:
                raise ValueError("Seed selection changed")
            row[arm] = score(x, space, truth, go)["fmax"]
        row["difference"] = row[arms[0]] - row[arms[1]]
        rows.append(row)
    delta = np.array([r["difference"] for r in rows])
    return dict(
        aspect=aspect,
        pairs=rows,
        mean_delta=float(delta.mean()),
        sd_delta=float(delta.std(ddof=1)),
        pu_wins=int((delta > 0).sum()),
        ensemble_delta=ensemble[arms[0]]["raw_mean"]["fmax"] - ensemble[arms[1]]["raw_mean"]["fmax"],
        paper_delta=ensemble[arms[0]]["target_fmax"] - ensemble[arms[1]]["target_fmax"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("aspect", choices=("mf", "bp", "cc"))
    args = p.parse_args()
    print(json.dumps(audit(args.base, args.aspect), indent=2, allow_nan=False))
