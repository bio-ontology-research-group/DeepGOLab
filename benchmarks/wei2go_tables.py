"""Rescore Wei2GO's released precision/recall and semantic-distance curves."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from deepgolab.paper_profiles import profile
from deepgolab.pretrained import digest

SHA256 = "f5d14a991df0c0598de5e5dd79a95b1e8769bf3b48bc1358c5ffd25f302e3fec"
# Reijnders 2022, PeerJ 10:e12931. Table 3 Fmax, Smin, then Table 4 CAFA3 Fmax.
PUBLISHED = {"bp": (0.52, 53.08, 0.39), "mf": (0.58, 8.87, 0.52), "cc": (0.39, 23.03, 0.57)}


def extrema(stream):
    rows = np.loadtxt(stream, usecols=(0, 1, 3, 6, 7), ndmin=2)
    p, r, t, s, st = rows.T
    if not np.isfinite(rows).all() or np.any((rows[:, :2] < 0) | (rows[:, :2] > 1)) or np.any(s < 0):
        raise ValueError("Invalid Wei2GO curve")
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    return dict(
        fmax=float(f.max()),
        threshold=float(t[f.argmax()]),
        smin=float(s.min()),
        smin_threshold=float(st[s.argmin()]),
        points=len(f),
    )


def evaluate(path, recipe=None):
    cfg = profile("wei2go", recipe)
    if digest(path) != SHA256:
        raise ValueError("Expected Wei2GO supplementary.tar.gz")
    report = {}
    with tarfile.open(path) as arc:
        for aspect, (fm, sm, ca) in PUBLISHED.items():
            for folder, table in (("fig1/plotfiles", 3), ("table4/plotfiles_cafa", 4)):
                if aspect not in cfg.aspects or table not in cfg.tables:
                    continue
                name = f"supplementary/{folder}/wei2go.{aspect}.tab"
                curve = extrema(io.BytesIO(arc.extractfile(name).read()))
                targets = {"fmax": ca} if table == 4 else {"fmax": fm, "smin": sm}
                report[f"table{table}_{aspect}"] = dict(
                    source=name,
                    points=curve["points"],
                    metrics={
                        k: dict(
                            target=v,
                            value=curve[k],
                            match=round(curve[k], 2) == v,
                            threshold=curve["threshold" if k == "fmax" else "smin_threshold"],
                        )
                        for k, v in targets.items()
                    },
                )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.recipe), indent=2))
