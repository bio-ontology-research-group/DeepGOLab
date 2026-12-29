"""Record paired TALE member results as they arrive. Score only intact ensembles."""

import argparse
import json
from pathlib import Path

from score_tale import HERE, score


def write_result(dest, obj):
    partial = dest.with_suffix(".partial")
    partial.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    partial.replace(dest)


def compare(data, runs, hits, out):
    recipe = HERE.parent / "recipes/tale/filtered.yaml"
    controls = json.loads((HERE / "tale-member-controls.json").read_text())
    for aspect in ("mf", "cc"):
        complete = 0
        for member in (1, 2, 3):
            key = f"{aspect}-{member}"
            if not (runs / key / "test.npy").exists():
                continue
            complete += 1
            dest = out / f"filtered-{key}.json"
            if dest.exists():
                continue
            results = controls[key]
            results["filtered"] = score(data, runs, aspect, recipe=recipe, single=member)
            write_result(dest, results)
        if complete == 3:
            for rule in ("equation", "script"):
                dest = out / f"filtered-{aspect}-{rule}.json"
                if not dest.exists():
                    result = score(data, runs, aspect, recipe=recipe, hits=hits, equation=rule == "equation")
                    write_result(dest, {aspect: result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "runs", "hits", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    compare(args.data, args.runs, args.hits, args.out)
