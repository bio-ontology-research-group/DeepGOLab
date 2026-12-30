"""Write three editable study recipes with identical data and evaluation settings."""

import argparse
import shutil
from pathlib import Path

import yaml


def prepare(out: Path):
    source = Path(__file__).resolve().parents[1] / "experiments"
    out.mkdir(parents=True, exist_ok=False)
    for filename in ("demo.fa", "before.tsv", "after.tsv", "custom.py"):
        shutil.copyfile(source / filename, out / filename)

    study = yaml.safe_load((source / "demo.yaml").read_text())
    study["plugins"] = ["custom.py"]
    study["training"]["features"] = [{"name": "composition", "kind": "custom", "feature": "aa_composition"}]
    methods = {
        "prior": "naive",
        "one": {"name": "composition_neighbors", "params": {"k": 1}},
        "three": {"name": "composition_neighbors", "params": {"k": 3}},
    }
    for name, method in methods.items():
        recipe = {**study, "method": method}
        (out / f"{name}.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory for recipes, plugin and example inputs")
    prepare(parser.parse_args().out)
