"""Load frozen benchmark selections from the source checkout."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "datasets"


def definition(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid benchmark name")
    path = ROOT / (name + ".yaml")
    if not path.is_file():
        raise ValueError(f"Unknown benchmark {name}")
    spec = yaml.safe_load(path.read_text())
    if spec.get("name") != name:
        raise ValueError(f"Benchmark name mismatch in {path}")
    return spec


def expand(data):
    if not isinstance(data, dict) or not data.get("benchmark"):
        return data
    spec = definition(data["benchmark"])
    if spec.pop("kind") != "published":
        raise ValueError("Expected a published benchmark")
    spec.pop("name")
    spec.pop("interval", None)
    if set(spec) & set(data):
        raise ValueError("Benchmark fields must be defined only in the benchmark file")
    return {**data, **spec}
