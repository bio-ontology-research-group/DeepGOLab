"""Freeze the similarity split, term order and vectors for a PU/BCE comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from deepgolab.datasets._convert import frame_columns, sets_to_matrix
from deepgolab.pugo_config import normalize_pugo_dict
from pugo import HERE, read_frame


def _load_pugo_recipe(recipe_path: Path | None) -> dict:
    raw = yaml.safe_load((recipe_path or HERE.parent / "recipes/pugo/similarity.yaml").read_text())
    if not isinstance(raw, dict):
        raise ValueError("Invalid PU-GO recipe YAML")
    clean = {k: v for k, v in raw.items() if k not in ("method", "protocol")}
    return normalize_pugo_dict(clean)


def export(root, a, out, *, recipe=None):
    out.mkdir(parents=True, exist_ok=True)
    cfg = _load_pugo_recipe(recipe)
    names = frame_columns(root / a / "terms.pkl")["gos"]
    if len(names) != cfg["aspects"][a]["terms"] or len(set(names)) != len(names):
        raise ValueError("Unexpected term space")
    expected_dim = cfg["network"]["featurizer"]["shape"][0]
    data = dict(terms=np.asarray(names, str), aspect=a, config=json.dumps(cfg))
    seen = set()
    for fold in ("train", "valid", "test"):
        path = root / a / (fold + "_data.pkl")
        with path.open("rb") as stream:
            data[fold + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        frame = read_frame(path)
        ids = frame.proteins.tolist()
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate or overlapping protein identifiers")
        seen.update(ids)
        x = np.stack(frame.esm2)
        if x.shape != (len(ids), expected_dim) or not np.isfinite(x).all():
            raise ValueError("Invalid vectors")
        np.save(out / (fold + ".npy"), x)
        data[fold] = np.asarray(ids, str)
        if fold != "test":
            y = sets_to_matrix(ids, dict(zip(ids, frame.prop_annotations, strict=True)), names)
            data[fold + "_r"], data[fold + "_c"] = y.nonzero()
        print(a, fold, x.shape, flush=True)
        del x, frame
    np.savez(out / "data.npz", **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--aspect", choices=("mf", "cc", "bp"))
    p.add_argument("--recipe", type=Path, help="Method or PU-GO recipe YAML")
    args = p.parse_args()
    for a in [args.aspect] if args.aspect else ("mf", "cc", "bp"):
        export(args.root, a, args.out / a, recipe=args.recipe)
