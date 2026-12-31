"""Check DeepFRI training inputs before building TensorFlow datasets."""

import json
import re


def shards(root, split, merged=False):
    if split not in ("train", "valid"):
        raise ValueError("Only training and validation data are allowed")
    files = []
    count = 0
    for folder in ["packed", "swiss-packed"] if merged else ["packed"]:
        path = root / folder
        stats = json.loads((path / "stats.json").read_text())
        found = {}
        total = None
        for name, values in stats.items():
            if f"_{split}_" not in name:
                continue
            match = re.fullmatch(rf"[^/]+_{split}_(\d+)-of-(\d+)\.tfrecords", name)
            if not match or values["count"] <= 0 or not (path / name).is_file():
                raise ValueError(f"Missing or invalid shard {name}")
            i, size = map(int, match.groups())
            if i in found or (total is not None and total != size):
                raise ValueError(f"Inconsistent shard numbers in {path}")
            total = size
            found[i] = path / name
            count += values["count"]
        if not total or sorted(found) != list(range(total)):
            raise ValueError(f"Incomplete {split} split in {path}")
        if folder == "packed" and total != {"train": 30, "valid": 3}[split]:
            raise ValueError("Unexpected PDB split")
        files.extend(found[i] for i in range(total))
    return files, count


def check_prediction(dest, aspect, protocol, released, graph_activation="elu"):
    """Reject mixed-up weights before interpreting a GearNet score."""
    import numpy as np

    expected = "released" if released else {"pdb": "PDB-GO", "merged": "PDB-GO+SWISS-MODEL-GO"}[protocol]
    with np.load(dest / (aspect + ".npz")) as data:
        if "training_source" not in data:
            if graph_activation != "elu" and not released:
                raise ValueError("Missing graph activation for control")
            return "legacy, source unverified"
        actual = str(data["training_source"])
        if actual != expected:
            raise ValueError(f"Expected {expected} predictions, found {actual}")
        if not released:
            # Before the configurable control all library fits used upstream ELU.
            activation = str(data.get("graph_activation", "elu"))
            if activation != graph_activation:
                raise ValueError(f"Expected {graph_activation} graph activation, found {activation}")
        if bool(data["pilot"]):
            raise ValueError("A pilot cannot count as a reproduction")
        return actual


def selection(out, epoch, loss):
    """Continue selection from the last backed-up epoch, discarding an interrupted future."""
    import math

    if not math.isfinite(loss):
        raise ValueError("Non-finite validation loss")
    if epoch:
        previous = json.loads((out / f"selection-{epoch - 1}.json").read_text())
        if previous["loss"] <= loss:
            return previous
    return {"epoch": epoch, "loss": loss}
