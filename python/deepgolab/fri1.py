"""Check DeepFRI training inputs before building TensorFlow datasets."""

import hashlib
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


def check_training(dest, spec, aspect):
    """Catch reused output directories before overwriting expensive predictions."""
    cfg = json.loads((dest / "params.json").read_text())
    expected = "PDB-GO" if spec.protocol == "pdb" else "PDB-GO+SWISS-MODEL-GO"
    if cfg["split"] != expected or cfg["ontology"] != aspect:
        raise ValueError("Different training set or GO branch")
    if cfg.get("graph_activation", "elu") != spec.graph_activation:
        raise ValueError("Checkpoint graph activation differs from the recipe")
    if cfg.get("mask_padding", False) != spec.mask_padding:
        raise ValueError("Checkpoint padding policy differs from the recipe")
    if cfg.get("pilot"):
        raise ValueError("A pilot cannot count as a reproduction")


def check_prediction(dest, aspect, protocol, released, graph_activation="elu", mask_padding=False):
    """Reject mixed-up weights before interpreting a GearNet score."""
    import numpy as np

    expected = "released" if released else {"pdb": "PDB-GO", "merged": "PDB-GO+SWISS-MODEL-GO"}[protocol]
    with np.load(dest / (aspect + ".npz")) as data:
        if not released and bool(data.get("mask_padding", False)) != mask_padding:
            raise ValueError("Prediction padding policy differs from the training recipe")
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
            weights = dest / "best.h5"
            if "weights_sha256" in data and weights.exists():
                with weights.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != str(data["weights_sha256"]):
                        raise ValueError("Predictions differ from the selected DeepFRI weights")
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


def mask_pooling(model):
    """Exclude padded nodes from the upstream graph sum, preserving all trainable layers.

    Padding has an all-zero sequence row. The adjacency matrix disconnects such nodes,
    but MultiGraphConv adds self-loops and the language model can give them nonzero
    embeddings. Neither the embedding nor a zero contact row is a valid residue mask.
    """
    import tensorflow as tf

    seq = model.get_layer("seq").output
    features = model.get_layer("GCNN_concatenate").output
    mask = tf.reduce_sum(seq, axis=-1, keepdims=True)
    masked = tf.keras.layers.Multiply(name="valid_residues")([features, mask])
    pool = model.get_layer("SumPooling")
    x = masked
    for layer in model.layers[model.layers.index(pool) :]:
        x = layer(x)
    return tf.keras.Model(model.inputs, x, name=model.name)
