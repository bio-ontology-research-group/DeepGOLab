"""Recover graph activations for weight-only DeepFRI checkpoints."""

import json
from pathlib import Path


def inference_config(released: str, params: dict, weights: Path | None) -> str:
    """Use the graph that produced the weights, including its nonparametric operations."""
    if weights is None:
        return released
    trained = json.loads(weights.with_name("params.json").read_text())
    for key in ("ontology", "goterms", "gc_layer", "gc_dims", "fc_dims", "cmap_type"):
        if trained[key] != params[key]:
            raise ValueError(f"Checkpoint mismatch in {key}")
    if abs(float(trained["cmap_thresh"]) - float(params["cmap_thresh"])) > 1e-6:
        raise ValueError("Checkpoint mismatch in cmap_thresh")
    saved = weights.with_name("architecture.json")
    if saved.exists():
        raw = saved.read_text()
        layers = json.loads(raw)["config"]["layers"]
        masked = any(
            layer.get("name") == "valid_residues" and layer["class_name"] == "Multiply" for layer in layers
        )
        if masked != trained.get("mask_padding", False):
            raise ValueError("Saved graph padding policy differs from training parameters")
        activations = [
            layer["config"]["activation"] for layer in layers if layer["class_name"] == trained["gc_layer"]
        ]
        names = [a["config"] if isinstance(a, dict) else a for a in activations]
        if (
            len(names) != len(trained["gc_dims"])
            or len(set(names)) != 1
            or ("graph_activation" in trained and names[0] != trained["graph_activation"])
        ):
            raise ValueError("Saved graph activation differs from training parameters")
        return raw
    # Historical ORIX PDB runs used DeepFRI.py at 3bd6c7e, which applies ELU.
    # The released HDF5 config instead specifies ReLU. Weight shapes cannot detect this.
    if (
        trained.get("mask_padding", False)
        or trained.get("split") != "PDB-GO"
        or trained["gc_layer"] != "MultiGraphConv"
        or trained.get("graph_activation", "elu") != "elu"
    ):
        raise ValueError("Unknown weight-only architecture")
    config = json.loads(released)
    graph = [layer for layer in config["config"]["layers"] if layer["class_name"] == "MultiGraphConv"]
    if len(graph) != len(trained["gc_dims"]) or any(
        layer["config"]["activation"] != "relu" for layer in graph
    ):
        raise ValueError("Unexpected released graph configuration")
    for layer in graph:
        layer["config"]["activation"] = "elu"
    return json.dumps(config)
