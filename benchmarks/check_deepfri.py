"""Inspect the original DeepFRI graph models without loading executable Keras objects."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py


def check(models, annotations):
    with annotations.open() as f:
        go = {}
        for branch in ("mf", "bp", "cc"):
            next(f)
            go[branch] = next(f).strip().split("\t")
            next(f)
            next(f)
    config = json.loads((models / "model_config.json").read_text())
    result = {}
    for branch, model in config["gcn"]["models"].items():
        prefix = Path(model).name
        params = json.loads((models / (prefix + "_model_params.json")).read_text())
        checkpoint = models / (prefix + ".hdf5")
        with h5py.File(checkpoint) as h:
            layers = json.loads(h.attrs["model_config"])["config"]["layers"]
            outputs = layers[-1]["config"]["output_dim"]
            graph_layers = [layer for layer in layers if layer["class_name"] == params["gc_layer"]]
            if outputs != len(params["goterms"]) or len(graph_layers) != len(params["gc_dims"]):
                raise ValueError(f"Architecture mismatch for {branch}")
            if branch in go and go[branch] != params["goterms"]:
                raise ValueError(f"Released output order differs from {annotations} for {branch}")
            if not (models / Path(params["lm_model_name"]).name).is_file():
                raise ValueError("Missing pretrained LSTM")
        with checkpoint.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        result[branch] = dict(
            outputs=outputs,
            go_order_checked=branch in go,
            sha256=digest,
            **{
                k: params[k]
                for k in (
                    "gc_layer",
                    "gc_dims",
                    "fc_dims",
                    "epochs",
                    "batch_size",
                    "lr",
                    "dropout",
                    "l2_reg",
                    "cmap_type",
                    "cmap_thresh",
                )
            },
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.models, args.annotations), indent=2))
