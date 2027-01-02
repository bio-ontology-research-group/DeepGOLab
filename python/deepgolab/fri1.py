"""DeepFRI v1 declarative schema, input validation and training/replay checks."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

ASPECTS = ("mf", "bp", "cc")
RELEASED_FC_DIMS: dict[str, list[int]] = {"mf": [1024], "bp": [2048], "cc": [1024]}
ARCHIVED_DEFAULTS: dict[str, object] = {
    "gc_layer": "MultiGraphConv",
    "gc_dims": [512, 512, 512],
    "fc_activation": "relu",
    "graph_activation": "elu",
    "mask_padding": False,
    "use_lm": True,
    "lm_dim": 1024,
    "cheb_k": 4,
    "gat_heads": 4,
    "gat_reduction": "concat",
    "epochs": 50,
    "batch_size": 64,
    "lr": 0.0002,
    "beta_1": 0.95,
    "beta_2": 0.99,
    "dropout": 0.3,
    "l2_reg": 2e-5,
    "class_weights": "none",
    "patience": 5,
    "seed": 42,
    "pilot_epochs": None,
    "cmap_type": "ca",
    "cmap_thresh": 10.0,
    "pad_len": None,
    "seq_source": "ca_atoms",
}

GraphLayerName = Literal["MultiGraphConv", "GraphConv", "SAGEConv", "ChebConv", "GAT", "NoGraphConv"]
GraphActivation = Literal["elu", "relu", "tanh", "gelu", "selu", "sigmoid", "linear"]
DenseActivation = Literal["relu", "elu", "tanh", "gelu", "selu", "linear"]
EvalMetric = Literal["gearnet.fmax", "grouped_ties", "flat.fmax"]


class _StrictBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DeepFRI1Features(_StrictBlock):
    alphabet_size: Literal[26] = 26
    cmap_type: Literal["ca", "cb"] = "ca"
    cmap_thresh: float = Field(default=10.0, gt=0.0, le=50.0)
    use_lm: bool = True
    seq_source: Literal["ca_atoms", "seqres"] = "ca_atoms"
    pad_len: PositiveInt | None = None


class DeepFRI1Model(_StrictBlock):
    gc_layer: GraphLayerName = "MultiGraphConv"
    gc_dims: list[PositiveInt] = Field(default_factory=lambda: [512, 512, 512], min_length=1)
    graph_activation: GraphActivation = "elu"
    lm_dim: PositiveInt = 1024
    fc_dims: list[PositiveInt] | dict[Literal["mf", "bp", "cc"], list[PositiveInt]] = Field(
        default_factory=lambda: {k: list(v) for k, v in RELEASED_FC_DIMS.items()}
    )
    fc_activation: DenseActivation = "relu"
    dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    l2_reg: float = Field(default=2e-5, ge=0.0)
    mask_padding: bool = False
    cheb_k: int = Field(default=4, ge=2, le=16)
    gat_heads: PositiveInt = 4
    gat_reduction: Literal["concat", "ave"] = "concat"
    scorer: Literal["func_predictor_softmax"] = "func_predictor_softmax"

    @model_validator(mode="after")
    def _validate_architecture(self) -> DeepFRI1Model:
        if isinstance(self.fc_dims, dict) and set(self.fc_dims) != set(ASPECTS):
            raise ValueError("Per-aspect fc_dims must define mf, bp and cc")
        max_depth = (
            max((len(v) for v in self.fc_dims.values()), default=0)
            if isinstance(self.fc_dims, dict)
            else len(self.fc_dims)
        )
        if max_depth > 0 and max_depth * self.dropout >= 1.0:
            raise ValueError("DeepFRI scales dropout by (layer + 1); len(fc_dims) * dropout must be < 1.0")
        if self.gc_layer != "ChebConv" and self.cheb_k != 4:
            raise ValueError("cheb_k applies only when gc_layer='ChebConv'")
        if self.gc_layer != "GAT" and (self.gat_heads != 4 or self.gat_reduction != "concat"):
            raise ValueError("gat_heads and gat_reduction apply only when gc_layer='GAT'")
        return self

    def fc_dims_for(self, aspect: str) -> list[int]:
        if aspect not in ASPECTS:
            raise ValueError(f"Unknown DeepFRI aspect {aspect!r}")
        if isinstance(self.fc_dims, dict):
            return list(self.fc_dims[aspect])
        return list(self.fc_dims)


class DeepFRI1Training(_StrictBlock):
    epochs: PositiveInt = 50
    batch_size: PositiveInt = 64
    optimizer: Literal["adam"] = "adam"
    learning_rate: PositiveFloat = 0.0002
    beta_1: float = Field(default=0.95, gt=0.0, lt=1.0)
    beta_2: float = Field(default=0.99, gt=0.0, lt=1.0)
    loss: Literal["categorical_crossentropy"] = "categorical_crossentropy"
    class_weights: Literal["none", "balanced_clipped"] = "none"
    patience: PositiveInt = 5
    seed: int = 42
    pilot_epochs: PositiveInt | None = None


class DeepFRI1Inference(_StrictBlock):
    batch_size: PositiveInt = 12
    align_terms: bool = False
    max_batch_error_tol: PositiveFloat = 0.001


class DeepFRI1Evaluation(_StrictBlock):
    protocol: Literal["gearnet95"] = "gearnet95"
    metrics: list[EvalMetric] = Field(
        default_factory=lambda: ["gearnet.fmax", "grouped_ties", "flat.fmax"],
        min_length=1,
    )
    tolerance: PositiveFloat = 0.005
    csv_export_threshold: float = Field(default=0.1, ge=0.0, lt=1.0)
    verify_torchdrug: bool = True

    @model_validator(mode="after")
    def _validate_metrics(self) -> DeepFRI1Evaluation:
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Duplicate DeepFRI evaluation metrics")
        if "gearnet.fmax" not in self.metrics:
            raise ValueError("DeepFRI evaluation must include 'gearnet.fmax'")
        return self


def normalize_fri1_recipe(raw: object) -> object:
    """Accept legacy flat DeepFRI v1 YAML keys alongside declarative component blocks."""
    if not isinstance(raw, dict) or raw.get("method") != "deepfri":
        return raw
    data = dict(raw)
    if isinstance(data.get("evaluation"), str):
        data["evaluation"] = {"protocol": data["evaluation"]}
    legacy_model_keys = ("graph_activation", "mask_padding")
    if any(k in data for k in legacy_model_keys):
        if data.get("model") is not None and not isinstance(data.get("model"), dict):
            return data
        model_block = dict(data.get("model") or {})
        for key in legacy_model_keys:
            if key in data:
                val = data.pop(key)
                if key in model_block and model_block[key] != val:
                    raise ValueError(f"Conflicting {key} at top level and in model.{key}")
                model_block[key] = val
        data["model"] = model_block
    return data


def aspect_config(spec, aspect: str) -> dict[str, object]:
    """Flatten a validated GraphRecipe into per-aspect training/inference parameters."""
    return {
        "ontology": aspect,
        "protocol": spec.protocol,
        "cmap_type": spec.features.cmap_type,
        "cmap_thresh": float(spec.features.cmap_thresh),
        "use_lm": spec.features.use_lm,
        "seq_source": spec.features.seq_source,
        "pad_len": spec.features.pad_len,
        "gc_layer": spec.model.gc_layer,
        "gc_dims": list(spec.model.gc_dims),
        "graph_activation": spec.model.graph_activation,
        "lm_dim": spec.model.lm_dim,
        "fc_dims": spec.model.fc_dims_for(aspect),
        "fc_activation": spec.model.fc_activation,
        "dropout": float(spec.model.dropout),
        "l2_reg": float(spec.model.l2_reg),
        "mask_padding": spec.model.mask_padding,
        "cheb_k": spec.model.cheb_k,
        "gat_heads": spec.model.gat_heads,
        "gat_reduction": spec.model.gat_reduction,
        "epochs": spec.training.epochs,
        "batch_size": spec.training.batch_size,
        "lr": float(spec.training.learning_rate),
        "beta_1": float(spec.training.beta_1),
        "beta_2": float(spec.training.beta_2),
        "class_weights": spec.training.class_weights,
        "patience": spec.training.patience,
        "seed": spec.training.seed,
        "pilot_epochs": spec.training.pilot_epochs,
    }


def validate_fri1_released(spec, aspect: str) -> None:
    """Guard --released replay against silently ignoring non-released model/training edits."""
    if spec.mask_padding:
        raise ValueError("Released weights do not represent a masked training run")
    mismatches: list[str] = []
    if spec.protocol != "merged":
        mismatches.append(f"protocol={spec.protocol!r} (released is 'merged')")
    if spec.features.cmap_type != "ca" or float(spec.features.cmap_thresh) != 10.0:
        mismatches.append(
            f"contacts={spec.features.cmap_type}<={spec.features.cmap_thresh} (released is ca<=10.0)"
        )
    if not spec.features.use_lm or spec.features.pad_len is not None:
        mismatches.append("features.use_lm/pad_len differ from released checkpoint")
    m = spec.model
    if (
        m.gc_layer != "MultiGraphConv"
        or list(m.gc_dims) != [512, 512, 512]
        or m.graph_activation != "relu"
        or m.lm_dim != 1024
        or m.fc_dims_for(aspect) != RELEASED_FC_DIMS[aspect]
        or m.fc_activation != "relu"
        or float(m.dropout) != 0.3
        or float(m.l2_reg) != 2e-5
    ):
        mismatches.append("model architecture/regularization differs from released MultiGraphConv ReLU")
    t = spec.training
    if (
        t.epochs != 50
        or t.batch_size != 64
        or float(t.learning_rate) != 0.0002
        or float(t.beta_1) != 0.95
        or float(t.beta_2) != 0.99
        or t.class_weights != "none"
    ):
        mismatches.append("training hyperparameters differ from released checkpoint")
    if mismatches:
        raise ValueError(
            "Released DeepFRI weights are frozen and cannot replay edited training/model parameters: "
            + "; ".join(mismatches)
        )


def _annot_terms(root: Path, aspect: str) -> tuple[list[str], list[str]] | None:
    annot = root / "deepfri/preprocessing/data/nrPDB-GO_2019.06.18_annot.tsv"
    if not annot.is_file():
        return None
    idx = ASPECTS.index(aspect)
    with annot.open() as stream:
        lines = list(csv.reader(stream, delimiter="\t"))
    return list(lines[4 * idx + 1]), list(lines[4 * idx + 3])


def resolve_training_config(
    root: Path,
    aspect: str,
    spec_override: dict[str, object] | None = None,
    *,
    graph_activation: str = "elu",
    mask_padding: bool = False,
) -> dict[str, object]:
    """Resolve DeepFRI v1 configuration from declarative YAML with legacy archived JSON fallback."""
    if aspect not in ASPECTS:
        raise ValueError(f"Unknown DeepFRI aspect {aspect!r}")
    archived_matches = [
        cfg
        for f in sorted(root.glob("DeepFRI*params.json"))
        if (cfg := json.loads(f.read_text())).get("ontology") == aspect
    ]
    if len(archived_matches) > 1:
        raise ValueError(f"Multiple archived DeepFRI parameter files for {aspect}")
    archived = dict(archived_matches[0]) if archived_matches else {}
    annot_vocab = _annot_terms(root, aspect)
    if "goterms" in archived and annot_vocab is not None and list(archived["goterms"]) != annot_vocab[0]:
        raise ValueError("Archived goterms differ from nrPDB-GO annotation table")
    if "goterms" not in archived:
        if annot_vocab is None:
            raise ValueError("Missing DeepFRI GO vocabulary: provide DeepFRI*params.json or annot.tsv")
        archived["goterms"], archived["gonames"] = annot_vocab
    resolved: dict[str, object] = {
        **ARCHIVED_DEFAULTS,
        "ontology": aspect,
        "fc_dims": list(RELEASED_FC_DIMS[aspect]),
        **archived,
    }
    if spec_override is None:
        # Legacy CLI fallback: enforce the archived contact map assumptions and CLI controls.
        if (
            resolved["cmap_type"] != "ca"
            or float(resolved["cmap_thresh"]) != 10.0
            or resolved["pad_len"] is not None
        ):
            raise ValueError("Contact data mismatch")
        resolved["graph_activation"] = graph_activation
        resolved["mask_padding"] = bool(mask_padding)
    else:
        resolved.update(spec_override)
    resolved["cmap_thresh"] = float(resolved["cmap_thresh"])
    resolved["gc_dims"] = [int(x) for x in resolved["gc_dims"]]
    resolved["fc_dims"] = [int(x) for x in resolved["fc_dims"]]
    return resolved


def compute_class_weights(root: Path, aspect: str, goterms: list[str]) -> dict[int, dict[int, float]]:
    """Compute upstream train_DeepFRI.py clipped inverse-frequency class weights from annot.tsv."""
    import numpy as np

    annot = root / "deepfri/preprocessing/data/nrPDB-GO_2019.06.18_annot.tsv"
    if not annot.is_file():
        raise FileNotFoundError(f"Class weighting requires annotation table {annot}")
    idx = ASPECTS.index(aspect)
    with annot.open() as stream:
        lines = list(csv.reader(stream, delimiter="\t"))
    if lines[4 * idx + 1] != list(goterms):
        raise ValueError("Annotation table GO term order does not match model outputs")
    index = {term: i for i, term in enumerate(goterms)}
    counts = np.zeros(len(goterms), dtype=np.float64)
    for row in lines[13:]:
        for term in row[1 + idx].split(","):
            if term:
                counts[index[term]] += 1.0
    if np.any(counts <= 0):
        counts = np.maximum(counts, 1.0)
    mean_size = float(np.mean(counts))
    weights = np.clip(mean_size / counts, 1.0, 10.0)
    return {i: {0: float(weights[i]), 1: float(weights[i])} for i in range(len(goterms))}


def shards(root, split, merged=False, *, cmap_type="ca", cmap_thresh=10.0):
    if split not in ("train", "valid"):
        raise ValueError("Only training and validation data are allowed")
    files = []
    count = 0
    for folder in ["packed", "swiss-packed"] if merged else ["packed"]:
        path = root / folder
        meta_path = path / "pack_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            actual_type = meta.get("cmap_type", "ca")
            actual_thresh = float(meta.get("cmap_thresh", 10.0))
        else:
            actual_type, actual_thresh = "ca", 10.0
        if actual_type != cmap_type or abs(actual_thresh - float(cmap_thresh)) > 1e-6:
            raise ValueError(
                f"Packed shards in {path} use {actual_type} contacts <= {actual_thresh} A, "
                f"but recipe requested {cmap_type} <= {float(cmap_thresh)} A (re-run prepare)"
            )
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
    if bool(cfg.get("mask_padding", False)) != spec.mask_padding:
        raise ValueError("Checkpoint padding policy differs from the recipe")
    if cfg.get("pilot"):
        raise ValueError("A pilot cannot count as a reproduction")
    if hasattr(spec, "model") and hasattr(spec, "features") and hasattr(spec, "training"):
        target = aspect_config(spec, aspect)
        checks = (
            ("gc_layer", "MultiGraphConv"),
            ("gc_dims", [512, 512, 512]),
            ("fc_dims", RELEASED_FC_DIMS[aspect]),
            ("fc_activation", "relu"),
            ("use_lm", True),
            ("lm_dim", 1024),
            ("cmap_type", "ca"),
            ("pad_len", None),
            ("epochs", 50),
            ("batch_size", 64),
            ("patience", 5),
            ("seed", 42),
            ("class_weights", "none"),
        )
        for key, default in checks:
            if cfg.get(key, default) != target[key]:
                raise ValueError(f"Checkpoint {key} differs from the recipe")
        for key, default in (
            ("cmap_thresh", 10.0),
            ("lr", 0.0002),
            ("dropout", 0.3),
            ("l2_reg", 2e-5),
            ("beta_1", 0.95),
            ("beta_2", 0.99),
        ):
            if abs(float(cfg.get(key, default)) - float(target[key])) > 1e-9:
                raise ValueError(f"Checkpoint {key} differs from the recipe")


def check_prediction(
    dest, aspect, protocol, released, graph_activation="elu", mask_padding=False, *, spec=None
):
    """Reject mixed-up weights before interpreting a GearNet score."""
    import numpy as np

    expected = "released" if released else {"pdb": "PDB-GO", "merged": "PDB-GO+SWISS-MODEL-GO"}[protocol]
    with np.load(dest / (aspect + ".npz")) as data:
        if not released and bool(data.get("mask_padding", False)) != mask_padding:
            raise ValueError("Prediction padding policy differs from the training recipe")
        if spec is not None and "seq_source" in data:
            if str(data["seq_source"]) != spec.features.seq_source:
                raise ValueError("Prediction sequence source differs from the recipe")
        if spec is not None and "cmap_type" in data:
            if (
                str(data["cmap_type"]) != spec.features.cmap_type
                or abs(float(data.get("cmap_thresh", 10.0)) - float(spec.features.cmap_thresh)) > 1e-6
            ):
                raise ValueError("Prediction contact map settings differ from the recipe")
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
            if spec is not None:
                if "gc_layer" in data and str(data["gc_layer"]) != spec.model.gc_layer:
                    raise ValueError("Prediction graph layer differs from the recipe")
                if "gc_dims" in data and data["gc_dims"].tolist() != list(spec.model.gc_dims):
                    raise ValueError("Prediction graph dimensions differ from the recipe")
                if "fc_dims" in data and data["fc_dims"].tolist() != spec.model.fc_dims_for(aspect):
                    raise ValueError("Prediction dense dimensions differ from the recipe")
                if "use_lm" in data and bool(data["use_lm"]) != spec.features.use_lm:
                    raise ValueError("Prediction language-model flag differs from the recipe")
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
    graph_out = (
        model.get_layer("GCNN_concatenate")
        if any(layer.name == "GCNN_concatenate" for layer in model.layers)
        else model.layers[model.layers.index(model.get_layer("SumPooling")) - 1]
    )
    features = graph_out.output
    mask = tf.reduce_sum(seq, axis=-1, keepdims=True)
    masked = tf.keras.layers.Multiply(name="valid_residues")([features, mask])
    pool = model.get_layer("SumPooling")
    x = masked
    for layer in model.layers[model.layers.index(pool) :]:
        x = layer(x)
    return tf.keras.Model(model.inputs, x, name=model.name)
