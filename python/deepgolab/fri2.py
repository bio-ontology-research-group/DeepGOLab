"""DeepFRI2 declarative schema and production retraining with the pinned deepFRI2-trainer backend."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter, model_validator

PUBLISHED_DIAG_FEATS: list[str] = [
    "max",
    "mean",
    "topk_mean",
    "count",
    "argmax_r",
    "topk_std",
    "soft_x",
    "sigma_x",
    "period",
    "freq",
    "freq_amp",
]
PUBLISHED_ANTI_FEATS: list[str] = [
    "max",
    "mean",
    "topk_mean",
    "count",
    "argmax_r",
    "argmax_c",
    "topk_std",
    "soft_x",
    "soft_y",
    "sigma_x",
    "sigma_y",
    "rho",
]

StructFeat = Literal[
    "max",
    "mean",
    "count",
    "topk_mean",
    "topk_std",
    "argmax_r",
    "argmax_c",
    "soft_x",
    "soft_y",
    "sigma_x",
    "sigma_y",
    "rho",
    "period",
    "freq",
    "freq_amp",
    "len_rel",
]
StageName = Literal["sequence", "structure", "fusion"]
PoolingMethod = Literal["attn_light", "mean", "max", "cls"]
LossName = Literal["MCLossDAG", "WeightedFocalLoss", "BCE"]
SelectionMode = Literal["last", "best", "best_strict", "best_min"]
SelectionMetric = Literal["eval_fmax", "eval_loss"]
EvalMetric2 = Literal["cafa.fmax", "cafa.wfmax"]


class _StrictBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DeepFRI2Features(_StrictBlock):
    embed_model: Literal["esm2_t33_650M_UR50D"] = "esm2_t33_650M_UR50D"
    use_embeddings: bool = True
    use_distograms: bool = False
    max_seq_len: int = Field(default=1020, ge=32, le=4096)
    sigma_dist: float = Field(default=10.0, gt=0.0, le=100.0)
    annotation_threshold: PositiveInt = 50
    drop_last_train: bool = False


class DeepFRI2SequenceModel(_StrictBlock):
    kind: Literal["sequence"] = "sequence"
    hidden_dim: PositiveInt = 512
    pooling_method: PoolingMethod = "attn_light"
    attn_hidden: PositiveInt = 64
    attn_temperature: PositiveFloat = 2.0
    exclude_special_tokens: bool = True

    @model_validator(mode="after")
    def _validate_pooling(self) -> DeepFRI2SequenceModel:
        if self.pooling_method != "attn_light" and (
            self.attn_hidden != 64 or float(self.attn_temperature) != 2.0
        ):
            raise ValueError("attn_hidden and attn_temperature apply only when pooling_method='attn_light'")
        if self.pooling_method == "cls" and not self.exclude_special_tokens:
            raise ValueError("exclude_special_tokens=false is invalid when pooling_method='cls'")
        return self


class DeepFRI2StructureModel(_StrictBlock):
    kind: Literal["structure"] = "structure"
    hidden_dim: PositiveInt = 512
    m_diag: PositiveInt = 60
    m_anti: PositiveInt = 60
    num_diag: int = Field(default=30, ge=0)
    num_anti: int = Field(default=30, ge=0)
    diag_stride: PositiveInt = 4
    anti_stride: PositiveInt = 4
    diag_feats: list[StructFeat] = Field(default_factory=lambda: list(PUBLISHED_DIAG_FEATS))
    anti_feats: list[StructFeat] = Field(default_factory=lambda: list(PUBLISHED_ANTI_FEATS))
    peak_thresh: float = 0.5
    topk_k: PositiveInt = 5
    enforce_symmetry_diag: bool = True
    enforce_symmetry_anti: bool = False
    enforce_positivity_diag: bool = False
    enforce_positivity_anti: bool = False
    reparam_zero_diag: bool = True
    use_coverage_weighting: bool = False
    bn1_clamp: PositiveFloat | None = 10.0
    amp_dtype: Literal["bfloat16", "float16"] | None = None
    cudnn_allow_tf32: bool = False

    @model_validator(mode="after")
    def _validate_kernels(self) -> DeepFRI2StructureModel:
        diag_active = self.num_diag > 0 and len(self.diag_feats) > 0
        anti_active = self.num_anti > 0 and len(self.anti_feats) > 0
        if not (diag_active or anti_active):
            raise ValueError("Structure model requires at least one active kernel bank with features")
        for group_name, feats in (("diag_feats", self.diag_feats), ("anti_feats", self.anti_feats)):
            if len(set(feats)) != len(feats):
                raise ValueError(f"Duplicate feature names in {group_name}")
            if "rho" in feats and ("sigma_x" not in feats or "sigma_y" not in feats):
                raise ValueError(f"'rho' in {group_name} requires both 'sigma_x' and 'sigma_y'")
            if "topk_std" in feats and self.topk_k < 2:
                raise ValueError(f"'topk_std' in {group_name} requires topk_k >= 2")
        return self


class DeepFRI2FusionModel(_StrictBlock):
    kind: Literal["fusion"] = "fusion"
    gate_input: Literal["hidden", "pooled"] = "hidden"
    gate_init_bias: float = -3.0
    sequence_branch: DeepFRI2SequenceModel = Field(default_factory=DeepFRI2SequenceModel)
    structure_branch: DeepFRI2StructureModel = Field(default_factory=DeepFRI2StructureModel)


class DeepFRI2Training(_StrictBlock):
    train_on: Literal["train", "train+eval"] = "train+eval"
    epochs: PositiveInt = 20
    batch_size: PositiveInt = 32
    workers: int = Field(default=12, ge=0)
    optimizer: Literal["adam"] = "adam"
    learning_rate: PositiveFloat = 0.0001
    seed: int = 42
    loss: LossName = "MCLossDAG"
    use_class_weights: bool = False
    focal_gamma: PositiveFloat = 2.0
    dag_num_steps: PositiveInt | None = None
    raw_violation_weight: float = Field(default=0.0, ge=0.0)
    raw_violation_margin: float = Field(default=0.0, ge=0.0)
    grad_clip_max_norm: float | None = Field(default=1.0, gt=0.0)
    selection: SelectionMode = "last"
    selection_metric: SelectionMetric = "eval_fmax"
    selection_min_epoch: PositiveInt = 5
    selection_tolerance: float = Field(default=0.002, ge=0.0)
    fmax_max_proteins: PositiveInt = 10000
    pilot_steps: PositiveInt | None = None

    @model_validator(mode="after")
    def _validate_training(self) -> DeepFRI2Training:
        if self.selection != "last" and self.train_on != "train":
            raise ValueError(
                "Checkpoint selection other than 'last' requires train_on='train' so eval is held out"
            )
        if self.selection == "best_min" and self.selection_min_epoch > self.epochs:
            raise ValueError("selection_min_epoch cannot exceed epochs")
        if self.loss != "WeightedFocalLoss" and float(self.focal_gamma) != 2.0:
            raise ValueError("focal_gamma applies only when loss='WeightedFocalLoss'")
        if self.loss != "MCLossDAG" and (
            self.dag_num_steps is not None
            or self.raw_violation_weight > 0.0
            or self.raw_violation_margin > 0.0
        ):
            raise ValueError("DAG loss options apply only when loss='MCLossDAG'")
        return self


class DeepFRI2Inference(_StrictBlock):
    batch_size: PositiveInt = 32
    cafa_min_score: float = Field(default=0.01, gt=0.0, lt=1.0)


class DeepFRI2Evaluation(_StrictBlock):
    metrics: list[EvalMetric2] = Field(
        default_factory=lambda: ["cafa.fmax", "cafa.wfmax"],
        min_length=1,
    )
    exclude_roots: bool = False
    tolerance: PositiveFloat = 0.005
    cafa_cpus: PositiveInt = 2
    without_train_duplicates: bool = True

    @model_validator(mode="after")
    def _validate_metrics(self) -> DeepFRI2Evaluation:
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Duplicate DeepFRI2 evaluation metrics")
        if "cafa.fmax" not in self.metrics:
            raise ValueError("DeepFRI2 evaluation must include 'cafa.fmax'")
        return self


_STAGE_DEFAULTS: dict[str, dict[str, Any]] = {
    "sequence": {
        "use_embeddings": True,
        "use_distograms": False,
        "learning_rate": 0.0001,
        "loss": "MCLossDAG",
        "use_class_weights": False,
    },
    "structure": {
        "use_embeddings": False,
        "use_distograms": True,
        "learning_rate": 0.0002,
        "loss": "WeightedFocalLoss",
        "use_class_weights": True,
    },
    "fusion": {
        "use_embeddings": True,
        "use_distograms": True,
        "learning_rate": 0.0001,
        "loss": "MCLossDAG",
        "use_class_weights": False,
    },
}

_LEGACY_TRAINING_KEYS = (
    "train_on",
    "selection",
    "epochs",
    "workers",
    "seed",
    "batch_size",
    "learning_rate",
)


def normalize_fri2_recipe(raw: object, *, allow_top_override: bool = False) -> object:
    """Normalize legacy flat DeepFRI2 dicts or declarative component blocks."""
    if not isinstance(raw, dict) or raw.get("method") != "deepfri2":
        return raw
    stage = raw.get("stage")
    if stage not in _STAGE_DEFAULTS:
        return raw
    defaults = _STAGE_DEFAULTS[stage]
    data = dict(raw)

    if data.get("features") is not None and not isinstance(data.get("features"), dict):
        return data
    features = dict(data.get("features") or {})
    features.setdefault("use_embeddings", defaults["use_embeddings"])
    features.setdefault("use_distograms", defaults["use_distograms"])
    data["features"] = features

    if data.get("model") is not None and not isinstance(data.get("model"), dict):
        return data
    model = dict(data.get("model") or {})
    model.setdefault("kind", stage)
    data["model"] = model

    if data.get("training") is not None and not isinstance(data.get("training"), dict):
        return data
    training = dict(data.get("training") or {})
    for key in _LEGACY_TRAINING_KEYS:
        if key in data:
            val = data.pop(key)
            if not allow_top_override and key in training and training[key] != val:
                raise ValueError(f"Conflicting {key} at top level and in training.{key}")
            training[key] = val
    training.setdefault("learning_rate", defaults["learning_rate"])
    training.setdefault("loss", defaults["loss"])
    training.setdefault("use_class_weights", defaults["use_class_weights"])
    data["training"] = training
    return data


def validate_fri2_recipe(spec) -> Any:
    """Cross-validate stage, input modalities and kernel geometry."""
    expected = _STAGE_DEFAULTS[spec.stage]
    if spec.model.kind != spec.stage:
        raise ValueError(f"Model block kind {spec.model.kind!r} does not match stage {spec.stage!r}")
    if spec.features.use_embeddings != expected["use_embeddings"]:
        raise ValueError(
            f"Stage {spec.stage!r} requires features.use_embeddings={expected['use_embeddings']}"
        )
    if spec.features.use_distograms != expected["use_distograms"]:
        raise ValueError(
            f"Stage {spec.stage!r} requires features.use_distograms={expected['use_distograms']}"
        )
    struct = (
        spec.model
        if spec.stage == "structure"
        else (spec.model.structure_branch if spec.stage == "fusion" else None)
    )
    if struct is not None:
        if struct.num_diag > 0 and struct.m_diag > spec.features.max_seq_len:
            raise ValueError("Structure kernel size m_diag cannot exceed features.max_seq_len")
        if struct.num_anti > 0 and struct.m_anti > spec.features.max_seq_len:
            raise ValueError("Structure kernel size m_anti cannot exceed features.max_seq_len")
    return spec


class _ParsedFRI2(_StrictBlock):
    benchmark: str | None = None
    method: Literal["deepfri2"] = "deepfri2"
    stage: StageName
    features: DeepFRI2Features
    model: Annotated[
        DeepFRI2SequenceModel | DeepFRI2StructureModel | DeepFRI2FusionModel,
        Field(discriminator="kind"),
    ]
    training: DeepFRI2Training
    inference: DeepFRI2Inference = Field(default_factory=DeepFRI2Inference)
    evaluation: DeepFRI2Evaluation = Field(default_factory=DeepFRI2Evaluation)

    @model_validator(mode="before")
    @classmethod
    def _norm(cls, raw: object) -> object:
        return normalize_fri2_recipe(raw, allow_top_override=True)

    @model_validator(mode="after")
    def _check(self) -> _ParsedFRI2:
        return validate_fri2_recipe(self)


_PARSED_ADAPTER = TypeAdapter(_ParsedFRI2)


def parse_fri2_recipe(recipe: dict[str, Any]) -> _ParsedFRI2:
    payload = dict(recipe)
    payload.setdefault("method", "deepfri2")
    return _PARSED_ADAPTER.validate_python(payload)


def canonical_fit_config(recipe: dict[str, Any]) -> dict[str, Any]:
    """Normalize saved legacy or declarative v2 recipes to their fit-defining parameters."""
    parsed = parse_fri2_recipe(recipe)
    training = parsed.training.model_dump(exclude={"workers", "pilot_steps"})
    return {
        "method": "deepfri2",
        "stage": parsed.stage,
        "features": parsed.features.model_dump(),
        "model": parsed.model.model_dump(),
        "training": training,
    }


def validate_fri2_released(spec) -> None:
    """Guard --released replay against silently ignoring edited sequence model/training choices."""
    if spec.stage != "sequence":
        raise ValueError("Released replay requires the sequence recipe")
    baseline = parse_fri2_recipe({"method": "deepfri2", "stage": "sequence"})
    if (
        spec.features.model_dump(exclude={"drop_last_train", "sigma_dist"})
        != baseline.features.model_dump(exclude={"drop_last_train", "sigma_dist"})
        or spec.model.model_dump() != baseline.model.model_dump()
        or spec.training.model_dump(exclude={"workers", "pilot_steps"})
        != baseline.training.model_dump(exclude={"workers", "pilot_steps"})
    ):
        raise ValueError(
            "Released DeepFRI2 sequence weights are frozen to the published architecture and training fit; "
            "run without --released to train or evaluate custom variants"
        )


def trainer_digest(root: Path) -> str:
    """Bind the model, loader, loss, loop and merged upstream settings to one revision."""
    digest = hashlib.sha256()
    for f in sorted([*root.glob("src/deepfri2_trainer/**/*.py"), *root.glob("configs/*.yaml")]):
        digest.update(f.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(f.read_bytes()).digest())
    return digest.hexdigest()


def _seq_model_dict(spec: DeepFRI2SequenceModel) -> dict[str, Any]:
    return {
        "hidden_dim": spec.hidden_dim,
        "pooling_method": spec.pooling_method,
        "attn_hidden": spec.attn_hidden,
        "attn_temperature": float(spec.attn_temperature),
        "exclude_special_tokens": spec.exclude_special_tokens,
    }


def _struct_model_dict(spec: DeepFRI2StructureModel) -> dict[str, Any]:
    return {
        "hidden_dim": spec.hidden_dim,
        "m_diag": spec.m_diag,
        "m_anti": spec.m_anti,
        "num_diag": spec.num_diag,
        "num_anti": spec.num_anti,
        "diag_stride": spec.diag_stride,
        "anti_stride": spec.anti_stride,
        "diag_feats": list(spec.diag_feats),
        "anti_feats": list(spec.anti_feats),
        "peak_thresh": float(spec.peak_thresh),
        "topk_k": spec.topk_k,
        "enforce_symmetry_diag": spec.enforce_symmetry_diag,
        "enforce_symmetry_anti": spec.enforce_symmetry_anti,
        "enforce_positivity_diag": spec.enforce_positivity_diag,
        "enforce_positivity_anti": spec.enforce_positivity_anti,
        "reparam_zero_diag_for_diag_kernels": spec.reparam_zero_diag,
        "use_coverage_weighting": spec.use_coverage_weighting,
        "bn1_clamp": None if spec.bn1_clamp is None else float(spec.bn1_clamp),
        "amp_dtype": spec.amp_dtype,
        "cudnn_allow_tf32": spec.cudnn_allow_tf32,
    }


def trainer_overrides(parsed: _ParsedFRI2) -> dict[str, Any]:
    """Build deepFRI2-trainer load_config overrides from a validated declarative recipe."""
    t = parsed.training
    if t.loss == "WeightedFocalLoss":
        loss_block: dict[str, Any] = {"name": None, "kwargs": {"gamma": float(t.focal_gamma)}}
    elif t.loss == "MCLossDAG":
        kwargs: dict[str, Any] = {
            "raw_violation_weight": float(t.raw_violation_weight),
            "raw_violation_margin": float(t.raw_violation_margin),
        }
        if t.dag_num_steps is not None:
            kwargs["num_steps"] = int(t.dag_num_steps)
        loss_block = {"name": "MCLossDAG", "kwargs": kwargs}
    else:
        loss_block = {"name": "BCE", "kwargs": {}}

    overrides: dict[str, Any] = {
        "data": {
            "num_workers": t.workers,
            "batch_size": t.batch_size,
            "max_seq_len": parsed.features.max_seq_len,
            "sigma_dist": float(parsed.features.sigma_dist),
            "annotation_threshold": parsed.features.annotation_threshold,
            "drop_last_train": parsed.features.drop_last_train,
        },
        "training": {
            "num_epochs": t.epochs,
            "learning_rate": float(t.learning_rate),
            "seed": t.seed,
            "selection": t.selection,
            "selection_metric": t.selection_metric,
            "selection_min_epoch": t.selection_min_epoch,
            "selection_tolerance": float(t.selection_tolerance),
            "fmax_max_proteins": t.fmax_max_proteins,
            "grad_clip_max_norm": None if t.grad_clip_max_norm is None else float(t.grad_clip_max_norm),
            "use_class_weights": t.use_class_weights,
            "loss": loss_block,
        },
    }
    if parsed.stage == "sequence":
        assert isinstance(parsed.model, DeepFRI2SequenceModel)
        overrides["model"] = _seq_model_dict(parsed.model)
    elif parsed.stage == "structure":
        assert isinstance(parsed.model, DeepFRI2StructureModel)
        overrides["model"] = _struct_model_dict(parsed.model)
    else:
        assert isinstance(parsed.model, DeepFRI2FusionModel)
        overrides["model"] = {
            "gate_input": parsed.model.gate_input,
            "gate_init_bias": float(parsed.model.gate_init_bias),
        }
        overrides["sequence_model"] = _seq_model_dict(parsed.model.sequence_branch)
        overrides["structure_model"] = _struct_model_dict(parsed.model.structure_branch)
    return overrides


def _ensure_wandb_stub() -> None:
    import importlib.util
    import types

    if "wandb" not in sys.modules and importlib.util.find_spec("wandb") is None:
        stub = types.ModuleType("wandb")
        stub.run = None
        sys.modules["wandb"] = stub


def construct_model(cfg, parsed: _ParsedFRI2, num_labels: int, emb_size: int, device: str, go_terms=None):
    """Build the PyTorch model, forwarding declarative knobs omitted by upstream load_model."""
    import torch

    _ensure_wandb_stub()
    from deepfri2_trainer import model as model_defs
    from deepfri2_trainer.load_model import apply_backend_settings, build_model, label_rows, load_weights

    seq_spec = (
        parsed.model
        if isinstance(parsed.model, DeepFRI2SequenceModel)
        else (parsed.model.sequence_branch if isinstance(parsed.model, DeepFRI2FusionModel) else None)
    )
    struct_spec = (
        parsed.model
        if isinstance(parsed.model, DeepFRI2StructureModel)
        else (parsed.model.structure_branch if isinstance(parsed.model, DeepFRI2FusionModel) else None)
    )
    needs_custom_seq = seq_spec is not None and not seq_spec.exclude_special_tokens
    needs_custom_struct = struct_spec is not None and (
        not struct_spec.reparam_zero_diag or struct_spec.use_coverage_weighting
    )
    if not (needs_custom_seq or needs_custom_struct):
        return build_model(cfg, num_labels, emb_size, device, go_terms=go_terms)

    apply_backend_settings(cfg)

    def _make_seq():
        assert seq_spec is not None
        return model_defs.SequenceAnalyzer(
            num_labels=num_labels,
            hidden_dim=int(seq_spec.hidden_dim),
            pooling_method=str(seq_spec.pooling_method),
            emb_size=emb_size,
            exclude_special_tokens=bool(seq_spec.exclude_special_tokens),
            attn_hidden=int(seq_spec.attn_hidden),
            attn_temperature=float(seq_spec.attn_temperature),
        )

    def _make_struct():
        assert struct_spec is not None
        amp_dtype = getattr(torch, struct_spec.amp_dtype) if struct_spec.amp_dtype else None
        net = model_defs.StructuralProber(
            num_labels=num_labels,
            arch_to_size_diag={f"diag_{i}": struct_spec.m_diag for i in range(1, struct_spec.num_diag + 1)},
            arch_to_size_anti={f"anti_{i}": struct_spec.m_anti for i in range(1, struct_spec.num_anti + 1)},
            canonical_diag_ms=struct_spec.m_diag,
            diag_stride=struct_spec.diag_stride,
            canonical_anti_ms=struct_spec.m_anti,
            anti_stride=struct_spec.anti_stride,
            diag_feats=tuple(struct_spec.diag_feats),
            anti_feats=tuple(struct_spec.anti_feats),
            peak_thresh=float(struct_spec.peak_thresh),
            topk_k=struct_spec.topk_k,
            frozen_kernels=False,
            amp_dtype=amp_dtype,
            enforce_symmetry_diag=struct_spec.enforce_symmetry_diag,
            enforce_symmetry_anti=struct_spec.enforce_symmetry_anti,
            enforce_positivity_diag=struct_spec.enforce_positivity_diag,
            enforce_positivity_anti=struct_spec.enforce_positivity_anti,
            reparam_zero_diag_for_diag_kernels=struct_spec.reparam_zero_diag,
            use_coverage_weighting=struct_spec.use_coverage_weighting,
            hidden_dim_in=struct_spec.hidden_dim,
            hidden_dim_out=struct_spec.hidden_dim,
        )
        net.bn1_clamp = None if struct_spec.bn1_clamp is None else float(struct_spec.bn1_clamp)
        return net

    if parsed.stage == "sequence":
        return _make_seq().to(device=device)
    if parsed.stage == "structure":
        return _make_struct().to(device=device)
    assert isinstance(parsed.model, DeepFRI2FusionModel)
    struct_net = _make_struct()
    seq_net = _make_seq()
    refs = cfg.weights
    rows = label_rows(cfg, go_terms)
    load_weights(struct_net, cfg.resolve_weights(refs["structure"], "structure"), rows=rows)
    load_weights(seq_net, cfg.resolve_weights(refs["sequence"], "sequence"), rows=rows)
    return model_defs.FusionModel(
        structure_model=struct_net,
        esm_model=seq_net,
        gate_input=parsed.model.gate_input,
        gate_init_bias=float(parsed.model.gate_init_bias),
    ).to(device=device)


def construct_optimizer_and_loss(model, cfg, parsed: _ParsedFRI2, targets, device: str):
    """Build Adam optimizer and configured loss, supporting custom focal gamma."""
    import torch
    from deepfri2_trainer.train import build_loss_kwargs
    from deepfri2_trainer.utils.losses import WeightedFocalLoss
    from deepfri2_trainer.utils.training import initialize_training

    t = parsed.training
    if t.loss == "WeightedFocalLoss" and float(t.focal_gamma) != 2.0:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(t.learning_rate))
        weights = targets.weights if t.use_class_weights else None
        loss_fn = WeightedFocalLoss(alpha=weights, gamma=float(t.focal_gamma), device=device)
        return optimizer, loss_fn
    return initialize_training(
        model,
        float(t.learning_rate),
        **build_loss_kwargs(cfg, targets, device),
    )


def training_loaders(cfg, targets):
    """Build only the published training partition when the test structures are unavailable."""
    from types import SimpleNamespace

    from deepfri2_trainer.utils.dataloader import DeepFRIDataset, create_data_loaders, get_data_config
    from torch.utils.data import ConcatDataset, DataLoader

    config = get_data_config(cfg.dataset_for("trainval"), cfg.datasets_dir)
    data = DeepFRIDataset(
        config["data_path"],
        targets.protein_vectors,
        emb_size=config["emb_size"],
        unfix_type="AFDB_v4",
        use_embeddings=cfg.use_embeddings,
        use_distograms=cfg.use_distograms,
        MAX_SEQ_LEN=int(cfg.data["max_seq_len"]),
        sigma_dist=float(cfg.data["sigma_dist"]),
    )
    drop_last = bool(cfg.data.get("drop_last_train", False))
    kwargs = dict(batch_size=cfg.data["batch_size"], num_workers=cfg.data["num_workers"])
    train, valid = create_data_loaders(data, cfg.split_dir, seed=cfg.seed, drop_last=drop_last, **kwargs)
    if cfg.train_on == "train+eval":
        fit_loader = DataLoader(
            ConcatDataset([train.dataset, valid.dataset]),
            shuffle=True,
            drop_last=drop_last,
            **kwargs,
            pin_memory=True,
            collate_fn=train.collate_fn,
            generator=train.generator,
            worker_init_fn=train.worker_init_fn,
        )
    else:
        fit_loader = train
    return SimpleNamespace(train=fit_loader, eval=valid, test=None, emb_size=data.emb_size)


def test_available(cfg):
    """CAZy is a separate benchmark. GO testing requires only its own features."""
    if not cfg.use_distograms:
        return True
    return (cfg.datasets_dir / cfg.dataset_for("testset") / "distograms.idx").is_file()


def component_dir(root, catalogue_root, component, aspect):
    """Select both fusion inputs from the same workflow, with no implicit fallback."""
    if catalogue_root is not None:
        return catalogue_root / f"deepfri2-{component}" / aspect.lower()
    return root / "branches" / component / aspect.lower()


def _ensure_trainer_runtime(trainer: Path) -> None:
    _ensure_wandb_stub()
    src = str(trainer / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def load_inputs(root, aspect, recipe, catalogue_root=None):
    parsed = parse_fri2_recipe(recipe)
    trainer = root / "trainer"
    if trainer_digest(trainer) != "3efcca2240c0e9fe6d28f50efe09cf7629cec6002988bea9af4d07e96b83c57d":
        raise ValueError("Expected deepFRI2-trainer 9edc355 source and configs")
    _ensure_trainer_runtime(trainer)
    from deepfri2_trainer.config import load_config
    from deepfri2_trainer.data import build_loaders, load_targets
    from deepfri2_trainer.utils.dataloader import create_test_loader

    os.environ["DEEPFRI2_SOURCE_DATA"] = str(root / "data/source_data/training")
    os.environ["DEEPFRI2_FRIDATA"] = str(root / "fridata")
    cfg = load_config(
        parsed.stage,
        aspect,
        parsed.training.train_on,
        trainer / "configs",
        overrides=trainer_overrides(parsed),
    )
    if not (cfg.target_matrix_dir / "go_indices.pkl").is_file():
        raise ValueError(
            f"Target matrix {cfg.params} is unavailable in {cfg.target_matrix_dir} "
            "(the published DeepFRI2 archive ships annotation_threshold=50)"
        )
    targets = load_targets(cfg)
    if cfg.model_type == "fusion":
        assert isinstance(parsed.model, DeepFRI2FusionModel)
        # Use the two corresponding completed fits, never an implicit released fallback.
        refs = {}
        expected_branches = {
            "sequence": parsed.model.sequence_branch.model_dump(),
            "structure": parsed.model.structure_branch.model_dump(),
        }
        for component in ("sequence", "structure"):
            folder = component_dir(root, catalogue_root, component, aspect)
            reference = folder / "model.pth"
            metadata = json.loads((folder / "model.json").read_text())
            branch_fit = canonical_fit_config(metadata["recipe"])
            if (
                metadata["terms"] != targets.go_terms
                or metadata["aspect"] != aspect
                or branch_fit["stage"] != component
                or branch_fit["model"] != expected_branches[component]
                or branch_fit["features"]["annotation_threshold"] != parsed.features.annotation_threshold
                or branch_fit["features"]["max_seq_len"] != parsed.features.max_seq_len
                or hashlib.sha256(reference.read_bytes()).hexdigest() != metadata["sha256"]
            ):
                raise ValueError(f"Invalid {component} branch")
            if (
                component == "structure"
                and abs(float(branch_fit["features"]["sigma_dist"]) - float(parsed.features.sigma_dist))
                > 1e-6
            ):
                raise ValueError("Invalid structure branch: sigma_dist mismatch")
            refs[component] = str(reference)
        cfg.raw["weights"] = {aspect: refs}
    can_test = test_available(cfg)
    if can_test:
        from dataclasses import replace

        loaders = build_loaders(cfg, replace(targets, protein_vectors_cazy=None))
        if parsed.inference.batch_size != parsed.training.batch_size and loaders.test is not None:
            loaders = replace(
                loaders,
                test=create_test_loader(
                    loaders.test.dataset,
                    batch_size=parsed.inference.batch_size,
                    num_workers=parsed.training.workers,
                    seed=cfg.seed,
                ),
            )
    else:
        loaders = training_loaders(cfg, targets)
    stage = root / "stage" if (root / "stage/inputs.json").exists() else root
    terms = json.loads((stage / "params" / aspect / "terms.json").read_text())
    if targets.go_indices != {term: i for i, term in enumerate(terms)} or targets.go_terms != terms:
        raise ValueError("Released ontology columns differ from the training targets")
    test_ids = set(json.loads((stage / "inputs.json").read_text()))
    expected = test_ids.intersection(targets.protein_vectors_test)
    observed = {p.removesuffix("_A") for p in loaders.test.dataset.protein_ids} if can_test else expected
    if not expected or observed != expected or observed.intersection(targets.protein_vectors):
        raise ValueError("Incorrect test set or accession overlap")
    if cfg.train_on == "train+eval":
        train, valid = loaders.train.dataset.datasets
    else:
        train, valid = loaders.train.dataset, loaders.eval.dataset
    if set(train.protein_ids) & set(valid.protein_ids) or len(train) + len(valid) != len(
        targets.protein_vectors
    ):
        raise ValueError("Incomplete production split")
    return cfg, targets, loaders


def training_device(stage, check):
    if check:
        return "cpu"
    device = os.environ.get("PROTFUNC_FRI2_DEVICE", "cuda")
    if device not in ("cpu", "cuda") or (device == "cpu" and stage != "sequence"):
        raise ValueError("CPU training is supported only for the sequence model")
    return device


def run(root, out, aspect, recipe, *, check=False, pilot=False, catalogue_root=None):
    import numpy as np
    import torch

    parsed = parse_fri2_recipe(recipe)
    fit_sig = canonical_fit_config(recipe)
    cfg, targets, loaders = load_inputs(root, aspect, recipe, catalogue_root)
    from deepfri2_trainer.config import SELECTION_METRICS
    from deepfri2_trainer.pipeline import select_epoch
    from deepfri2_trainer.utils.losses import DAGPropagator
    from deepfri2_trainer.utils.training import (
        calculate_fmax,
        evaluate_model,
        process_batch,
        seed_everything,
        train_epoch,
    )

    print(
        aspect,
        len(loaders.train.dataset),
        len(loaders.test.dataset) if loaders.test else "no test structures",
        targets.num_labels,
        flush=True,
    )
    seed_everything(cfg.seed)
    device = training_device(parsed.stage, check)
    print("Training device" if not check else "Check device", device, flush=True)
    model = construct_model(
        cfg, parsed, targets.num_labels, loaders.emb_size, device, go_terms=targets.go_terms
    )
    optimizer, loss = construct_optimizer_and_loss(model, cfg, parsed, targets, device)
    if check:
        with torch.no_grad():
            batch = next(iter(loaders.eval))
            x, d, y, mask = process_batch(batch, device, cfg.use_embeddings, cfg.use_distograms)
            if not torch.isfinite(loss(model.eval()(x, d, mask), y)):
                raise ValueError("Nonfinite validation batch")
        return
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "epoch.pt"
    start = 0
    history: list[dict[str, Any]] = []
    best_record: dict[str, Any] = {}
    best_state: dict[str, Any] | None = None
    if pilot and checkpoint.exists():
        raise ValueError("Run the pilot in a new directory")
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            canonical_fit_config(state["recipe"]) != fit_sig
            or state["aspect"] != aspect
            or state["terms"] != targets.go_terms
        ):
            raise ValueError("Checkpoint belongs to a different experiment")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        loaders.train.generator.set_state(state["shuffle"])
        if state.get("device", "cuda") != device:
            raise ValueError("Cannot resume on a different device")
        if device == "cuda":
            torch.cuda.set_rng_state(state["rng"])
        else:
            torch.set_rng_state(state["rng"])
        start = state["epoch"]
        history = list(state.get("history", []))
        best_record = dict(state.get("best_record", {}))
        best_state = state.get("best_model")
    total_epochs = parsed.training.epochs
    stop = int(os.environ.get("PROTFUNC_FRI2_STOP_EPOCH", total_epochs))
    if not 1 <= stop <= total_epochs:
        raise ValueError("Stop epoch is outside this experiment")
    pilot_cap = parsed.training.pilot_steps or (900 if parsed.stage == "structure" else 300)
    track_eval = cfg.selection != "last"
    propagator = DAGPropagator(targets.adjacency) if track_eval else None
    metric_key, higher_is_better = SELECTION_METRICS[cfg.selection_metric]
    min_epoch = cfg.selection_min_epoch if cfg.selection == "best_min" else 1

    for epoch in range(start, stop):
        value, _, _ = train_epoch(
            model,
            loaders.train,
            optimizer,
            loss,
            device,
            cfg.use_embeddings,
            cfg.use_distograms,
            max_steps_per_epoch=pilot_cap if pilot else None,
            grad_clip_max_norm=cfg.training["grad_clip_max_norm"],
        )
        print("epoch", epoch + 1, "loss", value, flush=True)
        if not np.isfinite(value):
            raise ValueError("Nonfinite training loss")
        if pilot:
            return
        if track_eval:
            eval_loss, eval_logits, eval_targets = evaluate_model(
                model,
                loaders.eval,
                loss,
                device,
                cfg.use_embeddings,
                cfg.use_distograms,
            )
            if not np.isfinite(eval_loss):
                raise ValueError("Nonfinite evaluation loss")
            eval_fmax, eval_tau = calculate_fmax(
                eval_logits,
                eval_targets,
                propagate=propagator,
                max_proteins=parsed.training.fmax_max_proteins,
            )
            rec = {
                "epoch": epoch + 1,
                "train_loss": float(value),
                "eval_loss": float(eval_loss),
                "eval_fmax": float(eval_fmax),
                "eval_fmax_threshold": float(eval_tau),
            }
            history.append(rec)
            if rec["epoch"] >= min_epoch and (
                not best_record
                or (
                    rec[metric_key] > best_record[metric_key]
                    if higher_is_better
                    else rec[metric_key] < best_record[metric_key]
                )
            ):
                best_record = dict(rec)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        payload: dict[str, Any] = dict(
            epoch=epoch + 1,
            recipe=recipe,
            aspect=aspect,
            terms=targets.go_terms,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            shuffle=loaders.train.generator.get_state(),
            device=device,
            rng=torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state(),
        )
        if track_eval:
            payload["history"] = history
            payload["best_record"] = best_record
            payload["best_model"] = best_state
        torch.save(payload, out / "next.pt")
        os.replace(out / "next.pt", checkpoint)
    if max(start, stop) < total_epochs:
        print("Paused at epoch", max(start, stop), flush=True)
        return {"paused_epoch": max(start, stop)}
    selected_epoch = total_epochs
    if track_eval:
        chosen, kind = select_epoch(
            history,
            cfg.selection,
            cfg.selection_metric,
            float(parsed.training.selection_tolerance),
            cfg.selection_min_epoch,
        )
        selected_epoch = int(chosen["epoch"])
        if kind == "best" and best_state is not None:
            model.load_state_dict(best_state)
    torch.save(model.state_dict(), out / "model.pth")
    metadata = dict(
        device=device,
        terms=targets.go_terms,
        aspect=aspect,
        recipe=recipe,
        selected_epoch=selected_epoch,
        sha256=hashlib.sha256((out / "model.pth").read_bytes()).hexdigest(),
    )
    (out / "model.json").write_text(json.dumps(metadata, indent=2))
    if loaders.test is None:
        print("Weights saved. Test distograms are unavailable. No comparison was made.")
        return
    if catalogue_root is None:
        write_predictions(out, cfg, targets, loaders, model, device, metadata)


def check_predictions(out, aspect, recipe):
    """Do not score stale predictions from a different seed, stage or fit."""
    import numpy as np

    expected_fit = canonical_fit_config(recipe)
    with np.load(out / "predictions.npz") as data:
        saved_recipe = json.loads(str(data["recipe"]))
        if str(data["aspect"]) != aspect or canonical_fit_config(saved_recipe) != expected_fit:
            raise ValueError("DeepFRI2 predictions belong to another recipe or aspect")
        if "weights_sha256" in data:
            metadata = json.loads((out / "model.json").read_text())
            if metadata["sha256"] != str(data["weights_sha256"]):
                raise ValueError("Predictions differ from the selected fit")


def predict(root, out, aspect, recipe, *, catalogue_root=None):
    """Reopen a completed model on CPU, including fits saved before test features arrived."""
    import torch

    parsed = parse_fri2_recipe(recipe)
    expected_fit = canonical_fit_config(recipe)
    metadata = json.loads((out / "model.json").read_text())
    path = out / "model.pth"
    if metadata["aspect"] != aspect or canonical_fit_config(metadata["recipe"]) != expected_fit:
        raise ValueError("DeepFRI2 weights belong to another recipe or aspect")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError("DeepFRI2 weights changed")
    cfg, targets, loaders = load_inputs(root, aspect, recipe, catalogue_root)
    if loaders.test is None:
        raise ValueError("Missing original AF3 test distograms")
    if metadata["terms"] != targets.go_terms:
        raise ValueError("DeepFRI2 label order changed")
    model = construct_model(
        cfg, parsed, targets.num_labels, loaders.emb_size, "cpu", go_terms=targets.go_terms
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    write_predictions(out, cfg, targets, loaders, model, "cpu", dict(metadata, recipe=recipe))


def write_predictions(out, cfg, targets, loaders, model, device, metadata):
    import numpy as np
    import torch
    from deepfri2_trainer.utils.training import process_batch

    ids, rows = [], []
    with torch.inference_mode():
        model.eval()
        for batch in loaders.test:
            x, d, _, mask = process_batch(batch, device, cfg.use_embeddings, cfg.use_distograms)
            rows.append(model(x, d, mask).sigmoid().cpu().numpy())
            ids.extend(p.removesuffix("_A") for p in batch[0])
    np.savez(
        out / "predictions.npz",
        ids=ids,
        terms=targets.go_terms,
        scores=np.concatenate(rows),
        aspect=metadata["aspect"],
        recipe=json.dumps(metadata["recipe"], sort_keys=True),
        weights_sha256=metadata["sha256"],
    )
