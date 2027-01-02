"""Validate declarative TALE/TALE+ and PU-GO configurations and maintain legacy archive compatibility."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

PU_LOSSES = ("pu_ranking_multi", "pu_ranking", "pu", "bce", "weighted_bce", "focal", "asl")
PU_OPTIMIZERS = ("adam", "adamw", "keras_adam", "sgd")
PU_SCHEDULERS = ("cyclic", "constant")
PU_SELECTION = ("pooled_fmax", "val_loss")
PU_PROPAGATION = ("raw_mean", "mean_then_propagate", "propagate_then_mean")

TALE_OPTIMIZERS = ("keras_adam", "adam", "adamw", "sgd")


class PUFeaturizerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal["view"] = "view"
    view: str = "embedding:esm2_t48_15B"
    shape: list[PositiveInt] = Field(default_factory=lambda: [5120], min_length=1, max_length=1)


class PUEncoderSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal["mlp"] = "mlp"
    hidden: PositiveInt | list[PositiveInt] = 2048
    residual: bool = True
    norm: Literal["layer", "batch"] | None = "layer"
    dropout: float = Field(default=0.5, ge=0.0, lt=1.0)
    activation: Literal["relu", "gelu", "silu", "tanh", "leaky_relu"] = "relu"


class PUNetworkSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    featurizer: PUFeaturizerSpec = Field(default_factory=PUFeaturizerSpec)
    encoder: PUEncoderSpec = Field(default_factory=PUEncoderSpec)
    scorer: Literal["flat"] = "flat"


class PUAspectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    terms: PositiveInt
    batch_size: PositiveInt
    prior: float = Field(gt=0.0, le=1.0)
    margin_factor: float = Field(ge=0.0)
    max_lr: PositiveFloat
    min_lr_factor: float = Field(gt=0.0, le=1.0)


class PUConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    benchmark: str | None = None
    members: list[PositiveInt] = Field(min_length=1)
    network: PUNetworkSpec
    aspects: dict[Literal["mf", "cc", "bp"], PUAspectSpec]
    loss: Literal["pu_ranking_multi", "pu_ranking", "pu", "bce", "weighted_bce", "focal", "asl"] = (
        "pu_ranking_multi"
    )
    baseline: (
        Literal["pu_ranking_multi", "pu_ranking", "pu", "bce", "weighted_bce", "focal", "asl"] | None
    ) = "bce"
    epochs: PositiveInt = 256
    patience: PositiveInt = 5
    cycle_up_epochs: PositiveInt = 2
    optimizer: Literal["adam", "adamw", "keras_adam", "sgd"] = "adam"
    adam_eps: PositiveFloat = 1e-8
    weight_decay: float = Field(default=0.0, ge=0.0)
    scheduler: Literal["cyclic", "constant"] = "cyclic"
    selection_metric: Literal["pooled_fmax", "val_loss"] = "pooled_fmax"
    score_floor: float = Field(default=0.01, ge=0.0, lt=1.0)
    propagation_mode: Literal["raw_mean", "mean_then_propagate", "propagate_then_mean"] = "raw_mean"

    @model_validator(mode="after")
    def _check_members_and_arms(self):
        if len(set(self.members)) != len(self.members):
            raise ValueError("PU-GO ensemble member IDs must be distinct")
        if self.baseline == self.loss:
            raise ValueError("PU-GO baseline arm must differ from primary loss (or be null)")
        if set(self.aspects) != {"mf", "cc", "bp"}:
            raise ValueError("PU-GO aspects must define mf, cc and bp")
        return self


class TaleAspectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    batch_size: PositiveInt
    regular_lambda: list[float] = Field(min_length=1)
    network_weight: float = Field(ge=0.0, le=1.0)
    eligible_sha256: str | None = None
    member_epochs: list[PositiveInt] | None = None

    @model_validator(mode="after")
    def _check_lambdas_and_epochs(self):
        if any(x < 0.0 for x in self.regular_lambda):
            raise ValueError("TALE regular_lambda values must be nonnegative")
        if self.member_epochs is not None and len(self.member_epochs) != len(self.regular_lambda):
            raise ValueError("member_epochs length must match regular_lambda length")
        return self


class TaleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    benchmark: str | None = None
    name: str = "tale_ours"
    seed: int = 20261227
    epochs: PositiveInt = 100
    learning_rate: PositiveFloat = 0.001
    optimizer: Literal["keras_adam", "adam", "adamw", "sgd"] = "keras_adam"
    adam_eps: PositiveFloat = 1e-8
    weight_decay: float = Field(default=0.0, ge=0.0)
    length: PositiveInt = 1000
    vocab_size: int = Field(default=26, ge=21, le=32)
    hidden_size: PositiveInt = 64
    num_hidden_layers: PositiveInt = 6
    num_heads: PositiveInt = 2
    filter_size: PositiveInt = 64
    joint_similarity_kernel_size: PositiveInt = 10
    joint_similarity_filter_size: PositiveInt = 10
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    attention_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    layer_postprocess_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    relu_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    label_embed: bool = True
    allow_ffn_pad: bool = True
    bce_epsilon: float | None = Field(default=None, gt=0.0, lt=0.5)
    filter_training: Literal["none", "standard_residues_max_length"] | None = None
    inference_window: Literal["first", "center"] = "first"
    diamond_threads: PositiveInt = 4
    aspects: dict[Literal["mf", "cc", "bp"], TaleAspectSpec]

    @model_validator(mode="after")
    def _check_architecture(self):
        if self.hidden_size < 2 or self.hidden_size % 2 != 0:
            raise ValueError("hidden_size must be an even integer >= 2")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not self.label_embed:
            if self.hidden_size % 8 != 0 or self.length % 8 != 0:
                raise ValueError("label_embed=False requires hidden_size and length divisible by 8")
        if set(self.aspects) != {"mf", "cc", "bp"}:
            raise ValueError("TALE aspects must define mf, cc and bp")
        n_members = {len(a.regular_lambda) for a in self.aspects.values()}
        if len(n_members) != 1:
            raise ValueError("All TALE aspects must declare the same number of ensemble members")
        for aspect, spec in self.aspects.items():
            if self.filter_training == "none" and spec.eligible_sha256 is not None:
                raise ValueError(f"Aspect {aspect} sets eligible_sha256 while filter_training='none'")
        return self

    @property
    def num_members(self) -> int:
        return len(next(iter(self.aspects.values())).regular_lambda)


LEGACY_PUGO_DEFAULTS = {
    "optimizer": "adam",
    "adam_eps": 1e-8,
    "weight_decay": 0.0,
    "scheduler": "cyclic",
    "selection_metric": "pooled_fmax",
    "score_floor": 0.01,
    "propagation_mode": "raw_mean",
}

LEGACY_PUGO_FEATS = {"name": "view", "view": "embedding:esm2_t48_15B", "shape": [5120]}
LEGACY_PUGO_ENC_DEFAULTS = {"activation": "relu"}


def normalize_pugo_dict(cfg: dict) -> dict:
    """Validate a PU-GO dictionary and strip default-valued newer fields when comparing to legacy archives."""
    if not isinstance(cfg, dict):
        raise ValueError("Invalid PU-GO configuration")
    raw = dict(cfg)
    if isinstance(raw.get("members"), int) and not isinstance(raw.get("members"), bool):
        if raw["members"] < 1:
            raise ValueError("PU-GO members must be >= 1")
        raw["members"] = list(range(1, raw["members"] + 1))
    parsed = PUConfig.model_validate(raw)
    dumped = parsed.model_dump(exclude_none=True)
    return _strip_pugo_defaults_for_comparison(dumped)


def _strip_pugo_defaults_for_comparison(d: dict) -> dict:
    out = {k: v for k, v in d.items() if not (k in LEGACY_PUGO_DEFAULTS and v == LEGACY_PUGO_DEFAULTS[k])}
    if "network" in out and isinstance(out["network"], dict):
        net = dict(out["network"])
        if "encoder" in net and isinstance(net["encoder"], dict):
            enc = {
                k: v
                for k, v in net["encoder"].items()
                if not (k in LEGACY_PUGO_ENC_DEFAULTS and v == LEGACY_PUGO_ENC_DEFAULTS[k])
            }
            net["encoder"] = enc
        out["network"] = net
    return out


def validate_config(saved, recipe):
    """Verify saved PU-GO metadata against the active recipe, supporting legacy pre-benchmark archives."""
    if not isinstance(saved, dict) or not isinstance(recipe, dict):
        raise ValueError("Invalid PU-GO benchmark")
    if saved == recipe:
        return recipe
    # Validate recipe structure strictly when full PU-GO config keys are present
    if "network" in recipe and "aspects" in recipe:
        PUConfig.model_validate(
            {
                **recipe,
                "members": (
                    list(range(1, recipe["members"] + 1))
                    if isinstance(recipe.get("members"), int) and not isinstance(recipe.get("members"), bool)
                    else recipe.get("members")
                ),
            }
        )
    saved_clean = _strip_pugo_defaults_for_comparison(saved)
    recipe_clean = _strip_pugo_defaults_for_comparison(recipe)
    if saved_clean == recipe_clean:
        return recipe
    if "benchmark" not in saved_clean:
        if recipe_clean.get("benchmark") != "pugo-similarity":
            raise ValueError("Invalid PU-GO benchmark")
        if {"benchmark": "pugo-similarity", **saved_clean} != recipe_clean:
            raise ValueError("PU-GO training settings differ from the recipe")
        return recipe
    raise ValueError("PU-GO training settings differ from the recipe")


LEGACY_TALE_DEFAULTS = {
    "optimizer": "keras_adam",
    "adam_eps": 1e-8,
    "weight_decay": 0.0,
    "vocab_size": 26,
    "label_embed": True,
    "allow_ffn_pad": True,
    "inference_window": "first",
    "diamond_threads": 4,
}


def strip_tale_defaults(cfg: dict) -> dict:
    """Canonicalize TALE dictionary so historical run.json provenance matches untouched defaults."""
    out = {}
    for k, v in cfg.items():
        if v is None:
            continue
        if k in LEGACY_TALE_DEFAULTS and v == LEGACY_TALE_DEFAULTS[k]:
            continue
        if k in ("attention_dropout", "layer_postprocess_dropout", "relu_dropout") and v == cfg.get(
            "dropout", 0.1
        ):
            continue
        if k == "filter_training":
            # Historical ours.yaml / filtered.yaml inferred filtering from aspect.eligible_sha256
            has_sha = any(
                isinstance(a, dict) and a.get("eligible_sha256") is not None
                for a in cfg.get("aspects", {}).values()
            )
            expected = "standard_residues_max_length" if has_sha else "none"
            if v == expected:
                continue
        if k == "aspects" and isinstance(v, dict):
            aspects_out = {}
            for ak, av in v.items():
                if isinstance(av, dict):
                    aspects_out[ak] = {ik: iv for ik, iv in av.items() if iv is not None}
                else:
                    aspects_out[ak] = av
            out[k] = aspects_out
            continue
        out[k] = v
    return out


def validate_tale_config(raw: dict) -> dict:
    """Validate a TALE training config dict and return canonical provenance dict."""
    parsed = TaleConfig.model_validate(raw)
    dumped = parsed.model_dump(exclude_none=True)
    # Preserve explicit non-default keys or keys explicitly supplied in raw if historical
    canonical = strip_tale_defaults(dumped)
    return canonical
