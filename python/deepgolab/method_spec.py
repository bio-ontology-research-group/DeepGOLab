"""Validated method definitions. Keep model construction and execution in the adapters."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter, model_validator

from deepgolab.bench.yeast import YeastPartition
from deepgolab.clean import (
    CleanEvaluationSpec,
    CleanFeaturesSpec,
    CleanInferenceSpec,
    CleanModelSpec,
    CleanTrainingSpec,
    validate_clean_recipe,
)
from deepgolab.ensemble_spec import DataSelection, Ensemble, Evaluation, Network
from deepgolab.fri1 import (
    DeepFRI1Evaluation,
    DeepFRI1Features,
    DeepFRI1Inference,
    DeepFRI1Model,
    DeepFRI1Training,
    normalize_fri1_recipe,
)
from deepgolab.fri1 import aspect_config as _fri1_aspect_config
from deepgolab.fri2 import (
    DeepFRI2Evaluation,
    DeepFRI2Features,
    DeepFRI2FusionModel,
    DeepFRI2Inference,
    DeepFRI2SequenceModel,
    DeepFRI2StructureModel,
    DeepFRI2Training,
    normalize_fri2_recipe,
    validate_fri2_recipe,
)
from deepgolab.pfresgo import (
    PFresGOEvaluationSpec,
    PFresGOFeaturesSpec,
    PFresGOInferenceSpec,
    PFresGOModelSpec,
    PFresGOSplitSpec,
    PFresGOTrainingSpec,
    validate_pfresgo_recipe,
)
from deepgolab.pugo_config import (
    PUAspectSpec,
    PUNetworkSpec,
    TaleAspectSpec,
    normalize_pugo_dict,
    strip_tale_defaults,
)


class Method(BaseModel):
    benchmark: str | None = None
    model_config = ConfigDict(extra="forbid", strict=True)


class ProtNoteReplayInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    logits_pattern: str = "test_1_{kind}_TEST_DATA_PATH_seed_replicates_v9_{seed}_sum_last_epoch.h5"
    labels_seed: int = 12
    reference_file: str | None = "supervised_metrics_df.parquet"
    reference_model: str = "ProtNote"
    reference_test_name: str = "GO 2019 Supervised"
    strict_shape: bool = True


class ProtNoteFitInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sequence_features: Literal["proteinfer", "precomputed"] = "proteinfer"
    max_len: PositiveInt = 2048
    sequence_embeddings_file: str = "sequence_embeddings.npz"
    label_embeddings_file: str = "label_embeddings.npz"
    train_fasta: str = "train.fasta"
    valid_fasta: str = "valid.fasta"
    test_fasta: str = "test.fasta"
    descriptions_per_label: PositiveInt = 1


class ProtNoteModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sequence_encoder: Literal["proteinfer", "precomputed"] = "proteinfer"
    filters: PositiveInt = 411
    kernel_size: PositiveInt = 7
    num_layers: PositiveInt = 5
    dilation_rate: PositiveInt = 5
    first_dilated_layer: int = Field(ge=0, default=1)
    bottleneck: PositiveFloat = 0.88152
    denominator_power: float = 0.88
    latent_dim: PositiveInt = 256
    projection_layers: PositiveInt = 1
    projection_scale: PositiveInt = 1
    fusion: Literal["concatenation", "concatenation_diff", "concatenation_prod", "similarity"] = (
        "concatenation"
    )
    output_mlp_layers: PositiveInt = 2
    output_mlp_scale: PositiveFloat = 1.0
    batch_norm: bool = True
    dropout: float = Field(ge=0.0, lt=1.0, default=0.0)
    sequence_embedding_dropout: float = Field(ge=0.0, lt=1.0, default=0.0)
    label_embedding_dropout: float = Field(ge=0.0, lt=1.0, default=0.0)
    label_noising_alpha: float = Field(ge=0.0, default=0.0)
    temperature: PositiveFloat = 0.07
    train_sequence_encoder: bool = True


class ProtNoteTrainingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    loss: Literal["bce", "weighted_bce", "focal"] = "bce"
    pos_weight: PositiveFloat = 1.0
    focal_gamma: float = Field(ge=0.0, default=2.0)
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    learning_rate: PositiveFloat = 1e-3
    weight_decay: float = Field(ge=0.0, default=1e-2)
    grad_clip: PositiveFloat | None = 1.0
    epochs: PositiveInt = 5
    batch_size: PositiveInt = 16
    selection: Literal["val_macro_map", "val_micro_map", "val_loss", "last"] = "val_macro_map"
    seeds: list[int] = Field(min_length=1, default_factory=lambda: [12])
    device: Literal["auto", "cpu", "cuda"] = "auto"


class ProtNotePostprocessSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    temperature: PositiveFloat = 1.0
    min_probability: float = Field(ge=0.0, lt=1.0, default=0.0)
    top_k: PositiveInt | None = None
    propagate_obo: str | None = None
    decision_threshold: float = Field(gt=0.0, lt=1.0, default=0.5)


class ProtNoteEvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    aggregation: Literal["metric_mean", "logit_mean", "probability_mean"] = "metric_mean"
    precision: Literal["float16_lut", "exact"] | None = None
    tile_cols: PositiveInt = 256
    workers: int = Field(ge=1, le=16, default=1)


class ProtNoteRecipe(Method):
    method: Literal["protnote"]
    mode: Literal["replay", "fit"] = "replay"
    protocol: Literal["go_rand_test", "multimodal_fit"] = "go_rand_test"
    workers: int | None = Field(ge=1, le=16, default=None)
    seeds: list[int] | None = None
    inputs: ProtNoteReplayInputs | ProtNoteFitInputs | None = None
    model: ProtNoteModelSpec | None = None
    training: ProtNoteTrainingSpec | None = None
    postprocess: ProtNotePostprocessSpec = Field(default_factory=ProtNotePostprocessSpec)
    evaluation: ProtNoteEvaluationSpec = Field(default_factory=ProtNoteEvaluationSpec)

    @model_validator(mode="after")
    def _validate_protnote(self):
        from deepgolab.protnote import resolve_config

        if self.mode == "replay":
            if self.model is not None or self.training is not None:
                raise ValueError("ProtNote replay mode cannot specify trainable model or training sections")
            if self.inputs is not None and isinstance(self.inputs, ProtNoteFitInputs):
                raise ValueError("ProtNote replay mode requires replay input settings, not fit inputs")
            if self.inputs is None:
                self.inputs = ProtNoteReplayInputs()
            if self.seeds is None:
                self.seeds = [12, 22, 32, 42, 52]
        else:
            if self.inputs is not None and isinstance(self.inputs, ProtNoteReplayInputs):
                raise ValueError("ProtNote fit mode requires fit input settings, not replay inputs")
            if self.inputs is None:
                self.inputs = ProtNoteFitInputs()
            if self.model is None:
                self.model = ProtNoteModelSpec()
            if self.training is None:
                self.training = ProtNoteTrainingSpec(seeds=self.seeds if self.seeds is not None else [12])
            elif self.seeds is not None and self.seeds != self.training.seeds:
                raise ValueError("Conflicting top-level seeds and training.seeds in ProtNote fit recipe")
            self.seeds = list(self.training.seeds)

        if self.workers is not None:
            if "workers" in self.evaluation.model_fields_set and self.evaluation.workers != self.workers:
                raise ValueError("Conflicting top-level workers and evaluation.workers in ProtNote recipe")
            self.evaluation.workers = self.workers
        else:
            self.workers = self.evaluation.workers

        if self.evaluation.precision is None:
            self.evaluation.precision = "float16_lut" if self.mode == "replay" else "exact"

        # Validate complete semantic invariants and relative paths.
        resolve_config(self.model_dump())
        return self


class PFresGORecipe(Method):
    method: Literal["pfresgo"]
    protocol: Literal["nrpdb95", "custom"] = "nrpdb95"
    batch_size: PositiveInt | None = None
    features: PFresGOFeaturesSpec = Field(default_factory=PFresGOFeaturesSpec)
    split: PFresGOSplitSpec = Field(default_factory=PFresGOSplitSpec)
    model: PFresGOModelSpec = Field(default_factory=PFresGOModelSpec)
    training: PFresGOTrainingSpec = Field(default_factory=PFresGOTrainingSpec)
    inference: PFresGOInferenceSpec = Field(default_factory=PFresGOInferenceSpec)
    evaluation: PFresGOEvaluationSpec = Field(default_factory=PFresGOEvaluationSpec)

    @model_validator(mode="after")
    def _validate_pfresgo(self):
        validate_pfresgo_recipe(self)
        return self


class CleanRecipe(Method):
    method: Literal["clean"]
    protocol: str = "split100"
    queries: str = "new"
    layer: PositiveInt | None = None
    tokens: PositiveInt | None = None
    features: CleanFeaturesSpec = Field(default_factory=CleanFeaturesSpec)
    model: CleanModelSpec = Field(default_factory=CleanModelSpec)
    training: CleanTrainingSpec = Field(default_factory=CleanTrainingSpec)
    inference: CleanInferenceSpec = Field(default_factory=CleanInferenceSpec)
    evaluation: CleanEvaluationSpec = Field(default_factory=CleanEvaluationSpec)

    @model_validator(mode="after")
    def _validate_clean(self):
        validate_clean_recipe(self)
        return self


class DeepFRI2Recipe(Method):
    method: Literal["deepfri2"]
    stage: Literal["sequence", "structure", "fusion"]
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
    def _normalize_legacy(cls, raw: object) -> object:
        return normalize_fri2_recipe(raw)

    @model_validator(mode="after")
    def _validate_stage(self) -> DeepFRI2Recipe:
        return validate_fri2_recipe(self)

    @property
    def train_on(self) -> str:
        return self.training.train_on

    @property
    def selection(self) -> str:
        return self.training.selection

    @property
    def epochs(self) -> int:
        return self.training.epochs

    @property
    def workers(self) -> int:
        return self.training.workers

    @property
    def seed(self) -> int:
        return self.training.seed

    @property
    def batch_size(self) -> int:
        return self.training.batch_size

    @property
    def learning_rate(self) -> float:
        return self.training.learning_rate


class TaleRecipe(Method):
    method: Literal["tale"]
    protocol: Literal["ours", "filtered"]
    no_hit: Literal["equation", "script"]
    name: str | None = None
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
    aspects: dict[Literal["mf", "cc", "bp"], TaleAspectSpec] | None = None

    @model_validator(mode="after")
    def _validate_tale_recipe(self):
        if self.name is None:
            self.name = f"tale_{self.protocol}"
        if self.hidden_size < 2 or self.hidden_size % 2 != 0:
            raise ValueError("hidden_size must be an even integer >= 2")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not self.label_embed and (self.hidden_size % 8 != 0 or self.length % 8 != 0):
            raise ValueError("label_embed=False requires hidden_size and length divisible by 8")
        if self.aspects is not None:
            if set(self.aspects) != {"mf", "cc", "bp"}:
                raise ValueError("TALE aspects must define mf, cc and bp")
            counts = {len(a.regular_lambda) for a in self.aspects.values()}
            if len(counts) != 1:
                raise ValueError("All TALE aspects must declare the same number of ensemble members")
            for aspect, spec in self.aspects.items():
                if self.filter_training == "none" and spec.eligible_sha256 is not None:
                    raise ValueError(f"Aspect {aspect} sets eligible_sha256 while filter_training='none'")
        return self

    def resolved_config(self, source: Path) -> dict:
        if self.aspects is None:
            base = yaml.safe_load((source / "recipes/tale" / (self.protocol + ".yaml")).read_text())
            merged = dict(base)
            for k in self.model_fields_set - {"method", "protocol", "no_hit"}:
                val = getattr(self, k)
                if val is not None:
                    merged[k] = val
            return strip_tale_defaults(merged)
        raw = {
            k: v
            for k, v in self.model_dump(exclude_none=True).items()
            if k not in ("method", "protocol", "no_hit")
        }
        return strip_tale_defaults(raw)

    def member_count(self, source: Path) -> int:
        if self.aspects is not None:
            return len(next(iter(self.aspects.values())).regular_lambda)
        cfg = self.resolved_config(source)
        return len(next(iter(cfg["aspects"].values()))["regular_lambda"])


class PURecipe(Method):
    method: Literal["pugo"]
    protocol: Literal["similarity"]
    members: PositiveInt | list[PositiveInt] = Field(default_factory=lambda: list(range(1, 11)))
    network: PUNetworkSpec | None = None
    aspects: dict[Literal["mf", "cc", "bp"], PUAspectSpec] | None = None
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
    def _validate_pu_recipe(self):
        m_list = self.member_ids
        if len(set(m_list)) != len(m_list):
            raise ValueError("PU-GO ensemble member IDs must be distinct")
        if self.baseline == self.loss:
            raise ValueError("PU-GO baseline arm must differ from primary loss (or be null)")
        if self.aspects is not None and set(self.aspects) != {"mf", "cc", "bp"}:
            raise ValueError("PU-GO aspects must define mf, cc and bp")
        return self

    @property
    def member_ids(self) -> list[int]:
        if isinstance(self.members, int):
            return list(range(1, self.members + 1))
        return list(self.members)

    def resolved_config(self, source: Path) -> dict:
        if self.network is None or self.aspects is None:
            base = yaml.safe_load((source / "recipes/pugo" / (self.protocol + ".yaml")).read_text())
            merged = dict(base)
            for k in self.model_fields_set - {"method", "protocol"}:
                if k == "members":
                    merged["members"] = self.member_ids
                else:
                    merged[k] = self.model_dump(exclude_none=False)[k]
            return normalize_pugo_dict(merged)
        raw = {k: v for k, v in self.model_dump(exclude_none=True).items() if k not in ("method", "protocol")}
        raw["members"] = self.member_ids
        if self.baseline is None and "baseline" in self.model_fields_set:
            raw["baseline"] = None
        return normalize_pugo_dict(raw)


class DeepGOSERecipe(Method):
    method: Literal["deepgose"]
    protocol: Literal["swissprot"]
    dataset: DataSelection
    network: Network
    ensemble: Ensemble
    evaluation: Evaluation
    members: dict[Literal["mf", "bp", "cc"], list[int]] = Field(min_length=3)


class ZeroTableRecipe(Method):
    method: Literal["deepgozero"]
    protocol: Literal["journal_table8"]
    columns: list[Literal["held out, test", "held out, all", "trained", "trained MLP"]] = Field(min_length=1)
    metric: Literal["roc_auc"]
    verify_curve: bool


class GraphRecipe(Method):
    method: Literal["deepfri"]
    protocol: Literal["pdb", "merged"]
    features: DeepFRI1Features = Field(default_factory=DeepFRI1Features)
    model: DeepFRI1Model = Field(default_factory=DeepFRI1Model)
    training: DeepFRI1Training = Field(default_factory=DeepFRI1Training)
    inference: DeepFRI1Inference = Field(default_factory=DeepFRI1Inference)
    evaluation: DeepFRI1Evaluation = Field(default_factory=DeepFRI1Evaluation)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy(cls, raw: object) -> object:
        return normalize_fri1_recipe(raw)

    @property
    def graph_activation(self) -> str:
        return self.model.graph_activation

    @property
    def mask_padding(self) -> bool:
        return self.model.mask_padding

    def aspect_config(self, aspect: str) -> dict[str, object]:
        return _fri1_aspect_config(self, aspect)


class InteractionInputsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: Literal["interpro", "identity", "degree"] = "interpro"
    feature_file: str = "ppi_interpro.npz"
    network_file: str = "ppi_mat.npz"
    network_ids_file: str = "ppi_pid_list.txt"
    homology: Literal["matched_hits", "direct_only"] = "matched_hits"
    hits_file: str = "matched.tsv"
    min_hit_score: float = Field(ge=0.0, default=0.0)
    top: PositiveInt = 100
    normalization: Literal["asymmetric", "symmetric", "row", "none"] = "asymmetric"
    self_loop: PositiveFloat = 1.0


class InteractionModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    encoder: Literal["interaction_gcn"] = "interaction_gcn"
    hidden: PositiveInt = 512
    depth: int = Field(ge=0, default=2)
    dropout: float = Field(ge=0.0, lt=1.0, default=0.5)
    residual: bool = True
    activation: Literal["relu", "elu", "gelu", "silu", "tanh"] = "relu"
    input_pooling: Literal["sum", "mean", "max"] = "sum"


class InteractionTrainingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    loss: Literal["bce", "weighted_bce", "focal"] = "bce"
    pos_weight: PositiveFloat = 1.0
    focal_gamma: float = Field(ge=0.0, default=2.0)
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    learning_rate: PositiveFloat = 1e-3
    weight_decay: float = Field(ge=0.0, default=1e-2)
    grad_clip: PositiveFloat | None = None
    epochs: PositiveInt = 10
    batch_size: PositiveInt = 40
    selection: Literal["val_fmax", "val_loss", "last"] = "val_fmax"
    seeds: list[int] = Field(min_length=1, default_factory=lambda: [0, 1, 2])
    device: Literal["auto", "cpu", "cuda"] = "auto"


class InteractionInferenceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    batch_size: PositiveInt | None = None
    ensemble: Literal["mean", "max", "median"] = "mean"


class InteractionPostprocessStep(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal["threshold", "top_k"]
    t: float | None = Field(ge=0.0, le=1.0, default=None)
    k: PositiveInt | None = None


class InteractionEvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    metric: Literal["deepgraphgo.fmax", "flat.fmax", "pair.aupr_micro"] = "deepgraphgo.fmax"
    exclude_roots: bool = True
    top_pair_aupr: PositiveInt | None = 200
    postprocess: list[InteractionPostprocessStep] = Field(default_factory=list)


class InteractionRecipe(Method):
    method: Literal["deepgraphgo"]
    top: PositiveInt | None = None
    hidden: PositiveInt | None = None
    depth: int | None = Field(ge=0, default=None)
    dropout: float | None = Field(ge=0.0, lt=1.0, default=None)
    epochs: PositiveInt | None = None
    batch_size: PositiveInt | None = None
    seeds: list[int] | None = Field(min_length=1, default=None)
    inputs: InteractionInputsSpec = Field(default_factory=InteractionInputsSpec)
    model: InteractionModelSpec = Field(default_factory=InteractionModelSpec)
    training: InteractionTrainingSpec = Field(default_factory=InteractionTrainingSpec)
    inference: InteractionInferenceSpec = Field(default_factory=InteractionInferenceSpec)
    evaluation: InteractionEvaluationSpec = Field(default_factory=InteractionEvaluationSpec)

    @model_validator(mode="after")
    def _validate_interaction(self):
        from deepgolab.interaction import resolve_config

        def _sync(top_attr: str, sub_obj, sub_attr: str):
            val = getattr(self, top_attr)
            if val is not None:
                if sub_attr in sub_obj.model_fields_set and getattr(sub_obj, sub_attr) != val:
                    raise ValueError(f"Conflicting DeepGraphGO {top_attr} and nested {sub_attr}")
                setattr(sub_obj, sub_attr, val)
            else:
                setattr(self, top_attr, getattr(sub_obj, sub_attr))

        _sync("top", self.inputs, "top")
        _sync("hidden", self.model, "hidden")
        _sync("depth", self.model, "depth")
        _sync("dropout", self.model, "dropout")
        _sync("epochs", self.training, "epochs")
        _sync("batch_size", self.training, "batch_size")
        _sync("seeds", self.training, "seeds")

        raw_dump = self.model_dump()
        for step in raw_dump["evaluation"]["postprocess"]:
            if step["name"] == "threshold" and step["t"] is None:
                raise ValueError("threshold postprocess step requires 't'")
            if step["name"] == "top_k" and step["k"] is None:
                raise ValueError("top_k postprocess step requires 'k'")
        resolve_config(raw_dump)
        return self


class ReferenceRecipe(Method):
    """These names are the entire allowlist of importable reference method adapters."""

    method: Literal[
        "blast2go",
        "wei2go",
        "genemania",
        "fastsinksource",
        "mashup",
        "deepnf",
        "deepgo",
        "deepec",
        "golabeler",
        "netgo",
        "gopredsim",
        "domainpfp",
        "dpfunc",
        "hifinn",
        "interpro2go",
    ]
    protocol: Literal["reference"]
    params: dict[str, object] = Field(default_factory=dict)
    mips_split: YeastPartition | None = None

    @model_validator(mode="after")
    def _validate_mips(self):
        if self.mips_split is not None and self.method not in ("genemania", "mashup", "deepnf"):
            raise ValueError("MIPS splits are specific to yeast network inputs")
        return self

    @model_validator(mode="after")
    def validate_parameters(self):
        """Apply the selected adapter's parameter rules before opening any input data."""
        module = importlib.import_module(f"deepgolab.{self.method}")
        module.validate_params(self.params.copy())
        return self


SCHEMA = TypeAdapter(
    Annotated[
        ProtNoteRecipe
        | PFresGORecipe
        | CleanRecipe
        | InteractionRecipe
        | DeepFRI2Recipe
        | TaleRecipe
        | PURecipe
        | DeepGOSERecipe
        | ZeroTableRecipe
        | GraphRecipe
        | ReferenceRecipe,
        Field(discriminator="method"),
    ]
)


def load_method(path: Path):
    spec = SCHEMA.validate_python(yaml.safe_load(path.read_text()))
    if spec.benchmark:
        from deepgolab.bench.published import definition

        binding = definition(spec.benchmark)
        key = spec.method
        if key == "deepfri2":
            key += "-" + spec.stage
        if key == "deepfri":
            # The PDB benchmark is shared by activation and padding controls.
            key += "-" + spec.protocol
            if spec.protocol == "merged" and spec.graph_activation == "relu":
                key += "-relu"
        if key == "tale" and spec.protocol == "filtered":
            key += "-filtered"
        if key == "deepgozero":
            key += "-table8"
        if isinstance(spec, DeepGOSERecipe) and binding["kind"] == "published":
            if (
                binding["dataset"]["name"] != spec.dataset.name
                or binding["split"]["name"] != spec.dataset.split
                or binding["split"]["fit_folds"] != [spec.dataset.train]
                or binding["split"]["valid_fold"] != spec.dataset.validation
                or binding["split"]["test_fold"] != spec.dataset.test
            ):
                raise ValueError("Ensemble dataset or split differs from its benchmark")
        elif key not in binding.get("methods", []):
            raise ValueError(f"Benchmark {spec.benchmark} does not support {key}")
    return spec
