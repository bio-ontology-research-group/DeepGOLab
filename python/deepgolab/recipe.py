"""Recipe schema: one YAML file describes a whole reproduction run.

A recipe names the dataset (through its snapshot lockfile), the ontology release and relations, which
label matrix to use, the split, the predictors, an optional combiner, post-processing, the evaluations
and the published numbers that the run must reach (``targets``).  Everything is validated strictly:
unknown keys are rejected, registry names are resolved at load time and every target must point at a
predictor and a metric that the recipe actually defines.

``deepgolab.run.run_recipe`` executes it; see ``docs/recipes.md``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from deepgolab._recipe import predictors as _recipe_predictors  # noqa: F401  (registers naive_deepgo)
from deepgolab.bench.published import expand
from deepgolab.registry import available, resolve

ASPECTS: tuple[str, ...] = ("mf", "bp", "cc")
#: evaluation blocks (not plain registry metrics) that ``metrics:`` understands
EVAL_BLOCKS: tuple[str, ...] = ("cafa_eval", "deepgo_eval")
#: default tolerance per reported column (DESIGN/task: 0.005 for Fmax and AUPR, 0.05 for Smin)
DEFAULT_TOLERANCE: dict[str, float] = {
    "fmax": 0.005, "wfmax": 0.005, "aupr": 0.005, "precision": 0.005, "recall": 0.005,
    "coverage": 0.005, "smin": 0.05,
}


def _require(kind: str, name: str):
    """``registry.resolve`` as a pydantic-friendly check (a KeyError would escape validation)."""
    try:
        return resolve(kind, name)
    except KeyError as e:
        raise ValueError(str(e).strip('"')) from None


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------------
# pieces
# --------------------------------------------------------------------------------------------------
class DatasetSpec(_Base):
    """Which dataset builder to run, and with which snapshot lockfile."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _known(cls, v: str) -> str:
        _require("dataset", v)  # raises with the list of known names
        return v


class OntologySpec(_Base):
    """The relations whose closure is used for propagation, ancestors and information content.

    ``DEEPGO_RELATIONS`` is what ``Ontology(..., with_rels=True)`` of the DeepGO code does: it appends
    the target of *every* ``relationship:`` line to the ``is_a`` list.
    """

    relations: tuple[str, ...] = ("is_a", "part_of")

    @field_validator("relations")
    @classmethod
    def _nonempty(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v or "is_a" not in v:
            raise ValueError("relations must contain 'is_a'")
        if len(set(v)) != len(v):
            raise ValueError("duplicate relation in `relations`")
        return v


#: the relation set of ``utils.Ontology(..., with_rels=True)`` in deepgoplus / deepgozero / deepgo2
DEEPGO_RELATIONS: tuple[str, ...] = (
    "is_a", "part_of", "regulates", "positively_regulates", "negatively_regulates",
    "has_part", "occurs_in", "happens_during", "ends_during",
)


class LabelSpec(_Base):
    """Which labels the predictors are fitted on and which term space they live in.

    * ``which``: ``propagated`` (the published propagated annotations) or ``direct``.
    * ``terms``: ``all`` = every column of the dataset's label matrix for the aspect,
      ``paper`` = the term list the original paper trained on (``Dataset.term_space``).
    * ``predict_terms``: restrict the *predictions* to that term list after post-processing
      (``same`` = the fitted space, ``paper``, ``all``).  DeepGOZero's ``evaluate.py`` scores only the
      terms of ``terms.pkl``, DeepGOPlus's CAFA3 scripts score every term of the aspect.
    * ``fit_proteins``: ``labelled`` = only proteins with at least one label in this aspect,
      ``fold`` = every protein of the fitting folds, unannotated ones with an all-zero label row.
      The DeepGOPlus CAFA3 scripts iterate over all rows of ``train_data.pkl`` and look up each
      protein's whole annotation set, so a training protein without an annotation in the aspect still
      enters the denominator of DiamondScore: that is ``fold``.
    * ``min_count``: keep only terms with at least this many annotations in the fitting folds.
    * ``exclude_roots``: drop the aspect root from the fitted label matrix.
    """

    which: Literal["direct", "propagated"] = "propagated"
    terms: Literal["all", "paper"] = "all"
    predict_terms: Literal["same", "all", "paper"] = "same"
    fit_proteins: Literal["labelled", "fold"] = "labelled"
    min_count: int | None = None
    exclude_roots: bool = False

    @field_validator("min_count")
    @classmethod
    def _pos(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("min_count must be >= 1")
        return v


class SplitSpec(_Base):
    """A named split of the dataset, or a split built by a registered split function.

    ``name`` may contain ``{aspect}`` (the DeepGOZero data has one published split per aspect).
    ``fit_folds`` are the folds a predictor is fitted on; the test fold is never among them.
    """

    name: str | None = None
    spec: dict[str, Any] | None = None
    fit_folds: list[str] = Field(default_factory=lambda: ["train"])
    valid_fold: str = "valid"
    test_fold: str = "test"

    @model_validator(mode="after")
    def _one_of(self) -> SplitSpec:
        if (self.name is None) == (self.spec is None):
            raise ValueError("split needs exactly one of `name` (a published split) and `spec`")
        if self.spec is not None and "name" not in self.spec:
            raise ValueError("split.spec needs a `name` (a registered split function)")
        if self.spec is not None:
            _require("split", self.spec["name"])
        if self.test_fold in self.fit_folds:
            raise ValueError(f"the test fold {self.test_fold!r} must not be in fit_folds")
        if not self.fit_folds:
            raise ValueError("fit_folds must not be empty")
        return self


class PredictorSpec(_Base):
    """One predictor: a registry name, its parameters and the views it needs.

    ``fit_scope`` decides whether the predictor is one model per aspect (``aspect``, the default) or a
    single model over the terms of *all* aspects of the recipe (``dataset``).  DeepGOCNN is one Keras
    model with one output unit per term of ``terms.pkl`` across MF, BP and CC
    (``deepgoplus.py``), so it needs ``dataset``; its predictions are split by aspect only for the
    evaluation.  ``dataset`` requires that all aspects use the same split (no ``{aspect}`` in
    ``split.name``) and that the per-aspect term spaces are disjoint, which they are when the label
    matrices are built per namespace.

    ``valid_fit_folds`` only matters when ``fit_folds`` contains the validation fold, so the predictor
    cannot honestly predict it: the predictor is then fitted a second time on ``valid_fit_folds`` and
    that second model produces the validation scores a combiner tunes its weights on.  DeepGOPlus needs
    it: ``evaluate_cafa3.py`` transfers test annotations from train+valid, ``alphas.py`` tunes alpha on
    validation scores transferred from train alone.

    ``terms`` overrides ``labels.terms`` for this predictor alone.  On CAFA3 DiamondScore transfers
    every propagated annotation of its hits (``all``) while DeepGOCNN has one output unit per term of
    ``terms.pkl`` (``paper``), so one recipe needs both.
    """

    name: str
    id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    views: list[str] = Field(default_factory=list)
    fit_folds: list[str] | None = None
    fit_scope: Literal["aspect", "dataset"] = "aspect"
    valid_fit_folds: list[str] | None = None
    terms: Literal["all", "paper"] | None = None

    @model_validator(mode="after")
    def _check(self) -> PredictorSpec:
        _require("predictor", self.name)
        if self.id is None:
            self.id = self.name
        return self


class FeatureSpec(_Base):
    """A featurizer whose output is attached to the dataset as a named view before anything runs.

    ``view`` is the name the predictors use (``embedding:<something>``); it is written out explicitly
    instead of being taken from the featurizer, so that validating a recipe needs no model download.
    ``precomputed: true`` refuses to compute anything: every protein must already be in the
    featurizer's cache (an :class:`~deepgolab.features.store.EmbeddingStore` filled on a GPU cluster),
    otherwise the run stops and says how many rows are missing.  See "Running on a cluster" in
    ``docs/recipes.md``.

    ``fetch: <resource>`` names a resource of ``snapshots/embeddings.yaml``: the packaged embedding
    store is downloaded and installed under ``$PROTFUNC_DATA/embeddings`` before the featurizer is
    built, so the run starts from the published vectors and (with ``precomputed: false``) computes
    only the sequences they do not contain.  See "Embeddings" in ``docs/neural.md``.
    """

    name: str
    view: str
    params: dict[str, Any] = Field(default_factory=dict)
    precomputed: bool = False
    fetch: str | None = None

    @model_validator(mode="after")
    def _check(self) -> FeatureSpec:
        _require("featurizer", self.name)
        if ":" not in self.view:
            raise ValueError(f"view {self.view!r} must be a qualified view name, e.g. 'embedding:esm2_650m'")
        return self


class CombinerSpec(_Base):
    """A combiner over predictors that the recipe defines; its weights are fitted on validation data."""

    name: str
    id: str = "combined"
    params: dict[str, Any] = Field(default_factory=dict)
    components: list[str]

    @model_validator(mode="after")
    def _check(self) -> CombinerSpec:
        _require("combiner", self.name)
        if len(self.components) < 2:
            raise ValueError("a combiner needs at least two components")
        return self


class PostprocessSpec(_Base):
    """A post-processing step applied to the predictions (all predictors, or the ones in ``apply_to``)."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    apply_to: list[str] | None = None

    @model_validator(mode="after")
    def _check(self) -> PostprocessSpec:
        _require("postprocess", self.name)
        return self


class WeightSpec(_Base):
    """Where the per-term weights of an evaluation come from.

    * ``information_accretion`` — ``Ontology.information_accretion`` of the labels of ``folds``
      (CAFA; the weights of ``cafa_eval``).
    * ``deepgo_ic`` — the information *content* ``ic(t) = log2(min_p count(p)/count(t))`` of the DeepGO
      ``utils.Ontology.calculate_ic``, computed over the annotations of ``folds``.  Their scripts pass
      training **and test** annotations, so ``folds`` has to say so explicitly.
    * ``cafa_eia`` — the empirical information accretion of the CAFA2/CAFA3 MATLAB assessment
      (``pfp_eia.m``, natural logarithm, terms without an annotated protein weigh 0), computed from the
      labels of ``folds``; ``Smin`` of the official CAFA3 result sheets is in these units.
    * ``none`` — no weights (``smin`` then counts terms instead of information).

    ``scope`` says which annotations are counted: ``aspect`` only this aspect's label matrix (the
    DeepGOZero data keeps one annotation table per aspect), ``dataset`` the annotations of all
    aspects (DeepGOPlus's CAFA3 pickles hold one annotation set per protein across all three
    aspects, and ``calculate_ic`` takes the minimum over *all* parents of a term, which for a
    molecular-function term can be a biological-process term reached through ``part_of``).
    ``published`` uses whole-protein counts saved by the dataset for this split and the selected
    folds, before identifier resolution. Only supported for DeepGO information content.
    """

    kind: Literal["none", "information_accretion", "deepgo_ic", "cafa_eia"] = "none"
    folds: list[str] = Field(default_factory=lambda: ["train"])
    labels: Literal["direct", "propagated"] = "propagated"
    scope: Literal["aspect", "dataset", "published"] = "aspect"
    pseudocount: int = 1

    @model_validator(mode="after")
    def _check(self) -> WeightSpec:
        if self.scope == "published" and (self.kind != "deepgo_ic" or self.labels != "propagated"):
            raise ValueError("published counts require deepgo_ic with propagated labels")
        if self.kind != "none" and not self.folds:
            raise ValueError("weights need at least one fold")
        if self.kind in ("information_accretion", "cafa_eia") and self.scope != "aspect":
            raise ValueError("information_accretion is defined per namespace: scope must be 'aspect'")
        return self


class ThresholdSpec(_Base):
    """``arange(start, stop, step)`` for a metric's threshold sweep."""

    start: float
    stop: float
    step: float

    def values(self) -> np.ndarray:
        return np.arange(self.start, self.stop, self.step)


class MetricSpec(_Base):
    """An evaluation block (``cafa_eval``, ``deepgo_eval``) or a registered metric name."""

    name: str
    id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    weights: WeightSpec | None = None
    thresholds: ThresholdSpec | list[float] | None = None

    @model_validator(mode="after")
    def _check(self) -> MetricSpec:
        if self.name not in EVAL_BLOCKS:
            if self.name not in available("metric"):
                raise ValueError(
                    f"metric {self.name!r} is neither an evaluation block {EVAL_BLOCKS} nor a registered "
                    f"metric; registered: {available('metric')}"
                )
            if self.weights is not None:
                raise ValueError("`weights` only applies to the evaluation blocks")
        if self.id is None:
            self.id = self.name
        return self

    @property
    def is_block(self) -> bool:
        return self.name in EVAL_BLOCKS

    def threshold_values(self) -> np.ndarray | None:
        if self.thresholds is None:
            return None
        if isinstance(self.thresholds, ThresholdSpec):
            return self.thresholds.values()
        return np.asarray(self.thresholds, dtype=float)


class TargetSpec(_Base):
    """A published number the run must reproduce.

    ``source`` is mandatory and must quote the table and line of the paper text file it was copied from.
    """

    predictor: str
    metric: str
    aspect: Literal["mf", "bp", "cc"]
    value: float
    column: str = "fmax"
    tolerance: float | None = None
    source: str

    @model_validator(mode="after")
    def _check(self) -> TargetSpec:
        if not self.source.strip():
            raise ValueError("every target needs a `source` quoting the table it was copied from")
        if self.tolerance is None:
            self.tolerance = DEFAULT_TOLERANCE.get(self.column, 0.005)
        if self.tolerance < 0:
            raise ValueError("tolerance must be >= 0")
        return self


# --------------------------------------------------------------------------------------------------
# the recipe
# --------------------------------------------------------------------------------------------------
class Recipe(_Base):
    """A complete experiment description.  Load with :meth:`Recipe.load`."""

    name: str
    description: str = ""
    benchmark: str | None = Field(default=None, exclude=True)
    plugins: list[str] = Field(default_factory=list, exclude=True)
    plugin_hashes: dict[str, str] = Field(default_factory=dict, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _expand_benchmark(cls, data):
        return expand(data)

    snapshot: str | None = None
    dataset: DatasetSpec
    ontology: OntologySpec = Field(default_factory=OntologySpec)
    labels: LabelSpec = Field(default_factory=LabelSpec)
    split: SplitSpec
    aspects: list[str] = Field(default_factory=lambda: list(ASPECTS))
    features: list[FeatureSpec] = Field(default_factory=list)
    predictors: list[PredictorSpec]
    combiner: CombinerSpec | None = None
    postprocess: list[PostprocessSpec] = Field(default_factory=list)
    metrics: list[MetricSpec]
    targets: list[TargetSpec] = Field(default_factory=list)
    seed: int = 0
    path: Path | None = Field(default=None, exclude=True)

    @field_validator("dataset", mode="before")
    @classmethod
    def _dataset_str(cls, v):
        return {"name": v} if isinstance(v, str) else v

    @field_validator("aspects")
    @classmethod
    def _aspects(cls, v: list[str]) -> list[str]:
        bad = [a for a in v if a not in ASPECTS]
        if bad:
            raise ValueError(f"unknown aspects {bad}; known: {list(ASPECTS)}")
        if not v:
            raise ValueError("aspects must not be empty")
        return v

    @model_validator(mode="after")
    def _cross_check(self) -> Recipe:
        views = [f.view for f in self.features]
        if len(set(views)) != len(views):
            raise ValueError(f"duplicate feature view in {views}")
        pids = [p.id for p in self.predictors]
        if len(set(pids)) != len(pids):
            raise ValueError(f"duplicate predictor id in {pids}")
        if not self.predictors:
            raise ValueError("a recipe needs at least one predictor")
        mids = [m.id for m in self.metrics]
        if len(set(mids)) != len(mids):
            raise ValueError(f"duplicate metric id in {mids}")
        if not self.metrics:
            raise ValueError("a recipe needs at least one metric")
        known = set(pids)
        if self.combiner is not None:
            missing = [c for c in self.combiner.components if c not in known]
            if missing:
                raise ValueError(f"combiner components {missing} are not predictors of this recipe")
            if self.combiner.id in known:
                raise ValueError(f"combiner id {self.combiner.id!r} collides with a predictor id")
            known.add(self.combiner.id)
        for step in self.postprocess:
            for pid in step.apply_to or ():
                if pid not in known:
                    raise ValueError(f"postprocess {step.name!r} applies to unknown predictor {pid!r}")
        for t in self.targets:
            if t.predictor not in known:
                raise ValueError(f"target refers to unknown predictor {t.predictor!r}; have {sorted(known)}")
            if t.metric not in mids:
                raise ValueError(f"target refers to unknown metric {t.metric!r}; have {mids}")
            if t.aspect not in self.aspects:
                raise ValueError(f"target aspect {t.aspect!r} is not evaluated by this recipe")
        return self

    # ---- loading -------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, *, trust_plugins: bool = False) -> Recipe:
        """Read and validate a YAML recipe."""
        p = Path(path)
        data = yaml.safe_load(p.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"{p}: a recipe must be a YAML mapping")
        from deepgolab.plugins import load_plugins

        hashes = load_plugins(data.get("plugins", []), p.resolve().parent, trust=trust_plugins)
        r = cls.model_validate(data)
        r.plugin_hashes = hashes
        r.path = p
        return r

    @classmethod
    def parse(cls, text: str, *, trust_plugins: bool = False) -> Recipe:
        from deepgolab.plugins import load_plugins

        data = yaml.safe_load(text)
        hashes = (
            load_plugins(data.get("plugins", []), Path.cwd(), trust=trust_plugins)
            if isinstance(data, dict) else {}
        )
        r = cls.model_validate(data)
        r.plugin_hashes = hashes
        return r

    def predictor_ids(self) -> list[str]:
        ids = [p.id for p in self.predictors]
        return ids + ([self.combiner.id] if self.combiner else [])

    def as_dict(self) -> dict[str, Any]:
        """Plain dict for the run manifest (no numpy, no Path)."""
        data = self.model_dump(mode="json")
        if self.plugins:
            data["plugins"] = self.plugins
        return data
