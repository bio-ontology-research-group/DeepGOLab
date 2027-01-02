"""Small, explicit paper checks kept separate from the full method recipes."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter


class Check(BaseModel):
    benchmark: str
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Diffusion(Check):
    kind: Literal["fastsinksource"]
    benchmark: Literal["fastsinksource-core"]
    alpha: float = Field(gt=0, le=1)
    lambda_sink: float = Field(ge=0)
    max_iters: PositiveInt
    tol: float = Field(ge=0)
    solver: Literal["direct", "power"]
    min_positives: PositiveInt


class Frequency(Check):
    kind: Literal["netgo"]
    benchmark: Literal["netgo2019"]
    component: Literal["naive"]
    relations: list[str] = Field(min_length=1)
    top_k: PositiveInt


class Curves(Check):
    kind: Literal["wei2go"]
    benchmark: Literal["wei2go-curves"]
    aspects: list[Literal["mf", "bp", "cc"]] = Field(min_length=1)
    tables: list[Literal[3, 4]] = Field(min_length=1)


PROFILES = TypeAdapter(Annotated[Diffusion | Frequency | Curves, Field(discriminator="kind")])
KINDS = ("fastsinksource", "netgo", "wei2go")


def profile(kind: str, path: Path | None):
    if path is None:
        from ._checkout import ROOT

        path = ROOT / "recipes" / "checks" / f"{kind}.yaml"
    result = PROFILES.validate_python(yaml.safe_load(path.read_text()))
    if result.kind != kind:
        raise ValueError(f"Wrong paper check for {kind}")
    return result


def parameters(kind, recipe):
    from .methods import load_method

    if recipe is None:
        from ._checkout import ROOT

        recipe = ROOT / "recipes" / "methods" / f"{kind}.yaml"
    spec = load_method(recipe)
    if spec.method != kind:
        raise ValueError(f"Wrong method for {kind}")
    check_archive(spec)
    return spec.params


# The same predictor can have a narrower archived experiment. Expose the subset
# that the adapter can actually vary, and fail if a different setting is changed.
EDITABLE = {
    "dpfunc": {"graph_self_loops", "attention_scale"},
    "hifinn": {
        "normalize",
        "eval_batch_size",
        "k",
        "metric",
        "temperature",
        "distance_cutoff",
        "confidence_threshold",
        "exclude_self",
    },
    "domainpfp": {
        "deduplicate_domains",
        "rounding_decimals",
        "k_neighbors",
        "k_neighbors_by_aspect",
        "tie_policy",
        "batch_size",
        "knn_weighting",
        "zero_distance_weight",
    },
    "gopredsim": {"round_decimals", "distance_cutoff", "batch_size"},
    "mashup": {"svm_gamma_grid", "svm_c_grid"},
    "deepnf": {"svm_gamma_grid", "svm_c_grid"},
    "deepgo": set(),
}


def check_archive(spec):
    """Return the parameters that this partial experiment consumes."""
    import importlib

    spec.validate_parameters()
    if spec.method not in EDITABLE:
        return spec.params
    allowed = EDITABLE[spec.method]
    defaults = importlib.import_module(f"deepgolab.{spec.method}").DEFAULT_PARAMS
    # The CAFA3 search uses all training proteins, including the unannotated ones.
    if spec.method == "gopredsim":
        defaults = dict(defaults, filter_unannotated_train=False)
    ignored = sorted(k for k, v in spec.params.items() if k not in allowed and v != defaults[k])
    if ignored:
        raise ValueError(
            f"The archived {spec.method} check cannot apply {ignored}. Use the full method recipe."
        )
    return {k: v for k, v in spec.params.items() if k in allowed}
