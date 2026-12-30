"""Compile an experiment into a reusable benchmark and a separate model specification."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..plugins import load_plugins
from ..recipe import Recipe
from ..registry import resolve


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SplitConfig(Config):
    method: str = "random"
    folds: int | None = Field(None, ge=2, strict=True)
    threshold: float | None = Field(None, ge=0, le=1, strict=True)
    min_coverage: float = Field(0, ge=0, le=1, strict=True)
    tool: Literal["diamond", "mmseqs", "blast"] = "diamond"
    seed: int = Field(0, ge=0, strict=True)
    valid: float | None = Field(None, gt=0, lt=1)
    train: float | None = Field(None, gt=0, lt=1)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check(self):
        if self.method == "sequence_identity" and self.threshold is None:
            raise ValueError("sequence_identity requires threshold as a fraction")
        if self.method != "sequence_identity" and (
            self.threshold is not None or self.min_coverage or "tool" in self.model_fields_set
        ):
            raise ValueError("threshold, coverage and tool apply to sequence_identity")
        if self.folds is not None and (self.valid is not None or self.train is not None):
            raise ValueError("choose folds or train/valid fractions")
        if self.valid is not None and self.train is not None and abs(self.valid + self.train - 1) > 1e-8:
            raise ValueError("train and valid must sum to one")
        return self


class Training(Config):
    dataset: str = "swissprot"
    release: str
    catalog: str | None = None
    fasta: str | None = None
    swissprot: str | None = None
    annotations: str | dict = "go"
    ontology: dict | str | None = None
    features: list[dict] = Field(default_factory=list)
    source_params: dict = Field(default_factory=dict)
    split: SplitConfig
    min_count: int = Field(1, ge=1, strict=True)
    trainer: dict | None = None


class Independent(Config):
    split: dict
    dataset: str | None = None
    annotations: str | dict | None = None
    ontology: dict | str | None = None
    catalog: str | None = None
    fasta: str | None = None
    swissprot: str | None = None
    source_params: dict = Field(default_factory=dict)
    features: list[dict] | None = None
    ensemble: str | dict = "mean"


class CV(Config):
    evidence: list[str] | None = Field(None, min_length=1)
    enabled: bool = True
    report: list[Literal["per_fold", "mean", "std", "pooled"]] = Field(
        default_factory=lambda: ["per_fold", "mean", "std", "pooled"]
    )


class Evaluation(Config):
    cross_validation: CV = Field(default_factory=CV)
    independent_test: Independent | None = None
    metrics: list[str | dict] = Field(default_factory=lambda: ["fmax"], min_length=1)

    @model_validator(mode="before")
    @classmethod
    def shorthand(cls, d):
        if not isinstance(d, dict):
            return d
        d = dict(d)
        if "split" in d:
            if "independent_test" in d:
                raise ValueError("Give just one independent test")
            d["independent_test"] = {k: d.pop(k) for k in list(d) if k not in ("cross_validation", "metrics")}
        if isinstance(d.get("cross_validation"), bool):
            d["cross_validation"] = {"enabled": d["cross_validation"]}
        return d


def component(item):
    if isinstance(item, str):
        return {"name": item, "params": {}}
    if not isinstance(item, dict) or not isinstance(item.get("name"), str):
        raise ValueError("A component needs a name")
    d = dict(item)
    name = d.pop("name")
    params = d.pop("params", {})
    if not isinstance(params, dict) or params.keys() & d.keys() or "name" in params:
        raise ValueError(f"Invalid parameters for {name}")
    return {"name": name, "params": {**d, **params}}


def _point(cfg, release, dataset, annotations, ontology, catalog):
    ann = {"type": annotations} if isinstance(annotations, str) else dict(annotations)
    task = ann.pop("type", "go")
    if set(ann) - {"path", "format", "evidence", "aspect", "filter", "annotations"}:
        raise ValueError("Unknown annotation fields")
    if "path" in ann:
        ann["annotations"] = ann.pop("path")
    source = dict(cfg.source_params)
    if set(source) & ({"task", "release", "reader"} | set(ann)):
        raise ValueError("Repeated or reserved source parameters")
    source.update(task=task, release=release, **ann)
    if dataset == "swissprot":
        if cfg.swissprot:
            source["swissprot"] = cfg.swissprot
        else:
            source["catalog"] = cfg.catalog or catalog or "catalog.yaml"
        if cfg.fasta:
            source["fasta"] = cfg.fasta
    elif dataset == "fasta":
        if not cfg.fasta:
            raise ValueError("A FASTA path is required for each release")
        source["fasta"] = cfg.fasta
    else:
        resolve("source", dataset)
        source["reader"] = dataset
    if ontology is None:
        if task == "go":
            raise ValueError("Supply the ontology for each GO release")
        ontology = {"name": "ec" if task == "ec" else "flat", "release": release}
    elif isinstance(ontology, str):
        ontology = {"name": "obo", "path": ontology + ".obo" if ontology.startswith("go@") else ontology}
    return {"source": source, "ontology": ontology, "features": cfg.features}


class Study(Config):
    name: str = Field("experiment", pattern=r"^[a-zA-Z0-9_-]+$")
    plugins: list[str] = Field(default_factory=list)
    method: str | dict | None = None
    predictors: list[dict] = Field(default_factory=list)
    combiner: dict | None = None
    postprocess: list[str | dict] = Field(default_factory=list)
    training: Training
    evaluation: Evaluation = Field(default_factory=Evaluation)

    @model_validator(mode="after")
    def check(self):
        if bool(self.method) == bool(self.predictors):
            raise ValueError("Give either method or predictors")
        if self.method and self.combiner:
            raise ValueError("Use predictors to specify a combiner")
        if bool(len(self.predictors) > 1) != bool(self.combiner):
            raise ValueError("Multiple predictors require one combiner")
        if not self.evaluation.independent_test and not self.evaluation.cross_validation.enabled:
            raise ValueError("No evaluation selected")
        return self

    def benchmark(self, hashes):
        t = self.training
        point = _point(t, t.release, t.dataset, t.annotations, t.ontology, t.catalog)
        aspect = point["source"].get("aspect") or point["source"]["task"]
        dev = t.split.model_dump()
        result = dict(
            kind="custom",
            name=self.name,
            aspect=aspect,
            **point,
            development=dev,
            plugin_hashes=hashes,
            split={"name": "development"},
        )
        test = self.evaluation.independent_test
        if self.evaluation.cross_validation.evidence:
            dev["cv_evidence"] = self.evaluation.cross_validation.evidence
        if not test:
            return result
        split = test.split.copy()
        method = split.pop("method", None)
        if method == "holdout":
            if set(split) != {"fraction"} or not 0 < float(split["fraction"]) < 1:
                raise ValueError("Set holdout fraction between 0 and 1")
            if test.annotations is not None:
                if not isinstance(test.annotations, dict) or set(test.annotations) != {"evidence"}:
                    raise ValueError("Holdout annotations only support an evidence list")
                dev["holdout_evidence"] = test.annotations["evidence"]
            if test.model_fields_set - {"split", "ensemble", "annotations"}:
                raise ValueError("Holdout uses the training release")
            dev["holdout"] = float(split["fraction"])
            return result
        if method not in ("time", "temporal"):
            raise ValueError("Choose temporal or holdout")
        if split.pop("from", t.release) != t.release:
            raise ValueError("Interval must start at training release")
        end = split.pop("to", None)
        if not isinstance(end, str) or not end:
            raise ValueError("Use a quoted end release")
        if "annotations" in split and "mode" in split:
            raise ValueError("Specify just one temporal mode")
        mode = split.pop("annotations", split.pop("mode", "all"))
        result["split"] = dict(name="time", mode="all" if mode == "newly_acquired" else mode, **split)
        target = test.annotations if test.annotations is not None else t.annotations
        if isinstance(target, dict):
            target = {"type": point["source"]["task"], **target}
            if "aspect" in point["source"]:
                target.setdefault("aspect", point["source"]["aspect"])
        latter = _point(test, end, test.dataset or t.dataset, target, test.ontology, t.catalog)
        if latter["features"] is None:
            latter.pop("features")
        result["end"] = latter
        return result

    def pipeline(self):
        if self.method and component(self.method)["name"] == "deepgoplus":
            from .published import ROOT

            recipe = Recipe.load(ROOT.parents[1] / "recipes/deepgoplus_cafa3.yaml")
            params = copy.deepcopy(next(p.params for p in recipe.predictors if p.id == "deepgocnn"))
            options = component(self.method)["params"]
            if options.keys() - {"trainer", "min_count", "diamond"}:
                raise ValueError("Unknown DeepGOPlus parameter")
            params["trainer"].update(options.get("trainer", {}))
            components = [
                {"name": "diamond_score", "search": options.get("diamond", {}), "params": {}},
                {
                    "name": "neural",
                    "params": params,
                    "min_count": options.get(
                        "min_count",
                        self.training.min_count if "min_count" in self.training.model_fields_set else 50,
                    ),
                },
            ]
            combiner = {"name": "weighted_sum", "params": recipe.combiner.params}
            post = [{"name": "propagate", "params": {"full": False}}]
        else:
            components = []
            for raw in [self.method] if self.method else self.predictors:
                item = {"name": raw} if isinstance(raw, str) else dict(raw)
                count = item.pop("min_count", self.training.min_count)
                item.pop("id", None)
                search = item.pop("search", None)
                components.append(dict(**component(item), min_count=count, search=search))
            combiner = component(self.combiner) if self.combiner else None
            post = []
        for spec in components:
            resolve("predictor", spec["name"])
            if not isinstance(spec.get("min_count", 1), int) or spec.get("min_count", 1) < 1:
                raise ValueError("min_count must be a positive integer")
        if combiner:
            resolve("combiner", combiner["name"])
        post.extend(component(p) for p in self.postprocess)
        for item in post:
            resolve("postprocess", item["name"])
        return components, combiner, post


def load_study(path, trust_plugins=False):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    hashes = load_plugins(raw.get("plugins", []), path.parent, trust=trust_plugins)
    study = Study.model_validate(raw)
    study.pipeline()
    if study.training.trainer:
        resolve("trainer", component(study.training.trainer)["name"])
    for raw_metric in study.evaluation.metrics:
        metric = component(raw_metric)
        if metric["name"] not in ("fmax", "aupr", "smin"):
            resolve("metric", metric["name"])
        elif metric["params"]:
            raise ValueError("Use registered metrics for extra parameters")
    if study.evaluation.independent_test:
        strategy = component(study.evaluation.independent_test.ensemble)
        if strategy["name"] not in ("mean", "max", "available_mean", "retrain", "individual"):
            resolve("ensemble", strategy["name"])
        elif strategy["params"]:
            raise ValueError("Unexpected parameters for ensemble")
    return study, study.benchmark(hashes)
