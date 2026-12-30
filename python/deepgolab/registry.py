"""Name -> class registry, so that recipes can name parts as strings.

    @register("predictor", "naive")
    class NaivePredictor(Predictor): ...

    cls = resolve("predictor", "naive");  obj = build("predictor", {"name": "naive", **params})
"""
from __future__ import annotations

from typing import Any, Callable

_REG: dict[str, dict[str, Any]] = {}
KINDS = (
    "source", "annotation_filter", "ensemble", "folds",
    "ontology", "label_policy", "view", "split", "featurizer", "encoder", "scorer", "loss",
    "trainer", "predictor", "combiner", "postprocess", "metric", "dataset",
)


def register(kind: str, name: str) -> Callable:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; one of {KINDS}")

    def deco(obj):
        slot = _REG.setdefault(kind, {})
        if name in slot and slot[name] is not obj:
            raise ValueError(f"{kind}:{name} registered twice")
        slot[name] = obj
        obj.registry_name = name
        return obj

    return deco


def resolve(kind: str, name: str):
    _load_builtin()
    try:
        return _REG[kind][name]
    except KeyError:
        raise KeyError(f"no {kind} named {name!r}; have {sorted(_REG.get(kind, {}))}") from None


def build(kind: str, spec: dict | str, **extra):
    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    return resolve(kind, spec.pop("name"))(**spec, **extra)


def available(kind: str) -> list[str]:
    _load_builtin()
    return sorted(_REG.get(kind, {}))


_loaded = False


def _load_builtin() -> None:
    """Import the built-in modules once so their @register calls run. Missing optional deps are skipped."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    import importlib

    for mod in (
        "deepgolab.ontology", "deepgolab.labels", "deepgolab.splits", "deepgolab.metrics",
        "deepgolab.predictors", "deepgolab.combine", "deepgolab.postprocess", "deepgolab.features",
        "deepgolab.nn", "deepgolab.datasets",
    ):
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
