"""The recipe runner: build a dataset, fit, predict, evaluate, and write a reproducible run directory.

``run_recipe(recipe, out)`` writes to ``out``:

* ``predictions/<predictor>__<aspect>__<fold>.npz`` -- every score matrix that was computed,
* ``metrics.parquet`` and ``metrics.md`` -- one row per (predictor, metric, column, aspect),
* ``manifest.json`` -- resource sha256 and release ids, ontology release, tool versions, all parameters,
  seeds, git commit, library version, wall time, peak memory, cache use and per-step timings,
* ``reproduction.md`` -- published vs obtained, absolute difference and pass/fail per target.

Rules the runner keeps: one ontology release for everything (``OntologyMismatch`` otherwise), predictors
see only the fitting folds, combiner weights are tuned on validation data only, a failing step aborts the
run (nothing half-computed is ever written), and expensive intermediates are cached by content hash.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sparse

from deepgolab import metrics as M
from deepgolab._checkout import ROOT as CHECKOUT
from deepgolab._recipe import predictors as _extra_predictors  # noqa: F401  (registers naive_deepgo)
from deepgolab._recipe.cache import Cache, content_key
from deepgolab._recipe.weights import (
    cafa2_eia,
    deepgo_ic_from_counts,
    deepgo_information_content,
    information_accretion,
)
from deepgolab._release import file_sha256
from deepgolab.bench.published import ROOT as benchmark_root
from deepgolab.bench.published import definition
from deepgolab.datasets import LOCKFILES, SNAPSHOT_DIR, Dataset
from deepgolab.recipe import Recipe
from deepgolab.registry import resolve
from deepgolab.snapshot import Snapshot
from deepgolab.types import OntologyMismatch, ProteinSet, ProteinTermMatrix, Split, TermSpace

LIBRARY_VERSION = "0.1.0"
#: aspect code -> GO namespace, the `aspect` column of the evaluation blocks
ASPECT_NAMESPACE = {"mf": "molecular_function", "bp": "biological_process", "cc": "cellular_component"}
REPO_ROOT = CHECKOUT


class RecipeError(RuntimeError):
    """A recipe cannot be executed as written (missing view, unusable fold, ...)."""


# --------------------------------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------------------------------
@dataclass
class TargetResult:
    predictor: str
    metric: str
    column: str
    aspect: str
    published: float
    obtained: float | None
    tolerance: float
    source: str

    @property
    def difference(self) -> float | None:
        return None if self.obtained is None else abs(self.obtained - self.published)

    @property
    def passed(self) -> bool:
        d = self.difference
        return d is not None and d <= self.tolerance


@dataclass
class RunReport:
    """What a run produced."""

    recipe: Recipe
    out_dir: Path
    metrics: pl.DataFrame
    targets: list[TargetResult]
    manifest: dict[str, Any]
    predictions: dict[tuple[str, str, str], ProteinTermMatrix] = field(default_factory=dict)

    @property
    def failed_targets(self) -> list[TargetResult]:
        return [t for t in self.targets if not t.passed]

    def value(self, predictor: str, metric: str, column: str, aspect: str) -> float | None:
        df = self.metrics.filter(
            (pl.col("predictor") == predictor) & (pl.col("metric") == metric)
            & (pl.col("column") == column) & (pl.col("aspect") == aspect)
        )
        return None if df.height == 0 else df["value"][0]


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------
def _sub(value: Any, aspect: str) -> Any:
    """Replace ``{aspect}`` recursively in strings of a parameter structure."""
    if isinstance(value, str):
        return value.format(aspect=aspect) if "{aspect}" in value else value
    if isinstance(value, dict):
        return {k: _sub(v, aspect) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_sub(v, aspect) for v in value)
    return value


def _wants(obj: Any, name: str) -> bool:
    try:
        return name in signature(obj).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins without a signature
        return False


def _build_with_ontology(kind: str, spec: dict[str, Any], ontology: Any, **extra):
    """``registry.build`` that supplies ``ontology=`` to parts whose constructor takes it."""
    cls = resolve(kind, spec["name"])
    params = {k: v for k, v in spec.items() if k != "name"}
    params.update(extra)
    if _wants(cls, "ontology") and "ontology" not in params:
        params["ontology"] = ontology
    return cls(**params)


def _git_commit() -> dict[str, Any]:
    try:
        sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": sha, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - not a git checkout
        return {"commit": None, "dirty": None}


def _tool_versions() -> dict[str, str | None]:
    from deepgolab import tools

    out: dict[str, str | None] = {}
    for name in ("diamond", "mmseqs"):
        try:
            out[name] = tools.version(name)
        except (tools.ToolNotFound, KeyError, OSError):
            out[name] = None
    return out


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# --------------------------------------------------------------------------------------------------
# dataset, ontology, folds
# --------------------------------------------------------------------------------------------------
def _snapshot_path(recipe: Recipe) -> Path | None:
    """The lockfile of the recipe, or None for a dataset builder that needs no snapshot (tests)."""
    if recipe.snapshot:
        p = Path(recipe.snapshot)
        return p if p.exists() else SNAPSHOT_DIR / recipe.snapshot
    name = LOCKFILES.get(recipe.dataset.name)
    return SNAPSHOT_DIR / name if name else None


def load_dataset(recipe: Recipe, cache: Cache) -> tuple[Dataset, dict[str, Any]]:
    """Build (or read from the cache) the dataset the recipe names, and describe its sources."""
    path = _snapshot_path(recipe)
    snap = Snapshot.load(path) if path is not None else None
    key = {
        "dataset": recipe.dataset.name,
        "params": recipe.dataset.params,
        "lockfile_sha256": file_sha256(path) if path is not None else None,
        "library": LIBRARY_VERSION,
    }

    def produce(d: Path) -> None:
        resolve("dataset", recipe.dataset.name)(snap, **recipe.dataset.params).save(d)

    directory, hit = cache.directory("dataset", key, produce)
    ds = Dataset.load(directory)
    info = {
        "name": ds.name,
        "snapshot": str(path) if path is not None else None,
        "snapshot_sha256": key["lockfile_sha256"],
        "cache_hit": hit,
        "resources": _resource_records(snap),
        "ontology_release": ds.ontology_release(),
        "meta": ds.meta,
    }
    return ds, info


def _resource_records(snap: Snapshot | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if snap is None:
        return out
    for name, r in sorted(snap.resources.items()):
        rec = r if isinstance(r, dict) else getattr(r, "__dict__", {})
        out.append({k: rec.get(k) for k in ("url", "sha256", "size", "as_of", "release", "filename")}
                   | {"name": name})
    return out


def load_ontology(recipe: Recipe, ds: Dataset):
    """Load the ontology of the dataset with the recipe's relations and check the release id."""
    ontology = ds.ontology(relations=recipe.ontology.relations)
    want = ds.ontology_release()
    if ontology.release_id != want:
        raise OntologyMismatch(
            f"ontology file {ds.ontology_path} has release {ontology.release_id!r} but the dataset's "
            f"term spaces carry {want!r}"
        )
    for aspect, space in ds.term_space.items():
        if space.ontology != ontology.release_id:
            raise OntologyMismatch(
                f"term space of aspect {aspect!r} is {space.ontology!r}, ontology is {ontology.release_id!r}"
            )
    return ontology


def attach_features(recipe: Recipe, ds: Dataset, log=print, lenient: bool = False,
                    needed: set[str] | None = None) -> dict[str, Any]:
    """Build the recipe's featurizers and attach their views to ``ds.proteins``.

    Returns one manifest record per view.  With ``precomputed: true`` nothing is computed: the
    featurizer's cache must already hold every protein (see "Running on a cluster" in
    ``docs/recipes.md``), otherwise :class:`RecipeError` says how many rows are missing.
    ``lenient`` (set by ``--predictions-from``) turns an incomplete ``precomputed`` store into a
    warning and leaves the view off the dataset: a predictor whose scores are imported needs no
    features, and one that still needs them fails with "needs view".  ``needed`` (the view names
    the selected predictors mention) skips the features that this run does not use at all, so
    ``--only`` works when only one of several embeddings has been computed.
    """
    out: dict[str, Any] = {}
    for spec in recipe.features:
        t = time.perf_counter()
        if needed is not None and spec.view not in needed:
            log(f"[features] view {spec.view!r} not attached: no predictor of this run uses it")
            out[spec.view] = {"featurizer": spec.name, "params": dict(spec.params), "attached": False,
                              "reason": "no predictor of this run uses it"}
            continue
        if spec.fetch:
            from .features.package import fetch_store

            store = fetch_store(spec.fetch)
            log(f"[features] view {spec.view!r}: fetched store {store.encoder} ({len(store)} rows)")
        feat = resolve("featurizer", spec.name)(**spec.params)
        if spec.precomputed:
            try:
                _assert_precomputed(spec, feat, ds)
            except RecipeError as e:
                if not lenient:
                    raise
                log(f"[features] view {spec.view!r} not attached: {e}")
                out[spec.view] = {"featurizer": spec.name, "params": dict(spec.params),
                                  "precomputed": True, "attached": False, "reason": str(e)}
                continue
        view = feat.compute(ds.proteins)
        ds.proteins.views[spec.view] = view
        rec: dict[str, Any] = {"featurizer": spec.name, "params": dict(spec.params),
                               "precomputed": spec.precomputed, "id": getattr(feat, "id", None),
                               "config": feat.config() if hasattr(feat, "config") else None,
                               "output_shape": list(getattr(feat, "output_shape", ()) or ()),
                               "seconds": round(time.perf_counter() - t, 2)}
        if hasattr(feat, "model_revision"):
            rec["model_revision"] = feat.model_revision()
        out[spec.view] = rec
        log(f"[features] view {spec.view!r} from featurizer {spec.name!r} "
            f"({rec['id']}) in {rec['seconds']:.1f} s")
    return out


def _assert_precomputed(spec, feat, ds: Dataset) -> None:
    """Refuse to compute: every protein of the dataset must already be in the featurizer's store."""
    store = getattr(feat, "store", None)
    if store is None or not hasattr(store, "missing"):
        raise RecipeError(f"feature {spec.view!r}: featurizer {spec.name!r} has no store, "
                          f"so `precomputed: true` cannot be checked")
    from deepgolab.features.store import seq_key

    seqs = list(ds.proteins.view("sequence"))
    keys = list(dict.fromkeys(seq_key(s) for s in seqs))
    miss = store.missing(keys)
    if miss:
        raise RecipeError(
            f"feature {spec.view!r} is declared precomputed, but {len(miss)} of {len(keys)} sequences "
            f"are not in {store.dir}: compute them (deepgolab.features.extract) and copy the store here; "
            f"first missing key {miss[0]}"
        )


def _split_for(recipe: Recipe, ds: Dataset, aspect: str) -> Split:
    spec = recipe.split
    if spec.name is not None:
        name = spec.name.format(aspect=aspect)
        if name not in ds.splits:
            raise RecipeError(f"dataset {ds.name!r} has no split {name!r}; have {sorted(ds.splits)}")
        return ds.splits[name]
    params = _sub(dict(spec.spec), aspect)
    fn = resolve("split", params.pop("name"))
    return fn(ds.proteins.ids, **params)


# --------------------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------------------
def run_recipe(
    recipe: Recipe | str | Path,
    out_dir: str | Path,
    *,
    only: Sequence[str] | None = None,
    predictions_from: str | Path | None = None,
    benchmark_dir: str | Path | None = None,
    force: bool = False,
    use_cache: bool = True,
    cache_root: str | Path | None = None,
    log=print,
) -> RunReport:
    """Execute ``recipe`` and write the run directory ``out_dir``.  Any failing step raises."""
    if not isinstance(recipe, Recipe):
        recipe = Recipe.load(recipe)
    out = Path(out_dir)
    t0 = time.perf_counter()
    timing: dict[str, float] = {}
    cache = Cache(cache_root, enabled=use_cache, force=force)
    if recipe.plugins:
        if not recipe.plugin_hashes:
            raise RecipeError("Use Recipe.load or Recipe.parse with trust_plugins=True")
        cache.root = cache.root / "plugins" / content_key(recipe.plugin_hashes)

    step = time.perf_counter()
    if benchmark_dir is None:
        ds, ds_info = load_dataset(recipe, cache)
    else:
        from deepgolab.bench.builder import read_spec, verify

        directory = Path(benchmark_dir)
        bundle = verify(directory)
        if (bundle["kind"] != "published" or not recipe.benchmark or
                read_spec(directory / "recipe.yaml")[0] != definition(recipe.benchmark)):
            raise RecipeError("Frozen benchmark does not match the recipe")
        lock = directory / "snapshot.yaml"
        if file_sha256(lock) != file_sha256(_snapshot_path(recipe)):
            raise RecipeError("Frozen benchmark snapshot does not match the recipe")
        ds = Dataset.load(directory / "start")
        ds_info = {
            "name": ds.name, "snapshot": str(lock), "snapshot_sha256": file_sha256(lock),
            "benchmark_manifest_sha256": file_sha256(directory / "manifest.json"),
            "cache_hit": False, "resources": _resource_records(Snapshot.load(lock)),
            "ontology_release": ds.ontology_release(), "meta": ds.meta,
        }
    ontology = load_ontology(recipe, ds)
    timing["dataset"] = time.perf_counter() - step

    step = time.perf_counter()
    imported = Path(predictions_from) if predictions_from else None
    if imported is not None and not (imported / "predictions").is_dir():
        raise RecipeError(f"--predictions-from {imported}: no 'predictions' directory there")

    chosen = [p for p in recipe.predictors if only is None or p.id in only or p.name in only]
    if not chosen:
        raise RecipeError(f"--only {list(only)} selected no predictor of {[p.id for p in recipe.predictors]}")
    feature_info = attach_features(recipe, ds, log, lenient=imported is not None,
                                   needed=_views_mentioned(chosen, recipe.aspects))
    timing["features"] = time.perf_counter() - step
    combiner_spec = recipe.combiner
    if combiner_spec is not None and any(c not in {p.id for p in chosen} for c in combiner_spec.components):
        log(f"[{recipe.name}] skipping combiner {combiner_spec.id!r}: not all components are run")
        combiner_spec = None

    rows: list[dict[str, Any]] = []
    shared: dict[str, Any] = {}        # dataset-scope quantities, built once (fit_scope: dataset)
    predictions: dict[tuple[str, str, str], ProteinTermMatrix] = {}
    manifest_folds: dict[str, Any] = {}
    manifest_terms: dict[str, Any] = {}
    manifest_weights: dict[str, Any] = {}
    manifest_predictors: dict[str, Any] = {}

    for aspect in recipe.aspects:
        step = time.perf_counter()
        ctx = _AspectRun(recipe, ds, ontology, aspect, cache, log, imported, shared)
        manifest_folds[aspect] = ctx.fold_sizes
        manifest_terms[aspect] = ctx.term_info
        for spec in chosen:
            scores = ctx.run_predictor(spec)
            manifest_predictors.setdefault(spec.id, {})[aspect] = ctx.describe[spec.id]
            for fold, m in scores.items():
                predictions[(spec.id, aspect, fold)] = m
        if combiner_spec is not None:
            comb = ctx.run_combiner(combiner_spec, predictions)
            manifest_predictors.setdefault(combiner_spec.id, {})[aspect] = ctx.describe[combiner_spec.id]
            for fold, m in comb.items():
                predictions[(combiner_spec.id, aspect, fold)] = m
        ids = [p.id for p in chosen] + ([combiner_spec.id] if combiner_spec else [])
        for mspec in recipe.metrics:
            weights, wreport = ctx.weights(mspec)
            if wreport is not None:
                manifest_weights.setdefault(mspec.id, {})[aspect] = wreport
            for pid in ids:
                m = predictions.get((pid, aspect, recipe.split.test_fold))
                if m is None:
                    continue
                rows += ctx.evaluate(mspec, pid, m, weights)
        timing[f"aspect:{aspect}"] = time.perf_counter() - step

    table = pl.DataFrame(rows, schema={"predictor": pl.Utf8, "metric": pl.Utf8, "column": pl.Utf8,
                                       "aspect": pl.Utf8, "value": pl.Float64, "n_proteins": pl.Float64})
    targets = _check_targets(recipe, table)

    manifest = {
        "recipe": recipe.as_dict(),
        "benchmark": recipe.benchmark,
        "plugins": recipe.plugin_hashes,
        "benchmark_sha256": (
            file_sha256(benchmark_root / f"{recipe.benchmark}.yaml") if recipe.benchmark else None
        ),
        "interval": definition(recipe.benchmark).get("interval") if recipe.benchmark else None,
        "recipe_path": str(recipe.path) if recipe.path else None,
        "recipe_sha256": file_sha256(recipe.path) if recipe.path and Path(recipe.path).exists() else None,
        "library": {
            "deepgolab": LIBRARY_VERSION, "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "polars": pl.__version__, **_git_commit(),
        },
        "dataset": ds_info,
        "ontology": {"release_id": ontology.release_id, "relations": list(ontology.relations),
                     "n_terms": int(len(ontology.terms)), "path": str(ds.ontology_path)},
        "tools": _tool_versions(),
        "views": _view_meta(ds),
        "features": feature_info,
        "predictions_from": str(imported) if imported else None,
        "seeds": {"recipe": recipe.seed},
        "folds": manifest_folds,
        "terms": manifest_terms,
        "predictors": manifest_predictors,
        "weights": manifest_weights,
        "cache": {"root": str(cache.root), "enabled": cache.enabled, "force": cache.force,
                  **cache.stats, "entries": cache.entries},
        "only": list(only) if only else None,
        "timing_s": timing,
        "wall_time_s": time.perf_counter() - t0,
        "peak_rss_mb": _peak_rss_mb(),
    }
    report = RunReport(recipe, out, table, targets, manifest, predictions)
    _write_run(report)
    return report


def _views_mentioned(specs, aspects: Sequence[str]) -> set[str]:
    """Every view-like string (containing a ``:``) that the given predictor specs mention.

    Used to decide which ``features:`` entries a run actually needs: a feature whose view name
    appears in no selected predictor's ``views:`` or parameters is not computed, so ``--only``
    works when only one of several embeddings exists.  ``{aspect}`` is substituted first.
    """
    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            yield from (v for i in x.values() for v in strings(i))
        elif isinstance(x, (list, tuple)):
            yield from (v for i in x for v in strings(i))

    out: set[str] = set()
    for spec in specs:
        for aspect in aspects:
            blob = _sub({"views": list(spec.views), "params": spec.params}, aspect)
            out.update(v for v in strings(blob) if ":" in v)
    return out


def _view_meta(ds: Dataset) -> dict[str, Any]:
    from deepgolab.hits import HitTable

    out: dict[str, Any] = {}
    for name, v in ds.proteins.views.items():
        if isinstance(v, HitTable):
            out[name] = {"kind": "hits", "rows": len(v), "meta": v.meta}
        else:
            out[name] = {"kind": type(v).__name__}
    return out


# --------------------------------------------------------------------------------------------------
# one aspect
# --------------------------------------------------------------------------------------------------
class _AspectRun:
    """Everything that happens inside one GO aspect of one recipe."""

    def __init__(self, recipe: Recipe, ds: Dataset, ontology, aspect: str, cache: Cache, log,
                 imported: Path | None = None, shared: dict[str, Any] | None = None):
        self.r, self.ds, self.ontology = recipe, ds, ontology
        self.aspect, self.cache, self.log = aspect, cache, log
        self.imported = imported
        self.shared = {} if shared is None else shared
        self.describe: dict[str, Any] = {}

        which = recipe.labels.which
        self.source = source = ds.labels_propagated if which == "propagated" else ds.labels
        if aspect not in source:
            raise RecipeError(f"dataset {ds.name!r} has no {which} labels for aspect {aspect!r}")
        self.labels = source[aspect]
        if self.labels.terms.ontology != ontology.release_id:
            raise OntologyMismatch(
                f"labels of aspect {aspect!r} carry {self.labels.terms.ontology!r}, "
                f"ontology is {ontology.release_id!r}"
            )
        self.split = _split_for(recipe, ds, aspect)
        have = set(self.labels.proteins.tolist())
        # `fit_proteins='fold'` keeps training proteins without an annotation in this aspect (they get
        # an all-zero label row); the published DeepGOPlus scripts count them in DiamondScore's
        # denominator and in the naive N_total.  Evaluation always uses the labelled proteins only.
        fit_have = set(self.ds.proteins.ids.tolist()) if recipe.labels.fit_proteins == "fold" else have
        self.fit_ids = self._fold_ids(recipe.split.fit_folds, fit_have)
        self.valid_ids = self._fold_ids([recipe.split.valid_fold], fit_have)
        self.test_ids = self._fold_ids([recipe.split.test_fold], have)
        if len(self.fit_ids) == 0:
            raise RecipeError(f"aspect {aspect}: no proteins in folds {recipe.split.fit_folds}")
        if len(self.test_ids) == 0:
            raise RecipeError(f"aspect {aspect}: no proteins in fold {recipe.split.test_fold!r}")
        self.fold_sizes = {"fit": len(self.fit_ids), "valid": len(self.valid_ids), "test": len(self.test_ids),
                           "fit_folds": list(recipe.split.fit_folds), "split": self.split.meta.get("method")}
        self.tune_on_valid = recipe.split.valid_fold not in recipe.split.fit_folds and len(self.valid_ids) > 0

        self.fit_space, self.term_info = self._term_space()
        self.fit_labels = self._labels_of(self.fit_ids).select_terms(self.fit_space)
        self.valid_labels = (self._labels_of(self.valid_ids).select_terms(self.fit_space)
                             if len(self.valid_ids) else None)
        self.truth = self.labels.select_proteins(self.test_ids)

    # ---- folds and terms ------------------------------------------------------------------------
    def _fold_ids(self, folds: Sequence[str], have: set[str], split: Split | None = None) -> np.ndarray:
        s = split or self.split
        sel = np.isin(s.fold.astype(str), list(folds))
        ids = [p for p in s.proteins[sel].tolist() if p in have]
        return np.asarray(ids, dtype=object)

    def _labels_of(self, ids: np.ndarray) -> ProteinTermMatrix:
        """Label rows for ``ids``; unannotated proteins get an all-zero row."""
        return self.labels.select_proteins(ids, missing="empty")

    def _primary(self, space: TermSpace) -> TermSpace:
        """``space`` without the ids that are not primary terms of the release (alt ids, obsolete)."""
        keep = [t for t in space.terms.tolist() if self.ontology.resolve(t) == t]
        return space if len(keep) == len(space) else TermSpace(space.ontology, np.asarray(keep, dtype=object))

    def _term_space(self, aspect: str | None = None,
                    source: str | None = None) -> tuple[TermSpace, dict[str, Any]]:
        aspect = self.aspect if aspect is None else aspect
        spec = self.r.labels
        source = spec.terms if source is None else source
        labels = self.source[aspect]
        base = labels.terms if source == "all" else self.ds.term_space[aspect]
        terms = list(base.terms.tolist())
        info: dict[str, Any] = {"source": source, "n_terms_total": len(labels.terms),
                                "n_terms_selected": len(terms)}
        # a published term list can contain alternative ids (DeepGOZero's terms.pkl does); the
        # ontology refuses them as matrix columns, so they are dropped here and counted
        non_primary = [t for t in terms if self.ontology.resolve(t) != t]
        if non_primary:
            terms = [t for t in terms if self.ontology.resolve(t) == t]
            info["non_primary_terms_dropped"] = {"n": len(non_primary), "examples": non_primary[:5]}
        if spec.exclude_roots:
            roots = set(self.ontology.namespaces().values())
            terms = [t for t in terms if t not in roots]
            info["roots_removed"] = info["n_terms_selected"] - len(terms)
        if spec.min_count:
            sub = labels.select_proteins(self.fit_ids, missing="empty").select_terms(
                TermSpace(base.ontology, np.asarray(terms, dtype=object)))
            counts = np.diff(sub.matrix.tocsc().indptr)
            terms = [t for t, c in zip(terms, counts.tolist()) if c >= spec.min_count]
            info["min_count"] = spec.min_count
        info["n_terms_fitted"] = len(terms)
        if not terms:
            raise RecipeError(f"aspect {aspect}: the term selection is empty")
        return TermSpace(base.ontology, np.asarray(terms, dtype=object)), info

    def _subset(self, ids: np.ndarray) -> ProteinSet:
        return ProteinSet(ids, self.ds.proteins.views)

    # ---- predictors -----------------------------------------------------------------------------
    def _joint(self, terms: str | None = None) -> dict[str, Any]:
        """Term space, protein sets and labels over ALL aspects: one model for the whole dataset.

        ``fit_scope: dataset`` (DeepGOCNN is a single network with one output per term of
        ``terms.pkl`` across MF, BP and CC).  Built once per run and shared by the aspects.
        """
        terms = self.r.labels.terms if terms is None else terms
        key = f"joint:{terms}"
        if key in self.shared:
            return self.shared[key]
        r = self.r
        if r.split.name is not None and "{aspect}" in r.split.name:
            raise RecipeError(f"fit_scope 'dataset' needs one split for every aspect, but split.name "
                              f"is {r.split.name!r}")
        spaces, all_terms, per_aspect = {}, [], {}
        for a in r.aspects:
            space_a, info_a = self._term_space(a, terms)
            spaces[a] = space_a
            all_terms += space_a.terms.tolist()
            per_aspect[a] = info_a["n_terms_fitted"]
        if len(set(all_terms)) != len(all_terms):
            raise RecipeError("fit_scope 'dataset' needs disjoint per-aspect term spaces; this "
                              "dataset puts the same term into two aspects")
        space = TermSpace(self.ontology.release_id, np.asarray(all_terms, dtype=object))
        have: set[str] = set()
        for a in r.aspects:
            have |= set(self.source[a].proteins.tolist())
        fit_have = set(self.ds.proteins.ids.tolist()) if r.labels.fit_proteins == "fold" else have

        def fold_ids(folds: Sequence[str]) -> np.ndarray:
            return self._fold_ids(folds, fit_have)

        def labels_of(ids: np.ndarray) -> ProteinTermMatrix:
            mats = [self.source[a].select_proteins(ids, missing="empty")
                    .select_terms(spaces[a], missing="empty").matrix for a in r.aspects]
            return ProteinTermMatrix(np.asarray(ids, dtype=object), space,
                                     sparse.hstack(mats).tocsr(), kind="labels")

        j = {"space": space, "spaces": spaces, "fold_ids": fold_ids, "labels": labels_of,
             "n_terms": len(space), "terms_per_aspect": per_aspect}
        self.shared[key] = j
        return j

    def run_predictor(self, spec) -> dict[str, ProteinTermMatrix]:
        params = _sub(dict(spec.params), self.aspect)
        fit_folds = spec.fit_folds or self.r.split.fit_folds
        if self.r.split.test_fold in fit_folds:
            raise RecipeError(f"predictor {spec.id!r}: the test fold must never be fitted on")
        joint = spec.fit_scope == "dataset"
        if joint:
            j = self._joint(spec.terms)
            fit_space = j["space"]
            fit_ids = j["fold_ids"](fit_folds)
            fit_labels = j["labels"](fit_ids)
            valid_ids = j["fold_ids"]([self.r.split.valid_fold])
            valid_labels = j["labels"](valid_ids)
            pred_ids = {self.r.split.test_fold: j["fold_ids"]([self.r.split.test_fold]),
                        self.r.split.valid_fold: valid_ids}
        else:
            own = spec.terms is not None and spec.terms != self.r.labels.terms
            fit_space = self._term_space(self.aspect, spec.terms)[0] if own else self.fit_space
            fit_ids = self.fit_ids if list(fit_folds) == list(self.r.split.fit_folds) else self._fold_ids(
                fit_folds, set(self.labels.proteins.tolist()))
            fit_labels = (self.fit_labels if (fit_ids is self.fit_ids and not own)
                          else self._labels_of(fit_ids).select_terms(fit_space))
            valid_ids = self.valid_ids
            valid_labels = (self.valid_labels if not own or self.valid_labels is None
                            else self._labels_of(valid_ids).select_terms(fit_space))
            pred_ids = {self.r.split.test_fold: self.test_ids, self.r.split.valid_fold: self.valid_ids}

        key_common = {
            "dataset": self.ds.name, "aspect": "*" if joint else self.aspect,
            "ontology": self.ontology.release_id,
            "relations": list(self.ontology.relations), "labels": self.r.labels.model_dump(mode="json"),
            "split": self.r.split.model_dump(mode="json"), "fit_ids": _ids_hash(fit_ids),
            "terms": _ids_hash(fit_space.terms), "predictor": {"name": spec.name, "params": params},
            "postprocess": [s.model_dump(mode="json") for s in self.r.postprocess],
            "seed": self.r.seed, "library": LIBRARY_VERSION,
        }
        # a predictor that is not fitted on the validation fold may use it (early stopping), and its
        # validation predictions are what a combiner tunes its weights on
        vf, tf = self.r.split.valid_fold, self.r.split.test_fold
        use_valid = vf not in fit_folds and len(valid_ids) > 0
        # one job per fold to predict: (fold, prediction ids, folds to fit on, fit ids, fit labels)
        jobs = [(tf, pred_ids[tf], list(fit_folds), fit_ids, fit_labels)]
        if use_valid:
            jobs.append((vf, pred_ids[vf], list(fit_folds), fit_ids, fit_labels))
        elif spec.valid_fit_folds and len(valid_ids):
            # DeepGOPlus tunes alpha on validation DiamondScore scores built from the training fold
            # alone (alphas.py uses valid_diamond.res), while the test scores come from train+valid
            # (evaluate_cafa3.py).  A second fit on `valid_fit_folds` gives honest validation scores.
            vff = list(spec.valid_fit_folds)
            if vf in vff or tf in vff:
                raise RecipeError(f"predictor {spec.id!r}: valid_fit_folds must contain neither the "
                                  f"validation fold {vf!r} nor the test fold {tf!r}")
            vfi = (self._joint(spec.terms)["fold_ids"](vff) if joint
                   else self._fold_ids(vff, set(self.labels.proteins.tolist())))
            vfl = (self._joint(spec.terms)["labels"](vfi) if joint
                   else self._labels_of(vfi).select_terms(fit_space))
            jobs.append((vf, pred_ids[vf], vff, vfi, vfl))

        # predictions computed elsewhere (a cluster) come first: a predictor that is not fitted here
        # needs neither its model nor its views, which may not exist on this machine at all
        # (imported score files are per aspect, so they are asked for by this aspect's proteins even
        # when the predictor is fitted jointly over all aspects)
        wanted = {fold: (self.test_ids if fold == tf else self.valid_ids)
                  for fold, ids, *_ in jobs if len(ids)}
        taken = self._import_predictions(spec.id, wanted)
        if taken is not None:
            self.describe[spec.id] = {"name": spec.name, "params": params, "fit_folds": list(fit_folds),
                                      "n_fit": 0, "n_terms": len(self.fit_space), "fitted_in_this_run": False,
                                      "imported_from": str(self.imported), "model": None}
            return taken

        model = _build_with_ontology("predictor", {"name": spec.name, **params}, self.ontology)
        needed = [_sub(v, self.aspect) for v in spec.views] + list(model.required_views)
        for v in dict.fromkeys(needed):
            if not self.ds.proteins.has(v):
                raise RecipeError(
                    f"predictor {spec.id!r} needs view {v!r}, which dataset {self.ds.name!r} does not have "
                    f"(views: {sorted(self.ds.proteins.views)})"
                )
        fitted: dict[str, Any] = {}
        out: dict[str, ProteinTermMatrix] = {}

        # `model` was built above to ask for its required views; it is unfitted, so the first job
        # uses it and only a further job (a second fit on other folds) builds another instance.
        spare = [model]

        def produce(ids, folds_, ids_fit, labels_fit):
            key = tuple(folds_)
            if key not in fitted:
                m = (spare.pop() if spare else
                     _build_with_ontology("predictor", {"name": spec.name, **params}, self.ontology))
                self._fit(m, spec, ids_fit, labels_fit, fit_space,
                          self._subset(valid_ids) if (use_valid and key == tuple(fit_folds)) else None,
                          valid_labels if (use_valid and key == tuple(fit_folds)) else None)
                fitted[key] = m
            return self._postprocess(spec.id, fitted[key].predict(self._subset(ids)))

        for fold, ids, folds_, ids_fit, labels_fit in jobs:
            if not len(ids):
                continue
            key = dict(key_common, fold=fold, ids=_ids_hash(ids), fit_ids=_ids_hash(ids_fit),
                       fit_folds=list(folds_))
            m = self.cache.matrix("prediction", key,
                                  lambda i=ids, f=folds_, fi=ids_fit, fl=labels_fit: produce(i, f, fi, fl))
            if joint:   # one joint prediction, split by aspect for the evaluation
                m = m.select_proteins(self.test_ids if fold == tf else self.valid_ids)
            out[fold] = self._restrict(m)
        self.describe[spec.id] = {"name": spec.name, "params": params, "fit_folds": list(fit_folds),
                                  "fit_scope": spec.fit_scope, "terms": spec.terms or self.r.labels.terms,
                                  "valid_fit_folds": list(spec.valid_fit_folds or []) or None,
                                  "n_fit": len(fit_ids), "n_terms": len(fit_space),
                                  "fitted_in_this_run": sorted("+".join(k) for k in fitted),
                                  "model": (next(iter(fitted.values())).describe() if fitted else None)}
        return out

    def _import_predictions(self, pid: str, wanted: dict[str, np.ndarray]):
        """Score matrices of ``pid`` written by another run (`--predictions-from`), or None."""
        if self.imported is None:
            return None
        files = {f: self.imported / "predictions" / f"{pid}__{self.aspect}__{f}.npz" for f in wanted}
        present = {f: p for f, p in files.items() if p.exists()}
        if not present:
            return None
        if set(present) != set(files):
            raise RecipeError(f"--predictions-from {self.imported}: predictor {pid!r} aspect "
                              f"{self.aspect!r} has {sorted(present)} but needs {sorted(files)}")
        out = {}
        for fold, path in present.items():
            m = ProteinTermMatrix.load(path)
            if m.terms.ontology != self.ontology.release_id:
                raise OntologyMismatch(f"{path} carries {m.terms.ontology!r}, "
                                       f"this run uses {self.ontology.release_id!r}")
            miss = set(wanted[fold].tolist()) - set(m.proteins.tolist())
            if miss:
                raise RecipeError(f"{path}: {len(miss)} of {len(wanted[fold])} proteins of fold "
                                  f"{fold!r} are missing (e.g. {sorted(miss)[:3]})")
            out[fold] = self._restrict(m.select_proteins(wanted[fold]))
            self.log(f"[{self.aspect}] imported {pid} / {fold} from {path}")
        return out

    def _fit(self, model, spec, fit_ids: np.ndarray, fit_labels: ProteinTermMatrix, fit_space: TermSpace,
             valid_set: ProteinSet | None, valid_labels: ProteinTermMatrix | None) -> None:
        t = time.perf_counter()
        if os.environ.get("PROTFUNC_NO_TRAIN") and getattr(model, "trains", False):
            # on a machine where training is not allowed (docs/recipes.md, "Running on a cluster"): a missing cache
            # entry is an error that names the predictor, instead of a silent multi-hour fit
            raise RecipeError(
                f"predictor {spec.id!r} [{self.aspect}] is not in the prediction cache and would have to be trained, "
                "but PROTFUNC_NO_TRAIN is set: train it on the cluster and copy its cache entries here")
        model.fit(self._subset(fit_ids), fit_labels, valid_set, valid_labels)
        self.log(f"[{self.aspect}] fitted {spec.id} on {len(fit_ids)} proteins "
                 f"x {len(fit_space)} terms in {time.perf_counter() - t:.1f} s")

    def _postprocess(self, pid: str, m: ProteinTermMatrix) -> ProteinTermMatrix:
        for step in self.r.postprocess:
            if step.apply_to is not None and pid not in step.apply_to:
                continue
            spec = {"name": step.name, **_sub(dict(step.params), self.aspect)}
            fn = _build_with_ontology("postprocess", spec, self.ontology)
            m = fn(m)
        return m

    def _restrict(self, m: ProteinTermMatrix) -> ProteinTermMatrix:
        want = self.r.labels.predict_terms
        if want == "same":
            return m
        target = self.labels.terms if want == "all" else self.ds.term_space[self.aspect]
        return m.select_terms(self._primary(target), missing="empty")

    # ---- combiner -------------------------------------------------------------------------------
    def run_combiner(self, spec, predictions) -> dict[str, ProteinTermMatrix]:
        vf, tf = self.r.split.valid_fold, self.r.split.test_fold
        test_scores = [predictions[(c, self.aspect, tf)] for c in spec.components]
        cls = resolve("combiner", spec.name)
        params = _sub(dict(spec.params), self.aspect)
        if _wants(cls, "ontology"):
            params.setdefault("ontology", self.ontology)
        if _wants(cls, "metric") and "metric" not in params:
            params["metric"] = _fmax_on(self.ontology)
        # a combiner whose weights are given in the recipe (DeepGOPlus on CAFA3 uses the fixed alphas
        # of evaluate_cafa3.py) needs no validation scores at all
        comb = cls((), **params)
        tuned = None
        if comb.needs_validation:
            missing = [c for c in spec.components if (c, self.aspect, vf) not in predictions]
            if not len(self.valid_ids) or missing:
                raise RecipeError(
                    f"combiner {spec.id!r} tunes its weights on the {vf!r} fold, but {missing or 'it'} "
                    f"has no prediction there; a component fitted on {vf!r} needs `valid_fit_folds`"
                )
            valid_scores = [predictions[(c, self.aspect, vf)] for c in spec.components]
            # the components are already fitted and predicted; the weights are fitted on the validation
            # scores alone (`from_scores`), so the test scores never take part in the tuning
            comb = cls.from_scores(valid_scores, self._labels_of(self.valid_ids), **params)
            tuned = {"fold": vf, "n_proteins": len(self.valid_ids)}
        out = {tf: self._restrict(self._postprocess(spec.id, comb.combine(test_scores)))}
        self.describe[spec.id] = {"name": spec.name, "components": list(spec.components),
                                  "weights": getattr(comb, "alphas", None), "tuned_on": tuned}
        return out

    # ---- weights and metrics ----------------------------------------------------------------------
    def weights(self, mspec) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        w = mspec.weights
        if w is None or w.kind == "none":
            return None, None
        source = self.ds.labels_propagated if w.labels == "propagated" else self.ds.labels
        labels = source[self.aspect]
        have = set(labels.proteins.tolist())
        ids = self._fold_ids(w.folds, have)
        if len(ids) == 0:
            raise RecipeError(f"weights for {mspec.id!r}: folds {w.folds} hold no labelled protein")
        terms = self.truth.terms
        if w.kind == "deepgo_ic" and w.scope == "published":
            raw = self.split.meta.get("propagated_counts", {})
            if not set(w.folds).issubset(raw) or self.split.meta.get("aspect") != self.aspect:
                raise RecipeError("published counts require a matching split built with published_counts: true")
            counts = Counter()
            for fold in w.folds:
                counts.update(raw[fold])
            vec, rep = deepgo_ic_from_counts(self.ontology, terms, counts)
            rep["scope"] = w.scope
        elif w.kind == "deepgo_ic":
            # one annotation set per (aspect, fold); with scope='dataset' the counts and the parent
            # lookup run over the terms of all aspects, as `calculate_ic` does on a CAFA3 pickle
            aspects = [self.aspect] if w.scope == "aspect" else sorted(source)
            parts, names, n_rows = [], [], 0
            for a in aspects:
                lab = source[a]
                hv = set(lab.proteins.tolist())
                names += [t for t in lab.terms.terms.tolist()]
                for f in w.folds:
                    # always this aspect's folds: `scope='dataset'` adds the *other aspects' terms of
                    # the same proteins*, which is what one annotation set per protein means
                    sel = self._fold_ids([f], hv)
                    if len(sel):
                        parts.append(lab.select_proteins(sel))
                        n_rows += len(sel)
            union = TermSpace(terms.ontology, np.asarray(list(dict.fromkeys(names)), dtype=object))
            full, rep = deepgo_information_content(self.ontology, parts, union)
            pos = {t: i for i, t in enumerate(union.terms.tolist())}
            vec = np.array([full[pos[t]] if t in pos else 0.0 for t in terms.terms.tolist()])
            rep |= {"scope": w.scope, "aspects_counted": aspects, "n_label_rows": n_rows}
        elif w.kind == "cafa_eia":
            m = labels.select_proteins(ids)
            prim = self._primary(m.terms)
            if prim != m.terms:
                m = m.select_terms(prim)
            vec, rep = cafa2_eia(self.ontology, m, terms)
        else:
            m = labels.select_proteins(ids)
            prim = self._primary(m.terms)
            if prim != m.terms:
                m = m.select_terms(prim)
            vec, rep = information_accretion(self.ontology, m, terms)
        rep |= {"folds": list(w.folds), "labels": w.labels, "n_proteins": len(ids)}
        return vec, rep

    def evaluate(self, mspec, pid: str, pred: ProteinTermMatrix, weights) -> list[dict[str, Any]]:
        params = _sub(dict(mspec.params), self.aspect)
        thr = mspec.threshold_values()
        if mspec.is_block:
            fn = M.cafa_eval if mspec.name == "cafa_eval" else M.deepgo_eval
            kw: dict[str, Any] = dict(params)
            # DeepGOPlus thresholds every CNN output before adding its ancestors.
            # Use a single synthetic row to recover the vocabulary after propagation.
            source = kw.pop("joint_zero_from", None)
            if source is not None:
                spec = next((p for p in self.r.predictors if p.id == source), None)
                if mspec.name != "deepgo_eval" or spec is None or spec.fit_scope != "dataset":
                    raise RecipeError("joint_zero_from requires a joint predictor and deepgo_eval")
                comb = self.r.combiner
                if pid == source or (comb and pid == comb.id and source in comb.components):
                    space = self._joint(spec.terms)["space"]
                    support = ProteinTermMatrix(["support"], space, np.ones((1, len(space)), np.float32))
                    support = self._postprocess(source, support)
                    if pid != source:
                        support = self._postprocess(pid, support)
                    kw["zero_terms"] = support.terms.terms[support.matrix.indices]
            truth = self.truth
            extra_rows: list[tuple[str, float]] = []
            mode = kw.pop("mode", "full")
            if mode not in ("full", "partial"):
                raise RecipeError(f"metric {mspec.id!r}: mode must be 'full' or 'partial', got {mode!r}")
            if mode == "partial":
                # CAFA "partial" mode: only benchmark proteins with at least one non-root predicted term are
                # evaluated (CAFA2 cafa_eval_seq_curve.m, `pred_index = find(preeval.covered)`)
                truth, n_all, n_cov = _covered_only(pred, truth, self.ontology)
                extra_rows = [("n_benchmark", float(n_all)), ("coverage_benchmark", n_cov / max(n_all, 1))]
            if thr is not None:
                kw["thresholds"] = thr
            if weights is not None:
                kw["ia"] = weights
                kw["ia_terms"] = self.truth.terms
            df = fn(pred, truth, self.ontology, **kw)
            # with `propagate full` a prediction spans all three namespaces, so an evaluation block
            # with per_aspect=True returns a row per namespace; only this aspect's row is ours
            ns = ASPECT_NAMESPACE.get(self.aspect)
            if ns is not None and df.height > 1 and ns in df["aspect"].to_list():
                df = df.filter(pl.col("aspect") == ns)
            rows = [{"predictor": pid, "metric": mspec.id, "column": c, "aspect": self.aspect, "value": v,
                     "n_proteins": float(len(truth.proteins))} for c, v in extra_rows]
            for row in df.iter_rows(named=True):
                n = float(row.get("n_proteins") or 0.0)
                for col, val in row.items():
                    if col in ("aspect", "n_proteins") or val is None:
                        continue
                    rows.append({"predictor": pid, "metric": mspec.id, "column": col,
                                 "aspect": self.aspect, "value": float(val), "n_proteins": n})
            return rows
        fn = resolve("metric", mspec.name)
        res = fn(pred, self.truth, self.ontology, **params)
        if isinstance(res, dict) and getattr(fn, "one_column_per_key", False):
            # a metric that returns one value per term (`term.auroc`): the keys are the columns
            return [{"predictor": pid, "metric": mspec.id, "column": k, "aspect": self.aspect,
                     "value": float(v), "n_proteins": float(len(self.truth.proteins))}
                    for k, v in res.items() if v is not None]
        return [{"predictor": pid, "metric": mspec.id, "column": mspec.name, "aspect": self.aspect,
                 "value": float(v), "n_proteins": float(len(self.truth.proteins))}
                for v in _single(res)]


def _covered_only(
    pred: ProteinTermMatrix, truth: ProteinTermMatrix, ontology
) -> tuple[ProteinTermMatrix, int, int]:
    """``truth`` restricted to the proteins that ``pred`` scores on at least one non-root term.

    Also returns the benchmark size and the number of such proteins."""
    roots = set(ontology.namespaces().values())
    keep = np.array([t not in roots for t in pred.terms.terms.tolist()], dtype=bool)
    m = pred.matrix[:, np.flatnonzero(keep)]
    has = dict(zip(pred.proteins.tolist(), (np.diff(m.indptr) > 0).tolist()))
    ids = [p for p in truth.proteins.tolist() if has.get(p, False)]
    return truth.select_proteins(np.asarray(ids, dtype=object)), len(truth.proteins), len(ids)


def _fmax_on(ontology):
    """Default tuning objective of a combiner: the CAFA Fmax of the aspect (higher is better)."""

    def metric(pred: ProteinTermMatrix, truth: ProteinTermMatrix) -> float:
        df = M.cafa_eval(pred, truth, ontology, per_aspect=False)
        v = df["fmax"][0]
        return float(v) if v is not None else 0.0

    return metric


def _single(res) -> list[float]:
    if isinstance(res, dict):
        return [float(v) for v in res.values() if v is not None][:1] or [float("nan")]
    return [float(res)]


def _ids_hash(ids) -> str:
    import hashlib

    h = hashlib.sha256()
    for x in np.asarray(ids).tolist():
        h.update(str(x).encode())
        h.update(b"\0")
    return h.hexdigest()[:32]


# --------------------------------------------------------------------------------------------------
# targets and output
# --------------------------------------------------------------------------------------------------
def _check_targets(recipe: Recipe, table: pl.DataFrame) -> list[TargetResult]:
    out = []
    for t in recipe.targets:
        df = table.filter((pl.col("predictor") == t.predictor) & (pl.col("metric") == t.metric)
                          & (pl.col("column") == t.column) & (pl.col("aspect") == t.aspect))
        obtained = None if df.height == 0 else float(df["value"][0])
        out.append(TargetResult(t.predictor, t.metric, t.column, t.aspect, t.value, obtained,
                                float(t.tolerance), t.source))
    return out


def _write_run(report: RunReport) -> None:
    out = report.out_dir
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for (pid, aspect, fold), m in report.predictions.items():
        m.save(out / "predictions" / f"{pid}__{aspect}__{fold}")
    report.metrics.write_parquet(out / "metrics.parquet")
    (out / "metrics.md").write_text(metrics_markdown(report))
    (out / "manifest.json").write_text(json.dumps(report.manifest, indent=1, default=str))
    (out / "reproduction.md").write_text(reproduction_markdown(report))
    if report.recipe.path and Path(report.recipe.path).exists():
        (out / "recipe.yaml").write_text(Path(report.recipe.path).read_text())


def metrics_markdown(report: RunReport) -> str:
    r = report.recipe
    lines = [f"# {r.name}: metrics", "", r.description.strip(), "",
             f"Dataset `{r.dataset.name}`, ontology `{report.manifest['ontology']['release_id']}`, "
             f"relations `{', '.join(report.manifest['ontology']['relations'])}`.", ""]
    df = report.metrics
    for metric in df["metric"].unique(maintain_order=True).to_list():
        sub = df.filter(pl.col("metric") == metric)
        cols = [c for c in ("fmax", "smin", "aupr", "wfmax", "precision", "recall", "coverage")
                if c in sub["column"].unique().to_list()]
        cols += [c for c in sub["column"].unique().to_list() if c not in cols]
        lines += [f"## {metric}", "",
                  "| predictor | aspect | " + " | ".join(cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
        for pid in sub["predictor"].unique(maintain_order=True).to_list():
            for aspect in r.aspects:
                row = sub.filter((pl.col("predictor") == pid) & (pl.col("aspect") == aspect))
                if row.height == 0:
                    continue
                vals = {c: v for c, v in zip(row["column"].to_list(), row["value"].to_list())}
                cells = [f"{vals[c]:.3f}" if c in vals else "" for c in cols]
                lines.append(f"| {pid} | {aspect} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def reproduction_markdown(report: RunReport) -> str:
    r = report.recipe
    n_ok = sum(1 for t in report.targets if t.passed)
    lines = [f"# {r.name}: reproduction", "", r.description.strip(), "",
             f"{n_ok} of {len(report.targets)} targets within tolerance.",
             f"Run wall time {report.manifest['wall_time_s']:.1f} s, "
             f"peak RSS {report.manifest['peak_rss_mb']:.0f} MB.", "",
             "| predictor | metric | column | aspect | published | obtained | abs. diff | tol | result |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in report.targets:
        got = "n/a" if t.obtained is None else f"{t.obtained:.3f}"
        diff = "n/a" if t.difference is None else f"{t.difference:.3f}"
        lines.append(f"| {t.predictor} | {t.metric} | {t.column} | {t.aspect} | {t.published:.3f} | {got} | "
                     f"{diff} | {t.tolerance:g} | {'PASS' if t.passed else 'FAIL'} |")
    lines += ["", "## Sources of the published numbers", ""]
    for t in report.targets:
        lines.append(f"* `{t.predictor}` / {t.column} / {t.aspect}: {t.source}")
    return "\n".join(lines) + "\n"
