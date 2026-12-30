"""Execute a compiled fold study. Outer test labels never enter fitting or model selection."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..datasets import Dataset
from ..pretrained import digest
from ..types import ProteinTermMatrix, TermSpace
from .builder import _matrix, build, verify
from .experiment import _align_features, align
from .fitting import Pipeline
from .scoring import ensemble, evaluate, pool, summary
from .study import component, load_study


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _project(pred, truth, changes):
    if changes is None:
        return pred
    mapping = changes["mapping"]
    if any(t not in mapping for t in pred.terms.terms):
        raise ValueError("Prediction has terms outside the training graph mapping")
    aligned, _ = align(pred, truth, mapping, changes["known"])
    # Keep a score column only when this member had a source for it. The
    # evaluator separately restores the full ground truth when computing recall.
    possible = sorted({target for t in pred.terms.terms for target in mapping[t]})
    return aligned.select_terms(possible)


def _rebase_training(labels, changes, test_ontology):
    if changes is None or test_ontology is None:
        return labels
    mapping = changes["mapping"]
    space = TermSpace(test_ontology.release_id, sorted({t for vs in mapping.values() for t in vs}))
    return ProteinTermMatrix.from_triples(
        labels.proteins,
        space,
        ((p, new, 1.0) for p, term, _ in labels.triples() for new in mapping.get(term, [])),
        kind="labels",
    )


def _ontology(ds, point):
    if ds.ontology_path is None:
        return None
    return ds.ontology(relations=tuple(point["ontology"].get("relations", ["is_a", "part_of"])))


def run_study(recipe, out=None, *, benchmark_dir=None, cache=None, trust_plugins=False):
    cfg, spec = load_study(recipe, trust_plugins)
    out = Path(out or Path("runs") / cfg.name)
    if benchmark_dir and out.resolve().is_relative_to(Path(benchmark_dir).resolve()):
        raise ValueError("Keep run outputs outside the benchmark")
    out.mkdir(parents=True, exist_ok=False)
    path = Path(benchmark_dir) if benchmark_dir else out / "benchmark"
    if not benchmark_dir:
        build(recipe, path, cache=cache, trust_plugins=trust_plugins)
    verify(path)
    if yaml.safe_load((path / "recipe.yaml").read_text()) != spec:
        raise ValueError("Frozen benchmark does not match the study or its plugin versions")
    (out / "experiment.yaml").write_bytes(Path(recipe).read_bytes())
    models, combiner, post = cfg.pipeline()
    records = dict(
        resolved_pipeline={"predictors": models, "combiner": combiner, "postprocess": post},
        benchmark_sha256=digest(path / "manifest.json"),
        plugins=spec["plugin_hashes"],
        recipe_sha256=digest(Path(recipe)),
        folds=[],
    )
    start = Dataset.load(path / "start")
    a = spec["aspect"]
    historical = start.labels_propagated[a]
    ontology = _ontology(start, spec)
    parts = json.loads((path / "folds.json").read_text())
    groups = parts["folds"]
    all_ids = [p for group in groups for p in group]
    labels = historical.select_proteins(all_ids)

    def filter_labels(purpose, default):
        file = path / (purpose + "_truth.json")
        if not file.exists():
            return default
        data = json.loads(file.read_text())
        return _matrix(list(data), data, default.terms.ontology)

    cv_labels = filter_labels("cv", labels)
    cv_ids = set(cv_labels.proteins)
    test = cfg.evaluation.independent_test
    cv = cfg.evaluation.cross_validation
    metrics = cfg.evaluation.metrics
    k = cfg.training.split.folds
    temporal = "end" in spec
    changes = None
    if temporal:
        end = Dataset.load(path / "end")
        _align_features(start, end)
        changes = json.loads((path / "changes.json").read_text())
        test_ids = end.splits["benchmark"].ids("test").tolist()
        test_ontology = _ontology(end, spec["end"])
    else:
        end = start
        test_ids = parts["independent"]
        test_ontology = ontology
    if test:
        panel = filter_labels("holdout", end.labels_propagated[a])
        positives = set(panel.proteins)
        test_ids = [p for p in test_ids if p in positives]
        if not test_ids:
            raise ValueError("No eligible independent test proteins")
        external = end.proteins.subset(test_ids)
        truth = panel.select_proteins(test_ids)
        ref = _rebase_training(labels, changes, test_ontology)
    rows = []
    oof = []
    independent = []
    method = component(test.ensemble)["name"] if test else None

    def external_score(model, directory):
        pred = _project(model.predict(external), truth, changes)
        pred.save(directory / "independent.npz")
        return pred, evaluate(metrics, pred, truth, test_ontology, ref)

    for fold in range(k or 1):
        directory = out / f"fold-{fold + 1}"
        directory.mkdir()
        model = Pipeline(cfg, start.proteins, labels, ontology)
        if k:
            hold = groups[fold]
            remaining = [g for i, g in enumerate(groups) if i != fold]
            if model.needs_validation and len(remaining) < 2:
                raise ValueError("Tuning requires at least three outer folds")
            valid = remaining.pop(0) if model.needs_validation else []
            fit = [p for g in remaining for p in g]
        else:
            fit, valid = groups
            hold = valid
        model.fit(fit, valid, refit=bool(k))
        model.save(directory)
        write(directory / "members.json", dict(fit=fit, validation=valid, held_out=hold if k else []))
        info = {"fold": fold + 1, "selection": model.selection}
        if cv.enabled:
            targets = [p for p in hold if p in cv_ids]
            if not targets:
                raise ValueError("No eligible held-out proteins in fold")
            pred = model.predict(start.proteins.subset(targets))
            pred.save(directory / "held-out.npz")
            if k:
                oof.append(pred)
            row = evaluate(metrics, pred, cv_labels, ontology, labels.select_proteins(model.train.ids))
            rows.append(row)
            if "per_fold" in cv.report:
                info["held_out" if k else "validation"] = row
        if test:
            pred, info["independent"] = external_score(model, directory)
            independent.append(pred)
        records["folds"].append(info)
        write(directory / "metrics.json", info)
        del model
    if cv.enabled and k:
        combined = pool(oof)
        if set(combined.proteins) != (set(all_ids) & cv_ids):
            raise ValueError("Missing out-of-fold predictions")
        combined.save(out / "out-of-fold.npz")
        stats = summary(rows)
        if "pooled" in cv.report:
            stats["pooled"] = evaluate(metrics, combined, cv_labels, ontology, labels)
            # Fold-local output vocabularies differ. Union coverage alone would
            # count labels unavailable to the member that actually scored a row.
            stats["pooled"]["coverage"]["covered_positives"] = sum(
                r["coverage"]["covered_positives"] for r in rows
            )
        records["cross_validation"] = {
            n: v for n, v in stats.items() if n in cv.report or n == "folds_scored"
        }
    if test:
        records["independent_test"] = {
            "strategy": method,
            **summary([r["independent"] for r in records["folds"]]),
        }
        if method == "retrain":
            model = Pipeline(cfg, start.proteins, labels, ontology)
            valid = groups[-1] if model.needs_validation else []
            fit = all_ids[: -len(valid)] if valid else all_ids
            model.fit(fit, valid, refit=True)
            directory = out / "retrained"
            directory.mkdir()
            model.save(directory)
            pred, score = external_score(model, directory)
            records["independent_test"].update(retrained=score, selection=model.selection)
        elif method != "individual":
            pred = ensemble(independent, test.ensemble)
            pred.save(out / "ensemble.npz")
            records["independent_test"]["ensemble"] = evaluate(metrics, pred, truth, test_ontology, ref)
    write(out / "metrics.json", records)
    return records
