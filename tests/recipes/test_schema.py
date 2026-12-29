"""Strict validation of the recipe schema: what must be rejected, and with which message."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from deepgolab.recipe import DEFAULT_TOLERANCE, Recipe

RECIPES = Path(__file__).resolve().parents[2] / "recipes"

MINIMAL = """
name: m
dataset: cafa3_deepgoplus
split: {name: time_cafa3}
predictors: [{name: naive}]
metrics: [{name: cafa_eval}]
"""


def parse(text: str) -> Recipe:
    return Recipe.parse(text)


def edit(**changes) -> str:
    """The minimal recipe with top-level keys replaced or added."""
    d = yaml.safe_load(MINIMAL)
    d.update(changes)
    return yaml.safe_dump(d)


def test_minimal_recipe_and_its_defaults():
    r = parse(MINIMAL)
    assert r.aspects == ["mf", "bp", "cc"]
    assert r.labels.which == "propagated" and r.labels.terms == "all"
    assert r.split.fit_folds == ["train"] and r.split.test_fold == "test"
    assert r.ontology.relations == ("is_a", "part_of")
    assert r.predictors[0].id == "naive" and r.metrics[0].id == "cafa_eval"
    assert r.targets == [] and r.seed == 0


@pytest.mark.parametrize("text, message", [
    (edit(nonsense=1), "nonsense"),
    (edit(dataset="not_a_dataset"), "no dataset named"),
    (edit(predictors=[{"name": "not_a_predictor"}]), "no predictor named"),
    (edit(metrics=[{"name": "Fmax"}]), "neither an evaluation block"),
    (edit(postprocess=[{"name": "nope"}]), "no postprocess named"),
    (edit(split={"name": "a", "spec": {"name": "random"}}), "exactly one of"),
    (edit(split={}), "exactly one of"),
    (edit(split={"spec": {"fractions": {}}}), "needs a `name`"),
    (edit(split={"name": "s", "fit_folds": ["train", "test"]}), "test fold"),
    (edit(aspects=["mf", "xx"]), "unknown aspects"),
    (edit(aspects=[]), "must not be empty"),
    (edit(predictors=[{"name": "naive", "id": "a"}, {"name": "naive", "id": "a"}]), "duplicate predictor id"),
    (edit(metrics=[{"name": "cafa_eval"}, {"name": "cafa_eval"}]), "duplicate metric id"),
    (edit(predictors=[]), "at least one predictor"),
    (edit(metrics=[]), "at least one metric"),
    (edit(labels={"min_count": 0}), "min_count"),
    (edit(ontology={"relations": ["part_of"]}), "must contain 'is_a'"),
    (edit(combiner={"name": "weighted_sum", "components": ["naive", "ghost"]}), "not predictors"),
    (edit(combiner={"name": "weighted_sum", "components": ["naive"]}), "at least two components"),
    (edit(combiner={"name": "weighted_sum", "id": "naive", "components": ["naive", "naive"]}), "collides"),
    (edit(metrics=[{"name": "cafa.fmax", "weights": {"kind": "deepgo_ic"}}]), "only applies"),
    (edit(metrics=[{"name": "cafa_eval",
                    "weights": {"kind": "information_accretion", "scope": "dataset"}}]), "per namespace"),
])
def test_invalid_recipes_are_rejected(text, message):
    with pytest.raises(ValueError, match=message):
        parse(text)


@pytest.mark.parametrize("target, message", [
    ({"predictor": "ghost", "metric": "cafa_eval", "aspect": "mf", "value": 1, "source": "x"},
     "unknown predictor"),
    ({"predictor": "naive", "metric": "ghost", "aspect": "mf", "value": 1, "source": "x"},
     "unknown metric"),
    ({"predictor": "naive", "metric": "cafa_eval", "aspect": "zz", "value": 1, "source": "x"},
     "aspect"),
    ({"predictor": "naive", "metric": "cafa_eval", "aspect": "mf", "value": 1, "source": "  "},
     "needs a `source`"),
    ({"predictor": "naive", "metric": "cafa_eval", "aspect": "mf", "value": 1},
     "source"),
    ({"predictor": "naive", "metric": "cafa_eval", "aspect": "mf", "value": 1, "source": "x",
      "tolerance": -1}, "tolerance"),
])
def test_invalid_targets_are_rejected(target, message):
    with pytest.raises(ValueError, match=message):
        parse(edit(targets=[target]))


def test_a_target_in_an_aspect_the_recipe_does_not_evaluate_is_rejected():
    with pytest.raises(ValueError, match="not evaluated"):
        parse(edit(aspects=["mf"], targets=[{"predictor": "naive", "metric": "cafa_eval", "aspect": "bp",
                                             "value": 1.0, "source": "x"}]))


def test_default_tolerances_follow_the_column():
    r = parse(edit(targets=[
        {"predictor": "naive", "metric": "cafa_eval", "aspect": "mf", "value": 0.5, "source": "x"},
        {"predictor": "naive", "metric": "cafa_eval", "column": "smin", "aspect": "mf", "value": 9.0,
         "source": "x"},
    ]))
    assert r.targets[0].tolerance == DEFAULT_TOLERANCE["fmax"] == 0.005
    assert r.targets[1].tolerance == DEFAULT_TOLERANCE["smin"] == 0.05


def test_threshold_specification():
    thresholds = {"start": 0.0, "stop": 1.005, "step": 0.01}
    r = parse(edit(metrics=[{"name": "deepgo_eval", "thresholds": thresholds}]))
    thr = r.metrics[0].threshold_values()
    assert len(thr) == 101 and thr[0] == 0.0 and thr[-1] == pytest.approx(1.0)
    r2 = parse(edit(metrics=[{"name": "deepgo_eval", "thresholds": [0.1, 0.9]}]))
    assert list(r2.metrics[0].threshold_values()) == [0.1, 0.9]
    assert parse(MINIMAL).metrics[0].threshold_values() is None


def test_aspect_placeholder_in_a_split_name_and_a_view():
    r = parse(edit(split={"name": "identity50_{aspect}"},
                   predictors=[{"name": "diamond_score", "params": {"view": "hits:diamond_{aspect}"}}]))
    assert r.split.name.format(aspect="bp") == "identity50_bp"
    assert r.predictors[0].params["view"].format(aspect="bp") == "hits:diamond_bp"


@pytest.mark.parametrize("path", sorted(RECIPES.glob("*.yaml")))
def test_the_committed_recipes_validate(path):
    r = Recipe.load(path)
    assert r.name == path.stem
    if not r.targets:
        # a recipe may report new results instead of reproducing published ones, but then it has to
        # say so in its description, so that an empty `targets` is never an oversight
        assert "NO TARGETS" in r.description or "NEW RESULTS" in r.description, (
            "a recipe without targets must state in its description that it reports new results"
        )
    for t in r.targets:
        if r.name == "deepgozero_swissprot" and t.metric == "table8_auc":
            assert "Journal Table 8, AUC (trained)" in t.source
            assert "https://pmc.ncbi.nlm.nih.gov/articles/PMC9235501/" in t.source
        else:
            assert "txt/" in t.source, "every target must name the paper text file it was copied from"
    assert np.isfinite([t.value for t in r.targets]).all()


def test_published_counts_require_propagated_deepgo_labels():
    from deepgolab.recipe import WeightSpec

    WeightSpec(kind="deepgo_ic", scope="published")
    with pytest.raises(ValueError, match="published counts"):
        WeightSpec(kind="deepgo_ic", scope="published", labels="direct")
    with pytest.raises(ValueError, match="published counts"):
        WeightSpec(kind="information_accretion", scope="published")


def test_published_counts_retain_parents_outside_the_eval_vocabulary():
    from deepgolab._recipe.weights import deepgo_ic_from_counts
    from deepgolab.types import TermSpace

    class Ontology:
        relations = ["is_a", "part_of"]

        def parents(self, term):
            return [("part_of", "other_namespace"), ("is_a", "root")]

    counts = {"root": 40, "other_namespace": 12, "child": 3}
    terms = TermSpace("go:test", ["child", "absent"])
    result, report = deepgo_ic_from_counts(Ontology(), terms, counts)
    np.testing.assert_allclose(result, [2, 0])
    assert report["n_annotated"] == 1
