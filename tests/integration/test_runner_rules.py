"""The rules the runner must keep, each checked end to end on the synthetic dataset.

* one ontology release per run (``OntologyMismatch`` otherwise),
* a predictor never sees a test protein while fitting (spy predictor),
* a failing step aborts the run and writes nothing,
* the cache returns the same numbers and ``--force`` recomputes them.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.predictors_base import Predictor
from deepgolab.recipe import Recipe
from deepgolab.registry import register
from deepgolab.run import RecipeError, run_recipe
from deepgolab.types import OntologyMismatch, ProteinSet, ProteinTermMatrix

#: every id a spy predictor was asked to fit or predict on, per instance
SEEN: list[dict[str, list[str]]] = []


@register("predictor", "spy_test_only")
class Spy(Predictor):
    """Records the ids it is fitted and asked to predict on; predicts a constant score."""

    required_views: tuple[str, ...] = ()

    def __init__(self, score: float = 0.5):
        self.score = float(score)
        self.term_space = None
        self.log: dict[str, list[str]] = {"fit": [], "valid": [], "predict": []}
        SEEN.append(self.log)

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None) -> "Spy":
        self.log["fit"] += list(train.ids)
        self.log["valid"] += list(valid.ids) if valid is not None else []
        self.term_space = labels.terms
        return self

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        self.log["predict"] += list(proteins.ids)
        n, k = len(proteins), len(self.term_space)
        m = sp.csr_matrix(np.full((n, k), self.score, dtype=np.float32))
        return ProteinTermMatrix(proteins.ids, self.term_space, m, "scores")

    def describe(self) -> dict[str, Any]:
        return {"name": "spy_test_only", "score": self.score}


BASE = """
name: {name}
dataset: {dataset}
ontology: {{relations: [is_a]}}
labels: {{which: propagated{labels}}}
split: {{name: mini, fit_folds: {fit_folds}, valid_fold: valid, test_fold: test}}
aspects: [{aspects}]
predictors:
{predictors}
metrics:
  - {{id: deepgo_eval, name: deepgo_eval, params: {{propagate_pred: false, propagate_truth: false}}}}
"""


def _recipe(name="r", dataset="mini_go", aspects="mf", fit_folds="[train]", labels="",
            predictors="  - {id: spy, name: spy_test_only}\n") -> Recipe:
    return Recipe.parse(BASE.format(name=name, dataset=dataset, aspects=aspects, fit_folds=fit_folds,
                                    labels=labels, predictors=predictors))


def test_two_ontology_releases_in_one_recipe_are_refused(tmp_path, cache_root):
    """`mini_mixed` gives its `bp` labels the release id of the other fixture ontology."""
    r = _recipe(name="mixed", dataset="mini_mixed", aspects="mf, bp")
    with pytest.raises(OntologyMismatch) as e:
        run_recipe(r, tmp_path / "run", cache_root=cache_root, log=lambda *a, **k: None)
    assert "go:2021-01-01" in str(e.value) and "go:2020-01-01" in str(e.value)
    assert not (tmp_path / "run" / "metrics.parquet").exists()  # nothing was written


def test_a_predictor_never_sees_a_test_protein_while_fitting(tmp_path, cache_root):
    from mini_dataset import TEST, TRAIN, VALID

    SEEN.clear()
    run_recipe(_recipe(name="spyrun"), tmp_path / "run", cache_root=cache_root, log=lambda *a, **k: None)
    assert len(SEEN) == 1
    log = SEEN[0]
    assert sorted(log["fit"]) == sorted(TRAIN)
    assert sorted(log["valid"]) == sorted(VALID)      # valid is given for early stopping only
    assert set(log["fit"]) & set(TEST) == set()
    assert set(log["valid"]) & set(TEST) == set()
    assert sorted(set(log["predict"])) == sorted(VALID + TEST)


def test_the_validation_fold_is_fitted_on_when_the_recipe_says_so(tmp_path, cache_root):
    """With ``fit_folds: [train, valid]`` the validation proteins are training data and are not
    handed to ``fit`` a second time as a validation set -- but the test fold still never appears."""
    from mini_dataset import TEST, TRAIN, VALID

    SEEN.clear()
    run_recipe(_recipe(name="spyrun2", fit_folds="[train, valid]"), tmp_path / "run",
               cache_root=cache_root, log=lambda *a, **k: None)
    log = SEEN[0]
    assert sorted(log["fit"]) == sorted(TRAIN + VALID)
    assert log["valid"] == []
    assert set(log["predict"]) == set(TEST)


def test_the_test_fold_can_never_be_a_fit_fold():
    with pytest.raises(ValueError, match="test fold"):
        _recipe(fit_folds="[train, test]")


def test_a_missing_view_fails_the_run_loudly(tmp_path, cache_root):
    r = _recipe(name="noview",
                predictors='  - {id: knn, name: embedding_knn, params: {view: "embedding:nope"}}\n')
    with pytest.raises(RecipeError, match="needs view"):
        run_recipe(r, tmp_path / "run", cache_root=cache_root, log=lambda *a, **k: None)
    assert not (tmp_path / "run" / "metrics.parquet").exists()


def test_the_cache_returns_the_same_numbers_and_force_recomputes(tmp_path, cache_root):
    r = _recipe(name="cached", predictors='  - {id: naive, name: naive_deepgo}\n')
    first = run_recipe(r, tmp_path / "a", cache_root=cache_root, log=lambda *a, **k: None)
    second = run_recipe(r, tmp_path / "b", cache_root=cache_root, log=lambda *a, **k: None)
    third = run_recipe(r, tmp_path / "c", cache_root=cache_root, force=True, log=lambda *a, **k: None)
    assert first.manifest["cache"]["hit"] == 0 and first.manifest["cache"]["miss"] > 0
    assert second.manifest["cache"]["miss"] == 0 and second.manifest["cache"]["hit"] > 0
    assert third.manifest["cache"]["hit"] == 0  # --force ignores every entry
    for rep in (second, third):
        assert rep.metrics.equals(first.metrics)


def test_no_train_guard_refuses_to_fit_a_trainable_predictor_but_not_a_cheap_one(monkeypatch, tmp_path):
    """PROTFUNC_NO_TRAIN: a predictor that `trains` and is not in the cache stops the run with a message that names
    it; predictors without that flag (the Spy here, like Naive and DIAMOND transfer) run as before."""
    @register("predictor", "spy_trains_test_only")
    class TrainsSpy(Spy):
        trains = True

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    ok = run_recipe(_recipe(name="guard-ok"), tmp_path / "ok", use_cache=False, log=lambda *a, **k: None)
    assert ok is not None
    r = _recipe(name="guard-bad", predictors="  - {id: heavy, name: spy_trains_test_only}\n")
    with pytest.raises(RecipeError, match=r"predictor 'heavy' \[mf\] .*PROTFUNC_NO_TRAIN"):
        run_recipe(r, tmp_path / "bad", use_cache=False, log=lambda *a, **k: None)
    monkeypatch.delenv("PROTFUNC_NO_TRAIN")
    run_recipe(r, tmp_path / "bad2", use_cache=False, log=lambda *a, **k: None)  # without the variable it trains
