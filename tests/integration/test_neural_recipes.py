"""End-to-end tests of the recipe features the DeepGOCNN / DeepGOPlus and InterPro-MLP recipes need.

Everything runs on the 60-protein synthetic dataset of ``mini_neural.py`` in a few seconds:

* ``fit_scope: dataset`` -- ONE model over the terms of all aspects (DeepGOCNN is a single Keras
  network with 5,220 outputs across MF, BP and CC), split by aspect only for the evaluation.
* ``terms: paper`` per predictor -- DiamondScore transfers every propagated annotation, the network
  has one output unit per term of ``terms.pkl``, in the same recipe.
* ``propagate full: true`` -- the DeepGO ``get_anchestors`` crosses namespaces, so a molecular-
  function score has to reach its ``part_of`` biological-process ancestor.
* ``valid_fit_folds`` -- honest validation scores for a predictor that is fitted on train+valid.
* a combiner with a fixed ``alpha`` -- no validation scores needed at all.

The expected values are hand-derived in each test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import mini_neural  # noqa: E402,F401  (registers the `mini_neural` dataset builder)
from deepgolab.recipe import Recipe  # noqa: E402
from deepgolab.run import RecipeError, run_recipe  # noqa: E402

BASE = """
name: mini_neural_test
dataset: mini_neural
ontology:
  relations: [is_a, part_of, regulates]
labels:
  which: propagated
  terms: all
  predict_terms: same
  fit_proteins: fold
split: {name: mini, fit_folds: [train], valid_fold: valid, test_fold: test}
aspects: [mf, bp, cc]
predictors: []
postprocess:
  - {name: propagate, params: {mode: max, full: true}}
metrics:
  - {id: deepgo_eval, name: deepgo_eval, params: {propagate_pred: false, propagate_truth: false}}
"""

CNN = {
    "id": "cnn", "name": "neural", "fit_folds": ["train"], "fit_scope": "dataset", "terms": "paper",
    "params": {
        "featurizer": {"name": "onehot", "preset": None, "max_len": 40},
        "encoder": {"name": "deepgocnn", "preset": "deepgoplus", "max_kernel": 9, "kernel_step": 4,
                    "n_filters": 8},
        "scorer": "flat", "loss": "bce", "floor": 0.0,
        "trainer": {"epochs": 4, "batch_size": 16, "lr": 0.01, "device": "cpu",
                    "early_stopping": {"metric": "val_loss", "patience": 4}},
    },
}
MLP = {
    "id": "mlp", "name": "neural", "fit_folds": ["train"], "terms": "paper",
    "params": {
        "featurizer": {"name": "view", "view": "domains", "shape": [mini_neural.N_DOMAINS]},
        "encoder": {"name": "mlp", "hidden": 16, "residual": True, "norm": "layer", "dropout": 0.3},
        "scorer": "flat", "loss": "bce", "floor": 0.0,
        "trainer": {"epochs": 6, "batch_size": 8, "lr": 0.01, "device": "cpu",
                    "scheduler": "multistep", "scheduler_params": {"milestones": [1, 3], "gamma": 0.1},
                    "early_stopping": {"metric": "val_loss", "patience": 6}},
    },
}
DIAMOND = {"id": "diamond_score", "name": "diamond_score", "views": ["hits:diamond"]}


def recipe(predictors, **over) -> Recipe:
    data = yaml.safe_load(BASE)
    data["predictors"] = predictors
    for k, v in over.items():
        data[k] = v
    return Recipe.model_validate(data)


def run(r: Recipe, tmp_path: Path, cache_root: Path):
    return run_recipe(r, tmp_path / "run", cache_root=cache_root, log=lambda *a: None)


# --------------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_fit_scope_dataset_is_one_model_over_all_aspects(tmp_path, cache_root):
    """One network, 6 outputs (2 paper terms x 3 aspects), 40 training proteins -- not 3 networks.

    The per-aspect manifest entries must all report the same fit (n_terms 6, n_fit 40) and the
    predictions must still be per aspect, with only that aspect's test proteins.
    """
    rep = run(recipe([CNN]), tmp_path, cache_root)
    for aspect in ("mf", "bp", "cc"):
        d = rep.manifest["predictors"]["cnn"][aspect]
        assert d["fit_scope"] == "dataset"
        assert d["n_terms"] == 6, d          # 2 + 2 + 2 paper terms
        assert d["n_fit"] == 40, d           # the whole train fold, not an aspect subset
    # fitted exactly once: the aspects after the first hit the prediction cache
    fits = [rep.manifest["predictors"]["cnn"][a]["fitted_in_this_run"] for a in ("mf", "bp", "cc")]
    assert fits.count(["train"]) == 1 and fits.count([]) == 2, fits
    for aspect in ("mf", "bp", "cc"):
        m = rep.predictions[("cnn", aspect, "test")]
        assert sorted(m.proteins.tolist()) == sorted(mini_neural.TEST)


@pytest.mark.slow
def test_aspect_scope_fits_one_model_per_aspect(tmp_path, cache_root):
    """Without `fit_scope: dataset` the same predictor is fitted three times, on 2 terms each."""
    rep = run(recipe([{**CNN, "fit_scope": "aspect"}]), tmp_path, cache_root)
    for aspect in ("mf", "bp", "cc"):
        d = rep.manifest["predictors"]["cnn"][aspect]
        assert d["n_terms"] == 2 and d["fitted_in_this_run"] == ["train"], (aspect, d)


@pytest.mark.slow
def test_full_propagation_crosses_namespaces(tmp_path, cache_root):
    """GO:0000005 (MF) is `part_of` GO:0000012 (BP), so the MF prediction must carry GO:0000012.

    `full: false` keeps the prediction inside the molecular-function columns and loses it; this is
    the difference that costs the published DeepGOCNN BP numbers 0.003 Fmax (docs/reproductions.md).
    """
    out = {}
    for full in (True, False):
        data = yaml.safe_load(BASE)
        data["predictors"] = [DIAMOND]
        data["postprocess"] = [{"name": "propagate", "params": {"mode": "max", "full": full}}]
        rep = run(Recipe.model_validate(data), tmp_path / str(full), cache_root / str(full))
        m = rep.predictions[("diamond_score", "mf", "test")]
        out[full] = set(m.terms.terms.tolist())
    assert "GO:0000012" in out[True]
    assert "GO:0000012" not in out[False]
    assert out[False] <= out[True]


@pytest.mark.slow
def test_combiner_with_fixed_alpha_needs_no_validation_scores(tmp_path, cache_root):
    """DiamondScore is fitted on train+valid, so it cannot predict `valid`; a fixed alpha still runs.

    alpha = 1 must reproduce the DiamondScore scores exactly, alpha = 0 the network's.
    """
    for alpha, same_as in ((1.0, "diamond_score"), (0.0, "cnn")):
        r = recipe([{**DIAMOND, "fit_folds": ["train", "valid"]}, CNN],
                   split={"name": "mini", "fit_folds": ["train", "valid"], "valid_fold": "valid",
                          "test_fold": "test"},
                   combiner={"id": "sum", "name": "weighted_sum",
                             "components": ["diamond_score", "cnn"], "params": {"alpha": alpha}})
        rep = run(r, tmp_path / str(alpha), cache_root / str(alpha))
        assert rep.manifest["predictors"]["sum"]["mf"]["tuned_on"] is None
        a = rep.predictions[("sum", "mf", "test")]
        b = rep.predictions[(same_as, "mf", "test")].select_terms(a.terms, missing="empty")
        assert np.allclose(a.matrix.toarray(), b.matrix.toarray(), atol=1e-6)


@pytest.mark.slow
def test_valid_fit_folds_gives_a_predictor_fitted_on_valid_honest_valid_scores(tmp_path, cache_root):
    """DiamondScore fitted on train+valid gets validation scores from a second fit on train alone."""
    r = recipe([{**DIAMOND, "fit_folds": ["train", "valid"], "valid_fit_folds": ["train"]}, CNN],
               split={"name": "mini", "fit_folds": ["train", "valid"], "valid_fold": "valid",
                      "test_fold": "test"},
               combiner={"id": "sum", "name": "weighted_sum", "components": ["diamond_score", "cnn"],
                         "params": {"grid": [0.0, 0.5, 1.0]}})
    rep = run(r, tmp_path, cache_root)
    assert ("diamond_score", "mf", "valid") in rep.predictions
    d = rep.manifest["predictors"]["diamond_score"]["mf"]
    assert d["valid_fit_folds"] == ["train"]
    assert sorted(d["fitted_in_this_run"]) == ["train", "train+valid"]
    tuned = rep.manifest["predictors"]["sum"]["mf"]["tuned_on"]
    assert tuned["fold"] == "valid" and tuned["n_proteins"] == 10


def test_valid_fit_folds_may_not_contain_the_validation_or_test_fold(tmp_path, cache_root):
    r = recipe([{**DIAMOND, "fit_folds": ["train", "valid"], "valid_fit_folds": ["valid"]}],
               split={"name": "mini", "fit_folds": ["train", "valid"], "valid_fold": "valid",
                      "test_fold": "test"})
    with pytest.raises(RecipeError, match="valid_fit_folds"):
        run(r, tmp_path, cache_root)


def test_fit_scope_dataset_refuses_a_per_aspect_split(tmp_path, cache_root):
    r = recipe([CNN], split={"name": "{aspect}", "fit_folds": ["train"], "valid_fold": "valid",
                             "test_fold": "test"})
    with pytest.raises(RecipeError, match="one split for every aspect"):
        run(r, tmp_path, cache_root)
