"""A whole recipe on the 30-protein synthetic dataset, with every metric computed by hand.

The dataset is described in ``mini_dataset.py``.  Nothing is downloaded and no external tool runs.

Hand computation (molecular function, ``is_a`` closure only, training = P00..P19)
---------------------------------------------------------------------------------
Propagated training labels: 10 proteins carry {GO:0000003, GO:0000002, GO:0000001} and 10 carry
{GO:0000005, GO:0000004, GO:0000001}.  The evaluated term set of ``deepgo_eval`` is the aspect
without its root: {GO:0000002, GO:0000003, GO:0000004, GO:0000005}.  Each of the 6 test proteins has
exactly two of them as ground truth ({2,3} for P24-P26, {4,5} for P27-P29).

* ``naive_deepgo``: counts are 10 for each non-root term and 20 for the root, which is excluded, so
  every non-root term gets score 10/10 = 1.0.  At every threshold of the grid 0.00..1.00 all four
  terms are predicted: precision 2/4 = 0.5, recall 2/2 = 1, F = 2*0.5*1/1.5 = **2/3**.  Without
  weights ``ru`` = 0 missed terms and ``mi`` = 2 wrong terms per protein, so
  ``smin = sqrt(0^2 + 2^2)`` = **2.0**.
* ``diamond_score``: every test protein hits P00 (labels {1,2,3}) and P10 (labels {1,4,5}) with
  bitscores 150 and 50 (the other way round for a kinase protein), so for P24 the scores are
  GO:0000003 = GO:0000002 = 150/200 = 0.75, GO:0000005 = GO:0000004 = 50/200 = 0.25 and the root
  (150+50)/200 = 1.0.  Propagation changes nothing.  For 0.26 <= tau <= 0.75 exactly the two true
  terms are predicted: precision = recall = 1, **Fmax = 1.0** at tau = 0.26, and ``ru = mi = 0``, so
  **Smin = 0.0**.  The same holds under ``cafa_eval`` (grid 0.01..0.99, roots excluded).
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from mini_dataset import TEST, TRAIN, VALID
from deepgolab.recipe import Recipe
from deepgolab.run import run_recipe

RECIPE = """
name: mini
description: synthetic end-to-end test
dataset: mini_go
ontology: {relations: [is_a]}
labels: {which: propagated, terms: all, predict_terms: same}
split: {name: mini, fit_folds: [train], valid_fold: valid, test_fold: test}
aspects: [mf]
predictors:
  - {id: naive, name: naive_deepgo}
  - {id: diamond_score, name: diamond_score, views: ["hits:diamond"]}
postprocess:
  - {name: propagate, params: {mode: max}}
metrics:
  - id: deepgo_eval
    name: deepgo_eval
    params: {propagate_pred: false, propagate_truth: false}
    thresholds: {start: 0.0, stop: 1.005, step: 0.01}
  - id: cafa_eval
    name: cafa_eval
    params: {propagate_pred: false, propagate_truth: false}
targets:
  - {predictor: naive, metric: deepgo_eval, column: fmax, aspect: mf, value: 0.6667,
     tolerance: 0.001, source: "hand-computed in the docstring of tests/integration/test_end_to_end.py"}
  - {predictor: naive, metric: deepgo_eval, column: smin, aspect: mf, value: 2.0,
     tolerance: 0.001, source: "hand-computed in the docstring of tests/integration/test_end_to_end.py"}
  - {predictor: diamond_score, metric: deepgo_eval, column: fmax, aspect: mf, value: 1.0,
     tolerance: 0.001, source: "hand-computed in the docstring of tests/integration/test_end_to_end.py"}
  - {predictor: diamond_score, metric: deepgo_eval, column: smin, aspect: mf, value: 0.0,
     tolerance: 0.001, source: "hand-computed in the docstring of tests/integration/test_end_to_end.py"}
"""


@pytest.fixture(scope="module")
def recipe() -> Recipe:
    return Recipe.parse(RECIPE)


@pytest.fixture(scope="module")
def report(tmp_path_factory, recipe):
    out = tmp_path_factory.mktemp("run")
    return run_recipe(recipe, out, cache_root=tmp_path_factory.mktemp("cache"), log=lambda *a, **k: None)


def test_every_target_is_reached(report):
    assert [t.predictor for t in report.failed_targets] == []
    assert len(report.targets) == 4


def test_hand_computed_values(report):
    assert report.value("naive", "deepgo_eval", "fmax", "mf") == pytest.approx(2 / 3)
    assert report.value("naive", "deepgo_eval", "precision", "mf") == pytest.approx(0.5)
    assert report.value("naive", "deepgo_eval", "recall", "mf") == pytest.approx(1.0)
    assert report.value("naive", "deepgo_eval", "smin", "mf") == pytest.approx(2.0)
    assert report.value("diamond_score", "deepgo_eval", "fmax", "mf") == pytest.approx(1.0)
    assert report.value("diamond_score", "deepgo_eval", "fmax_threshold", "mf") == pytest.approx(0.26)
    assert report.value("diamond_score", "deepgo_eval", "smin", "mf") == pytest.approx(0.0)
    assert report.value("diamond_score", "cafa_eval", "fmax", "mf") == pytest.approx(1.0)
    # the benchmark set is the 6 test proteins, for both conventions
    for metric in ("deepgo_eval", "cafa_eval"):
        sub = report.metrics.filter((pl.col("metric") == metric) & (pl.col("predictor") == "naive"))
        n = sub["n_proteins"]
        assert set(n.to_list()) == {6.0}


def test_run_directory_contents(report):
    out = report.out_dir
    for name in ("metrics.parquet", "metrics.md", "manifest.json", "reproduction.md"):
        assert (out / name).exists(), name
    for pid in ("naive", "diamond_score"):
        assert (out / "predictions" / f"{pid}__mf__test.npz").exists()
    assert "PASS" in (out / "reproduction.md").read_text()
    assert pl.read_parquet(out / "metrics.parquet").height == report.metrics.height


def test_predictions_are_the_hand_computed_scores(report):
    from deepgolab.types import ProteinTermMatrix

    m = ProteinTermMatrix.load(report.out_dir / "predictions" / "diamond_score__mf__test.npz")
    scores = dict(zip(m.terms.terms.tolist(), np.asarray(m.matrix[0].todense()).ravel().tolist()))
    assert m.proteins[0] == "P24"
    assert scores["GO:0000003"] == pytest.approx(0.75)
    assert scores["GO:0000002"] == pytest.approx(0.75)
    assert scores["GO:0000005"] == pytest.approx(0.25)
    assert scores["GO:0000001"] == pytest.approx(1.0)


def test_manifest_is_complete(report):
    man = json.loads((report.out_dir / "manifest.json").read_text())
    assert man["ontology"]["release_id"].startswith("go:2020-01-01:")
    assert man["ontology"]["relations"] == ["is_a"]
    assert man["dataset"]["ontology_release"] == man["ontology"]["release_id"]
    assert man["library"]["deepgolab"] and man["library"]["python"]
    assert "commit" in man["library"] and "dirty" in man["library"]
    assert set(man["tools"]) == {"diamond", "mmseqs"}
    assert man["seeds"] == {"recipe": 0}
    assert man["folds"]["mf"] == {"fit": len(TRAIN), "valid": len(VALID), "test": len(TEST),
                                  "fit_folds": ["train"], "split": "hand-made"}
    assert man["terms"]["mf"]["n_terms_fitted"] == 5
    assert set(man["predictors"]) == {"naive", "diamond_score"}
    assert man["predictors"]["diamond_score"]["mf"]["model"]["score"] == "bitscore_weighted"
    assert man["recipe"]["name"] == "mini"
    assert man["wall_time_s"] > 0 and man["peak_rss_mb"] > 0
    assert man["cache"]["write"] > 0 and man["timing_s"]["dataset"] > 0
    assert man["views"]["hits:diamond"]["rows"] == 20  # 10 queries x 2 targets
