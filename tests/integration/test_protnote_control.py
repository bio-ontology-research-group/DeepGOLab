"""Integration control tests for ProtNote scoring and aggregation conventions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

import protnote  # noqa: E402
from deepgolab.types import ProteinTermMatrix, TermSpace  # noqa: E402


def test_pinned_protnote_readme_and_recipe():
    repo = ROOT / "work/next/protnote"
    if not repo.exists():
        pytest.skip("work/next/protnote checkout not present")
    info = protnote.verify_pinned_repo(repo)
    assert info["commit"] == protnote.PINNED_COMMIT
    assert tuple(info["seeds"]) == protnote.SEEDS

    recipe = protnote.load_recipe()
    assert tuple(recipe.metrics) == protnote.METRICS


def test_description_aggregation_and_axis_alignment():
    space = TermSpace("toy:protnote", ["GO:0000001", "GO:0000002"])
    short = ProteinTermMatrix(["p1", "p2"], space, [[0.2, 0.8], [0.6, 0.4]], kind="scores")
    # Reordered rows and columns in long description matrix.
    rev_space = TermSpace("toy:protnote", ["GO:0000002", "GO:0000001"])
    long = ProteinTermMatrix(["p2", "p1"], rev_space, [[0.2, 0.4], [0.4, 0.6]], kind="scores")

    agg = protnote.aggregate_descriptions([short, long])
    expected = np.array([[0.4, 0.6], [0.5, 0.3]], dtype=np.float32)
    np.testing.assert_allclose(agg.matrix.toarray(), expected, rtol=0, atol=1e-6)

    with pytest.raises(ValueError, match="at least one"):
        protfunc_empty = protnote.aggregate_descriptions([])
        assert protfunc_empty  # pragma: no cover

    bad_kind = ProteinTermMatrix(["p1", "p2"], space, [[1, 0], [0, 1]], kind="labels")
    with pytest.raises(ValueError, match="scores"):
        protnote.aggregate_descriptions([short, bad_kind])


def test_synthetic_control_matches_sklearn_and_distinguishes_averaging():
    truth, models_by_seed = protnote.make_synthetic_control()
    recipe = protnote.load_recipe()
    result = protnote.compare_aggregation_modes(models_by_seed, truth, recipe)

    y_true = truth.matrix.toarray()
    per_model = result["metric_average"]["per_model"]
    assert sorted(per_model) == sorted(protnote.SEEDS)

    # Each of the 5 models' description-averaged scores must match sklearn macro/micro AP.
    for seed in protnote.SEEDS:
        agg_pred = protnote.aggregate_descriptions(models_by_seed[seed])
        y_score = agg_pred.matrix.toarray()
        sklearn_macro = float(average_precision_score(y_true, y_score, average="macro"))
        sklearn_micro = float(average_precision_score(y_true.ravel(), y_score.ravel()))
        assert per_model[seed]["term.aupr_macro_zero"] == pytest.approx(sklearn_macro, abs=1e-6)
        assert per_model[seed]["pair.aupr_micro"] == pytest.approx(sklearn_micro, abs=1e-6)

    # Summary mean and sample SD (ddof=1) across the 5 models.
    summary = result["metric_average"]["summary"]
    for metric in protnote.METRICS:
        vals = np.array([per_model[s][metric] for s in protnote.SEEDS], dtype=np.float64)
        assert summary[metric]["mean"] == pytest.approx(float(vals.mean()), abs=1e-12)
        assert summary[metric]["sd"] == pytest.approx(float(vals.std(ddof=1)), abs=1e-12)

    # Averaging predictions across 5 models differs from averaging metrics across 5 models.
    ens_pred = protnote.average_predictions(models_by_seed)
    ens_score = ens_pred.matrix.toarray()
    pred_avg = result["prediction_average"]
    assert pred_avg["term.aupr_macro_zero"] == pytest.approx(
        float(average_precision_score(y_true, ens_score, average="macro")), abs=1e-6
    )
    assert pred_avg["pair.aupr_micro"] == pytest.approx(
        float(average_precision_score(y_true.ravel(), ens_score.ravel())), abs=1e-6
    )
    for metric in protnote.METRICS:
        assert summary[metric]["mean"] != pytest.approx(pred_avg[metric], abs=1e-2)


def test_macro_ap_counts_empty_terms_as_zero():
    space = TermSpace("toy:protnote", ["GO:0000001", "GO:0000002", "GO:0000003"])
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=np.float32)
    truth = ProteinTermMatrix(["p1", "p2", "p3", "p4"], space, y, kind="labels")

    s_short = np.array([[0.9, 0.2, 0.8], [0.1, 0.7, 0.6], [0.6, 0.8, 0.1], [0.2, 0.1, 0.0]])
    s_long = np.array([[0.7, 0.4, 0.2], [0.3, 0.9, 0.4], [0.8, 0.6, 0.3], [0.0, 0.3, 0.0]])
    models_by_seed = {
        seed: (
            ProteinTermMatrix(["p1", "p2", "p3", "p4"], space, s_short, kind="scores"),
            ProteinTermMatrix(["p1", "p2", "p3", "p4"], space, s_long, kind="scores"),
        )
        for seed in protnote.SEEDS
    }

    res = protnote.score_models(models_by_seed, truth)
    agg = 0.5 * (s_short + s_long)
    # Term 2 (index 2) has zero positives, so it contributes zero to the average over three columns.
    expected_macro = float(average_precision_score(y[:, :2], agg[:, :2], average="macro")) * 2 / 3
    expected_micro = float(average_precision_score(y.ravel(), agg.ravel()))
    assert res["summary"]["term.aupr_macro_zero"]["mean"] == pytest.approx(expected_macro, abs=1e-6)
    assert res["summary"]["pair.aupr_micro"]["mean"] == pytest.approx(expected_micro, abs=1e-6)


def test_seed_validation():
    truth, models_by_seed = protnote.make_synthetic_control(n_proteins=8, n_terms=3)
    subset = {12: models_by_seed[12], 22: models_by_seed[22]}
    with pytest.raises(ValueError, match="Expected seeds"):
        protnote.score_models(subset, truth)
