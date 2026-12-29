"""The two committed reproduction recipes on the real data (slow: needs ``$PROTFUNC_DATA``).

Every expected value here is a published number quoted in the recipe's ``source`` field, or a
difference that ``docs/reproductions.md`` documents with its investigated cause.  The run uses the
shared cache under ``$PROTFUNC_DATA/cache``, so a repeat is a few minutes rather than hours.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from deepgolab.recipe import Recipe
from deepgolab.run import RecipeError, run_recipe

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


def _run(name: str, out: Path, only: list[str] | None = None):
    if not os.environ.get("PROTFUNC_DATA"):
        pytest.skip("PROTFUNC_DATA is not set")
    recipe = Recipe.load(ROOT / "recipes" / f"{name}.yaml")
    return run_recipe(recipe, out, only=only, log=lambda *a, **k: None)


def test_deepgoplus_cafa3_baselines_reaches_every_target(tmp_path):
    """DeepGOPlus Table 2 (preprint TXT lines 345-347): all 27 targets within tolerance."""
    report = _run("deepgoplus_cafa3_baselines", tmp_path / "run")
    assert len(report.targets) == 27
    assert report.failed_targets == [], "\n".join(
        f"{t.predictor} {t.metric}.{t.column} {t.aspect}: published {t.published}, "
        f"obtained {t.obtained}, difference {t.difference}" for t in report.failed_targets)
    # the DeepGOPlus Fmax values of Table 2, as a spot check that `value()` sees the same numbers
    for aspect, fmax in (("mf", 0.290), ("bp", 0.357),
                         ("cc", 0.562)):
        assert report.value("naive", "deepgo_eval", "fmax", aspect) == pytest.approx(fmax, abs=5e-4)


def test_deepgozero_diamond_matches_all_targets(tmp_path):
    """DeepGOZero Tables 3–5 with the original counts and dense threshold zero."""
    report = _run("deepgozero_swissprot_baselines", tmp_path / "run", only=["diamond_score"])
    # The runner keeps targets for omitted predictors with no measured value.
    assert len(report.failed_targets) == 9
    assert all(t.obtained is None and t.predictor == "mlp" for t in report.failed_targets)
    assert len(report.targets) == 18
    for aspect, aupr in (("mf", 0.380), ("bp", 0.313), ("cc", 0.352)):
        got = report.value("diamond_score", "deepgo_eval", "aupr", aspect)
        assert got == pytest.approx(aupr, abs=0.005)
    for aspect, fmax in (("mf", 0.623), ("bp", 0.444),
                         ("cc", 0.581)):
        assert report.value("diamond_score", "deepgo_eval", "fmax", aspect) == pytest.approx(fmax, abs=5e-4)


def test_published_deepgocnn_predictions_reproduce_table_2():
    """Our metric, their predictions.

    `probe_published_deepgoplus.evaluate` scores the authors' own `predictions.pkl` from
    data-cafa.tar.gz with `deepgo_eval` and nothing else of ours but the ontology reader.  It must
    return Table 2 line 349 (preprint TXT) exactly, which separates "our evaluation is right" from
    "our training is right".  It also pins the cross-namespace propagation: scoring inside one
    aspect's term space alone gives BP 0.375/0.307 instead of 0.378/0.323.
    """
    if not os.environ.get("PROTFUNC_DATA"):
        pytest.skip("PROTFUNC_DATA is not set")
    from probe_published_deepgoplus import evaluate
    got = evaluate()
    published = {"mf": (0.420, 9.711, 0.355, 1137),
                 "bp": (0.378, 24.234, 0.323, 2392),
                 "cc": (0.607, 8.153, 0.616, 1265)}
    for aspect, (fmax, smin, aupr, n) in published.items():
        d = got[("DeepGOCNN", aspect)]
        assert d["n"] == n
        assert d["fmax"] == pytest.approx(fmax, abs=5e-4)
        assert d["smin"] == pytest.approx(smin, abs=5e-4)
        assert d["aupr"] == pytest.approx(aupr, abs=5e-4)


def test_deepgoplus_cafa3_diamond_score_is_unchanged_by_full_propagation():
    """The new recipe propagates over the whole ontology (`postprocess.propagate full: true`).
    DiamondScore on CAFA3 is a published row of the same table, so it is the control: it must stay
    at the values `deepgoplus_cafa3_baselines.yaml` already reproduces."""
    report = _run("deepgoplus_cafa3", Path(os.environ.get("TMPDIR", "/var/tmp")) /
                  "protfunc-test-cafa3-diamond", only=["diamond_score"])
    for aspect, fmax, smin, aupr in (("mf", 0.509, 9.031, 0.340),
                                     ("bp", 0.427, 22.860, 0.267),
                                     ("cc", 0.557, 8.198, 0.335)):
        assert report.value("diamond_score", "deepgo_eval", "fmax", aspect) == pytest.approx(fmax, abs=5e-4)
        assert report.value("diamond_score", "deepgo_eval", "smin", aspect) == pytest.approx(smin, abs=5e-3)
        assert report.value("diamond_score", "deepgo_eval", "aupr", aspect) == pytest.approx(aupr, abs=5e-4)


def test_our_deepgocnn_with_their_weights_reproduces_their_predictions():
    """Our model, their weights.

    `probe_keras_weights_deepgoplus.compare` loads every weight of the authors' trained Keras
    checkpoint (`model.h5` of data-cafa.tar.gz, read as plain HDF5) into our one-hot featuriser,
    our `deepgocnn` encoder and our `flat` scorer, and compares the forward pass with their own
    `predictions.pkl`.  Agreement to float32 precision pins the architecture, the kernel sizes and
    their order, the pooling, the output layer, the term order and the sequence encoding, so a
    difference in a DeepGOCNN row trained here is a difference in the training run alone.
    """
    if not os.environ.get("PROTFUNC_DATA"):
        pytest.skip("PROTFUNC_DATA is not set")
    pytest.importorskip("h5py", reason="probe reads model.h5 as HDF5; h5py is not a dependency")
    from probe_keras_weights_deepgoplus import TOLERANCE, compare
    got = compare(n_proteins=16)
    assert got["n_terms"] == 5220
    assert got["max_abs_diff"] < TOLERANCE, got
    assert got["corr"] > 1 - 1e-9, got


def test_deepgoplus_cafa3_reproduces_bp_and_misses_mf_and_cc_as_documented(tmp_path):
    """DeepGOPlus Table 2, lines 349-350.  Needs the DeepGOCNN prediction in
    ``$PROTFUNC_DATA/cache/prediction/`` -- it is trained on a GPU cluster and brought back as a
    cache entry (docs/recipes.md, "Running on a cluster"); without it this test would start a
    90-minute training run, so it skips instead.

    The shuffled-order baseline reaches five biological process targets with the
    corrected threshold-zero rule. The two AUPRs include the full CNN vocabulary
    at zero. The historical-order experiment has a separate recipe and checkpoint.
    """
    recipe_name = "deepgoplus_cafa3"
    if not os.environ.get("PROTFUNC_DATA"):
        pytest.skip("PROTFUNC_DATA is not set")
    try:
        report = _run(recipe_name, tmp_path / "run")
    except RecipeError as exc:                   # pragma: no cover - depends on the cache
        if "is not in the prediction cache" not in str(exc):
            raise
        pytest.skip(f"{recipe_name} needs the imported DeepGOCNN cache entry: {exc}")
    passed = {(t.predictor, t.column, t.aspect) for t in report.targets} - {
        (t.predictor, t.column, t.aspect) for t in report.failed_targets}
    assert report.value("deepgocnn", "deepgo_eval", "aupr", "bp") == pytest.approx(0.324, abs=5e-4)
    assert passed == {("deepgocnn", "fmax", "bp"), ("deepgocnn", "aupr", "bp"),
                      ("deepgoplus", "fmax", "bp"),
                      ("deepgoplus", "smin", "bp"), ("deepgoplus", "aupr", "bp")}, sorted(passed)
    assert len(report.targets) == 18
    # measured 2026-12-26, run `cafa3_cnn3` on IBEX (12 epochs, best epoch 2 by validation loss)
    for predictor, aspect, fmax in (("deepgocnn", "mf", 0.395), ("deepgocnn", "bp", 0.377),
                                    ("deepgocnn", "cc", 0.594), ("deepgoplus", "mf", 0.528),
                                    ("deepgoplus", "bp", 0.469), ("deepgoplus", "cc", 0.614)):
        got = report.value(predictor, "deepgo_eval", "fmax", aspect)
        assert got == pytest.approx(fmax, abs=5e-4), (predictor, aspect, got)
