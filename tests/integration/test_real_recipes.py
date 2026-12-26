"""The two committed reproduction recipes on the real data (slow: needs ``$PROTFUNC_DATA``).

Every expected value here is a published number quoted in the recipe's ``source`` field, or a
difference that ``docs/reproductions.md`` documents with its investigated cause.  The run uses the
shared cache under ``$PROTFUNC_DATA/cache``, so a repeat is a few minutes rather than hours.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from protfunc.recipe import Recipe
from protfunc.run import run_recipe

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


def test_deepgozero_baselines_match_except_the_documented_differences(tmp_path):
    """DeepGOZero Tables 3-5. Fmax and MF/CC Smin reach their targets; the two differences that
    docs/reproductions.md documents (BP Smin, and AUPR for all three aspects) are asserted here
    with the values measured there, so that a change in either direction shows up."""
    report = _run("deepgozero_swissprot_baselines", tmp_path / "run",
                  only=["diamond_score", "naive"])
    # `--only` leaves the MLP targets uncomputed; the runner must report them as failures with no
    # value rather than silently dropping them.
    assert all(t.obtained is None for t in report.failed_targets if t.predictor == "mlp")
    failed = {(t.predictor, t.column, t.aspect): t
              for t in report.failed_targets if t.obtained is not None}
    expected_failures = {("diamond_score", "smin", "bp")} | {
        ("diamond_score", "aupr", a) for a in
        ("mf", "bp", "cc")}
    assert set(failed) == expected_failures, [
        (k, round(v.obtained, 4), v.published) for k, v in failed.items()]
    # BP Smin: 45.04 published, 44.99 obtained; the exact-IC probe gives 45.008, so the residual is
    # our dataset's term resolution, not the metric (see docs/reproductions.md).
    assert failed[("diamond_score", "smin", "bp")].difference < 0.06
    # AUPR: their evaluate.py scores a dense vector over terms.pkl, so threshold 0 predicts every
    # term; our sparse matrix cannot represent that point.  Measured 2026-12-25.
    for aspect, aupr in (("mf", 0.325), ("bp", 0.268),
                         ("cc", 0.288)):
        got = report.value("diamond_score", "deepgo_eval", "aupr", aspect)
        assert got == pytest.approx(aupr, abs=0.01)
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
