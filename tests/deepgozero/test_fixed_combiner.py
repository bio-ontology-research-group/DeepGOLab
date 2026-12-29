"""A combiner with a fixed weight (DeepGOZero + DiamondScore: ``0.5 * diamond + 0.5 * model``) needs no validation fold.

Dataset and hand-computed scores of ``tests/integration/test_end_to_end.py``: for the test protein P24 DiamondScore
gives GO:0000003 = 0.75 and GO:0000005 = 0.25, the Naive baseline gives 1.0 to every term below the root (docstring
of that file).  Fitted on train+valid (so that no validation fold is left over), the combination with alpha = 0.5 is
    GO:0000003: 0.5 * 0.75 + 0.5 * 1.0 = 0.875        GO:0000005: 0.5 * 0.25 + 0.5 * 1.0 = 0.625
and tuning alpha on the validation fold must still be refused when there is none.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "integration"))
import mini_dataset  # noqa: E402,F401  (registers the dataset `mini_go`)
from deepgolab.recipe import Recipe  # noqa: E402
from deepgolab.run import RecipeError, run_recipe  # noqa: E402

RECIPE = """
name: mini_fixed
dataset: mini_go
ontology: {relations: [is_a]}
labels: {which: propagated, terms: all, predict_terms: same}
split: {name: mini, fit_folds: [train, valid], valid_fold: valid, test_fold: test}
aspects: [mf]
predictors:
  - {id: naive, name: naive_deepgo}
  - {id: diamond_score, name: diamond_score, views: ["hits:diamond"]}
combiner: {id: both, name: weighted_sum, params: {alpha: 0.5}, components: [diamond_score, naive]}
postprocess:
  - {name: propagate, params: {mode: max}}
metrics:
  - {id: deepgo_eval, name: deepgo_eval, params: {propagate_pred: false, propagate_truth: false},
     thresholds: {start: 0.0, stop: 1.005, step: 0.01}}
"""


def test_fixed_alpha_without_validation_fold(tmp_path):
    report = run_recipe(Recipe.parse(RECIPE), tmp_path / "run", cache_root=tmp_path / "cache", log=lambda *a, **k: None)
    m = report.predictions[("both", "mf", "test")]
    row = dict(zip(m.terms.terms.tolist(), m.matrix[0].toarray().ravel().tolist()))
    assert m.proteins[0] == "P24"
    assert row["GO:0000003"] == pytest.approx(0.875)
    assert row["GO:0000005"] == pytest.approx(0.625)
    assert report.manifest["predictors"]["both"]["mf"]["weights"] == {"*": 0.5}
    assert report.manifest["predictors"]["both"]["mf"]["tuned_on"] is None


def test_tuning_still_needs_a_validation_fold(tmp_path):
    text = RECIPE.replace("params: {alpha: 0.5}", "params: {}")
    with pytest.raises(RecipeError, match="validation fold|tunes its weights on the"):
        run_recipe(Recipe.parse(text), tmp_path / "run", cache_root=tmp_path / "cache", log=lambda *a, **k: None)


def test_cli_aspect_option(tmp_path, monkeypatch):
    """`deepgolab run --aspect mf` evaluates only that aspect and drops the targets of the others; an aspect the
    recipe does not have is a usage error."""
    from click.testing import CliRunner
    from deepgolab.cli import main

    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path / "data"))
    text = RECIPE.replace("aspects: [mf]", "aspects: [mf, bp]").replace(
        "postprocess:", "targets:\n  - {predictor: naive, metric: deepgo_eval, column: fmax, aspect: bp, value: 0.5,"
        " source: 'x'}\npostprocess:")
    recipe = tmp_path / "r.yaml"
    recipe.write_text(text)
    bad = CliRunner().invoke(main, ["run", str(recipe), "--aspect", "cc", "--out", str(tmp_path / "o")])
    assert bad.exit_code != 0 and "cc" in bad.output


def test_per_term_metric_columns(tmp_path):
    """`term.auroc` gives one column per term id.  GO:0000003 is true for the test proteins P24-P26 and false for
    P27-P29.  DiamondScore scores it .75 for the first three and .25 for the others (docstring of
    tests/integration/test_end_to_end.py): AUROC 1.0.  Naive scores every term below the root 1.0 for everybody:
    all ties, AUROC 0.5."""
    text = RECIPE.replace("metrics:", "metrics:\n  - {id: auc3, name: term.auroc, params: {terms: [GO:0000003]}}")
    report = run_recipe(Recipe.parse(text), tmp_path / "run", cache_root=tmp_path / "cache", log=lambda *a, **k: None)
    assert report.value("diamond_score", "auc3", "GO:0000003", "mf") == pytest.approx(1.0)
    assert report.value("naive", "auc3", "GO:0000003", "mf") == pytest.approx(0.5)
