"""The DeepFRI baseline recipes (recipes/deepfri/): they validate, name their own split, and carry no
targets because no published number exists for these baselines on this split
(docs/reproductions/deepfri.md). The generic test of `test_schema.py` requires targets and therefore only
looks at `recipes/*.yaml`."""
from pathlib import Path

import pytest
from deepgolab.recipe import Recipe

DIR = Path(__file__).resolve().parents[2] / "recipes" / "deepfri"


@pytest.mark.parametrize("cut", [30, 40, 50, 70, 95])
def test_deepfri_go_recipes_validate(cut):
    r = Recipe.load(DIR / f"deepfri_go_identity{cut}.yaml")
    assert r.name == f"deepfri_go_identity{cut}"
    assert r.split.name == f"identity_{cut}" and r.split.test_fold == "test"
    assert list(r.split.fit_folds) == ["train", "valid"]
    assert r.targets == []  # nothing in the library texts to copy: see docs/reproductions/deepfri.md
    assert {p.id for p in r.predictors} >= {"naive", "blast_identity", "diamond_score"}
    assert [m.name for m in r.metrics][:2] == ["flat.fmax", "pair.aupr_micro"]
