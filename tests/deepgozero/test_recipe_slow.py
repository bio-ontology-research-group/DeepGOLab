"""The DeepGOZero recipes on the real data (slow: needs ``$PROTFUNC_DATA`` with the DeepGOZero snapshot).

Training never runs here: the model is trained on a cluster and found in the cache (docs/recipes.md, "Running on a
cluster"); a test that needs it is skipped when it is not there.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from deepgolab.axioms import read_axioms
from deepgolab.recipe import Recipe
from deepgolab.run import run_recipe
from deepgolab.types import TermSpace

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[2]
DATA = os.environ.get("PROTFUNC_DATA")
GO_NORM = Path(DATA or "/nonexistent") / "axioms" / "deepgozero_2021-11-16" / "go.norm"
SHA = "1ba1b70547b3ed5f620a001145f3bbe3cc5a9117935216a678a8dc78baecf9eb"
ARCHIVE_DATA = Path(DATA or "/nonexistent") / "resources" / SHA[:2] / SHA / "unpacked" / "data"


@pytest.mark.skipif(not GO_NORM.exists(), reason="go.norm of the DeepGOZero archive is not under $PROTFUNC_DATA/axioms")
def test_real_go_norm_counts():
    """Counts of the authors' ``go.norm`` as the authors' ``load_normal_forms`` reads it with the MF ``terms.pkl``
    (6,868 terms): 80,942 NF1, 11,841 NF2, 11,810 NF3, 19,594 NF4, 8 relations, 45,264 classes (6,868 + 38,396
    extra; identical to what the authors' own ``load_normal_forms`` returns, see reports/deepgozero.md)."""
    import pandas as pd

    terms = pd.read_pickle(ARCHIVE_DATA / "mf" / "terms.pkl")["gos"].values.flatten()
    ax = read_axioms(GO_NORM, TermSpace("x", np.asarray(list(terms), dtype=object)))
    assert (len(ax.nf1), len(ax.nf2), len(ax.nf3), len(ax.nf4)) == (80942, 11841, 11810, 19594)
    assert ax.n_relations == 8 and ax.n_classes == 45264 and ax.n_terms == 6868


def test_recipes_validate_and_cite_the_paper():
    for name, n_targets in (("deepgozero_swissprot", 34), ("deepgozero_swissprot_zeroshot", 16)):
        r = Recipe.load(ROOT / "recipes" / f"{name}.yaml")
        assert len(r.targets) == n_targets
        assert all("kulmanov2022_deepgozero.txt" in t.source and "line" in t.source for t in r.targets)


def test_diamond_component_reproduces_the_published_fmax(tmp_path):
    """DiamondScore of Tables 3-5 (0.623 / 0.444 / 0.581), here on the term space of terms.pkl."""
    if not DATA:
        pytest.skip("PROTFUNC_DATA is not set")
    report = run_recipe(Recipe.load(ROOT / "recipes" / "deepgozero_swissprot.yaml"), tmp_path / "run",
                        only=["diamond_score"], log=lambda *a, **k: None)
    for aspect, fmax in (("mf", 0.623), ("bp", 0.444), ("cc", 0.581)):
        assert report.value("diamond_score", "deepgo_eval", "fmax", aspect) == pytest.approx(fmax, abs=5e-4)
