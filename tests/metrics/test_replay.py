"""Verify the score protocols independently of training or upstream data downloads."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from deepgolab.ontology import Ontology
from deepgolab.replay import ScoreRecipe, check_out_of_fold, maximum_separation
from deepgolab.types import ProteinTermMatrix, TermSpace

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes/benchmarks/scores.yaml"
QUEUE = yaml.safe_load((ROOT / "benchmarks/next.yaml").read_text())


@pytest.mark.parametrize("method", QUEUE)
def test_exact_calls(method):
    go = Ontology.load(ROOT / "tests/fixtures/metrics/tiny.obo")
    space = TermSpace(go.release_id, ["GO:0000002", "GO:0000003"])
    truth = ProteinTermMatrix(["a", "b"], space, np.eye(2), kind="labels")
    pred = ProteinTermMatrix(["b", "a"], space, np.eye(2)[::-1])
    spec = ScoreRecipe.load(RECIPES, method)
    options = {}
    if method == "protboost":
        with pytest.raises(ValueError, match="weights"):
            spec.score(pred, truth, go)
        options.update(ia=np.ones(len(go)), ia_terms=go.term_space())
    result = spec.score(pred, truth, go, **options)
    for metric, values in result.items():
        # DeepGO integrates only between observed recall values. With all
        # true scores exactly 1, recall never changes and the area is zero.
        expected = 0.0 if metric == "deepgo.aupr" else 1.0
        assert values and list(values.values()) == pytest.approx([expected]), metric
    with pytest.raises(ValueError, match="identifiers"):
        spec.score(pred.select_proteins(["b"]), truth, go, **options)


def test_pooled_ties_with_zeros():
    space = TermSpace("toy", ["a", "b", "c"])
    pred = ProteinTermMatrix(["u", "v"], space, [[0.9, 0.7, 0.7], [0, 0, 0]])
    truth = ProteinTermMatrix(["u", "v"], space, [[1, 0, 1], [0, 1, 0]], kind="labels")
    spec = ScoreRecipe.load(RECIPES, "proteinfer")
    assert spec.score(pred, truth)["pair.fmax_micro"]["all"] == pytest.approx(2 / 3)


def test_clean_and_fold_integrity():
    x = np.array([[1, 1, 4, 5, 6, 7, 8, 9, 10, 11], [2] * 10])
    calls = maximum_separation(x)
    assert np.flatnonzero(calls[0]).tolist() == [0, 1]
    assert np.flatnonzero(calls[1]).tolist() == [0]
    check_out_of_fold([1, 2], [([1], [2]), ([2], [1])])
    with pytest.raises(ValueError, match="leakage"):
        check_out_of_fold([1, 2], [([1, 2], [2])])
    with pytest.raises(ValueError, match="Missing"):
        check_out_of_fold([1, 2], [([1], [2])])


def test_pfresgo_strict_cutoffs_and_empty_rows():
    go = Ontology.load(ROOT / "tests/fixtures/metrics/tiny.obo")
    space = TermSpace(go.release_id, ["GO:0000004", "GO:0000003"])
    truth = ProteinTermMatrix(["a", "b", "c"], space, [[1, 0], [0, 1], [0, 0]], kind="labels")
    pred = ProteinTermMatrix(["a", "b", "c"], space, [[0.01, 0], [0, 0.9], [1, 0]])
    spec = ScoreRecipe.load(RECIPES, "pfresgo")
    assert spec.score(pred, truth, go)["pfresgo.fmax"]["all"] == pytest.approx(0.5)


def test_deepgraphgo_missing_protein_differs_from_missing_prediction():
    space = TermSpace("toy", ["a", "b"])
    truth = ProteinTermMatrix(["u", "v"], space, [[1, 0], [0, 1]], kind="labels")
    pred = ProteinTermMatrix(["u", "v"], space, [[0, 0.9], [0, 0]])
    spec = ScoreRecipe.load(RECIPES, "deepgraphgo")
    assert spec.score(pred, truth)["deepgraphgo.fmax"]["all"] == pytest.approx(1 / 3)


def test_deepfri_tie_control_matches_threshold_sweep(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from deepgolab.metrics import flat_fmax
    from score_fri_gearnet import grouped_fmax

    rng = np.random.default_rng(103)
    ids = [str(i) for i in range(12)]
    terms = TermSpace("fixture", ["x", "y", "z", "w"])
    for prec in (0, 1, 5):
        x = rng.random((12, 4), dtype=np.float32).round(prec)
        y = rng.random(x.shape) > 0.75
        y[0] = False
        x[-1] = 0
        pred = ProteinTermMatrix(ids, terms, x)
        truth = ProteinTermMatrix(ids, terms, y, kind="labels")
        # The sparse sweep omits implicit zeros, whereas dense TorchDrug
        # includes all terms at threshold zero. Check that point explicitly.
        expected = flat_fmax(pred, truth, thresholds=None)
        pr = y.mean()
        rc = y.any(axis=1).mean()
        dense_zero = 2 * pr * rc / (pr + rc)
        assert grouped_fmax(x, y) == pytest.approx(max(expected, dense_zero), abs=1e-10)


@pytest.mark.parametrize("method", ["deepfri", "deepfri2"])
def test_deepfri_shared_cafa_order(tmp_path, method):
    # Two edges link term 2 to the root. The 1.2.1 queue visits the root before
    # term 4, so a call on term 3 reaches 4 but cannot continue to the root.
    path = tmp_path / "dual.obo"
    path.write_text(
        "format-version: 1.2\n\n"
        "[Term]\nid: GO:0000001\nname: root\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0000002\nname: dual\nnamespace: molecular_function\n"
        "is_a: GO:0000001\nrelationship: part_of GO:0000001\n\n"
        "[Term]\nid: GO:0000003\nname: leaf\nnamespace: molecular_function\nis_a: GO:0000004\n\n"
        "[Term]\nid: GO:0000004\nname: middle\nnamespace: molecular_function\nis_a: GO:0000001\n"
    )
    go = Ontology.load(path)
    spec = ScoreRecipe.load(RECIPES, method)
    truth = ProteinTermMatrix(["p"], TermSpace(go.release_id, ["GO:0000001"]), [[1]], kind="labels")
    for term, expected in [("GO:0000003", 0), ("GO:0000004", 2 / 3)]:
        pred = ProteinTermMatrix(["p"], TermSpace(go.release_id, [term]), [[0.8]])
        assert spec.score(pred, truth, go)["cafa.fmax"]["molecular_function"] == pytest.approx(expected)
    assert "GO:0000001" in go.ancestors("GO:0000003")
