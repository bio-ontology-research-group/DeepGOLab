"""Historical benchmark checks that require no downloaded data."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))


def test_wei_curves_separate_optima():
    from wei2go_tables import extrema

    example = io.BytesIO(b"1 .5 0 .1 0 0 6 .2\n.4 .3 0 .3 0 0 1 .4\n")
    assert extrema(example) == dict(fmax=2 / 3, threshold=0.1, smin=1, smin_threshold=0.4, points=2)
    with pytest.raises(ValueError, match="Invalid"):
        extrema(io.BytesIO(b".3 nan 0 .1 0 0 6 .2\n"))


def test_yeast_tied_ranks_and_top_three():
    from yeast_cv import deepnf_aupr, metrics

    y = np.array([[1, 0, 1, 0], [0, 0, 0, 1]])
    s = np.array([[0.9, 0.2, 0.8, 0.1], [0.2, 0.3, 0.4, 0.9]])
    result = metrics(y, s, deepnf=True)
    assert result["accuracy_top1"] == 1
    assert result["f1_top3"] == pytest.approx(6 / 9)
    y = np.array([0, 1, 1, 0])
    order = np.argsort(np.ones(4))[::-1]
    hits = y[order].cumsum()
    p = hits / np.arange(1, 5)
    assert deepnf_aupr(y, np.ones(4)) == pytest.approx(((p[1:] + p[:-1]) * np.diff(hits) / 4).sum())


def test_swiss_keras1_nested_weights_and_merge(tmp_path):
    h5py = pytest.importorskip("h5py")
    from deepgo_swiss import released_layout
    from deepgolab.deepgo import _extract_h5_layers

    path = tmp_path / "keras.h5"
    with h5py.File(path, "w") as h:
        seq = h.create_group("model_weights/sequential_1")
        weights = ["embedding_1_W:0", "convolution1d_1_W:0", "convolution1d_1_b:0"]
        seq.attrs["weight_names"] = weights
        for i, k in enumerate(weights):
            seq[k] = np.array([i])
        layers = [
            dict(
                class_name="Merge",
                config=dict(name="1_max", mode="max"),
                inbound_nodes=[[["1_out"], ["2_out"]]],
            ),
            dict(class_name="Merge", config=dict(mode="concat"), inbound_nodes=[[["1_max"], ["2_out"]]]),
        ]
        h.attrs["model_config"] = json.dumps(dict(config=dict(layers=layers)))
        assert released_layout(h, ["GO:1", "GO:2"]) == [[0, 1], [1]]
    layers = _extract_h5_layers(path)
    np.testing.assert_array_equal(layers["embedding_1"], [[0]])
    np.testing.assert_array_equal(layers["convolution1d_1"], [[1], [2]])


def test_yeast_nested_trial_summary(tmp_path):
    from summarize_archives import yeast

    for i, score in enumerate((0.4, 0.6)):
        p = tmp_path / f"mashup-1-{i}"
        p.mkdir()
        (p / "summary.json").write_text(json.dumps(dict(method="mashup", level=1, trial=i, micro_aupr=score)))
    summary = yeast(tmp_path)["mashup-1"]
    assert summary["count"] == 2
    assert summary["metrics"]["micro_aupr"] == pytest.approx(dict(mean=0.5, std=0.1))


def test_archive_recipe_parameters():
    from deepgolab import deepgo
    from deepgolab.methods import load_method

    rate = yaml.safe_load((ROOT / "recipes/methods/deepgo.yaml").read_text())["params"]["learning_rate"]
    assert rate == deepgo.DEFAULT_PARAMS["learning_rate"] == 0.001
    s4 = load_method(ROOT / "recipes/benchmarks/deepnf_yeast.yaml").params
    assert [
        s4[k] for k in ("batch_size", "epochs", "learning_rate", "momentum", "valid_fraction", "patience")
    ] == [128, 10, 0.2, 0.95, 0.1, 2]


def test_gene_calibration_fits_only_training_scores():
    from yeast_cv import platt

    x = np.array([[-1.0, 1.0], [-0.9, 2.0], [0.8, 3.0], [0.9, 4.0]])
    y = np.array([[0, 0], [0, 0], [1, 0], [1, 0]])
    p = platt(x, y, np.array([[-0.5, 0.0], [0.5, 1.0]]))
    assert 0 < p[0, 0] < 0.5 < p[1, 0] < 1
    np.testing.assert_allclose(p[:, 1], 1 / 6)


def test_shared_annotation_exclusion():
    from fastsinksource_core import remove_shared_negatives
    from scipy.sparse import csr_matrix

    labels = np.array([[1, 1, 1], [-1, 1, 1], [-1, 0, 1]], dtype=np.int8)
    # Term 2 is an ancestor of terms 0 and 1. Sharing only the ancestor is insufficient.
    parents = csr_matrix([[0, 0, 1], [0, 0, 1], [0, 0, 0]])
    remove_shared_negatives(labels, parents)
    np.testing.assert_array_equal(labels[:, 0], [1, 0, -1])


def test_frequency_scores_group_ties_and_retain_unseen_labels():
    from netgo_baseline import frequency_metrics
    from scipy.sparse import csr_matrix

    # The two tied terms must be evaluated together, and the third term counts for recall.
    result = frequency_metrics(csr_matrix([[1, 0, 1], [0, 1, 0]]), np.array([0.5, 0.5, 0.0]))
    assert result["fmax"] == pytest.approx(0.6)
    assert result["fmax_grid_001"] == pytest.approx(0.6)
    assert result["micro_ap_at_100"] == pytest.approx(1 / 3)
