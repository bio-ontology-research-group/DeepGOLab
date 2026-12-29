"""Deterministic unit, schema, and numerical fidelity tests for goPredSim (Littmann et al. 2021)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
import yaml
from deepgolab import gopredsim

ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = ROOT / "recipes" / "methods" / "gopredsim.yaml"


def _assert_json_safe(obj: Any) -> None:
    """Recursively verify that ``obj`` contains only native JSON scalar/container types."""
    assert not isinstance(obj, (np.ndarray, np.generic))
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_json_safe(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_json_safe(item)
    else:
        assert obj is None or isinstance(obj, (bool, int, float, str))
        if isinstance(obj, float):
            assert np.isfinite(obj)


def _toy_arrays() -> dict[str, np.ndarray]:
    """Small 2-D rational-distance fixture with exact analytical Euclidean distances.

    Lookup proteins:
    - N1 = [0.0, 0.0], terms = {GO:0000001, GO:0000002}
    - N2 = [3.0, 4.0], terms = {GO:0000001, GO:0000003}

    Queries:
    - Q1 = [0.0, 0.0] -> d(Q1, N1) = 0.0 (s = 1.0),    d(Q1, N2) = 5.0 (s = 1/11)
    - Q2 = [0.3, 0.4] -> d(Q2, N1) = 0.5 (s = 0.5),    d(Q2, N2) = 4.5 (s = 0.1)
    - Q3 = [2.1, 2.8] -> d(Q3, N1) = 3.5 (s = 0.125),  d(Q3, N2) = 1.5 (s = 0.25)
    - Q4 = [1.5, 2.0] -> d(Q4, N1) = 2.5 (s = 1/6),    d(Q4, N2) = 2.5 (s = 1/6) [exact tie]
    """
    return {
        "train_ids": np.asarray(["N1", "N2"], dtype=str),
        "train_x": np.asarray([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32),
        "terms": np.asarray(["GO:0000001", "GO:0000002", "GO:0000003"], dtype=str),
        "train_y": np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8),
        "test_ids": np.asarray(["Q1", "Q2", "Q3", "Q4"], dtype=str),
        "test_x": np.asarray(
            [[0.0, 0.0], [0.3, 0.4], [2.1, 2.8], [1.5, 2.0]],
            dtype=np.float32,
        ),
        "test_y": np.asarray(
            [[1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 0]],
            dtype=np.uint8,
        ),
    }


def test_recipe_yaml_contract(tmp_path: Path) -> None:
    raw = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
    assert raw["method"] == "gopredsim"
    assert raw["protocol"] == "reference"
    assert raw["params"] == dict(gopredsim.DEFAULT_PARAMS, filter_unannotated_train=False, round_decimals=2)

    from deepgolab.methods import ReferenceRecipe, load_method, plan

    allowed_methods = get_args(ReferenceRecipe.model_fields["method"].annotation)
    if "gopredsim" in allowed_methods:
        spec = load_method(RECIPE_PATH)
        assert plan(spec, "run", tmp_path, tmp_path / "out", "mf", ROOT) == []


def test_published_euclidean_knn_ties_and_rounding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    data = _toy_arrays()
    in_dir = tmp_path / "in_k1"
    out_dir = tmp_path / "out_k1" / "mf"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    np.savez_compressed(in_dir / "mf_inputs.npz", **data)

    # 1. Default published setting: mode="num", k=1, metric="euclidean", exact Eqn. 5 float RI.
    summary_k1 = gopredsim.run(in_dir, out_dir, "mf", {})
    _assert_json_safe(summary_k1)
    json.dumps(summary_k1, allow_nan=False)
    assert summary_k1["method"] == "gopredsim"
    assert summary_k1["input_layout"] == "inputs_npz"
    assert summary_k1["selected_k"] == 1
    assert summary_k1["counts"]["test_queries_with_distance_ties"] == 1
    assert summary_k1["metrics"] is not None
    assert summary_k1["metrics"]["fmax"] == pytest.approx(1.0)

    expected_k1 = np.asarray(
        [
            [1.0, 1.0, 0.0],  # Q1: exact d=0 to N1 -> RI = 1.0
            [0.5, 0.5, 0.0],  # Q2: d=0.5 to N1 -> RI = 0.5 / 1.0 = 0.5
            [0.25, 0.0, 0.25],  # Q3: d=1.5 to N2 -> RI = 0.5 / 2.0 = 0.25
            [1.0 / 6.0, 1.0 / 12.0, 1.0 / 12.0],  # Q4: N1 & N2 tied at d=2.5 (|H|=2)
        ],
        dtype=np.float32,
    )
    with np.load(out_dir / "predictions.npz", allow_pickle=False) as preds:
        assert set(preds.files) == {"ids", "terms", "scores", "truth"}
        assert preds["ids"].tolist() == ["Q1", "Q2", "Q3", "Q4"]
        assert preds["terms"].tolist() == ["GO:0000001", "GO:0000002", "GO:0000003"]
        np.testing.assert_allclose(preds["scores"], expected_k1, rtol=0.0, atol=1e-6)
        np.testing.assert_array_equal(preds["truth"], data["test_y"])

    # 2. Upstream 2-decimal CAFA rounding (round_decimals=2) + k=2 shared-ancestor Eqn. 5 weighting.
    # For Q2 at k=2: s(N1)=0.5, s(N2)=0.1 -> RI = [(0.5+0.1)/2, 0.5/2, 0.1/2] = [0.30, 0.25, 0.05].
    # For Q4 at k=2: s(N1)=1/6, s(N2)=1/6 -> [0.1666.., 0.0833.., 0.0833..] -> [0.17, 0.08, 0.08].
    out_k2 = tmp_path / "out_k2" / "mf"
    out_k2.mkdir(parents=True)
    gopredsim.run(in_dir, out_k2, "mf", {"k": 2, "round_decimals": 2})
    with np.load(out_k2 / "predictions.npz", allow_pickle=False) as preds2:
        np.testing.assert_allclose(preds2["scores"][1], [0.30, 0.25, 0.05], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(preds2["scores"][3], [0.17, 0.08, 0.08], rtol=0.0, atol=1e-6)

    # 3. k > number of lookup proteins clamps cleanly to all lookup proteins without crashing.
    out_k9 = tmp_path / "out_k9" / "mf"
    out_k9.mkdir(parents=True)
    gopredsim.run(in_dir, out_k9, "mf", {"k": 9})
    with np.load(out_k9 / "predictions.npz", allow_pickle=False) as preds9:
        np.testing.assert_allclose(preds9["scores"][1], [0.30, 0.25, 0.05], rtol=0.0, atol=1e-6)


def test_split_labels_and_features_layout_and_optional_test_y(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    data = _toy_arrays()

    # Run without test_y using split {aspect}_labels.npz + {aspect}_features.npz.
    split_dir = tmp_path / "split_in"
    split_out = tmp_path / "split_out" / "bp"
    split_dir.mkdir(parents=True)
    split_out.mkdir(parents=True)

    np.savez_compressed(
        split_dir / "bp_labels.npz",
        train_ids=data["train_ids"],
        test_ids=data["test_ids"],
        terms=data["terms"],
        train_y=data["train_y"],
    )
    np.savez_compressed(
        split_dir / "bp_features.npz",
        train_ids=data["train_ids"],
        train_x=data["train_x"],
        test_ids=data["test_ids"],
        test_x=data["test_x"],
    )

    summary = gopredsim.run(split_dir, split_out, "bp", {})
    _assert_json_safe(summary)
    assert summary["input_layout"] == "labels_and_features_npz"
    assert summary["metrics"] is None

    with np.load(split_out / "predictions.npz", allow_pickle=False) as preds:
        assert set(preds.files) == {"ids", "terms", "scores"}
        assert "truth" not in preds.files
        np.testing.assert_allclose(preds["scores"][0], [1.0, 1.0, 0.0], rtol=0.0, atol=1e-6)


def test_distance_cutoff_cosine_unannotated_filtering_and_k_tuning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    # 1. mode="dist": cutoff=1.0 hits N1 for Q1 (d=0) and Q2 (d=0.5), but leaves 0 hits for Q3 (min d=1.5).
    data = _toy_arrays()
    in_dir = tmp_path / "dist_in"
    out_dir = tmp_path / "dist_out" / "cc"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    np.savez_compressed(in_dir / "cc_inputs.npz", **data)

    summary_dist = gopredsim.run(
        in_dir,
        out_dir,
        "cc",
        {"mode": "dist", "distance_cutoff": 1.0},
    )
    assert summary_dist["selected_k"] is None
    assert summary_dist["counts"]["test_queries_with_hits"] == 2
    assert summary_dist["counts"]["test_queries_without_hits"] == 2
    with np.load(out_dir / "predictions.npz", allow_pickle=False) as preds:
        np.testing.assert_allclose(preds["scores"][0], [1.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(preds["scores"][1], [0.5, 0.5, 0.0], atol=1e-6)
        np.testing.assert_array_equal(preds["scores"][2], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(preds["scores"][3], [0.0, 0.0, 0.0])

    # 2. metric="cosine": N1=[2, 0], N2=[0, 5]; Q_a=[4, 0] (collinear with N1 -> d_cos=0, RI=1.0),
    #    Q_b=[3, 4] (cos to N1 = 0.6, cos to N2 = 0.8 -> picks N2 with RI = 0.8).
    predictor_cos = gopredsim.GoPredSimPredictor(k=1, metric="cosine").fit(
        np.asarray(["N1", "N2"], dtype=str),
        np.asarray([[2.0, 0.0], [0.0, 5.0]], dtype=np.float64),
        np.asarray([[1, 0], [0, 1]], dtype=np.uint8),
    )
    res_cos = predictor_cos.predict(np.asarray([[4.0, 0.0], [3.0, 4.0]], dtype=np.float64))
    np.testing.assert_allclose(res_cos.nearest_distances, [0.0, 0.2], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res_cos.scores, [[1.0, 0.0], [0.0, 0.8]], rtol=0.0, atol=1e-12)

    # 3. filter_unannotated_train=True removes unannotated lookup protein even at d=0.
    train_ids_unann = np.asarray(["N_empty", "N1"], dtype=str)
    train_x_unann = np.asarray([[0.3, 0.4], [0.0, 0.0]], dtype=np.float64)
    train_y_unann = np.asarray([[0, 0], [1, 1]], dtype=np.uint8)
    pred_filtered = gopredsim.GoPredSimPredictor(k=1, filter_unannotated_train=True).fit(
        train_ids_unann, train_x_unann, train_y_unann
    )
    assert pred_filtered.lookup_ids_ is not None
    assert pred_filtered.lookup_ids_.tolist() == ["N1"]
    np.testing.assert_allclose(
        pred_filtered.predict(np.asarray([[0.3, 0.4]])).scores, [[0.5, 0.5]], atol=1e-12
    )

    pred_unfiltered = gopredsim.GoPredSimPredictor(k=1, filter_unannotated_train=False).fit(
        train_ids_unann, train_x_unann, train_y_unann
    )
    np.testing.assert_allclose(
        pred_unfiltered.predict(np.asarray([[0.3, 0.4]])).scores, [[0.0, 0.0]], atol=1e-12
    )

    # 4. exclude_self=True masks matching query ID in lookup; k_candidates runs LOO selection.
    # Every point's 1-NN is its vertical partner at d=0.2 (same class -> k=1 LOO Fmax = 1.0),
    # while P1/P2 have two horizontal term-1 neighbors at d=0.3 that outvote term 0 at k=3.
    loo_in = tmp_path / "loo_in"
    loo_out = tmp_path / "loo_out" / "mf"
    loo_in.mkdir()
    loo_out.mkdir(parents=True)
    np.savez_compressed(
        loo_in / "mf_inputs.npz",
        train_ids=np.asarray(["P1", "P2", "P3", "P4", "P5", "P6"], dtype=str),
        train_x=np.asarray(
            [
                [0.0, 0.0],
                [0.0, 0.2],
                [0.3, 0.0],
                [0.3, 0.2],
                [-0.3, 0.0],
                [-0.3, 0.2],
            ],
            dtype=np.float32,
        ),
        train_y=np.asarray(
            [[1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]],
            dtype=np.uint8,
        ),
        test_ids=np.asarray(["P1", "Q_new"], dtype=str),
        test_x=np.asarray([[0.0, 0.0], [0.3, 0.0]], dtype=np.float32),
        terms=np.asarray(["GO:0000001", "GO:0000002"], dtype=str),
    )
    loo_summary = gopredsim.run(
        loo_in,
        loo_out,
        "mf",
        {"exclude_self": True, "k_candidates": [1, 3]},
    )
    _assert_json_safe(loo_summary)
    assert loo_summary["selected_k"] == 1
    assert loo_summary["k_tuning"] is not None
    assert loo_summary["k_tuning"]["1"] == pytest.approx(1.0)
    assert loo_summary["k_tuning"]["1"] > loo_summary["k_tuning"]["3"]
    with np.load(loo_out / "predictions.npz", allow_pickle=False) as loo_preds:
        # P1 masked itself (d=0) and transferred from P2 at d=0.2 -> RI = 0.5 / 0.7 = 5/7.
        np.testing.assert_allclose(loo_preds["scores"][0], [5.0 / 7.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(loo_preds["scores"][1], [0.0, 1.0], atol=1e-6)


def test_protfunc_no_train_guard_and_evaluate_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _toy_arrays()
    in_dir = tmp_path / "guard_in"
    blocked_out = tmp_path / "blocked_out" / "mf"
    in_dir.mkdir(parents=True)
    blocked_out.mkdir(parents=True)
    np.savez_compressed(in_dir / "mf_inputs.npz", **data)

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        gopredsim.run(in_dir, blocked_out, "mf", {})
    assert not (blocked_out / "predictions.npz").exists()

    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        gopredsim.GoPredSimPredictor().fit(data["train_ids"], data["train_x"], data["train_y"])

    # Fit when allowed, then verify evaluate_only=True succeeds under PROTFUNC_NO_TRAIN=1.
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    eval_out = tmp_path / "eval_out" / "mf"
    eval_out.mkdir(parents=True)
    fit_summary = gopredsim.run(in_dir, eval_out, "mf", {})

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    eval_summary = gopredsim.run(in_dir, eval_out, "mf", {"evaluate_only": True})
    _assert_json_safe(eval_summary)
    assert eval_summary["input_layout"] == "evaluate_only"
    assert eval_summary["metrics"]["fmax"] == pytest.approx(fit_summary["metrics"]["fmax"], abs=1e-6)


def test_strict_input_and_parameter_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    base = _toy_arrays()
    out_dir = tmp_path / "err_out" / "mf"
    out_dir.mkdir(parents=True)

    # 1. Invalid aspect and invalid parameters (including bool masquerading as int/float).
    with pytest.raises(ValueError, match="aspect"):
        gopredsim.run(tmp_path, out_dir, "ec", {})
    for bad_cfg, match in [
        ({"unknown_key": 1}, "Unknown gopredsim parameter"),
        ({"mode": "knn"}, "mode must be one of"),
        ({"k": 0}, "k must be an integer >= 1"),
        ({"k": True}, "k must be an integer >= 1"),
        ({"distance_cutoff": -0.1}, "distance_cutoff"),
        ({"distance_cutoff": False}, "distance_cutoff"),
        ({"metric": "manhattan"}, "metric must be one of"),
        ({"round_decimals": -1}, "round_decimals"),
        ({"round_decimals": True}, "round_decimals"),
        ({"k_candidates": [1, 2], "mode": "dist"}, "mode='num'"),
    ]:
        with pytest.raises(ValueError, match=match):
            gopredsim.validate_params(bad_cfg)

    # 2. Pickled / object array in NPZ is strictly rejected.
    pkl_dir = tmp_path / "pickled"
    pkl_dir.mkdir()
    bad_obj = dict(base, terms=np.asarray([{"t": "GO:0000001"}, "GO:0000002", "GO:0000003"], dtype=object))
    np.savez(pkl_dir / "mf_inputs.npz", **bad_obj)
    with pytest.raises(ValueError, match="pickled|object"):
        gopredsim.run(pkl_dir, out_dir, "mf", {})

    # 3. Permuted train_ids or test_ids order between {aspect}_labels.npz and {aspect}_features.npz.
    for perm_key in ("train_ids", "test_ids"):
        perm_dir = tmp_path / f"perm_{perm_key}"
        perm_dir.mkdir()
        np.savez_compressed(
            perm_dir / "mf_labels.npz",
            train_ids=base["train_ids"],
            test_ids=base["test_ids"],
            terms=base["terms"],
            train_y=base["train_y"],
        )
        feat_payload = {
            "train_ids": base["train_ids"][::-1] if perm_key == "train_ids" else base["train_ids"],
            "train_x": base["train_x"],
            "test_ids": base["test_ids"][::-1] if perm_key == "test_ids" else base["test_ids"],
            "test_x": base["test_x"],
        }
        np.savez_compressed(perm_dir / "mf_features.npz", **feat_payload)
        with pytest.raises(ValueError, match="exact order"):
            gopredsim.run(perm_dir, out_dir, "mf", {})

    # 4. Ambiguous dual layout ({aspect}_inputs.npz + {aspect}_labels.npz) and missing companion file.
    amb_dir = tmp_path / "ambiguous"
    amb_dir.mkdir()
    np.savez_compressed(amb_dir / "mf_inputs.npz", **base)
    np.savez_compressed(
        amb_dir / "mf_labels.npz",
        train_ids=base["train_ids"],
        test_ids=base["test_ids"],
        terms=base["terms"],
        train_y=base["train_y"],
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        gopredsim.run(amb_dir, out_dir, "mf", {})

    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir()
    np.savez_compressed(
        orphan_dir / "mf_labels.npz",
        train_ids=base["train_ids"],
        test_ids=base["test_ids"],
        terms=base["terms"],
        train_y=base["train_y"],
    )
    with pytest.raises(FileNotFoundError, match="mf_features.npz"):
        gopredsim.run(orphan_dir, out_dir, "mf", {})

    # 5. Array corruption checks: duplicate IDs, non-finite x, dim mismatch, non-binary y, train/test overlap,
    #    zero-norm cosine vector, all-zero train_y.
    invalid_cases: list[tuple[str, dict[str, Any], dict[str, Any], str]] = [
        (
            "dup_train",
            dict(base, train_ids=np.asarray(["N1", "N1"], dtype=str)),
            {},
            "unique",
        ),
        (
            "blank_term",
            dict(base, terms=np.asarray(["GO:0000001", " ", "GO:0000003"], dtype=str)),
            {},
            "whitespace",
        ),
        (
            "int_ids",
            dict(base, test_ids=np.asarray([1, 2, 3, 4], dtype=np.int64)),
            {},
            "string dtype",
        ),
        (
            "nan_x",
            dict(base, test_x=np.asarray([[np.nan, 0.0], [0.3, 0.4], [2.1, 2.8], [1.5, 2.0]])),
            {},
            "NaN or infinite",
        ),
        (
            "dim_mismatch",
            dict(base, test_x=np.ones((4, 3), dtype=np.float32)),
            {},
            "train_x dim",
        ),
        (
            "non_binary_y",
            dict(base, train_y=np.asarray([[1, 2, 0], [1, 0, 1]], dtype=np.int32)),
            {},
            "binary values",
        ),
        (
            "zero_train_y",
            dict(base, train_y=np.zeros((2, 3), dtype=np.uint8)),
            {},
            "zero positive",
        ),
        (
            "overlap_ids",
            dict(base, test_ids=np.asarray(["N1", "Q2", "Q3", "Q4"], dtype=str)),
            {},
            "share protein ID",
        ),
        (
            "zero_norm_cosine",
            base,
            {"metric": "cosine"},
            "zero-norm",
        ),
    ]
    for case_name, payload, cfg, err_pattern in invalid_cases:
        case_dir = tmp_path / f"bad_{case_name}"
        case_dir.mkdir()
        np.savez_compressed(case_dir / "mf_inputs.npz", **payload)
        with pytest.raises(ValueError, match=err_pattern):
            gopredsim.run(case_dir, out_dir, "mf", cfg)
