"""Deterministic numerical, schema, and validation unit tests for HiFi-NN (Ayres et al., 2025)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from deepgolab import hifinn
from safetensors.numpy import save_file as save_safetensors

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes" / "methods"


def _assert_json_safe(obj: object) -> None:
    if isinstance(obj, np.ndarray | np.generic | torch.Tensor):
        raise AssertionError(f"Non-JSON-native tensor/array object found: {type(obj)}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_json_safe(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_json_safe(item)


def test_recipe_yaml_matches_defaults() -> None:
    path = RECIPES / "hifinn.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
    assert raw["method"] == "hifinn"
    assert raw["protocol"] == "reference"
    assert raw["params"] == hifinn.DEFAULT_PARAMS


def test_ec_hierarchy_prefixes_and_overlap_loss_closed_form() -> None:
    # Ayres et al. (2025) Figure 2 example: 2.3.2.27 vs 2.3.2.31 share 3 of 4 prefixes -> 0.75
    p1 = hifinn.ec_hierarchy_prefixes("EC:2.3.2.27")
    p2 = hifinn.ec_hierarchy_prefixes("2.3.2.31")
    assert p1 == frozenset({"2.", "2.3.", "2.3.2.", "2.3.2.27."})
    assert p2 == frozenset({"2.", "2.3.", "2.3.2.", "2.3.2.31."})
    assert hifinn.overlap_coefficient(["2.3.2.27"], ["2.3.2.31"]) == pytest.approx(0.75)

    # Multi-functional enzyme: {'2.3.2.27', '1.1.1.1'} (8 prefixes) vs {'2.3.2.27'} (4 prefixes):
    # Szymkiewicz-Simpson divides by min(8, 4) = 4 -> exact overlap = 4 / 4 = 1.0 (not Jaccard 0.5).
    assert hifinn.overlap_coefficient(["2.3.2.27", "1.1.1.1"], ["2.3.2.27"]) == pytest.approx(1.0)

    # Exact closed-form MSE loss check on 3 unit vectors:
    # z0 = (1, 0), z1 = (0.6, 0.8), z2 = (-1, 0)
    # cos(0,1) = 0.6, cos(0,2) = -1.0 (clipped -> 0.0), cos(1,2) = -0.6 (clipped -> 0.0)
    # labels: [2.3.2.27], [2.3.2.31], [4.1.1.1] -> overlaps: (0,1)=0.75, (0,2)=0.0, (1,2)=0.0
    z = torch.tensor([[1.0, 0.0], [0.6, 0.8], [-1.0, 0.0]], dtype=torch.float32)
    labels = [["2.3.2.27"], ["2.3.2.31"], ["4.1.1.1"]]
    clipped_loss = hifinn.hierarchical_overlap_loss(z, labels, clip_cosine=True)
    # Only pair (0,1) has non-zero residual (0.6 - 0.75)^2 = 0.0225; divided by 3 pairs -> 0.0075
    assert float(clipped_loss.item()) == pytest.approx(0.0075, abs=1e-7)

    unclipped_loss = hifinn.hierarchical_overlap_loss(z, labels, clip_cosine=False)
    expected_unclipped = ((0.6 - 0.75) ** 2 + (-1.0 - 0.0) ** 2 + (-0.6 - 0.0) ** 2) / 3.0
    assert float(unclipped_loss.item()) == pytest.approx(expected_unclipped, abs=1e-6)


def test_knn_confidence_eq6_temperature_underflow_and_distance_refusal() -> None:
    # Lookup has 3 unit vectors in R^2:
    # L0 at angle 0 -> EC 1.1.1.1 and 2.7.7.6
    # L1 at cos=0.9 (d=0.1) -> EC 1.1.1.1
    # L2 at cos=0.6 (d=0.4) -> EC 3.2.1.1
    lookup = np.array(
        [
            [1.0, 0.0],
            [0.9, math.sqrt(1.0 - 0.81)],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )
    lookup_ids = ["L0", "L1", "L2"]
    lookup_ecs = [["1.1.1.1", "2.7.7.6"], ["1.1.1.1"], ["3.2.1.1"]]

    # Query Q0 = [1, 0] -> distances d = [0.0, 0.1, 0.4]; Query Q_far = [-1, 0] -> distances >= 1.6
    queries = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)

    res = hifinn.knn_annotate(
        queries,
        ["Q0", "Q_far"],
        lookup,
        lookup_ids,
        lookup_ecs,
        k=3,
        metric="cosine",
        temperature=0.1,
        distance_cutoff=0.38,
        confidence_threshold=0.5,
    )

    # Analytical Eq. (6) weights for Q0 at T = 0.1:
    w0, w1, w2 = math.exp(0.0), math.exp(-0.1 / 0.1), math.exp(-0.4 / 0.1)
    denom = w0 + w1 + w2
    p_1111 = (w0 + w1) / denom
    p_2776 = w0 / denom
    p_3211 = w2 / denom

    raw = res.raw_confidences.toarray()
    col = {t: i for i, t in enumerate(res.terms)}
    assert raw[0, col["1.1.1.1"]] == pytest.approx(p_1111, rel=1e-6)
    assert raw[0, col["2.7.7.6"]] == pytest.approx(p_2776, rel=1e-6)
    assert raw[0, col["3.2.1.1"]] == pytest.approx(p_3211, rel=1e-6)

    # 3.2.1.1 has min_distance 0.4 >= 0.38 so it must be filtered out of filtered_scores & annotations
    filt = res.filtered_scores.toarray()
    assert filt[0, col["1.1.1.1"]] == pytest.approx(p_1111, rel=1e-6)
    assert filt[0, col["2.7.7.6"]] == pytest.approx(p_2776, rel=1e-6)
    assert filt[0, col["3.2.1.1"]] == 0.0
    assert set(res.annotations["Q0"].keys()) == {"1.1.1.1", "2.7.7.6"}

    # Q_far has all neighbor distances >= 1.6 >= 0.38: raw confidences remain finite (no 0/0 NaN even
    # at T = 0.001), and query is marked refused_by_distance with zero filtered scores.
    res_sharp = hifinn.knn_annotate(
        queries[1:],
        ["Q_far"],
        lookup,
        lookup_ids,
        lookup_ecs,
        k=3,
        metric="cosine",
        temperature=0.001,
        distance_cutoff=0.38,
        confidence_threshold=0.5,
    )
    assert np.isfinite(res_sharp.raw_confidences.toarray()).all()
    assert bool(res_sharp.refused_by_distance[0]) is True
    assert res_sharp.filtered_scores.nnz == 0
    assert res_sharp.annotations["Q_far"] == {}


def test_projector_batch_invariance_and_safetensors_npz_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    proj = hifinn.HiFiNNProjector(
        embed_dim=16,
        attention_heads=4,
        ffn_embed_dim=32,
        hidden_dim=12,
        output_dim=8,
        per_residue=True,
        normalize=True,
    ).eval()

    rng = np.random.default_rng(7)
    s0 = rng.normal(size=(5, 16)).astype(np.float32)
    s1 = rng.normal(size=(3, 16)).astype(np.float32)

    # Single-sequence unpadded outputs must match batched right-padded outputs to float32 precision
    with torch.no_grad():
        y0_single = proj(torch.as_tensor(s0[None, :, :])).numpy()[0]
        y1_single = proj(torch.as_tensor(s1[None, :, :])).numpy()[0]

    coll = hifinn.EmbeddingCollection(ids=("P0", "P1"), kind="residue", dim=16, residues=(s0, s1))
    y_batched = hifinn.project_embeddings(proj, coll, batch_size=2)
    np.testing.assert_allclose(y_batched[0], y0_single, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y_batched[1], y1_single, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(y_batched, axis=1), np.ones(2), atol=1e-6)

    # Round-trip both .npz and .safetensors (with upstream Lightning 'state_dict.' prefix)
    npz_path = hifinn.save_projector_npz(proj, tmp_path / "projector_weights.npz")
    st_path = tmp_path / "projector_weights.safetensors"
    save_safetensors(
        {f"model.{k}": v.detach().cpu().numpy() for k, v in proj.state_dict().items()},
        str(st_path),
    )

    cfg_small = {
        "embed_dim": 16,
        "attention_heads": 4,
        "ffn_embed_dim": 32,
        "hidden_dim": 12,
        "output_dim": 8,
    }
    proj_npz = hifinn.load_projector_weights(npz_path, cfg=cfg_small)
    proj_st = hifinn.load_projector_weights(st_path, cfg=cfg_small)

    np.testing.assert_allclose(
        hifinn.project_embeddings(proj_npz, coll),
        y_batched,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        hifinn.project_embeddings(proj_st, coll),
        y_batched,
        rtol=0.0,
        atol=1e-6,
    )


def test_run_end_to_end_inference_with_truth_under_no_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    root = tmp_path / "root"
    out = tmp_path / "out" / "ec"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    torch.manual_seed(19)
    proj = hifinn.HiFiNNProjector(
        embed_dim=8,
        attention_heads=2,
        ffn_embed_dim=16,
        hidden_dim=8,
        output_dim=4,
        per_residue=True,
        normalize=True,
    ).eval()
    save_safetensors(
        {k: v.detach().cpu().numpy() for k, v in proj.state_dict().items()},
        str(root / "projector_weights.safetensors"),
    )

    rng = np.random.default_rng(19)
    seq_a = rng.normal(loc=1.0, scale=0.2, size=(4, 8)).astype(np.float32)
    seq_b = rng.normal(loc=-1.0, scale=0.2, size=(6, 8)).astype(np.float32)

    # Packed residue_embeddings + lengths layout for lookup
    lookup_tokens = np.vstack([seq_a, seq_a * 1.02, seq_b, seq_b * 0.98])
    np.savez(
        root / "lookup.npz",
        ids=np.array(["L1", "L2", "L3", "L4"]),
        residue_embeddings=lookup_tokens,
        lengths=np.array([4, 4, 6, 6], dtype=np.int64),
    )
    (root / "swissprot_all_ec_nums.json").write_text(
        json.dumps(
            {
                "L1": ["1.1.1.1"],
                "L2": ["1.1.1.1"],
                "L3": ["2.7.7.6"],
                "L4": ["2.7.7.6"],
            }
        ),
        encoding="utf-8",
    )

    # Queries with ground-truth binary matrix
    query_tokens = np.vstack([seq_a * 1.01, seq_b * 0.99])
    np.savez(
        root / "queries.npz",
        ids=np.array(["Q1", "Q2"]),
        residue_embeddings=query_tokens,
        lengths=np.array([4, 6], dtype=np.int64),
        terms=np.array(["1.1.1.1", "2.7.7.6"]),
        labels=np.array([[1, 0], [0, 1]], dtype=np.uint8),
    )

    summary = hifinn.run(
        root,
        out,
        "ec",
        {
            "embed_dim": 8,
            "attention_heads": 2,
            "ffn_embed_dim": 16,
            "hidden_dim": 8,
            "output_dim": 4,
            "k": 2,
            "distance_cutoff": 0.5,
            "confidence_threshold": 0.5,
        },
    )

    _assert_json_safe(summary)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["method"] == "hifinn"
    assert summary["aspect"] == "ec"
    assert summary["mode"] == "projected_knn_inference"
    assert summary["metrics"]["weighted_f1"] == pytest.approx(1.0)
    assert summary["metrics"]["sample_f1"] == pytest.approx(1.0)
    assert summary["metrics"]["fmax"] == pytest.approx(1.0)

    with np.load(out / "predictions.npz", allow_pickle=False) as pred:
        assert pred["ids"].tolist() == ["Q1", "Q2"]
        assert pred["terms"].tolist() == ["1.1.1.1", "2.7.7.6"]
        assert pred["scores"].shape == (2, 2)
        assert np.array_equal(pred["calls"], np.eye(2, dtype=np.uint8))
        assert np.array_equal(pred["truth"], np.eye(2, dtype=np.uint8))


def test_tiny_synthetic_fit_and_protfunc_no_train_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "fit_root"
    out = tmp_path / "fit_out" / "ec"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # Tiny 4-protein synthetic pooled-vector setup (2 dims -> 2 dims, 3 epochs on CPU)
    train_vecs = np.array(
        [[2.0, 0.1], [1.9, -0.1], [-2.0, 0.1], [-1.9, -0.1]],
        dtype=np.float32,
    )
    np.savez(
        root / "train.npz",
        ids=np.array(["T1", "T2", "T3", "T4"]),
        embeddings=train_vecs,
        ec_numbers=np.array(["1.1.1.1", "1.1.1.1", "3.4.21.4", "3.4.21.4"]),
    )
    np.savez(
        root / "queries.npz",
        ids=np.array(["Q1", "Q2"]),
        embeddings=np.array([[2.1, 0.0], [-2.1, 0.0]], dtype=np.float32),
    )

    fit_cfg = {
        "embed_dim": 2,
        "attention_heads": 1,
        "ffn_embed_dim": 4,
        "hidden_dim": 4,
        "output_dim": 2,
        "per_residue": False,
        "train": True,
        "epochs": 3,
        "batch_size": 4,
        "k": 2,
        "val_fraction": 0.0,
    }

    # PROTFUNC_NO_TRAIN must block fitting immediately
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        hifinn.run(root, out, "ec", fit_cfg)

    # Clearing PROTFUNC_NO_TRAIN allows tiny synthetic fitting and saves pickle-free weights
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    summary = hifinn.run(root, out, "ec", fit_cfg)
    _assert_json_safe(summary)
    assert summary["mode"] == "train_and_predict"
    assert summary["training"]["epochs_ran"] == 3
    assert (out / "projector_weights.npz").is_file()
    with np.load(out / "predictions.npz", allow_pickle=False) as pred:
        assert pred["ids"].tolist() == ["Q1", "Q2"]
        assert pred["scores"].shape == (2, 2)


def test_strict_input_and_pickle_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    root = tmp_path / "bad_root"
    out = tmp_path / "bad_out" / "ec"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # Wrong aspect rejected
    with pytest.raises(ValueError, match="aspect='ec'"):
        hifinn.run(root, out, "mf", {})

    # Unknown config key and non-bool flag rejected
    with pytest.raises(ValueError, match="Unknown configuration"):
        hifinn.run(root, out, "ec", {"bogus_key": 1})
    with pytest.raises(ValueError, match="boolean"):
        hifinn.run(root, out, "ec", {"train": "false"})

    # Missing existing out directory rejected
    with pytest.raises(FileNotFoundError, match="already exist"):
        hifinn.run(root, tmp_path / "nonexistent_out", "ec", {})

    # Pickled .ckpt / .pkl artifacts explicitly rejected
    (root / "swissprot_reduced30_epoch_150.ckpt").write_bytes(b"pickled")
    with pytest.raises(ValueError, match="Refusing pickled"):
        hifinn.load_projector_weights(root / "swissprot_reduced30_epoch_150.ckpt")
    with pytest.raises(ValueError, match="Refusing pickled"):
        hifinn.run(root, out, "ec", {})
    (root / "swissprot_reduced30_epoch_150.ckpt").unlink()

    # Object/pickled NPZ array explicitly rejected by allow_pickle=False
    np.savez(root / "lookup.npz", ids=np.array([{"bad": 1}], dtype=object))
    np.savez(
        root / "queries.npz",
        ids=np.array(["Q1"]),
        hifinn_embeddings=np.ones((1, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        hifinn.run(root, out, "ec", {"output_dim": 4})

    # Duplicate IDs and invalid EC strings rejected
    with pytest.raises(ValueError, match="duplicate"):
        hifinn.knn_annotate(
            np.ones((2, 4), dtype=np.float32),
            ["Q1", "Q1"],
            np.ones((1, 4), dtype=np.float32),
            ["L1"],
            [["1.1.1.1"]],
        )
    with pytest.raises(ValueError, match="Invalid EC"):
        hifinn.normalize_ec_number("1.2.3.4.5")
