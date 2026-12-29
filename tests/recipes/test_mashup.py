"""Deterministic unit and numerical parity tests for Mashup (Cho 2016) and deepNF (Gligorijevic 2018)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize as opt
import scipy.sparse as sp
import yaml
from deepgolab import deepnf, mashup

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes" / "methods"


def _build_orthogonal_fusion_fixture(
    dest: Path,
    *,
    aspect: str = "mf",
    networks: str = "both",
) -> dict[str, np.ndarray]:
    """Create a 24-protein, 4-module multi-label benchmark where fusion is strictly required.

    Modules A (0..5), B (6..11), C (12..17), D (18..23):
    - Network 1 connects (A U C) and (B U D), leaving A indistinguishable from C and B from D.
    - Network 2 connects (A U B) and (C U D), leaving A indistinguishable from B and C from D.
    - Multi-label terms encode the four quadrants A={t0,t1}, B={t1,t2}, C={t2,t3}, D={t0,t3}.
    """
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    n = 24

    net1 = rng.uniform(0.01, 0.03, size=(n, n))
    for grp in (list(range(0, 6)) + list(range(12, 18)), list(range(6, 12)) + list(range(18, 24))):
        for u in grp:
            for v in grp:
                if u < v:
                    w = 0.75 + 0.2 * rng.random()
                    net1[u, v] = net1[v, u] = w
    net1 = 0.5 * (net1 + net1.T)
    np.fill_diagonal(net1, 0.0)

    net2 = rng.uniform(0.01, 0.03, size=(n, n))
    for grp in (list(range(0, 12)), list(range(12, 24))):
        for u in grp:
            for v in grp:
                if u < v:
                    w = 0.75 + 0.2 * rng.random()
                    net2[u, v] = net2[v, u] = w
    net2 = 0.5 * (net2 + net2.T)
    np.fill_diagonal(net2, 0.0)

    if networks == "net1":
        adjs = np.stack([net1]).astype(np.float32)
        names = np.asarray(["experimental"], dtype=str)
    elif networks == "net2":
        adjs = np.stack([net2]).astype(np.float32)
        names = np.asarray(["coexpression"], dtype=str)
    else:
        adjs = np.stack([net1, net2]).astype(np.float32)
        names = np.asarray(["experimental", "coexpression"], dtype=str)

    proteins = np.asarray([f"P{i:02d}" for i in range(n)], dtype=str)
    terms = np.asarray(["GO:0003677", "GO:0005524", "GO:0016301", "GO:0046872"], dtype=str)

    labels = np.zeros((n, 4), dtype=np.uint8)
    labels[0:6, [0, 1]] = 1
    labels[6:12, [1, 2]] = 1
    labels[12:18, [2, 3]] = 1
    labels[18:24, [0, 3]] = 1

    train_idx = np.array([0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21], dtype=np.int64)
    valid_idx = np.array([4, 10, 16, 22], dtype=np.int64)
    test_idx = np.array([5, 11, 17, 23], dtype=np.int64)

    np.savez_compressed(
        dest / "networks.npz",
        proteins=proteins,
        network_names=names,
        adjacencies=adjs,
    )
    np.savez_compressed(
        dest / f"{aspect}_labels.npz",
        proteins=proteins,
        terms=terms,
        labels=labels,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
    )
    return {"net1": net1, "net2": net2, "labels": labels, "test_idx": test_idx}


def _assert_no_arrays_in_summary(obj: object) -> None:
    if isinstance(obj, np.ndarray | np.generic):
        raise AssertionError(f"Found uncasted NumPy object in summary: {type(obj)}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_no_arrays_in_summary(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_arrays_in_summary(item)


def test_recipe_yaml_contracts(tmp_path, monkeypatch):
    from deepgolab.methods import execute, load_method, plan

    for name, mod in [("mashup", mashup), ("deepnf", deepnf)]:
        recipe_path = RECIPES / f"{name}.yaml"
        raw = yaml.safe_load(recipe_path.read_text())
        assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
        assert raw["method"] == name
        assert raw["protocol"] == "reference"
        assert raw["params"] == mod.DEFAULT_PARAMS
        spec = load_method(recipe_path)
        assert plan(spec, "run", tmp_path, tmp_path / "out", "mf", ROOT) == []

    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    in_dir = tmp_path / "cli_in"
    _build_orthogonal_fusion_fixture(in_dir)
    record = execute(RECIPES / "mashup.yaml", "run", in_dir, tmp_path / "cli_out", "mf", ROOT)
    assert record["completed"] is True
    assert (tmp_path / "cli_out" / "mf" / "summary.json").is_file()
    assert (tmp_path / "cli_out" / "mf" / "predictions.npz").is_file()


def test_mashup_rwr_exact_closed_form_and_upstream_reference():
    # Analytical 4-node graph: unit triangle (0, 1, 2) + isolated node (3) with restart r = 0.5.
    # Stationary RWR satisfies a = 0.5 * b + 0.5, b = 0.25 * (a + b) => a = 0.6, b = 0.2; node 3 = 1.0.
    adj4 = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    q4 = mashup.rwr(adj4, restart_prob=0.5)
    expected_q4 = np.array(
        [
            [0.6, 0.2, 0.2, 0.0],
            [0.2, 0.6, 0.2, 0.0],
            [0.2, 0.2, 0.6, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(q4, expected_q4, rtol=0.0, atol=1e-12)

    # Asymmetric weighted 5-node graph with diagonal self-loops (which mashup.m + rwr.m remove).
    adj5 = np.array(
        [
            [2.0, 0.8, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.4, 0.2, 0.0],
            [0.3, 0.0, 0.0, 0.9, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0, 1.0],
        ]
    )
    q5 = mashup.rwr(adj5, restart_prob=0.5)
    np.testing.assert_allclose(q5.sum(axis=0), np.ones(5), atol=1e-12)
    np.testing.assert_allclose(
        q5[:, 0],
        [0.5617191992, 0.2393497465, 0.1208509749, 0.0465866918, 0.0314933877],
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        q5[:, 3],
        [0.0465866918, 0.1082536198, 0.2538288641, 0.5770869270, 0.0142438973],
        rtol=0.0,
        atol=1e-9,
    )


def test_mashup_svd_and_lbfgs_gradients_and_reconstruction():
    net_a = np.array(
        [
            [0.0, 0.9, 0.7, 0.0, 0.0],
            [0.9, 0.0, 0.8, 0.1, 0.0],
            [0.7, 0.8, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0, 0.85],
            [0.0, 0.0, 0.0, 0.85, 0.0],
        ]
    )
    net_b = np.array(
        [
            [0.0, 0.8, 0.0, 0.05, 0.0],
            [0.8, 0.0, 0.6, 0.0, 0.0],
            [0.0, 0.6, 0.0, 0.2, 0.0],
            [0.05, 0.0, 0.2, 0.0, 0.95],
            [0.0, 0.0, 0.0, 0.95, 0.0],
        ]
    )

    # Full-rank SVD (ndim = 5): X @ X.T must equal (sum_k R_k @ R_k.T)^(1/2) exactly.
    emb_full, qs = mashup.mashup_svd([net_a, net_b], ndim=5, restart_prob=0.5)
    gram = sum(np.log(q + 0.2) @ np.log(q + 0.2).T for q in qs)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (gram + gram.T))
    root_gram = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
    np.testing.assert_allclose(emb_full @ emb_full.T, root_gram, rtol=1e-11, atol=1e-11)

    # Analytical gradient verification for L-BFGS KL-divergence objective (vector_embedding.m).
    q_concat = np.vstack(qs) / 2.0
    rng = np.random.default_rng(7)
    probe = rng.normal(scale=0.2, size=3 * (5 + 10))
    grad_err = opt.check_grad(
        lambda v: mashup.mashup_kl_loss_and_grad(v, q_concat, 3)[0],
        lambda v: mashup.mashup_kl_loss_and_grad(v, q_concat, 3)[1],
        probe,
    )
    assert grad_err < 1e-6

    uniform_kl, _ = mashup.mashup_kl_loss_and_grad(np.zeros_like(probe), q_concat, 3)
    emb_lbfgs, _, opt_kl = mashup.mashup_lbfgs([net_a, net_b], ndim=3, max_iter=300, seed=7)
    assert emb_lbfgs.shape == (5, 3)
    assert opt_kl < 0.02 * uniform_kl


def test_deepnf_rwr_and_ppmi_exact_analytical_and_upstream_parity():
    # Analytical 4-node triangle + isolated node:
    # Off-diagonal triangle entries in PPMI equal ln(2); isolated node (3, 3) equals ln(4) = 2*ln(2).
    adj4 = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    cooc4 = deepnf.rwr(adj4, walk_steps=3, alpha=0.98)
    # Row sums of sum_{t=1}^3 P^(t) equal K = 3.0 for every node.
    np.testing.assert_allclose(cooc4.sum(axis=1), np.full(4, 3.0), atol=1e-12)

    ppmi4 = deepnf.ppmi_matrix(cooc4)
    ln2 = float(np.log(2.0))
    expected_ppmi4 = np.array(
        [
            [0.0, ln2, ln2, 0.0],
            [ln2, 0.0, ln2, 0.0],
            [ln2, ln2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0 * ln2],
        ]
    )
    np.testing.assert_allclose(ppmi4, expected_ppmi4, rtol=0.0, atol=1e-12)

    scaled4 = deepnf.preprocess_networks([adj4], walk_steps=3, alpha=0.98)[0]
    expected_scaled4 = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(scaled4, expected_scaled4, rtol=0.0, atol=1e-7)

    # Inhomogeneous asymmetric 5-node graph: verify exact numerical match to VGligorijevic/deepNF
    # _scaleSimMat + RWR + PPMI_matrix equations where row and column sums of off-diagonal M differ.
    adj5 = np.array(
        [
            [2.0, 0.8, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.4, 0.2, 0.0],
            [0.3, 0.0, 0.0, 0.9, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0, 1.0],
        ]
    )
    ppmi5 = deepnf.ppmi_matrix(deepnf.rwr(adj5, walk_steps=3, alpha=0.98))
    np.testing.assert_allclose(
        ppmi5[0],
        [0.0, 0.1272823069, 0.1447020716, 0.0789796622, 0.6538955186],
        rtol=0.0,
        atol=1e-9,
    )


def test_deepnf_multimodal_autoencoder_architecture_and_denoising(monkeypatch):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    rng = np.random.default_rng(99)
    base_a = rng.uniform(0.0, 1.0, size=(12, 12)).astype(np.float32)
    base_b = rng.uniform(0.0, 1.0, size=(12, 12)).astype(np.float32)

    # 7-layer human-style MDA (branch -> shared -> bottleneck -> shared -> concat -> branch -> out)
    emb_mda, model_mda, stats_mda = deepnf.train_autoencoder(
        [base_a, base_b],
        branch_dim=10,
        shared_dims=[14],
        bottleneck_dim=6,
        noise_factor=0.1,
        epochs=25,
        batch_size=4,
        learning_rate=0.02,
        optimizer_name="adam",
        valid_fraction=0.25,
        patience=25,
        seed=123,
    )
    assert emb_mda.shape == (12, 6)
    assert ((emb_mda > 0.0) & (emb_mda < 1.0)).all()
    assert model_mda.concat_decoder is not None
    assert stats_mda["final_train_loss"] < stats_mda["initial_train_loss"]

    # Single-network AE (n_networks = 1)
    emb_ae, model_ae, stats_ae = deepnf.train_autoencoder(
        [base_a],
        branch_dim=8,
        shared_dims=[],
        bottleneck_dim=4,
        noise_factor=0.0,
        epochs=20,
        batch_size=6,
        learning_rate=0.02,
        optimizer_name="adam",
        valid_fraction=0.0,
        patience=20,
        seed=123,
    )
    assert emb_ae.shape == (12, 4)
    assert model_ae.concat_decoder is None
    assert stats_ae["final_train_loss"] < stats_ae["initial_train_loss"]


def test_multilabel_metrics_upstream_and_standard():
    # Exact hand-checked PR & classification example:
    # 1-D ranking [1, 0, 1, 0] with strictly decreasing scores [0.9, 0.8, 0.7, 0.1]:
    # Standard AP = (1/1 + 2/3) / 2 = 5/6; upstream unanchored trapz = 0.5 * (1/2 + 2/3) * 0.5 = 7/24.
    y_1d = np.array([1, 0, 1, 0])
    s_1d = np.array([0.9, 0.8, 0.7, 0.1])
    assert mashup.average_precision(y_1d, s_1d) == pytest.approx(5.0 / 6.0, abs=1e-12)
    assert mashup.upstream_real_aupr(y_1d, s_1d) == pytest.approx(7.0 / 24.0, abs=1e-12)

    # Single positive (P = 1) at rank 1: standard AP = 1.0, upstream unanchored trapz = (1-1)/1 = 0.0.
    assert mashup.average_precision([1, 0, 0], [0.9, 0.2, 0.1]) == pytest.approx(1.0, abs=1e-12)
    assert mashup.upstream_real_aupr([1, 0, 0], [0.9, 0.2, 0.1]) == pytest.approx(0.0, abs=1e-12)

    # Multi-label matrix: 2 proteins x 4 terms, top_k = 2
    y_true = np.array([[1, 0, 1, 0], [0, 1, 0, 0]], dtype=np.uint8)
    y_score = np.array([[0.95, 0.10, 0.80, 0.05], [0.20, 0.90, 0.40, 0.05]])
    y_pred = np.array([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
    m = mashup.evaluate_multilabel(y_true, y_score, y_pred, top_k=2)
    assert m["micro_aupr"] == pytest.approx(1.0, abs=1e-12)
    assert m["upstream_micro_aupr"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert m["top1_acc"] == pytest.approx(1.0, abs=1e-12)
    assert m["subset_acc"] == pytest.approx(0.5, abs=1e-12)
    # Top-2 selects 2 positives per row -> 4 predicted, 3 true positives, 1 FP, 0 FN => F1 = 6/7
    assert m["top3_f1"] == pytest.approx(6.0 / 7.0, abs=1e-12)
    assert m["fmax"] == pytest.approx(1.0, abs=1e-12)


def test_mashup_and_deepnf_run_fusion_outperforms_single_networks(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    root_n1 = tmp_path / "net1"
    root_n2 = tmp_path / "net2"
    root_fused = tmp_path / "fused"
    _build_orthogonal_fusion_fixture(root_n1, networks="net1")
    _build_orthogonal_fusion_fixture(root_n2, networks="net2")
    _build_orthogonal_fusion_fixture(root_fused, networks="both")

    mashup_cfg = {"ndim": 4, "seed": 42}
    m_n1 = mashup.run(root_n1, tmp_path / "out_m_n1", "mf", mashup_cfg)
    m_n2 = mashup.run(root_n2, tmp_path / "out_m_n2", "mf", mashup_cfg)
    m_fused = mashup.run(root_fused, tmp_path / "out_m_fused", "mf", mashup_cfg)
    m_lbfgs = mashup.run(
        root_fused,
        tmp_path / "out_m_lbfgs",
        "mf",
        {"ndim": 4, "svd_approx": False, "max_iter": 250, "seed": 42},
    )

    # Fused Mashup achieves exact 1.0 ranking/classification on the 4 test proteins (8 positive pairs,
    # so upstream unanchored micro_aupr = (8 - 1) / 8 = 0.875) and strictly beats single networks.
    assert m_fused["metrics"]["micro_aupr"] == pytest.approx(1.0, abs=1e-12)
    assert m_fused["metrics"]["macro_aupr"] == pytest.approx(1.0, abs=1e-12)
    assert m_fused["metrics"]["upstream_micro_aupr"] == pytest.approx(0.875, abs=1e-12)
    assert m_fused["metrics"]["fmax"] == pytest.approx(1.0, abs=1e-12)
    assert m_fused["metrics"]["subset_acc"] == pytest.approx(1.0, abs=1e-12)
    assert m_fused["metrics"]["top1_acc"] == pytest.approx(1.0, abs=1e-12)
    assert m_fused["metrics"]["micro_aupr"] > m_n1["metrics"]["micro_aupr"]
    assert m_fused["metrics"]["micro_aupr"] > m_n2["metrics"]["micro_aupr"]
    assert m_lbfgs["metrics"]["micro_aupr"] >= 0.95

    deepnf_cfg = {
        "branch_dim": 16,
        "bottleneck_dim": 6,
        "epochs": 80,
        "batch_size": 6,
        "optimizer": "sgd",
        "learning_rate": 0.15,
        "momentum": 0.9,
        "noise_factor": 0.2,
        "valid_fraction": 0.0,
        "patience": 40,
        "seed": 123,
    }
    d_n1 = deepnf.run(root_n1, tmp_path / "out_d_n1", "mf", deepnf_cfg)
    d_n2 = deepnf.run(root_n2, tmp_path / "out_d_n2", "mf", deepnf_cfg)
    d_fused = deepnf.run(root_fused, tmp_path / "out_d_fused", "mf", deepnf_cfg)

    assert d_fused["embedding_mode"] == "mda"
    assert d_n1["embedding_mode"] == "ae"
    assert d_fused["metrics"]["micro_aupr"] == pytest.approx(1.0, abs=1e-12)
    assert d_fused["metrics"]["macro_aupr"] == pytest.approx(1.0, abs=1e-12)
    assert d_fused["metrics"]["upstream_micro_aupr"] == pytest.approx(0.875, abs=1e-12)
    assert d_fused["metrics"]["fmax"] == pytest.approx(1.0, abs=1e-12)
    assert d_fused["metrics"]["subset_acc"] == pytest.approx(1.0, abs=1e-12)
    assert d_fused["metrics"]["micro_aupr"] > d_n1["metrics"]["micro_aupr"]
    assert d_fused["metrics"]["micro_aupr"] > d_n2["metrics"]["micro_aupr"]

    # Verify pickle-free NPZ outputs and JSON-serializable matrix-free summary dicts.
    for out_dir, summary in [
        (tmp_path / "out_m_fused", m_fused),
        (tmp_path / "out_d_fused", d_fused),
    ]:
        _assert_no_arrays_in_summary(summary)
        serialized = json.dumps(summary, allow_nan=False)
        assert json.loads((out_dir / "scores.json").read_text()) == json.loads(serialized)
        assert summary["counts"]["proteins"] == 24
        assert summary["counts"]["networks"] == 2
        assert summary["counts"]["terms"] == 4
        assert len(summary["limitations"]) >= 4

        with np.load(out_dir / "embeddings.npz", allow_pickle=False) as emb_z:
            assert emb_z["proteins"].tolist() == [f"P{i:02d}" for i in range(24)]
            assert emb_z["embeddings"].shape[0] == 24
            assert ((emb_z["scaled_embeddings"] >= 0.0) & (emb_z["scaled_embeddings"] <= 1.0)).all()

        with np.load(out_dir / "predictions.npz", allow_pickle=False) as pred_z:
            assert pred_z["proteins"].tolist() == ["P05", "P11", "P17", "P23"]
            assert pred_z["scores"].shape == (4, 4)
            assert np.array_equal(pred_z["binary_predictions"], pred_z["labels"])


def test_edgelist_tsv_cross_validation_and_precomputed_embeddings(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    root = tmp_path / "text_inputs"
    nets_dir = root / "networks"
    nets_dir.mkdir(parents=True)
    proteins = [f"GENE_{i}" for i in range(16)]
    (root / "proteins.txt").write_text("\n".join(proteins) + "\n")

    # Network 1 as 1-based integer index edgelist (Mashup STRING format) connecting 1..8
    edges_1 = [f"{u} {v} 0.9" for u in range(1, 9) for v in range(u + 1, 9)]
    (nets_dir / "01_experimental.txt").write_text("# 1-based edgelist\n" + "\n".join(edges_1) + "\n")

    # Network 2 as sparse CSR NPZ connecting proteins 8..15 (indices 8..15)
    mat2 = np.zeros((16, 16), dtype=np.float32)
    for u in range(8, 16):
        for v in range(u + 1, 16):
            mat2[u, v] = mat2[v, u] = 0.85
    sp.save_npz(nets_dir / "02_coexpression.npz", sp.csr_matrix(mat2))

    # Plain-text BP annotations without split file -> triggers 4-fold cross-validation
    ann_lines = [f"GENE_{i}\tGO:0008152" for i in range(8)] + [
        f"GENE_{i}\tGO:0009987" for i in range(8, 16)
    ]
    (root / "bp_annotations.tsv").write_text("\n".join(ann_lines) + "\n")

    out_cv = tmp_path / "out_cv"
    res_cv = mashup.run(root, out_cv, "bp", {"ndim": 2, "cv_folds": 4, "seed": 11})
    assert res_cv["split_mode"] == "cv"
    assert res_cv["metrics"]["micro_aupr"] == pytest.approx(1.0, abs=1e-12)
    assert res_cv["metrics"]["upstream_micro_aupr"] == pytest.approx(0.75, abs=1e-12)
    assert res_cv["oof_metrics"]["upstream_micro_aupr"] == pytest.approx(15.0 / 16.0, abs=1e-12)
    assert res_cv["oof_metrics"]["upstream_macro_aupr"] == pytest.approx(7.0 / 8.0, abs=1e-12)
    assert res_cv["oof_metrics"]["fmax"] == pytest.approx(1.0, abs=1e-12)

    # Reuse saved embeddings.npz as precomputed embeddings for deepNF SVM stage
    (root / "embeddings.npz").write_bytes((out_cv / "embeddings.npz").read_bytes())
    res_pre = deepnf.run(
        root,
        tmp_path / "out_pre",
        "bp",
        {"use_precomputed_embeddings": True, "cv_folds": 4, "seed": 11},
    )
    assert res_pre["embedding_mode"] == "precomputed"
    assert res_pre["metrics"]["micro_aupr"] == pytest.approx(1.0, abs=1e-12)


def test_protfunc_no_train_guard_and_evaluate_only_replay(tmp_path, monkeypatch):
    root = tmp_path / "fixture"
    _build_orthogonal_fusion_fixture(root)

    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    out_m = tmp_path / "m_run"
    trained = mashup.run(root, out_m, "mf", {"ndim": 4, "seed": 42})

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        mashup.run(root, tmp_path / "blocked_m", "mf", {"ndim": 4})
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        deepnf.run(root, tmp_path / "blocked_d", "mf", {"branch_dim": 8, "bottleneck_dim": 4})

    # Scoring saved predictions with evaluate_only=True succeeds under PROTFUNC_NO_TRAIN=1
    replayed_m = mashup.run(root, out_m, "mf", {"evaluate_only": True})
    assert replayed_m["split_mode"] == "evaluate_only"
    assert replayed_m["metrics"] == trained["metrics"]

    (root / "mf_predictions.npz").write_bytes((out_m / "predictions.npz").read_bytes())
    replayed_d = deepnf.run(root, tmp_path / "replay_d", "mf", {"evaluate_only": True})
    assert replayed_d["metrics"] == trained["metrics"]


def test_input_validation_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    with pytest.raises(ValueError, match="non-negative"):
        mashup.rwr(np.array([[0.0, -0.5], [-0.5, 0.0]]))

    root = tmp_path / "bad"
    _build_orthogonal_fusion_fixture(root)
    with pytest.raises(ValueError, match="Unknown configuration"):
        mashup.run(root, tmp_path / "out", "mf", {"nonexistent_param": 1})
