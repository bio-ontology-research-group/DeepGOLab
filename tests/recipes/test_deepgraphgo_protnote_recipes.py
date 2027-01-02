"""Focused declarative recipe tests for DeepGraphGO and ProtNote."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from deepgolab import interaction
from deepgolab.methods import execute, load_method, plan
from pydantic import ValidationError

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_ppi_root(root: Path) -> None:
    """Create a tiny synthetic DeepGraphGO benchmark folder."""
    root.mkdir(parents=True, exist_ok=True)
    rosters = {
        "ppi": ["N0", "N1", "N2", "N3"],
        "mf_train": ["N0", "N1", "N2"],
        "mf_valid": ["N3", "V_HOMO"],
        "mf_test": ["T_DIRECT", "T_HOMO", "T_UNMAPPED"],
    }
    # Add T_DIRECT into ppi network as well so we have both direct and homology test proteins
    rosters["ppi"] = ["N0", "N1", "N2", "N3", "T_DIRECT"]
    for prefix, pids in rosters.items():
        (root / f"{prefix}_pid_list.txt").write_text("".join(f"{p}\n" for p in pids))
        (root / f"{prefix}.fasta").write_text("".join(f">{p}\nACDEFGHIK\n" for p in pids))

    # Ground truth includes root GO:0003674 to test exclude_roots behavior
    (root / "mf_train_go.txt").write_text(
        "N0 GO:0000001\nN0 GO:0003674\nN1 GO:0000002\nN1 GO:0003674\nN2 GO:0000001\nN2 GO:0000002\n"
    )
    (root / "mf_valid_go.txt").write_text("N3 GO:0000001\nV_HOMO GO:0000002\n")
    (root / "mf_test_go.txt").write_text(
        "T_DIRECT GO:0000001\nT_DIRECT GO:0003674\nT_HOMO GO:0000002\nT_UNMAPPED GO:0000001\n"
    )
    # Homology matches: V_HOMO -> N1 (score 50), T_HOMO -> N2 (score 15) and N0 (score 5)
    (root / "matched.tsv").write_text("V_HOMO N1 50.0\nT_HOMO N0 5.0\nT_HOMO N2 15.0\n")
    adj = np.array(
        [
            [0.0, 0.8, 0.2, 0.9, 0.7],
            [0.8, 0.0, 0.6, 0.1, 0.0],
            [0.2, 0.6, 0.0, 0.3, 0.4],
            [0.9, 0.1, 0.3, 0.0, 0.5],
            [0.7, 0.0, 0.4, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    sp.save_npz(root / "ppi_mat.npz", sp.csr_matrix(adj))
    feats = np.array(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    sp.save_npz(root / "ppi_interpro.npz", sp.csr_matrix(feats))


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_deepgraphgo_legacy_and_declarative_defaults_agree(tmp_path):
    committed = load_method(ROOT / "recipes/methods/deepgraphgo.yaml")
    legacy_yaml = _write_yaml(
        tmp_path / "legacy.yaml",
        {
            "benchmark": "ppi-deepgraphgo",
            "method": "deepgraphgo",
            "top": 100,
            "hidden": 512,
            "depth": 2,
            "dropout": 0.5,
            "epochs": 10,
            "batch_size": 40,
            "seeds": [0, 1, 2],
        },
    )
    legacy = load_method(legacy_yaml)
    assert interaction.resolve_config(committed.model_dump()) == interaction.resolve_config(
        legacy.model_dump()
    )


def test_deepgraphgo_declarative_inputs_control_graph_features_and_homology(tmp_path):
    data_root = tmp_path / "ppi"
    _make_synthetic_ppi_root(data_root)

    # Variant A: default interpro + matched_hits + asymmetric norm
    recipe_a = _write_yaml(
        tmp_path / "a.yaml",
        {
            "method": "deepgraphgo",
            "inputs": {
                "features": "interpro",
                "homology": "matched_hits",
                "min_hit_score": 10.0,
                "top": 2,
                "normalization": "asymmetric",
                "self_loop": 1.0,
            },
            "training": {"seeds": [0], "epochs": 1, "batch_size": 2, "device": "cpu"},
        },
    )
    out_a = tmp_path / "out_a"
    execute(recipe_a, "prepare", data_root, out_a, "mf", ROOT)
    split_a = np.load(out_a / "mf/split.npz")
    # T_DIRECT -> 4, T_HOMO -> N2 (index 2, score 15 >= 10), T_UNMAPPED -> -1
    assert split_a["test_nodes"].tolist() == [4, 2, -1]
    assert sp.load_npz(out_a / "mf/features.npz").shape == (5, 4)

    # Variant B: degree features + direct_only homology + row normalization + min_hit_score change
    recipe_b = _write_yaml(
        tmp_path / "b.yaml",
        {
            "method": "deepgraphgo",
            "inputs": {
                "features": "degree",
                "homology": "direct_only",
                "top": 4,
                "normalization": "row",
                "self_loop": 2.0,
            },
            "training": {"seeds": [0], "epochs": 1, "batch_size": 2, "device": "cpu"},
        },
    )
    out_b = tmp_path / "out_b"
    execute(recipe_b, "prepare", data_root, out_b, "mf", ROOT)
    split_b = np.load(out_b / "mf/split.npz")
    # With direct_only, V_HOMO and T_HOMO remain unmapped (-1)
    assert split_b["valid_nodes"].tolist() == [3, -1]
    assert split_b["test_nodes"].tolist() == [4, -1, -1]
    # Degree features have 3 columns
    assert sp.load_npz(out_b / "mf/features.npz").shape == (5, 3)
    graph_b = sp.load_npz(out_b / "mf/graph.npz").toarray()
    np.testing.assert_allclose(graph_b.sum(axis=1), np.ones(5), atol=1e-6)
    assert not np.allclose(sp.load_npz(out_a / "mf/graph.npz").toarray(), graph_b)

    # Mismatched prepare vs train recipe must be rejected cleanly (both fan-in and other input settings)
    with pytest.raises(ValueError, match="Graph fan-in differs"):
        execute(recipe_b, "train", data_root, out_a, "mf", ROOT, check=True)
    recipe_same_top_diff_norm = _write_yaml(
        tmp_path / "same_top.yaml",
        {
            "method": "deepgraphgo",
            "inputs": {
                "features": "interpro",
                "homology": "matched_hits",
                "min_hit_score": 10.0,
                "top": 2,
                "normalization": "row",
                "self_loop": 1.0,
            },
            "training": {"seeds": [0], "epochs": 1, "batch_size": 2, "device": "cpu"},
        },
    )
    with pytest.raises(ValueError, match="Prepared inputs configuration differs"):
        execute(recipe_same_top_diff_norm, "train", data_root, out_a, "mf", ROOT, check=True)


def test_deepgraphgo_architecture_training_ensemble_and_evaluation_variants(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    data_root = tmp_path / "ppi"
    _make_synthetic_ppi_root(data_root)

    # Variant 1: depth=0 (domain-only MLP without message passing), gelu, focal loss, sgd, 2 seeds
    recipe_1 = _write_yaml(
        tmp_path / "dgg_v1.yaml",
        {
            "method": "deepgraphgo",
            "inputs": {"features": "identity", "top": 3, "normalization": "symmetric"},
            "model": {
                "hidden": 12,
                "depth": 0,
                "dropout": 0.0,
                "residual": False,
                "activation": "gelu",
                "input_pooling": "mean",
            },
            "training": {
                "loss": "focal",
                "focal_gamma": 1.5,
                "optimizer": "sgd",
                "learning_rate": 0.05,
                "weight_decay": 0.0,
                "grad_clip": 0.5,
                "epochs": 3,
                "batch_size": 2,
                "selection": "val_loss",
                "seeds": [3, 7],
                "device": "cpu",
            },
            "inference": {"batch_size": 1, "ensemble": "mean"},
            "evaluation": {"metric": "deepgraphgo.fmax", "exclude_roots": True, "top_pair_aupr": 2},
        },
    )
    out_1 = tmp_path / "run_v1"
    execute(recipe_1, "prepare", data_root, out_1, "mf", ROOT)
    execute(recipe_1, "train", data_root, out_1, "mf", ROOT, check=True)
    execute(recipe_1, "train", data_root, out_1, "mf", ROOT)
    execute(recipe_1, "score", data_root, out_1, "mf", ROOT)
    rep_mean = json.loads((out_1 / "mf/scores.json").read_text())
    assert rep_mean["proteins"] == 3 and rep_mean["mapped"] == 2
    assert [m["seed"] for m in rep_mean["members"]] == [3, 7]
    assert rep_mean["ensemble"] == "mean"

    # Re-scoring the exact same trained members with max ensemble & top_k=1 postprocessing changes outputs
    recipe_max = _write_yaml(
        tmp_path / "dgg_max.yaml",
        {
            **yaml.safe_load(recipe_1.read_text()),
            "inference": {"batch_size": 1, "ensemble": "max"},
            "evaluation": {
                "metric": "flat.fmax",
                "exclude_roots": False,
                "top_pair_aupr": 1,
                "postprocess": [{"name": "top_k", "k": 1}],
            },
        },
    )
    execute(recipe_max, "score", data_root, out_1, "mf", ROOT)
    rep_max = json.loads((out_1 / "mf/scores.json").read_text())
    assert rep_max["ensemble"] == "max"
    assert rep_max["primary_metric"] == "flat.fmax"
    assert rep_max["pair_aupr_top"] != rep_mean["pair_aupr_top"] or rep_max["fmax"] != rep_mean["fmax"]

    # Variant 2: depth=2 residual GCN with weighted_bce & adamw produces distinct member predictions
    recipe_2 = _write_yaml(
        tmp_path / "dgg_v2.yaml",
        {
            "method": "deepgraphgo",
            "inputs": {"features": "interpro", "top": 3, "normalization": "asymmetric"},
            "model": {"hidden": 16, "depth": 2, "dropout": 0.1, "residual": True, "activation": "elu"},
            "training": {
                "loss": "weighted_bce",
                "pos_weight": 3.0,
                "optimizer": "adamw",
                "learning_rate": 0.01,
                "epochs": 3,
                "batch_size": 2,
                "selection": "last",
                "seeds": [3, 7],
                "device": "cpu",
            },
        },
    )
    out_2 = tmp_path / "run_v2"
    execute(recipe_2, "prepare", data_root, out_2, "mf", ROOT)
    execute(recipe_2, "train", data_root, out_2, "mf", ROOT)
    m1_v1 = np.load(out_1 / "mf/member-1.npz")["scores"]
    m1_v2 = np.load(out_2 / "mf/member-1.npz")["scores"]
    assert not np.allclose(m1_v1, m1_v2)


def test_deepgraphgo_validation_errors(tmp_path):
    # Conflicting flat and nested parameters
    bad_conflict = _write_yaml(
        tmp_path / "conflict.yaml",
        {"method": "deepgraphgo", "hidden": 256, "model": {"hidden": 512}},
    )
    with pytest.raises(ValidationError, match="Conflicting"):
        load_method(bad_conflict)

    # Path traversal rejected
    bad_path = _write_yaml(
        tmp_path / "path.yaml",
        {"method": "deepgraphgo", "inputs": {"feature_file": "../escape.npz"}},
    )
    with pytest.raises(ValidationError, match="relative"):
        load_method(bad_path)

    # Missing threshold parameter in postprocess
    bad_post = _write_yaml(
        tmp_path / "post.yaml",
        {"method": "deepgraphgo", "evaluation": {"postprocess": [{"name": "threshold"}]}},
    )
    with pytest.raises(ValidationError, match="requires 't'"):
        load_method(bad_post)

    # Benchmark binding enforces 3 seeds for published ppi-deepgraphgo
    two_seeds_pub = _write_yaml(
        tmp_path / "pub2.yaml",
        {"benchmark": "ppi-deepgraphgo", "method": "deepgraphgo", "seeds": [0, 1]},
    )
    spec = load_method(two_seeds_pub)
    with pytest.raises(ValueError, match="three distinct seeds"):
        plan(spec, "train", tmp_path, tmp_path / "out", "mf", ROOT)


def _make_synthetic_protnote_h5(root: Path, seeds=(12, 22)) -> None:
    h5py = pytest.importorskip("h5py")
    root.mkdir(parents=True, exist_ok=True)
    terms = np.array([b"GO:0000001", b"GO:0000002", b"GO:0000003", b"GO:0000004"])
    pids = np.array([f"P{i}".encode() for i in range(6)])
    rng = np.random.default_rng(101)
    truth = np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 1],
            [0, 1, 0, 0],
        ],
        dtype=np.float16,
    )
    # Write tiny OBO where GO:0000001 is_a GO:0000003 for propagation test
    (root / "tiny.obo").write_text(
        "format-version: 1.2\n"
        "data-version: releases/2024-01-01\n\n"
        "[Term]\nid: GO:0000003\nname: parent\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0000001\nname: child\nnamespace: molecular_function\nis_a: GO:0000003 ! parent\n\n"
        "[Term]\nid: GO:0000002\nname: sibling\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0000004\nname: other\nnamespace: molecular_function\n"
    )
    pattern = "synth_{kind}_{seed}.h5"
    with h5py.File(root / pattern.format(kind="labels", seed=seeds[0]), "w") as yf:
        grp = yf.create_group("labels_df")
        grp.create_dataset("axis0", data=terms)
        grp.create_dataset("axis1", data=pids)
        grp.create_dataset("block0_items", data=terms)
        grp.create_dataset("block0_values", data=truth)

    for idx, s in enumerate(seeds):
        # Craft logits where child GO:0000001 has higher logit than parent GO:0000003 on row 2
        raw = rng.normal(loc=-0.5 + 0.4 * idx, scale=1.5, size=truth.shape) + 1.2 * truth
        raw[2, 0] = 3.0
        raw[2, 2] = -2.0
        logits = raw.astype(np.float16)
        with h5py.File(root / pattern.format(kind="logits", seed=s), "w") as xf:
            grp = xf.create_group("logits_df")
            grp.create_dataset("axis0", data=terms)
            grp.create_dataset("axis1", data=pids)
            grp.create_dataset("block0_items", data=terms)
            grp.create_dataset("block0_values", data=logits)


def test_protnote_replay_configurable_postprocessing_and_aggregation(tmp_path):
    replay_root = tmp_path / "protnote_h5"
    _make_synthetic_protnote_h5(replay_root, seeds=(12, 22))

    base_cfg = {
        "method": "protnote",
        "mode": "replay",
        "protocol": "go_rand_test",
        "seeds": [12, 22],
        "inputs": {
            "logits_pattern": "synth_{kind}_{seed}.h5",
            "labels_seed": 12,
            "reference_file": None,
            "strict_shape": False,
        },
        "postprocess": {
            "temperature": 1.0,
            "min_probability": 0.0,
            "top_k": None,
            "propagate_obo": None,
        },
        "evaluation": {
            "aggregation": "metric_mean",
            "precision": "float16_lut",
            "workers": 1,
        },
    }
    r_base = _write_yaml(tmp_path / "pn_base.yaml", base_cfg)
    out_base = tmp_path / "out_base"
    execute(r_base, "score", replay_root, out_base, "go", ROOT, released=True)
    rep_base = json.loads((out_base / "go/scores.json").read_text())
    assert rep_base["source"] == "released logits"
    assert rep_base["aggregation"] == "metric_mean"
    assert len(rep_base["members"]) == 2

    # Changing aggregation to probability_mean changes final ensemble score vs member metric mean
    cfg_prob = {
        **base_cfg,
        "evaluation": {**base_cfg["evaluation"], "aggregation": "probability_mean"},
    }
    r_prob = _write_yaml(tmp_path / "pn_prob.yaml", cfg_prob)
    out_prob = tmp_path / "out_prob"
    execute(r_prob, "score", replay_root, out_prob, "go", ROOT, released=True)
    rep_prob = json.loads((out_prob / "go/scores.json").read_text())
    assert rep_prob["aggregation"] == "probability_mean"
    assert rep_prob["macro_map_member_mean"] == pytest.approx(rep_base["macro_map"], abs=1e-6)
    assert rep_prob["macro_map"] != pytest.approx(rep_base["macro_map"], abs=1e-6)

    # Postprocessing: top_k=1 + ontology propagation + min_probability measurably alters predictions
    cfg_post = {
        **base_cfg,
        "postprocess": {
            "temperature": 2.0,
            "min_probability": 0.45,
            "top_k": 1,
            "propagate_obo": "tiny.obo",
        },
    }
    r_post = _write_yaml(tmp_path / "pn_post.yaml", cfg_post)
    out_post = tmp_path / "out_post"
    execute(r_post, "score", replay_root, out_post, "go", ROOT, released=True)
    rep_post = json.loads((out_post / "go/scores.json").read_text())
    assert rep_post["macro_map"] != pytest.approx(rep_base["macro_map"], abs=1e-5)


def _make_synthetic_protnote_fit_root(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    terms = ["GO:0000010", "GO:0000020", "GO:0000030"]
    rng = np.random.default_rng(77)
    # 2 descriptions per label -> shape (3, 2, 8)
    label_emb = rng.normal(size=(3, 2, 8)).astype(np.float32)
    np.savez(root / "label_embeddings.npz", terms=np.asarray(terms), embeddings=label_emb)

    folds = {
        "train": [
            ("TR1", "ACDEFGHIKLMNP", ["GO:0000010"]),
            ("TR2", "KLMNPQRSTVWY", ["GO:0000020", "GO:0000030"]),
            ("TR3", "ACDEFGHIK", ["GO:0000010", "GO:0000030"]),
            ("TR4", "QRSTVWYACDEF", ["GO:0000020"]),
        ],
        "valid": [
            ("VA1", "ACDEFGHIKLM", ["GO:0000010"]),
            ("VA2", "NPQRSTVWYAC", ["GO:0000020", "GO:0000030"]),
        ],
        "test": [
            ("TE1", "ACDEFGHIKL", ["GO:0000010"]),
            ("TE2", "MNPQRSTVWY", ["GO:0000020"]),
            ("TE3", "GHIKLMNPQR", ["GO:0000030"]),
        ],
    }
    all_ids = []
    for fold, entries in folds.items():
        lines = []
        for pid, seq, ann in entries:
            lines.append(f">{pid} {' '.join(ann)}\n{seq}\n")
            all_ids.append(pid)
        (root / f"{fold}.fasta").write_text("".join(lines))

    seq_emb = rng.normal(size=(len(all_ids), 10)).astype(np.float32)
    np.savez(root / "sequence_embeddings.npz", ids=np.asarray(all_ids), embeddings=seq_emb)


@pytest.mark.parametrize("fusion", ["concatenation_diff", "similarity"])
def test_protnote_multimodal_fit_predict_and_score(tmp_path, monkeypatch, fusion):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    fit_root = tmp_path / "pn_fit_data"
    _make_synthetic_protnote_fit_root(fit_root)

    use_precomputed = fusion == "similarity"
    recipe_path = _write_yaml(
        tmp_path / f"pn_fit_{fusion}.yaml",
        {
            "method": "protnote",
            "mode": "fit",
            "protocol": "multimodal_fit",
            "inputs": {
                "sequence_features": "precomputed" if use_precomputed else "proteinfer",
                "max_len": 64,
                "descriptions_per_label": 2,
            },
            "model": {
                "sequence_encoder": "precomputed" if use_precomputed else "proteinfer",
                "filters": 16,
                "kernel_size": 3,
                "num_layers": 2,
                "dilation_rate": 2,
                "latent_dim": 12,
                "projection_layers": 2,
                "fusion": fusion,
                "output_mlp_layers": 2,
                "output_mlp_scale": 1.0,
                "batch_norm": True,
                "dropout": 0.1,
                "label_noising_alpha": 0.05,
                "temperature": 0.1,
            },
            "training": {
                "loss": "bce" if use_precomputed else "focal",
                "optimizer": "adamw",
                "learning_rate": 0.01,
                "epochs": 2,
                "batch_size": 2,
                "selection": "val_macro_map",
                "seeds": [12, 22],
                "device": "cpu",
            },
            "postprocess": {"temperature": 1.0, "top_k": 2},
            "evaluation": {"aggregation": "logit_mean"},
        },
    )
    out_dir = tmp_path / f"out_{fusion}"
    execute(recipe_path, "prepare", fit_root, out_dir, "go", ROOT)
    execute(recipe_path, "train", fit_root, out_dir, "go", ROOT, check=True)
    assert not list((out_dir / "go").glob("model-*.pt"))
    execute(recipe_path, "train", fit_root, out_dir, "go", ROOT)
    assert (out_dir / "go/model-1.pt").is_file() and (out_dir / "go/model-2.pt").is_file()
    execute(recipe_path, "predict", fit_root, out_dir, "go", ROOT)
    execute(recipe_path, "score", fit_root, out_dir, "go", ROOT)
    report = json.loads((out_dir / "go/scores.json").read_text())
    assert report["source"] == "retrained"
    assert report["aggregation"] == "logit_mean"
    assert [m["seed"] for m in report["members"]] == [12, 22]
    assert 0.0 <= report["macro_map"] <= 1.0
    assert 0.0 <= report["micro_map"] <= 1.0


def test_protnote_mode_and_parameter_validation(tmp_path):
    # Replay mode rejects trainable model or training sections
    bad_replay = _write_yaml(
        tmp_path / "bad_replay.yaml",
        {
            "method": "protnote",
            "mode": "replay",
            "protocol": "go_rand_test",
            "model": {"latent_dim": 64},
        },
    )
    with pytest.raises(ValidationError, match="replay mode cannot specify trainable"):
        load_method(bad_replay)

    # Replay mode rejects train action
    replay_spec = load_method(ROOT / "recipes/methods/protnote.yaml")
    with pytest.raises(ValueError, match="replay mode requires score --released"):
        plan(replay_spec, "train", tmp_path, tmp_path, "go", ROOT)

    # Fit mode rejects --released flag
    fit_yaml = _write_yaml(
        tmp_path / "fit.yaml",
        {"method": "protnote", "mode": "fit", "protocol": "multimodal_fit"},
    )
    fit_spec = load_method(fit_yaml)
    with pytest.raises(ValueError, match="does not use --released"):
        plan(fit_spec, "score", tmp_path, tmp_path, "go", ROOT, released=True)

    # Mismatched sequence_features and sequence_encoder rejected
    bad_pair = _write_yaml(
        tmp_path / "bad_pair.yaml",
        {
            "method": "protnote",
            "mode": "fit",
            "protocol": "multimodal_fit",
            "inputs": {"sequence_features": "precomputed"},
            "model": {"sequence_encoder": "proteinfer"},
        },
    )
    with pytest.raises(ValidationError, match="must pair with"):
        load_method(bad_pair)
