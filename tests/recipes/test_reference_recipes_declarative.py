"""Focused tests for declarative YAML control, no-op prevention, and replay honesty across all 15 ReferenceRecipe methods."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from deepgolab import (
    blast2go,
    deepec,
    deepgo,
    deepnf,
    domainpfp,
    dpfunc,
    fastsinksource,
    genemania,
    golabeler,
    gopredsim,
    hifinn,
    interpro2go,
    mashup,
    netgo,
    wei2go,
)
from deepgolab.methods import execute, load_method, plan
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes" / "methods"

ALL_REFERENCE_MODULES = {
    "blast2go": blast2go,
    "wei2go": wei2go,
    "genemania": genemania,
    "fastsinksource": fastsinksource,
    "mashup": mashup,
    "deepnf": deepnf,
    "deepgo": deepgo,
    "deepec": deepec,
    "golabeler": golabeler,
    "netgo": netgo,
    "gopredsim": gopredsim,
    "domainpfp": domainpfp,
    "dpfunc": dpfunc,
    "hifinn": hifinn,
    "interpro2go": interpro2go,
}


def _write_recipe(path: Path, method: str, params: dict) -> Path:
    path.write_text(
        yaml.safe_dump({"method": method, "protocol": "reference", "params": params}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("method", sorted(ALL_REFERENCE_MODULES))
def test_all_15_reference_recipes_validate_at_load_and_reject_unknown_keys(
    tmp_path: Path, method: str
) -> None:
    committed = RECIPES / f"{method}.yaml"
    spec = load_method(committed)
    assert spec.method == method
    mod = ALL_REFERENCE_MODULES[method]
    assert callable(mod.validate_params)
    resolved = mod.validate_params(spec.params)
    assert isinstance(resolved, dict)

    bad = _write_recipe(tmp_path / f"bad_{method}.yaml", method, {"totally_unknown_yaml_key": 123})
    with pytest.raises((ValidationError, ValueError), match="Unknown"):
        load_method(bad)


# ---------------------------------------------------------------------------
# DeepGO: Table 3 archival replay honesty, novel variants, checkpoint checks
# ---------------------------------------------------------------------------


def test_deepgo_table3_released_replay_rejects_modified_yaml_params(tmp_path: Path) -> None:
    default_spec = load_method(RECIPES / "deepgo.yaml")
    cmds = plan(default_spec, "score", tmp_path, tmp_path, "mf", ROOT, released=True)
    assert len(cmds) == 1

    for override in (
        {"threshold": 0.5},
        {"use_ppi": False},
        {"architecture": "preprint"},
        {"round_scores": False},
        {"train": True},
    ):
        raw = yaml.safe_load((RECIPES / "deepgo.yaml").read_text(encoding="utf-8"))
        raw["params"].update(override)
        p = tmp_path / "deepgo_mod.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        mod_spec = load_method(p)
        with pytest.raises(ValueError, match="frozen archival predictions"):
            plan(mod_spec, "score", tmp_path, tmp_path, "mf", ROOT, released=True)


def test_deepgo_declarative_variants_checkpoint_guards_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    in_dir = tmp_path / "dg_in"
    in_dir.mkdir()

    np.savez(
        in_dir / "mf_terms.npz",
        terms=np.array(["GO:0003677", "GO:0003700"], dtype="U32"),
        is_a_edges=np.array([[1, 0]], dtype=np.int64),
    )
    np.savez(
        in_dir / "mf_train.npz",
        sequences=np.array(["MKTAYIAKQR", "ACDEFGHIKL", "MKTAYIAKQS", "ACDEFGHIKM"]),
        labels=np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )
    np.savez(
        in_dir / "mf_inputs.npz",
        ids=np.array(["Q1", "Q2"]),
        sequences=np.array(["MKTAYIAKQR", "ACDEFGHIKL"]),
        labels=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )

    base_params = {
        "train": True,
        "use_ppi": False,
        "max_seq_len": 12,
        "max_ngrams": 10,
        "embedding_dim": 4,
        "conv_filters": 2,
        "conv_kernel": 3,
        "pool_length": 2,
        "pool_stride": 1,
        "conv_activation": "elu",
        "dense_activation": "tanh",
        "architecture": "journal",
        "shared_dim": 6,
        "weight_init": "kaiming_normal",
        "optimizer": "adamw",
        "weight_decay": 0.01,
        "patience": 2,
        "round_scores": False,
        "epochs": 3,
        "batch_size": 2,
        "seed": 5,
    }
    rec_path = _write_recipe(tmp_path / "deepgo_elu.yaml", "deepgo", base_params)
    out_train = tmp_path / "out_train"
    record = execute(rec_path, "run", in_dir, out_train, "mf", ROOT)
    assert record["execution_mode"] == "train_and_predict"
    res = record["result"]
    assert res["conv_activation"] == "elu"
    assert res["dense_activation"] == "tanh"
    assert res["round_scores"] is False
    assert res["training"]["optimizer"] == "adamw"

    # Copy trained checkpoint to input directory and verify mismatched YAML params are rejected
    (in_dir / "mf_weights.npz").write_bytes((out_train / "mf" / "mf_weights.npz").read_bytes())
    infer_params = {**base_params, "train": False}

    bad_act = _write_recipe(
        tmp_path / "deepgo_bad_act.yaml", "deepgo", {**infer_params, "conv_activation": "relu"}
    )
    with pytest.raises(ValueError, match="conv_activation mismatch"):
        execute(bad_act, "run", in_dir, tmp_path / "out_bad1", "mf", ROOT)

    bad_ppi = _write_recipe(
        tmp_path / "deepgo_bad_ppi.yaml", "deepgo", {**infer_params, "use_ppi": True, "ppi_dim": 4}
    )
    with pytest.raises(ValueError, match="use_ppi mismatch"):
        execute(bad_ppi, "run", in_dir, tmp_path / "out_bad2", "mf", ROOT)

    # No-op guards at YAML load time
    for noop in (
        {"use_ppi": False, "ppi_dim": 64},
        {"architecture": "journal", "shared_dim": 1024, "node_dim": 64},
        {"architecture": "preprint", "node_dim": 256, "shared_dim": 512},
        {"optimizer": "adam", "rmsprop_alpha": 0.95},
        {"evaluate_only": True, "conv_filters": 16},
    ):
        with pytest.raises((ValidationError, ValueError)):
            load_method(_write_recipe(tmp_path / "noop_dg.yaml", "deepgo", noop))

    # Replay mode (evaluate_only=True) works under PROTFUNC_NO_TRAIN=1 and reflects threshold/round_scores
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    replay_rec = _write_recipe(
        tmp_path / "deepgo_replay.yaml",
        "deepgo",
        {"evaluate_only": True, "threshold": 0.99, "round_scores": True},
    )
    rep = execute(replay_rec, "run", in_dir, out_train, "mf", ROOT)
    assert rep["execution_mode"] == "evaluate_only"
    assert rep["result"]["mode"] == "evaluate_only"
    assert rep["result"]["threshold"] == pytest.approx(0.99)


# ---------------------------------------------------------------------------
# DeepEC: checkpoint mismatch guard, C-terminal window, gate/homology ablations
# ---------------------------------------------------------------------------


def test_deepec_declarative_gates_c_terminal_window_and_checkpoint_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    # 1. C-terminal remainder window option rescues trailing motif dropped by upstream stride
    w_drop = deepec.preprocess_windows(
        ["LONG"], ["D" * 18 + "AAAA"], min_seq_len=10, window_len=16, window_stride=4
    )
    w_keep = deepec.preprocess_windows(
        ["LONG"],
        ["D" * 18 + "AAAA"],
        min_seq_len=10,
        window_len=16,
        window_stride=4,
        include_c_terminal_window=True,
    )
    assert len(w_drop.window_sequences) == 2 and "AAAA" not in w_drop.window_sequences[-1]
    assert len(w_keep.window_sequences) == 3 and w_keep.window_sequences[-1].endswith("AAAA")
    assert w_keep.c_terminal_remainder_queries == 0

    # 2. Train tiny DeepEC cascade with novel variants (activation='gelu', hidden_layers=1, optimizer='adamw')
    in_dir = tmp_path / "ec_in"
    in_dir.mkdir()
    np.savez(
        in_dir / "train.npz",
        sequences=np.array(["AAAADDDDDDDDDDDD", "CCCCDDDDDDDDDDDD", "AAAADDDDDDDDDDDE", "GGGGDDDDDDDDDDDD"]),
        terms_3d=np.array(["EC:1.1.1", "EC:2.7.1"], dtype="U32"),
        terms_4d=np.array(["EC:1.1.1.1", "EC:2.7.1.1"], dtype="U32"),
        labels_4d=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    np.savez(
        in_dir / "inputs.npz",
        ids=np.array(["E1", "E2"]),
        sequences=np.array(["AAAADDDDDDDDDDDD", "CCCCDDDDDDDDDDDD"]),
        labels_4d=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    (in_dir / "hits.tsv").write_text(
        "E1\tsp|EC:1.1.1.1\t1e-20\t220.0\t16\t16\t16\t95.0\n"
        "E2\tsp|EC:2.7.1.1\t1e-20\t220.0\t16\t16\t16\t95.0\n",
        encoding="utf-8",
    )

    train_params = {
        "train": True,
        "min_seq_len": 10,
        "window_len": 16,
        "window_stride": 4,
        "include_c_terminal_window": True,
        "window_aggregation": "mean",
        "conv_filters": 2,
        "kernel_sizes": [4, 8],
        "hidden_dim": 4,
        "hidden_layers": 1,
        "activation": "gelu",
        "dropout": 0.1,
        "optimizer": "adamw",
        "weight_decay": 0.01,
        "patience": 2,
        "use_homology": False,
        "epochs": 2,
        "batch_size": 2,
        "seed": 3,
    }
    out_train = tmp_path / "ec_out"
    rec = execute(
        _write_recipe(tmp_path / "deepec_tr.yaml", "deepec", train_params),
        "run",
        in_dir,
        out_train,
        "ec",
        ROOT,
    )
    assert rec["execution_mode"] == "train_and_predict"
    assert rec["result"]["use_homology"] is False
    assert rec["result"]["homology_hits_supplied"] == 0
    assert rec["result"]["window_aggregation"] == "mean"

    # Copy trained cascade_weights.npz into in_dir; editing architecture with train=False must fail!
    (in_dir / "cascade_weights.npz").write_bytes((out_train / "ec" / "cascade_weights.npz").read_bytes())
    infer_params = {**train_params, "train": False}
    for mismatch in (
        {"conv_filters": 8},
        {"kernel_sizes": [4, 8, 12]},
        {"hidden_dim": 16},
        {"activation": "relu"},
    ):
        bad_p = _write_recipe(tmp_path / "deepec_mismatch.yaml", "deepec", {**infer_params, **mismatch})
        with pytest.raises(ValueError, match="does not match loaded DeepEC checkpoint"):
            execute(bad_p, "run", in_dir, tmp_path / "ec_bad", "ec", ROOT)

    # Gate ablation (require_enzyme_gate=False, require_ec3_gate=False) & evaluate_only replay
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    rep_p = _write_recipe(
        tmp_path / "deepec_rep.yaml",
        "deepec",
        {
            "evaluate_only": True,
            "require_enzyme_gate": False,
            "require_ec3_gate": False,
            "ec_threshold": 0.01,
        },
    )
    rep = execute(rep_p, "run", in_dir, out_train, "ec", ROOT)
    assert rep["execution_mode"] == "evaluate_only"
    assert rep["result"]["predicted_enzymes"] == 2

    # No-op combinations rejected at load time
    for noop in (
        {"use_homology": False, "homology_min_identity": 80.0},
        {"require_ec3_gate": False, "parent_match": "substring"},
        {"require_enzyme_gate": False, "enzyme_threshold": 0.8},
        {"hidden_layers": 0, "hidden_dim": 64},
        {"evaluate_only": True, "conv_filters": 32},
    ):
        with pytest.raises((ValidationError, ValueError)):
            load_method(_write_recipe(tmp_path / "noop_ec.yaml", "deepec", noop))


# ---------------------------------------------------------------------------
# No-op prevention, security, and novel parameters across the other 13 methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,bad_params,pattern",
    [
        ("blast2go", {"use_domains": False, "domain_score": 80.0}, "use_domains=False"),
        ("blast2go", {"ontology_file": "../escape.obo"}, "relative path"),
        ("wei2go", {"use_diamond": False, "use_hmmscan": False}, "At least one"),
        ("wei2go", {"use_hmmscan": False, "pfam_non_iea_multiplier": True}, "use_hmmscan=False"),
        ("genemania", {"weighting": "equal", "reg_scale": 2.5}, "reg_scale"),
        ("genemania", {"solver": "direct", "max_iters": 10}, "solver='direct'"),
        ("fastsinksource", {"use_negatives": False, "negative_mode": "explicit_only"}, "use_negatives=False"),
        ("fastsinksource", {"solver": "direct", "tol": 1e-3}, "solver='direct'"),
        ("mashup", {"svd_approx": True, "max_iter": 50}, "svd_approx=False"),
        ("mashup", {"svm_kernel": "linear", "svm_gamma_grid": [0.5]}, "svm_gamma_grid"),
        ("mashup", {"evaluate_only": True, "ndim": 32}, "evaluate_only=True"),
        ("deepnf", {"optimizer": "adam", "momentum": 0.5}, "optimizer='sgd'"),
        ("deepnf", {"optimizer": "adam", "nesterov": True}, "optimizer='sgd'"),
        ("deepnf", {"use_precomputed_embeddings": True, "epochs": 5}, "use_precomputed_embeddings=True"),
        ("golabeler", {"components": ["naive"], "blast_max_evalue": 1e-5}, "blast_knn"),
        ("golabeler", {"components": ["naive"], "kmer_size": 2}, "lr_3mer"),
        ("golabeler", {"components": ["naive"], "logistic_c": 5.0}, "lr_\\*"),
        ("netgo", {"components": ["naive"], "net_knn_only_training_neighbours": True}, "net_knn"),
        ("gopredsim", {"mode": "num", "distance_cutoff": 0.5}, "mode='num'"),
        ("gopredsim", {"mode": "dist", "distance_cutoff": 0.5, "k": 5}, "mode='dist'"),
        ("gopredsim", {"metric": "cosine", "euclidean_scale": 1.0}, "metric='euclidean'"),
        ("domainpfp", {"use_blast": False, "blast_hsp_aggregation": "max"}, "use_blast=False"),
        ("domainpfp", {"use_ppi": False, "ppi_weight": 2.0}, "use_ppi=False"),
        ("domainpfp", {"k_neighbors": 5, "k_neighbors_by_aspect": {"mf": 10}}, "overrides"),
        (
            "dpfunc",
            {"propagate_hierarchy": False, "hierarchy_relations": ["is_a"]},
            "propagate_hierarchy=False",
        ),
        ("hifinn", {"lr_scheduler": "none", "warmup_epochs": 5}, "lr_scheduler='none'"),
        ("interpro2go", {"mapping_mode": "official", "min_train_proteins": 5}, "mapping_mode='empirical'"),
        ("interpro2go", {"mapping_mode": "empirical", "obsolete_policy": "error"}, "mapping_mode='official'"),
        ("interpro2go", {"hits_file": "/etc/passwd"}, "relative path"),
    ],
)
def test_all_other_reference_methods_reject_noop_and_unsafe_configs(
    tmp_path: Path, method: str, bad_params: dict, pattern: str
) -> None:
    rec = _write_recipe(tmp_path / f"{method}_bad.yaml", method, bad_params)
    with pytest.raises((ValidationError, ValueError), match=pattern):
        load_method(rec)


def test_gopredsim_and_hifinn_and_dpfunc_effective_new_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. goPredSim: tie_policy ('include_ties' vs 'exact_k') and euclidean_scale change scores
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    gp_in = tmp_path / "gp_in"
    gp_in.mkdir()
    np.savez_compressed(
        gp_in / "mf_inputs.npz",
        train_ids=np.array(["T1", "T2"]),
        train_x=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        train_y=np.array([[1, 0], [0, 1]], dtype=np.uint8),
        test_ids=np.array(["Q1"]),
        test_x=np.array([[1.0, 1.0]], dtype=np.float32),  # equidistant d=1.0 to both T1 and T2
        terms=np.array(["GO:0000001", "GO:0000002"]),
    )
    out_ties = tmp_path / "gp_ties"
    out_exact = tmp_path / "gp_exact"
    execute(
        _write_recipe(tmp_path / "gp1.yaml", "gopredsim", {"k": 1, "tie_policy": "include_ties"}),
        "run",
        gp_in,
        out_ties,
        "mf",
        ROOT,
    )
    execute(
        _write_recipe(
            tmp_path / "gp2.yaml",
            "gopredsim",
            {"k": 1, "tie_policy": "exact_k", "euclidean_scale": 2.0},
        ),
        "run",
        gp_in,
        out_exact,
        "mf",
        ROOT,
    )
    s_ties = np.load(out_ties / "mf" / "predictions.npz")["scores"]
    s_exact = np.load(out_exact / "mf" / "predictions.npz")["scores"]
    # include_ties picks both T1 and T2; exact_k picks only T1 with weight 2 / (2 + 1) = 2/3
    assert s_ties[0, 1] > 0.0
    np.testing.assert_allclose(s_exact[0], [2.0 / 3.0, 0.0], atol=1e-6)

    # 2. HiFi-NN: pre-projected embeddings reject mismatched output_dim and projector overrides
    hf_in = tmp_path / "hf_in"
    hf_in.mkdir()
    np.savez(
        hf_in / "lookup.npz",
        ids=np.array(["L1", "L2"]),
        hifinn_embeddings=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        terms=np.array(["1.1.1.1", "2.7.7.6"]),
        labels=np.array([[1, 0], [0, 1]], dtype=np.uint8),
    )
    np.savez(
        hf_in / "queries.npz",
        ids=np.array(["Q1"]),
        hifinn_embeddings=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="output_dim=8 does not match vector dimension 4"):
        execute(
            _write_recipe(tmp_path / "hf_dim.yaml", "hifinn", {"output_dim": 8, "k": 1}),
            "run",
            hf_in,
            tmp_path / "hf_out1",
            "ec",
            ROOT,
        )
    with pytest.raises(ValueError, match="Pre-projected hifinn_embeddings are frozen"):
        execute(
            _write_recipe(tmp_path / "hf_proj.yaml", "hifinn", {"output_dim": 4, "hidden_dim": 32, "k": 1}),
            "run",
            hf_in,
            tmp_path / "hf_out2",
            "ec",
            ROOT,
        )

    # 3. DPFunc: contact_threshold rebuilds edges from ca_coords and rejects frozen-edge-only archives
    dp_in = tmp_path / "dp_in"
    dp_in.mkdir()
    np.savez(
        dp_in / "mf_test.npz",
        ids=np.array(["P1"]),
        node_ptr=np.array([0, 2], dtype=np.int64),
        residue_features=np.ones((2, 4), dtype=np.float32),
        edge_ptr=np.array([0, 0], dtype=np.int64),
        edge_src=np.array([], dtype=np.int64),
        edge_dst=np.array([], dtype=np.int64),
        domain_indptr=np.array([0, 1], dtype=np.int64),
        domain_indices=np.array([0], dtype=np.int64),
        inter_size=np.asarray(4, dtype=np.int64),
        terms=np.array(["GO:0003674", "GO:0003677"]),
    )
    with pytest.raises(ValueError, match="requires 'ca_coords'"):
        dpfunc.load_split_npz(dp_in / "mf_test.npz", override_contact_threshold=8.0)

    # With ca_coords at 6.0 A separation, contact_threshold=5.0 yields 0 edges while 8.0 yields 2 directed edges
    np.savez(
        dp_in / "mf_coords.npz",
        ids=np.array(["P1"]),
        node_ptr=np.array([0, 2], dtype=np.int64),
        residue_features=np.ones((2, 4), dtype=np.float32),
        ca_coords=np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=np.float32),
        contact_threshold=np.asarray(12.0, dtype=np.float32),
        domain_indptr=np.array([0, 1], dtype=np.int64),
        domain_indices=np.array([0], dtype=np.int64),
        inter_size=np.asarray(4, dtype=np.int64),
        terms=np.array(["GO:0003674", "GO:0003677"]),
    )
    ds_tight = dpfunc.load_split_npz(dp_in / "mf_coords.npz", override_contact_threshold=5.0)
    ds_wide = dpfunc.load_split_npz(dp_in / "mf_coords.npz", override_contact_threshold=8.0)
    assert int(ds_tight.edge_ptr[-1]) == 0
    assert int(ds_wide.edge_ptr[-1]) == 2


def test_network_and_ltr_methods_effective_variants_and_pretrained_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    # 1. GeneMANIA unknown_query_policy='zero' vs 'prior' + evaluate_only under PROTFUNC_NO_TRAIN
    gm_in = tmp_path / "gm_in"
    gm_in.mkdir()
    np.savez(
        gm_in / "mf.npz",
        nodes=np.array(["A", "B"]),
        row=np.array([0, 1]),
        col=np.array([1, 0]),
        weight=np.array([1.0, 1.0]),
        train_ids=np.array(["A", "B"]),
        test_ids=np.array(["UNSEEN"]),
        train_labels=np.array([[1], [1]], dtype=np.int8),
        test_labels=np.array([[1]], dtype=np.int8),
        terms=np.array(["GO:0003677"]),
    )
    r_prior = execute(
        _write_recipe(tmp_path / "gm_prior.yaml", "genemania", {"unknown_query_policy": "prior"}),
        "run",
        gm_in,
        tmp_path / "gm_out_prior",
        "mf",
        ROOT,
    )
    r_zero = execute(
        _write_recipe(tmp_path / "gm_zero.yaml", "genemania", {"unknown_query_policy": "zero"}),
        "run",
        gm_in,
        tmp_path / "gm_out_zero",
        "mf",
        ROOT,
    )
    s_prior = np.load(tmp_path / "gm_out_prior" / "mf" / "predictions.npz")["scores"]
    s_zero = np.load(tmp_path / "gm_out_zero" / "mf" / "predictions.npz")["scores"]
    assert float(s_prior[0, 0]) == pytest.approx(1.0)
    assert float(s_zero[0, 0]) == pytest.approx(0.0)
    assert r_prior["execution_mode"] == "fit_and_propagate"
    assert r_zero["execution_mode"] == "fit_and_propagate"

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    r_rep = execute(
        _write_recipe(tmp_path / "gm_rep.yaml", "genemania", {"evaluate_only": True}),
        "run",
        gm_in,
        tmp_path / "gm_out_zero",
        "mf",
        ROOT,
    )
    assert r_rep["execution_mode"] == "evaluate_only"

    # 2. GOLabeler novel LTR objective ('rank:ndcg') and pretrained_dir parameter mismatch guard
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    gl_in = tmp_path / "gl_in"
    gl_in.mkdir()
    golabeler.save_dataset_npz(
        gl_in / "mf_dataset.npz",
        train_ids=["T0", "T1", "T2", "T3"],
        train_labels=sp.csr_matrix([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32),
        ltr1_ids=["L0", "L1"],
        ltr1_labels=sp.csr_matrix([[1, 0], [0, 1]], dtype=np.float32),
        test_ids=["Q0"],
        terms=["GO:0000001", "GO:0000002"],
    )
    np.savez(
        gl_in / "mf_sequences.npz",
        ids=np.array(["T0", "T1", "T2", "T3", "L0", "L1", "Q0"]),
        sequences=np.array(["AAAA", "AAAC", "CCCC", "CCCA", "AAAA", "CCCC", "AAAA"]),
    )
    gl_cfg = {
        "components": ["naive", "lr_3mer"],
        "use_ltr2": False,
        "ltr_objective": "rank:ndcg",
        "ltr_n_estimators": 5,
        "ltr_max_depth": 2,
        "propagate_labels": False,
        "propagate_predictions": False,
    }
    gl_out = tmp_path / "gl_out"
    gl_res = execute(
        _write_recipe(tmp_path / "gl_tr.yaml", "golabeler", gl_cfg),
        "run",
        gl_in,
        gl_out,
        "mf",
        ROOT,
    )
    assert gl_res["result"]["ltr"]["objective"] == "rank:ndcg"

    # Modifying frozen training hyperparameter ltr_max_depth with pretrained_dir must fail
    with pytest.raises(ValueError, match="pretrained_dir cannot apply modified training parameter"):
        execute(
            _write_recipe(
                tmp_path / "gl_bad_pre.yaml",
                "golabeler",
                {**gl_cfg, "pretrained_dir": str(gl_out / "mf"), "ltr_max_depth": 6},
            ),
            "run",
            gl_in,
            tmp_path / "gl_infer_bad",
            "mf",
            ROOT,
        )
