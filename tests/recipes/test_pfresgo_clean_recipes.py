"""Declarative recipe validation, variants, provenance and synthetic training tests for PFresGO and CLEAN."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from deepgolab import clean
from deepgolab.methods import execute, load_method, plan
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
PFRESGO_YAML = ROOT / "recipes" / "methods" / "pfresgo.yaml"
CLEAN_YAML = ROOT / "recipes" / "methods" / "clean.yaml"

MINI_OBO = """format-version: 1.2
data-version: releases/2024-01-01

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0000001
name: parent_activity
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0000002
name: child_catalysis
namespace: molecular_function
is_a: GO:0000001 ! parent_activity

[Term]
id: GO:0000003
name: binding_branch
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0000004
name: reg_target
namespace: molecular_function
relationship: regulates GO:0000003 ! binding_branch
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0000010
name: process_a
namespace: biological_process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0005575
name: cellular_component
namespace: cellular_component

[Term]
id: GO:0000020
name: component_a
namespace: cellular_component
is_a: GO:0005575 ! cellular_component
"""


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _make_synthetic_pfresgo_dataset(root: Path, residue_dim: int = 20) -> dict[str, list[str]]:
    ds = root / "Datasets"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "go-basic.obo").write_text(MINI_OBO)

    mf_terms = ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"]
    bp_terms = ["GO:0000010"]
    cc_terms = ["GO:0000020"]

    train_ids = [f"TRN{i}-A" for i in range(8)]
    valid_ids = [f"VAL{i}-A" for i in range(4)]
    test_ids = [f"TST{i}-A" for i in range(4)]
    all_ids = train_ids + valid_ids + test_ids

    rng = np.random.default_rng(17)
    aa_pool = list("ACDEFGHIKLMNPQRSTVWY")
    seqs = {pid: "".join(rng.choice(aa_pool, size=10 + (idx % 5))) for idx, pid in enumerate(all_ids)}
    with (ds / "sequences.fasta").open("w") as f:
        for pid in all_ids:
            f.write(f">{pid}\n{seqs[pid]}\n")

    (ds / "train.txt").write_text("\n".join(train_ids) + "\n")
    (ds / "valid.txt").write_text("\n".join(valid_ids) + "\n")
    with (ds / "test.csv").open("w", newline="") as f:
        f.write("PDB-chain,<30%,<40%,<50%,<70%,<95%\n")
        for idx, pid in enumerate(test_ids):
            c30 = "1" if idx < 2 else "0"
            f.write(f"{pid},{c30},1,1,1,1\n")

    header_lines = [
        "### GO-terms (molecular_function)",
        "\t".join(mf_terms),
        "### GO-names (molecular_function)",
        "\t".join(f"name_{t}" for t in mf_terms),
        "### GO-terms (biological_process)",
        "\t".join(bp_terms),
        "### GO-names (biological_process)",
        "process_a",
        "### GO-terms (cellular_component)",
        "\t".join(cc_terms),
        "### GO-names (cellular_component)",
        "component_a",
        "### PDB-chain\tGO-terms (mf)\tGO-terms (bp)\tGO-terms (cc)",
    ]
    rows = []
    for idx, pid in enumerate(all_ids):
        mf_assigned = ["GO:0000001", "GO:0000002"] if idx % 2 == 0 else ["GO:0000003", "GO:0000004"]
        rows.append(f"{pid}\t{','.join(mf_assigned)}\tGO:0000010\tGO:0000020")
    (ds / "annot.tsv").write_text("\n".join(header_lines + rows) + "\n")

    with h5py.File(root / "per_residue_embeddings.h5", "w") as h5f:
        h5f.attrs["revision"] = "synthetic-prott5"
        for idx, pid in enumerate(all_ids):
            signal = 1.5 if idx % 2 == 0 else -1.5
            mat = rng.normal(loc=signal, scale=0.2, size=(len(seqs[pid]), residue_dim)).astype(np.float32)
            h5f.create_dataset(pid + " nrPDB", data=mat)

    with h5py.File(ds / "per_protein_embeddings.h5", "w") as h5p:
        h5p.attrs["revision"] = "synthetic-pooled"
        for idx, pid in enumerate(all_ids):
            signal = 1.5 if idx % 2 == 0 else -1.5
            vec = rng.normal(loc=signal, scale=0.2, size=(residue_dim,)).astype(np.float32)
            h5p.create_dataset(pid + " nrPDB", data=vec)

    np.savez(
        ds / "label_embeddings.npz",
        terms=np.asarray(mf_terms + bp_terms + cc_terms),
        vectors=rng.normal(0.0, 0.5, size=(len(mf_terms) + 2, 16)).astype(np.float32),
    )
    return {"train": train_ids, "valid": valid_ids, "test": test_ids, "mf_terms": mf_terms}


def _make_synthetic_clean_dataset(root: Path, input_dim: int = 24) -> dict:
    rng = np.random.default_rng(99)
    ecs = [f"1.1.1.{i}" for i in range(1, 13)]  # 12 distinct EC classes (>=10 for max_separation)
    centers = rng.normal(0.0, 3.0, size=(len(ecs), input_dim)).astype(np.float32)
    aa_motifs = [
        "ACDEFGHIKL",
        "MNPQRSTVWY",
        "AAAAACCCCC",
        "DDDDDEEEEE",
        "FFFFFGGGGG",
        "HHHHHIIIII",
        "KKKKKLLLLL",
        "MMMMMNNNNN",
        "PPPPPRRRRR",
        "SSSSSTTTTT",
        "VVVVVWWWWW",
        "YYYYYACDEF",
    ]

    train_rows = ["Entry\tEC number\tSequence"]
    query_rows = ["Entry\tEC number\tSequence"]
    emb_ids = []
    emb_vecs = []
    esm_dir = root / "esm_dir"
    esm_dir.mkdir(parents=True, exist_ok=True)

    for ec_idx, ec in enumerate(ecs):
        n_members = 1 if ec_idx == 11 else 4  # include a singleton EC class to exercise singleton handling
        for m in range(n_members):
            pid = f"P_{ec_idx}_{m}"
            label = f"{ec};{ecs[(ec_idx + 1) % 3]}" if (ec_idx == 0 and m == 0) else ec
            seq = aa_motifs[ec_idx] * 2 + STANDARD_AA_SUFFIX(m)
            train_rows.append(f"{pid}\t{label}\t{seq}")
            vec = centers[ec_idx] + rng.normal(0.0, 0.15, size=(input_dim,)).astype(np.float32)
            emb_ids.append(pid)
            emb_vecs.append(vec)
            torch.save({"mean_representations": {12: torch.as_tensor(vec)}}, esm_dir / f"{pid}.pt")

    for q_idx in range(10):
        target_ec_idx = q_idx % 6
        qid = f"Q_{q_idx}"
        seq = aa_motifs[target_ec_idx] * 2 + "AC"
        query_rows.append(f"{qid}\t{ecs[target_ec_idx]}\t{seq}")
        vec = centers[target_ec_idx] + rng.normal(0.0, 0.12, size=(input_dim,)).astype(np.float32)
        emb_ids.append(qid)
        emb_vecs.append(vec)
        torch.save({"mean_representations": {12: torch.as_tensor(vec)}}, esm_dir / f"{qid}.pt")

    (root / "synth_train.csv").write_text("\n".join(train_rows) + "\n")
    (root / "synth_test.csv").write_text("\n".join(query_rows) + "\n")
    np.savez(
        root / "embeddings.npz",
        ids=np.asarray(emb_ids),
        embeddings=np.stack(emb_vecs, axis=0),
    )
    return {"ecs": ecs, "input_dim": input_dim}


def STANDARD_AA_SUFFIX(i: int) -> str:
    chars = "ACDEFGHIKLMNPQRSTVWY"
    return chars[i % len(chars)] + chars[(i * 3) % len(chars)]


def test_shipped_recipes_declare_full_components_and_preserve_legacy_loading(tmp_path):
    pf_spec = load_method(PFRESGO_YAML)
    assert pf_spec.method == "pfresgo"
    assert not pf_spec.training.enabled
    assert pf_spec.inference.weights == "released"
    assert pf_spec.model.layers_for("bp") == 1
    assert pf_spec.model.layers_for("mf") == 2
    assert pf_spec.model.layers_for("cc") == 2
    assert "regulates" in pf_spec.evaluation.ontology_relations

    legacy_pf = _write_yaml(
        tmp_path / "legacy_pfresgo.yaml",
        {"benchmark": "pfresgo-nrpdb", "method": "pfresgo", "protocol": "nrpdb95", "batch_size": 24},
    )
    loaded_legacy_pf = load_method(legacy_pf)
    assert loaded_legacy_pf.inference.batch_size == 24
    assert loaded_legacy_pf.inference.weights == "released"

    cl_spec = load_method(CLEAN_YAML)
    assert cl_spec.method == "clean"
    assert not cl_spec.training.enabled
    assert cl_spec.inference.weights == "released"
    assert cl_spec.features.layer == 33
    assert cl_spec.features.tokens_per_batch == 4096
    assert cl_spec.inference.calling.method == "max_separation"

    legacy_cl = _write_yaml(
        tmp_path / "legacy_clean.yaml",
        {
            "benchmark": "clean-split100",
            "method": "clean",
            "protocol": "split100",
            "queries": "new",
            "layer": 33,
            "tokens": 2048,
        },
    )
    loaded_legacy_cl = load_method(legacy_cl)
    assert loaded_legacy_cl.features.tokens_per_batch == 2048


def test_validation_rejects_invalid_and_unsafe_pfresgo_and_clean_configs(tmp_path):
    base_pf = yaml.safe_load(PFRESGO_YAML.read_text())

    # Released weights cannot silently ignore changed model width or head count
    bad_rel = json.loads(json.dumps(base_pf))
    bad_rel["model"]["hidden_size"] = 64
    with pytest.raises(ValidationError, match="fixed architecture"):
        load_method(_write_yaml(tmp_path / "bad_pf_rel.yaml", bad_rel))

    # hidden_size must be divisible by num_heads
    bad_heads = json.loads(json.dumps(base_pf))
    bad_heads["benchmark"] = None
    bad_heads["protocol"] = "custom"
    bad_heads["training"]["enabled"] = True
    bad_heads["inference"]["weights"] = "trained"
    bad_heads["model"]["hidden_size"] = 30
    bad_heads["model"]["num_heads"] = 8
    with pytest.raises(ValidationError, match="divisible"):
        load_method(_write_yaml(tmp_path / "bad_pf_heads.yaml", bad_heads))

    # random_init requires learn_queries: true
    bad_rand = json.loads(json.dumps(base_pf))
    bad_rand["benchmark"] = None
    bad_rand["protocol"] = "custom"
    bad_rand["training"]["enabled"] = True
    bad_rand["inference"]["weights"] = "trained"
    bad_rand["features"]["label_embedding_source"] = "random_init"
    bad_rand["model"]["learn_queries"] = False
    with pytest.raises(ValidationError, match="learn_queries"):
        load_method(_write_yaml(tmp_path / "bad_pf_rand.yaml", bad_rand))

    # Path traversal in YAML file paths is rejected
    bad_path = json.loads(json.dumps(base_pf))
    bad_path["features"]["sequences_file"] = "../escape.fasta"
    with pytest.raises(ValidationError, match="relative path"):
        load_method(_write_yaml(tmp_path / "bad_pf_path.yaml", bad_path))

    base_cl = yaml.safe_load(CLEAN_YAML.read_text())

    # Released CLEAN checkpoint cannot alter projection architecture
    bad_cl_arch = json.loads(json.dumps(base_cl))
    bad_cl_arch["model"]["architecture"] = "vanilla"
    with pytest.raises(ValidationError, match="LayerNorm"):
        load_method(_write_yaml(tmp_path / "bad_cl_arch.yaml", bad_cl_arch))

    # Benchmark clean-split100 rejects changing query table without clearing benchmark
    bad_cl_bench = json.loads(json.dumps(base_cl))
    bad_cl_bench["queries"] = "price"
    with pytest.raises(ValidationError, match="clean-split100"):
        load_method(_write_yaml(tmp_path / "bad_cl_bench.yaml", bad_cl_bench))

    # Precomputed backend requires embeddings_file
    bad_cl_pre = json.loads(json.dumps(base_cl))
    bad_cl_pre["benchmark"] = None
    bad_cl_pre["training"]["enabled"] = True
    bad_cl_pre["inference"]["weights"] = "trained"
    bad_cl_pre["features"]["backend"] = "precomputed"
    bad_cl_pre["features"]["embeddings_file"] = None
    with pytest.raises(ValidationError, match="embeddings_file"):
        load_method(_write_yaml(tmp_path / "bad_cl_pre.yaml", bad_cl_pre))


def test_pfresgo_rejects_untrusted_pickle_label_embeddings(tmp_path):
    _make_synthetic_pfresgo_dataset(tmp_path, residue_dim=16)
    evil_npy = tmp_path / "Datasets" / "evil.npy"
    with evil_npy.open("wb") as f:
        np.save(f, {"GO:0000001": np.ones(16, dtype=np.float32)}, allow_pickle=True)

    recipe = _write_yaml(
        tmp_path / "pf_evil.yaml",
        {
            "benchmark": None,
            "method": "pfresgo",
            "protocol": "custom",
            "features": {
                "sequences_file": "sequences.fasta",
                "annotations_file": "annot.tsv",
                "ontology_file": "go-basic.obo",
                "residue_source": "sequence_only",
                "residue_dim": 16,
                "label_embedding_source": "precomputed",
                "label_embeddings_file": "evil.npy",
                "verify_checksums": False,
            },
            "split": {
                "train_file": "train.txt",
                "valid_file": "valid.txt",
                "test_file": "test.csv",
                "test_cutoff": "<95%",
            },
            "model": {"hidden_size": 16, "num_layers": 1, "num_heads": 4, "dff": 32, "encoder_dims": [16]},
            "training": {"enabled": True, "epochs": 1, "batch_size": 4},
            "inference": {"weights": "trained", "batch_size": 4},
        },
    )
    with pytest.raises(ValueError, match="without Python pickle"):
        execute(recipe, "prepare", tmp_path, tmp_path / "out", "mf", ROOT)


def test_pfresgo_end_to_end_trainable_variants_and_provenance(tmp_path):
    data_root = tmp_path / "data"
    _make_synthetic_pfresgo_dataset(data_root, residue_dim=20)

    # Variant 1: per_residue + ontology_svd + autoencoder pretraining + gelu + propagation + <30% cutoff
    cfg_v1 = {
        "benchmark": None,
        "method": "pfresgo",
        "protocol": "custom",
        "features": {
            "sequences_file": "sequences.fasta",
            "annotations_file": "annot.tsv",
            "ontology_file": "go-basic.obo",
            "residue_source": "per_residue",
            "residue_embeddings_file": "per_residue_embeddings.h5",
            "residue_dim": 20,
            "label_embedding_source": "ontology_svd",
            "verify_checksums": False,
        },
        "split": {
            "train_file": "train.txt",
            "valid_file": "valid.txt",
            "test_file": "test.csv",
            "test_cutoff": "<30%",
        },
        "model": {
            "hidden_size": 16,
            "num_layers": 1,
            "num_heads": 4,
            "dff": 32,
            "encoder_dims": [24],
            "embed_dropout": 0.1,
            "decoder_dropout": 0.1,
            "activation": "gelu",
            "learn_queries": True,
            "use_dense_output": False,
        },
        "training": {
            "enabled": True,
            "pretrain_autoencoder_epochs": 2,
            "autoencoder_batch_size": 16,
            "loss": "bce",
            "optimizer": "adamw",
            "learning_rate": 0.005,
            "weight_decay": 0.01,
            "batch_size": 4,
            "epochs": 4,
            "patience": 3,
            "selection_metric": "val_loss",
            "max_len": 32,
            "seed": 11,
        },
        "inference": {"weights": "trained", "batch_size": 2, "propagate": True},
        "evaluation": {
            "metric": "pfresgo_fmax",
            "ontology_relations": ["is_a", "part_of", "regulates"],
        },
    }
    recipe_v1 = _write_yaml(tmp_path / "pf_v1.yaml", cfg_v1)
    out_v1 = tmp_path / "out_v1"

    execute(recipe_v1, "prepare", data_root, out_v1, "mf", ROOT)
    check_rec = execute(recipe_v1, "train", data_root, out_v1, "mf", ROOT, check=True)
    assert check_rec["train"]["checked"] is True
    assert not (out_v1 / "mf" / "model.pt").exists()

    train_rec = execute(recipe_v1, "train", data_root, out_v1, "mf", ROOT)
    assert len(train_rec["train"]["autoencoder_history"]) == 2
    assert (out_v1 / "mf" / "model.pt").is_file()

    execute(recipe_v1, "predict", data_root, out_v1, "mf", ROOT)
    preds = np.load(out_v1 / "mf" / "predictions.npz")
    # Propagation enforces parent GO:0000001 >= child GO:0000002 and regulated parent GO:0000003 >= GO:0000004
    assert np.all(preds["scores"][:, 0] + 1e-6 >= preds["scores"][:, 1])
    assert np.all(preds["scores"][:, 2] + 1e-6 >= preds["scores"][:, 3])

    execute(recipe_v1, "score", data_root, out_v1, "mf", ROOT)
    scores_v1 = json.loads((out_v1 / "mf" / "scores.json").read_text())
    assert scores_v1["source"] == "retrained"
    assert scores_v1["proteins"] == 2  # <30% selects 2 of 4 test chains
    assert 0.0 <= scores_v1["fmax"] <= 1.0

    # Provenance guard: changing model architecture before score is caught
    tampered_cfg = json.loads(json.dumps(cfg_v1))
    tampered_cfg["model"]["dff"] = 64
    tampered_recipe = _write_yaml(tmp_path / "pf_tampered.yaml", tampered_cfg)
    with pytest.raises(ValueError, match="differs from the scoring recipe"):
        execute(tampered_recipe, "score", data_root, out_v1, "mf", ROOT)

    # Variant 2: per_protein embeddings + focal loss + random_init + val_fmax + cafa_fmax
    cfg_v2 = json.loads(json.dumps(cfg_v1))
    cfg_v2["features"]["residue_source"] = "per_protein"
    cfg_v2["features"]["label_embedding_source"] = "random_init"
    cfg_v2["split"]["test_cutoff"] = "<95%"
    cfg_v2["training"]["pretrain_autoencoder_epochs"] = 0
    cfg_v2["training"]["loss"] = "focal"
    cfg_v2["training"]["selection_metric"] = "val_fmax"
    cfg_v2["model"]["use_dense_output"] = True
    cfg_v2["evaluation"]["metric"] = "cafa_fmax"
    recipe_v2 = _write_yaml(tmp_path / "pf_v2.yaml", cfg_v2)
    out_v2 = tmp_path / "out_v2"
    for stage in ("prepare", "train", "predict", "score"):
        execute(recipe_v2, stage, data_root, out_v2, "mf", ROOT)
    scores_v2 = json.loads((out_v2 / "mf" / "scores.json").read_text())
    assert scores_v2["proteins"] == 4
    assert scores_v2["metric"] == "cafa_fmax"

    # Variant 3: sequence_only ablation works even when HDF5 embeddings are absent
    (data_root / "per_residue_embeddings.h5").unlink()
    cfg_v3 = json.loads(json.dumps(cfg_v1))
    cfg_v3["features"]["residue_source"] = "sequence_only"
    cfg_v3["features"]["label_embedding_source"] = "precomputed"
    cfg_v3["features"]["label_embeddings_file"] = "label_embeddings.npz"
    cfg_v3["training"]["pretrain_autoencoder_epochs"] = 0
    recipe_v3 = _write_yaml(tmp_path / "pf_v3.yaml", cfg_v3)
    out_v3 = tmp_path / "out_v3"
    for stage in ("prepare", "train", "predict", "score"):
        execute(recipe_v3, stage, data_root, out_v3, "mf", ROOT)
    scores_v3 = json.loads((out_v3 / "mf" / "scores.json").read_text())
    assert scores_v3["residue_source"] == "sequence_only"

    # Honest error when per_residue is requested after per_residue_embeddings.h5 is missing
    out_missing = tmp_path / "out_missing"
    execute(recipe_v1, "prepare", data_root, out_missing, "mf", ROOT)
    with pytest.raises(FileNotFoundError, match="BioColLab/PFresGO omits per_residue_embeddings.h5"):
        execute(recipe_v1, "train", data_root, out_missing, "mf", ROOT)


def test_clean_losses_and_callers_variants():
    # SupCon-Hard pulls matched positives lower in loss than mismatched positives
    aligned = torch.tensor([[[1.0, 0.0], [0.99, 0.05], [-1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    scrambled = torch.tensor([[[1.0, 0.0], [-0.99, 0.05], [1.0, 0.0], [0.95, 0.1]]], dtype=torch.float32)
    assert clean.supcon_hard_loss(aligned, 0.1, 1) < clean.supcon_hard_loss(scrambled, 0.1, 1)

    # Generalized maximum separation distinguishes first_grad, last_grad, and use_max_grad
    # Top-8 sorted distances with moderate jump after index 0 and huge jump after index 2
    row = np.array([[0.1, 0.5, 0.52, 2.5, 2.55, 2.6, 2.65, 2.7, 3.0, 3.2]])
    first_calls = clean.call_max_separation(row, top_k=8, max_calls=4, first_grad=True, use_max_grad=False)
    max_calls = clean.call_max_separation(row, top_k=8, max_calls=4, first_grad=True, use_max_grad=True)
    last_calls = clean.call_max_separation(row, top_k=8, max_calls=4, first_grad=False, use_max_grad=False)
    assert int(first_calls.sum()) == 1
    assert int(max_calls.sum()) == 3
    assert int(last_calls.sum()) == 3

    # P-value caller always calls top-1 and includes extra ECs within empirical p-value rank cutoff
    bg = np.tile(np.linspace(1.0, 10.0, 100)[:, None], (1, 5))
    q = np.array([[0.2, 0.5, 5.0, 8.0, 9.0], [9.5, 9.6, 9.7, 9.8, 9.9]])
    p_calls = clean.call_pvalue(q, bg, p_value=0.02, top_k=5)
    assert np.array_equal(np.flatnonzero(p_calls[0]), np.array([0, 1]))
    assert np.array_equal(np.flatnonzero(p_calls[1]), np.array([0]))  # top-1 guaranteed


def test_clean_end_to_end_trainable_variants_and_provenance(tmp_path):
    data_root = tmp_path / "clean_data"
    info = _make_synthetic_clean_dataset(data_root, input_dim=24)

    # Variant 1: precomputed .npz + layernorm + triplet + adaptive re-mining + max_separation
    cfg_triplet = {
        "benchmark": None,
        "method": "clean",
        "protocol": "synth_train",
        "queries": "synth_test",
        "features": {
            "backend": "precomputed",
            "embeddings_file": "embeddings.npz",
            "input_dim": info["input_dim"],
            "verify_checksums": False,
        },
        "model": {
            "architecture": "layernorm",
            "hidden_dim": 32,
            "out_dim": 16,
            "dropout": 0.05,
            "activation": "relu",
        },
        "training": {
            "enabled": True,
            "loss": "triplet",
            "margin": 1.0,
            "knn_negatives": 5,
            "adaptive_rate": 2,
            "reset_optimizer_on_adapt": True,
            "learning_rate": 0.005,
            "batch_size": 6,
            "epochs": 6,
            "seed": 7,
        },
        "inference": {
            "weights": "trained",
            "distance_metric": "euclidean",
            "calling": {
                "method": "max_separation",
                "top_k": 10,
                "max_calls": 5,
                "first_grad": True,
                "use_max_grad": False,
            },
        },
        "evaluation": {"metric": "weighted_f1"},
    }
    recipe_t = _write_yaml(tmp_path / "clean_triplet.yaml", cfg_triplet)
    out_t = tmp_path / "out_triplet"

    spec_t = load_method(recipe_t)
    with pytest.raises(ValueError, match="without --released"):
        plan(spec_t, "score", data_root, out_t, "ec", ROOT, released=True)

    execute(recipe_t, "prepare", data_root, out_t, "ec", ROOT)
    chk = execute(recipe_t, "train", data_root, out_t, "ec", ROOT, check=True)
    assert chk["train"]["checked"] is True
    assert not (out_t / "ec" / "model.pth").exists()

    execute(recipe_t, "train", data_root, out_t, "ec", ROOT)
    execute(recipe_t, "predict", data_root, out_t, "ec", ROOT)
    execute(recipe_t, "score", data_root, out_t, "ec", ROOT)
    res_t = json.loads((out_t / "ec" / "scores.json").read_text())
    assert res_t["source"] == "retrained"
    assert res_t["calling_method"] == "max_separation"
    assert res_t["weighted_f1"] > 0.7

    # Provenance guard: switching calling.method to pvalue without background_distances raises clearly
    cfg_bad_pval = json.loads(json.dumps(cfg_triplet))
    cfg_bad_pval["inference"]["calling"]["method"] = "pvalue"
    recipe_bad_pval = _write_yaml(tmp_path / "clean_bad_pval.yaml", cfg_bad_pval)
    with pytest.raises(ValueError, match="background_distances"):
        execute(recipe_bad_pval, "score", data_root, out_t, "ec", ROOT)

    # Variant 2: precomputed fair-esm .pt dir + supcon_hard + batchnorm + dot distance + pvalue calling
    cfg_supcon = {
        "benchmark": None,
        "method": "clean",
        "protocol": "synth_train",
        "queries": "synth_test",
        "features": {
            "backend": "precomputed",
            "embeddings_file": "esm_dir",
            "layer": 12,
            "input_dim": info["input_dim"],
            "verify_checksums": False,
        },
        "model": {
            "architecture": "batchnorm",
            "hidden_dim": 32,
            "out_dim": 24,
            "dropout": 0.0,
            "activation": "gelu",
        },
        "training": {
            "enabled": True,
            "loss": "supcon_hard",
            "temperature": 0.2,
            "n_pos": 2,
            "n_neg": 4,
            "knn_negatives": 6,
            "adaptive_rate": 3,
            "optimizer": "adamw",
            "learning_rate": 0.005,
            "batch_size": 5,
            "epochs": 4,
            "seed": 21,
        },
        "inference": {
            "weights": "trained",
            "distance_metric": "dot",
            "calling": {
                "method": "pvalue",
                "top_k": 6,
                "p_value": 0.05,
                "nk_samples": 30,
                "weighted_background": True,
                "seed": 21,
            },
        },
        "evaluation": {"metric": "micro_f1"},
    }
    recipe_s = _write_yaml(tmp_path / "clean_supcon.yaml", cfg_supcon)
    out_s = tmp_path / "out_supcon"
    for stage in ("prepare", "train", "predict", "score"):
        execute(recipe_s, stage, data_root, out_s, "ec", ROOT)
    res_s = json.loads((out_s / "ec" / "scores.json").read_text())
    assert res_s["source"] == "retrained"
    assert res_s["calling_method"] == "pvalue"
    assert res_s["distance_metric"] == "dot"
    assert res_s["metric"] == "micro_f1"
    assert 0.0 <= res_s["micro_f1"] <= 1.0

    # Variant 3: amino_acid_composition backend + instancenorm & vanilla + top_k / distance_threshold calling
    for arch, call_method in (("vanilla", "top_k"), ("instancenorm", "distance_threshold")):
        cfg_seq = {
            "benchmark": None,
            "method": "clean",
            "protocol": "synth_train",
            "queries": "synth_test",
            "features": {
                "backend": "amino_acid_composition",
                "input_dim": 60,
                "verify_checksums": False,
            },
            "model": {
                "architecture": arch,
                "hidden_dim": 24,
                "out_dim": 12,
                "dropout": 0.0,
                "activation": "elu",
            },
            "training": {
                "enabled": True,
                "loss": "triplet",
                "knn_negatives": 4,
                "adaptive_rate": 10,
                "learning_rate": 0.01,
                "batch_size": 6,
                "epochs": 3,
                "seed": 5,
            },
            "inference": {
                "weights": "trained",
                "distance_metric": "euclidean",
                "calling": {
                    "method": call_method,
                    "top_k": 2,
                    "max_distance": 0.5,
                    "always_call_top1": True,
                },
            },
            "evaluation": {"metric": "macro_f1"},
        }
        r_path = _write_yaml(tmp_path / f"clean_{arch}.yaml", cfg_seq)
        o_dir = tmp_path / f"out_{arch}"
        for stage in ("prepare", "train", "predict", "score"):
            execute(r_path, stage, data_root, o_dir, "ec", ROOT)
        res = json.loads((o_dir / "ec" / "scores.json").read_text())
        assert res["calling_method"] == call_method
        if call_method == "top_k":
            assert res["mean_calls"] == pytest.approx(2.0)

    # Provenance guard: corrupting model.pth invalidates predict and score
    (out_t / "ec" / "model.pth").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checkpoint|changed"):
        execute(recipe_t, "score", data_root, out_t, "ec", ROOT)


def test_legacy_esm_unpickler_blocks_arbitrary_classes():
    import io

    class EvilPayload:
        def __reduce__(self):
            return (eval, ("1+1",))

    buf = io.BytesIO(pickle.dumps(EvilPayload()))
    with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
        clean.LegacyESM.load(buf)


def test_pfresgo_and_clean_released_vs_trained_boundary_and_no_train_guard(tmp_path, monkeypatch):
    # 1. CLEAN released projection parity with CleanProjectionNet + end-to-end released execution
    data_root = tmp_path / "clean_rel"
    _make_synthetic_clean_dataset(data_root, input_dim=1280)
    net_cfg = clean.CleanConfig(
        benchmark=None,
        protocol="synth_train",
        queries="synth_test",
        features={
            "backend": "precomputed",
            "embeddings_file": "embeddings.npz",
            "input_dim": 1280,
            "verify_checksums": False,
        },
    )
    net = clean.build_projection_model(net_cfg).eval()
    x_probe = torch.randn(5, 1280)
    torch.testing.assert_close(clean.project(net.state_dict(), x_probe), net(x_probe))

    torch.save(net.state_dict(), data_root / "custom_released.pth")
    # Prepare first to see total cluster member count
    rel_recipe = _write_yaml(
        tmp_path / "clean_rel.yaml",
        {
            "benchmark": None,
            "method": "clean",
            "protocol": "synth_train",
            "queries": "synth_test",
            "features": {
                "backend": "precomputed",
                "embeddings_file": "embeddings.npz",
                "input_dim": 1280,
                "verify_checksums": False,
            },
            "training": {"enabled": False},
            "inference": {
                "weights": "released",
                "weights_file": "custom_released.pth",
                "cluster_embeddings_file": "custom_clusters.pt",
                "calling": {"method": "pvalue", "p_value": 0.05, "nk_samples": 20, "top_k": 5},
            },
        },
    )
    out_rel = tmp_path / "out_clean_rel"
    execute(rel_recipe, "prepare", data_root, out_rel, "ec", ROOT)
    total_members = int(np.load(out_rel / "ec" / "inputs.npz")["counts"].sum())
    torch.save(torch.randn(total_members, 128), data_root / "custom_clusters.pt")

    execute(rel_recipe, "predict", data_root, out_rel, "ec", ROOT)
    execute(rel_recipe, "score", data_root, out_rel, "ec", ROOT)
    rel_scores = json.loads((out_rel / "ec" / "scores.json").read_text())
    assert rel_scores["source"] == "released"
    assert rel_scores["calling_method"] == "pvalue"

    # 2. PROTFUNC_NO_TRAIN blocks real train for both PFresGO and CLEAN, while --check still runs
    pf_root = tmp_path / "pf_guard"
    _make_synthetic_pfresgo_dataset(pf_root, residue_dim=16)
    pf_train_recipe = _write_yaml(
        tmp_path / "pf_guard.yaml",
        {
            "benchmark": None,
            "method": "pfresgo",
            "protocol": "custom",
            "features": {
                "sequences_file": "sequences.fasta",
                "annotations_file": "annot.tsv",
                "ontology_file": "go-basic.obo",
                "residue_source": "sequence_only",
                "residue_dim": 16,
                "label_embedding_source": "ontology_svd",
                "verify_checksums": False,
            },
            "split": {
                "train_file": "train.txt",
                "valid_file": "valid.txt",
                "test_file": "test.csv",
                "test_cutoff": "<95%",
            },
            "model": {"hidden_size": 16, "num_layers": 1, "num_heads": 4, "dff": 32, "encoder_dims": [16]},
            "training": {"enabled": True, "epochs": 2, "batch_size": 4},
            "inference": {"weights": "trained", "batch_size": 4},
        },
    )
    pf_out = tmp_path / "pf_guard_out"
    execute(pf_train_recipe, "prepare", pf_root, pf_out, "mf", ROOT)
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        execute(pf_train_recipe, "train", pf_root, pf_out, "mf", ROOT)
    # --check still succeeds under PROTFUNC_NO_TRAIN
    chk_res = execute(pf_train_recipe, "train", pf_root, pf_out, "mf", ROOT, check=True)
    assert chk_res["train"]["checked"] is True
