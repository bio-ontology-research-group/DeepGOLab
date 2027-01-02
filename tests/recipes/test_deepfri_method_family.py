"""Declarative YAML tests for DeepFRI v1 and DeepFRI v2 method recipes."""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from deepgolab import fri1, fri2
from deepgolab.methods import DeepFRI2Recipe, GraphRecipe, execute, load_method, plan
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes/methods"
EXTERNAL_TRAINER = Path("/mnt/data2/leechuck/protfunc/work/next/deepFRI2-trainer")


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_committed_fri1_recipes_match_archived_hyperparameters():
    archived = json.loads((ROOT / "benchmarks/deepfri-checks.json").read_text())
    expected_controls = {
        "deepfri-pdb": ("pdb", "elu", False),
        "deepfri-pdb-relu": ("pdb", "relu", False),
        "deepfri-pdb-masked": ("pdb", "elu", True),
        "deepfri-pdb-relu-masked": ("pdb", "relu", True),
        "deepfri-merged": ("merged", "elu", False),
        "deepfri-merged-relu": ("merged", "relu", False),
    }
    for stem, (protocol, act, masked) in expected_controls.items():
        spec = load_method(RECIPES / f"{stem}.yaml")
        assert isinstance(spec, GraphRecipe)
        assert (spec.protocol, spec.graph_activation, spec.mask_padding) == (protocol, act, masked)
        for aspect in ("mf", "bp", "cc"):
            cfg = spec.aspect_config(aspect)
            ref = archived[aspect]
            assert cfg["gc_layer"] == ref["gc_layer"] == "MultiGraphConv"
            assert cfg["gc_dims"] == ref["gc_dims"] == [512, 512, 512]
            assert cfg["fc_dims"] == ref["fc_dims"]
            assert cfg["epochs"] == ref["epochs"] == 50
            assert cfg["batch_size"] == ref["batch_size"] == 64
            assert cfg["lr"] == pytest.approx(ref["lr"])
            assert cfg["dropout"] == pytest.approx(ref["dropout"])
            assert cfg["l2_reg"] == pytest.approx(ref["l2_reg"])
            assert cfg["cmap_type"] == ref["cmap_type"] == "ca"
            assert cfg["cmap_thresh"] == pytest.approx(ref["cmap_thresh"])


def test_committed_fri2_recipes_declare_all_stage_components():
    seq = load_method(RECIPES / "deepfri2-sequence.yaml")
    struct = load_method(RECIPES / "deepfri2-structure.yaml")
    fusion = load_method(RECIPES / "deepfri2-fusion.yaml")
    assert isinstance(seq, DeepFRI2Recipe)
    assert isinstance(struct, DeepFRI2Recipe)
    assert isinstance(fusion, DeepFRI2Recipe)

    assert seq.features.use_embeddings and not seq.features.use_distograms
    assert seq.model.pooling_method == "attn_light" and seq.model.hidden_dim == 512
    assert seq.training.loss == "MCLossDAG" and not seq.training.use_class_weights
    assert seq.learning_rate == pytest.approx(1e-4)

    assert struct.features.use_distograms and not struct.features.use_embeddings
    assert (struct.model.m_diag, struct.model.num_diag, struct.model.diag_stride) == (60, 30, 4)
    assert len(struct.model.diag_feats) == 11 and len(struct.model.anti_feats) == 12
    assert struct.training.loss == "WeightedFocalLoss" and struct.training.use_class_weights
    assert struct.learning_rate == pytest.approx(2e-4)

    assert fusion.features.use_embeddings and fusion.features.use_distograms
    assert fusion.model.gate_input == "hidden" and fusion.model.gate_init_bias == pytest.approx(-3.0)
    assert fusion.model.sequence_branch.model_dump() == seq.model.model_dump()
    assert fusion.model.structure_branch.model_dump() == struct.model.model_dump()


def test_legacy_fri1_yaml_and_archived_fallback(tmp_path):
    legacy_path = _write_yaml(
        tmp_path / "legacy-fri1.yaml",
        {
            "benchmark": "deepfri-gearnet",
            "method": "deepfri",
            "protocol": "pdb",
            "evaluation": "gearnet95",
            "graph_activation": "relu",
            "mask_padding": True,
        },
    )
    legacy = load_method(legacy_path)
    modern = load_method(RECIPES / "deepfri-pdb-relu-masked.yaml")
    assert legacy.model_dump() == modern.model_dump()

    # Fallback 1: archived DeepFRI*params.json without YAML spec override.
    archived_params = {
        "ontology": "bp",
        "goterms": ["GO:0008150", "GO:0009987"],
        "gonames": ["biological_process", "cellular process"],
        "gc_layer": "MultiGraphConv",
        "gc_dims": [512, 512, 512],
        "fc_dims": [2048],
        "lr": 0.0002,
        "dropout": 0.3,
        "l2_reg": 2e-5,
        "epochs": 50,
        "batch_size": 64,
        "cmap_type": "ca",
        "cmap_thresh": 10.0,
        "pad_len": None,
    }
    (tmp_path / "DeepFRI-BP_model_params.json").write_text(json.dumps(archived_params))
    resolved = fri1.resolve_training_config(tmp_path, "bp", None, graph_activation="relu")
    assert resolved["goterms"] == ["GO:0008150", "GO:0009987"]
    assert resolved["fc_dims"] == [2048] and resolved["graph_activation"] == "relu"

    # Fallback 2: annot.tsv vocabulary + declarative override when archived JSON is absent.
    clean_root = tmp_path / "no_archived_json"
    annot_dir = clean_root / "deepfri/preprocessing/data"
    annot_dir.mkdir(parents=True)
    lines = [
        "### GO-terms (molecular_function)",
        "GO:0003674\tGO:0003824",
        "### GO-names (molecular_function)",
        "molecular_function\tcatalytic activity",
        "### GO-terms (biological_process)",
        "GO:0008150",
        "### GO-names (biological_process)",
        "biological_process",
        "### GO-terms (cellular_component)",
        "GO:0005575",
        "### GO-names (cellular_component)",
        "cellular_component",
        "### PDB-chain\tGO-terms (mf)\tGO-terms (bp)\tGO-terms (cc)",
        "1ABC-A\tGO:0003674,GO:0003824\tGO:0008150\tGO:0005575",
        "1ABC-B\tGO:0003674\t\t",
        "1ABC-C\tGO:0003674\t\t",
    ]
    (annot_dir / "nrPDB-GO_2019.06.18_annot.tsv").write_text("\n".join(lines) + "\n")
    novel_yaml = _write_yaml(
        tmp_path / "novel-fri1.yaml",
        {
            "method": "deepfri",
            "protocol": "pdb",
            "features": {"cmap_type": "cb", "cmap_thresh": 8.0, "use_lm": False, "pad_len": 512},
            "model": {
                "gc_layer": "ChebConv",
                "cheb_k": 5,
                "gc_dims": [128, 256],
                "graph_activation": "gelu",
                "lm_dim": 256,
                "fc_dims": [128],
                "fc_activation": "elu",
                "dropout": 0.2,
                "l2_reg": 1e-4,
                "mask_padding": True,
            },
            "training": {
                "epochs": 15,
                "batch_size": 16,
                "learning_rate": 5e-4,
                "class_weights": "balanced_clipped",
                "patience": 3,
                "seed": 7,
            },
        },
    )
    novel = load_method(novel_yaml)
    cfg = fri1.resolve_training_config(clean_root, "mf", novel.aspect_config("mf"))
    assert cfg["goterms"] == ["GO:0003674", "GO:0003824"]
    assert (cfg["gc_layer"], cfg["cheb_k"], cfg["gc_dims"], cfg["fc_dims"]) == (
        "ChebConv",
        5,
        [128, 256],
        [128],
    )
    assert (cfg["cmap_type"], cfg["cmap_thresh"], cfg["use_lm"], cfg["pad_len"]) == ("cb", 8.0, False, 512)
    weights = fri1.compute_class_weights(clean_root, "mf", cfg["goterms"])
    # Counts are [3, 1], mean is 2.0 -> clipped weights [1.0, 2.0].
    assert weights[0][0] == pytest.approx(1.0)
    assert weights[1][0] == pytest.approx(2.0)


def test_fri1_plans_and_validates_declarative_parameters(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import score_fri_gearnet

    spec = load_method(
        _write_yaml(
            tmp_path / "variant.yaml",
            {
                "method": "deepfri",
                "protocol": "pdb",
                "features": {"cmap_type": "cb", "cmap_thresh": 8.5, "seq_source": "seqres"},
                "model": {
                    "gc_layer": "GAT",
                    "gat_heads": 2,
                    "gat_reduction": "ave",
                    "gc_dims": [128],
                    "graph_activation": "tanh",
                    "fc_dims": [],
                },
                "training": {"epochs": 12, "batch_size": 32, "learning_rate": 1e-3, "seed": 99},
                "inference": {"batch_size": 24, "align_terms": True, "max_batch_error_tol": 0.002},
                "evaluation": {
                    "protocol": "gearnet95",
                    "metrics": ["gearnet.fmax", "flat.fmax"],
                    "tolerance": 0.02,
                    "csv_export_threshold": 0.25,
                    "verify_torchdrug": False,
                },
            },
        )
    )
    prep_cmds = plan(spec, "prepare", tmp_path, tmp_path / "out", "mf", ROOT)
    assert prep_cmds[0][-4:] == ["--cmap-type", "cb", "--cmap-thresh", "8.5"]

    (train_cmd,) = plan(spec, "train", tmp_path, tmp_path / "out", "mf", ROOT)
    spec_idx = train_cmd.index("--spec")
    passed = json.loads(train_cmd[spec_idx + 1])
    assert passed["gc_layer"] == "GAT" and passed["gat_heads"] == 2 and passed["fc_dims"] == []
    assert passed["epochs"] == 12 and passed["seed"] == 99

    (pred_cmd,) = plan(spec, "predict", tmp_path, tmp_path / "out", "mf", ROOT)
    assert "--align" in pred_cmd and "--seqres" in pred_cmd
    assert pred_cmd[pred_cmd.index("--batch-size") + 1] == "24"
    assert pred_cmd[pred_cmd.index("--cmap-thresh") + 1] == "8.5"

    (score_cmd,) = plan(spec, "score", tmp_path, tmp_path / "out", "mf", ROOT)
    assert "--torchdrug" not in score_cmd
    assert score_cmd[score_cmd.index("--tolerance") + 1] == "0.02"
    assert score_cmd[score_cmd.index("--csv-threshold") + 1] == "0.25"

    # Verify score_fri_gearnet actually respects tolerance, csv_threshold and metrics.
    rng = np.random.default_rng(7)
    ids = [f"P{i:04d}" for i in range(3415)]
    terms = ["GO:0003674", "GO:0003824"]
    labels = rng.integers(0, 2, size=(3415, 2), dtype=bool)
    labels[:, 0] = True
    scores = rng.uniform(0.05, 0.95, size=(3415, 2)).astype(np.float32)
    np.savez(
        tmp_path / "mf.npz",
        ids=ids,
        terms=terms,
        labels=labels,
        scores=scores,
        max_batch_error=0.0015,
        training_source="released",
    )
    with pytest.raises(ValueError, match="unverified prediction batch"):
        score_fri_gearnet.score(tmp_path, "mf", max_batch_error=0.001)
    tight = score_fri_gearnet.score(
        tmp_path,
        "mf",
        tolerance=1e-6,
        csv_threshold=0.9,
        max_batch_error=0.002,
        metrics=("gearnet.fmax",),
    )
    wide = score_fri_gearnet.score(
        tmp_path,
        "mf",
        tolerance=1.0,
        csv_threshold=0.1,
        max_batch_error=0.002,
        metrics=("gearnet.fmax", "grouped_ties", "flat.fmax"),
    )
    assert tight["within_tolerance"] is False and wide["within_tolerance"] is True
    assert "fixed_grid_control" not in tight and "fixed_grid_control" in wide
    assert tight["csv_empty_rows"] > wide["csv_empty_rows"]


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"model": {"gc_layer": "GraphConv", "cheb_k": 5}}, "cheb_k"),
        ({"model": {"gc_layer": "SAGEConv", "gat_heads": 2}}, "gat_heads"),
        ({"model": {"fc_dims": [512, 512], "dropout": 0.5}}, "dropout"),
        ({"evaluation": {"metrics": ["grouped_ties"]}}, "gearnet.fmax"),
        ({"model": {"gc_layer": "eval('os')"}}, "Input should be"),
        ({"unknown_field": 1}, "Extra inputs are not permitted"),
    ],
)
def test_fri1_rejects_invalid_configurations(tmp_path, patch, match):
    raw = {"method": "deepfri", "protocol": "pdb", **patch}
    path = _write_yaml(tmp_path / "bad-fri1.yaml", raw)
    with pytest.raises((ValidationError, ValueError), match=match):
        load_method(path)


def test_fri1_released_guards_and_prepacked_shard_honesty(tmp_path):
    # Released replay allows inference/evaluation tuning on the frozen merged ReLU recipe.
    released_ok = yaml.safe_load((RECIPES / "deepfri-merged-relu.yaml").read_text())
    released_ok["features"]["seq_source"] = "seqres"
    released_ok["inference"]["batch_size"] = 20
    released_ok["evaluation"]["tolerance"] = 0.01
    spec_ok = load_method(_write_yaml(tmp_path / "released-ok.yaml", released_ok))
    (pred_cmd,) = plan(spec_ok, "predict", tmp_path, tmp_path / "out", "mf", ROOT, released=True)
    assert "--weights" not in pred_cmd and "--seqres" in pred_cmd

    # Released replay rejects architecture, contact-threshold, protocol or training edits.
    for edit_fn in (
        lambda d: d.__setitem__("protocol", "pdb"),
        lambda d: d["model"].__setitem__("gc_layer", "GraphConv"),
        lambda d: d["model"].__setitem__("graph_activation", "elu"),
        lambda d: d["features"].__setitem__("cmap_thresh", 8.0),
        lambda d: d["training"].__setitem__("epochs", 10),
    ):
        edited = yaml.safe_load((RECIPES / "deepfri-merged-relu.yaml").read_text())
        if edited["protocol"] == "pdb":
            edited["benchmark"] = "deepfri-gearnet"
        edit_fn(edited)
        if edited["protocol"] == "pdb":
            edited["benchmark"] = "deepfri-gearnet"
        bad_spec = load_method(_write_yaml(tmp_path / "released-bad.yaml", edited))
        with pytest.raises(ValueError, match="Released DeepFRI weights are frozen"):
            plan(bad_spec, "predict", tmp_path, tmp_path / "out", "mf", ROOT, released=True)

    # Pre-packed SWISS-MODEL shards without SWISS-MODEL-GO.tar.gz cannot claim cb <= 8.0 A.
    swiss = tmp_path / "swiss-packed"
    swiss.mkdir()
    (swiss / "stats.json").write_text(json.dumps({"SWISS-MODEL_GO_valid_00-of-01.tfrecords": {"count": 2}}))
    (swiss / "SWISS-MODEL_GO_valid_00-of-01.tfrecords").touch()
    custom_merged = yaml.safe_load((RECIPES / "deepfri-merged.yaml").read_text())
    custom_merged["features"]["cmap_thresh"] = 8.0
    spec_merged = load_method(_write_yaml(tmp_path / "custom-merged.yaml", custom_merged))
    with pytest.raises(ValueError, match="Pre-packed SWISS-MODEL"):
        plan(spec_merged, "prepare", tmp_path, tmp_path / "out", "mf", ROOT)


def test_fri2_legacy_saved_fit_compatibility_and_released_guards(tmp_path):
    legacy_saved = {
        "benchmark": "deepfri2",
        "method": "deepfri2",
        "stage": "sequence",
        "train_on": "train+eval",
        "selection": "last",
        "epochs": 20,
        "workers": 12,
        "seed": 42,
        "batch_size": 32,
        "learning_rate": 0.0001,
    }
    legacy_spec = load_method(_write_yaml(tmp_path / "legacy-fri2.yaml", legacy_saved))
    modern_spec = load_method(RECIPES / "deepfri2-sequence.yaml")
    assert fri2.canonical_fit_config(legacy_saved) == fri2.canonical_fit_config(modern_spec.model_dump())
    assert legacy_spec.model_dump() == modern_spec.model_dump()

    # Saved legacy predictions.npz + model.json validate under the declarative recipe,
    # even when runtime workers or evaluation tolerance are edited.
    (tmp_path / "model.json").write_text(
        json.dumps({"aspect": "MF", "recipe": legacy_saved, "sha256": "abc123"})
    )
    np.savez(
        tmp_path / "predictions.npz",
        aspect="MF",
        recipe=json.dumps(legacy_saved),
        weights_sha256="abc123",
    )
    tuned = modern_spec.model_dump()
    tuned["training"]["workers"] = 2
    tuned["inference"]["batch_size"] = 8
    tuned["evaluation"]["tolerance"] = 0.02
    fri2.check_predictions(tmp_path, "MF", tuned)

    # Fit-changing edits (architecture, loss, seed, features) must be rejected against saved legacy fits.
    changed_arch = modern_spec.model_dump()
    changed_arch["model"]["hidden_dim"] = 256
    with pytest.raises(ValueError, match="another recipe"):
        fri2.check_predictions(tmp_path, "MF", changed_arch)

    # Released replay allows inference/evaluation settings, rejects model/training/feature changes.
    rel_ok = yaml.safe_load((RECIPES / "deepfri2-sequence.yaml").read_text())
    rel_ok["inference"]["batch_size"] = 16
    rel_ok["inference"]["cafa_min_score"] = 0.05
    rel_ok["evaluation"]["exclude_roots"] = True
    rel_ok["evaluation"]["without_train_duplicates"] = False
    spec_rel_ok = load_method(_write_yaml(tmp_path / "fri2-rel-ok.yaml", rel_ok))
    (infer_cmd,) = plan(spec_rel_ok, "predict", tmp_path, tmp_path / "out", "mf", ROOT, released=True)
    assert infer_cmd[-4:] == ["--batch-size", "16", "--embed-model", "esm2_t33_650M_UR50D"]
    (score_cmd,) = plan(spec_rel_ok, "score", tmp_path, tmp_path / "out", "mf", ROOT, released=True)
    assert "--exclude-roots" in score_cmd and "--no-duplicate-control" in score_cmd

    rel_bad = yaml.safe_load((RECIPES / "deepfri2-sequence.yaml").read_text())
    rel_bad["model"]["pooling_method"] = "mean"
    spec_rel_bad = load_method(_write_yaml(tmp_path / "fri2-rel-bad.yaml", rel_bad))
    with pytest.raises(ValueError, match="Released DeepFRI2 sequence weights are frozen"):
        plan(spec_rel_bad, "predict", tmp_path, tmp_path / "out", "mf", ROOT, released=True)


@pytest.mark.parametrize(
    "raw,match",
    [
        (
            {
                "method": "deepfri2",
                "stage": "sequence",
                "training": {"train_on": "train+eval", "selection": "best"},
            },
            "train_on='train'",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "sequence",
                "training": {
                    "train_on": "train",
                    "selection": "best_min",
                    "epochs": 3,
                    "selection_min_epoch": 5,
                },
            },
            "selection_min_epoch",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "sequence",
                "model": {"pooling_method": "mean", "attn_hidden": 32},
            },
            "attn_hidden",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "structure",
                "features": {"use_embeddings": True, "use_distograms": True},
            },
            "use_embeddings=False",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "structure",
                "features": {"max_seq_len": 40},
                "model": {"m_diag": 60, "m_anti": 32},
            },
            "m_diag",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "structure",
                "model": {"anti_feats": ["max", "rho"]},
            },
            "sigma_x",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "structure",
                "model": {"topk_k": 1},
            },
            "topk_k >= 2",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "sequence",
                "training": {"loss": "MCLossDAG", "focal_gamma": 1.5},
            },
            "focal_gamma",
        ),
        (
            {
                "method": "deepfri2",
                "stage": "structure",
                "training": {"loss": "WeightedFocalLoss", "raw_violation_weight": 0.1},
            },
            "DAG loss",
        ),
    ],
)
def test_fri2_rejects_invalid_configurations(tmp_path, raw, match):
    path = _write_yaml(tmp_path / "bad-fri2.yaml", raw)
    with pytest.raises((ValidationError, ValueError), match=match):
        load_method(path)


def _build_synthetic_fri2_root(root: Path, *, emb_size: int = 16) -> Path:
    """Create a tiny synthetic FRIdata + target_matrix workspace linked to deepFRI2-trainer."""
    trainer_dest = root / "trainer"
    trainer_dest.mkdir(parents=True)
    shutil.copytree(EXTERNAL_TRAINER / "src", trainer_dest / "src")
    shutil.copytree(EXTERNAL_TRAINER / "configs", trainer_dest / "configs")

    terms = ["GO:0003674", "GO:0003824", "GO:0016740"]
    go_indices = {t: i for i, t in enumerate(terms)}
    # Direct edge: child GO:0003824 (1) -> parent GO:0003674 (0), child GO:0016740 (2) -> parent (1).
    adjacency = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    train_ids = ["P00001", "P00002", "P00003", "P00004"]
    eval_ids = ["P00005", "P00006"]
    test_ids = ["T00001", "T00002"]

    def _sparse_vec(vals: list[float]):
        t = torch.tensor(vals, dtype=torch.float32)
        return t.to_sparse()

    tv_vecs = {
        "P00001": _sparse_vec([1.0, 1.0, 0.0]),
        "P00002": _sparse_vec([1.0, 0.0, 0.0]),
        "P00003": _sparse_vec([1.0, 1.0, 1.0]),
        "P00004": _sparse_vec([1.0, 0.0, 0.0]),
        "P00005": _sparse_vec([1.0, 1.0, 0.0]),
        "P00006": _sparse_vec([1.0, 1.0, 1.0]),
    }
    test_vecs = {
        "T00001": _sparse_vec([1.0, 1.0, 0.0]),
        "T00002": _sparse_vec([1.0, 0.0, 0.0]),
    }
    class_weights = np.array([1.0, 1.5, 2.5], dtype=np.float32)

    dataset_name = "AFDB-subset--20250908_HQ_ESM2"
    tm_base = root / "data/source_data/training/target_matrix" / dataset_name / "20250722__MF__50"
    tm_dir = tm_base / "target_matrix"
    split_dir = tm_base / "mmseqs_output"
    tm_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)

    for fname, obj in (
        ("go_indices.pkl", {"MF": go_indices}),
        ("protein_vectors.pkl", {"MF": tv_vecs}),
        ("protein_vectors_test.pkl", {"MF": test_vecs}),
        ("weights.pkl", {"MF": class_weights}),
        ("adjacency.pkl", {"MF": adjacency}),
    ):
        with (tm_dir / fname).open("wb") as handle:
            pickle.dump(obj, handle)

    (split_dir / "train.tsv").write_text(
        "\n".join(f"AF-{p}-F1-model_v4_A\tGO:0003674" for p in train_ids) + "\n"
    )
    (split_dir / "eval.tsv").write_text(
        "\n".join(f"AF-{p}-F1-model_v4_A\tGO:0003674" for p in eval_ids) + "\n"
    )

    # Stage metadata checked by load_inputs.
    stage_dir = root / "stage/params/MF"
    stage_dir.mkdir(parents=True)
    (stage_dir / "terms.json").write_text(json.dumps(terms))
    (root / "stage/inputs.json").write_text(json.dumps({p: "ACDEFGHIKLMNPQRSTVWY" for p in test_ids}))

    # FRIdata HDF5 stores for trainval (_over) and testset (_test_AF3).
    fridata = root / "fridata"
    fridata.mkdir(parents=True)
    h5_rel = "store.h5"
    rng = np.random.default_rng(123)
    with h5py.File(fridata / h5_rel, "w") as h5:
        for pid in [*train_ids, *eval_ids]:
            key = f"AF-{pid}-F1-model_v4_A"
            # 14 tokens (<cls> + 12 residues + <eof>), 12x12 distogram.
            h5.create_dataset(key, data=rng.standard_normal((14, emb_size)).astype(np.float32))
        for pid in test_ids:
            key = f"{pid}_A"
            h5.create_dataset(key, data=rng.standard_normal((14, emb_size)).astype(np.float32))

    dist_rel = "disto.h5"
    with h5py.File(fridata / dist_rel, "w") as h5:
        for pid in [*train_ids, *eval_ids]:
            key = f"AF-{pid}-F1-model_v4_A"
            grp = h5.create_group(key)
            d = np.abs(rng.standard_normal((12, 12)).astype(np.float32)) * 8.0
            np.fill_diagonal(d, 0.0)
            grp.create_dataset("distogram", data=0.5 * (d + d.T))
        for pid in test_ids:
            key = f"{pid}_A"
            grp = h5.create_group(key)
            d = np.abs(rng.standard_normal((12, 12)).astype(np.float32)) * 8.0
            np.fill_diagonal(d, 0.0)
            grp.create_dataset("distogram", data=0.5 * (d + d.T))

    for suffix, ids, fmt in (
        ("_over", [*train_ids, *eval_ids], lambda p: f"AF-{p}-F1-model_v4_A"),
        ("_test_AF3", test_ids, lambda p: f"{p}_A"),
    ):
        ds_dir = fridata / "datasets" / (dataset_name + suffix)
        ds_dir.mkdir(parents=True)
        (ds_dir / "dataset.json").write_text(
            json.dumps({"embedding_size": emb_size, "config": {"data_path": str(fridata)}})
        )
        (ds_dir / "embeddings.idx").write_text(json.dumps({fmt(p): h5_rel for p in ids}))
        (ds_dir / "distograms.idx").write_text(json.dumps({fmt(p): dist_rel for p in ids}))

    return root


@pytest.mark.skipif(not EXTERNAL_TRAINER.is_dir(), reason="Pinned deepFRI2-trainer checkout unavailable")
def test_fri2_end_to_end_novel_variants_selection_and_fusion_on_synthetic_data(tmp_path, monkeypatch):
    work = _build_synthetic_fri2_root(tmp_path / "bench", emb_size=16)
    out_root = tmp_path / "runs"
    monkeypatch.setenv("PROTFUNC_FRI2_DEVICE", "cpu")
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    # 1. Novel sequence model with mean pooling, exclude_special_tokens=False,
    #    held-out eval split (train_on='train') and best_min selection, paused & resumed.
    seq_dict = {
        "method": "deepfri2",
        "stage": "sequence",
        "features": {"max_seq_len": 32, "sigma_dist": 8.0, "annotation_threshold": 50},
        "model": {
            "kind": "sequence",
            "hidden_dim": 24,
            "pooling_method": "mean",
            "exclude_special_tokens": False,
        },
        "training": {
            "train_on": "train",
            "epochs": 2,
            "batch_size": 2,
            "workers": 0,
            "learning_rate": 0.002,
            "seed": 11,
            "loss": "MCLossDAG",
            "raw_violation_weight": 0.05,
            "selection": "best_min",
            "selection_metric": "eval_fmax",
            "selection_min_epoch": 1,
        },
        "inference": {"batch_size": 1},
    }
    seq_yaml = _write_yaml(tmp_path / "seq-novel.yaml", seq_dict)
    seq_out = out_root / "deepfri2-sequence"

    monkeypatch.setenv("PROTFUNC_FRI2_STOP_EPOCH", "1")
    paused = execute(seq_yaml, "train", work, seq_out, "mf", ROOT, catalogue_root=out_root)
    assert not paused["completed"] and paused["paused_epoch"] == 1
    assert (seq_out / "mf/epoch.pt").is_file()

    monkeypatch.delenv("PROTFUNC_FRI2_STOP_EPOCH")
    finished = execute(seq_yaml, "train", work, seq_out, "mf", ROOT, catalogue_root=out_root)
    assert finished["completed"]
    seq_meta = json.loads((seq_out / "mf/model.json").read_text())
    assert seq_meta["selected_epoch"] in (1, 2)

    # CPU predict with inference.batch_size=1 writes matching predictions.npz.
    execute(seq_yaml, "predict", work, seq_out, "mf", ROOT, catalogue_root=out_root)
    with np.load(seq_out / "mf/predictions.npz") as preds:
        assert preds["ids"].tolist() == ["T00001", "T00002"]
        assert preds["scores"].shape == (2, 3)
        assert np.all((0.0 <= preds["scores"]) & (preds["scores"] <= 1.0))
    fri2.check_predictions(seq_out / "mf", "MF", load_method(seq_yaml).model_dump())

    # 2. Novel structure model (8x8 kernels, custom features, custom focal_gamma=1.5,
    #    reparam_zero_diag=False, use_coverage_weighting=True): run --check on CPU and save weights.
    struct_dict = {
        "method": "deepfri2",
        "stage": "structure",
        "features": {"max_seq_len": 32, "sigma_dist": 8.0, "annotation_threshold": 50},
        "model": {
            "kind": "structure",
            "hidden_dim": 20,
            "m_diag": 8,
            "m_anti": 8,
            "num_diag": 2,
            "num_anti": 2,
            "diag_stride": 2,
            "anti_stride": 2,
            "diag_feats": ["max", "mean", "len_rel"],
            "anti_feats": ["max", "mean", "count"],
            "reparam_zero_diag": False,
            "use_coverage_weighting": True,
            "bn1_clamp": 5.0,
        },
        "training": {
            "train_on": "train",
            "epochs": 1,
            "batch_size": 2,
            "workers": 0,
            "learning_rate": 0.001,
            "seed": 19,
            "loss": "WeightedFocalLoss",
            "use_class_weights": True,
            "focal_gamma": 1.5,
            "selection": "last",
        },
        "inference": {"batch_size": 2},
    }
    struct_yaml = _write_yaml(tmp_path / "struct-novel.yaml", struct_dict)
    struct_out = out_root / "deepfri2-structure"
    chk = execute(struct_yaml, "train", work, struct_out, "mf", ROOT, check=True, catalogue_root=out_root)
    assert chk["completed"]

    # Materialize matching synthetic structure weights on CPU to test CPU predict + fusion wiring.
    struct_spec = load_method(struct_yaml)
    parsed_struct = fri2.parse_fri2_recipe(struct_spec.model_dump())
    cfg_s, targets_s, _ = fri2.load_inputs(work, "MF", struct_spec.model_dump(), out_root)
    net_s = fri2.construct_model(cfg_s, parsed_struct, targets_s.num_labels, 16, "cpu", targets_s.go_terms)
    (struct_out / "mf").mkdir(parents=True, exist_ok=True)
    torch.save(net_s.state_dict(), struct_out / "mf/model.pth")
    sha_s = hashlib.sha256((struct_out / "mf/model.pth").read_bytes()).hexdigest()
    (struct_out / "mf/model.json").write_text(
        json.dumps(
            {
                "device": "cpu",
                "terms": targets_s.go_terms,
                "aspect": "MF",
                "recipe": struct_spec.model_dump(),
                "sha256": sha_s,
            }
        )
    )
    execute(struct_yaml, "predict", work, struct_out, "mf", ROOT, catalogue_root=out_root)
    fri2.check_predictions(struct_out / "mf", "MF", struct_spec.model_dump())

    # 3. Novel fusion model over the two custom branches (gate_input='pooled', gate_init_bias=-1.2).
    fusion_dict = {
        "method": "deepfri2",
        "stage": "fusion",
        "features": {"max_seq_len": 32, "sigma_dist": 8.0, "annotation_threshold": 50},
        "model": {
            "kind": "fusion",
            "gate_input": "pooled",
            "gate_init_bias": -1.2,
            "sequence_branch": seq_dict["model"],
            "structure_branch": struct_dict["model"],
        },
        "training": {
            "train_on": "train",
            "epochs": 1,
            "batch_size": 2,
            "workers": 0,
            "learning_rate": 0.001,
            "seed": 23,
            "loss": "BCE",
            "use_class_weights": False,
            "selection": "last",
        },
    }
    fusion_yaml = _write_yaml(tmp_path / "fusion-novel.yaml", fusion_dict)
    fusion_out = out_root / "deepfri2-fusion"
    fusion_chk = execute(
        fusion_yaml, "train", work, fusion_out, "mf", ROOT, check=True, catalogue_root=out_root
    )
    assert fusion_chk["completed"]

    # Mismatched branch declaration in fusion YAML is rejected honestly.
    bad_fusion = json.loads(json.dumps(fusion_dict))
    bad_fusion["model"]["sequence_branch"]["hidden_dim"] = 512
    bad_fusion_yaml = _write_yaml(tmp_path / "fusion-bad.yaml", bad_fusion)
    with pytest.raises(ValueError, match="Invalid sequence branch"):
        execute(bad_fusion_yaml, "train", work, fusion_out, "mf", ROOT, check=True, catalogue_root=out_root)


def test_fri1_checkpoint_and_prediction_guards_for_novel_variants(tmp_path):
    spec = load_method(
        _write_yaml(
            tmp_path / "novel-fri1.yaml",
            {
                "method": "deepfri",
                "protocol": "pdb",
                "features": {"cmap_type": "cb", "cmap_thresh": 8.5, "use_lm": False, "seq_source": "seqres"},
                "model": {
                    "gc_layer": "GAT",
                    "gat_heads": 2,
                    "gc_dims": [128],
                    "graph_activation": "tanh",
                    "fc_dims": [],
                    "mask_padding": True,
                },
                "training": {"epochs": 15, "batch_size": 32, "learning_rate": 5e-4, "patience": 3, "seed": 9},
            },
        )
    )
    params = dict(spec.aspect_config("mf"), split="PDB-GO", pilot=False, goterms=["GO:0003674"])
    (tmp_path / "params.json").write_text(json.dumps(params))
    fri1.check_training(tmp_path, spec, "mf")

    # Changing any model or training field in params.json is caught before prediction.
    (tmp_path / "params.json").write_text(json.dumps(dict(params, gc_layer="GraphConv")))
    with pytest.raises(ValueError, match="gc_layer"):
        fri1.check_training(tmp_path, spec, "mf")

    (tmp_path / "params.json").write_text(json.dumps(dict(params, lr=1e-4)))
    with pytest.raises(ValueError, match="lr"):
        fri1.check_training(tmp_path, spec, "mf")

    # Prediction archive checks validate novel architecture and contact/seqres metadata.
    weights = tmp_path / "best.h5"
    weights.write_bytes(b"gat-weights")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    base_npz = dict(
        training_source="PDB-GO",
        graph_activation="tanh",
        mask_padding=True,
        gc_layer="GAT",
        gc_dims=[128],
        fc_dims=[],
        cmap_type="cb",
        cmap_thresh=8.5,
        use_lm=False,
        seq_source="seqres",
        pilot=False,
        weights_sha256=sha,
    )
    np.savez(tmp_path / "mf.npz", **base_npz)
    assert fri1.check_prediction(tmp_path, "mf", "pdb", False, "tanh", True, spec=spec) == "PDB-GO"

    for key, wrong, match in (
        ("gc_layer", "SAGEConv", "graph layer"),
        ("cmap_thresh", 10.0, "contact map"),
        ("seq_source", "ca_atoms", "sequence source"),
        ("use_lm", True, "language-model"),
    ):
        np.savez(tmp_path / "mf.npz", **{**base_npz, key: wrong})
        with pytest.raises(ValueError, match=match):
            fri1.check_prediction(tmp_path, "mf", "pdb", False, "tanh", True, spec=spec)
