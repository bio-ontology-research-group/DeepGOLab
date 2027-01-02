"""Focused tests for declarative TALE/TALE+ and PU-GO method recipes, training wiring, and replay."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import yaml
from deepgolab.methods import PURecipe, TaleRecipe, execute, load_method, plan
from deepgolab.nn.losses import PULoss, PURanking
from deepgolab.nn.predictor import NeuralPredictor
from deepgolab.nn.tale import TALE
from deepgolab.types import TermSpace
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes"


def _load_script_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TOY_OBO = """\
format-version: 1.2
data-version: releases/2026-01-01

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0000001
name: parent_term
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0000002
name: child_term
namespace: molecular_function
is_a: GO:0000001
"""


# ---------------------------------------------------------------------------
# 1. Declarative YAML contracts & legacy compatibility
# ---------------------------------------------------------------------------


def test_committed_tale_and_pugo_method_yamls_declare_full_components():
    tale_ours = yaml.safe_load((RECIPES / "methods/tale.yaml").read_text())
    tale_filt = yaml.safe_load((RECIPES / "methods/tale-filtered.yaml").read_text())
    pugo_yaml = yaml.safe_load((RECIPES / "methods/pugo.yaml").read_text())

    # TALE method YAMLs declare full transformer, joint label embedding, training, and mixing settings
    for raw in (tale_ours, tale_filt):
        assert {
            "method",
            "protocol",
            "no_hit",
            "seed",
            "epochs",
            "learning_rate",
            "optimizer",
            "length",
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_heads",
            "filter_size",
            "joint_similarity_kernel_size",
            "joint_similarity_filter_size",
            "dropout",
            "label_embed",
            "aspects",
        }.issubset(raw)
        assert set(raw["aspects"]) == {"mf", "cc", "bp"}

    # PU-GO method YAML declares featurizer, MLP encoder, scorer, loss, baseline, schedule, and aspects
    assert {
        "method",
        "protocol",
        "members",
        "network",
        "aspects",
        "loss",
        "baseline",
        "epochs",
        "patience",
        "cycle_up_epochs",
        "optimizer",
        "scheduler",
        "selection_metric",
        "score_floor",
        "propagation_mode",
    }.issubset(pugo_yaml)
    assert pugo_yaml["network"]["featurizer"]["view"] == "embedding:esm2_t48_15B"
    assert pugo_yaml["network"]["encoder"]["name"] == "mlp"

    # Canonicalized resolved configs must match historical recipes/tale/*.yaml & recipes/pugo/similarity.yaml
    # so default commands remain identical and historical provenance hashes match!
    spec_ours = load_method(RECIPES / "methods/tale.yaml")
    spec_filt = load_method(RECIPES / "methods/tale-filtered.yaml")
    spec_pugo = load_method(RECIPES / "methods/pugo.yaml")
    assert isinstance(spec_ours, TaleRecipe)
    assert isinstance(spec_filt, TaleRecipe)
    assert isinstance(spec_pugo, PURecipe)

    assert spec_ours.resolved_config(ROOT) == yaml.safe_load((RECIPES / "tale/ours.yaml").read_text())
    assert spec_filt.resolved_config(ROOT) == yaml.safe_load((RECIPES / "tale/filtered.yaml").read_text())
    assert spec_pugo.resolved_config(ROOT) == yaml.safe_load((RECIPES / "pugo/similarity.yaml").read_text())


def test_legacy_minimal_method_yamls_still_load_and_plan(tmp_path):
    legacy_tale = tmp_path / "legacy_tale.yaml"
    legacy_tale.write_text("benchmark: tale-ours\nmethod: tale\nprotocol: ours\nno_hit: equation\n")
    spec_t = load_method(legacy_tale)
    assert spec_t.resolved_config(ROOT) == yaml.safe_load((RECIPES / "tale/ours.yaml").read_text())
    cmds_t = plan(spec_t, "train", tmp_path, tmp_path / "out", "mf", ROOT)
    assert len(cmds_t) == 3
    assert cmds_t[0][5:7] == ["--recipe", str(ROOT / "recipes/tale/ours.yaml")]

    legacy_pugo = tmp_path / "legacy_pugo.yaml"
    legacy_pugo.write_text("benchmark: pugo-similarity\nmethod: pugo\nprotocol: similarity\nmembers: 10\n")
    spec_p = load_method(legacy_pugo)
    assert spec_p.member_ids == list(range(1, 11))
    assert spec_p.resolved_config(ROOT) == yaml.safe_load((RECIPES / "pugo/similarity.yaml").read_text())
    cmds_p = plan(spec_p, "train", tmp_path, tmp_path / "out", "mf", ROOT)
    assert cmds_p[0][-4:] == ["--seed", "0", "--end", "9"]


# ---------------------------------------------------------------------------
# 2. Validation of unsupported / invalid settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"hidden_size": 65, "num_heads": 5}, "even integer"),
        ({"hidden_size": 64, "num_heads": 6}, "divisible by num_heads"),
        ({"label_embed": False, "hidden_size": 64, "length": 1002}, "divisible by 8"),
        ({"label_embed": False, "hidden_size": 60, "length": 1000}, "divisible by 8"),
        ({"bce_epsilon": 0.6}, "less than 0.5"),
        ({"optimizer": "rmsprop"}, "Input should be"),
        ({"unknown_dead_knob": 123}, "Extra inputs are not permitted"),
    ],
)
def test_tale_schema_rejects_invalid_settings(tmp_path, overrides, match):
    raw = yaml.safe_load((RECIPES / "methods/tale.yaml").read_text())
    raw.update(overrides)
    bad = tmp_path / "bad_tale.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises((ValidationError, ValueError), match=match):
        load_method(bad)


def test_tale_schema_rejects_mismatched_member_counts_or_conflicting_filter(tmp_path):
    raw = yaml.safe_load((RECIPES / "methods/tale.yaml").read_text())
    raw["aspects"]["mf"]["regular_lambda"] = [0.5, 1.0]
    bad = tmp_path / "bad_members.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="same number of ensemble members"):
        load_method(bad)

    raw2 = yaml.safe_load((RECIPES / "methods/tale-filtered.yaml").read_text())
    raw2["filter_training"] = "none"
    bad2 = tmp_path / "bad_filter.yaml"
    bad2.write_text(yaml.safe_dump(raw2))
    with pytest.raises(ValidationError, match="filter_training='none'"):
        load_method(bad2)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"members": [1, 2, 2]}, "distinct"),
        ({"loss": "bce", "baseline": "bce"}, "differ from primary loss"),
        ({"loss": "unknown_loss"}, "Input should be"),
        ({"propagation_mode": "invalid_mode"}, "Input should be"),
        ({"score_floor": 1.2}, "less than 1"),
        ({"extra_key": True}, "Extra inputs are not permitted"),
    ],
)
def test_pugo_schema_rejects_invalid_settings(tmp_path, overrides, match):
    raw = yaml.safe_load((RECIPES / "methods/pugo.yaml").read_text())
    raw.update(overrides)
    bad = tmp_path / "bad_pugo.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises((ValidationError, ValueError), match=match):
        load_method(bad)


def test_released_guards_reject_incompatible_architecture_changes(tmp_path):
    # TALE --released rejects modified hidden_size
    raw_tale = yaml.safe_load((RECIPES / "methods/tale.yaml").read_text())
    raw_tale["hidden_size"] = 32
    p_tale = tmp_path / "custom_tale.yaml"
    p_tale.write_text(yaml.safe_dump(raw_tale))
    spec_t = load_method(p_tale)
    with pytest.raises(ValueError, match="Released TALE requires"):
        plan(spec_t, "score", tmp_path, tmp_path / "out", "mf", ROOT, released=True)

    # PU-GO --released permits scoring original weights (or subset of members 1..10 & propagation_mode),
    # but rejects modified MLP hidden width or predict --released
    spec_p = load_method(RECIPES / "methods/pugo.yaml")
    cmds = plan(spec_p, "score", tmp_path, tmp_path / "out", "mf", ROOT, released=True)
    assert "--released" in cmds[0]
    with pytest.raises(ValueError, match="Unsupported released-weight"):
        plan(spec_p, "predict", tmp_path, tmp_path / "out", "mf", ROOT, released=True)

    raw_pu = yaml.safe_load((RECIPES / "methods/pugo.yaml").read_text())
    raw_pu["network"]["encoder"]["hidden"] = 512
    p_pu = tmp_path / "custom_pu.yaml"
    p_pu.write_text(yaml.safe_dump(raw_pu))
    with pytest.raises(ValueError, match="Released PU-GO requires"):
        plan(load_method(p_pu), "score", tmp_path, tmp_path / "out", "mf", ROOT, released=True)


# ---------------------------------------------------------------------------
# 3. TALE & TALE+ novel variants: SALT (label_embed=False), odd kernels, CPU training & scoring
# ---------------------------------------------------------------------------


def test_tale_model_supports_salt_ablation_odd_kernels_and_separate_dropouts():
    # Odd kernel size (k=5) with distinct attention/postprocess/relu dropouts
    cfg_odd = dict(
        hidden_size=16,
        length=24,
        num_heads=4,
        filter_size=12,
        dropout=0.1,
        attention_dropout=0.0,
        layer_postprocess_dropout=0.2,
        relu_dropout=0.05,
        num_hidden_layers=2,
        joint_similarity_filter_size=4,
        joint_similarity_kernel_size=5,
        label_embed=True,
    )
    m_odd = TALE(cfg_odd, [[0, 3], [0, 1], [0, 2]], [[0, 1], [0, 2]]).eval()
    x = torch.randint(1, 21, (2, 24))
    x[1, 16:] = 0
    out_odd = m_odd(x)
    assert out_odd.shape == (2, 3) and torch.isfinite(out_odd).all()

    # SALT sequence-only ablation (label_embed=False)
    cfg_salt = dict(cfg_odd, label_embed=False)
    m_salt = TALE(cfg_salt, [[0, 3], [0, 1], [0, 2]], [[0, 1], [0, 2]])
    assert m_salt.labels is None and m_salt.conv is None
    logits = m_salt(x)
    assert logits.shape == (2, 3)
    loss = m_salt.loss(logits, torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]), lam=5.0)
    loss.backward()
    assert torch.isfinite(loss)


def test_tale_end_to_end_custom_variant_training_and_scoring_on_synthetic_data(tmp_path, monkeypatch):
    """Verify nested YAML parameters (2 members, custom hidden_size, length, optimizer, network_weight,
    no_hit, center inference window) actually drive TALE training and TALE+ scoring via methods.execute."""
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    monkeypatch.setenv("PROTFUNC_TALE_DEVICE", "cpu")

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()

    # Build tiny synthetic TALE dataset: 6 train proteins, 2 test proteins, 3 GO terms (0 -> 1, 0 -> 2)
    ancestors = np.array([[0, 3], [0, 1], [0, 2]], dtype=np.int64)
    edges = np.array([[0, 1], [0, 2]], dtype=np.int64)
    # Sequences of lengths 10..20 (all tokens 1..20 except row 5 has token 22 'O' to test filter_training)
    rng = np.random.default_rng(7)
    train_seqs = [rng.integers(1, 21, size=12, dtype=np.uint8) for _ in range(5)] + [
        np.array([1, 2, 22, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.uint8)
    ]
    train_offsets = np.r_[0, np.cumsum([len(s) for s in train_seqs])]
    train_tokens = np.pad(np.concatenate(train_seqs), (0, 16))
    train_labels = np.array([[0, 1], [0, 1], [0, 2], [0, 2], [0, 1], [0, 2]], dtype=np.int32)

    test_seqs = [rng.integers(1, 21, size=20, dtype=np.uint8) for _ in range(2)]
    test_offsets = np.r_[0, np.cumsum([len(s) for s in test_seqs])]
    test_tokens = np.pad(np.concatenate(test_seqs), (0, 16))

    npz_path = data_dir / "mf.npz"
    np.savez(
        npz_path,
        ancestors=ancestors,
        edges=edges,
        train_tokens=train_tokens,
        train_offsets=train_offsets,
        labels=train_labels,
        test_tokens=test_tokens,
        test_offsets=test_offsets,
    )
    info = {
        "commit": "synthetic",
        "inputs": {},
        "counts": [6, 2, 3],
        "shared_accessions": 0,
        "shared_sequences": 0,
        "sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    (data_dir / "mf.json").write_text(json.dumps(info))
    np.savez(
        data_dir / "mf-truth.npz",
        ids=np.array(["T0", "T1"]),
        terms=np.array(["GO:0003674", "GO:0000001", "GO:0000002"]),
        labels=np.array([[0, 1], [0, 2]], dtype=np.int32),
    )
    # Test protein 0 hits train protein 0; test protein 1 has NO hit (to test equation vs script & network_weight)
    (data_dir / "mf-hits.tsv").write_text("0\t0\t50.0\n")

    recipe_dict = {
        "method": "tale",
        "protocol": "ours",
        "no_hit": "equation",
        "name": "tale_synthetic_variant",
        "seed": 101,
        "epochs": 2,
        "learning_rate": 0.005,
        "optimizer": "adamw",
        "weight_decay": 0.01,
        "length": 16,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_heads": 2,
        "filter_size": 16,
        "joint_similarity_kernel_size": 3,
        "joint_similarity_filter_size": 4,
        "dropout": 0.0,
        "filter_training": "standard_residues_max_length",
        "inference_window": "center",
        "diamond_threads": 2,
        "aspects": {
            "mf": {"batch_size": 2, "regular_lambda": [0.2, 2.0], "network_weight": 0.25},
            "cc": {"batch_size": 2, "regular_lambda": [0.2, 2.0], "network_weight": 0.5},
            "bp": {"batch_size": 2, "regular_lambda": [0.2, 2.0], "network_weight": 0.5},
        },
    }
    recipe_path = tmp_path / "tale_variant.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe_dict))

    spec = load_method(recipe_path)
    prep_cmds = plan(spec, "prepare", data_dir, out_dir, "mf", ROOT)
    assert "--no-verify-hparams" in prep_cmds[0]
    assert prep_cmds[1][-1] == "2"  # diamond_threads wired!

    # Train 2-member ensemble on CPU and verify generated custom config & checkpoints
    rec_train = execute(recipe_path, "train", data_dir, out_dir, "mf", ROOT)
    assert rec_train["completed"] is True
    assert (out_dir / ".tale-mf-config.yaml").is_file()
    assert (out_dir / "mf-1/test.npy").is_file()
    assert (out_dir / "mf-2/test.npy").is_file()
    assert not (out_dir / "mf-3").exists()

    # Score via execute() and check TALE+ mixing weight & comparison report
    rec_score = execute(recipe_path, "score", data_dir, out_dir, "mf", ROOT)
    assert rec_score["completed"] is True
    scores_eq = json.loads((out_dir / "mf/scores.json").read_text())["mf"]
    assert set(scores_eq) == {"DIAMONDScore", "TALE", "TALE+"}
    assert (out_dir / "mf/comparison.md").is_file()

    # Changing network_weight and no_hit in YAML changes TALE+ scores without retraining
    p1 = np.load(out_dir / "mf-1/test.npy")
    p2 = np.load(out_dir / "mf-2/test.npy")
    assert not np.allclose(p1, p2)  # distinct seeds & lambdas produced distinct members

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import score_tale

    # Verify equation vs script difference on no-hit protein T1
    captured_eq, captured_sc = [], []
    orig_resolve = score_tale.resolve
    monkeypatch.setattr(
        score_tale,
        "resolve",
        lambda kind, name: (
            lambda pred, truth: (captured_eq.append(pred.matrix.toarray().copy()), {"all": 0.5})[1]
        ),
    )
    score_tale.score(data_dir, out_dir, "mf", recipe=out_dir / ".tale-mf-config.yaml", equation=True)
    monkeypatch.setattr(
        score_tale,
        "resolve",
        lambda kind, name: (
            lambda pred, truth: (captured_sc.append(pred.matrix.toarray().copy()), {"all": 0.5})[1]
        ),
    )
    score_tale.score(data_dir, out_dir, "mf", recipe=out_dir / ".tale-mf-config.yaml", equation=False)
    monkeypatch.setattr(score_tale, "resolve", orig_resolve)

    avg_net = 0.5 * (p1 + p2)
    # Row 1 has no DIAMOND hit: equation scales by network_weight=0.25, script keeps full network prediction
    np.testing.assert_allclose(captured_eq[4][1], 0.25 * avg_net[1], atol=1e-6)
    np.testing.assert_allclose(captured_sc[4][1], avg_net[1], atol=1e-6)


# ---------------------------------------------------------------------------
# 4. PU-GO losses, novel training variants, and released-checkpoint replay
# ---------------------------------------------------------------------------


def test_pu_and_pu_ranking_losses_match_reference_equations():
    logits = torch.tensor([[1.2, -0.5, 0.3], [-0.4, 0.8, -1.1]], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    prior, margin_factor = 0.2, 0.1

    # 1. Global PU loss (PUModel.pu_loss)
    pu = PULoss(prior=prior, margin_factor=margin_factor)
    val_pu = pu(logits, targets)
    pos = targets == 1
    unl = ~pos
    p_above = -torch.nn.functional.logsigmoid(logits[pos]).mean()
    p_below = -torch.nn.functional.logsigmoid(-logits[pos]).mean()
    u_below = -torch.nn.functional.logsigmoid(-logits[unl]).mean()
    exp_pu = prior * p_above + torch.relu(u_below - prior * p_below + prior * margin_factor)
    torch.testing.assert_close(val_pu, exp_pu)
    val_pu.backward()
    assert torch.isfinite(logits.grad).all()

    # 2. Global PU ranking loss (PUModel.pu_ranking_loss)
    logits2 = logits.detach().clone().requires_grad_(True)
    pur = PURanking(prior=prior, margin_factor=margin_factor)
    val_pur = pur(logits2, targets)
    signed = torch.where(pos, logits2, -logits2)
    u_rank = -torch.nn.functional.logsigmoid(signed).sum() / unl.sum()
    exp_pur = prior * p_above.detach() + torch.relu(u_rank - prior * p_below.detach() + prior * margin_factor)
    torch.testing.assert_close(val_pur, exp_pur)
    val_pur.backward()
    assert torch.isfinite(logits2.grad).all()


def _write_synthetic_pugo_root(root: Path, cfg_dict: dict, *, with_released_archive: bool = False):
    """Create synthetic root/data and root/frozen for PU-GO without writing raw pickles to test inputs."""
    data_root = root / "data"
    frozen_root = root / "frozen"
    (data_root / "mf").mkdir(parents=True)
    (frozen_root / "mf").mkdir(parents=True)
    (data_root / "go-basic.obo").write_text(TOY_OBO)

    terms = np.array(["GO:0000001", "GO:0000002"], dtype=str)
    dim = cfg_dict["network"]["featurizer"]["shape"][0]
    rng = np.random.default_rng(42)

    hashes = {}
    arrays = {}
    ids_by_fold = {"train": ["P0", "P1", "P2", "P3"], "valid": ["V0", "V1"], "test": ["Q0", "Q1"]}
    for fold, ids in ids_by_fold.items():
        # Deterministic bytes representing fold files for SHA-256 verification
        raw_bytes = f"synthetic-{fold}-{len(ids)}".encode()
        (data_root / "mf" / f"{fold}_data.pkl").write_bytes(raw_bytes)
        hashes[fold + "_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        x = rng.normal(size=(len(ids), dim)).astype(np.float32)
        arrays[fold] = x
        np.save(frozen_root / "mf" / f"{fold}.npy", x)

    np.savez(
        frozen_root / "mf" / "data.npz",
        terms=terms,
        aspect="mf",
        config=json.dumps(cfg_dict),
        train=np.array(ids_by_fold["train"], dtype=str),
        valid=np.array(ids_by_fold["valid"], dtype=str),
        test=np.array(ids_by_fold["test"], dtype=str),
        train_r=np.array([0, 0, 1, 2], dtype=np.int32),
        train_c=np.array([0, 1, 0, 0], dtype=np.int32),
        valid_r=np.array([0, 0, 1], dtype=np.int32),
        valid_c=np.array([0, 1, 0], dtype=np.int32),
        **hashes,
    )

    if with_released_archive:
        # Build genuine PyTorch checkpoints matching upstream PUModel parameter naming (`dgpro.net.*`)
        space = TermSpace("go:2026-01-01", terms)
        net = NeuralPredictor(**cfg_dict["network"])._build_net(space).eval()
        tar_path = data_root / "mf" / "models.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for group in ("pu", "mlp"):
                for m_id in cfg_dict["members"]:
                    torch.manual_seed(1000 * (1 if group == "pu" else 2) + m_id)
                    for p in net.parameters():
                        torch.nn.init.normal_(p, mean=0.0, std=0.2)
                    upstream_state = {}
                    for k, v in net.state_dict().items():
                        if k.startswith("scorer.linear."):
                            uk = "dgpro." + k.replace("scorer.linear.", "net.2.")
                        else:
                            uk = "dgpro." + k.removeprefix("encoder.").replace(".norm.", ".layer_norm.")
                        upstream_state[uk] = v.clone()
                    buf = io.BytesIO()
                    torch.save(upstream_state, buf)
                    raw = buf.getvalue()
                    ti = tarfile.TarInfo(name=f"{group}_{m_id}.th")
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))

    return data_root, frozen_root, terms, arrays["test"], ids_by_fold["test"]


def test_pugo_custom_variant_training_and_scoring_on_cpu(tmp_path, monkeypatch):
    """Verify nested PU-GO YAML options (2 members [2, 5], custom MLP width/activation, pu_ranking loss,
    single-arm or focal baseline, val_loss selection, constant scheduler, mean_then_propagate) drive code."""
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    monkeypatch.setenv("PROTFUNC_PUGO_DEVICE", "cpu")

    custom_yaml = {
        "method": "pugo",
        "protocol": "similarity",
        "members": [2, 5],
        "network": {
            "featurizer": {"name": "view", "view": "embedding:synthetic", "shape": [16]},
            "encoder": {
                "name": "mlp",
                "hidden": 8,
                "residual": True,
                "norm": "layer",
                "dropout": 0.1,
                "activation": "gelu",
            },
            "scorer": "flat",
        },
        "aspects": {
            "mf": {
                "terms": 2,
                "batch_size": 2,
                "prior": 0.1,
                "margin_factor": 0.05,
                "max_lr": 0.01,
                "min_lr_factor": 0.1,
            },
            "cc": {
                "terms": 2,
                "batch_size": 2,
                "prior": 0.1,
                "margin_factor": 0.05,
                "max_lr": 0.01,
                "min_lr_factor": 0.1,
            },
            "bp": {
                "terms": 2,
                "batch_size": 2,
                "prior": 0.1,
                "margin_factor": 0.05,
                "max_lr": 0.01,
                "min_lr_factor": 0.1,
            },
        },
        "loss": "pu_ranking",
        "baseline": "focal",
        "epochs": 3,
        "patience": 2,
        "cycle_up_epochs": 1,
        "optimizer": "adamw",
        "weight_decay": 0.01,
        "scheduler": "constant",
        "selection_metric": "val_loss",
        "score_floor": 0.0,
        "propagation_mode": "mean_then_propagate",
    }
    recipe_path = tmp_path / "pugo_custom.yaml"
    recipe_path.write_text(yaml.safe_dump(custom_yaml))
    spec = load_method(recipe_path)
    cfg_dict = spec.resolved_config(ROOT)

    data_root, frozen_root, terms, test_x, test_ids = _write_synthetic_pugo_root(tmp_path, cfg_dict)

    # Check member selection validation: member 2 is valid (index 0), member 1 is rejected!
    with pytest.raises(ValueError, match="not in declared members"):
        plan(spec, "train", tmp_path, tmp_path / "runs", "mf", ROOT, member=1)
    cmd_m2 = plan(spec, "train", tmp_path, tmp_path / "runs", "mf", ROOT, member=2)[0]
    assert "--seed" in cmd_m2 and cmd_m2[cmd_m2.index("--seed") + 1] == "0"
    cmd_m5 = plan(spec, "train", tmp_path, tmp_path / "runs", "mf", ROOT, member=5)[0]
    assert "--seed" in cmd_m5 and cmd_m5[cmd_m5.index("--seed") + 1] == "1"

    # Train both members [2, 5] -> seeds 1 and 4 directly via pugo_train.run
    pugo_train = _load_script_module("pugo_train_test", "scripts/pugo_train.py")
    runs_dir = tmp_path / "runs"
    pugo_train.run(frozen_root / "mf", runs_dir, seed=0, end=1, recipe=recipe_path)

    # Directories pugo-mf-1 and pugo-mf-4 must exist with pu_ranking & focal outputs
    for s in (1, 4):
        d = runs_dir / f"pugo-mf-{s}"
        assert (d / "pu_ranking.json").is_file()
        assert (d / "focal.json").is_file()
        meta = json.loads((d / "pu_ranking.json").read_text())
        assert meta["seed"] == s
        # val_loss selection negates loss so scores are <= 0
        assert all(v <= 0 for v in meta["validation"])

    # Score ensemble using score_pugo_run.evaluate with mocked test_inputs (no pickle needed)
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import pugo as pugo_mod
    import score_pugo_run as score_pu_mod
    from deepgolab.ontology import Ontology
    from deepgolab.recipe import DEEPGO_RELATIONS
    from deepgolab.types import ProteinTermMatrix

    go = Ontology.load(data_root / "go-basic.obo", relations=DEEPGO_RELATIONS)
    space = TermSpace(go.release_id, terms)
    truth = ProteinTermMatrix(
        test_ids,
        space,
        sp.csr_matrix([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        kind="labels",
    )
    monkeypatch.setattr(
        score_pu_mod,
        "test_inputs",
        lambda root, aspect, recipe=None: (
            pugo_mod.load_pugo_cfg(recipe),
            go,
            space,
            torch.from_numpy(test_x),
            truth,
        ),
    )

    # Score via execute() to verify end-to-end subprocess command + custom comparison report generation
    monkeypatch.setattr(
        score_pu_mod,
        "test_inputs",
        lambda root, aspect, recipe=None: (
            pugo_mod.load_pugo_cfg(recipe),
            go,
            space,
            torch.from_numpy(test_x),
            truth,
        ),
    )
    report = score_pu_mod.evaluate(
        data_root, frozen_root, runs_dir, "mf", 0, ensemble=True, recipe=recipe_path
    )
    assert report["seeds"] == [1, 4]
    assert report["propagation_mode"] == "mean_then_propagate"
    assert report["pu_ranking"]["selected_mode"] == "mean_then_propagate"
    assert "focal" in report

    # Test methods.execute('score') comparison table generation for custom arms & propagation_mode
    def _fake_subproc_run(cmd, check=True, env=None, stdout=None, text=True):
        return SimpleNamespace(stdout=json.dumps(report), returncode=0)

    monkeypatch.setattr("deepgolab.methods.subprocess.run", _fake_subproc_run)
    exec_rec = execute(recipe_path, "score", tmp_path, runs_dir, "mf", ROOT)
    assert [r["metric"] for r in exec_rec["comparison"]] == [
        "pu_ranking Fmax (mean_then_propagate)",
        "focal Fmax (mean_then_propagate)",
    ]
    assert exec_rec["comparison"][0]["obtained"] == pytest.approx(
        report["pu_ranking"]["mean_then_propagate"]["fmax"]
    )
    assert "mean_then_propagate" in (runs_dir / "mf/comparison.md").read_text()


def test_pugo_released_checkpoint_replay_mode(tmp_path, monkeypatch):
    """Verify score --released replays archived models.tar.gz weights cleanly without training."""
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import pugo as pugo_mod
    import score_pugo_run as score_pu_mod
    from deepgolab.comparison import comparisons
    from deepgolab.ontology import Ontology
    from deepgolab.recipe import DEEPGO_RELATIONS
    from deepgolab.types import ProteinTermMatrix

    # Use original network structure in small synthetic dimension to test released replay pipeline
    cfg = {
        "benchmark": "pugo-similarity",
        "members": [1, 2],
        "network": {
            "featurizer": {"name": "view", "view": "embedding:esm2_t48_15B", "shape": [8]},
            "encoder": {"name": "mlp", "hidden": 8, "residual": True, "norm": "layer", "dropout": 0.5},
            "scorer": "flat",
        },
        "aspects": {
            a: {
                "terms": 2,
                "batch_size": 2,
                "prior": 0.01,
                "margin_factor": 0.1,
                "max_lr": 0.001,
                "min_lr_factor": 0.1,
            }
            for a in ("mf", "cc", "bp")
        },
        "loss": "pu_ranking_multi",
        "baseline": "bce",
        "epochs": 2,
        "patience": 2,
        "cycle_up_epochs": 1,
    }
    data_root, frozen_root, terms, test_x, test_ids = _write_synthetic_pugo_root(
        tmp_path, cfg, with_released_archive=True
    )
    go = Ontology.load(data_root / "go-basic.obo", relations=DEEPGO_RELATIONS)
    space = TermSpace(go.release_id, terms)
    truth = ProteinTermMatrix(
        test_ids,
        space,
        sp.csr_matrix([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        kind="labels",
    )
    monkeypatch.setattr(
        pugo_mod,
        "test_inputs",
        lambda root, aspect, recipe=None: (cfg, go, space, torch.from_numpy(test_x), truth),
    )
    monkeypatch.setattr(pugo_mod, "load_pugo_cfg", lambda recipe=None: cfg)

    out_dir = tmp_path / "released_out"
    report = score_pu_mod.evaluate(data_root, frozen_root, out_dir, "mf", 0, ensemble=True, released=True)
    assert report["source"] == "released"
    assert set(report["checkpoints"]) == {"pu_1.th", "pu_2.th", "mlp_1.th", "mlp_2.th"}
    assert "raw_mean" in report["pu_ranking_multi"]
    assert "raw_mean" in report["bce"]
    rows = comparisons("pugo", "mf", report)
    assert [r["metric"] for r in rows] == ["PU-GO Fmax", "BCE Fmax"]
