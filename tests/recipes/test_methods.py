"""Exercise the command shared by the model-specific training and scoring paths."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from deepgolab.cli import main
from deepgolab.methods import ReferenceRecipe, execute, load_method, plan
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes/methods"


@pytest.mark.parametrize("path", sorted(RECIPES.glob("*.yaml")))
def test_known_experiment(path, tmp_path):
    spec = load_method(path)
    if isinstance(spec, ReferenceRecipe):
        from importlib import import_module

        aspect = "ec" if spec.method in ("deepec", "hifinn") else "mf"
        assert callable(import_module(f"deepgolab.{spec.method}").run)
        assert plan(spec, "run", tmp_path, tmp_path, aspect, ROOT) == []
        for kwargs in ({"member": 1}, {"released": True}, {"pilot": True}, {"check": True}):
            with pytest.raises(ValueError):
                plan(spec, "run", tmp_path, tmp_path, aspect, ROOT, **kwargs)
        with pytest.raises(ValueError):
            plan(spec, "run", tmp_path, tmp_path, "mf" if aspect == "ec" else "ec", ROOT)
        with pytest.raises(ValueError):
            plan(spec, "score", tmp_path, tmp_path, aspect, ROOT)
        return
    if spec.method == "deepgose":
        plan(spec, "score", tmp_path, tmp_path, "mf", ROOT, released=True)
    if spec.method == "deepgozero":
        plan(spec, "score", tmp_path, tmp_path, "mf", ROOT, released=True)
        with pytest.raises(ValueError):
            plan(spec, "score", tmp_path, tmp_path, "mf", ROOT)
        return
    if spec.method == "protnote":
        if spec.mode == "fit":
            for step in ("prepare", "train", "predict", "score"):
                plan(spec, step, tmp_path, tmp_path, "go", ROOT)
            return
        plan(spec, "score", tmp_path, tmp_path, "go", ROOT, released=True)
        with pytest.raises(ValueError):
            plan(spec, "train", tmp_path, tmp_path, "go", ROOT)
        return
    if spec.method in ("clean", "pfresgo") and spec.training.enabled:
        aspect = "ec" if spec.method == "clean" else "mf"
        for step in ("prepare", "train", "predict", "score"):
            plan(spec, step, tmp_path, tmp_path / "out", aspect, ROOT)
        with pytest.raises(ValueError):
            plan(spec, "score", tmp_path, tmp_path / "out", aspect, ROOT, released=True)
        return
    if spec.method == "pfresgo":
        for stage in ["prepare", "predict", "score"]:
            plan(spec, stage, tmp_path, tmp_path / "out", "mf", ROOT, released=stage != "prepare")
        return
    if spec.method == "clean":
        for stage in ["prepare", "predict", "score"]:
            plan(spec, stage, tmp_path, tmp_path / "out", "ec", ROOT)
        return
    for stage in ["prepare", "train", "score"]:
        commands = plan(spec, stage, tmp_path, tmp_path / "out", "mf", ROOT)
        for command in commands:
            if command[0] != "diamond":
                assert Path(command[2]).is_file()
            assert all(isinstance(arg, str) for arg in command)


def test_methods_cli():
    result = CliRunner().invoke(main, ["method", "--help"])
    assert result.exit_code == 0
    assert "--aspect" in result.output


def test_strict_config_and_guard(tmp_path, monkeypatch):
    bad = tmp_path / "unknown.yaml"
    bad.write_text((RECIPES / "pugo.yaml").read_text() + "\ncommand: whoami\n")
    with pytest.raises(ValidationError):
        load_method(bad)
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="disabled"):
        execute(RECIPES / "pugo.yaml", "train", tmp_path, tmp_path, "mf", ROOT)
    assert not (tmp_path / "mf").exists()


def test_member_numbering(tmp_path):
    def commands(name, n):
        return plan(
            load_method(RECIPES / (name + ".yaml")), "train", tmp_path, tmp_path, "cc", ROOT, member=n
        )

    assert commands("pugo", 10)[0][-4:] == ["--seed", "9", "--end", "9"]
    assert [cmd[4] for cmd in commands("tale", None)] == ["1", "2", "3"]
    for name in ("tale", "deepgraphgo", "pugo"):
        with pytest.raises(ValueError):
            commands(name, 0)


def test_tale_filtered_release_rejected(tmp_path):
    spec = load_method(RECIPES / "tale-filtered.yaml")
    with pytest.raises(ValueError, match="original"):
        plan(spec, "score", tmp_path, tmp_path, "mf", ROOT, released=True)


def test_graph_activation_and_label_contract(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from fri1_architecture import inference_config

    layers = [{"class_name": k, "config": {"activation": "relu"}} for k in ["MultiGraphConv"] * 3 + ["Dense"]]
    raw = json.dumps({"config": {"layers": layers}})
    cfg = dict(
        ontology="mf",
        goterms=["x", "y"],
        gc_layer="MultiGraphConv",
        gc_dims=[512] * 3,
        fc_dims=[1024],
        cmap_type="ca",
        cmap_thresh=10,
        split="PDB-GO",
    )
    (tmp_path / "params.json").write_text(json.dumps(cfg))
    weights = tmp_path / "best.h5"
    assert inference_config(raw, cfg, None) == raw
    selected = json.loads(inference_config(raw, cfg, weights))
    assert [x["config"]["activation"] for x in selected["config"]["layers"]] == ["elu"] * 3 + ["relu"]
    (tmp_path / "architecture.json").write_text(raw)
    assert inference_config(raw, cfg, weights) == raw
    with pytest.raises(ValueError, match="goterms"):
        inference_config(raw, dict(cfg, goterms=["y", "x"]), weights)


def test_trainer_digest(tmp_path):
    from deepgolab.fri2 import trainer_digest

    (tmp_path / "configs").mkdir()
    cfg = tmp_path / "configs/sequence.yaml"
    cfg.write_text("seed: 42")
    original = trainer_digest(tmp_path)
    cfg.write_text("seed: 43")
    assert trainer_digest(tmp_path) != original


def test_merged_requires_both_complete_splits(tmp_path):
    from deepgolab.fri1 import shards

    for name, n in [("packed", 3), ("swiss-packed", 2)]:
        folder = tmp_path / name
        folder.mkdir()
        stats = {}
        for i in range(n):
            key = f"{name}_GO_valid_{i:02d}-of-{n:02d}.tfrecords"
            stats[key] = {"count": i + 2}
            (folder / key).touch()
        (folder / "stats.json").write_text(json.dumps(stats))
    assert shards(tmp_path, "valid")[1] == 9
    assert shards(tmp_path, "valid", True)[1] == 14
    (folder / key).unlink()
    with pytest.raises(ValueError):
        shards(tmp_path, "valid", True)
    with pytest.raises(ValueError):
        shards(tmp_path, "test")


def test_clean_release_only_and_integrity(tmp_path):
    from deepgolab.clean import verify

    spec = load_method(RECIPES / "clean.yaml")
    with pytest.raises(ValueError):
        plan(spec, "train", tmp_path, tmp_path, "ec", ROOT)
    (tmp_path / "new.csv").write_text("unexpected split")
    with pytest.raises(ValueError, match="Unexpected CLEAN"):
        verify(tmp_path, "new.csv")


@pytest.mark.parametrize(
    "method,path,aspect,matched",
    [
        ("deepfri", "reports/deepfri-pdb-retrained.json", "mf", 0),
        ("deepfri2", "benchmarks/deepfri2-sequence.json", "cc", 2),
        ("pugo", "reports/pugo-mf-ensemble.json", "mf", 1),
        ("clean", "reports/clean-split100.json", "ec", 1),
        ("tale", "reports/retrained-equation-606236.json", "cc", 3),
        ("tale", "benchmarks/tale-released.json", "cc", 6),
    ],
)
def test_target_counts(method, path, aspect, matched):
    from deepgolab.comparison import comparisons

    rows = comparisons(method, aspect, json.loads((ROOT / path).read_text()))
    assert sum(r["within_tolerance"] for r in rows) == matched


def test_undefined_metric_is_not_a_match():
    from deepgolab.comparison import comparisons

    row = comparisons("deepfri", "bp", {"bp": dict(published=0.399, fmax=None, grouped_ties=0.399)})[0]
    assert row["within_tolerance"] is None


def test_pfresgo_requires_release(tmp_path):
    from deepgolab.pfresgo import checked

    spec = load_method(RECIPES / "pfresgo.yaml")
    with pytest.raises(ValueError, match="released"):
        plan(spec, "train", tmp_path, tmp_path, "mf", ROOT)
    with pytest.raises(ValueError, match="released"):
        plan(spec, "score", tmp_path, tmp_path, "mf", ROOT)
    path = tmp_path / "label-embedding-128.npy"
    path.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Unexpected"):
        checked(path)


def test_published_evaluator_checks():
    results = ROOT / "reports"
    reports = json.loads((results / "pfresgo-released.json").read_text())
    assert set(reports) == {"mf", "bp", "cc"}
    assert sum(r["within_tolerance"] for r in reports.values()) == 1
    for result in reports.values():
        assert result["proteins"] == 3416
        assert result["original"] == pytest.approx(result["fmax"], abs=1e-7)
    graph = json.loads((results / "deepgraphgo-mf.json").read_text())
    assert graph["source"] == "retrained"
    assert graph["original"] == pytest.approx(graph["fmax"], abs=1e-7)
    assert [x["seed"] for x in graph["members"]] == [0, 1, 2]
    assert graph["mapped"] == 418 and graph["proteins"] == 426
    clean = json.loads((results / "clean-split100.json").read_text())
    assert clean["source"] == "released" and clean["original_calls_agree"]
    assert clean["weighted_f1"] == pytest.approx(clean["sklearn_weighted_f1"])


def test_deepfri_rejects_wrong_split_and_trial(tmp_path):
    import numpy as np
    from deepgolab.fri1 import check_prediction

    path = tmp_path / "mf.npz"
    np.savez(path, training_source="PDB-GO", pilot=False)
    assert check_prediction(tmp_path, "mf", "pdb", False) == "PDB-GO"
    with pytest.raises(ValueError, match="Expected"):
        check_prediction(tmp_path, "mf", "merged", False)
    with pytest.raises(ValueError, match="Expected"):
        check_prediction(tmp_path, "mf", "pdb", True)
    np.savez(path, training_source="PDB-GO", pilot=True)
    with pytest.raises(ValueError, match="pilot"):
        check_prediction(tmp_path, "mf", "pdb", False)
    np.savez(path, scores=[0])
    assert "unverified" in check_prediction(tmp_path, "mf", "pdb", False)


def test_cafa3_historical_recipe_preserves_comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from deepgolab.recipe import Recipe
    from deepgoplus_controls import controls

    recipe = Recipe.load(ROOT / "recipes/deepgoplus_cafa3_keras_adam.yaml")
    expected = Recipe.model_validate(dict(controls())["keras_adam"])
    assert recipe.model_dump(exclude={"description"}) == expected.model_dump(exclude={"description"})
    assert len(recipe.targets) == 18


def test_released_protnote_reference():
    from deepgolab.comparison import comparisons

    result = json.loads((ROOT / "reports/protnote-released.json").read_text())
    assert [r["seed"] for r in result["members"]] == [12, 22, 32, 42, 52]
    for metric in ("macro_map", "micro_map"):
        assert result[metric + "_max_difference"] < 1e-7
    assert all(r["within_tolerance"] for r in comparisons("protnote", "go", result))


@pytest.mark.parametrize("aspect,expected", [("mf", True), ("bp", False), ("cc", True)])
def test_retrained_graph_against_original(aspect, expected):
    from deepgolab.comparison import comparisons

    result = json.loads((ROOT / f"reports/deepgraphgo-{aspect}.json").read_text())
    assert result["original"] == pytest.approx(result["fmax"], abs=1e-7)
    assert comparisons("deepgraphgo", aspect, result)[0]["within_tolerance"] is expected


def test_fri2_cpu_opt_in(monkeypatch):
    from deepgolab.fri2 import training_device

    monkeypatch.delenv("PROTFUNC_FRI2_DEVICE", raising=False)
    assert training_device("sequence", False) == "cuda"
    monkeypatch.setenv("PROTFUNC_FRI2_DEVICE", "cpu")
    assert training_device("sequence", False) == "cpu"
    assert training_device("structure", True) == "cpu"
    with pytest.raises(ValueError, match="sequence"):
        training_device("structure", False)


def test_fri1_control_roundtrip(tmp_path):
    import numpy as np
    from deepgolab.fri1 import check_prediction

    spec = load_method(RECIPES / "deepfri-merged-relu.yaml")
    (cmd,) = plan(spec, "train", tmp_path, tmp_path, "mf", ROOT, pilot=True)
    assert cmd[-4:] == ["--merged", "--graph-activation", "relu", "--pilot"]
    with pytest.raises(ValueError):
        plan(spec, "train", tmp_path, tmp_path, "mf", ROOT, check=True)
    np.savez(
        tmp_path / "mf.npz", graph_activation="relu", training_source="PDB-GO+SWISS-MODEL-GO", pilot=False
    )
    assert check_prediction(tmp_path, "mf", "merged", False, "relu") == "PDB-GO+SWISS-MODEL-GO"
    with pytest.raises(ValueError, match="activation"):
        check_prediction(tmp_path, "mf", "merged", False)


def test_tale_weight_bound(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from tale_bound import GRID, upper_bound

    rng = np.random.default_rng(516)
    a = rng.random((8, 15), dtype=np.float32)
    b = rng.random((8, 15), dtype=np.float32)
    y = np.eye(8, 15, dtype=bool)
    b[1:4] = 0
    a[0] = 0.01
    bound = upper_bound(a, b, y, depth=8)
    assert 0 < bound < 1
    for w in np.linspace(0, 1, 101, dtype=np.float32):
        pred = (w * a + (1 - w) * b)[:, :, None] > GRID
        hits = (pred & y[:, :, None]).sum(axis=1)
        p = (hits / np.maximum(1, pred.sum(axis=1))).sum(axis=0) / np.maximum(1, pred.any(axis=1).sum(axis=0))
        r = hits.mean(axis=0)
        assert np.max(2 * p * r / np.maximum(1e-15, p + r)) <= bound + 1e-12


def test_journal_table_targets_match_training_recipes():
    import yaml
    from deepgolab.recipe import Recipe

    journal = yaml.safe_load((ROOT / "benchmarks/deepgozero-table8.yaml").read_text())
    for suffix, metric, index in [("", "table8_auc", 2), ("_zeroshot", "zero_auc", 0)]:
        r = Recipe.load(ROOT / f"recipes/deepgozero_swissprot{suffix}.yaml")
        targets = {(t.aspect, t.column): t.value for t in r.targets if t.metric == metric}
        assert len(targets) == 16
        assert targets == {(a, t): row[index] for a, rows in journal.items() for t, row in rows.items()}


def test_roc_replay():
    from deepgolab.deepgozero_table import curve_auc

    assert curve_auc({"fpr": [0, 0, 1], "tpr": [0, 0.5, 1]}) == 0.75
    for bad in ([0, 1, 0], [0, 2, 1], [0, 0.2], [0, float("nan"), 1]):
        with pytest.raises(ValueError):
            curve_auc({"fpr": bad, "tpr": [0, 0.5, 1]})


def test_tale_area_bound_covers_tied_scores(monkeypatch):
    import numpy as np
    from sklearn.metrics import auc, precision_recall_curve

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from tale_bound import area_bound

    rng = np.random.default_rng(217)
    a = rng.integers(0, 6, (10, 6)).astype("f") / 5
    b = rng.integers(0, 6, (10, 6)).astype("f") / 5
    a[0] = 0
    b[0] = 0.00002
    y = rng.random(a.shape) < 0.2
    bound = area_bound(a, b, y, depth=5)
    assert 0 < bound < 1
    for w in np.linspace(0, 1, 71):
        scores = np.float32(w) * a + np.float32(1 - w) * b
        p, r, _ = precision_recall_curve(y.ravel(), scores.ravel())
        assert auc(r, p) <= bound + 1e-12


def test_deepgozero_released_table_reproduces_journal_rounding():
    from deepgolab.comparison import comparisons

    data = json.loads((ROOT / "reports/deepgozero-journal.json").read_text())
    assert set(data) == {"mf", "bp", "cc"}
    rows = [r for a, d in data.items() for r in comparisons("deepgozero", a, d)]
    assert len(rows) == 64
    assert all(round(r["obtained"], 3) == r["reference"] for r in rows)
    for report in data.values():
        for scores in report["terms"].values():
            assert abs(scores["obtained"][2] - scores["trained_curve"]) < 1e-9


def test_deepfri_undefined_diagnostic_is_separate(tmp_path):
    from deepgolab.comparison import write_comparison

    spec = load_method(RECIPES / "deepfri-merged.yaml")
    report = json.loads((ROOT / "reports/deepfri-merged-mf.json").read_text())
    assert report["mf"]["initial_zero_denominators"] == 1
    assert report["mf"]["original_checked"]
    (row,) = write_comparison(tmp_path, spec, "mf", report, False)
    assert row["within_tolerance"] is None
    assert "diagnostic only" in (tmp_path / "comparison.md").read_text()


def test_tale_weight_intervals_rule_out_joint_match():
    result = json.loads((ROOT / "reports/tale-bounds.json").read_text())
    assert result["mf"]["all_thresholds"] < result["mf"]["published"] - 0.005
    bp = result["bp"]
    assert bp["weight_splits"] == [0.005, 0.25]
    assert bp["weight_half"]["tale.fmax"] == bp["released_grid"]
    for key in ["fmax_upper_bound_low", "fmax_upper_bound_high", "script_upper_bound"]:
        assert bp[key] < bp["published"] - 0.005
    assert bp["area_upper_bound_middle"] < bp["area_target"] - 0.005


def test_deepgose_import_selects_supervised_classes_and_final_relation():
    import torch
    from deepgolab.deepgose import fingerprint, load_network
    from deepgolab.nn.el import ELEmbeddingScorer
    from deepgolab.nn.encoders import MLPEncoder
    from deepgolab.types import TermSpace

    terms = TermSpace("go:test", ["GO:0000001", "GO:0000002"])
    net = MLPEncoder([3], hidden=3).eval()
    head = ELEmbeddingScorer(3, terms).eval()
    state = {k.replace(".norm.", ".layer_norm."): v for k, v in net.state_dict().items()}
    state.update(head.state_dict())
    digest = fingerprint(state, len(terms))
    for key in ("go_embed.weight", "go_rad.weight"):
        state[key] = torch.cat([state[key], torch.ones_like(state[key])])
    key = "rel_embed.weight"
    state[key] = torch.cat([torch.ones_like(state[key]), state[key]])
    assert fingerprint(state, len(terms)) == digest
    encoder, scorer = load_network(state, terms, dim=3)
    x = torch.eye(3)
    torch.testing.assert_close(scorer(encoder(x)), head(net(x)))
    state[key][-1] += 1
    assert fingerprint(state, len(terms)) != digest


def test_deepgose_propagates_each_member_before_averaging():
    import numpy as np
    from deepgolab.deepgose import propagate

    a = np.array([[0.8, 0.1, 0.001]])
    b = np.array([[0.2, 0.7, 0.003]])
    edges = [(0, [1])]
    result = (propagate(a, edges) + propagate(b, edges)) / 2
    np.testing.assert_allclose(result, [[0.5, 0.75, 0.002]])
    assert a[0, 1] == 0.1


def test_deepgose_rejects_member_substitution(tmp_path):
    spec = load_method(RECIPES / "deepgose.yaml")
    spec.members["bp"][0] = 1
    with pytest.raises(ValueError, match="original ensemble"):
        plan(spec, "score", tmp_path, tmp_path, "bp", ROOT, released=True)


def test_deepgose_distance_and_probability_tolerances():
    from deepgolab.comparison import comparisons

    reference = dict(fmax=0.5, smin=12.0, aupr=0.5, auc=0.5)
    scores = dict(fmax=0.506, smin=12.04, aupr=0.501, auc=0.49)
    rows = comparisons("deepgose", "mf", dict(published=reference, scores=scores))
    assert [r["within_tolerance"] for r in rows] == [False, True, True, False]


def test_deepgose_release_distinguishes_mislabeled_archive():
    from deepgolab.deepgose import MEMBERS, TEST_SIZE

    audit = json.loads((ROOT / "reports/deepgose-archive.json").read_text())
    weights = json.loads((ROOT / "benchmarks/deepgose-weights.json").read_text())
    assert len(audit["identical_bp_cc_files_sha256"]) == 3
    assert not set(audit["original_cc_inference_sha256"].values()).intersection(weights["cc"].values())
    for aspect, members in MEMBERS.items():
        row = audit["parity"][aspect]
        assert row["proteins"] == 32
        assert set(row["maximum_errors"]) == set(weights[aspect]) == set(map(str, members))
        assert max(row["maximum_errors"].values()) < 1e-6
        inputs = audit["interpro"][aspect]
        assert inputs["historical_nonempty"] == 0
        assert 0 < inputs["repaired_nonempty"] == inputs["library_nonempty"] <= TEST_SIZE[aspect]


def test_deepgose_journal_replay():
    import yaml
    from deepgolab.comparison import comparisons
    from deepgolab.deepgose import MEMBERS, TEST_SIZE

    targets = yaml.safe_load((ROOT / "benchmarks/deepgose-journal.yaml").read_text())
    results = json.loads((ROOT / "reports/deepgose-ensemble.json").read_text())
    assert set(targets) == set(results) == set(MEMBERS)
    for aspect, report in results.items():
        assert report["proteins"] == TEST_SIZE[aspect]
        assert report["members"] == MEMBERS[aspect]
        assert report["published"] == targets[aspect]
        rows = comparisons("deepgose", aspect, report)
        assert len(rows) == 4 and all(row["within_tolerance"] for row in rows)


@pytest.mark.parametrize("name", ["deepgo", "deepec"])
def test_bad_fit_request_rejected(tmp_path, name):
    import yaml

    bad = tmp_path / "recipe.yaml"
    aspect = "mf" if name == "deepgo" else "ec"
    for params in ({"train": "false"}, {"lern_rate": 1e-3}):
        bad.write_text(yaml.safe_dump({"method": name, "protocol": "reference", "params": params}))
        with pytest.raises(ValueError, match="boolean|Unknown configuration"):
            execute(bad, "run", tmp_path, tmp_path, aspect, ROOT)


def test_graph_evaluation_rejects_leakage(tmp_path):
    import numpy as np
    from deepgolab.genemania import load_inputs

    np.savez(
        tmp_path / "mf.npz",
        nodes=["a", "b"],
        row=[0],
        col=[1],
        weight=[1.0],
        train_ids=["a"],
        test_ids=["a"],
        train_labels=[[1]],
        test_labels=[[1]],
        terms=["GO:0003824"],
    )
    with pytest.raises(ValueError, match="overlap"):
        load_inputs(tmp_path, "mf")


def test_harmonic_bounds_and_disconnected_component():
    import numpy as np
    import scipy.sparse as sp
    from deepgolab.fastsinksource import fastsinksource_single_term

    chain = sp.diags([1.0, 1.0], [-1, 1], shape=(6, 6))
    graph = sp.block_diag((chain, chain), format="csr")
    options = dict(alpha=1, lambda_sink=0, pos_idx=[0], neg_idx=[5])
    exact = fastsinksource_single_term(graph, solver="direct", **options)
    np.testing.assert_allclose(exact.scores, [1, 0.8, 0.6, 0.4, 0.2, 0] + [0] * 6)
    approx = fastsinksource_single_term(graph, max_iters=3, **options)
    assert not approx.converged
    assert np.all(approx.scores <= exact.scores + 1e-12)
    assert np.all(exact.scores <= approx.upper_bounds + 1e-12)


def test_fri1_padding_policy(tmp_path, monkeypatch):
    import numpy as np
    from deepgolab.fri1 import check_prediction, check_training

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from fri1_architecture import inference_config

    spec = load_method(RECIPES / "deepfri-pdb-relu-masked.yaml")
    (cmd,) = plan(spec, "train", tmp_path, tmp_path, "mf", ROOT)
    assert cmd[-3:] == ["--graph-activation", "relu", "--mask-padding"]
    with pytest.raises(ValueError, match="Released"):
        plan(spec, "predict", tmp_path, tmp_path, "mf", ROOT, released=True)
    cfg = dict(
        split="PDB-GO",
        ontology="mf",
        graph_activation="relu",
        gc_layer="MultiGraphConv",
        goterms=["x"],
        gc_dims=[512] * 3,
        fc_dims=[1024],
        cmap_type="ca",
        cmap_thresh=10,
    )
    path = tmp_path / "params.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="padding"):
        check_training(tmp_path, spec, "mf")
    path.write_text(json.dumps(dict(cfg, mask_padding=True)))
    check_training(tmp_path, spec, "mf")
    layers = [dict(class_name=cfg["gc_layer"], config=dict(activation="relu"))] * 3
    graph = tmp_path / "architecture.json"
    graph.write_text(json.dumps(dict(config=dict(layers=layers))))
    with pytest.raises(ValueError, match="padding"):
        inference_config("", cfg, tmp_path / "best.h5")
    layers.append(dict(name="valid_residues", class_name="Multiply"))
    graph.write_text(json.dumps(dict(config=dict(layers=layers))))
    assert inference_config("", cfg, tmp_path / "best.h5") == graph.read_text()
    np.savez(
        tmp_path / "mf.npz", graph_activation="relu", mask_padding=True, training_source="PDB-GO", pilot=False
    )
    with pytest.raises(ValueError, match="padding"):
        check_prediction(tmp_path, "mf", "pdb", False, "relu")
    assert check_prediction(tmp_path, "mf", "pdb", False, "relu", True) == "PDB-GO"
    (tmp_path / "best.h5").write_bytes(b"replacement")
    np.savez(
        tmp_path / "mf.npz",
        graph_activation="relu",
        mask_padding=True,
        training_source="PDB-GO",
        pilot=False,
        weights_sha256="another-fit",
    )
    with pytest.raises(ValueError, match="selected DeepFRI weights"):
        check_prediction(tmp_path, "mf", "pdb", False, "relu", True)


def test_fri2_main_test_independent_of_cazy(tmp_path):
    from types import SimpleNamespace

    from deepgolab import fri2

    cfg = SimpleNamespace(use_distograms=True, datasets_dir=tmp_path, dataset_for=lambda name: name)
    assert not fri2.test_available(cfg)
    (tmp_path / "testset").mkdir()
    (tmp_path / "testset/distograms.idx").touch()
    assert fri2.test_available(cfg)
    assert not (tmp_path / "cazyset").exists()


def test_fri2_predict_and_score_guard(tmp_path):
    import numpy as np
    from deepgolab.fri2 import check_predictions, predict

    spec = load_method(RECIPES / "deepfri2-sequence.yaml")
    assert not plan(spec, "predict", tmp_path, tmp_path, "mf", ROOT)
    cfg = spec.model_dump()
    metadata = dict(recipe=cfg, aspect="MF", sha256="original")
    (tmp_path / "model.json").write_text(json.dumps(metadata))
    (tmp_path / "model.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        predict(tmp_path, tmp_path, "MF", cfg)
    np.savez(tmp_path / "predictions.npz", aspect="MF", recipe=json.dumps(cfg), weights_sha256="original")
    check_predictions(tmp_path, "MF", cfg)
    with pytest.raises(ValueError, match="recipe"):
        check_predictions(tmp_path, "MF", dict(cfg, seed=123))
    (tmp_path / "model.json").write_text(json.dumps(dict(metadata, sha256="changed")))
    with pytest.raises(ValueError, match="fit"):
        check_predictions(tmp_path, "MF", cfg)


@pytest.mark.parametrize("component", ["sequence", "structure"])
def test_fri2_fusion_uses_sibling_runs(tmp_path, component):
    from deepgolab.fri2 import component_dir

    root = tmp_path / "inputs"
    out = tmp_path / "results"
    assert component_dir(root, None, component, "MF") == root / "branches" / component / "mf"
    assert component_dir(root, out, component, "MF") == out / f"deepfri2-{component}" / "mf"


def test_deepfri_csv_export_is_diagnostic(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from score_fri_gearnet import csv_export_control, grouped_fmax

    scores = np.array([[0.099999, 0.04], [0.100001, 0.1]], dtype="f4")
    labels = np.array([[1, 0], [1, 0]], dtype=bool)
    exported = np.array([[0, 0], [0.1, 0.1]], dtype="f4")
    result = csv_export_control(scores, labels)
    assert result["csv_empty_rows"] == 1
    assert result["csv_grouped_fmax"] == grouped_fmax(exported, labels)
    assert scores[0, 0] > 0
