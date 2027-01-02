"""Run catalogue integrity, execution boundaries and resume checks."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from deepgolab import reproduce
from deepgolab.fri1 import selection
from deepgolab.methods import load_method, plan
from deepgolab.nn.resume import EpochState, checkpoints
from deepgolab.nn.trainer import TrainerConfig
from deepgolab.pugo_config import validate_config
from deepgolab.recipe import Recipe
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
RUNS = reproduce.load(ROOT)


def test_catalogue_covers_all_recipe_files():
    expected = {
        str(p.relative_to(ROOT))
        for p in (ROOT / "recipes").rglob("*.yaml")
        if p.relative_to(ROOT).parts[1] not in ("pugo", "tale", "local") and p.name != "scores.yaml"
    }
    assert {run.recipe for run in RUNS.values()} == expected
    assert len(expected) == 65
    with pytest.raises(ValidationError):
        reproduce.Run(recipe="x", kind="shell", stages=["run"])
    with pytest.raises(ValidationError):
        reproduce.Run(recipe="x", kind="method", stages=["score"], command="bad")


@pytest.mark.parametrize("name", RUNS)
def test_recipe_stages(name, tmp_path):
    run = RUNS[name]
    path = ROOT / run.recipe
    if run.kind == "experiment":
        recipe = Recipe.load(path)
        neural = {p.id for p in recipe.predictors if p.name.startswith("neural")}
        chosen = set(run.only) or {p.id for p in recipe.predictors}
        assert set(run.train) == neural & chosen
        assert chosen <= {p.id for p in recipe.predictors}
        assert run.stages == (["train", "score"] if run.train else ["run"])
        if run.dense_graph:
            for p in recipe.predictors:
                if p.id in run.train:
                    assert p.params["scorer"] == "flat" and p.params["loss"] == "bce"
        return
    if path.parent.name == "checks":
        from deepgolab.paper_profiles import profile

        assert profile(run.kind, path).kind == run.kind
        return
    spec = load_method(path)
    if run.kind == "method":
        for stage in run.stages:
            for aspect in run.aspects:
                plan(
                    spec,
                    stage,
                    tmp_path,
                    tmp_path / "out",
                    aspect,
                    ROOT,
                    released=run.released and stage in ("predict", "score"),
                )
    else:
        assert run.scope and run.inputs


def test_method_cli_and_failure_record(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    manifest = tmp_path / "input.yaml"
    manifest.write_text("transfer-validation: .")
    calls = []

    def fake(recipe, stage, root, dest, aspect, source, **options):
        calls.append((recipe.name, stage, root, aspect))
        raise RuntimeError("test failure")

    monkeypatch.setattr(reproduce, "execute", fake)
    with pytest.raises(RuntimeError, match="test failure"):
        reproduce.main(["wei2go", "--inputs", str(manifest), "--out", str(tmp_path)])
    assert calls == [("wei2go.yaml", "run", tmp_path, "mf")]
    record = json.loads((tmp_path / "wei2go/run-mf.json").read_text())
    assert not record["completed"] and record["source_sha256"]
    for flags in (["--stage", "train"], ["--aspect", "cc"], ["--trial", "0"]):
        with pytest.raises(SystemExit):
            reproduce.main(["wei2go", *flags])


def test_restore_epoch_state_and_reject_changed_signature(tmp_path):
    net = torch.nn.Linear(2, 2)
    original = net.weight.detach().clone()
    opt = torch.optim.Adam(net.parameters())

    def state():
        return EpochState(net, opt, None, None, TrainerConfig(), torch.device("cpu"))

    with checkpoints(tmp_path, "first"):
        state().save([{"epoch": 0}], 0.1, 0, net.state_dict(), 2)
        assert state().load() is None
    with torch.no_grad():
        net.weight.zero_()
    with checkpoints(tmp_path, "first"):
        history, best, epoch, weights, bad = state().load()
        assert (history, best, epoch, bad) == ([{"epoch": 0}], 0.1, 0, 2)
        assert torch.equal(net.weight, original)
        assert torch.equal(weights["weight"], original)
    with checkpoints(tmp_path, "second"), pytest.raises(ValueError, match="changed"):
        state().load()


def test_fri1_best_survives_restart(tmp_path):
    for epoch, loss in enumerate([1.0, 0.2, 0.9, 0.3]):
        best = selection(tmp_path, epoch, loss)
        (tmp_path / f"selection-{epoch}.json").write_text(json.dumps(best))
    assert best == {"loss": 0.2, "epoch": 1}
    assert selection(tmp_path, 2, 0.1) == {"loss": 0.1, "epoch": 2}
    with pytest.raises(ValueError):
        selection(tmp_path, 4, float("nan"))


def test_pugo_legacy_only_omits_benchmark():
    cfg = yaml.safe_load((ROOT / "recipes/pugo/similarity.yaml").read_text())
    saved = cfg.copy()
    del saved["benchmark"]
    assert validate_config(saved, cfg) == cfg
    for changes in ({"benchmark": "unrelated"}, {"epochs": 1}, {"unknown": True}):
        with pytest.raises(ValueError):
            validate_config({**saved, **changes}, cfg)


def test_single_archive_run_locks_are_distinct(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    manifest = tmp_path / "input.yaml"
    manifest.write_text("papers: .")
    calls = []
    monkeypatch.setattr(reproduce, "paper", lambda *args: calls.append(args[3]))
    reproduce.main(["deepec-paper", "--inputs", str(manifest), "--out", str(tmp_path)])
    assert calls == ["run"]
    assert json.loads((tmp_path / "deepec-paper/run.json").read_text())["completed"]


def test_partial_fri2_job_does_not_finish_training(tmp_path, monkeypatch):
    from deepgolab import fri2

    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)

    def paused(*args, **kwargs):
        assert kwargs["catalogue_root"] == tmp_path
        return {"paused_epoch": 7}

    monkeypatch.setattr(fri2, "run", paused)
    inputs = tmp_path / "inputs.yaml"
    inputs.write_text(f"deepfri2: {tmp_path}\n")
    name = "deepfri2-sequence"
    reproduce.main(
        [name, "--inputs", str(inputs), "--out", str(tmp_path), "--stage", "train", "--aspect", "mf"]
    )
    dest = tmp_path / name
    for p in (dest / "train-mf.json", next((dest / "mf").glob("train-*.json"))):
        record = json.loads(p.read_text())
        assert not record["completed"] and record["paused_epoch"] == 7
    assert not (dest / "predict-mf.json").exists()


def test_describe_and_variants(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    reproduce.main(["deepgose", "--describe"])
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert "train" in cfg["plan"]["stages"]
    assert cfg["configuration"]["network"]["scorer"]["axiom_syntax"] == "deepgo2"
    assert cfg["configuration"]["ensemble"]["keep"] == 6
    assert cfg["benchmark"]["name"] == "deepgo_se-ensemble"
    for name, entry in RUNS.items():
        resolved = reproduce.describe(ROOT, entry)
        assert resolved["configuration"] and resolved["recipe_sha256"], name
    path = tmp_path / "example.yaml"
    path.write_text("optimizer: adam")
    reproduce.bind_recipe(tmp_path, RUNS["deepgose"], path)
    path.write_text("# equivalent\noptimizer: adam")
    reproduce.bind_recipe(tmp_path, RUNS["deepgose"], path)
    path.write_text("optimizer: sgd")
    with pytest.raises(ValueError, match="Recipe changed"):
        reproduce.bind_recipe(tmp_path, RUNS["deepgose"], path)


def test_paper_check_reads_selected_recipe(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.chdir(ROOT)
    profile = ROOT / "recipes/checks/wei2go.yaml"
    record = {}

    class Example:
        stdout = ()
        returncode = 0

        def __init__(self, cmd, **kwargs):
            assert cmd[-2:] == ["--recipe", str(profile)]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(subprocess, "Popen", Example)
    reproduce.paper(RUNS["wei2go-paper"], profile, tmp_path, "run", [tmp_path], None, ROOT, None, record)
    assert record["commands"][0][-1] == str(profile)


def test_limited_checks_reject_ignored_settings():
    from deepgolab.paper_profiles import check_archive

    spec = load_method(ROOT / RUNS["dpfunc-paper"].recipe)
    assert "attention_scale" in check_archive(spec)
    spec.params["epochs"] += 1
    with pytest.raises(ValueError, match="epochs"):
        check_archive(spec)
    spec = load_method(ROOT / RUNS["deepgose-released"].recipe)
    spec.network.trainer["epochs"] -= 1
    with pytest.raises(ValueError, match="fresh fits"):
        plan(spec, "score", ROOT, ROOT, "mf", ROOT, released=True)


def test_override_reaches_dispatch_and_locks_output(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "recipes/methods").mkdir(parents=True)
    (root / "recipes/local").mkdir()
    (root / "reproductions").mkdir()
    run = RUNS["wei2go"]
    (root / "reproductions/catalog.yaml").write_text(
        yaml.safe_dump(dict(version=1, runs={"wei2go": run.model_dump()}))
    )
    (root / run.recipe).write_text((ROOT / run.recipe).read_text())
    variant = root / "recipes/local/wei2go.yaml"
    cfg = yaml.safe_load((ROOT / run.recipe).read_text())
    cfg["params"]["sim_threshold"] = 0.8
    variant.write_text(yaml.safe_dump(cfg))
    (root / "inputs.yaml").write_text("transfer-validation: .")
    seen = []

    def execute(path, *args, **options):
        seen.append(load_method(path).params["sim_threshold"])
        return {}

    monkeypatch.chdir(root)
    monkeypatch.setattr(reproduce, "execute", execute)
    flags = ["wei2go", "--inputs", "inputs.yaml", "--recipe", "recipes/local/wei2go.yaml"]
    reproduce.main(flags)
    assert seen == [0.8]
    with pytest.raises(ValueError, match="Recipe changed"):
        reproduce.main(flags[:3])
    assert seen == [0.8]


def test_replay_and_fit_descriptions_are_distinct():
    for name in ("deepgose", "pfresgo-fit", "clean-fit", "protnote-fit", "deepgo-swiss"):
        assert reproduce.describe(ROOT, RUNS[name])["purpose"] == "fresh training"
    for name in ("deepgose-released", "clean", "pfresgo"):
        assert reproduce.describe(ROOT, RUNS[name])["purpose"] == "inference with released weights"
    for name in ("clean-replay", "pfresgo-replay", "deepgozero-table8", "protnote"):
        assert reproduce.describe(ROOT, RUNS[name])["purpose"] == "saved predictions or scores"


def test_new_ensemble_dataset_is_a_real_published_build():
    from deepgolab.bench.builder import read_spec

    path = ROOT / RUNS["deepgose"].recipe
    spec = load_method(path)
    definition, _ = read_spec(path)
    assert definition["kind"] == "published"
    assert definition["dataset"] == {"name": spec.dataset.name, "params": {"diamond": False}}
    assert definition["split"]["fit_folds"] == [spec.dataset.train]
    assert spec.dataset.test not in definition["split"]["fit_folds"]
    assert definition["ontology"]["relations"] == spec.dataset.relations
