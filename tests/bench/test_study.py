import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from deepgolab.bench.builder import build, verify
from deepgolab.bench.crossval import run_study
from deepgolab.bench.scoring import ensemble
from deepgolab.bench.study import load_study
from deepgolab.cli import main
from deepgolab.recipe import Recipe
from deepgolab.types import ProteinTermMatrix, TermSpace

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "examples/experiments"


@pytest.fixture(autouse=True)
def isolated_registration(monkeypatch):
    # Tests execute third-party plugins in-process. Keep them out of unrelated
    # core tests and make each example behave like a new CLI process.
    from deepgolab import plugins, registry

    registry._load_builtin()
    monkeypatch.setattr(registry, "_REG", {kind: dict(entries) for kind, entries in registry._REG.items()})
    monkeypatch.setattr(plugins, "_LOADED", dict(plugins._LOADED))


def demo(tmp_path, filename="demo.yaml"):
    shutil.copytree(EX, tmp_path / "inputs")
    path = tmp_path / "inputs" / filename
    return path, yaml.safe_load(path.read_text())


def write(path, data):
    path.write_text(yaml.safe_dump(data))


def load(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("n", [5, 10])
def test_rotation_temporal_coverage(tmp_path, n):
    path, data = demo(tmp_path)
    data["training"]["split"]["folds"] = n
    write(path, data)
    bench = tmp_path / "bench"
    build(path, bench)
    out = tmp_path / "out"
    r = run_study(path, out, benchmark_dir=bench)
    assert len(r["folds"]) == n
    rows = []
    for i, report in enumerate(r["folds"], 1):
        where = out / f"fold-{i}"
        m = load(where / "members.json")
        assert report["selection"]["train"] == 20 - 20 // n
        assert set(m["fit"]).isdisjoint(m["held_out"])
        rows += m["held_out"]
        scores = ProteinTermMatrix.load(where / "independent.npz")
        assert set(scores.proteins) == {"P0", "P4", "P20"}
        assert ("rare" in scores.terms.terms) == ("P1" in m["fit"])
        assert not any((p, t) in {("P0", "alpha"), ("P4", "beta")} for p, t, _ in scores.triples())
    assert sorted(rows) == sorted([f"P{i}" for i in range(20)])
    assert r["cross_validation"]["pooled"]["coverage"]["covered_positives"] == 20
    assert r["cross_validation"]["pooled"]["coverage"]["positives"] == 21
    assert r["independent_test"]["ensemble"]["coverage"]["missing_terms"] == ["future"]
    assert sum("rare" in f["independent"]["coverage"]["missing_terms"] for f in r["folds"]) == 1
    assert load(bench / "changes.json")["gained"] == {"P20": ["rare"], "P0": ["beta"], "P4": ["future"]}
    assert set(r["cross_validation"]) >= {"mean", "std", "pooled"}
    assert verify(bench)["report"]["development"]["fold_sizes"] == [20 // n] * n


def test_broader_evidence_does_not_create_gains(tmp_path):
    path, data = demo(tmp_path)
    data["training"]["annotations"]["evidence"] = ["EXP"]
    data["evaluation"]["independent_test"]["annotations"]["evidence"] = ["EXP", "IC"]
    write(path, data)
    build(path, tmp_path / "bench")
    gains = load(tmp_path / "bench/changes.json")["gained"]
    assert "P1" not in gains and gains["P8"] == ["ignored"]


def test_custom_plugin_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path / "data"))
    args = ["run", str(EX / "custom.yaml"), "--out", str(tmp_path / "scores")]
    runner = CliRunner()
    refused = runner.invoke(main, args)
    assert refused.exit_code and "--trust-plugins" in refused.output
    result = runner.invoke(main, [*args, "--trust-plugins"])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.output)
    assert report["plugins"]["custom.py"]
    assert report["independent_test"]["ensemble"]["proteins"] == 5
    assert "prediction_density" in report["cross_validation"]["pooled"]["metrics"]
    held = set(load(tmp_path / "scores/benchmark/folds.json")["independent"])
    for path in (tmp_path / "scores").glob("fold-*/members.json"):
        for ids in load(path).values():
            assert held.isdisjoint(ids)


def test_legacy_plugin(tmp_path):
    path = tmp_path / "recipe.yaml"
    data = yaml.safe_load((ROOT / "recipes/deepgoplus_cafa3_baselines.yaml").read_text())
    data["plugins"] = ["score.py"]
    module = tmp_path / "score.py"
    module.write_text(
        "from deepgolab.registry import register\n"
        '@register("metric","novel_metric")\n'
        'def f(*args):return {"all":1.0}\n'
    )
    data["metrics"].append({"name": "novel_metric"})
    write(path, data)
    with pytest.raises(ValueError, match="trust-plugins"):
        Recipe.load(path)
    recipe = Recipe.load(path, trust_plugins=True)
    assert recipe.metrics[-1].name == "novel_metric" and recipe.plugin_hashes["score.py"]
    module.write_text("# changed\n")
    with pytest.raises(RuntimeError, match="changed"):
        Recipe.load(path, trust_plugins=True)


def test_missing_term_means():
    def matrix(name):
        space = TermSpace("release", [name])
        return ProteinTermMatrix.from_triples(["a"], space, [("a", name, 0.6)])

    scores = [matrix("a"), matrix("b")]
    for op, want in [("mean", 0.3), ("available_mean", 0.6), ("max", 0.6)]:
        assert np.allclose(ensemble(scores, op).matrix.toarray(), want)


def test_final_retrain_and_mismatched_lock(tmp_path):
    path, data = demo(tmp_path)
    data["evaluation"]["independent_test"]["ensemble"] = "retrain"
    write(path, data)
    report = run_study(path, tmp_path / "scores")
    assert report["independent_test"]["selection"]["train"] == 20
    data["training"]["split"]["folds"] = 10
    write(path, data)
    with pytest.raises(ValueError, match="does not match"):
        run_study(path, tmp_path / "second", benchmark_dir=tmp_path / "scores/benchmark")


def test_taxon_groups_and_cv_only(tmp_path):
    path, data = demo(tmp_path)
    (path.parent / "taxa.tsv").write_text("".join(f"P{i}\t{1 + i // 2}\n" for i in range(21)))
    data["training"].update(source_params={"taxa": "taxa.tsv"}, split={"method": "taxon", "folds": 5})
    data.pop("evaluation")
    write(path, data)
    r = run_study(path, tmp_path / "out")
    assert "independent_test" not in r
    for ids in load(tmp_path / "out/benchmark/folds.json")["folds"]:
        assert len({int(p[1:]) // 2 for p in ids}) == len(ids) // 2


def test_identity_threshold_and_single_split(tmp_path):
    path, data = demo(tmp_path)
    data["training"]["split"] = {"method": "sequence_identity", "threshold": 85, "folds": 5}
    write(path, data)
    with pytest.raises(ValueError):
        load_study(path)
    if not shutil.which("diamond"):
        pytest.skip("DIAMOND not installed")
    data["training"]["split"].update(threshold=0.85, min_coverage=0.8, params={"threads": 1})
    write(path, data)
    result = build(path, tmp_path / "bench")
    assert result["report"]["development"]["edge_audit"]["n_cross_fold_violations"] == 0
    for ids in load(tmp_path / "bench/folds.json")["folds"]:
        assert ("P2" in ids) == ("P6" in ids)
    data["training"]["split"] = {"method": "random", "train": 0.9, "valid": 0.1}
    write(path, data)
    report = run_study(path, tmp_path / "single")
    assert report["folds"][0]["selection"]["train"] == 18
    assert report["folds"][0]["validation"]["proteins"] == 2


@pytest.mark.skipif(not shutil.which("diamond"), reason="DIAMOND absent")
def test_deepgoplus_nested_selection_and_temporal_scoring(tmp_path, monkeypatch):
    """Exercise the real recipe, search, transfer, combination and metrics without training a network."""
    from deepgolab import registry
    from deepgolab.predictors.naive import NaivePredictor

    path, data = demo(tmp_path, "deepgoplus.yaml")
    cfg, spec = load_study(path)
    parts, _, _ = cfg.pipeline()
    assert parts[1]["params"]["encoder"]["preset"] == "deepgoplus"
    assert spec["source"]["release"] == "2024_03" and spec["end"]["source"]["release"] == "2026_01"
    assert spec["development"]["threshold"] == 0.85
    data["training"]["split"]["params"] = {"threads": 1}
    data["method"] = {"name": "deepgoplus", "min_count": 1, "diamond": {"threads": 1}}
    for section, ann in ((data["training"], "before"), (data["evaluation"]["independent_test"], "after")):
        section.update(dataset="fasta", fasta="demo.fa")
        section.pop("catalog", None)
        section["annotations"]["path"] = ann + ".tsv"
        terms = {"alpha": 1, "beta": 2, "gamma": 3, "rare": 4, "ignored": 5, "future": 6}
        rows = (path.parent / (ann + ".tsv")).read_text()
        for t, i in terms.items():
            rows = rows.replace(t, f"GO:{i:07d}")
        (path.parent / (ann + ".tsv")).write_text(rows)
        graph = "format-version: 1.2\nontology: go\n\n"
        for j in [8150, 3674, 5575, 1, 2, 3, 4, 5, 6]:
            if ann == "before" and j == 6:
                continue
            ns = {8150: "biological_process", 5575: "cellular_component"}.get(j, "molecular_function")
            graph += f"[Term]\nid: GO:{j:07d}\nname: synthetic {j}\nnamespace: {ns}\n"
            if j < 7:
                graph += "is_a: GO:0003674\n"
            graph += "\n"
        (path.parent / (section["ontology"] + ".obo")).write_text(graph)
    write(path, data)
    calls = []

    class Probe(NaivePredictor):
        def __init__(self, trainer, **params):
            super().__init__()
            self.trainer = trainer

        def fit(self, train, labels, valid=None, valid_labels=None):
            assert len(train.ids) == len(set(train.ids))
            calls.append((set(train.ids), set(valid.ids) if valid else set(), self.trainer["epochs"]))
            self.fit_info = {"best_epoch": 1}
            return super().fit(train, labels)

    monkeypatch.setitem(registry._REG["predictor"], "neural", Probe)
    r = run_study(path, tmp_path / "out")
    assert len(calls) == 10
    for i in range(5):
        train, valid, _ = calls[2 * i]
        full, unused, epochs = calls[2 * i + 1]
        test = set(load(tmp_path / f"out/fold-{i + 1}/members.json")["held_out"])
        assert train.isdisjoint(valid) and (train | valid) == full and not unused
        assert test.isdisjoint(full) and epochs == 2
    metrics = r["independent_test"]["ensemble"]["metrics"]
    assert {key.split(".")[0] for key in metrics} == {"fmax", "aupr", "smin"}
    assert "GO:0000006" in r["independent_test"]["ensemble"]["coverage"]["missing_terms"]


def test_cv_and_holdout_evidence(tmp_path):
    path, data = demo(tmp_path)
    data["evaluation"] = {
        "cross_validation": {"evidence": ["EXP"]},
        "independent_test": {
            "split": {"method": "holdout", "fraction": 0.25},
            "annotations": {"evidence": ["EXP"]},
            "ensemble": "individual",
        },
    }
    write(path, data)
    result = run_study(path, tmp_path / "run")
    assert result["cross_validation"]["pooled"]["coverage"]["positives"] == 15
    assert "ensemble" not in result["independent_test"]
    assert all(f["independent"]["coverage"]["positives"] == 5 for f in result["folds"])


def test_pipeline_extension_points(tmp_path, monkeypatch):
    from deepgolab import registry
    from deepgolab.bench.sources import read_release
    from deepgolab.datasets import SparseView
    from deepgolab.splits import random_split
    from scipy.sparse import csr_matrix

    path, data = demo(tmp_path)
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    seen = []

    def source(spec, base):
        seen.append("source")
        return read_release(spec, base)

    def labels(rows):
        seen.append("filter")
        return rows

    def split(ids, seq, taxa, *, fractions, seed, base):
        seen.append("folds")
        return random_split(ids, fractions, seed)

    def view(seq, *, base, cache):
        seen.append("view")
        return SparseView(list(seq), ["length"], csr_matrix([[len(s)] for s in seq.values()]))

    def trainer(model, train, labels, valid, valid_labels):
        assert train.has("lengths")
        seen.append("trainer")
        return model.fit(train, labels)

    def combine(members):
        seen.append("ensemble")
        return ensemble(members, "max")

    for kind, fn in [
        ("source", source),
        ("annotation_filter", labels),
        ("folds", split),
        ("view", view),
        ("trainer", trainer),
        ("ensemble", combine),
    ]:
        monkeypatch.setitem(registry._REG.setdefault(kind, {}), "extension", fn)
    data["training"].update(
        dataset="extension",
        source_params={"fasta": "demo.fa"},
        split={"method": "extension", "folds": 5},
        features=[{"name": "lengths", "kind": "plugin", "plugin": "extension"}],
        trainer={"name": "extension"},
    )
    data["training"]["annotations"]["filter"] = "extension"
    data["evaluation"]["independent_test"] = {
        "split": {"method": "holdout", "fraction": 0.25},
        "ensemble": "extension",
    }
    write(path, data)
    run_study(path, tmp_path / "run", cache=tmp_path / "cache")
    assert set(seen) == {"source", "filter", "folds", "view", "trainer", "ensemble"}
    assert seen.count("trainer") == 10


def test_tutorial_transfer(capsys):
    import runpy

    runpy.run_path(str(ROOT / "examples/tutorial/transfer.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 6
    assert "red=0.600 blue=0.400" in output


def test_tutorial_shared_benchmark(tmp_path, monkeypatch):
    import runpy

    pytest.importorskip("sklearn")
    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path / "data"))
    work = tmp_path / "tutorial"
    prepare = runpy.run_path(str(ROOT / "examples/tutorial/prepare.py"))["prepare"]
    prepare(work)
    bench = work / "data"
    build(work / "prior.yaml", bench, trust_plugins=True)
    hashes = set()
    for name, expected in [("prior", 0.497), ("one", 0.387), ("three", 0.474)]:
        report = run_study(work / f"{name}.yaml", work / name, benchmark_dir=bench, trust_plugins=True)
        hashes.add(report["benchmark_sha256"])
        pooled = report["cross_validation"]["pooled"]
        assert pooled["proteins"] == 20
        assert round(pooled["metrics"]["fmax"], 3) == expected
        assert report["independent_test"]["ensemble"]["coverage"]["missing_terms"] == ["future"]
    assert len(hashes) == 1


def test_tutorial_hybrid_recipe(tmp_path, monkeypatch):
    import runpy
    import sys

    pytest.importorskip("torch")
    path = ROOT / "examples/tutorial/hybrid.py"
    out = tmp_path / "hybrid.yaml"
    monkeypatch.setattr(sys, "argv", [str(path), str(out)])
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    runpy.run_path(str(path), run_name="__main__")
    recipe = Recipe.load(out)
    assert recipe.combiner.components == ["diamond_score", "deepgocnn"]
    assert len(recipe.targets) == 18


def test_python_fit_in_temporal_study(tmp_path):
    from deepgolab import pfp
    from deepgolab.registry import register

    path, data = demo(tmp_path)
    fitting_ids = []

    def learn(train, valid):
        fitting_ids.append(set(train.proteins.ids))
        assert "P20" not in train.proteins.ids
        assert "future" not in train.terms.terms
        assert valid is None
        sequences = train.proteins.view("sequence")
        reference = [seq.count("A") for seq in sequences]

        def predict(query):
            rows = [np.argmin(np.abs(np.array(reference) - seq.count("A"))) for seq in query.view("sequence")]
            return ProteinTermMatrix(query.ids, train.terms, train.labels.matrix[rows])

        return predict

    @register("predictor", "test_fit")
    class MyModel(pfp.FunctionalPredictor):
        def __init__(self, ontology=None):
            super().__init__(learn, ontology)

    data["method"] = "test_fit"
    write(path, data)
    result = run_study(path, tmp_path / "out")
    assert len(fitting_ids) == 5
    assert all(len(ids) == 16 for ids in fitting_ids)
    assert result["independent_test"]["ensemble"]["coverage"]["missing_terms"] == ["future"]
