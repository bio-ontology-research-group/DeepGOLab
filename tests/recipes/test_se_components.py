"""Train a tiny registered ensemble and exercise the same entry point as the published fit."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from deepgolab import deepgose
from deepgolab.methods import execute, load_method, plan
from deepgolab.nn.ensemble import combine, select
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "recipes/methods/deepgose.yaml"


def test_ensemble_rules():
    fits = {i: {"validation_loss": v} for i, v in enumerate([0.2, 0.1, 0.1])}
    assert select(fits, 2) == [1, 2]
    arrays = [np.array([[0.2, 0.6]]), np.array([[0.4, 0.1]])]
    np.testing.assert_allclose(combine(iter(arrays), "mean"), [[0.3, 0.35]])
    np.testing.assert_allclose(combine(iter(arrays), "max"), [[0.4, 0.6]])
    with pytest.raises(ValueError):
        select(fits, 4)
    with pytest.raises(ValueError):
        load_method(SOURCE).ensemble.model_validate(
            dict(seeds=[3, 3], keep=1, select="lowest_validation_loss", combine="mean", propagation="none")
        )


def test_train_predict_score_from_yaml(monkeypatch, tmp_path):
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    cfg = yaml.safe_load(SOURCE.read_text())
    cfg["dataset"]["ontology"] = "tiny"
    cfg["network"]["featurizer"] = {"name": "view", "view": "vector", "shape": [3]}
    cfg["network"]["encoder"]["hidden"] = 4
    cfg["network"]["trainer"].update(batch_size=2, epochs=2, device="cpu")
    cfg["network"]["scorer"] = dict(name="el_embedding", axioms="tiny.norm", margin=0.2)
    cfg["ensemble"].update(seeds=[43, 13], keep=1)
    (tmp_path / "tiny.norm").write_text(
        "GO_0000001 SubClassOf GO_0000002\nGO_0000002 SubClassOf GO_0000003\n"
    )
    p = tmp_path / "method.yaml"
    p.write_text(yaml.safe_dump(cfg))
    terms = TermSpace("tiny", ["GO:0000001", "GO:0000002"])
    ids = [f"p{i}" for i in range(10)]
    reads = []

    class View:
        def get(self, keys):
            reads.extend(keys)
            return np.array([[k == "p0", ids.index(k) % 2, 0.25] for k in keys], dtype="f4")

    proteins = ProteinSet(ids, {"vector": View()})
    labels = ProteinTermMatrix(ids, terms, csr_matrix(np.tile(np.eye(2), (5, 1))), kind="labels")
    ds = SimpleNamespace(
        proteins=proteins,
        labels_propagated={"mf": labels},
        ontology=lambda rels: SimpleNamespace(ancestors=lambda t: [t]),
    )
    monkeypatch.setattr(deepgose, "load_data", lambda *args: (ds, terms, [ids[:6], ids[6:8], ids[8:]]))
    out = tmp_path / "outputs"

    def run(stage, **kw):
        return execute(p, stage, tmp_path, out, "mf", ROOT, **kw)["result"]

    assert run("prepare")["axioms"]["nf1"] == 2
    assert run("train", member=1)[1]["epoch"] in (1, 2)
    with pytest.raises(FileNotFoundError):
        run("predict")
    assert run("train", member=2)[2]["epoch"] in (1, 2)
    assert set(reads).isdisjoint(ids[8:])
    chosen = run("predict")
    assert chosen["members"] == [min(chosen["validation_loss"], key=chosen["validation_loss"].get)]
    assert set(reads).issuperset(ids[8:])
    monkeypatch.setattr(deepgose, "evaluate", lambda *args: dict(fmax=0.5, auc=0.6, aupr=0.4, smin=1.0))
    assert run("score")["scores"]["auc"] == 0.6
    cfg["network"]["encoder"]["hidden"] = 6
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="recipe"):
        run("score")
    with pytest.raises(ValueError, match="experiment"):
        run("predict")
    with pytest.raises(ValueError, match="member"):
        plan(load_method(p), "train", tmp_path, out, "mf", ROOT, member=0)


def test_deepgo2_reader_keeps_legacy_id_rule_separate(tmp_path):
    from deepgolab.axioms import read_axioms

    terms = TermSpace("tiny", ["GO:0000001"])
    f = tmp_path / "example.norm"
    f.write_text("GO_0000001 SubClassOf GO_0000002\nGO_0000001 SubClassOf CHEBI_123456\n")
    assert len(read_axioms(f, terms).nf1) == 2
    assert len(read_axioms(f, terms, syntax="deepgo2").nf1) == 1


def test_preflight_rejects_bad_component_before_data_access(tmp_path):
    for component, key, value in (
        ("trainer", "epochz", 3),
        ("trainer", "optimizer", "nothing"),
        ("encoder", "dropuot", 0.4),
        ("scorer", "name", "unregistered_scorer"),
    ):
        spec = load_method(SOURCE)
        getattr(spec.network, component)[key] = value
        with pytest.raises(ValueError):
            plan(spec, "train", tmp_path, tmp_path, "mf", ROOT)
