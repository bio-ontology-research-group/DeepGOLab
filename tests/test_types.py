import numpy as np
import pytest
import scipy.sparse as sp

from deepgolab.types import OntologyMismatch, ProteinSet, ProteinTermMatrix, Split, TermSpace


def ptm():
    ts = TermSpace("go:test:0", ["GO:1", "GO:2", "GO:3"])
    return ProteinTermMatrix.from_triples(
        ["P1", "P2"], ts, [("P1", "GO:1", 0.5), ("P1", "GO:1", 0.9), ("P2", "GO:3", 1.0)]
    )


def test_from_triples_max_and_roundtrip(tmp_path):
    m = ptm()
    assert m.matrix[0, 0] == pytest.approx(0.9)
    m.save(tmp_path / "x")
    n = ProteinTermMatrix.load(tmp_path / "x")
    assert n.terms == m.terms and (n.matrix != m.matrix).nnz == 0 and list(n.proteins) == ["P1", "P2"]


def test_select():
    m = ptm()
    s = m.select_proteins(["P2", "PX"], missing="empty")
    assert s.shape == (2, 3) and s.matrix[0, 2] == 1.0 and s.matrix[1].nnz == 0
    with pytest.raises(KeyError):
        m.select_proteins(["PX"])
    t = m.select_terms(["GO:3", "GO:9"], missing="empty")
    assert t.matrix[1, 0] == 1.0 and t.matrix[:, 1].nnz == 0
    with pytest.raises(OntologyMismatch):
        m.select_terms(TermSpace("go:other:1", ["GO:1"]))


def test_split_roundtrip(tmp_path):
    s = Split(["a", "b", "c"], ["train", "test", "train"], meta={"method": "random", "seed": 1})
    s.save(tmp_path / "s")
    r = Split.load(tmp_path / "s")
    assert r.counts() == {"test": 1, "train": 2} and r.meta["seed"] == 1 and list(r.ids("train")) == ["a", "c"]
    with pytest.raises(ValueError):
        Split(["a", "a"], ["train", "test"])


def test_proteinset():
    ps = ProteinSet(["a", "b"], {"sequence": {"a": "MK", "b": "MV", "c": "MM"}})
    assert ps.view("sequence") == ["MK", "MV"] and ps.subset(["b"]).view("sequence") == ["MV"]
