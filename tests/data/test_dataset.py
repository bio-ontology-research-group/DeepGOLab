import numpy as np
import polars as pl
import scipy.sparse as sp
from deepgolab.datasets.base import Dataset, SparseView
from deepgolab.hits import HitTable
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace


def make_dataset():
    ts = TermSpace("go:2016-01-16:abcd1234", np.array(["GO:1", "GO:2", "GO:3"], dtype=object))
    labels = ProteinTermMatrix(["P1", "P2"], ts, sp.csr_matrix(np.array([[1, 0, 0], [0, 1, 1]], dtype=np.float32)), "labels", {"a": 1})
    prop = ProteinTermMatrix(["P1", "P2"], ts, sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.float32)), "labels")
    hits = HitTable(pl.DataFrame({"query": ["P2"], "target": ["P1"], "pident": [55.5], "bitscore": [100.0]}), {"tool": "diamond"})
    dom = SparseView(["P1", "P2", "P3"], ["IPR1", "IPR2"], sp.csr_matrix(np.array([[1, 0], [0, 0], [1, 1]], dtype=np.float32)))
    ps = ProteinSet(["P1", "P2", "P3"], {"sequence": {"P1": "MK", "P2": "MA", "P3": "M"}, "taxon": {"P1": 9606, "P2": None, "P3": 10090},
                                         "hits:diamond": hits, "domains": dom})
    split = Split(np.array(["P1", "P2"], dtype=object), np.array(["train", "test"], dtype=object), {"m": "x"})
    return Dataset("toy", ps, {"mf": labels}, {"mf": TermSpace(ts.ontology, ts.terms[:2])}, None, {"s": split}, {"mf": prop},
                   {"paper": "none", "n": 3})


def test_round_trip(tmp_path):
    d = make_dataset()
    d.save(tmp_path / "ds")
    e = Dataset.load(tmp_path / "ds")
    assert e.name == "toy" and e.meta == {"paper": "none", "n": 3}
    assert e.proteins.ids.tolist() == ["P1", "P2", "P3"]
    assert e.proteins.view("sequence") == ["MK", "MA", "M"]
    assert e.proteins.view("taxon") == [9606, None, 10090]
    assert e.proteins.view("hits:diamond").table["pident"].to_list() == [55.5]
    assert e.proteins.view("hits:diamond").meta == {"tool": "diamond"}
    assert e.proteins.view("domains").toarray().tolist() == [[1, 0], [0, 0], [1, 1]]
    assert e.proteins.view("domains").shape == (3, 2)
    assert e.labels["mf"].terms == d.labels["mf"].terms
    assert (e.labels["mf"].matrix != d.labels["mf"].matrix).nnz == 0
    assert (e.labels_propagated["mf"].matrix != d.labels_propagated["mf"].matrix).nnz == 0
    assert e.term_space["mf"].terms.tolist() == ["GO:1", "GO:2"]
    assert e.splits["s"].counts() == {"test": 1, "train": 1} and e.splits["s"].meta == {"m": "x"}
    assert e.ontology_release() == "go:2016-01-16:abcd1234"


def test_fold_counts_use_propagated_rows():
    d = make_dataset()
    assert d.fold_counts("s", "mf") == {"train": 1, "test": 1}


def test_sparse_view_unknown_ids_give_empty_rows():
    v = SparseView(["A"], ["x", "y"], sp.csr_matrix(np.array([[0, 2]], dtype=np.float32)))
    assert v.get(["A", "Z"]).toarray().tolist() == [[0, 2], [0, 0]]
