"""The learned baselines on a fixed feature view: logistic regression, vector k-NN, k-mer counts.

The features are the toy domain memberships of test_mapping (t1 {D1}, t2 {D1,D2}, t3 {D2}, t4 {D3},
q1 {D1}, q2 {D2,D3}, q3 {}), the labels those of tests/fixtures/transfer.
"""
import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.predictors import KmerCounts, LinearProbe, VectorKNN
from deepgolab.types import ProteinSet
from test_mapping import SIGS, DomainView
from transfer_standin import dense, read_labels


@pytest.fixture()
def data():
    view = DomainView()
    return (ProteinSet(["t1", "t2", "t3", "t4"], {"domains": view}), read_labels(),
            ProteinSet(["q1", "q2", "q3"], {"domains": view}))


# ---- logistic regression ------------------------------------------------------------------------
def test_linear_probe_matches_sklearn_term_by_term(data):
    """The predictor must equal a plain one-vs-rest sklearn fit on the same matrix (oracle test)."""
    from sklearn.linear_model import LogisticRegression

    train, labels, test = data
    m = LinearProbe("domains", min_positive=1).fit(train, labels)
    p = dense(m.predict(test))
    x = np.asarray(DomainView().get(train.ids).todense())
    xq = np.asarray(DomainView().get(test.ids).todense())
    y = labels.matrix.toarray()
    for j in range(len(SIGS) + 2):
        col = y[:, j]
        if col.sum() in (0, len(col)):
            # one-class terms fall back to the training frequency
            assert np.allclose(p[:, j], col.sum() / 4.0)
            continue
        ref = LogisticRegression(C=1.0, max_iter=1000, random_state=0).fit(x, col.astype(int))
        assert np.allclose(p[:, j], ref.predict_proba(xq)[:, 1], atol=1e-6), j


def test_terms_without_enough_positives_get_the_prior(data):
    train, labels, test = data
    m = LinearProbe("domains", min_positive=3).fit(train, labels)
    # T1 has 2 positives, T2/T3/T5 one, T4 two: with min_positive=3 nothing is fitted
    assert m.fitted.sum() == 0
    assert np.allclose(dense(m.predict(test)), np.tile([0.5, 0.25, 0.25, 0.5, 0.25], (3, 1)))


def test_linear_probe_ridge_runs_and_stays_in_range(data):
    train, labels, test = data
    p = LinearProbe("domains", model="ridge", min_positive=1).fit(train, labels).predict(test)
    assert p.matrix.data.min() >= 0 and p.matrix.data.max() <= 1


def test_linear_probe_save_and_load(data, tmp_path):
    train, labels, test = data
    m = LinearProbe("domains", min_positive=1).fit(train, labels)
    m.save(tmp_path / "s")
    again = LinearProbe.load(tmp_path / "s")
    assert np.allclose(dense(again.predict(test)), dense(m.predict(test)))


# ---- vector k-NN --------------------------------------------------------------------------------
def test_vector_knn_cosine_by_hand(data):
    train, labels, test = data
    p = VectorKNN("domains", k=2).fit(train, labels).predict(test)
    # unit vectors: t1 (1,0,0), t2 (1,1,0)/sqrt2, t3 (0,1,0), t4 (0,0,1)
    # q1 = (1,0,0): sim t1 = 1, t2 = 1/sqrt2, t3 = 0, t4 = 0 -> top 2 = t1 (1), t2 (.7071)
    #   denominator 1.7071; T1 = (1 + .7071)/1.7071 = 1, T2 = 1/1.7071 = 0.5858,
    #   T3 = .7071/1.7071 = 0.4142
    # q2 = (0,1,1)/sqrt2: sim t2 = .5, t3 = .7071, t4 = .7071 -> top 2 = t3, t4 (both .7071)
    #   denominator 1.4142; T4 = 1, T5 = .7071/1.4142 = 0.5
    r2 = 1 / np.sqrt(2)
    exp = [[1.0, 1 / (1 + r2), r2 / (1 + r2), 0, 0], [0, 0, 0, 1.0, 0.5], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp, atol=1e-6)
    assert p.meta["queries_without_neighbour"] == 1


def test_vector_knn_count_normalisation(data):
    train, labels, test = data
    p = VectorKNN("domains", k=2, normalise="count").fit(train, labels).predict(test)
    # q1's two neighbours are t1 {T1,T2} and t2 {T1,T3}: T1 = (1+.7071)/2, T2 = 1/2, T3 = .7071/2
    r2 = 1 / np.sqrt(2)
    assert np.allclose(dense(p)[0], [(1 + r2) / 2, 0.5, r2 / 2, 0, 0], atol=1e-6)


def test_vector_knn_save_and_load(data, tmp_path):
    train, labels, test = data
    m = VectorKNN("domains", k=2).fit(train, labels)
    m.save(tmp_path / "s")
    again = VectorKNN.load(tmp_path / "s")
    assert np.allclose(dense(again.predict(test)), dense(m.predict(test)))


# ---- the k-mer view -----------------------------------------------------------------------------
def test_kmer_counts_are_trigram_frequencies():
    view = KmerCounts({"p1": "ACDACD", "p2": "AAAA"}, k=3)
    x = view.get(["p1", "p2"])
    assert x.shape == (2, 8000)
    # "ACDACD" has the 3-mers ACD, CDA, DAC, ACD -> ACD 2/4, CDA 1/4, DAC 1/4
    idx = {s: i for i, s in enumerate(view.vocab)}
    assert x[0, idx["ACD"]] == pytest.approx(0.5)
    assert x[0, idx["CDA"]] == pytest.approx(0.25)
    assert x[0, idx["DAC"]] == pytest.approx(0.25)
    assert x[0].nnz == 3
    # "AAAA" has AAA twice -> frequency 1
    assert x[1, idx["AAA"]] == pytest.approx(1.0) and x[1].nnz == 1


def test_kmer_counts_skip_non_standard_residues():
    view = KmerCounts({"p": "ACXDE"}, k=3)
    x = view.get(["p"])
    # ACX, CXD, XDE all contain X and are dropped; nothing is left
    assert x.nnz == 0


def test_linear_probe_runs_on_a_kmer_view():
    seqs = {"t1": "ACDACD", "t2": "ACDACD", "t3": "WYWYWY", "t4": "WYWYWY", "q1": "ACDACD"}
    view = KmerCounts(seqs, k=3)
    train = ProteinSet(["t1", "t2", "t3", "t4"], {"kmer:3": view})
    test = ProteinSet(["q1"], {"kmer:3": view})
    p = LinearProbe("kmer:3", min_positive=1).fit(train, read_labels()).predict(test)
    # q1's sequence equals t1's and t2's; T1 (both) must score above T4 (only t3, t4)
    assert dense(p)[0, 0] > dense(p)[0, 3]


def test_feature_view_must_be_two_dimensional():
    train = ProteinSet(["t1", "t2", "t3", "t4"], {"bad": {"t1": 1, "t2": 2, "t3": 3, "t4": 4}})
    with pytest.raises(ValueError, match="2-d"):
        LinearProbe("bad").fit(train, read_labels())


def test_sparse_and_dense_views_agree(data):
    train, labels, test = data
    dense_view = type("D", (), {
        "get": staticmethod(lambda ids: np.asarray(DomainView().get(ids).todense(), dtype=np.float32))
    })()
    a = VectorKNN("domains", k=2).fit(train, labels).predict(test)
    b = VectorKNN("dense", k=2).fit(
        ProteinSet(train.ids, {"dense": dense_view}), labels
    ).predict(ProteinSet(test.ids, {"dense": dense_view}))
    assert np.allclose(dense(a), dense(b), atol=1e-6)
    assert sp.issparse(DomainView().get(train.ids))
