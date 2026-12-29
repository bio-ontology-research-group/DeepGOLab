"""Hand-computed values for neighbour voting and label propagation.

Toy network over the four training proteins of tests/fixtures/transfer and three queries:

    q1 - t1 (0.8)   q1 - t2 (0.2)   q1 - q2 (0.5)
    q2 - t3 (0.4)   q2 - t4 (0.6)
    q3 has no edge

Training labels: t1 {T1,T2}  t2 {T1,T3}  t3 {T4}  t4 {T4,T5}.
"""
import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.predictors import Graph, LabelPropagation, NeighbourVoting
from deepgolab.types import ProteinSet
from transfer_standin import dense, read_labels

NODES = ["q1", "q2", "q3", "t1", "t2", "t3", "t4"]
EDGES = [("q1", "t1", 0.8), ("q1", "t2", 0.2), ("q1", "q2", 0.5), ("q2", "t3", 0.4), ("q2", "t4", 0.6)]


def graph() -> Graph:
    ix = {p: i for i, p in enumerate(NODES)}
    r = [ix[a] for a, b, w in EDGES]
    c = [ix[b] for a, b, w in EDGES]
    w = [x for _, _, x in EDGES]
    return Graph(NODES, sp.csr_matrix((w, (r, c)), shape=(len(NODES), len(NODES))))


@pytest.fixture()
def data():
    g = graph()
    return (ProteinSet(["t1", "t2", "t3", "t4"], {"network": g}), read_labels(),
            ProteinSet(["q1", "q2", "q3"], {"network": g}))


def test_net_knn_weight_sum(data):
    train, labels, test = data
    p = NeighbourVoting("network").fit(train, labels).predict(test)
    # q1 neighbours t1 .8, t2 .2, q2 .5 -> denominator 1.5 (q2 is unlabelled and only in the sum)
    #   T1 = (.8+.2)/1.5 = 2/3, T2 = .8/1.5 = 8/15, T3 = .2/1.5 = 2/15
    # q2 neighbours q1 .5, t3 .4, t4 .6 -> denominator 1.5; T4 = (.4+.6)/1.5 = 2/3, T5 = .6/1.5 = .4
    # q3 has no neighbour -> empty row
    exp = [[2 / 3, 8 / 15, 2 / 15, 0, 0], [0, 0, 0, 2 / 3, 0.4], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp, atol=1e-6)
    assert p.meta["queries_without_labelled_neighbour"] == 1
    assert p.meta["edges"] == 5


def test_only_training_neighbours_changes_the_denominator(data):
    train, labels, test = data
    p = NeighbourVoting("network", only_training_neighbours=True).fit(train, labels).predict(test)
    # q1: denominator .8 + .2 = 1 -> T1 1, T2 .8, T3 .2 ; q2: denominator 1 -> T4 1, T5 .6
    assert np.allclose(dense(p), [[1, 0.8, 0.2, 0, 0], [0, 0, 0, 1, 0.6], [0, 0, 0, 0, 0]], atol=1e-6)


def test_uniform_vote_fraction(data):
    train, labels, test = data
    p = NeighbourVoting("network", weighting="uniform", normalise="count").fit(train, labels).predict(test)
    # q1 has 3 neighbours: T1 2/3, T2 1/3, T3 1/3 ; q2 has 3: T4 2/3, T5 1/3
    exp = [[2 / 3, 1 / 3, 1 / 3, 0, 0], [0, 0, 0, 2 / 3, 1 / 3], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp, atol=1e-6)


def test_k_keeps_only_the_strongest_neighbours(data):
    train, labels, test = data
    p = NeighbourVoting("network", k=1).fit(train, labels).predict(test)
    # q1's strongest edge is t1 (.8) -> T1 = T2 = 1 ; q2's is t4 (.6) -> T4 = T5 = 1
    assert np.allclose(dense(p), [[1, 1, 0, 0, 0], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]], atol=1e-6)


def test_graph_from_hits_uses_identity_over_100():
    from transfer_standin import read_hits

    g = Graph.from_hits(read_hits())
    assert set(g.nodes.tolist()) == {"q1", "q2", "t1", "t2", "t3", "t4", "x9"}
    i, j = g.index["q1"], g.index["t1"]
    assert g.weights[i, j] == pytest.approx(0.8)  # pident 80 / 100
    assert g.weights[j, i] == pytest.approx(0.8)  # symmetric


def test_label_propagation_one_step_by_hand(data):
    train, labels, test = data
    p = LabelPropagation("network", alpha=0.5, n_iter=1).fit(train, labels).predict(test)
    # F1 = 0.5 Y + 0.5 S Y with S = D^-1/2 W D^-1/2 and Y the training labels (q rows are 0).
    # degrees: q1 1.5, q2 1.5, q3 0, t1 .8, t2 .2, t3 .4, t4 .6
    # row q1 of S Y: sum over neighbours v of W[q1,v]/sqrt(d_q1 d_v) * Y[v]
    #   t1: .8/sqrt(1.5*.8) = .8/1.0954451 = 0.7302967433402214 -> T1, T2
    #   t2: .2/sqrt(1.5*.2) = .2/0.5477226  = 0.3651483716701107 -> T1, T3
    #   q2: 0.5/sqrt(1.5*1.5) = 1/3, but Y[q2] = 0
    exp_q1 = 0.5 * np.array([0.7302967433402214 + 0.3651483716701107, 0.7302967433402214,
                             0.3651483716701107, 0, 0])
    assert np.allclose(dense(p)[0], exp_q1, atol=1e-6)
    assert np.allclose(dense(p)[2], np.zeros(5))  # q3 is isolated


def test_label_propagation_keeps_scores_in_range(data):
    train, labels, test = data
    p = LabelPropagation("network", alpha=0.9, n_iter=50).fit(train, labels).predict(test)
    assert p.matrix.data.min() >= 0 and p.matrix.data.max() <= 1


def test_graph_rejects_negative_weights():
    with pytest.raises(ValueError, match="non-negative"):
        Graph(["a", "b"], sp.csr_matrix(np.array([[0.0, -1.0], [-1.0, 0.0]])))


def test_save_and_load_round_trip(data, tmp_path):
    train, labels, test = data
    m = NeighbourVoting("network", k=1).fit(train, labels)
    m.save(tmp_path / "s")
    again = NeighbourVoting.load(tmp_path / "s")
    assert again.describe() == m.describe()
    assert np.allclose(dense(again.predict(test)), dense(m.predict(test)))
