"""Hand-computed examples: 3 queries (q1, q2, q3), 4 training proteins (t1..t4), 5 terms (T1..T5).

Labels (propagated):  t1 {T1,T2}   t2 {T1,T3}   t3 {T4}   t4 {T4,T5}
Hits (query target pident bitscore evalue):
  q1: t1 80 200 1e-50 | t2 50 100 1e-20 | t3 30 50 1e-5 | x9 99 400 1e-100 (x9 is NOT a training protein)
  q2: t3 90 300 1e-80 | t4 60 100 0.5
  q3: no hits
"""
import numpy as np
import pytest
from deepgolab.predictors import AlignmentTransfer, DiamondScore, NaivePredictor
from deepgolab.registry import resolve
from deepgolab.types import OntologyMismatch  # noqa: F401
from transfer_standin import dense, pset, read_hits, read_labels


@pytest.fixture()
def data():
    labels = read_labels()
    train = pset(["t1", "t2", "t3", "t4"])
    test = pset(["q1", "q2", "q3"], **{"hits:diamond": read_hits()})
    return train, labels, test


def run(data, **kw):
    train, labels, test = data
    return AlignmentTransfer(**kw).fit(train, labels).predict(test)


def test_naive_frequency(data):
    train, labels, test = data
    p = NaivePredictor().fit(train, labels).predict(test)
    # term counts over 4 training proteins: T1 2, T2 1, T3 1, T4 2, T5 1  -> fractions .5 .25 .25 .5 .25
    assert np.allclose(dense(p), np.tile([0.5, 0.25, 0.25, 0.5, 0.25], (3, 1)))
    assert p.kind == "scores" and p.matrix.dtype == np.float32 and list(p.proteins) == ["q1", "q2", "q3"]


def test_bitscore_weighted_hand(data):
    p = run(data, score="bitscore_weighted")
    # q1: E = {t1 200, t2 100, t3 50} (x9 ignored), total 350
    #   T1 = (200+100)/350 = 6/7, T2 = 200/350 = 4/7, T3 = 100/350 = 2/7, T4 = 50/350 = 1/7, T5 = 0
    # q2: t4 has e-value 0.5 > 1e-3 and is dropped; E = {t3 300}: T4 = 300/300 = 1
    # q3: no hits -> empty row
    exp = np.array([[6 / 7, 4 / 7, 2 / 7, 1 / 7, 0], [0, 0, 0, 1, 0], [0] * 5])
    assert np.allclose(dense(p), exp, atol=1e-7)
    assert p.meta["hits_ignored_non_training_target"] == 1
    assert p.meta["hits_dropped_evalue"] == 1
    assert p.meta["queries_without_hits"] == 1


def test_bitscore_weighted_without_evalue_filter(data):
    p = run(data, score="bitscore_weighted", max_evalue=None)
    # q2: E = {t3 300, t4 100}, total 400: T4 = (300+100)/400 = 1, T5 = 100/400 = 1/4
    assert np.allclose(dense(p)[1], [0, 0, 0, 1, 0.25])


def test_max_identity_hand(data):
    p = run(data, score="max_identity")
    # CAFA BLAST: no e-value filter (the CAFA papers give none); weight = pident / 100
    # q1: T1 = max(.8, .5) = .8, T2 = .8, T3 = .5, T4 = .3, T5 none
    # q2: T4 = max(.9 (t3), .6 (t4)) = .9, T5 = .6
    exp = np.array([[0.8, 0.8, 0.5, 0.3, 0], [0, 0, 0, 0.9, 0.6], [0] * 5])
    assert np.allclose(dense(p), exp, atol=1e-7)


def test_max_bitscore_norm_hand(data):
    p = run(data, score="max_bitscore_norm")
    # q1: max bitscore 200. T1 = max(200,100)/200 = 1, T2 = 200/200 = 1, T3 = 100/200 = .5, T4 = 50/200 = .25
    # q2 (t4 dropped by e-value): max 300: T4 = 300/300 = 1
    exp = np.array([[1, 1, 0.5, 0.25, 0], [0, 0, 0, 1, 0], [0] * 5])
    assert np.allclose(dense(p), exp, atol=1e-7)


def test_knn_vote_variants(data):
    # default: GOLabeler BLAST-KNN over all hits with e <= 1e-3 = the bitscore-weighted formula
    assert np.allclose(dense(run(data, score="knn_vote")), dense(run(data, score="bitscore_weighted")))
    # k=2 keeps t1 (200) and t2 (100) of q1: total 300: T1 = 300/300, T2 = 200/300, T3 = 100/300, T4 = 0
    p = run(data, score="knn_vote", k=2)
    assert np.allclose(dense(p)[0], [1, 2 / 3, 1 / 3, 0, 0], atol=1e-7)
    # identity weights .8 .5 .3, total 1.6: T1 = 1.3/1.6, T2 = .8/1.6, T3 = .5/1.6, T4 = .3/1.6
    p = run(data, score="knn_vote", weighting="identity")
    assert np.allclose(dense(p)[0], [1.3 / 1.6, 0.5, 0.3125, 0.1875, 0], atol=1e-7)
    # uniform vote over 3 hits: T1 2/3, T2 1/3, T3 1/3, T4 1/3
    p = run(data, score="knn_vote", weighting="uniform")
    assert np.allclose(dense(p)[0], [2 / 3, 1 / 3, 1 / 3, 1 / 3, 0], atol=1e-7)


def test_exclude_self_and_registry(data):
    train, labels, _ = data
    import polars as pl
    from deepgolab.hits import HitTable

    hits = HitTable(pl.DataFrame({"query": ["t1", "t1"], "target": ["t1", "t2"], "pident": [100.0, 50.0],
                                  "bitscore": [500.0, 100.0], "evalue": [0.0, 1e-20]}))
    ps = pset(["t1"], **{"hits:diamond": hits})
    kept = DiamondScore().fit(train, labels).predict(ps)
    # with the self hit: total 600, T1 = 600/600, T2 = 500/600, T3 = 100/600
    assert np.allclose(dense(kept)[0], [1, 5 / 6, 1 / 6, 0, 0], atol=1e-7)
    ex = DiamondScore(exclude_self=True).fit(train, labels).predict(ps)
    # self hit removed: only t2: T1 = 1, T3 = 1
    assert np.allclose(dense(ex)[0], [1, 0, 1, 0, 0])
    assert ex.meta["hits_dropped_self"] == 1
    assert resolve("predictor", "diamond_score") is DiamondScore
    assert resolve("predictor", "blast_knn")().score == "max_identity"
    assert resolve("predictor", "embedding_knn")


def test_term_space_and_save_load(data, tmp_path):
    train, labels, test = data
    m = AlignmentTransfer(score="max_identity").fit(train, labels)
    p = m.predict(test)
    assert p.terms == labels.terms
    m.save(tmp_path / "m")
    q = AlignmentTransfer.load(tmp_path / "m").predict(test)
    assert np.array_equal(dense(p), dense(q))


def test_label_kind_enforced(data):
    train, labels, _ = data
    bad = type(labels)(labels.proteins, labels.terms, labels.matrix, kind="scores")
    with pytest.raises(ValueError):
        AlignmentTransfer().fit(train, bad)
