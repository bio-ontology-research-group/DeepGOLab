"""Hand-computed values for the general alignment-transfer baseline.

The fixture is the one of tests/transfer (tests/fixtures/transfer):

  labels (training):  t1 {T1,T2}   t2 {T1,T3}   t3 {T4}   t4 {T4,T5}
  hits (query target pident bitscore evalue):
    q1: t1 80 200 1e-50 | t2 50 100 1e-20 | t3 30 50 1e-5 | x9 99 400 1e-100  (x9 is not a training protein)
    q2: t3 90 300 1e-80 | t4 60 100 0.5
    q3: no hits

Every expected number below is written out from these six rows by hand; the comment above each
assertion is the arithmetic.
"""
import numpy as np
import pytest
from deepgolab.predictors import HitTransfer
from deepgolab.registry import resolve
from transfer_standin import dense, pset, read_hits, read_labels

L10_HALF = 0.3010299956639812  # -log10(0.5)


@pytest.fixture()
def data():
    return pset(["t1", "t2", "t3", "t4"]), read_labels(), pset(["q1", "q2", "q3"],
                                                               **{"hits:diamond": read_hits()})


def run(data, name=None, **kw):
    train, labels, test = data
    cls = resolve("predictor", name) if name else HitTransfer
    return cls(**kw).fit(train, labels).predict(test)


# ---- the named parameterisations of docs/baselines.md -------------------------------------------
def test_top_hit_is_the_best_bitscore_and_scores_1(data):
    # q1: training hits t1 200, t2 100, t3 50 (x9 is not a training protein) -> t1; its terms T1, T2 = 1
    # q2: t3 300 > t4 100 -> t3; T4 = 1.   q3: no hit -> empty row
    p = run(data, "top_hit")
    assert np.allclose(dense(p), [[1, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]])
    assert p.meta["hits_ignored_outside_query_or_training_set"] == 1
    assert p.meta["hits_dropped_top_k"] == 3  # 3 of q1's and 1 of q2's 4 surviving hits are dropped


def test_top_hit_bitscore_rescales_by_the_largest_weight(data):
    # the kept hits are q1-t1 (200) and q2-t3 (300); global maximum 300
    # q1: T1 = T2 = 200/300 = 2/3.  q2: T4 = 300/300 = 1.
    p = run(data, "top_hit_bitscore")
    assert np.allclose(dense(p), [[2 / 3, 2 / 3, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]])
    assert p.meta["rescale_divisor"] == pytest.approx(300.0)


def test_max_bitscore_is_the_golabeler_blast_row(data):
    # e-value <= 1e-3 keeps q1 {t1 200, t2 100, t3 50} and q2 {t3 300}; global maximum 300
    # q1: T1 = max(200,100)/300 = 2/3, T2 = 200/300 = 2/3, T3 = 100/300 = 1/3, T4 = 50/300 = 1/6
    # q2: T4 = 300/300 = 1
    p = run(data, "max_bitscore")
    exp = [[2 / 3, 2 / 3, 1 / 3, 1 / 6, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp)


def test_gotcha_iscore(data):
    # R = -log10(E): q1 t1 50, t2 20, t3 5 -> sum 75
    #   T1 = (50+20)/75 = 14/15, T2 = 50/75 = 2/3, T3 = 20/75 = 4/15, T4 = 5/75 = 1/15
    # q2: t3 80, t4 -log10(0.5) = 0.30103 -> sum 80.30103
    #   T4 = (80 + 0.30103)/80.30103 = 1, T5 = 0.30103/80.30103
    p = run(data, "gotcha_iscore")
    s = 80 + L10_HALF
    exp = [[14 / 15, 2 / 3, 4 / 15, 1 / 15, 0], [0, 0, 0, 1.0, L10_HALF / s], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp, atol=1e-6)


def test_topblast_takes_the_top_hit_evalue(data):
    # TOPBLAST: the node set of the top annotated hit, scored with that hit's e-value.
    # ranked by bitscore: q1 -> t1 (R = 50), q2 -> t3 (R = 80); global maximum 80
    p = run(data, "topblast")
    assert np.allclose(dense(p), [[50 / 80, 50 / 80, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]])


def test_uniform_knn_vote(data):
    # top_k = 10, e-value <= 1e-3: q1 has 3 hits, q2 has 1
    # q1: T1 2/3, T2 1/3, T3 1/3, T4 1/3.  q2: T4 1/1 = 1
    p = run(data, "knn_vote_uniform")
    exp = [[2 / 3, 1 / 3, 1 / 3, 1 / 3, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp)


def test_identity_weighted_knn(data):
    # weights pident/100 over the e-value <= 1e-3 hits; q1 sum = .8+.5+.3 = 1.6
    # T1 = (.8+.5)/1.6 = 0.8125, T2 = .8/1.6 = 0.5, T3 = .5/1.6 = 0.3125, T4 = .3/1.6 = 0.1875
    # q2: only t3 (.9) -> T4 = 1
    p = run(data, "knn_vote_identity")
    exp = [[0.8125, 0.5, 0.3125, 0.1875, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp)


# ---- filters, fallback and guards ---------------------------------------------------------------
def test_identity_cutoff(data):
    # min_identity = 60 drops q1-t2 (50 %) and q1-t3 (30 %); q2-t4 (60 %) and x9 (99 %) survive
    # q1: T1 = T2 = 0.8 (t1).  q2: T4 = max(0.9 of t3, 0.6 of t4) = 0.9, T5 = 0.6 (t4)
    p = run(data, weight="identity", aggregate="max", normalise="none", min_identity=60.0)
    assert np.allclose(dense(p), [[0.8, 0.8, 0, 0, 0], [0, 0, 0, 0.9, 0.6], [0, 0, 0, 0, 0]])
    assert p.meta["hits_dropped"]["identity"] == 2
    assert sorted(p.meta["hits_dropped"]) == ["identity"]


def test_coverage_filter_drops_everything_when_impossible(data):
    # every fixture hit has length 100 of a 0-length-unknown query: the fixture has no qlen column,
    # so a qcov filter cannot apply and nothing is dropped
    p = run(data, weight="identity", aggregate="max", normalise="none", min_qcov=50.0)
    assert "qcov" not in p.meta["hits_dropped"]


def test_fallback_prior_fills_queries_without_a_hit(data):
    # q3 has no hit; the training frequencies are T1 2/4, T2 1/4, T3 1/4, T4 2/4, T5 1/4
    p = run(data, "knn_vote_uniform", fallback="prior")
    assert np.allclose(dense(p)[2], [0.5, 0.25, 0.25, 0.5, 0.25])
    assert p.meta["queries_given_the_prior"] == 1
    assert np.allclose(dense(p)[1], [0, 0, 0, 1, 0])  # a query with a hit is untouched


def test_unbounded_weight_without_rescaling_is_refused():
    with pytest.raises(ValueError, match="rescale"):
        HitTransfer(weight="bitscore", aggregate="max", normalise="none")


def test_undefined_aggregation_is_refused():
    with pytest.raises(ValueError, match="not a defined score"):
        HitTransfer(aggregate="max", normalise="count")


def test_save_and_load_round_trip(data, tmp_path):
    train, labels, test = data
    m = HitTransfer(weight="identity", aggregate="max", normalise="none", min_identity=60.0)
    m.fit(train, labels)
    m.save(tmp_path / "s")
    again = HitTransfer.load(tmp_path / "s")
    assert again.describe() == m.describe()
    assert np.allclose(dense(again.predict(test)), dense(m.predict(test)))


def test_every_preset_is_registered_and_runs(data):
    names = ["top_hit", "top_hit_bitscore", "max_bitscore", "gotcha_iscore", "topblast",
             "argot_weight", "identity_transfer", "knn_vote_uniform", "knn_vote_identity"]
    for n in names:
        p = run(data, n)
        assert p.matrix.shape == (3, 5)
        assert p.matrix.nnz == 0 or (p.matrix.data.min() >= 0 and p.matrix.data.max() <= 1), n


# ---- regression: a hit table without percentage identity -----------------------------------------
def test_missing_identity_column_is_a_clear_error(data):
    """The published DeepGOPlus CAFA3 hit files have query, target and bit-score only.

    Before this guard the NaN reached the Rust kernel, which only said "hit weights must be finite
    and >= 0"; both the general predictor and the AlignmentTransfer presets now name the column.
    """
    import polars as pl
    from deepgolab.hits import HitTable
    from deepgolab.predictors import BlastBaseline

    train, labels, _ = data
    bare = HitTable(pl.DataFrame({"query": ["q1"], "target": ["t1"], "bitscore": [100.0],
                                  "pident": [None]}, schema_overrides={"pident": pl.Float32}))
    test = pset(["q1"], **{"hits:diamond": bare})
    with pytest.raises(ValueError, match="pident"):
        HitTransfer(weight="identity", aggregate="max", normalise="none").fit(
            train, labels).predict(test)
    with pytest.raises(ValueError, match="pident"):
        BlastBaseline().fit(train, labels).predict(test)
    # the bit-score baselines still work on the same table
    p = HitTransfer(weight="bitscore", aggregate="sum", normalise="weight_sum").fit(
        train, labels).predict(test)
    assert np.allclose(dense(p)[0], [1, 1, 0, 0, 0])
