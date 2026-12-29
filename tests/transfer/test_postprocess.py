import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.postprocess import Calibrate, Propagate, TaxonConstraints, Threshold, TopK, _fit_isotonic
from deepgolab.registry import resolve
from deepgolab.types import ProteinTermMatrix
from transfer_standin import StandInOntology, dense, space

ONT = StandInOntology()


def ptm(rows, kind="scores", proteins=None):
    rows = np.asarray(rows, dtype=np.float32)
    return ProteinTermMatrix(proteins or [f"p{i}" for i in range(len(rows))], space(), sp.csr_matrix(rows), kind)


def test_propagate_max():
    # tree: T1 > {T2, T3}; T4 > T5.  p0: T2 .7, T3 .4, T5 .5  ->  T1 = max(.7, .4) = .7, T4 = .5
    out = Propagate(ONT)(ptm([[0, 0.7, 0.4, 0, 0.5]]))
    assert np.allclose(dense(out), [[0.7, 0.7, 0.4, 0.5, 0.5]])
    assert out.terms == space() and out.matrix.dtype == np.float32
    assert out.meta["postprocess"][0]["name"] == "propagate"
    assert resolve("postprocess", "propagate") is Propagate


def test_top_k_and_threshold():
    m = ptm([[0.2, 0.9, 0.9, 0.1, 0.5], [0, 0, 0, 0, 0], [0.3, 0, 0.6, 0, 0]])
    # k=2: row 0 keeps the two .9 (T2, T3), row 2 keeps both; ties would go to the smaller column
    assert np.allclose(dense(TopK(2)(m)), [[0, 0.9, 0.9, 0, 0], [0] * 5, [0.3, 0, 0.6, 0, 0]])
    assert np.allclose(dense(TopK(1)(m)), [[0, 0.9, 0, 0, 0], [0] * 5, [0, 0, 0.6, 0, 0]])  # tie -> T2
    # threshold .3 keeps score == .3 (CAFA counts score >= threshold)
    assert np.allclose(dense(Threshold(0.3)(m)), [[0, 0.9, 0.9, 0, 0.5], [0] * 5, [0.3, 0, 0.6, 0, 0]])


def test_taxon_constraints_stub_and_with_data():
    m = ptm([[0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5]], proteins=["a", "b"])
    with pytest.raises(NotImplementedError):
        TaxonConstraints()(m)
    out = TaxonConstraints({"T2": {9606}, "T5": {10090}}, {"a": 9606, "b": 10090})(m)
    # a (human) loses T2; b (mouse) loses T5
    assert np.allclose(dense(out), [[0.5, 0, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0]])


def test_isotonic_pav_by_hand():
    # scores .1 .2 .3 .4 with labels 0 1 0 1: (.2:1, .3:0) violate -> pooled mean .5 -> fitted 0, .5, .5, 1
    x, f = _fit_isotonic(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert np.allclose(np.interp([0.1, 0.2, 0.3, 0.4], x, f), [0, 0.5, 0.5, 1])


def test_isotonic_matches_sklearn():
    sk = pytest.importorskip("sklearn.isotonic")
    rng = np.random.default_rng(0)
    p = np.round(rng.uniform(0, 1, 3000), 3)
    y = (rng.uniform(size=3000) < p**2).astype(float)
    x, f = _fit_isotonic(p, y)
    ref = sk.IsotonicRegression(out_of_bounds="clip").fit(p, y)
    grid = np.linspace(0, 1, 501)
    assert np.abs(np.interp(grid, x, f) - ref.predict(grid)).max() < 1e-9


def make_valid(T0, n=4000, seed=0):
    """Scores p for MF terms (T1..T3); true P(label=1) = sigmoid(logit(p) / T0), so the fitted T should be T0."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, (n, 3)).astype(np.float32)
    truth = 1 / (1 + np.exp(-np.log(p / (1 - p)) / T0))
    y = (rng.uniform(size=p.shape) < truth).astype(np.float32)
    scores = np.zeros((n, 5), np.float32)
    scores[:, :3] = p
    labels = np.zeros((n, 5), np.float32)
    labels[:, :3] = y
    s = ptm(scores)
    return s, ProteinTermMatrix(s.proteins, space(), sp.csr_matrix(labels), "labels")


def test_temperature_recovers_planted_value():
    s, y = make_valid(T0=2.0)
    cal = Calibrate(ONT, "temperature").fit(s, y)
    assert abs(cal.params["molecular_function"] - 2.0) < 0.15
    assert "biological_process" in cal.unchanged  # BP has no validation entries
    out = cal(s)
    # monotone and calibrated: log loss drops below that of the raw scores
    def ll(m):
        p = np.clip(m.matrix.toarray()[:, :3], 1e-6, 1 - 1e-6)
        yy = y.matrix.toarray()[:, :3]
        return -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    assert ll(out) < ll(s) - 0.02
    assert (out.matrix.data >= 0).all() and (out.matrix.data <= 1).all()


def test_calibrate_isotonic_and_absent_stay_zero():
    s, y = make_valid(T0=0.5, seed=1)
    cal = Calibrate(ONT, "isotonic").fit(s, y)
    out = cal(s)
    assert out.matrix[:, 3:].nnz == 0  # nothing created in terms without scores
    a, b = s.matrix.toarray()[:, 0], out.matrix.toarray()[:, 0]
    o = np.argsort(a)
    assert (np.diff(b[o]) >= -1e-7).all()  # monotone
