import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.combine import DEEPGOPLUS_GRID, GBDTStack, LogisticStack, WeightedSum
from deepgolab.predictors_base import Predictor
from deepgolab.registry import resolve
from deepgolab.types import ProteinTermMatrix
from transfer_standin import StandInOntology, dense, pset, space

ONT = StandInOntology()
N = 120


def rand_scores(rng, n, nnz_frac=0.7):
    x = rng.uniform(0, 1, (n, 5)).astype(np.float32)
    x[rng.uniform(size=x.shape) > nnz_frac] = 0
    return x


class Fixed(Predictor):
    """Component that returns prepared matrices by protein id (stands in for DiamondScore / a neural net)."""

    def __init__(self, table: dict[str, np.ndarray], name="fixed"):
        self.table, self.name, self.fit_calls, self.predict_ids = table, name, [], []
        self.term_space = space()

    def fit(self, train, labels, valid=None, valid_labels=None):
        self.fit_calls.append((list(train.ids), None if valid is None else list(valid.ids)))
        return self

    def predict(self, proteins):
        self.predict_ids.append(list(proteins.ids))
        x = np.stack([self.table[p] for p in proteins.ids])
        return ProteinTermMatrix(proteins.ids, space(), sp.csr_matrix(x), "scores", {"predictor": self.name})


def mse_metric(log):
    def metric(pred, truth):
        log.append(list(pred.proteins))
        assert list(pred.proteins) == list(truth.proteins) and pred.terms == truth.terms
        return -float(np.mean((pred.matrix.toarray() - truth.matrix.toarray()) ** 2))

    return metric


def planted(alpha_mf, alpha_bp, n=N, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rand_scores(rng, n), rand_scores(rng, n)
    al = np.array([alpha_mf] * 3 + [alpha_bp] * 2, dtype=np.float32)
    return a, b, al * a + (1 - al) * b


def test_weighted_sum_recovers_planted_alpha_per_aspect():
    a, b, truth = planted(0.6, 0.45)
    ids = [f"v{i}" for i in range(N)]
    A = ProteinTermMatrix(ids, space(), sp.csr_matrix(a), "scores")
    B = ProteinTermMatrix(ids, space(), sp.csr_matrix(b), "scores")
    Y = ProteinTermMatrix(ids, space(), sp.csr_matrix(truth), "labels")  # float "labels": MSE metric only
    log = []
    ws = WeightedSum.from_scores([A, B], Y, ontology=ONT, metric=mse_metric(log))
    # truth = alpha*A + (1-alpha)*B exactly, so MSE is 0 only at the planted alpha of each aspect
    assert ws.alphas == {"biological_process": 0.45, "molecular_function": 0.6}
    assert 0.6 in DEEPGOPLUS_GRID and 0.45 in DEEPGOPLUS_GRID
    out = ws.combine([A, B])
    assert np.allclose(dense(out), truth, atol=1e-6)
    assert out.matrix.dtype == np.float32 and out.matrix.max() <= 1
    assert len(ws.search["molecular_function"]) == len(DEEPGOPLUS_GRID)


def test_weighted_sum_formula_by_hand():
    # alpha = .5 for MF, .25 for BP. DiamondScore row (A) = [.8 0 0 .4 0] ; second component (B) = [.2 .6 0 0 .8]
    # T1: .5*.8 + .5*.2 = .5 ; T2: .5*0 + .5*.6 = .3 ; T3: 0 ; T4: .25*.4 + .75*0 = .1 ; T5: .25*0 + .75*.8 = .6
    ids = ["p"]
    A = ProteinTermMatrix(ids, space(), sp.csr_matrix([[0.8, 0, 0, 0.4, 0]]), "scores")
    B = ProteinTermMatrix(ids, space(), sp.csr_matrix([[0.2, 0.6, 0, 0, 0.8]]), "scores")
    ws = WeightedSum(ontology=ONT, alpha={"molecular_function": 0.5, "biological_process": 0.25})
    ws._fit_weights([A, B], A)
    assert np.allclose(dense(ws.combine([A, B])), [[0.5, 0.3, 0, 0.1, 0.6]], atol=1e-7)
    # min_score_second drops B entries below the cut-off before combining (DeepGOPlus main.py: 0.01)
    ws2 = WeightedSum(ontology=ONT, alpha=0.5, min_score_second=0.7)
    ws2._fit_weights([A, B], A)
    # B keeps only T5 .8 -> T1 = .5*.8 = .4, T5 = .5*.8 = .4
    assert np.allclose(dense(ws2.combine([A, B])), [[0.4, 0, 0, 0.2, 0.4]], atol=1e-7)


def test_combiners_never_read_test_data():
    a, b, truth = planted(0.5, 0.5, n=2 * N)
    ids = [f"p{i}" for i in range(2 * N)]
    train_ids, valid_ids, test_ids = ids[:20], ids[20:20 + N], ids[20 + N:]
    ta = {p: a[i] for i, p in enumerate(ids)}
    tb = {p: b[i] for i, p in enumerate(ids)}
    ca, cb = Fixed(ta, "a"), Fixed(tb, "b")
    labels = ProteinTermMatrix(train_ids, space(), sp.csr_matrix((20, 5), dtype=np.float32), "labels")
    yv = ProteinTermMatrix(valid_ids, space(), sp.csr_matrix(truth[20:20 + N]), "labels")
    seen = []
    ws = WeightedSum([ca, cb], ontology=ONT, metric=mse_metric(seen))
    ws.fit(pset(train_ids), labels, pset(valid_ids), yv)
    assert seen and all(set(s) <= set(valid_ids) for s in seen)  # the metric only ever sees validation proteins
    n_seen = len(seen)
    assert all(set(c.predict_ids[0]) == set(valid_ids) for c in (ca, cb))  # components predicted valid only
    out = ws.predict(pset(test_ids))
    assert len(seen) == n_seen, "predict must not evaluate the metric"
    assert list(out.proteins) == test_ids
    assert set(ca.fit_calls[0][0]) == set(train_ids) and all(set(c[0]) <= set(train_ids) for c in ca.fit_calls)
    # components were fitted before the weights; prefitted components are left alone
    ca2 = Fixed(ta)
    WeightedSum([ca2, Fixed(tb)], ontology=ONT, metric=mse_metric([]), fit_components=False).fit(
        pset(train_ids), labels, pset(valid_ids), yv)
    assert ca2.fit_calls == []
    # fitting without validation data is refused
    with pytest.raises(ValueError):
        WeightedSum([ca, cb], ontology=ONT, metric=mse_metric([])).fit(pset(train_ids), labels)


def test_weighted_sum_union_of_term_spaces():
    # components with different term lists: result is on the union, absent = 0
    sa = ProteinTermMatrix(["p"], space(["T1", "T2"]), sp.csr_matrix([[1.0, 0.0]]), "scores")
    sb = ProteinTermMatrix(["p"], space(["T2", "T4"]), sp.csr_matrix([[0.5, 1.0]]), "scores")
    ws = WeightedSum(ontology=ONT, alpha=0.5)
    ws._fit_weights([sa, sb], sa)
    out = ws.combine([sa, sb])
    assert list(out.terms.terms) == ["T1", "T2", "T4"]
    assert np.allclose(dense(out), [[0.5, 0.25, 0.5]])


def test_logistic_stack_matches_sklearn_and_planted():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    n = 6000
    s1, s2 = rng.uniform(0, 1, (n, 5)), rng.uniform(0, 1, (n, 5))
    s1[:, 3:] = s2[:, 3:] = 0  # MF only
    z = 3.0 * s1 + 1.0 * s2 - 2.0
    y = (rng.uniform(size=z.shape) < 1 / (1 + np.exp(-z))).astype(np.float32)
    y[:, 3:] = 0
    ids = [f"p{i}" for i in range(n)]
    mk = lambda x, k="scores": ProteinTermMatrix(ids, space(), sp.csr_matrix(x.astype(np.float32)), k)
    st = LogisticStack.from_scores([mk(s1), mk(s2)], mk(y, "labels"), ontology=ONT, l2=1.0)
    w = st.models["molecular_function"]
    # oracle: sklearn L2 logistic regression with C = 1/l2 on the same candidate pairs (scores are float32 here)
    mf = np.flatnonzero(np.asarray((mk(s1).matrix + mk(s2).matrix).sum(axis=0)).ravel() > 0)
    X = np.stack([mk(s1).matrix.toarray()[:, mf].ravel(), mk(s2).matrix.toarray()[:, mf].ravel()], 1)
    yy = mk(y, "labels").matrix.toarray()[:, mf].ravel()
    ref = sk.LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(X, yy)
    assert np.allclose(w[:2], ref.coef_[0], atol=2e-3) and abs(w[2] - ref.intercept_[0]) < 2e-3
    assert np.allclose(w[:2], [3.0, 1.0], atol=0.35) and abs(w[2] + 2.0) < 0.2  # planted (n pairs = 18000)
    out = st.combine([mk(s1), mk(s2)])
    assert out.matrix[:, 3:].nnz == 0 and out.matrix.max() <= 1 and out.matrix.dtype == np.float32
    assert resolve("combiner", "logistic_stack") is LogisticStack


def test_gbdt_stack_learns_interaction():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    n = 3000
    s1, s2 = rng.uniform(0, 1, (n, 5)), rng.uniform(0, 1, (n, 5))
    y = ((s1 > 0.5) & (s2 > 0.5)).astype(np.float32)  # an AND no linear model can fit
    ids = [f"p{i}" for i in range(n)]
    mk = lambda x, k="scores": ProteinTermMatrix(ids, space(), sp.csr_matrix(x.astype(np.float32)), k)
    gb = GBDTStack.from_scores([mk(s1), mk(s2)], mk(y, "labels"), ontology=ONT, n_estimators=60, n_jobs=1)
    lg = LogisticStack.from_scores([mk(s1), mk(s2)], mk(y, "labels"), ontology=ONT)

    def acc(m):
        return float(np.mean((m.matrix.toarray() > 0.5) == (y > 0.5)))

    g, l = acc(gb.combine([mk(s1), mk(s2)])), acc(lg.combine([mk(s1), mk(s2)]))
    assert g > 0.95 and g > l + 0.05
    assert resolve("combiner", "gbdt_stack") is GBDTStack
