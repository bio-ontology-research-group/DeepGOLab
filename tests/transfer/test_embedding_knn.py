import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.predictors import EmbeddingKNN
from deepgolab.predictors.knn import knn_search
from deepgolab.types import ProteinTermMatrix, TermSpace
from transfer_standin import RELEASE, ArrayView, dense, pset, read_labels

# hand example. Query q=(0,1); training embeddings and Euclidean distances to q:
#   t1=(0,0) d=1 {T1,T2} | t2=(0,5) d=4 {T1,T3} | t3=(3,1) d=3 {T4} | t4=(0,-1) d=2 {T4,T5}
BASE = np.array([[0, 0], [0, 5], [3, 1], [0, -1]], dtype=np.float32)
Q = np.array([[0, 1]], dtype=np.float32)


def run(base=BASE, q=Q, ids=("t1", "t2", "t3", "t4"), labels=None, **kw):
    labels = labels or read_labels()
    train = pset(list(ids), **{"embedding:x": ArrayView(ids, base)})
    test = pset(["q"], **{"embedding:x": ArrayView(["q"], q)})
    return EmbeddingKNN(view="embedding:x", **kw).fit(train, labels).predict(test)


def test_gopredsim_reliability_index():
    # k=1: nearest is t1 (d=1): RI = (1/1) * 0.5/(0.5+1) = 1/3 for T1, T2
    p = run(k=1)
    assert np.allclose(dense(p)[0], [1 / 3, 1 / 3, 0, 0, 0], atol=1e-7)
    # k=2: neighbours t1 (d=1), t4 (d=2): RI = (1/2) * 0.5/(0.5+d): T1,T2 = .5*(1/3) = 1/6 ; T4,T5 = .5*(.5/2.5) = .1
    p = run(k=2)
    assert np.allclose(dense(p)[0], [1 / 6, 1 / 6, 0, 0.1, 0.1], atol=1e-7)


def test_other_weightings_by_hand():
    # uniform k=2: each neighbour votes 1, divided by 2
    assert np.allclose(dense(run(k=2, weighting="uniform"))[0], [0.5, 0.5, 0, 0.5, 0.5])
    # similarity w=1/(1+d): t1 .5, t4 1/3, sum 5/6: T1 = .5/(5/6) = .6, T4 = (1/3)/(5/6) = .4
    assert np.allclose(dense(run(k=2, weighting="similarity"))[0], [0.6, 0.6, 0, 0.4, 0.4], atol=1e-7)
    # max of 0.5/(0.5+d): T1 = .5/1.5 = 1/3, T4 = .5/2.5 = .2
    assert np.allclose(dense(run(k=2, weighting="max"))[0], [1 / 3, 1 / 3, 0, 0.2, 0.2], atol=1e-7)


def test_ties_at_kth_distance_are_included():
    # t5 duplicates t4 (d=2). k=2 -> t1 and, tied at the 2nd place, t4 and t5: k_eff = 3 (goPredSim Methods)
    base = np.vstack([BASE, [[0, -1]]]).astype(np.float32)
    labels = read_labels()
    lab5 = ProteinTermMatrix.from_triples(
        ["t1", "t2", "t3", "t4", "t5"], labels.terms,
        [*labels.triples(), ("t5", "T5", 1.0)], kind="labels")
    p = run(base=base, ids=("t1", "t2", "t3", "t4", "t5"), labels=lab5, k=2)
    # divide by 3: T1,T2 = (1/3)*(.5/1.5) = 1/9 ; T4 = (1/3)*(.5/2.5) = 1/15 (t4 only); T5 = 2/15 (t4 and t5)
    assert np.allclose(dense(p)[0], [1 / 9, 1 / 9, 0, 1 / 15, 2 / 15], atol=1e-7)
    p = run(base=base, ids=("t1", "t2", "t3", "t4", "t5"), labels=lab5, k=2, include_ties=False)
    assert np.allclose(dense(p)[0], [1 / 6, 1 / 6, 0, 0.1, 0.1], atol=1e-7)  # t4 wins the tie (lower index)


def test_cosine_distance_by_hand():
    # q=(1,0): t1=(2,0) cos 1 -> d 0 ; t2=(0,3) cos 0 -> d 1 ; t3=(-1,0) cos -1 -> d 2 ; k=1 -> t1, RI = 0.5/0.5 = 1
    base = np.array([[2, 0], [0, 3], [-1, 0], [1, 1]], dtype=np.float32)
    p = run(base=base, q=np.array([[1, 0]], dtype=np.float32), k=1, metric="cosine")
    assert np.allclose(dense(p)[0], [1, 1, 0, 0, 0])
    _row, col, d = knn_search(np.array([[1, 0]], dtype=np.float32), base, 4, "cosine")
    assert np.allclose(d, [0, 1 - 1 / np.sqrt(2), 1, 2], atol=1e-6) and list(col) == [0, 3, 1, 2]


def brute(q, base, k, metric, ties):
    q, base = q.astype(np.float64), base.astype(np.float64)
    if metric == "cosine":
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        base = base / np.linalg.norm(base, axis=1, keepdims=True)
        D = 1 - q @ base.T
    else:
        D = np.sqrt(((q[:, None, :] - base[None, :, :]) ** 2).sum(-1))
    out = []
    for i in range(len(q)):
        o = np.lexsort((np.arange(len(base)), D[i]))
        kth = D[i, o[k - 1]]
        sel = o[: k] if not ties else np.flatnonzero(D[i] <= kth + 1e-12)
        out.append({int(j): float(D[i, j]) for j in sel})
    return out


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("k", [1, 5, 17])
def test_knn_search_matches_brute_force(metric, k):
    rng = np.random.default_rng(k)
    base = rng.normal(size=(500, 16)).astype(np.float32)
    q = rng.normal(size=(60, 16)).astype(np.float32)
    row, col, d = knn_search(q, base, k, metric, query_block=7, base_block=64)
    exp = brute(q, base, k, metric, ties=False)
    got = [{} for _ in range(len(q))]
    for r, c, x in zip(row, col, d):
        got[r][int(c)] = float(x)
    for g, e in zip(got, exp):
        assert set(g) == set(e)
        assert all(abs(g[j] - e[j]) < 1e-5 for j in g)


@pytest.mark.parametrize("weighting,norm", [("gopredsim", "ri"), ("uniform", "u")])
def test_predict_matches_brute_force_scores(weighting, norm):
    rng = np.random.default_rng(3)
    n, k, nt = 400, 6, 30
    base = rng.normal(size=(n, 12)).astype(np.float32)
    q = rng.normal(size=(40, 12)).astype(np.float32)
    lab = sp.random(n, nt, density=0.1, random_state=1, format="csr", dtype=np.float32)
    lab.data[:] = 1
    terms = TermSpace(RELEASE, np.array([f"G{i}" for i in range(nt)], dtype=object))
    ids = [f"p{i}" for i in range(n)]
    labels = ProteinTermMatrix(np.array(ids, dtype=object), terms, lab, kind="labels")
    train = pset(ids, **{"embedding:x": ArrayView(ids, base)})
    qids = [f"q{i}" for i in range(len(q))]
    test = pset(qids, **{"embedding:x": ArrayView(qids, q)})
    p = EmbeddingKNN(view="embedding:x", k=k, weighting=weighting, query_block=9, base_block=50).fit(train, labels).predict(test)
    L = lab.toarray()
    exp = np.zeros((len(q), nt))
    for i, nb in enumerate(brute(q, base, k, "euclidean", ties=True)):
        for j, dist in nb.items():
            w = 0.5 / (0.5 + dist) if weighting == "gopredsim" else 1.0
            exp[i] += w * L[j] / len(nb)  # divide by the number of neighbours incl. ties
    assert np.abs(dense(p) - exp).max() < 1e-6
    assert p.matrix.dtype == np.float32 and p.matrix.max() <= 1.0


def test_exclude_self():
    base = np.array([[0, 0], [1, 0], [5, 5]], dtype=np.float32)
    ids = ["t1", "t2", "t3"]
    labels = ProteinTermMatrix.from_triples(ids, read_labels().terms, [("t1", "T1", 1), ("t2", "T2", 1), ("t3", "T4", 1)], kind="labels")
    train = pset(ids, **{"embedding:x": ArrayView(ids, base)})
    test = pset(["t1"], **{"embedding:x": ArrayView(["t1"], base[:1])})
    a = EmbeddingKNN(view="embedding:x", k=1).fit(train, labels).predict(test)
    assert np.allclose(dense(a)[0], [1, 0, 0, 0, 0])  # itself, d=0, RI=1
    b = EmbeddingKNN(view="embedding:x", k=1, exclude_self=True).fit(train, labels).predict(test)
    assert np.allclose(dense(b)[0], [0, 1 / 3, 0, 0, 0])  # t2, d=1: .5/1.5


def test_save_load(tmp_path):
    ids = ["t1", "t2", "t3", "t4"]
    m = EmbeddingKNN(view="embedding:x", k=2).fit(pset(ids, **{"embedding:x": ArrayView(ids, BASE)}), read_labels())
    m.save(tmp_path / "e")
    p = EmbeddingKNN.load(tmp_path / "e").predict(pset(["q"], **{"embedding:x": ArrayView(["q"], Q)}))
    assert np.allclose(dense(p)[0], [1 / 6, 1 / 6, 0, 0.1, 0.1], atol=1e-7)


def test_torch_and_faiss_backends_if_installed():
    rng = np.random.default_rng(0)
    base, q = rng.normal(size=(300, 8)).astype(np.float32), rng.normal(size=(20, 8)).astype(np.float32)
    ref = knn_search(q, base, 5)
    for be in ("torch", "faiss"):
        try:
            got = knn_search(q, base, 5, backend=be)
        except ImportError:
            continue
        assert np.array_equal(ref[1], got[1]) and np.allclose(ref[2], got[2], atol=1e-4)
