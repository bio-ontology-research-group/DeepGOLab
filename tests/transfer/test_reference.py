"""Rust aggregation vs a slow pure-Python reference (dict based, written independently from the Rust code)."""
import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from deepgolab._core import transfer as core
from deepgolab.hits import HitTable
from deepgolab.predictors import AlignmentTransfer
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace
from transfer_standin import RELEASE

N_Q, N_T, N_TERMS, N_HITS = 200, 300, 40, 10_000


def make(seed=0):
    rng = np.random.default_rng(seed)
    labels = sp.random(N_T, N_TERMS, density=0.08, random_state=seed, format="csr", dtype=np.float32)
    labels.data[:] = 1.0
    q = rng.integers(-1, N_Q, N_HITS).astype(np.int32)  # -1 = query not requested
    t = rng.integers(-3, N_T + 2, N_HITS).astype(np.int32)  # <0 or >= N_T: not a training protein
    w = np.round(rng.uniform(0, 500, N_HITS), 1).astype(np.float32)
    w[rng.random(N_HITS) < 0.02] = 0.0
    return labels, q, t, w


def reference(labels, q, t, w, norm, dup, top_k):
    """Dictionary implementation of the definitions in docs/predictors.md."""
    per_q: dict[int, list[tuple[int, float]]] = {}
    for qi, ti, wi in zip(q.tolist(), t.tolist(), w.tolist()):
        if qi < 0 or ti < 0 or ti >= N_T:
            continue
        per_q.setdefault(qi, []).append((ti, wi))
    lab = labels.toarray()
    out = np.zeros((N_Q, N_TERMS))
    for qi, hits in per_q.items():
        if dup != "keep":
            merged: dict[int, float] = {}
            for ti, wi in hits:  # input order
                if ti not in merged or dup == "last":
                    merged[ti] = wi
                elif dup == "max":
                    merged[ti] = max(merged[ti], wi)
                else:
                    merged[ti] += wi
            hits = list(merged.items())
        if top_k:
            hits = sorted(hits, key=lambda h: (-h[1], h[0]))[:top_k]
        total, mx, n = sum(h[1] for h in hits), max(h[1] for h in hits), len(hits)
        denom = {"sum_over_weight_sum": total, "sum_over_count": n, "max": 1.0, "max_over_max": mx}[norm]
        if denom <= 0:
            continue
        for f in range(N_TERMS):
            vals = [wi for ti, wi in hits if lab[ti, f] > 0]
            if not vals:
                continue
            v = sum(vals) if norm.startswith("sum") else max(vals)
            out[qi, f] = min(v / denom, 1.0)  # duplicates merged with 'sum' can exceed 1: clamped
    return out


@pytest.mark.parametrize("norm", ["sum_over_weight_sum", "sum_over_count", "max", "max_over_max"])
@pytest.mark.parametrize("dup,top_k", [("keep", 0), ("last", 0), ("max", 7), ("sum", 3)])
def test_rust_matches_reference(norm, dup, top_k):
    labels, q, t, w = make(seed=len(norm) * 10 + len(dup))
    if norm in ("max", "sum_over_count"):
        w = (w / 500.0).astype(np.float32)  # these norms need weights in [0, 1]
    indptr, indices, data, stats = core.aggregate(N_Q, q, t, w, labels.indptr.astype(np.int64),
                                                 labels.indices.astype(np.int32), N_TERMS, norm, dup, top_k)
    got = sp.csr_matrix((data, indices, indptr), shape=(N_Q, N_TERMS)).toarray()
    exp = reference(labels, q, t, w, norm, dup, top_k)
    assert np.abs(got - exp).max() < 1e-6
    assert stats["n_hits"] == N_HITS
    assert stats["ignored_query"] == int((q < 0).sum())
    assert stats["ignored_target"] == int(((t < 0) | (t >= N_T))[q >= 0].sum())
    assert got.min() >= 0 and got.max() <= 1.0 and data.dtype == np.float32


def test_end_to_end_table_matches_reference():
    """HitTable (strings) -> AlignmentTransfer -> matrix equals the reference on the same hits."""
    labels, q, t, w = make(seed=7)
    rng = np.random.default_rng(1)
    ok = (q >= 0) & (t >= 0) & (t < N_T)
    q, t, w = q[ok], t[ok], w[ok]
    pident = rng.uniform(20, 100, len(q)).astype(np.float32)
    qids = [f"q{i}" for i in range(N_Q)]
    tids = [f"t{i}" for i in range(N_T)]
    df = pl.DataFrame({"query": [qids[i] for i in q], "target": [tids[i] for i in t], "pident": pident,
                       "bitscore": w, "evalue": np.full(len(q), 1e-10)})
    # extra rows: unknown query (not requested) and a non-training target
    df = pl.concat([df, pl.DataFrame({"query": ["zz", "q0"], "target": ["t0", "nope"], "pident": np.array([50.0, 50.0], dtype=np.float32),
                                      "bitscore": np.array([10.0, 10.0], dtype=np.float32), "evalue": [1e-9, 1e-9]})])
    terms = TermSpace(RELEASE, np.array([f"G{i}" for i in range(N_TERMS)], dtype=object))
    lab = ProteinTermMatrix(np.array(tids, dtype=object), terms, labels, kind="labels")
    train = ProteinSet(tids)
    test = ProteinSet(qids, {"hits:diamond": HitTable(df)})
    for score, norm, wt, dup in [
        ("bitscore_weighted", "sum_over_weight_sum", w, "last"),
        ("max_identity", "max", pident / 100.0, "max"),
        ("max_bitscore_norm", "max_over_max", w, "max"),
    ]:
        p = AlignmentTransfer(score=score, max_evalue=None).fit(train, lab).predict(test)
        exp = reference(labels, q, t, wt.astype(np.float32), norm, dup, 0)
        assert np.abs(p.matrix.toarray() - exp).max() < 1e-6, score
        assert p.meta["hits_ignored_non_training_target"] == 1
        # the view already removes the hits of the unrequested query "zz"
        assert p.meta["hits_in_view"] == len(q) + 1


def test_weights_above_one_rejected_for_max_norm():
    labels, q, t, w = make()
    with pytest.raises(ValueError):
        core.aggregate(N_Q, q, t, w, labels.indptr.astype(np.int64), labels.indices.astype(np.int32), N_TERMS, "max")
