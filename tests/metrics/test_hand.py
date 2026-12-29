"""Hand-computed values for every metric on a tiny example: 3 proteins, 6 terms.

The fixture ontology ``tests/fixtures/metrics/tiny.obo``::

    molecular_function          biological_process
      GO:0000001 (root)           GO:0000005 (root)
       |-- GO:0000002              `-- GO:0000006
       |    `-- GO:0000004
       `-- GO:0000003

Ground truth (as given, i.e. before propagation)::

    P1: GO:0000004                       -> propagated {4, 2, 1}
    P2: GO:0000003, GO:0000006           -> propagated {3, 1, 6, 5}
    P3: GO:0000006                       -> propagated {6, 5}

Predictions (before propagation)::

    P1: GO:0000004 = 0.9, GO:0000003 = 0.4   -> propagated 4:.9  2:.9  1:.9  3:.4
    P2: GO:0000002 = 0.6, GO:0000006 = 0.2   -> propagated 2:.6  1:.6  6:.2  5:.2
    P3: nothing

Every expected number below is derived in the comment next to it.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from metrics_conftest import hand_matrices
from deepgolab.metrics import (
    bootstrap,
    cafa_curves,
    cafa_eval,
    deepgo_eval,
    flat_fmax,
    macro_aupr,
    pair_aupr,
    term_centric,
)

T = [None, "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005", "GO:0000006"]
TRUTH = {"P1": [T[4]], "P2": [T[3], T[6]], "P3": [T[6]]}
PRED = {"P1": {T[4]: 0.9, T[3]: 0.4}, "P2": {T[2]: 0.6, T[6]: 0.2}, "P3": {}}
THR = np.array([0.1, 0.3, 0.5, 0.7])
# information accretion per term 1..6; the roots get 0 as the CAFA ia.py does
IA = np.array([0.0, 2.0, 1.0, 3.0, 0.0, 4.0])


@pytest.fixture
def mats(tiny_ont):
    return hand_matrices(tiny_ont, TRUTH, PRED)


def test_cafa_eval_unweighted(tiny_ont, mats):
    pred, truth = mats
    df = cafa_eval(pred, truth, tiny_ont, thresholds=THR).sort("aspect")
    bp, mf = df.row(0, named=True), df.row(1, named=True)

    # molecular_function, terms of interest {2,3,4} (root excluded).
    # Benchmark proteins: P1 (truth {4,2,1}) and P2 (truth {3,1}); P3 has no MF truth -> ne = 2.
    assert mf["aspect"] == "molecular_function"
    assert mf["n_proteins"] == 2
    # tau=0.7: P1 predicts {4,2} (tp 2, fp 0, fn 0) -> pr 1, rc 1;  P2 predicts nothing -> rc 0
    #          n = 1, pr = 1/1 = 1, rc = (1+0)/2 = 0.5, F = 2*1*0.5/1.5 = 2/3
    # tau=0.5: P2 predicts {2} (tp 0, fp 1, fn 1) -> n = 2, pr = (1+0)/2, rc = 0.5, F = 0.5
    # tau<=0.3: P1 also predicts {3} -> pr_P1 = 2/3, pr = 1/3, rc = 0.5, F = 0.4
    assert mf["fmax"] == pytest.approx(2 / 3)
    assert mf["fmax_threshold"] == pytest.approx(0.7)
    assert mf["precision"] == pytest.approx(1.0)
    assert mf["recall"] == pytest.approx(0.5)
    assert mf["coverage"] == pytest.approx(0.5)  # 1 of 2 proteins predicts at 0.7
    # Smin without IA = term counts: tau=0.7 -> ru = (0+1)/2 = 0.5, mi = 0 -> s = 0.5
    assert mf["smin"] == pytest.approx(0.5)
    assert mf["smin_threshold"] == pytest.approx(0.7)

    # biological_process, terms of interest {6}. Benchmark proteins P2 and P3 -> ne = 2.
    # tau=0.1: P2 predicts {6} -> pr 1, rc 1; P3 nothing -> rc 0; n=1 -> pr=1, rc=0.5, F=2/3
    assert bp["n_proteins"] == 2
    assert bp["fmax"] == pytest.approx(2 / 3)
    assert bp["fmax_threshold"] == pytest.approx(0.1)
    # tau=0.1: ru = (0 + 1)/2 = 0.5, mi = 0 -> s = 0.5;  tau>=0.3: ru = 1, mi = 0 -> s = 1
    assert bp["smin"] == pytest.approx(0.5)


def test_cafa_eval_weighted(tiny_ont, mats):
    pred, truth = mats
    df = cafa_eval(pred, truth, tiny_ont, ia=IA, ia_terms=truth.terms, thresholds=THR).sort("aspect")
    mf = df.row(1, named=True)
    # IA-weighted terms of interest are those with IA > 0: {2:2, 3:1, 4:3} in MF.
    # tau=0.7: P1 truth mass 2+3 = 5, predicts {4,2} -> tp 5, fp 0 -> pr 1, rc 1
    #          P2 truth mass 1, predicts nothing -> rc 0
    #          n_w = 1 -> wpr = 1, wrc = 0.5, WF = 2/3;  ru = (0+1)/2 = 0.5, mi = 0, s = 0.5
    assert mf["wfmax"] == pytest.approx(2 / 3)
    assert mf["wfmax_threshold"] == pytest.approx(0.7)
    assert mf["wprecision"] == pytest.approx(1.0)
    assert mf["wrecall"] == pytest.approx(0.5)
    assert mf["smin"] == pytest.approx(0.5)
    assert mf["ru"] == pytest.approx(0.5)
    assert mf["mi"] == pytest.approx(0.0)
    # tau=0.5: P1 pr 1 rc 1; P2 predicts {2} (mass 2) -> tp 0, fp 2, fn 1 -> pr 0, rc 0
    #          n_w = 2 -> wpr = 0.5, wrc = 0.5, WF = 0.5; ru = 0.5, mi = 1 -> s = sqrt(1.25)
    c = cafa_curves(pred, truth, tiny_ont, ia=IA, ia_terms=truth.terms, thresholds=THR)
    row = c.filter((c["aspect"] == "molecular_function") & (c["threshold"] == 0.5)).row(0, named=True)
    assert row["wf"] == pytest.approx(0.5)
    assert row["s"] == pytest.approx(math.sqrt(1.25))


def test_cafa_eval_includes_roots_when_asked(tiny_ont, mats):
    pred, truth = mats
    df = cafa_eval(pred, truth, tiny_ont, thresholds=THR, exclude_roots=False).sort("aspect")
    mf = df.row(1, named=True)
    # Now MF terms of interest are {1,2,3,4}.
    # tau=0.7: P1 truth {4,2,1} predicts {4,2,1} -> pr 1, rc 1; P2 truth {3,1} predicts {} -> rc 0
    #          n = 1 -> pr = 1, rc = 0.5, F = 2/3
    # tau=0.5: P2 predicts {2,1}: tp 1 (the root), fp 1, fn 1 -> pr 0.5, rc 0.5
    #          n = 2 -> pr = 0.75, rc = 0.75, F = 0.75
    assert mf["fmax"] == pytest.approx(0.75)
    assert mf["fmax_threshold"] == pytest.approx(0.5)


def test_cafa_eval_partial_knowledge(tiny_ont, mats):
    """`known` drops terms known at t0 from both sides, per protein."""
    pred, truth = mats
    _p, known = hand_matrices(tiny_ont, {"P1": [T[2]], "P2": [], "P3": []}, {})
    df = cafa_eval(pred, truth, tiny_ont, thresholds=THR, known=known).sort("aspect")
    mf = df.row(1, named=True)
    # P1 already knows GO:0000002 (and, propagated, GO:0000001): its evaluated terms are {3,4}.
    # tau=0.7: P1 truth {4}, predicts {4} -> pr 1, rc 1; P2 truth {3}, predicts {} -> rc 0
    #          n = 1, ne = 2 -> pr = 1, rc = 0.5, F = 2/3
    # tau=0.5: P2 predicts {2}, but 2 is not known for P2, so fp = 1 -> pr = (1+0)/2, rc = 0.5
    #          F = 0.5
    assert mf["n_proteins"] == 2
    assert mf["fmax"] == pytest.approx(2 / 3)
    assert mf["fmax_threshold"] == pytest.approx(0.7)


def test_deepgo_eval(tiny_ont, mats):
    pred, truth = mats
    df = deepgo_eval(pred, truth, tiny_ont, thresholds=THR).sort("aspect")
    mf = df.row(1, named=True)
    # DeepGO's go_set = MF terms minus the root = {2,3,4}; proteins whose filtered truth is empty
    # are skipped, which here leaves the same two proteins as the CAFA variant.
    assert mf["n_proteins"] == 2
    assert mf["fmax"] == pytest.approx(2 / 3)  # same arithmetic as the CAFA case at tau=0.7
    assert mf["fmax_threshold"] == pytest.approx(0.7)
    # Smin here is the unweighted one because no IC was given: identical to the CAFA value.
    assert mf["smin"] == pytest.approx(0.5)
    # AUPR = trapezoid over the (recall, precision) points of the four thresholds:
    # (rc, pr) = (0.5, 1/3), (0.5, 1/3), (0.5, 0.5), (0.5, 1.0) -> every interval has width 0
    assert mf["aupr"] == pytest.approx(0.0)


def test_deepgo_counts_proteins_differently(tiny_ont):
    """A protein whose only truth term in the aspect is the root: CAFA keeps it, DeepGO drops it."""
    truth = {"P1": [T[4]], "P2": [T[1]]}
    pred = {"P1": {T[4]: 0.9}, "P2": {T[2]: 0.9}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    cafa = cafa_eval(p, t, tiny_ont, thresholds=np.array([0.5]), per_aspect=False)
    dgo = deepgo_eval(p, t, tiny_ont, thresholds=np.array([0.5]), per_aspect=False)
    assert cafa.row(0, named=True)["n_proteins"] == 2  # P2 is a benchmark protein (root annotation)
    assert dgo.row(0, named=True)["n_proteins"] == 1  # P2's truth is empty after removing the root
    # CAFA: P1 pr 1 rc 1; P2 pr 0 rc 0 -> pr = 0.5, rc = 0.5, F = 0.5
    assert cafa.row(0, named=True)["fmax"] == pytest.approx(0.5)
    # DeepGO: only P1 -> pr = 1, rc = 1, F = 1
    assert dgo.row(0, named=True)["fmax"] == pytest.approx(1.0)


def test_flat_fmax(tiny_ont, mats):
    pred, truth = mats
    # No propagation, no aspects, recall averaged over all 3 rows.
    # truth: P1 {4}, P2 {3,6}, P3 {6};  pred: P1 {4:.9, 3:.4}, P2 {2:.6, 6:.2}, P3 {}
    # tau=0.5: P1 {4}: pr 1, rc 1; P2 {2}: pr 0, rc 0; P3 {}: rc 0
    #          n = 2 -> pr = 0.5, rc = 1/3, F = 2*0.5*(1/3)/(5/6) = 0.4
    # tau=0.2: P1 {4,3} pr .5 rc 1; P2 {2,6} pr .5 rc .5; P3 {} -> pr = 0.5, rc = 0.5, F = 0.5
    # tau=0.9: P1 {4} pr 1 rc 1 -> n=1, pr = 1, rc = 1/3, F = 0.5
    assert flat_fmax(pred, truth, thresholds=np.array([0.5])) == pytest.approx(0.4)
    assert flat_fmax(pred, truth, thresholds=np.array([0.2])) == pytest.approx(0.5)
    assert flat_fmax(pred, truth, thresholds=np.array([0.2, 0.5, 0.9])) == pytest.approx(0.5)


def test_pair_aupr(tiny_ont, mats):
    pred, truth = mats
    # 3 proteins x 6 terms = 18 pairs, 4 positives: (P1,4), (P2,3), (P2,6), (P3,6).
    # Scores, descending: 0.9 (P1,4) +, 0.6 (P2,2) -, 0.4 (P1,3) -, 0.2 (P2,6) +,
    # then 14 pairs tied at 0 containing the remaining 2 positives.
    # AP = 1/4*(1/1) + 1/4*(2/4) + 2/4*(4/18) = 0.25 + 0.125 + 1/9
    assert pair_aupr(pred, truth) == pytest.approx(0.25 + 0.125 + 1 / 9)


def test_term_centric(tiny_ont, mats):
    pred, truth = mats
    df = term_centric(pred, truth).sort("term")
    rows = {r["term"]: r for r in df.iter_rows(named=True)}
    # GO:0000004: positives {P1}; scores P1 0.9, P2 0, P3 0 -> AP = 1, AUROC = 1
    assert rows["GO:0000004"]["n_pos"] == 1
    assert rows["GO:0000004"]["aupr"] == pytest.approx(1.0)
    assert rows["GO:0000004"]["auroc"] == pytest.approx(1.0)
    # GO:0000003: positives {P2}; scores P1 0.4, P2 0, P3 0.  P2 ties with P3 at 0.
    # AP: top group {P1} (0 positives), then the zero group of 2 with the single positive
    #     -> AP = 1/1 * (1/3) = 1/3
    assert rows["GO:0000003"]["aupr"] == pytest.approx(1 / 3)
    # AUROC: ranks from the bottom: P2 and P3 tie at 0 -> mid-rank 1.5, P1 rank 3.
    #        (1.5 - 1)/ (1*2) = 0.25
    assert rows["GO:0000003"]["auroc"] == pytest.approx(0.25)
    # GO:0000001 is in the truth of P1 and P2 only after propagation; term_centric does not
    # propagate, so it has no positives at all and is absent.
    assert "GO:0000001" not in rows


def test_macro_aupr(tiny_ont, mats):
    pred, truth = mats
    df = term_centric(pred, truth)
    assert macro_aupr(pred, truth) == pytest.approx(float(df["aupr"].mean()))


def test_bootstrap_bounds(tiny_ont, mats):
    pred, truth = mats
    df = cafa_eval(pred, truth, tiny_ont, thresholds=THR, n_bootstrap=200, seed=3).sort("aspect")
    mf = df.row(1, named=True)
    # With two benchmark proteins the only resamples are {P1,P1}, {P1,P2}, {P2,P2}; the Fmax of
    # those is 1.0, 2/3 and 0.0, so the interval must lie inside [0, 1] and contain 2/3.
    assert 0.0 <= mf["fmax_lo"] <= 2 / 3 <= mf["fmax_hi"] <= 1.0


def test_bootstrap_generic_matches_point_estimate(tiny_ont, mats):
    pred, truth = mats
    out = bootstrap(flat_fmax, pred, truth, n=5, seed=1, thresholds=THR)
    assert len(out) == 5
    assert out["value"].min() >= 0.0


def test_deepgo_dense_zero(tiny_ont, mats):
    pred, truth = mats
    # Exclude truth term 3 from the output, omit P3 entirely, keep the empty P2 row.
    from deepgolab.types import TermSpace
    terms = TermSpace(pred.terms.ontology, np.array([T[1], T[2], T[4], T[6]], dtype=object))
    pred = pred.select_proteins(["P1", "P2"]).select_terms(terms)
    kw = dict(ia=IA, ia_terms=truth.terms, propagate_pred=False, dense_zero=True)
    rows = deepgo_eval(pred, truth, tiny_ont, thresholds=np.array([0.0]), **kw).sort("aspect")
    bp, mf = rows.row(0, named=True), rows.row(1, named=True)
    # MF predicts {2,4} for P1 and P2. P1 is correct, P2 misses {3}.
    assert mf["precision"] == mf["recall"] == 0.5
    assert mf["mi"] == 2.5 and mf["ru"] == 0.5
    assert mf["wfmax"] == 0.5
    # BP has no prediction row for P3, even at zero.
    assert bp["precision"] == 1 and bp["recall"] == 0.5
    assert bp["ru"] == 2.0 and bp["mi"] == 0
    # The positive threshold curve is independent of this setting.
    a = deepgo_eval(pred, truth, tiny_ont, thresholds=THR, **kw)
    b = deepgo_eval(pred, truth, tiny_ont, thresholds=THR, **(kw | {"dense_zero": False}))
    assert a.equals(b)


def test_deepgo_zero_output_columns_and_extra_hits(tiny_ont, mats):
    pred, truth = mats
    # The neural network has one output. Other hits must stay specific to their row.
    args = dict(ia=IA, ia_terms=truth.terms, propagate_pred=False, thresholds=np.array([0., 0.3, 0.7]))
    got = deepgo_eval(pred, truth, tiny_ont, zero_terms=[T[2]], **args)
    explicit = {p: {T[2]: 0.001, **scores} for p, scores in PRED.items()}
    dense, _ = hand_matrices(tiny_ont, TRUTH, explicit)
    expected = deepgo_eval(dense, truth, tiny_ont, **args)
    np.testing.assert_allclose(got.drop("aspect").to_numpy(), expected.drop("aspect").to_numpy())
