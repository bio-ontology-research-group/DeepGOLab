"""Conventions that are easy to get wrong, and the registry contract.

Every expected number here is derived in the comment above it from the definitions in
``docs/metrics.md``; the tiny ontology of ``test_hand`` is reused.
"""
from __future__ import annotations

import numpy as np
import pytest
from metrics_conftest import hand_matrices
from deepgolab.metrics import cafa_curves, cafa_eval, deepgo_eval
from deepgolab.registry import available, resolve
from deepgolab.types import OntologyMismatch, ProteinTermMatrix, TermSpace

T = [None, "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005", "GO:0000006"]


def test_ia_of_never_annotated_terms_is_used(tiny_ont):
    """IA is an input array: terms that are never annotated may have IA > 0 and then count as FP.

    The CAFA ``ia.py`` gives a never-annotated term ``log2(n_parents + 1)`` (a pseudocount), not
    0, so the weighted metrics must not assume that unannotated terms drop out.
    """
    truth = {"P1": [T[2]]}  # nothing is ever annotated with GO:0000003 or GO:0000004
    pred = {"P1": {T[3]: 0.9}}  # a confident prediction of a never-annotated term
    p, t = hand_matrices(tiny_ont, truth, pred)
    ia = np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0])  # only GO:0000002 has IA
    ia_free = np.array([0.0, 2.0, 1.0, 1.0, 0.0, 0.0])  # GO:0000003 also carries IA
    thr = np.array([0.5])

    # with IA(GO:0000003) = 0 the term is outside the weighted term set: no misinformation
    a = cafa_curves(p, t, tiny_ont, ia=ia, ia_terms=t.terms, thresholds=thr)
    row = a.filter(a["aspect"] == "molecular_function").row(0, named=True)
    assert row["mi"] == pytest.approx(0.0)
    assert row["ru"] == pytest.approx(2.0)  # GO:0000002 (mass 2) was missed

    # with IA(GO:0000003) = 1 the same prediction is 1.0 of misinformation
    b = cafa_curves(p, t, tiny_ont, ia=ia_free, ia_terms=t.terms, thresholds=thr)
    row = b.filter(b["aspect"] == "molecular_function").row(0, named=True)
    assert row["mi"] == pytest.approx(1.0)
    assert row["ru"] == pytest.approx(2.0)


def test_proteins_without_predictions_count_in_the_recall_denominator(tiny_ont):
    truth = {"P1": [T[2]], "P2": [T[2]]}
    pred = {"P1": {T[2]: 0.9}}  # P2 has no prediction at all
    p, t = hand_matrices(tiny_ont, truth, pred)
    df = cafa_eval(p, t, tiny_ont, thresholds=np.array([0.5]), per_aspect=False)
    row = df.row(0, named=True)
    assert row["n_proteins"] == 2
    assert row["precision"] == pytest.approx(1.0)  # averaged over the 1 protein that predicts
    assert row["recall"] == pytest.approx(0.5)  # averaged over both benchmark proteins
    assert row["coverage"] == pytest.approx(0.5)


def test_predictions_for_unknown_proteins_are_ignored(tiny_ont):
    truth = {"P1": [T[2]]}
    pred = {"P1": {T[2]: 0.9}, "X9": {T[3]: 0.9}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    t = ProteinTermMatrix(["P1"], t.terms, t.matrix[[0]], "labels")  # truth has only P1
    df = cafa_eval(p, t, tiny_ont, thresholds=np.array([0.5]), per_aspect=False)
    assert df.row(0, named=True)["n_proteins"] == 1
    assert df.row(0, named=True)["fmax"] == pytest.approx(1.0)


def test_terms_of_another_aspect_are_not_false_positives(tiny_ont):
    """A BP prediction may not count as misinformation in MF."""
    truth = {"P1": [T[2], T[6]]}
    pred = {"P1": {T[2]: 0.9, T[3]: 0.9}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    c = cafa_curves(p, t, tiny_ont, thresholds=np.array([0.5]))
    mf = c.filter(c["aspect"] == "molecular_function").row(0, named=True)
    bp = c.filter(c["aspect"] == "biological_process").row(0, named=True)
    assert mf["mi"] == pytest.approx(1.0)  # GO:0000003
    assert bp["mi"] == pytest.approx(0.0)  # the MF prediction is invisible to BP
    assert bp["ru"] == pytest.approx(1.0)  # GO:0000006 was missed


def test_threshold_comparison_is_greater_or_equal(tiny_ont):
    truth = {"P1": [T[2]]}
    pred = {"P1": {T[2]: 0.5}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    at = cafa_eval(p, t, tiny_ont, thresholds=np.array([0.5]), per_aspect=False)
    above = cafa_eval(p, t, tiny_ont, thresholds=np.array([0.5000001]), per_aspect=False)
    assert at.row(0, named=True)["coverage"] == pytest.approx(1.0)  # 0.5 >= 0.5
    assert above.row(0, named=True)["fmax"] is None  # no row survives the coverage filter


def test_propagation_of_predictions_can_be_switched_off(tiny_ont):
    truth = {"P1": [T[4]]}
    pred = {"P1": {T[4]: 0.9}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    thr = np.array([0.5])
    # propagated: GO:0000002 is implied and is in the truth -> perfect
    on = cafa_eval(p, t, tiny_ont, thresholds=thr, per_aspect=False)
    # not propagated: only GO:0000004 is predicted, GO:0000002 is a false negative
    off = cafa_eval(p, t, tiny_ont, thresholds=thr, per_aspect=False, propagate_pred=False)
    assert on.row(0, named=True)["fmax"] == pytest.approx(1.0)
    assert off.row(0, named=True)["recall"] == pytest.approx(0.5)


def test_ontology_release_mismatch_is_refused(tiny_ont):
    truth = {"P1": [T[2]]}
    pred = {"P1": {T[2]: 0.9}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    other = TermSpace("go:1999-01-01:deadbeef", p.terms.terms)
    p2 = ProteinTermMatrix(p.proteins, other, p.matrix, "scores")
    with pytest.raises(OntologyMismatch):
        cafa_eval(p2, t, tiny_ont, thresholds=np.array([0.5]))


def test_empty_prediction_gives_no_fmax(tiny_ont):
    truth = {"P1": [T[2]]}
    p, t = hand_matrices(tiny_ont, truth, {"P1": {}})
    df = cafa_eval(p, t, tiny_ont, thresholds=np.array([0.5]), per_aspect=False)
    row = df.row(0, named=True)
    assert row["fmax"] is None and row["cov_max"] == 0.0


def test_registered_metrics_have_the_expected_shape(tiny_ont):
    names = available("metric")
    assert set(names) >= {
        "cafa.fmax", "cafa.wfmax", "cafa.smin", "deepgo.fmax", "deepgo.smin", "deepgo.aupr",
        "term.auroc_macro", "term.aupr_macro", "flat.fmax", "pair.aupr_micro",
        "flat.weighted_f1", "tale.fmax", "tale.auprc", "deepgraphgo.fmax",
        "pfresgo.fmax", "gearnet.fmax", "pair.fmax_micro",
    }
    assert "Fmax" not in names and "fmax" not in names
    truth = {"P1": [T[4]], "P2": [T[3], T[6]], "P3": [T[6]]}
    pred = {"P1": {T[4]: 0.9}, "P2": {T[2]: 0.6, T[6]: 0.2}, "P3": {}}
    p, t = hand_matrices(tiny_ont, truth, pred)
    for name in names:
        fn = resolve("metric", name)
        sweep = name.startswith(("cafa.", "deepgo.")) or name == "flat.fmax"
        kw = {"thresholds": np.array([0.1, 0.5])} if sweep else {}
        out = fn(t, t, tiny_ont) if name == "flat.weighted_f1" else fn(p, t, tiny_ont, **kw)
        assert isinstance(out, dict) and out
        assert all(isinstance(k, str) for k in out)
        assert all(v is None or isinstance(v, float) for v in out.values())
        if name == "term.auroc":  # one column per term id
            assert all(k.startswith("GO:") for k in out)
        elif name.startswith(("term.", "flat.", "pair.", "tale.", "deepgraphgo.", "pfresgo.", "gearnet.")):
            assert set(out) == {"all"}
        else:
            assert set(out) <= {"molecular_function", "biological_process", "cellular_component"}


def test_deepgo_and_cafa_thresholds_differ():
    from deepgolab.metrics import CAFA_THRESHOLDS, DEEPGO_THRESHOLDS

    assert len(CAFA_THRESHOLDS) == 99 and CAFA_THRESHOLDS[0] == pytest.approx(0.01)
    assert len(DEEPGO_THRESHOLDS) == 101 and DEEPGO_THRESHOLDS[0] == 0.0
    assert DEEPGO_THRESHOLDS[-1] == pytest.approx(1.0)


def test_bootstrap_is_paired_and_reproducible(tiny_ont, synth_ont):
    from metrics_conftest import Synthetic

    data = Synthetic(synth_ont, n_proteins=300, seed=4)
    kw = {"thresholds": np.arange(0.05, 1.0, 0.05), "n_bootstrap": 100}
    a = cafa_eval(data.pred, data.truth, synth_ont, seed=7, **kw)
    b = cafa_eval(data.pred, data.truth, synth_ont, seed=7, **kw)
    c = cafa_eval(data.pred, data.truth, synth_ont, seed=8, **kw)
    assert a["fmax_lo"].to_list() == b["fmax_lo"].to_list()  # same seed -> same indices
    assert a["fmax_lo"].to_list() != c["fmax_lo"].to_list()
    for row in a.iter_rows(named=True):
        assert row["fmax_lo"] <= row["fmax"] <= row["fmax_hi"]
        assert row["smin_lo"] <= row["smin"] <= row["smin_hi"]


def test_deepgo_eval_without_ic_has_no_wfmax(tiny_ont):
    truth = {"P1": [T[4]]}
    p, t = hand_matrices(tiny_ont, truth, {"P1": {T[4]: 0.9}})
    df = deepgo_eval(p, t, tiny_ont, thresholds=np.array([0.5]))
    assert df.row(0, named=True)["wfmax"] is None
