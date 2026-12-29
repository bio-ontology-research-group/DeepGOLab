"""Verify ProteInfer EC parent propagation, pair.fmax_micro parity and archived controls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml
from deepgolab.types import ProteinTermMatrix, TermSpace

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"

ENZYME_DAT_EXCERPT = """\
CC   Release of 31-Jul-2019
//
ID   1.1.1.1
DE   Alcohol dehydrogenase.
DR   P07327, ADH1A_HUMAN;  P00330, ADH1_YEAST ;
//
ID   1.1.1.13
DE   Transferred entry: 1.1.1.14.
//
ID   1.1.1.45
DE   Deleted entry.
//
ID   2.7.11.n2
DE   Provisional serine/threonine-protein kinase.
//
ID   7.1.1.1
DE   Proton-translocating NAD(P)(+) transhydrogenase.
//
"""

ENZCLASS_TXT_EXCERPT = """\
Release:     31-Jul-2019

1. -. -.-  Oxidoreductases.
1. 1. -.-   Acting on the CH-OH group of donors.
1. 1. 1.-    With NAD(+) or NADP(+) as acceptor.
1.10. -.-   Acting on diphenols and related substances as donors.
1.10.98.-    With other, known, acceptors.
2. -. -.-  Transferases.
2. 7. -.-   Transferring phosphorus-containing groups.
2. 7.11.-    Protein-serine/threonine kinases.
3. -. -.-  Hydrolases.
3.12. -.-   Acting on sulfur-sulfur bonds.
7. -. -.-  Translocases.
7. 1. -.-   Catalysing the translocation of hydrons.
7. 1. 1.-    Hydron translocation linked to oxidoreductase reactions.
"""


def _load_module(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import proteinfer

    return proteinfer


def _reference_normalize_confidences(predictions: np.ndarray, vocab: list[str], parents: dict[str, set[str]]):
    """Pure-NumPy mirror of ProteInfer evaluation.normalize_confidences."""
    vocab_set = set(vocab)
    idx = {v: i for i, v in enumerate(vocab)}
    children: dict[str, set[str]] = defaultdict(set)
    for child, implied in parents.items():
        if child in vocab_set:
            for parent in implied:
                children[parent].add(child)
    cols = []
    for label in vocab:
        c_idx = [idx[c] for c in children[label]]
        if len(c_idx) > 1:
            cols.append(np.max(predictions[:, c_idx], axis=1))
        else:
            cols.append(predictions[:, idx[label]])
    return np.stack(cols, axis=1)


def _reference_pooled_fmax(truth_dense: np.ndarray, pred_dense: np.ndarray) -> float:
    """Pure-NumPy mirror of ProteInfer evaluation.get_pr_f1_df_from_arrays."""
    sk = pytest.importorskip("sklearn.metrics")
    prec, rec, _ = sk.precision_recall_curve(
        truth_dense.astype(np.float64).ravel(), pred_dense.astype(np.float32).ravel()
    )
    prec, rec = prec[:-1], rec[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2.0 * prec * rec / (prec + rec)
    return float(np.nanmax(f1))


def test_ec_parents_and_metadata_parsing(monkeypatch):
    pi = _load_module(monkeypatch)
    assert pi.ec_parents("1.2.3.4") == {"EC:1.2.3.4", "EC:1.2.3.-", "EC:1.2.-.-", "EC:1.-.-.-"}
    assert pi.ec_parents("EC:1.22.n3.-") == {"EC:1.22.n3.-", "EC:1.22.-.-", "EC:1.-.-.-"}
    assert pi.ec_parents("1.n22.-.-") == {"EC:1.n22.-.-", "EC:1.-.-.-"}
    assert pi.ec_parents("EC:7.-.-.-") == {"EC:7.-.-.-"}
    for invalid in ("-.-.-.-", "EC:-.-.-.-", "1.-.3.4", "1.2.3", "1.2.3.nnn", "x.1.1.1"):
        with pytest.raises(ValueError):
            pi.ec_parents(invalid)

    parenthood = pi.parse_ec_parenthood(ENZYME_DAT_EXCERPT, ENZCLASS_TXT_EXCERPT)
    for required in (
        "EC:1.1.1.1",
        "EC:1.1.1.13",
        "EC:1.1.1.45",
        "EC:2.7.11.n2",
        "EC:7.1.1.1",
        "EC:1.10.98.-",
        "EC:3.12.-.-",
    ):
        assert required in parenthood
        assert required in parenthood[required]
    assert "EC:-.-.-.-" not in parenthood
    assert parenthood["EC:2.7.11.n2"] == {"EC:2.7.11.n2", "EC:2.7.11.-", "EC:2.7.-.-", "EC:2.-.-.-"}


def test_propagate_ec_matches_upstream_normalize_confidences(monkeypatch):
    pi = _load_module(monkeypatch)
    # Edge case from evaluation_test.py: implied parent outside vocab is ignored.
    s_one = TermSpace("toy", ["a"])
    m_one = ProteinTermMatrix(["p0", "p1"], s_one, [[1.0], [0.5]])
    np.testing.assert_allclose(pi.propagate_ec(m_one, {"a": {"a", "b"}}).matrix.toarray(), [[1.0], [0.5]])

    # Full EC excerpt propagation on mixed dense/sparse rows including an empty non-enzyme row.
    parenthood = pi.parse_ec_parenthood(ENZYME_DAT_EXCERPT, ENZCLASS_TXT_EXCERPT)
    vocab = sorted(parenthood)
    space = TermSpace("enzyme-31-Jul-2019", vocab)
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.0, 1.0, size=(6, len(vocab))).astype(np.float32)
    raw[raw < 0.7] = 0.0
    raw[2] = 0.0
    pred = ProteinTermMatrix([f"p{i}" for i in range(6)], space, raw)
    actual = pi.propagate_ec(pred, parenthood)
    expected = _reference_normalize_confidences(raw, vocab, parenthood)
    np.testing.assert_array_equal(actual.matrix.toarray(), expected)
    # Idempotence on already-propagated scores.
    np.testing.assert_array_equal(pi.propagate_ec(actual, parenthood).matrix.toarray(), expected)

    # Label expansion and unknown-term rejection.
    leaf_truth = ProteinTermMatrix.from_triples(
        ["e0", "non_enz"], space, [("e0", "EC:2.7.11.n2", 1.0)], kind="labels"
    )
    exp_truth = pi.propagate_ec(leaf_truth, parenthood)
    assert set(exp_truth.terms.terms[exp_truth.matrix[0].indices]) == parenthood["EC:2.7.11.n2"]
    assert exp_truth.matrix[1].nnz == 0
    bad_space = TermSpace("enzyme-31-Jul-2019", ["EC:9.9.9.9"])
    with pytest.raises(KeyError):
        pi.propagate_ec(ProteinTermMatrix(["e0"], bad_space, [[0.5]]), parenthood)


def test_score_ec_pooled_fmax_parity_and_implicit_zeros(monkeypatch):
    pi = _load_module(monkeypatch)
    # Exact reproduction of evaluation_test.py::test_get_pr_f1_df (full vocab and eval_vocab subset).
    space = TermSpace("toy", ["a", "b", "c"])
    parents = {"b": {"a", "b"}, "a": {"a"}, "c": {"c"}}
    pred = ProteinTermMatrix(["p0", "p1"], space, [[0.4, 0.3, 0.1], [0.1, 0.4, 0.3]])
    truth = ProteinTermMatrix(["p0", "p1"], space, [[1, 0, 0], [1, 1, 1]], kind="labels")
    full_fmax = pi.score_ec(pred, truth, parents, propagate_pred=True, propagate_truth=False)
    assert full_fmax["pair.fmax_micro"]["all"] == pytest.approx(8.0 / 9.0)

    subset = TermSpace("toy", ["a", "c"])
    sub_fmax = pi.score_ec(
        pred, truth, parents, propagate_pred=True, propagate_truth=False, eval_terms=subset
    )
    assert sub_fmax["pair.fmax_micro"]["all"] == pytest.approx(1.0)

    # Multi-protein EC fixture with non-enzyme rows, ties, implicit zeros and top-score false positive.
    ec_map = pi.parse_ec_parenthood(ENZYME_DAT_EXCERPT, ENZCLASS_TXT_EXCERPT)
    vocab = sorted(ec_map)
    ec_space = TermSpace("enzyme-31-Jul-2019", vocab)
    pids = ["enz1", "enz2", "transporter1", "transporter2"]
    leaf_truth = ProteinTermMatrix.from_triples(
        pids,
        ec_space,
        [("enz1", "EC:1.1.1.1", 1.0), ("enz2", "EC:2.7.11.n2", 1.0), ("enz2", "EC:7.1.1.1", 1.0)],
        kind="labels",
    )
    raw_pred = ProteinTermMatrix.from_triples(
        pids,
        ec_space,
        [
            ("transporter1", "EC:3.12.-.-", 0.99),  # top threshold is a pure false positive (0/0)
            ("enz1", "EC:1.1.1.13", 0.80),  # wrong leaf, shares 1.1.1.-, 1.1.-.-, 1.-.-.-
            ("enz2", "EC:2.7.11.n2", 0.80),  # tied score on exact leaf
        ],
    )
    scored = pi.score_ec(raw_pred, leaf_truth, ec_map, propagate_pred=True, propagate_truth=True)
    norm_pred = pi.propagate_ec(raw_pred, ec_map).matrix.toarray()
    exp_truth = pi.propagate_ec(leaf_truth, ec_map).matrix.toarray()
    assert scored["pair.fmax_micro"]["all"] == pytest.approx(_reference_pooled_fmax(exp_truth, norm_pred))

    # Without implicit zero true negatives (colab_evaluation's unfiltered threshold==0 pitfall),
    # predicting everything at 0 on the tidy outer join would spuriously score 2*TP/(TP+FP_explicit+TP).
    explicit_cols = np.count_nonzero(norm_pred > 0)
    positives = int(exp_truth.sum())
    spurious_zero_f1 = 2 * positives / (positives + int((norm_pred[exp_truth == 0] > 0).sum()) + positives)
    assert explicit_cols < norm_pred.size
    assert scored["pair.fmax_micro"]["all"] < spurious_zero_f1


def test_proteinfer_cli_scores_saved_matrices(tmp_path, monkeypatch, capsys):
    pi = _load_module(monkeypatch)
    files = {
        "testdata/enzyme.dat": ENZYME_DAT_EXCERPT.encode(),
        "testdata/enzclass.txt": ENZCLASS_TXT_EXCERPT.encode(),
    }
    monkeypatch.setattr(pi, "pinned", lambda root, rel: files[rel])

    ec_map = pi.parse_ec_parenthood(ENZYME_DAT_EXCERPT, ENZCLASS_TXT_EXCERPT)
    space = TermSpace("enzyme-31-Jul-2019", sorted(ec_map))
    truth = ProteinTermMatrix.from_triples(["p0", "p1"], space, [("p0", "EC:1.1.1.1", 1.0)], kind="labels")
    pred = ProteinTermMatrix.from_triples(["p0", "p1"], space, [("p0", "EC:1.1.1.13", 0.9)], kind="scores")
    pred_path, truth_path = tmp_path / "pred.npz", tmp_path / "truth.npz"
    pred.save(pred_path)
    truth.save(truth_path)

    rc = pi.main(
        [str(tmp_path), "--predictions", str(pred_path), "--truth", str(truth_path), "--propagate-truth"]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    # 3 shared ancestors (1.1.1.-, 1.1.-.-, 1.-.-.-) out of 4 predicted + 4 true = 6/8 = 0.75.
    assert out["evaluation"]["scores"]["pair.fmax_micro"]["all"] == pytest.approx(0.75)
    assert out["paper_reference"]["comparable_to_controls"] is False
    assert out["paper_reference"]["targets"] == {"fmax": {"ec": 0.977}}


def test_archived_checks_and_paper_separation():
    queue = yaml.safe_load((BENCH / "next.yaml").read_text())["proteinfer"]
    protocols = yaml.safe_load((ROOT / "recipes/benchmarks/scores.yaml").read_text())["proteinfer"]
    saved = json.loads((BENCH / "proteinfer-checks.json").read_text())

    assert saved["protocol"]["metrics"] == protocols["metrics"] == ["pair.fmax_micro"]
    hier = saved["ec_hierarchy"]
    assert hier["release"] == "31-Jul-2019"
    assert sum(hier["terms_by_level"].values()) == hier["total_terms"] == 8163
    leaves = hier["enzyme_dat_leaves"]
    assert leaves["active"] + leaves["transferred"] + leaves["deleted"] == leaves["total"] == 7767
    assert hier["enzclass_non_leaves"] + leaves["total"] == hier["total_terms"]
    assert saved["testdata_tfrecords"]["ec_labels"] == 0

    ctrl = saved["controls"]
    ref = saved["paper_reference"]
    assert ctrl["comparable_to_paper_targets"] is False
    assert ref["comparable_to_controls"] is False
    assert ref["commit"] == queue["commit"]
    assert ref["targets"] == queue["targets"] == {"fmax": {"ec": 0.977}}
    assert ref["missing_from_git_checkout"]

    seed = ctrl["all_rows"]["seed_calls"]
    assert seed["propagated"] > seed["leaf_only"] > seed["unpropagated_pred_vs_expanded_truth"]
    assert ctrl["all_rows"]["swissprot_dr_naive"]["max_propagation_diff"] == 0.0


@pytest.mark.slow
def test_proteinfer_upstream_checkout():
    if not (repo := os.getenv("PROTEINFER_REPO")):
        pytest.skip("Set PROTEINFER_REPO to a local google-research/proteinfer Git checkout")
    raw = subprocess.check_output([sys.executable, str(BENCH / "proteinfer.py"), repo])
    actual = json.loads(raw)
    expected = json.loads((BENCH / "proteinfer-checks.json").read_text())

    for key in ("protocol", "committed_sha256", "ec_hierarchy", "testdata_tfrecords", "paper_reference"):
        assert actual[key] == expected[key]
    for key, val in expected["controls"].items():
        if key not in ("all_rows", "ec_rows_only"):
            assert actual["controls"][key] == val
    for group in ("all_rows", "ec_rows_only"):
        for name, ref_val in expected["controls"][group].items():
            obs = actual["controls"][group][name]
            if isinstance(ref_val, dict):
                for subk, subv in ref_val.items():
                    assert obs[subk] == pytest.approx(subv, abs=1e-7)
            else:
                assert obs == pytest.approx(ref_val, abs=1e-7)
