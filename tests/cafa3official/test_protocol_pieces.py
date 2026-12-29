"""Hand-computed checks of the pieces added for the official CAFA3 protocol: `cafa2_eia` (pfp_eia.m), the
partial
evaluation mode of the recipe runner (cafa_eval_seq_curve.m) and the BLAST+ wrapper."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab._recipe.weights import cafa2_eia
from deepgolab.run import _covered_only
from deepgolab.types import ProteinTermMatrix, TermSpace


class TinyOntology:
    """root(BP) <- a <- c, root <- b <- c (c has two parents), all one namespace, plus an MF root."""

    relations = ("is_a", "part_of")
    _parents = {
        "R": [],
        "A": [("is_a", "R")],
        "B": [("part_of", "R")],
        "C": [("is_a", "A"), ("is_a", "B")],
        "M": [],
    }
    _ns = {"R": "bp", "A": "bp", "B": "bp", "C": "bp", "M": "mf"}

    def parents(self, t):
        return self._parents[t]

    def namespace(self, t):
        return self._ns[t]

    def namespaces(self):
        return {"bp": "R", "mf": "M"}


def _labels(rows):
    terms = TermSpace("go:test:00000000", np.array(["A", "B", "C", "R"], dtype=object))
    idx = {t: i for i, t in enumerate(terms.terms.tolist())}
    r, c = [], []
    for i, row in enumerate(rows):
        for t in row:
            r.append(i)
            c.append(idx[t])
    m = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(terms)))
    return ProteinTermMatrix([f"p{i}" for i in range(len(rows))], terms, m, "labels"), terms


def test_cafa2_eia_by_hand():
    # six propagated proteins: p0..p2 {R,A,B,C}, p3 {R,A}, p4 {R,B}, p5 {R}
    lab, terms = _labels([["R", "A", "B", "C"]] * 3 + [["R", "A"], ["R", "B"], ["R"]])
    eia, rep = cafa2_eia(TinyOntology(), lab, terms)
    by = dict(zip(terms.terms.tolist(), eia))
    # pfp_eia.m: eia(t) = -ln((n_t + 1) / (support + 1)), support = proteins having all annotated parents
    assert by["R"] == pytest.approx(-math.log((6 + 1) / (6 + 1)))  # n_R = 6 = N, no parent -> support N
    assert by["A"] == pytest.approx(-math.log((4 + 1) / (6 + 1)))  # parent R: 6 proteins
    assert by["B"] == pytest.approx(-math.log((4 + 1) / (6 + 1)))
    assert by["C"] == pytest.approx(
        -math.log((3 + 1) / (3 + 1))
    )  # parents A and B together: p0..p2 only -> 0
    assert rep["n_terms_with_several_parents"] == 1


def test_cafa2_eia_unannotated_term_weighs_zero_and_support_uses_both_parents():
    lab, terms = _labels([["R", "A", "B", "C"], ["R", "A", "B"], ["R", "A", "B"], ["R", "A"]])
    eia, _ = cafa2_eia(TinyOntology(), lab, terms)
    by = dict(zip(terms.terms.tolist(), eia))
    assert by["C"] == pytest.approx(-math.log((1 + 1) / (3 + 1)))  # support = proteins with A and B = 3
    lab0, terms0 = _labels([["R", "A"], ["R"]])
    by0 = dict(zip(terms0.terms.tolist(), cafa2_eia(TinyOntology(), lab0, terms0)[0]))
    assert by0["C"] == 0.0 and by0["B"] == 0.0  # never annotated: 0, unlike ia.py's log2(n_parents + 1)


def test_covered_only_keeps_proteins_with_a_non_root_prediction():
    terms = TermSpace("go:test:00000000", np.array(["A", "R"], dtype=object))
    truth = ProteinTermMatrix(["p0", "p1", "p2", "p3"], terms, sp.csr_matrix(np.ones((4, 2))), "labels")
    # p0: A scored; p1: only the root scored; p2: nothing; p3 is not in pred at all
    pred = ProteinTermMatrix(
        ["p0", "p1", "p2"], terms, sp.csr_matrix(np.array([[0.5, 0.0], [0.0, 0.9], [0.0, 0.0]])), "scores"
    )
    t, n_all, n_cov = _covered_only(pred, truth, TinyOntology())
    assert t.proteins.tolist() == ["p0"] and (n_all, n_cov) == (4, 1)


BLAST_BIN = os.environ.get("PROTFUNC_BLAST_BIN")


@pytest.mark.tools
@pytest.mark.skipif(
    not BLAST_BIN or not Path(BLAST_BIN, "blastp").exists(),
    reason="set PROTFUNC_BLAST_BIN to a BLAST+ bin dir",
)
def test_blast_wrapper_identity_of_a_point_mutant(tmp_path):
    """blastp of a 60-residue protein against itself and a copy with 3 substitutions: identity 100 and 95
    percent
    (57/60 identical positions in an ungapped alignment of the whole length)."""
    from deepgolab.tools import blast_bindir as blast

    s = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTGQQDLSGQVALYEAAAHQ"[:60]
    mut = list(s)
    for i in (10, 30, 50):
        mut[i] = "W" if s[i] != "W" else "A"
    (tmp_path / "t.fa").write_text(f">same\n{s}\n>mut\n{''.join(mut)}\n")
    (tmp_path / "q.fa").write_text(f">q\n{s}\n")
    h = blast.search(tmp_path / "q.fa", tmp_path / "t.fa", bin_dir=BLAST_BIN, threads=1).table
    got = dict(zip(h["target"].to_list(), h["pident"].to_list()))
    assert got["same"] == pytest.approx(100.0) and got["mut"] == pytest.approx(95.0, abs=0.01)
    assert shutil  # keep import used when the test is skipped
