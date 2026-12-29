"""``term.auroc``: one class-centric AUROC per requested term (column = term id).  Hand-computed:

Proteins P1 P2 P3.  Term A: positives P1, P2; scores .9 .2 .5.  The positive/negative pairs are (P1,P3) won and
(P2,P3) lost, so AUROC = 1/2.  Term B: positive P3; scores .1 .3 .7, both pairs won, AUROC = 1.  Term C is not
requested.
"""
import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.metrics import term_auroc
from deepgolab.registry import resolve
from deepgolab.types import ProteinTermMatrix, TermSpace

TS = TermSpace("toy:2021-11-16:abcd1234", np.array(["GO:0000001", "GO:0000002", "GO:0000003"], dtype=object))
P = ["P1", "P2", "P3"]
TRUTH = ProteinTermMatrix(P, TS, sp.csr_matrix(np.array([[1, 0, 1], [1, 0, 0], [0, 1, 1]], dtype=np.float32)), "labels")
PRED = ProteinTermMatrix(P, TS, sp.csr_matrix(np.array([[.9, .1, .5], [.2, .3, .5], [.5, .7, .5]], dtype=np.float32)),
                         "scores")


def test_per_term_auroc():
    out = term_auroc(PRED, TRUTH, terms=["GO:0000001", "GO:0000002"])
    assert out == {"GO:0000001": pytest.approx(0.5), "GO:0000002": pytest.approx(1.0)}
    assert resolve("metric", "term.auroc") is term_auroc


def test_terms_that_are_not_in_the_matrices_are_ignored():
    out = term_auroc(PRED, TRUTH, terms=["GO:0000002", "GO:0009999"])
    assert out == {"GO:0000002": pytest.approx(1.0)}
