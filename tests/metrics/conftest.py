"""Shared fixtures for the metric tests: the stand-in ontology and synthetic benchmark data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent))

from deepgolab.types import ProteinTermMatrix
from stub_ontology import StubOntology

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "metrics"
DATA = Path("/mnt/data2/leechuck/protfunc-data/ontology")


@pytest.fixture(scope="session")
def tiny_ont() -> StubOntology:
    return StubOntology(FIXTURES / "tiny.obo")


@pytest.fixture(scope="session")
def synth_ont() -> StubOntology:
    return StubOntology(FIXTURES / "synth.obo")


@pytest.fixture(scope="session")
def go_basic() -> StubOntology:
    path = DATA / "go-basic_2016-06-01.obo"
    if not path.exists():
        pytest.skip(f"{path} not available")
    return StubOntology(path)


class Synthetic:
    """Synthetic truth / prediction pair plus the files CAFA-evaluator wants to read."""

    def __init__(self, ont: StubOntology, n_proteins: int, seed: int, *, pred_fraction: float = 0.92,
                 n_truth: tuple[int, int] = (1, 5), n_pred: tuple[int, int] = (5, 40),
                 n_known: int = 0):
        rng = np.random.default_rng(seed)
        terms = ont.terms
        space = ont.term_space()
        proteins = [f"T{i:06d}" for i in range(n_proteins)]

        self.truth_rows: list[tuple[str, str]] = []
        for p in proteins:
            k = int(rng.integers(n_truth[0], n_truth[1] + 1))
            for t in rng.choice(len(terms), size=k, replace=False):
                self.truth_rows.append((p, terms[t]))

        self.pred_rows: list[tuple[str, str, np.float32]] = []
        for p in proteins:
            if rng.random() > pred_fraction:
                continue
            k = int(rng.integers(n_pred[0], n_pred[1] + 1))
            scores = rng.random(k).astype(np.float32)
            for t, s in zip(rng.choice(len(terms), size=k, replace=False), scores):
                self.pred_rows.append((p, terms[t], s))

        self.known_rows: list[tuple[str, str]] = []
        if n_known:
            for p in proteins:
                for t in rng.choice(len(terms), size=n_known, replace=False):
                    self.known_rows.append((p, terms[t]))

        self.proteins = proteins
        self.space = space
        self.ont = ont
        self.truth = ProteinTermMatrix.from_triples(
            proteins, space, [(p, t, 1.0) for p, t in self.truth_rows], kind="labels")
        self.pred = ProteinTermMatrix.from_triples(
            proteins, space, [(p, t, float(s)) for p, t, s in self.pred_rows], kind="scores")
        self.known = (
            ProteinTermMatrix.from_triples(
                proteins, space, [(p, t, 1.0) for p, t in self.known_rows], kind="labels")
            if n_known else None
        )
        # information accretion over the *propagated* truth, aligned with the full term space
        self.ia = ont.information_accretion(ont.propagate(self.truth, mode="max"))

    # ---- files for the reference implementation ------------------------------------------------
    def write(self, tmp: Path) -> tuple[Path, Path, Path, Path]:
        """Write ground truth, prediction folder, IA file and known-term file."""
        tmp.mkdir(parents=True, exist_ok=True)
        gt = tmp / "gt.tsv"
        gt.write_text("".join(f"{p}\t{t}\n" for p, t in self.truth_rows))
        pdir = tmp / "pred"
        pdir.mkdir(exist_ok=True)
        # repr() of the float64 promotion of the float32 score round-trips exactly, so the
        # reference parses bit-identical values and the `>= tau` comparisons cannot diverge.
        (pdir / "pred_1.tsv").write_text(
            "".join(f"{p}\t{t}\t{float(s)!r}\n" for p, t, s in self.pred_rows))
        ia = tmp / "ia.txt"
        ia.write_text("".join(
            f"{t}\t{v!r}\n" for t, v in zip(self.ont.terms.tolist(), self.ia.tolist()) if v > 0))
        known = tmp / "known.tsv"
        known.write_text("".join(f"{p}\t{t}\n" for p, t in self.known_rows))
        return gt, pdir, ia, known


@pytest.fixture(scope="session")
def synth_data(synth_ont) -> Synthetic:
    return Synthetic(synth_ont, n_proteins=2000, seed=11)


def hand_matrices(ont: StubOntology, truth: dict, pred: dict, kind_terms=None):
    """Build a (pred, truth) pair from plain dicts protein -> {term: score}."""
    space = kind_terms or ont.term_space()
    proteins = sorted(set(truth) | set(pred))
    t = ProteinTermMatrix.from_triples(
        proteins, space, [(p, x, 1.0) for p, ts in truth.items() for x in ts], kind="labels")
    s = ProteinTermMatrix.from_triples(
        proteins, space, [(p, x, v) for p, ts in pred.items() for x, v in ts.items()], kind="scores")
    return s, t


def empty_like(m: ProteinTermMatrix) -> ProteinTermMatrix:
    return ProteinTermMatrix(
        m.proteins, m.terms, sp.csr_matrix(m.matrix.shape, dtype=np.float32), m.kind)


# Several test areas have a `conftest.py`; pytest imports them all under the module name
# `conftest`, so `from conftest import ...` in a test file can pick up another area's module.
# The tests of this area therefore import `metrics_conftest`, which is this module.
sys.modules["metrics_conftest"] = sys.modules[__name__]
