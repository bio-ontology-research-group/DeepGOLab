"""Benchmark: ``cafa_eval`` at GOA scale.

Not a pytest file (the name does not start with ``test_``); run it by hand::

    .venv/bin/python tests/metrics/bench_cafa_eval.py

Default size: 100,000 proteins x 40,000 terms with 3e7 predicted non-zeros and 50 truth terms
per protein, three aspects, the 99-threshold CAFA grid, with and without information accretion.
The matrices are built already propagated, so the number measured is the metric sweep itself
(alignment + two Rust sweeps + normalisation), not the ontology closure.
"""
from __future__ import annotations

import argparse
import resource
import time

import numpy as np
import scipy.sparse as sp
from deepgolab.metrics import cafa_eval
from deepgolab.types import ProteinTermMatrix, TermSpace

RELEASE = "bench:2026-12-25:00000000"


class FakeOntology:
    """Just the three methods the metrics need, over a flat three-aspect term space."""

    ASPECTS = ("molecular_function", "biological_process", "cellular_component")

    def __init__(self, n_terms: int):
        self.terms = np.array([f"GO:{i:07d}" for i in range(n_terms)], dtype=object)
        self._ns = {t: self.ASPECTS[i % 3] for i, t in enumerate(self.terms.tolist())}
        self._roots = {a: f"GO:{i:07d}" for i, a in enumerate(self.ASPECTS)}

    def term_space(self) -> TermSpace:
        return TermSpace(RELEASE, self.terms)

    def namespace(self, term: str) -> str:
        return self._ns[term]

    def namespaces(self) -> dict[str, str]:
        return dict(self._roots)

    def propagate(self, m, mode="max"):  # the benchmark data is already propagated
        return m


def build(n_prot: int, n_terms: int, nnz: int, n_truth: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    ont = FakeOntology(n_terms)
    space = ont.term_space()
    proteins = np.array([f"P{i:07d}" for i in range(n_prot)], dtype=object)

    per = nnz // n_prot
    cols = rng.integers(0, n_terms, size=(n_prot, per), dtype=np.int32)
    cols.sort(axis=1)
    data = rng.random((n_prot, per), dtype=np.float32)
    indptr = np.arange(0, n_prot * per + 1, per, dtype=np.int64)
    pred = sp.csr_matrix((data.ravel(), cols.ravel(), indptr), shape=(n_prot, n_terms))
    pred.sum_duplicates()

    tcols = rng.integers(0, n_terms, size=(n_prot, n_truth), dtype=np.int32)
    tcols.sort(axis=1)
    tptr = np.arange(0, n_prot * n_truth + 1, n_truth, dtype=np.int64)
    truth = sp.csr_matrix(
        (np.ones(n_prot * n_truth, dtype=np.float32), tcols.ravel(), tptr), shape=(n_prot, n_terms))
    truth.sum_duplicates()
    truth.data[:] = 1.0

    ia = rng.random(n_terms) * 10
    ia[: len(ont.ASPECTS)] = 0.0  # roots carry no information accretion
    return (
        ont,
        ProteinTermMatrix(proteins, space, pred, kind="scores"),
        ProteinTermMatrix(proteins, space, truth, kind="labels"),
        ia,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", type=int, default=100_000)
    ap.add_argument("--terms", type=int, default=40_000)
    ap.add_argument("--nnz", type=int, default=30_000_000)
    ap.add_argument("--truth-per-protein", type=int, default=50)
    ap.add_argument("--bootstrap", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ont, pred, truth, ia = build(args.proteins, args.terms, args.nnz, args.truth_per_protein)
    t1 = time.perf_counter()
    print(f"build            {t1 - t0:7.2f} s   pred nnz {pred.matrix.nnz:,}  truth nnz {truth.matrix.nnz:,}")

    for label, kw in (("cafa_eval        ", {}), ("cafa_eval + IA   ", {"ia": ia, "ia_terms": ont.term_space()})):
        t = time.perf_counter()
        df = cafa_eval(pred, truth, ont, propagate_pred=False, propagate_truth=False,
                       n_bootstrap=args.bootstrap, **kw)
        dt = time.perf_counter() - t
        print(f"{label}{dt:7.2f} s   "
              + "  ".join(f"{r['aspect'][:2]} fmax={r['fmax']:.4f}" for r in df.iter_rows(named=True)))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"peak RSS         {peak:7.2f} GB")


if __name__ == "__main__":
    main()
