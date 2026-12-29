"""Benchmark of the Rust aggregation (not collected by pytest). Usage: python tests/transfer/bench_transfer.py [n_hits]

Default: bitscore_weighted for 100,000 queries, 5e7 hits, 500,000 training proteins x 50 terms (synthetic).
"""
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp
from deepgolab.predictors._common import LabelStore, run_aggregate
from deepgolab.types import TermSpace

n_hits = int(float(sys.argv[1])) if len(sys.argv) > 1 else 50_000_000
n_q, n_t, n_terms = 100_000, 500_000, 50
rng = np.random.default_rng(0)
lab = sp.random(n_t, n_terms, density=0.06, random_state=0, format="csr", dtype=np.float32)
lab.data[:] = 1
store = LabelStore(np.arange(n_t).astype(str).astype(object), TermSpace("bench:0:0", np.array([f"G{i}" for i in range(n_terms)], dtype=object)), lab)
q = np.sort(rng.integers(0, n_q, n_hits, dtype=np.int32))  # DIAMOND output is grouped by query
t = rng.integers(0, n_t, n_hits, dtype=np.int32)
w = rng.uniform(30, 800, n_hits).astype(np.float32)
print(f"labels nnz {lab.nnz}, hits {n_hits}", flush=True)
for name, qq in (("sorted by query", q), ("shuffled", q[rng.permutation(n_hits)])):
    t0 = time.time()
    m, st = run_aggregate(n_q, qq, t, w, store, "sum_over_weight_sum", "last")
    dt = time.time() - t0
    print(f"{name}: {dt:.1f} s, {n_hits / dt / 1e6:.1f} M hits/s, output nnz {m.nnz}, stats {st}", flush=True)
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)

# end to end through AlignmentTransfer.predict (string ids -> polars join -> Rust) on a 1/10 sample of the hits
if len(sys.argv) > 2 and sys.argv[2] == "e2e":
    import polars as pl
    from deepgolab.hits import HitTable
    from deepgolab.predictors import AlignmentTransfer
    from deepgolab.types import ProteinSet, ProteinTermMatrix

    n = n_hits // 10
    tids = np.array([f"T{i}" for i in range(n_t)], dtype=object)
    qids = np.array([f"Q{i}" for i in range(n_q)], dtype=object)
    df = pl.DataFrame({"query": qids[q[:n]], "target": tids[t[:n]], "pident": rng.uniform(20, 100, n).astype(np.float32),
                       "bitscore": w[:n], "evalue": np.full(n, 1e-10)})
    labels = ProteinTermMatrix(tids, store.terms, lab, kind="labels")
    pred = AlignmentTransfer().fit(ProteinSet(tids), labels)
    test = ProteinSet(qids, {"hits:diamond": HitTable(df)})
    t0 = time.time()
    p = pred.predict(test)
    print(f"end to end with string ids: {n} hits in {time.time() - t0:.1f} s (includes the view restriction), nnz {p.matrix.nnz}", flush=True)
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
