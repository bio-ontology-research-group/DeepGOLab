"""Benchmark (not collected by pytest): components + group assignment + prune on a synthetic graph.

    python tests/splits/bench_splits.py [n_nodes=500000] [n_edges=50000000] [min_identity=50]

Nodes sit in families of random size (geometric, mean 50, contiguous ids); 99.99 % of the edges join two
members of one family, 0.01 % (5,000 of 50 M) are random cross-family edges; identity is uniform on 20-100 %, so 60 % of
the edges are above the 50 % threshold. Folds 80/10/10.
"""
import sys
import time

import numpy as np
from deepgolab._core import split as core

n = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
m = int(sys.argv[2]) if len(sys.argv) > 2 else 50_000_000
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 50.0
rng = np.random.default_rng(0)

t = time.time()
sizes = rng.geometric(1 / 50, n // 20 + 10)
bounds = np.minimum(np.cumsum(sizes), n)
bounds = bounds[bounds < n]
start = np.concatenate([[0], bounds])
end = np.concatenate([bounds, [n]])
fam = np.repeat(np.arange(len(start)), end - start)          # family of every node
within = rng.random(m) < 0.9999
a = rng.integers(0, n, m)
lo, hi = start[fam[a]], end[fam[a]]
b = np.where(within, lo + (rng.random(m) * (hi - lo)).astype(np.int64), rng.integers(0, n, m))
q, tt = a.astype(np.uint32), b.astype(np.uint32)
w = rng.uniform(20, 100, m).astype(np.float32)
c = np.full(m, 100.0, dtype=np.float32)
print(f"graph: {n} nodes, {m} edges, {len(start)} families, built in {time.time() - t:.1f} s")

t = time.time()
lab = core.components(n, q, tt, w, c, thr, 0.0)
t_comp = time.time() - t
sz = np.bincount(lab).astype(np.uint64)
t = time.time()
gf = core.assign_groups(sz, [0.8, 0.1, 0.1], 0)
t_assign = time.time() - t
print(f"components: {t_comp:.2f} s -> {len(sz)} groups, largest {sz.max()}; assignment {t_assign:.3f} s")

t = time.time()
cl = core.capped_single_linkage(n, q, tt, w, c, thr, 0.0, n // 10)
t_cap = time.time() - t
csz = np.bincount(cl).astype(np.uint64)
init = core.assign_groups(csz, [0.8, 0.1, 0.1], 0)[cl].astype(np.uint32)
t = time.time()
fold, st = core.prune(n, q, tt, w, c, thr, 0.0, init, 3, 0, True)
t_prune = time.time() - t
print(f"capped single linkage: {t_cap:.2f} s -> {len(csz)} groups; prune (CSR build + loop): {t_prune:.2f} s, {st}")
fold = np.asarray(fold)
kept = fold != core.DROPPED
print("folds after prune:", np.bincount(fold[kept]).tolist(), "dropped", int((~kept).sum()))
mx = core.max_identity_between(n, q, tt, w, c, 0.0, np.where(kept, fold, 0xFFFFFFFF).astype(np.uint32), 1, 0)
t = time.time()
mx = core.max_identity_between(n, q, tt, w, c, 0.0, np.where(kept, fold, 0xFFFFFFFF).astype(np.uint32), 1, 0)
print(f"max_identity_between (leak report core): {time.time() - t:.2f} s; max test->train identity {mx.max():.2f}")
print(f"total components+assign+prune: {t_comp + t_assign + t_cap + t_prune:.1f} s")
