"""Benchmarks (not collected by pytest): python tests/neural/bench_neural.py extract|train

extract: esm2_t6_8M_UR50D on CPU, 1,000 random protein sequences of length 100-400 (fp32 compute).
train:   MLP (deepgo2 form, hidden 1024, residual) on 100,000 x 1,280-d float32 features, 5,000 labels
         (sparse, ~10 positives per protein), one epoch, batch 256, Adam.
"""
import sys
import tempfile
import time

import numpy as np
import scipy.sparse as sp
import torch
from deepgolab.features import PLMEmbedding, Precomputed
from deepgolab.nn import NeuralPredictor, TrainerConfig
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace


def extract():
    rs = np.random.RandomState(0)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    seqs = ["".join(rs.choice(aa, rs.randint(100, 401))) for _ in range(1000)]
    ids = [f"P{i}" for i in range(1000)]
    ps = ProteinSet(ids, {"sequence": dict(zip(ids, seqs))})
    with tempfile.TemporaryDirectory(dir="/mnt/data2/leechuck/tmp") as d:
        f = PLMEmbedding("esm2_t6_8M_UR50D", dtype="float16", device="cpu", store_root=d, token_budget=8192)
        f._load()
        t0 = time.time()
        f.compute(ps)
        dt = time.time() - t0
    res = sum(map(len, seqs))
    print(f"extract: 1000 sequences, {res} residues, {dt:.1f} s -> {1000 / dt:.1f} seq/s, {res / dt:.0f} residues/s, "
          f"threads={torch.get_num_threads()}")


def train():
    n, d, t = 100_000, 1280, 5000
    rs = np.random.RandomState(0)
    x = rs.randn(n, d).astype(np.float32)
    rows = np.repeat(np.arange(n), 10)
    cols = rs.randint(0, t, n * 10)
    y = sp.csr_matrix((np.ones(n * 10, np.float32), (rows, cols)), shape=(n, t))
    y.data[:] = 1
    ids = [f"P{i}" for i in range(n)]
    ts = TermSpace("go:bench:0:00000000", [f"GO:{i:07d}" for i in range(t)])
    feat = Precomputed("rand1280", (d,))

    class View:
        def get(self, i):
            return x[[int(k[1:]) for k in i]]

    ps = ProteinSet(ids, {feat.view_name: View()})
    lab = ProteinTermMatrix(ids, ts, y, "labels")
    p = NeuralPredictor(feat, {"name": "mlp", "hidden": 1024}, "flat", "bce",
                        TrainerConfig(epochs=1, batch_size=256, lr=1e-3, early_stopping=None))
    t0 = time.time()
    p.fit(ps, lab)
    dt = time.time() - t0
    print(f"train: {n} x {d} -> {t} labels, 1 epoch, batch 256: {dt:.1f} s = {n / dt:.0f} proteins/s "
          f"(includes sparse->dense label batches), threads={torch.get_num_threads()}")


if __name__ == "__main__":
    {"extract": extract, "train": train}[sys.argv[1]]()
