"""Prepare the original Mashup yeast networks and MIPS labels for the two fusion methods."""

import argparse
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
from scipy import sparse

ARCHIVE = "57e2e40b0039c67f2d8fb7454a748de4d00410d79dd9b4533a2d01e4c785145c"
CHANNELS = ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database")


def prepare(archive, out, mode):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Expected MIT mashup.tar.gz")
    out.mkdir(exist_ok=True, parents=True)
    with tarfile.open(archive) as tar:

        def read(name):
            return tar.extractfile("data/" + name + ".txt").read()

        prefix = "networks/yeast/yeast_string_"
        genes = read(prefix + "genes").decode().splitlines()
        n = len(genes)
        if n != 6400 or len(set(genes)) != n:
            raise ValueError("Wrong yeast node list")
        for level in (1, 2, 3):
            p = f"annotations/yeast/yeast_mips_level{level}_"
            names = read(p + "genes").decode().splitlines()
            terms = read(p + "terms").decode().splitlines()
            ix = {s: i for i, s in enumerate(names)}
            a, b = np.loadtxt(io.BytesIO(read(p + "adjacency")), dtype=int, unpack=True)
            y = np.zeros((len(names) + 1, len(terms)), dtype=np.uint8)
            y[a - 1, b - 1] = 1
            labels = y[[ix.get(g, -1) for g in genes]]
            print(level, labels.shape, labels.any(1).sum(), flush=True)
            np.savez(out / f"level{level}.npz", labels=labels, terms=terms, genes=genes)
        nets = []
        for channel in CHANNELS:
            a, b, w = np.loadtxt(io.BytesIO(read(prefix + channel + "_adjacency")), unpack=True)
            net = sparse.csr_matrix((w, (a.astype(int) - 1, b.astype(int) - 1)), shape=(n, n))
            print(channel, net.nnz, flush=True)
            nets.append(net)
            if mode == "networks":
                sparse.save_npz(out.parent / f"net{len(nets) - 1}.npz", net)
    if mode == "networks":
        return
    if mode == "mashup":
        from deepgolab.mashup import mashup_svd

        x, _ = mashup_svd(nets, ndim=500)
        np.save(out / "mashup.npy", x)
    else:
        from deepgolab.deepnf import preprocess_networks

        for i, net in enumerate(nets):
            print("PPMI", i, flush=True)
            np.save(out / f"network{i}.npy", preprocess_networks([net])[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("mashup", "deepnf", "networks"))
    args = parser.parse_args()
    prepare(args.archive, args.out, args.mode)
