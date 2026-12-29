"""Rebuild full CA distance matrices from the sequence-verified IBEX v4 snapshot."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from fri2_foldseek import fasta
from scipy.spatial.distance import pdist, squareform


def decode(raw, n):
    # Foldseek stores x, y and z separately, each starting with an int32 and
    # followed by int16 deltas in milliangstroms. Large jumps use raw floats.
    if len(raw) == 6 * n + 8:
        stride = 2 * n + 2
        axes = []
        for start in (0, stride, stride * 2):
            (initial,) = struct.unpack_from("<i", raw, start)
            delta = np.frombuffer(raw, dtype="<i2", offset=start + 4, count=n - 1)
            axes.append(np.cumsum(np.r_[np.int64(initial), delta.astype(np.int64)], dtype=np.int64))
        xyz = np.stack(axes, axis=1) / 1000
    elif len(raw) == 12 * n + 1:
        xyz = np.frombuffer(raw, dtype="<f4", count=3 * n).reshape(3, n).T
    else:
        raise ValueError((n, len(raw)))
    step = np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=1))
    if not np.isfinite(xyz).all() or not 3.4 < step < 4.2:
        raise ValueError(("Check coordinate format", n, step))
    return xyz


def generate(root, source, packed):
    import h5py

    ids = fasta(source)
    dataset = source.name.removesuffix("_ca.fasta")
    manifest = root / "datasets" / dataset
    manifest.mkdir(parents=True, exist_ok=True)
    directory = root / "distograms" / dataset
    directory.mkdir(parents=True, exist_ok=True)
    mapping = {}
    with packed.open("rb") as stream:
        index = {}
        while header := stream.read(8):
            size, length = struct.unpack("<II", header)
            key = stream.read(size).decode()
            if key in ids:
                index[key] = (stream.tell(), length)
            stream.seek(length, 1)
        if index.keys() != ids.keys():
            raise ValueError(("Missing training IDs", len(ids.keys() - index.keys())))
        names = list(index)
        print("verified", len(names), flush=True)
        for start in range(0, len(names), 512):
            keys = names[start : start + 512]
            path = directory / f"batch_{start // 512:04d}.h5"
            if not path.exists():
                tmp = path.with_suffix(".partial")
                with h5py.File(tmp, "w") as out:
                    for key in keys:
                        pos, length = index[key]
                        stream.seek(pos)
                        xyz = decode(stream.read(length), len(ids[key]))
                        grp = out.create_group(key)
                        grp.create_dataset("distogram", data=squareform(pdist(xyz).astype(np.float32)))
                        grp.create_dataset("ca", data=xyz.astype(np.float32))
                tmp.replace(path)
            with h5py.File(path, "r") as f:
                for key in keys:
                    n = len(ids[key])
                    if f[key]["distogram"].shape != (n, n):
                        raise ValueError(key)
                    mapping[key] = str(path.relative_to(root))
            print(len(mapping), path, flush=True)
    (manifest / "distograms.idx").write_text(json.dumps(mapping))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "packed"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    generate(args.root, args.source, args.packed)
