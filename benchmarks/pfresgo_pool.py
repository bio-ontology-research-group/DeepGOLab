"""Compare regenerated residue means with the deposited protein vectors."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def compare(root):
    pooled = root / "pooled.h5"
    with pooled.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "0149cd585df29c5d227ddbbc6d0d411b5eb43d99fa838adcf2a2ecd04aae1782"
        ):
            raise ValueError("Wrong per-protein release")
    with h5py.File(pooled) as ref, h5py.File(root / "per_residue_embeddings.h5") as residues:
        keys = sorted(residues)
        if len(keys) != 3416 or not set(keys) <= set(ref):
            raise ValueError("Unexpected test set")
        x = np.stack([ref[k][()].astype("f") for k in keys])
        y = np.stack([residues[k][()].mean(axis=0, dtype="f") for k in keys])
    cosine = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    return dict(
        proteins=len(keys),
        min_cosine=float(cosine.min()),
        median_cosine=float(np.median(cosine)),
        mean_absolute_error=float(abs(x - y).mean()),
        max_absolute_error=float(abs(x - y).max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root), indent=2, allow_nan=False))
