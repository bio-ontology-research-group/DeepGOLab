"""Prepare indices for the TALE training control without changing DIAMOND or the test rows."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def eligible(tokens, offsets, length):
    if offsets[0] or np.any(np.diff(offsets) <= 0) or offsets[-1] > len(tokens):
        raise ValueError("Invalid sequence boundaries")
    tokens = tokens[: offsets[-1]]
    standard = np.logical_and(tokens >= 1, tokens <= 20)
    return np.flatnonzero(
        np.logical_and.reduceat(standard, offsets[:-1]) & (np.diff(offsets) <= length)
    ).astype("<i8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for a in ("mf", "cc", "bp"):
        with np.load(args.data / (a + ".npz")) as data:
            rows = eligible(data["train_tokens"], data["train_offsets"], 1000)
        np.save(args.out / (a + "-eligible.npy"), rows)
        print(a, len(rows), hashlib.sha256(rows.tobytes()).hexdigest())
