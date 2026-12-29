"""``mini_go_seq``: the 30-protein synthetic dataset of ``tests/integration/mini_dataset.py`` with a
distinct amino-acid sequence per protein, so that an embedding nearest-neighbour predictor has
something to distinguish.

The sequences are deterministic (``random.Random(7)``, length 20-60 over the 20 standard amino
acids); nothing about them is biologically meaningful.  The tests never assume which protein is the
nearest neighbour of which -- they recompute the neighbours from the embeddings themselves.
"""
from __future__ import annotations

import random

from mini_dataset import PROTEINS, _dataset
from deepgolab.registry import register

AA = "ACDEFGHIKLMNPQRSTVWY"


def sequences() -> dict[str, str]:
    rng = random.Random(7)
    return {p: "".join(rng.choice(AA) for _ in range(rng.randint(20, 60))) for p in PROTEINS}


@register("dataset", "mini_go_seq")
def build(snapshot=None, **params):
    ds = _dataset("mini_go_seq")
    ds.proteins.views["sequence"] = sequences()
    return ds
