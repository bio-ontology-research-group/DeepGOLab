"""Dataset builders: `@register("dataset", name)` functions `build(snapshot, **params) -> Dataset`."""
from __future__ import annotations

from pathlib import Path

from deepgolab._checkout import ROOT as CHECKOUT
from deepgolab.datasets.base import Dataset, SparseView  # noqa: F401
from deepgolab.snapshot import Snapshot

SNAPSHOT_DIR = CHECKOUT / "snapshots"

from deepgolab.datasets import (
    cafa3,  # noqa: F401  (registers the builder)
    cafa3_official,  # noqa: F401
    deepfri,  # noqa: F401
    deepgozero,  # noqa: F401
)

LOCKFILES = {
    "cafa3_deepgoplus": "cafa3_deepgoplus.yaml",
    "cafa3_official": "cafa3_official.yaml",
    "deepgozero_swissprot": "deepgozero_swissprot.yaml",
    "deepgo_se": "deepgo_se.yaml",
    "deepfri_go": "deepfri.yaml",
    "deepfri_ec": "deepfri.yaml",
}


def build_dataset(name: str, snapshot: Snapshot | str | Path | None = None, **params) -> Dataset:
    """Build a registered dataset from its snapshot (default: the committed lockfile in `snapshots/`)."""
    from deepgolab.registry import resolve

    if snapshot is None:
        snapshot = SNAPSHOT_DIR / LOCKFILES[name]
    if not isinstance(snapshot, Snapshot):
        snapshot = Snapshot.load(snapshot)
    return resolve("dataset", name)(snapshot, **params)
