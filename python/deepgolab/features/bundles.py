"""Resolve published feature inputs using the checksums installed with DeepGO Lab."""

import json
from pathlib import Path

from ..pretrained import digest
from ..snapshot import ChecksumError, Resource, Snapshot, SnapshotFile


def catalog():
    """Return the label-free input files and their provenance."""
    return json.loads(Path(__file__).with_name("feature_catalog.json").read_text())


def resolve(name, *, directory=None, base_url=None, root=None):
    """Verify a local file or fetch it from an explicit mirror into the snapshot cache."""
    if (directory is None) == (base_url is None):
        raise ValueError("Supply either directory or base_url")
    meta = catalog().get(name)
    if not meta:
        raise ValueError(f"Unknown feature bundle {name!r}")
    if directory is not None:
        path = Path(directory) / meta["file"]
    else:
        resource = Resource(
            name=name, url=f"{base_url.rstrip('/')}/{meta['file']}", sha256=meta["sha256"], size=meta["bytes"]
        )
        snapshot = Snapshot(SnapshotFile(name="features-v1", resources=[resource]), root=root)
        snapshot.fetch()
        path = snapshot.path(name)
    if path.stat().st_size != meta["bytes"] or digest(path) != meta["sha256"]:
        raise ChecksumError(f"Feature file does not match {name}")
    return path
