"""Content-addressed cache for the expensive intermediate results of a run.

Everything is keyed by the sha256 of a canonical JSON description of *how* the artefact was produced
(dataset identity and resource hashes, ontology release, label policy, fold ids, predictor parameters,
library version).  Nothing that was not computed is ever written: an entry is written to a temporary
file and renamed into place only after the producer returned.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepgolab.types import ProteinTermMatrix

CACHE_VERSION = 1


def data_root() -> Path:
    return Path(os.environ.get("PROTFUNC_DATA", Path.home() / ".cache" / "protfunc"))


def content_key(payload: Any) -> str:
    """sha256 of the canonical JSON form of ``payload``."""
    text = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


class Cache:
    """``$PROTFUNC_DATA/cache/<kind>/<key>...``;  ``force`` recomputes and overwrites."""

    def __init__(self, root: Path | None = None, *, enabled: bool = True, force: bool = False):
        self.root = Path(root) if root is not None else data_root() / "cache"
        self.enabled = bool(enabled)
        self.force = bool(force)
        self.stats: dict[str, int] = {"hit": 0, "miss": 0, "write": 0}
        self.entries: list[dict[str, str]] = []

    # ---- plumbing ------------------------------------------------------------------------------
    def _dir(self, kind: str, key: str) -> Path:
        return self.root / kind / key[:2] / key

    def record(self, kind: str, key: str, hit: bool) -> None:
        self.stats["hit" if hit else "miss"] += 1
        self.entries.append({"kind": kind, "key": key, "state": "hit" if hit else "computed"})

    # ---- matrices ------------------------------------------------------------------------------
    def matrix(self, kind: str, payload: Any, produce: Callable[[], ProteinTermMatrix]) -> ProteinTermMatrix:
        """Cache a ``ProteinTermMatrix`` (``.npz``)."""
        key = content_key({"v": CACHE_VERSION, **payload})
        path = self._dir(kind, key) / "matrix.npz"
        if self.enabled and not self.force and path.exists():
            try:
                m = ProteinTermMatrix.load(path)
                self.record(kind, key, True)
                return m
            except (OSError, ValueError, KeyError):  # a truncated or outdated entry is simply recomputed
                shutil.rmtree(path.parent, ignore_errors=True)
        value = produce()
        self.record(kind, key, False)
        if self.enabled:
            self._write_matrix(path, value)
        return value

    def _write_matrix(self, path: Path, value: ProteinTermMatrix) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".tmp-{os.getpid()}.npz"
        value.save(tmp)
        tmp.with_suffix(".npz").replace(path)
        self.stats["write"] += 1

    # ---- directories (datasets, fitted predictors) ----------------------------------------------
    def directory(self, kind: str, payload: Any, produce: Callable[[Path], None]) -> tuple[Path, bool]:
        """Cache a whole directory; ``produce(dir)`` fills a temporary directory.

        Returns ``(path, hit)``.  The directory is marked complete with a ``.done`` file, so a crashed
        producer never yields a half-written cache entry.
        """
        key = content_key({"v": CACHE_VERSION, **payload})
        path = self._dir(kind, key)
        if self.enabled and not self.force and (path / ".done").exists():
            self.record(kind, key, True)
            return path, True
        shutil.rmtree(path, ignore_errors=True)
        tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        produce(tmp)
        (tmp / ".done").write_text("ok\n")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.replace(path)
        self.record(kind, key, False)
        self.stats["write"] += 1
        return path, False
