"""On-disk cache of protein embeddings keyed by encoder id and by the sha1 of the sequence.

Layout (one directory per encoder id)::

    <root>/<encoder-id>/
        meta.json                   the encoder configuration (checked when the store is reopened)
        .lock                       flock file: one writer at a time
        pooled.npy                  [n_rows, dim] float16/float32, grows by appending (valid .npy file)
        index/part-<n>.parquet      key (sha1 hex), row   -- one immutable file per ``put``
        residue/shard-<n>.npy       concatenated per-residue arrays [sum(len), dim] of one ``put_residue``
        residue/index/part-<n>.parquet   key, shard, offset, length

Rules that make it safe with one writer and many readers (e.g. DataLoader workers):

* rows are appended to ``pooled.npy`` and flushed *before* the index part that points at them is renamed
  into place (atomic ``os.replace``); a reader only trusts rows listed in the index;
* an index part is written under a temporary name and renamed, so a reader sees a part completely or not;
* a crash leaves at most unreferenced rows at the end of ``pooled.npy``; the next writer truncates them;
* writers take an exclusive ``flock``; identical sequences (same key) are stored once.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..registry import register

_HEADER_LEN = 256  # fixed .npy header size, so the row count can be rewritten in place


def seq_key(sequence: str) -> str:
    """sha1 (hex) of the upper-cased sequence: the identity of a row in the store."""
    return hashlib.sha1(sequence.strip().upper().encode("ascii", "replace")).hexdigest()


def encoder_id(model: str, layer: int | str = -1, pooling: str = "mean", max_len: int | None = 1022,
               dtype: str = "float16", long: str = "truncate") -> str:
    """Directory-safe id for (model, layer, pooling, max_len, dtype[, long-sequence mode])."""
    m = re.sub(r"[^A-Za-z0-9._-]+", "_", model.rstrip("/").split("/")[-1] if "/" in model else model)
    s = f"{m}.L{layer}.{pooling}.len{max_len}.{dtype}"
    return s if long == "truncate" else f"{s}.{long}"


def _npy_header(dtype: np.dtype, shape: tuple[int, int]) -> bytes:
    d = {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": shape}
    body = repr(d).encode("latin1")
    pad = _HEADER_LEN - 10 - len(body) - 1
    if pad < 0:
        raise ValueError("npy header too long")
    return b"\x93NUMPY\x01\x00" + (_HEADER_LEN - 10).to_bytes(2, "little") + body + b" " * pad + b"\n"


class EmbeddingStore:
    """Memory-mapped store of pooled (and optionally per-residue) embeddings.

    ``dim`` and ``dtype`` are fixed at creation and recorded in ``meta.json`` together with ``config``
    (the free-form encoder configuration). Keys are sequence hashes (``seq_key``); methods that take
    ``keys`` accept those strings.
    """

    def __init__(self, root: str | os.PathLike, encoder: str, dim: int | None = None, dtype: str = "float16",
                 config: dict | None = None, create: bool = True):
        self.dir = Path(root) / encoder
        self.encoder = encoder
        meta_path = self.dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if dim is not None and meta["dim"] != dim:
                raise ValueError(f"store {encoder} has dim {meta['dim']}, requested {dim}")
            if dtype and meta["dtype"] != dtype and dim is not None:
                raise ValueError(f"store {encoder} has dtype {meta['dtype']}, requested {dtype}")
        else:
            if not create or dim is None:
                raise FileNotFoundError(f"no store {self.dir}; give dim to create it")
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "index").mkdir(exist_ok=True)
            meta = {"encoder": encoder, "dim": int(dim), "dtype": dtype, "config": config or {}}
            with self._lock():
                if not meta_path.exists():
                    self._atomic_write(meta_path, json.dumps(meta, indent=1).encode())
                else:
                    meta = json.loads(meta_path.read_text())
        self.dim: int = int(meta["dim"])
        self.dtype = np.dtype(meta["dtype"])
        self.config: dict = meta["config"]
        self._reset_cache()

    # ---- pickling (DataLoader workers): drop memmaps and caches -------------------------------------
    def __getstate__(self):
        d = dict(self.__dict__)
        for k in ("_idx", "_parts", "_mm", "_mm_rows", "_ridx", "_rparts", "_shards"):
            d.pop(k, None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._reset_cache()

    def _reset_cache(self):
        self._idx: dict[str, int] = {}
        self._parts: set[str] = set()
        self._mm = None
        self._mm_rows = 0
        self._ridx: dict[str, tuple[int, int, int]] = {}
        self._rparts: set[str] = set()
        self._shards: dict[int, np.ndarray] = {}

    # ---- low level helpers --------------------------------------------------------------------------
    @contextmanager
    def _lock(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / ".lock", "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @staticmethod
    def _write_part(dirpath: Path, table: pa.Table) -> None:
        dirpath.mkdir(parents=True, exist_ok=True)
        existing = [int(p.stem.split("-")[1]) for p in dirpath.glob("part-*.parquet")]
        n = max(existing, default=-1) + 1
        tmp = dirpath / f".part-{n:08d}.{os.getpid()}.tmp"
        pq.write_table(table, tmp)
        os.replace(tmp, dirpath / f"part-{n:08d}.parquet")

    def _refresh(self) -> None:
        d = self.dir / "index"
        names = {p.name for p in d.glob("part-*.parquet")} if d.exists() else set()
        for name in sorted(names - self._parts):
            t = pq.read_table(d / name)
            self._idx.update(zip(t["key"].to_pylist(), t["row"].to_pylist()))
            self._parts.add(name)

    def _refresh_residue(self) -> None:
        d = self.dir / "residue" / "index"
        names = {p.name for p in d.glob("part-*.parquet")} if d.exists() else set()
        for name in sorted(names - self._rparts):
            t = pq.read_table(d / name)
            for k, s, o, n in zip(*(t[c].to_pylist() for c in ("key", "shard", "offset", "length"))):
                self._ridx[k] = (s, o, n)
            self._rparts.add(name)

    # ---- queries ------------------------------------------------------------------------------------
    def __len__(self) -> int:
        self._refresh()
        return len(self._idx)

    def keys(self) -> list[str]:
        self._refresh()
        return list(self._idx)

    def missing(self, keys: Iterable[str]) -> list[str]:
        """Keys (deduplicated, order kept) that have no pooled row yet."""
        self._refresh()
        out, seen = [], set()
        for k in keys:
            if k not in self._idx and k not in seen:
                out.append(k)
                seen.add(k)
        return out

    def missing_residue(self, keys: Iterable[str]) -> list[str]:
        self._refresh_residue()
        out, seen = [], set()
        for k in keys:
            if k not in self._ridx and k not in seen:
                out.append(k)
                seen.add(k)
        return out

    def __contains__(self, key: str) -> bool:
        if key in self._idx:
            return True
        self._refresh()
        return key in self._idx

    def _open_mm(self, rows: int) -> np.ndarray:
        if self._mm is None or self._mm_rows < rows:
            self._mm = np.memmap(self.dir / "pooled.npy", dtype=self.dtype, mode="r", offset=_HEADER_LEN,
                                 shape=(rows, self.dim))
            self._mm_rows = rows
        return self._mm

    def get(self, keys: Sequence[str], dtype: str | np.dtype | None = "float32") -> np.ndarray:
        """Rows for `keys` in that order, converted to `dtype` (None keeps the stored dtype)."""
        keys = list(keys)
        rows = np.empty(len(keys), dtype=np.int64)
        for i, k in enumerate(keys):
            r = self._idx.get(k)
            if r is None:
                self._refresh()
                r = self._idx.get(k)
                if r is None:
                    raise KeyError(f"{k} not in store {self.encoder}")
            rows[i] = r
        if len(keys) == 0:
            return np.zeros((0, self.dim), dtype=dtype or self.dtype)
        mm = self._open_mm(int(rows.max()) + 1)
        out = np.asarray(mm[rows])
        return out if dtype is None else out.astype(dtype, copy=False)

    def get_residue(self, keys: Sequence[str], dtype: str | np.dtype | None = "float32") -> list[np.ndarray]:
        """Per-residue arrays [len, dim] for `keys`."""
        out = []
        for k in keys:
            loc = self._ridx.get(k)
            if loc is None:
                self._refresh_residue()
                loc = self._ridx.get(k)
                if loc is None:
                    raise KeyError(f"{k} has no per-residue embedding in store {self.encoder}")
            s, o, n = loc
            sh = self._shards.get(s)
            if sh is None:
                sh = np.load(self.dir / "residue" / f"shard-{s:08d}.npy", mmap_mode="r")
                self._shards[s] = sh
            a = np.asarray(sh[o:o + n])
            out.append(a if dtype is None else a.astype(dtype, copy=False))
        return out

    # ---- writing ------------------------------------------------------------------------------------
    def put(self, keys: Sequence[str], array: np.ndarray) -> int:
        """Append rows for keys not yet present (first occurrence wins). Returns the number added."""
        array = np.asarray(array)
        keys = list(keys)
        if array.ndim != 2 or array.shape != (len(keys), self.dim):
            raise ValueError(f"array shape {array.shape} != ({len(keys)}, {self.dim})")
        with self._lock():
            self._refresh()
            take, seen = [], set()
            for i, k in enumerate(keys):
                if k not in self._idx and k not in seen:
                    take.append(i)
                    seen.add(k)
            if not take:
                return 0
            n0 = len(self._idx)
            data = np.ascontiguousarray(array[take].astype(self.dtype, copy=False))
            path = self.dir / "pooled.npy"
            if not path.exists():
                with open(path, "wb") as f:
                    f.write(_npy_header(self.dtype, (0, self.dim)))
            with open(path, "r+b") as f:
                f.truncate(_HEADER_LEN + n0 * self.dim * self.dtype.itemsize)  # drop rows of a crashed put
                f.seek(0, os.SEEK_END)
                f.write(data.tobytes())
                f.flush()
                os.fsync(f.fileno())
                f.seek(0)
                f.write(_npy_header(self.dtype, (n0 + len(take), self.dim)))
                f.flush()
            tbl = pa.table({"key": [keys[i] for i in take], "row": np.arange(n0, n0 + len(take), dtype=np.int64)})
            self._write_part(self.dir / "index", tbl)
            self._mm = None
            self._refresh()
            return len(take)

    def put_residue(self, keys: Sequence[str], arrays: Sequence[np.ndarray]) -> int:
        """Store per-residue arrays [len_i, dim] as one new shard. Keys already present are skipped."""
        keys = list(keys)
        if len(keys) != len(arrays):
            raise ValueError("keys and arrays differ in length")
        with self._lock():
            self._refresh_residue()
            take, seen = [], set()
            for i, k in enumerate(keys):
                if k not in self._ridx and k not in seen:
                    take.append(i)
                    seen.add(k)
            if not take:
                return 0
            rdir = self.dir / "residue"
            rdir.mkdir(exist_ok=True)
            shard = max((int(p.stem.split("-")[1]) for p in rdir.glob("shard-*.npy")), default=-1) + 1
            parts = [np.asarray(arrays[i]).astype(self.dtype, copy=False) for i in take]
            if any(p.ndim != 2 or p.shape[1] != self.dim for p in parts):
                raise ValueError(f"per-residue arrays must be [len, {self.dim}]")
            lengths = np.array([len(p) for p in parts], dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            tmp = rdir / f".shard-{shard:08d}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                np.save(f, np.concatenate(parts, axis=0) if parts else np.zeros((0, self.dim), self.dtype))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, rdir / f"shard-{shard:08d}.npy")
            tbl = pa.table({"key": [keys[i] for i in take], "shard": np.full(len(take), shard, dtype=np.int64),
                            "offset": offsets, "length": lengths})
            self._write_part(rdir / "index", tbl)
            self._refresh_residue()
            return len(take)

    def compact(self) -> None:
        """Merge the index parts into one file (optional; readers handle many parts)."""
        with self._lock():
            d = self.dir / "index"
            parts = sorted(d.glob("part-*.parquet"))
            if len(parts) < 2:
                return
            t = pa.concat_tables([pq.read_table(p) for p in parts])
            tmp = d / f".merged.{os.getpid()}.tmp"
            pq.write_table(t, tmp)
            os.replace(tmp, parts[-1])
            for p in parts[:-1]:
                p.unlink()
            self._parts = set()
            self._idx = {}


class EmbeddingView:
    """A ProteinSet view: ``get(ids)`` -> [len(ids), dim] float32, read from an EmbeddingStore.

    `id_to_key` maps protein id -> sequence hash (several proteins with the same sequence share a row).
    """

    def __init__(self, store: EmbeddingStore, id_to_key: dict[str, str]):
        self.store = store
        self.id_to_key = id_to_key
        self.shape = (store.dim,)

    def get(self, ids) -> np.ndarray:
        keys = [self.id_to_key[i] for i in ids]
        if self.store.config.get("pooling") == "none":
            return self.store.get_residue(keys)
        return self.store.get(keys)


class Featurizer:
    """Base class: ``compute(proteins) -> view`` (an object with ``get(ids)``).

    `id` names the encoder configuration; the ProteinSet view name is ``embedding:<id>``.
    `output_shape` is the shape of one example as returned by ``view.get`` (without the batch axis).
    """

    id: str = ""
    output_shape: tuple[int, ...] = ()

    @property
    def view_name(self) -> str:
        return f"embedding:{self.id}"

    def compute(self, proteins):  # pragma: no cover - interface
        raise NotImplementedError

    def config(self) -> dict:
        return {}


@register("featurizer", "precomputed")
class Precomputed(Featurizer):
    """Features supplied by the caller as the ProteinSet view ``embedding:<id>`` (any object with ``get(ids)``)."""

    def __init__(self, id: str = "precomputed", shape: tuple[int, ...] | list[int] = (1,)):
        self.id = id
        self.output_shape = tuple(shape)

    def config(self) -> dict:
        return {"id": self.id, "shape": list(self.output_shape)}

    def compute(self, proteins):
        return proteins.views[self.view_name]
