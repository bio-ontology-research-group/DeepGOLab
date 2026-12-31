"""Make an :class:`~deepgolab.features.store.EmbeddingStore` a downloadable part of the library.

A packaged store is **three files** (no thousands of small ones), as

    <encoder-id>/
        pooled.npy          [n, dim] float16/float32, one array
        index.parquet       key (sha256 of the sequence), row, length, truncated
        manifest.json       model, hub revision, layer, pooling, dtype, truncation, tool versions,
                            number of proteins and the sha256 and size of the two files above

packed into one ``<encoder-id>.tar.gz``.  ``snapshots/embeddings.yaml`` pins one such archive per
model, so ``deepgolab data fetch embeddings`` (and :func:`fetch_store`) downloads it, verifies it
against the lockfile sha256, unpacks it into the content-addressed resource store and installs it
under ``$PROTFUNC_DATA/embeddings/<encoder-id>/`` as a normal, writable store.  After that a recipe
reads it like any other store, and a featurizer computes only the sequences it does not contain.

The index carries ``key`` (the store key, sha1 of the upper-cased sequence, as written by
``seq_key``) plus the sequence ``length`` and whether it was ``truncated``, because that is what a
user needs to judge a vector without having the FASTA.

::

    python -m deepgolab.features.package pack  --store $PROTFUNC_DATA/embeddings/<id> --out DIR \\
        [--fasta all.fasta]
    python -m deepgolab.features.package install DIR [--root $PROTFUNC_DATA/embeddings]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from deepgolab._checkout import ROOT as CHECKOUT

from .store import _HEADER_LEN, EmbeddingStore, seq_key

MANIFEST = "manifest.json"
INDEX = "index.parquet"
POOLED = "pooled.npy"
SNAPSHOT = "embeddings.yaml"
CHUNK = 1 << 20


def sha256_of(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    out = {"numpy": np.__version__, "pyarrow": pa.__version__}
    for mod in ("torch", "transformers"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover - not installed where the package is only read
            pass
    return out


def pack(store_dir: str | os.PathLike, out_dir: str | os.PathLike, *, fasta: str | os.PathLike | None = None,
         stats: dict | None = None, archive: bool = True) -> dict:
    """Write ``pooled.npy``, ``index.parquet`` and ``manifest.json`` (and the tar.gz) for one store.

    `fasta` (ids = store keys) supplies the sequence length of every row, so that the index can say
    which rows were truncated; without it the length columns are null.  `stats` is the
    ``stats.json`` the extraction wrote: its model, revision, throughput and truncation counts go
    into the manifest.
    """
    store_dir = Path(store_dir)
    meta = json.loads((store_dir / "meta.json").read_text())
    store = EmbeddingStore(store_dir.parent, store_dir.name, create=False)
    keys = store.keys()
    out_dir = Path(out_dir) / store_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = np.array([store._idx[k] for k in keys], dtype=np.int64)
    n, dim, dtype = len(keys), int(meta["dim"]), np.dtype(meta["dtype"])
    src = np.memmap(store_dir / POOLED, dtype=dtype, mode="r", offset=_HEADER_LEN,
                    shape=(int(rows.max()) + 1 if n else 0, dim))
    dest = out_dir / POOLED                      # rows renumbered 0..n-1 in index order, no holes
    with open(dest, "wb") as fh:
        fh.write(_npy_header_for(dtype, (n, dim)))
        for lo in range(0, n, 8192):
            np.asarray(src[rows[lo:lo + 8192]]).tofile(fh)

    lengths: list[int] | None = None
    if fasta is not None:
        from .extract import read_fasta

        by_key = {}
        for ident, seq in read_fasta(fasta):
            s = seq.strip().upper()
            by_key.setdefault(ident if len(ident) == 40 else seq_key(s), len(s))
        lengths = [by_key.get(k, -1) for k in keys]
        if any(v < 0 for v in lengths):
            missing = sum(v < 0 for v in lengths)
            raise ValueError(f"{missing} of {n} store keys are not in {fasta}: wrong FASTA?")

    cfg_meta = dict(meta.get("config") or {})
    # A store whose rows come from somewhere else (DeepGO-SE ships ESM-2 3B vectors) has only the
    # `config` its builder wrote.  The extraction's `stats.json` is the authoritative record of the
    # model that produced the rows, so it wins for the fields both of them have.
    for field in ("model", "max_len", "long"):
        if stats and stats.get(field) is not None:
            cfg_meta[field] = stats[field]
    max_len = cfg_meta.get("max_len")
    table = {"key": pa.array(keys, pa.string()), "row": pa.array(np.arange(n), pa.int64())}
    if lengths is not None:
        table["length"] = pa.array(lengths, pa.int32())
        table["truncated"] = pa.array([max_len is not None and v > max_len for v in lengths], pa.bool_())
    pq.write_table(pa.table(table), out_dir / INDEX, compression="zstd")

    cfg = cfg_meta
    manifest = {
        "encoder_id": store_dir.name,
        "model": cfg.get("model"),
        "model_revision": (stats or {}).get("revision"),
        "layer": cfg.get("layer"),
        "pooling": cfg.get("pooling"),
        "max_len": max_len,
        "long": cfg.get("long"),
        "dtype": meta["dtype"],
        "dim": dim,
        "n_proteins": n,
        "n_truncated": int(sum(table["truncated"].to_pylist())) if lengths is not None else None,
        "residues": int(sum(lengths)) if lengths is not None else None,
        "key": "sha1 of the upper-cased sequence (deepgolab.features.store.seq_key)",
        "packed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool_versions": _versions(),
        "extraction": {k: (stats or {}).get(k) for k in
                       ("device", "token_budget", "seconds", "proteins_per_s", "residues_per_s",
                        "truncated", "residues_computed")} if stats else None,
        "files": {},
    }
    for fn in (POOLED, INDEX):
        p = out_dir / fn
        manifest["files"][fn] = {"sha256": sha256_of(p), "size": p.stat().st_size}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")

    if archive:
        tgz = Path(out_dir).parent / f"{store_dir.name}.tar.gz"
        tmp = tgz.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:   # float16 hardly compresses: level 1
            for fn in (MANIFEST, INDEX, POOLED):
                tar.add(out_dir / fn, arcname=f"{store_dir.name}/{fn}")
        os.replace(tmp, tgz)
        manifest["archive"] = {"name": tgz.name, "sha256": sha256_of(tgz), "size": tgz.stat().st_size}
        (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _npy_header_for(dtype: np.dtype, shape: tuple[int, int]) -> bytes:
    """A 256-byte .npy header, the layout EmbeddingStore expects (see ``store._npy_header``)."""
    from .store import _npy_header

    return _npy_header(dtype, shape)


def install(packed_dir: str | os.PathLike, root: str | os.PathLike, *, verify: bool = True,
            force: bool = False) -> Path:
    """Install a packed store under ``<root>/<encoder-id>/`` as a normal, writable EmbeddingStore.

    Verifies the two files against the manifest's sha256 first (`verify`).  An existing store at
    that path is left alone unless `force`: a store that already holds rows must not be silently
    replaced by the downloaded one (it may hold more).
    """
    packed_dir = Path(packed_dir)
    if not (packed_dir / MANIFEST).exists():         # an unpacked archive has one directory inside
        inner = [p for p in packed_dir.iterdir() if (p / MANIFEST).exists()]
        if len(inner) != 1:
            raise FileNotFoundError(f"no {MANIFEST} in {packed_dir}")
        packed_dir = inner[0]
    manifest = json.loads((packed_dir / MANIFEST).read_text())
    if verify:
        for fn, rec in manifest["files"].items():
            got = sha256_of(packed_dir / fn)
            if got != rec["sha256"]:
                raise ValueError(f"{fn} of {packed_dir} has sha256 {got}, manifest says {rec['sha256']}")
    dest = Path(root) / manifest["encoder_id"]
    if dest.exists() and not force:
        return dest
    tmp = Path(root) / f".{manifest['encoder_id']}.installing.{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "index").mkdir(parents=True)
    shutil.copyfile(packed_dir / POOLED, tmp / POOLED)
    shutil.copyfile(packed_dir / INDEX, tmp / "index" / "part-00000000.parquet")
    (tmp / "meta.json").write_text(json.dumps(
        {"encoder": manifest["encoder_id"], "dim": manifest["dim"], "dtype": manifest["dtype"],
         "config": {"model": manifest["model"], "layer": manifest["layer"], "pooling": manifest["pooling"],
                    "max_len": manifest["max_len"], "long": manifest["long"], "dtype": manifest["dtype"]},
         "model_revision": manifest.get("model_revision"), "installed_from": manifest.get("packed_at")},
        indent=1) + "\n")
    shutil.copyfile(packed_dir / MANIFEST, tmp / MANIFEST)
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(tmp, dest)
    return dest


def fetch_store(resource: str, *, snapshot: str | os.PathLike | None = None,
                root: str | os.PathLike | None = None) -> EmbeddingStore:
    """Fetch the embedding resource `resource` of ``snapshots/embeddings.yaml``, install it, open it.

    The URLs in that lockfile are placeholders until the user decides where to host the files
    (see ``reports/embed.md``); a resource whose url still starts with ``PLACEHOLDER`` raises, with
    the local path the files would come from.
    """
    from ..snapshot import Snapshot, data_root

    snap = Snapshot.load(snapshot or CHECKOUT / "snapshots" / SNAPSHOT)
    r = snap.resource(resource)
    if r.url.startswith("PLACEHOLDER"):
        raise RuntimeError(
            f"embedding resource {resource!r} has no download URL yet (the host is not decided; see "
            f"reports/embed.md). Install it from a local copy: "
            f"python -m deepgolab.features.package install <dir with {MANIFEST}>")
    snap.fetch([resource])
    root = Path(root) if root else data_root() / "embeddings"
    root.mkdir(parents=True, exist_ok=True)
    dest = install(snap.path(resource), root)
    return EmbeddingStore(root, dest.name, create=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--store", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--fasta", default=None)
    a.add_argument("--stats", default=None)
    a.add_argument("--no-archive", action="store_true")
    b = sub.add_parser("install")
    b.add_argument("dir")
    b.add_argument("--root", default=None)
    b.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "pack":
        stats = json.loads(Path(args.stats).read_text()) if args.stats else None
        print(json.dumps(pack(args.store, args.out, fasta=args.fasta, stats=stats,
                              archive=not args.no_archive), indent=1))
    else:
        from ..snapshot import data_root

        print(install(args.dir, args.root or data_root() / "embeddings", force=args.force))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
