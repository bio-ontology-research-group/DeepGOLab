"""Thin, version-recording wrappers around external sequence tools (diamond, mmseqs).

Every run happens in a work directory below ``$TMPDIR`` (never ``/tmp`` unless ``$TMPDIR`` says so),
records the tool version and the full command line in ``HitTable.meta`` and reads the tabular output
with a streaming polars scan, so that files of 10^8 rows never sit in memory as text.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import polars as pl

from deepgolab.hits import HitTable

__all__ = [
    "ToolError", "ToolNotFound", "blast", "diamond", "foldseek", "hmmer", "mmseqs", "read_m8",
    "require", "run", "tool_root", "version", "workdir",
]

_BINARIES = {
    "diamond": "diamond", "mmseqs": "mmseqs", "blastp": "blastp", "psiblast": "psiblast",
    "makeblastdb": "makeblastdb", "phmmer": "phmmer", "jackhmmer": "jackhmmer", "foldseek": "foldseek",
}
_VERSION_CMD = {
    "diamond": ["diamond", "version"], "mmseqs": ["mmseqs", "version"],
    "blastp": ["blastp", "-version"], "psiblast": ["psiblast", "-version"],
    "makeblastdb": ["makeblastdb", "-version"], "phmmer": ["phmmer", "-h"],
    "jackhmmer": ["jackhmmer", "-h"], "foldseek": ["foldseek", "version"],
}
_version_cache: dict[str, str] = {}

M8_FIELDS = ("query", "target", "pident", "alnlen", "evalue", "bits", "qlen", "tlen", "qstart", "qend", "tstart", "tend")


class ToolNotFound(RuntimeError):
    """The external binary is not on PATH."""


class ToolError(RuntimeError):
    """The external binary exited with an error."""


def tool_root() -> Path:
    """``$PROTFUNC_DATA/tools``: where deepgolab looks for binaries that are not on PATH.

    deepgolab never installs anything system-wide; `docs/baselines.md` says how to unpack BLAST+,
    HMMER and Foldseek below this directory (``<package>/bin/<binary>``).
    """
    root = os.environ.get("PROTFUNC_DATA") or (Path.home() / ".cache" / "protfunc")
    return Path(root) / "tools"


def _find(binary: str) -> str | None:
    exe = shutil.which(binary)
    if exe is not None:
        return exe
    for cand in sorted(tool_root().glob(f"*/bin/{binary}")) + sorted(tool_root().glob(f"*/{binary}")):
        if os.access(cand, os.X_OK):
            return str(cand)
    return None


def require(name: str) -> str:
    exe = _find(_BINARIES.get(name, name))
    if exe is None:
        raise ToolNotFound(
            f"external tool {name!r} not found on PATH. Install it (e.g. `conda install -c bioconda {name}`) "
            f"or put the binary on PATH or under {tool_root()}/<package>/bin/; deepgolab does not bundle it."
        )
    return exe


def version(name: str) -> str:
    """Version string of an external tool, e.g. ``diamond`` -> ``2.1.11``. Cached per process."""
    if name not in _VERSION_CMD:
        raise KeyError(f"unknown tool {name!r}; known: {sorted(_VERSION_CMD)}")
    exe = require(name)
    if name not in _version_cache:
        out = subprocess.run([exe, *_VERSION_CMD[name][1:]], capture_output=True, text=True, check=False)
        text = (out.stdout + out.stderr).strip()
        if name in ("phmmer", "jackhmmer"):  # `-h` prints "# HMMER 3.4 (Aug 2023)" and then the usage
            text = next((ln for ln in text.splitlines() if "HMMER" in ln), text)
        m = re.search(r"(\d[\w.+\-~]*)", text.replace("diamond version", ""))
        _version_cache[name] = m.group(1) if m else text
    return _version_cache[name]


def _tmp_root() -> Path:
    root = Path(os.environ.get("TMPDIR") or Path.home() / "tmp")
    root.mkdir(parents=True, exist_ok=True)
    return root


@contextmanager
def workdir(prefix: str, keep: bool | str | os.PathLike = False) -> Iterator[Path]:
    """A fresh directory under $TMPDIR, removed afterwards unless ``keep`` (True, or a path to use)."""
    if keep and keep is not True:
        p = Path(keep)
        p.mkdir(parents=True, exist_ok=True)
        yield p
        return
    p = Path(tempfile.mkdtemp(prefix=f"protfunc-{prefix}-", dir=_tmp_root()))
    try:
        yield p
    finally:
        if not keep:
            shutil.rmtree(p, ignore_errors=True)


def run(cmd: Sequence[str], cwd: Path | None = None) -> str:
    """Run a command, return stderr+stdout text; raise ToolError with the tail of the output."""
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-15:])
        raise ToolError(f"command failed (exit {p.returncode}): {' '.join(map(str, cmd))}\n{tail}")
    return p.stdout + p.stderr


def threads_arg(threads: int | None) -> int:
    if threads:
        return int(threads)
    env = os.environ.get("PROTFUNC_THREADS")
    return int(env) if env else (os.cpu_count() or 1)


def read_m8(path: str | Path, out_parquet: str | Path | None = None, uniprot_ids: bool = True) -> pl.DataFrame:
    """Stream the 12-column tab output into a HitTable-shaped frame (qcov/tcov computed, percent).

    Uses ``scan_csv`` and, with ``out_parquet``, ``sink_parquet`` so the text is never fully in memory;
    the returned frame is read back from that Parquet file. pident of both tools is already a percentage.
    With ``uniprot_ids`` a UniProt FASTA header id ``sp|P68871|HBB_HUMAN`` becomes the accession ``P68871``
    (MMseqs2 does this itself, DIAMOND keeps the whole id, so the two tools would otherwise disagree).
    """
    schema = {
        "query": pl.Utf8, "target": pl.Utf8, "pident": pl.Float64, "alnlen": pl.Int64, "evalue": pl.Float64,
        "bits": pl.Float64, "qlen": pl.Int64, "tlen": pl.Int64, "qstart": pl.Int64, "qend": pl.Int64,
        "tstart": pl.Int64, "tend": pl.Int64,
    }
    lf = pl.scan_csv(str(path), separator="\t", has_header=False, new_columns=list(schema), schema=schema)
    acc = r"^(?:sp|tr)\|([^|]+)\|.*$"
    ids = [pl.col("query"), pl.col("target")]
    if uniprot_ids:
        ids = [pl.col(c).str.replace(acc, "${1}") for c in ("query", "target")]
    lf = lf.select(
        ids[0].alias("query"),
        ids[1].alias("target"),
        pl.col("pident").cast(pl.Float32),
        pl.col("alnlen").cast(pl.Int32).alias("length"),
        "evalue",
        pl.col("bits").cast(pl.Float32).alias("bitscore"),
        pl.col("qlen").cast(pl.Int32),
        pl.col("tlen").cast(pl.Int32),
        ((pl.col("qend") - pl.col("qstart")).abs() + 1).truediv(pl.col("qlen")).mul(100).clip(0, 100)
        .cast(pl.Float32).alias("qcov"),
        ((pl.col("tend") - pl.col("tstart")).abs() + 1).truediv(pl.col("tlen")).mul(100).clip(0, 100)
        .cast(pl.Float32).alias("tcov"),
    )
    if out_parquet is not None:
        lf.sink_parquet(str(out_parquet))
        return pl.read_parquet(str(out_parquet))
    return lf.collect()


def hit_table(frame: pl.DataFrame, meta: dict) -> HitTable:
    return HitTable(frame, meta)


from deepgolab.tools import blast, diamond, foldseek, hmmer, mmseqs  # noqa: E402
