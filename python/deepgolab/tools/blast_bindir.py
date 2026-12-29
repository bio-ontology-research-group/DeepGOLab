"""(BLAST+ wrapper taking an explicit bin directory; used by the official CAFA3 dataset. To be unified with tools/blast.py.)

NCBI BLAST+ ``blastp`` wrapper with the same 12-column tabular layout as the DIAMOND wrapper.

CAFA's baseline README (github.com/yuxjiang/CAFA2, baselines/README.txt) builds the BLAST baseline from
``blastp`` tabular output of NCBI BLAST+ 2.2.29+.  This module runs that tool; it is *not* registered in
``deepgolab.tools.__all__`` because the binary is not on PATH by default: pass ``bin_dir`` (the directory with
``blastp`` and ``makeblastdb``, e.g. the unpacked ``blast_plus`` resource of
``snapshots/cafa3_official.yaml``)
or put BLAST+ on PATH.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import polars as pl

from deepgolab.hits import HitTable
from deepgolab.tools import ToolNotFound, read_m8, run, threads_arg, workdir

OUTFMT = [
    "6",
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "evalue",
    "bitscore",
    "qlen",
    "slen",
    "qstart",
    "qend",
    "sstart",
    "send",
]


def _exe(name: str, bin_dir: str | Path | None) -> str:
    if bin_dir is not None:
        p = Path(bin_dir) / name
        if not p.is_file():
            raise ToolNotFound(f"{name} not found in {bin_dir}")
        if not os.access(p, os.X_OK):  # the snapshot unpacker writes members as 0644
            p.chmod(p.stat().st_mode | 0o100)
        return str(p)
    exe = shutil.which(name)
    if exe is None:
        raise ToolNotFound(f"{name} not found on PATH; pass bin_dir (BLAST+ bin directory)")
    return exe


def version(bin_dir: str | Path | None = None) -> str:
    """``2.2.29+`` for ``blastp: 2.2.29+``."""
    out = subprocess.run([_exe("blastp", bin_dir), "-version"], capture_output=True, text=True, check=False)
    m = re.search(r"blastp:\s*(\S+)", out.stdout + out.stderr)
    return m.group(1) if m else (out.stdout + out.stderr).strip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def search(
    query_fasta: str | Path,
    target_fasta: str | Path,
    out: str | Path | None = None,
    *,
    bin_dir: str | Path | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    threads: int | None = None,
    extra=(),
    cache_dir: str | Path | None = None,
) -> HitTable:
    """``makeblastdb`` + ``blastp`` with BLAST's defaults (BLOSUM62, gapped, e-value 10, 500 targets per
    query).

    Sequence ids are used as they are (no ``-parse_seqids``); ``pident`` is BLAST's percentage of identical
    positions over the alignment length, the quantity the CAFA BLAST baseline scores with.  With
    ``cache_dir`` the result is stored there under a hash of both inputs and all parameters and reused.
    """
    query_fasta, target_fasta = Path(query_fasta).resolve(), Path(target_fasta).resolve()
    ver = version(bin_dir)
    key = hashlib.sha256(
        repr(
            (
                _sha256(query_fasta),
                _sha256(target_fasta),
                ver,
                evalue,
                max_target_seqs,
                [str(x) for x in extra],
            )
        ).encode()
    ).hexdigest()
    cached = Path(cache_dir) / f"blast-{key[:20]}.parquet" if cache_dir else None
    meta = {
        "tool": "blastp",
        "version": ver,
        "evalue": evalue,
        "max_target_seqs": max_target_seqs,
        "extra": [str(x) for x in extra],
        "query_sha256": _sha256(query_fasta),
        "target_sha256": _sha256(target_fasta),
        "outfmt": " ".join(OUTFMT),
    }
    if cached is not None and cached.exists():
        return HitTable(pl.read_parquet(cached), dict(meta, cache=str(cached)))
    with workdir("blast") as wd:
        db = wd / "db"
        run([_exe("makeblastdb", bin_dir), "-in", target_fasta, "-dbtype", "prot", "-out", db])
        raw = wd / "hits.tsv"
        cmd = [
            _exe("blastp", bin_dir),
            "-query",
            str(query_fasta),
            "-db",
            str(db),
            "-out",
            str(raw),
            "-outfmt",
            " ".join(OUTFMT),
            "-evalue",
            str(evalue),
            "-max_target_seqs",
            str(max_target_seqs),
            "-num_threads",
            str(threads_arg(threads)),
        ] + [str(x) for x in extra]
        run(cmd, cwd=wd)
        parquet = Path(out).with_suffix(".parquet") if out else (cached or wd / "hits.parquet")
        parquet.parent.mkdir(parents=True, exist_ok=True)
        frame = read_m8(raw, parquet, uniprot_ids=False)
    meta["command"] = shlex.join(cmd)
    return HitTable(frame, meta)
