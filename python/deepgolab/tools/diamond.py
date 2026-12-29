"""DIAMOND wrapper: ``makedb`` and ``blastp`` with the 12-column tabular output used by deepgolab."""
from __future__ import annotations

import shlex
from pathlib import Path

from deepgolab.hits import HitTable
from deepgolab.tools import read_m8, require, run, threads_arg, version, workdir

_SENS = {"fast", "mid-sensitive", "sensitive", "more-sensitive", "very-sensitive", "ultra-sensitive", ""}

OUTFMT = ["6", "qseqid", "sseqid", "pident", "length", "evalue", "bitscore", "qlen", "slen", "qstart", "qend", "sstart", "send"]


def makedb(fasta: str | Path, db: str | Path, threads: int | None = None) -> list[str]:
    """Build a DIAMOND database ``db`` (``.dmnd`` is appended by diamond) from a FASTA file."""
    exe = require("diamond")
    cmd = [exe, "makedb", "--in", str(fasta), "-d", str(db), "--threads", str(threads_arg(threads))]
    run(cmd)
    return cmd


def search(
    query_fasta: str | Path,
    target: str | Path,
    out: str | Path,
    *,
    sensitivity: str = "more-sensitive",
    evalue: float = 1e-3,
    max_target_seqs: int = 0,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``diamond blastp``; ``target`` is a FASTA file (a database is built in a work directory under
    $TMPDIR) or an existing ``.dmnd`` database. ``out`` is the Parquet path of the result
    (the suffix is set to ``.parquet``); the raw tab file is deleted with the work directory.

    ``max_target_seqs=0`` means all hits (DIAMOND's ``-k0``). Self hits are kept. pident, qcov and tcov
    are percentages; qcov/tcov are alignment span over sequence length.
    """
    if sensitivity not in _SENS:
        raise ValueError(f"sensitivity {sensitivity!r} not one of {sorted(_SENS)}")
    exe = require("diamond")
    out = Path(out).with_suffix(".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    target = Path(target).resolve()
    query_fasta = Path(query_fasta).resolve()
    with workdir("diamond", keep_workdir) as wd:
        if target.suffix == ".dmnd":
            db = target
        else:
            db = wd / "target"
            makedb(target, db, threads)
        raw = wd / "hits.tsv"
        cmd = [
            exe, "blastp", "-q", str(query_fasta), "-d", str(db), "-o", str(raw), "--outfmt", *OUTFMT,
            "-e", str(evalue), "-k", str(max_target_seqs), "--threads", str(threads_arg(threads)),
        ]
        if sensitivity:
            cmd.append(f"--{sensitivity}")
        cmd += [str(x) for x in extra]
        run(cmd, cwd=wd)
        frame = read_m8(raw, out)
    meta = {
        "tool": "diamond", "version": version("diamond"), "command": shlex.join(cmd),
        "sensitivity": sensitivity, "evalue": evalue, "max_target_seqs": max_target_seqs,
        "query": str(query_fasta), "target": str(target),
    }
    return HitTable(frame, meta)
