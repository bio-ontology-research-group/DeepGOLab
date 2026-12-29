"""NCBI BLAST+ wrappers: ``makeblastdb``, ``blastp`` and ``psiblast``.

The CAFA BLAST baseline (Radivojac 2013, Jiang 2016, Zhou 2019) and the BLAST-KNN of
GOLabeler/NetGO are defined on NCBI ``blastp``, not on DIAMOND; `docs/baselines.md` records where
the two differ.  The output columns are the twelve of :func:`deepgolab.tools.read_m8`, so a BLAST hit
table and a DIAMOND hit table are interchangeable inputs of every transfer predictor.

The binaries are not bundled.  Put them on ``PATH`` or unpack the official tarball below
``$PROTFUNC_DATA/tools`` (``ncbi-blast-<version>+/bin/blastp``), which
:func:`deepgolab.tools.require` searches.
"""
from __future__ import annotations

import shlex
from pathlib import Path

import polars as pl

from deepgolab.hits import HitTable
from deepgolab.tools import read_m8, require, run, threads_arg, version, workdir

#: ``-outfmt 6`` fields in the order of :data:`deepgolab.tools.M8_FIELDS`
OUTFMT = "6 qseqid sseqid pident length evalue bitscore qlen slen qstart qend sstart send"


def makedb(fasta: str | Path, db: str | Path) -> list[str]:
    """``makeblastdb -dbtype prot``; returns the command line that was run."""
    exe = require("makeblastdb")
    cmd = [exe, "-in", str(fasta), "-dbtype", "prot", "-out", str(db)]
    run(cmd)
    return cmd


def _search(
    program: str,
    query_fasta: str | Path,
    target: str | Path,
    out: str | Path,
    *,
    evalue: float,
    max_target_seqs: int,
    threads: int | None,
    extra,
    keep_workdir,
    db_meta: dict,
) -> HitTable:
    exe = require(program)
    query_fasta, target = Path(query_fasta).resolve(), Path(target).resolve()
    out = Path(out).with_suffix(".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    with workdir(program, keep_workdir) as wd:
        if target.is_file() and target.suffix in (".fasta", ".fa", ".faa", ".fas"):
            db = wd / "target"
            makedb(target, db)
        else:
            db = target
        raw = wd / "hits.tsv"
        cmd = [
            exe, "-query", str(query_fasta), "-db", str(db), "-out", str(raw), "-outfmt", OUTFMT,
            "-evalue", str(evalue), "-max_target_seqs", str(max_target_seqs),
            "-num_threads", str(threads_arg(threads)),
        ] + [str(x) for x in extra]
        run(cmd, cwd=wd)
        frame = read_m8(raw, out)
        if program == "psiblast":
            # psiblast writes `Search has CONVERGED!` between the iterations of its -outfmt 6 output
            frame = frame.filter(pl.col("target").is_not_null()
                                 & ~pl.col("query").str.starts_with("Search has"))
            frame.write_parquet(out)
    meta = {
        "tool": program, "version": version(program), "command": shlex.join(cmd), "evalue": evalue,
        "max_target_seqs": max_target_seqs, "query": str(query_fasta), "target": str(target), **db_meta,
    }
    return HitTable(frame, meta)


def search(
    query_fasta: str | Path,
    target: str | Path,
    out: str | Path,
    *,
    evalue: float = 1e-3,
    max_target_seqs: int = 500,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``blastp`` of ``query_fasta`` against ``target`` (a FASTA file or an existing BLAST database).

    ``max_target_seqs`` is BLAST's own limit on the number of reported subjects (BLAST has no "all");
    the default 500 is BLAST's.  Self hits are kept.  ``pident`` is a percentage, as in the DIAMOND
    wrapper, and ``qcov``/``tcov`` are the alignment span over the sequence length.
    """
    return _search("blastp", query_fasta, target, out, evalue=evalue, max_target_seqs=max_target_seqs,
                   threads=threads, extra=extra, keep_workdir=keep_workdir, db_meta={})


def psiblast(
    query_fasta: str | Path,
    target: str | Path,
    out: str | Path,
    *,
    num_iterations: int = 3,
    inclusion_ethresh: float = 1e-4,
    evalue: float = 1e-3,
    max_target_seqs: int = 500,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``psiblast`` with ``-num_iterations`` and ``-inclusion_ethresh``.

    CAFA1 built the profiles on NCBI ``nr`` (``-j 3 -h 0.0001``) and then searched the experimental
    database with them; this wrapper iterates on ``target`` itself, because ``nr`` is far outside the
    data budget of this library.  ``docs/baselines.md`` records the difference.  The reported
    ``bitscore``/``evalue`` are those of the last iteration.
    """
    e = [str(x) for x in extra] + ["-num_iterations", str(num_iterations),
                                   "-inclusion_ethresh", str(inclusion_ethresh)]
    return _search("psiblast", query_fasta, target, out, evalue=evalue, max_target_seqs=max_target_seqs,
                   threads=threads, extra=e, keep_workdir=keep_workdir,
                   db_meta={"num_iterations": num_iterations, "inclusion_ethresh": inclusion_ethresh,
                            "profile_database": str(Path(target).resolve())})
