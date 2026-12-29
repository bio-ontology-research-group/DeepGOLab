"""HMMER3 wrappers: ``phmmer`` and ``jackhmmer`` (profile transfer baselines).

``phmmer`` searches single sequences against a sequence database with a profile built from the query
alone; ``jackhmmer`` iterates that search.  Both are used in the literature as the "profile" variant
of the BLAST transfer baseline (`docs/baselines.md`).

HMMER's tabular output has no percentage identity, so ``HitTable.pident`` is null for these tables
and ``length``/``qcov``/``tcov`` come from the envelope coordinates of the best domain
(``--domtblout``).  A transfer predictor that needs ``pident`` (the CAFA BLAST baseline) therefore
cannot run on a HMMER table; the e-value and bit-score baselines can.

The binaries are not bundled: put them on ``PATH`` or below ``$PROTFUNC_DATA/tools``
(``hmmer/bin/phmmer``).
"""
from __future__ import annotations

import shlex
from pathlib import Path

import polars as pl

from deepgolab.hits import HitTable
from deepgolab.tools import require, run, threads_arg, version, workdir

#: 0-based positions in a `--domtblout` line (HMMER3 manual, "domain hits table"):
#: 0 target name, 2 tlen, 3 query name, 5 qlen, 6 full E-value, 7 full score, 13 this domain's
#: score, 15/16 hmm from/to, 19/20 env from/to.  deepgolab reports the FULL-sequence e-value and
#: bit-score (the analogue of BLAST's) and takes the coordinates from the best-scoring domain.
_DOM = {"target": 0, "tlen": 2, "query": 3, "qlen": 5, "evalue": 6, "bitscore": 7,
        "dom_score": 13, "hmm_from": 15, "hmm_to": 16, "env_from": 19, "env_to": 20}


def read_domtbl(path: str | Path, uniprot_ids: bool = True) -> pl.DataFrame:
    """Read a ``--domtblout`` file into a HitTable-shaped frame (best domain per query/target pair).

    In ``phmmer``/``jackhmmer`` the *query* sequence is the HMM and the database sequence is the
    "target name" of the table, so column 1 is our ``target`` and column 4 our ``query``.
    """
    rows: list[tuple] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        if len(f) < 22:
            continue
        rows.append((f[_DOM["target"]], f[_DOM["query"]], float(f[_DOM["tlen"]]), float(f[_DOM["qlen"]]),
                     float(f[_DOM["evalue"]]), float(f[_DOM["bitscore"]]), float(f[_DOM["dom_score"]]),
                     int(f[_DOM["env_from"]]), int(f[_DOM["env_to"]]),
                     int(f[_DOM["hmm_from"]]), int(f[_DOM["hmm_to"]])))
    frame = pl.DataFrame(
        rows,
        schema=["target", "query", "tlen", "qlen", "evalue", "bitscore", "dom_score",
                "env_from", "env_to", "hmm_from", "hmm_to"],
        orient="row",
    )
    if frame.height == 0:
        frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("pident"))
    acc = r"^(?:sp|tr)\|([^|]+)\|.*$"
    ids = [pl.col(c).str.replace(acc, "${1}") if uniprot_ids else pl.col(c) for c in ("query", "target")]
    frame = frame.sort("dom_score", descending=True)
    frame = frame.select(
        ids[0].alias("query"), ids[1].alias("target"),
        pl.lit(None, dtype=pl.Float32).alias("pident"),
        (pl.col("env_to") - pl.col("env_from") + 1).cast(pl.Int32).alias("length"),
        pl.col("evalue"), pl.col("bitscore").cast(pl.Float32),
        pl.col("qlen").cast(pl.Int32), pl.col("tlen").cast(pl.Int32),
        ((pl.col("hmm_to") - pl.col("hmm_from") + 1) / pl.col("qlen") * 100).clip(0, 100)
        .cast(pl.Float32).alias("qcov"),
        ((pl.col("env_to") - pl.col("env_from") + 1) / pl.col("tlen") * 100).clip(0, 100)
        .cast(pl.Float32).alias("tcov"),
    )
    if frame.height == 0:
        return frame
    # one row per (query, target): the coordinates of the best-scoring domain
    return frame.unique(subset=["query", "target"], keep="first", maintain_order=True)


def _run(
    program: str,
    query_fasta: str | Path,
    target_fasta: str | Path,
    out: str | Path,
    *,
    evalue: float,
    threads: int | None,
    extra,
    keep_workdir,
    meta_extra: dict,
) -> HitTable:
    exe = require(program)
    query_fasta, target_fasta = Path(query_fasta).resolve(), Path(target_fasta).resolve()
    out = Path(out).with_suffix(".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    with workdir(program, keep_workdir) as wd:
        raw = wd / "hits.domtbl"
        cmd = [exe, "--domtblout", str(raw), "-E", str(evalue), "--cpu", str(threads_arg(threads)),
               "-o", "/dev/null"] + [str(x) for x in extra] + [str(query_fasta), str(target_fasta)]
        run(cmd, cwd=wd)
        frame = read_domtbl(raw)
        frame.write_parquet(out)
    meta = {
        "tool": program, "version": version(program), "command": shlex.join(cmd), "evalue": evalue,
        "query": str(query_fasta), "target": str(target_fasta), **meta_extra,
    }
    return HitTable(frame, meta)


def phmmer(
    query_fasta: str | Path,
    target_fasta: str | Path,
    out: str | Path,
    *,
    evalue: float = 1e-3,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``phmmer`` of every query against a sequence database (both FASTA)."""
    return _run("phmmer", query_fasta, target_fasta, out, evalue=evalue, threads=threads, extra=extra,
                keep_workdir=keep_workdir, meta_extra={})


def jackhmmer(
    query_fasta: str | Path,
    target_fasta: str | Path,
    out: str | Path,
    *,
    evalue: float = 1e-3,
    iterations: int = 3,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``jackhmmer -N <iterations>``: the iterated profile search; the table is the last round."""
    e = [str(x) for x in extra] + ["-N", str(iterations)]
    return _run("jackhmmer", query_fasta, target_fasta, out, evalue=evalue, threads=threads, extra=e,
                keep_workdir=keep_workdir, meta_extra={"iterations": iterations})
