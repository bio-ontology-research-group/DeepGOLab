"""MMseqs2 wrapper: ``easy-search`` (same 12 columns as the DIAMOND wrapper) and clustering."""
from __future__ import annotations

import shlex
from pathlib import Path

import polars as pl

from deepgolab.hits import HitTable
from deepgolab.tools import M8_FIELDS, read_m8, require, run, threads_arg, version, workdir

FORMAT_OUTPUT = ",".join(M8_FIELDS)
CLUSTER_MODES = ("easy-cluster", "easy-linclust", "cluster")


def search(
    query_fasta: str | Path,
    target_fasta: str | Path,
    out: str | Path,
    *,
    sensitivity: float = 5.7,
    evalue: float = 1e-3,
    max_target_seqs: int = 1_000_000,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``mmseqs easy-search`` with ``--format-output`` equal to the DIAMOND columns (pident is a
    percentage in both tools). ``max_target_seqs`` is ``--max-seqs`` (MMseqs2 has no "all"; the default
    10^6 exceeds any realistic target set)."""
    exe = require("mmseqs")
    query_fasta, target_fasta = Path(query_fasta).resolve(), Path(target_fasta).resolve()
    out = Path(out).with_suffix(".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    with workdir("mmseqs", keep_workdir) as wd:
        raw = wd / "hits.tsv"
        cmd = [
            exe, "easy-search", str(query_fasta), str(target_fasta), str(raw), str(wd / "tmp"),
            "--format-output", FORMAT_OUTPUT, "-s", str(sensitivity), "-e", str(evalue),
            "--max-seqs", str(max_target_seqs), "--threads", str(threads_arg(threads)), "-v", "1",
        ] + [str(x) for x in extra]
        run(cmd, cwd=wd)
        frame = read_m8(raw, out)
    meta = {
        "tool": "mmseqs", "version": version("mmseqs"), "command": shlex.join(cmd), "sensitivity": sensitivity,
        "evalue": evalue, "max_target_seqs": max_target_seqs, "query": str(query_fasta),
        "target": str(target_fasta),
    }
    return HitTable(frame, meta)


def cluster(
    fasta: str | Path,
    min_seq_id: float,
    coverage: float = 0.8,
    cov_mode: int = 0,
    mode: str = "easy-cluster",
    *,
    threads: int | None = None,
    extra=(),
    return_meta: bool = False,
    keep_workdir: bool | str | Path = False,
):
    """Cluster a FASTA file; returns ``polars.DataFrame(rep, member)`` (every member once, representatives
    are members of their own cluster). ``min_seq_id`` is a fraction (0.5 = 50 %) as in MMseqs2, ``-c`` is
    ``coverage`` and ``--cov-mode`` ``cov_mode`` (0: both, 1: target, 2: query). ``mode`` is
    ``easy-cluster``, ``easy-linclust`` or ``cluster`` (createdb + cluster + createtsv). With
    ``return_meta`` the result is ``(frame, meta)`` with tool, version and command lines."""
    if mode not in CLUSTER_MODES:
        raise ValueError(f"mode {mode!r} not one of {CLUSTER_MODES}")
    if not 0.0 <= min_seq_id <= 1.0:
        raise ValueError("min_seq_id is a fraction in [0, 1] (MMseqs2 convention)")
    exe = require("mmseqs")
    fasta = Path(fasta).resolve()
    flags = ["--min-seq-id", str(min_seq_id), "-c", str(coverage), "--cov-mode", str(cov_mode),
             "--threads", str(threads_arg(threads)), "-v", "1"] + [str(x) for x in extra]
    cmds: list[list[str]] = []
    with workdir("mmseqs-cluster", keep_workdir) as wd:
        if mode == "cluster":
            cmds = [
                [exe, "createdb", str(fasta), str(wd / "db"), "-v", "1"],
                [exe, "cluster", str(wd / "db"), str(wd / "clu"), str(wd / "tmp"), *flags],
                [exe, "createtsv", str(wd / "db"), str(wd / "db"), str(wd / "clu"), str(wd / "pairs.tsv"), "-v", "1"],
            ]
            tsv = wd / "pairs.tsv"
        else:
            cmds = [[exe, mode, str(fasta), str(wd / "res"), str(wd / "tmp"), *flags]]
            tsv = wd / "res_cluster.tsv"
        for c in cmds:
            run(c, cwd=wd)
        df = pl.read_csv(tsv, separator="\t", has_header=False, new_columns=["rep", "member"],
                         schema={"rep": pl.Utf8, "member": pl.Utf8})
    meta = {"tool": "mmseqs", "version": version("mmseqs"), "mode": mode, "min_seq_id": min_seq_id,
            "coverage": coverage, "cov_mode": cov_mode, "commands": [shlex.join(c) for c in cmds]}
    return (df, meta) if return_meta else df
