"""Foldseek wrapper: structure-to-structure search as a hit table (structure transfer baselines).

``foldseek easy-search`` compares query structures (PDB/mmCIF/AlphaFold models, a file or a
directory) against a database of structures and reports the same twelve columns as the sequence
tools, so the structure-alignment transfer baselines of `docs/baselines.md` (Foldseek best hit,
TM-score-weighted transfer) are the same predictors with another ``hits:`` view.

Two differences from the sequence tools are recorded in ``HitTable.meta``:

* Foldseek's ``fident`` is a *fraction*; it is multiplied by 100 here so that ``pident`` is a
  percentage in every hit table of the library.
* with ``alntmscore=True`` the table gets an extra ``tmscore`` column (Foldseek's TM-score of the
  alignment), which a transfer predictor can use as its weight.

The binary is not bundled: put it on ``PATH`` or below ``$PROTFUNC_DATA/tools``
(``foldseek/bin/foldseek``).
"""
from __future__ import annotations

import shlex
from pathlib import Path

import polars as pl

from deepgolab.hits import HitTable
from deepgolab.tools import require, run, threads_arg, version, workdir

FIELDS = ("query", "target", "fident", "alnlen", "evalue", "bits", "qlen", "tlen",
          "qstart", "qend", "tstart", "tend")


def _read(path: str | Path, with_tm: bool) -> pl.DataFrame:
    names = list(FIELDS) + (["alntmscore"] if with_tm else [])
    schema = dict.fromkeys(names, pl.Float64)
    schema["query"] = schema["target"] = pl.Utf8
    lf = pl.scan_csv(str(path), separator="\t", has_header=False, new_columns=names, schema=schema)
    cols = [
        pl.col("query").str.replace(r"\.(pdb|cif|ent)(\.gz)?$", ""),
        pl.col("target").str.replace(r"\.(pdb|cif|ent)(\.gz)?$", ""),
        (pl.col("fident") * 100).clip(0, 100).cast(pl.Float32).alias("pident"),
        pl.col("alnlen").cast(pl.Int32).alias("length"),
        pl.col("evalue"),
        pl.col("bits").cast(pl.Float32).alias("bitscore"),
        pl.col("qlen").cast(pl.Int32), pl.col("tlen").cast(pl.Int32),
        ((pl.col("qend") - pl.col("qstart")).abs() + 1).truediv(pl.col("qlen")).mul(100).clip(0, 100)
        .cast(pl.Float32).alias("qcov"),
        ((pl.col("tend") - pl.col("tstart")).abs() + 1).truediv(pl.col("tlen")).mul(100).clip(0, 100)
        .cast(pl.Float32).alias("tcov"),
    ]
    if with_tm:
        cols.append(pl.col("alntmscore").cast(pl.Float32).alias("tmscore"))
    return lf.select(cols).collect()


def search(
    query: str | Path,
    target: str | Path,
    out: str | Path,
    *,
    evalue: float = 1e-3,
    max_seqs: int = 1000,
    alignment_type: int | None = None,
    alntmscore: bool = False,
    threads: int | None = None,
    extra=(),
    keep_workdir: bool | str | Path = False,
) -> HitTable:
    """``foldseek easy-search``; ``query`` and ``target`` are structure files or directories.

    ``alignment_type=1`` selects TM-align instead of the 3Di+AA alignment (``--alignment-type 1``).
    ``alntmscore=True`` adds the ``tmscore`` column.  ``pident`` is a percentage (Foldseek's own
    ``fident`` is a fraction).
    """
    exe = require("foldseek")
    query, target = Path(query).resolve(), Path(target).resolve()
    out = Path(out).with_suffix(".parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ",".join(FIELDS + (("alntmscore",) if alntmscore else ()))
    with workdir("foldseek", keep_workdir) as wd:
        raw = wd / "hits.tsv"
        cmd = [
            exe, "easy-search", str(query), str(target), str(raw), str(wd / "tmp"),
            "--format-output", fields, "-e", str(evalue), "--max-seqs", str(max_seqs),
            "--threads", str(threads_arg(threads)), "-v", "1",
        ]
        if alignment_type is not None:
            cmd += ["--alignment-type", str(alignment_type)]
        cmd += [str(x) for x in extra]
        run(cmd, cwd=wd)
        frame = _read(raw, alntmscore)
        frame.write_parquet(out)
    meta = {
        "tool": "foldseek", "version": version("foldseek"), "command": shlex.join(cmd), "evalue": evalue,
        "max_seqs": max_seqs, "alignment_type": alignment_type, "alntmscore": alntmscore,
        "query": str(query), "target": str(target),
    }
    return HitTable(frame, meta)
