"""Slow test and benchmark on a full GOA file.

Needs `goa_human.gaf.gz` from https://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/ in
`$PROTFUNC_DATA/goa/` or `/mnt/data2/leechuck/protfunc-data/goa/`; skipped when absent.

The expected numbers are not hard-coded (the file changes every month): they are recomputed
from the same file with `zcat | awk`, i.e. against an independent implementation.
Run with `pytest -m slow -s tests/annot/test_goa_slow.py` to see the benchmark line.
"""
from __future__ import annotations

import gzip
import os
import resource
import time
from collections import Counter
from pathlib import Path

import pytest
from deepgolab.annotations import AnnotationSet

CANDIDATES = [
    Path(os.environ.get("PROTFUNC_DATA", Path.home() / ".cache" / "protfunc")) / "goa",
    Path("/mnt/data2/leechuck/protfunc-data/goa"),
]


def _goa() -> Path | None:
    for d in CANDIDATES:
        p = d / "goa_human.gaf.gz"
        if p.exists():
            return p
    return None


def _awk_reference(path: Path) -> dict:
    """Independent pass over the same file with the python gzip reader (the role of
    `zcat | awk -F'\\t'`): row count, evidence histogram, distinct proteins and terms."""
    rows = 0
    ev: Counter[str] = Counter()
    proteins: set[str] = set()
    terms: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 15:
                continue
            rows += 1
            ev[c[6]] += 1
            proteins.add(c[1])
            terms.add(c[4])
    return {"rows": rows, "evidence": dict(ev), "proteins": len(proteins), "terms": len(terms)}


@pytest.mark.slow
def test_goa_human_matches_a_plain_text_pass(capsys):
    path = _goa()
    if path is None:
        pytest.skip("goa_human.gaf.gz not downloaded")
    ref = _awk_reference(path)

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.perf_counter()
    a = AnnotationSet.read_gaf(path, db=None)
    dt = time.perf_counter() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    assert len(a) == ref["rows"]
    assert len(a.proteins()) == ref["proteins"]
    assert len(a.terms()) == ref["terms"]
    counts = dict(zip(a.counts("evidence")["evidence"], a.counts("evidence")["n"]))
    assert counts == ref["evidence"]

    with capsys.disabled():
        print(
            f"\n[benchmark] {path.name}: {len(a)} rows in {dt:.2f} s "
            f"= {len(a) / dt / 1e6:.2f} M rows/s; "
            f"peak RSS {peak / 1024:.0f} MiB (+{(peak - before) / 1024:.0f} MiB)"
        )


@pytest.mark.slow
def test_goa_human_db_filter_and_labels():
    path = _goa()
    if path is None:
        pytest.skip("goa_human.gaf.gz not downloaded")
    all_rows = AnnotationSet.read_gaf(path, db=None)
    up = AnnotationSet.read_gaf(path, db="UniProtKB")
    # independent count of column 1 == "UniProtKB", the role of `zcat | awk -F'\t' '$1=="UniProtKB"'`
    n_ref = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("!") and line.split("\t", 1)[0] == "UniProtKB":
                n_ref += 1
    assert len(up) == n_ref
    assert len(up) <= len(all_rows)
    # the experimental subset is a strict subset and carries only experimental codes
    from deepgolab.annotations import EXPERIMENTAL

    exp = up.filter(evidence=EXPERIMENTAL)
    assert 0 < len(exp) < len(up)
    assert set(exp.table.column("evidence").to_pylist()) <= set(EXPERIMENTAL)
