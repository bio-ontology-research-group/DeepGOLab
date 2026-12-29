"""Leak report of the published identity subsets of DeepFRI (docs/reproductions/deepfri.md, "Leak report").

For every test chain of the published test set: the maximum sequence identity to any train (and train+valid)
chain found by our own searches, then the summary per published subset `<30/40/50/70/95 %`.  Two identity
measures, both from the alignments of the search:

* `pident`: identical residues / alignment length (what DIAMOND and MMseqs2 report; local alignment),
* `shorter`: identical residues / length of the shorter sequence = pident * length / min(qlen, tlen), which is
  how cd-hit counts identity (the tool of the DeepFRI paper's split),
* `global80`: pident, but only alignments that cover at least 80 % of both sequences count (a global identity,
  as in clustering with a coverage requirement).

Searches: the DIAMOND table of the dataset (`--ultra-sensitive -e 10 -k0`) and, as a second tool, MMseqs2
(`-s 7.5 -e 10`).  A chain without any hit counts as identity 0.  Not collected by pytest.

    python tests/integration/probe_deepfri_leak.py deepfri_go OUTDIR [--threads 8] [--mmseqs]
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from deepgolab.datasets import build_dataset
from deepgolab.tools import mmseqs, workdir

CUTOFFS = (30, 40, 50, 70, 95)
BINS = (30, 40, 50, 70, 90, 95)


def max_identity(
    table: pl.DataFrame, queries: list[str], targets: set[str], measure: str
) -> dict[str, float]:
    t = table.filter(pl.col("target").is_in(list(targets)) & pl.col("query").is_in(queries))
    if measure == "shorter":
        ident = pl.col("pident") * pl.col("length") / pl.min_horizontal("qlen", "tlen")
    elif measure == "global80":  # pident of alignments that cover >= 80 % of both sequences, else 0
        t = t.filter(pl.min_horizontal("qcov", "tcov") >= 80)
        ident = pl.col("pident")
    else:
        ident = pl.col("pident")
    g = t.with_columns(ident.clip(0, 100).alias("id")).group_by("query").agg(pl.col("id").max())
    d = dict(zip(g["query"].to_list(), g["id"].to_list()))
    return {q: float(d.get(q, 0.0)) for q in queries}


def summarize(ds, table: pl.DataFrame, label: str) -> dict:
    pub = ds.splits["published"]
    fold = dict(zip(pub.proteins.tolist(), pub.fold.tolist()))
    train = {p for p, f in fold.items() if f == "train"}
    trval = train | {p for p, f in fold.items() if f == "valid"}
    out: dict = {"hits": label, "n_rows": table.height}
    for measure in ("pident", "shorter", "global80"):
        for tname, tset in (("train", train), ("train+valid", trval)):
            test_all = [p for p, f in fold.items() if f == "test"]
            mx = max_identity(table, test_all, tset, measure)
            rows = {}
            for c in CUTOFFS:
                sub = ds.splits[f"identity_{c}"]
                q = sub.ids("test").tolist()
                v = sorted(mx[p] for p in q)
                hist = {f"<{BINS[0]}": sum(x < BINS[0] for x in v)}
                for lo, hi in zip(BINS, BINS[1:]):
                    hist[f"{lo}-{hi}"] = sum(lo <= x < hi for x in v)
                hist[f">={BINS[-1]}"] = sum(x >= BINS[-1] for x in v)
                rows[str(c)] = {
                    "n": len(q),
                    "max": round(v[-1], 2),
                    "median": round(v[len(v) // 2], 2),
                    "n_no_hit": sum(x == 0 for x in v),
                    "n_at_or_above_cutoff": sum(x >= c for x in v),
                    "n_above_cutoff_plus_10": sum(x >= c + 10 for x in v),
                    "histogram": hist,
                }
            out[f"{measure}/{tname}"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mmseqs", action="store_true")
    a = ap.parse_args()
    ds = build_dataset(a.dataset, diamond_threads=a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hits = ds.proteins.views["hits:diamond"]
    res = {"dataset": a.dataset, "diamond": summarize(ds, hits.table, "diamond"), "diamond_meta": hits.meta}
    if a.mmseqs:
        pub = ds.splits["published"]
        seqs = ds.proteins.views["sequence"]
        fold = dict(zip(pub.proteins.tolist(), pub.fold.tolist()))
        with workdir("deepfri_leak") as wd:
            (wd / "q.fa").write_text("".join(f">{p}\n{seqs[p]}\n" for p, f in fold.items() if f == "test"))
            (wd / "db.fa").write_text(
                "".join(f">{p}\n{seqs[p]}\n" for p, f in fold.items() if f in ("train", "valid"))
            )
            h = mmseqs.search(
                wd / "q.fa", wd / "db.fa", wd / "mm", sensitivity=7.5, evalue=10.0, threads=a.threads
            )
        res["mmseqs"] = summarize(ds, h.table, "mmseqs")
        res["mmseqs_meta"] = h.meta
    (out / "leak.json").write_text(json.dumps(res, indent=1, default=str))
    for tool in ("diamond", "mmseqs"):
        if tool not in res:
            continue
        for key, rows in res[tool].items():
            if "/" not in key:
                continue
            print(f"\n{tool} {key}")
            for c, r in rows.items():
                print(
                    f"  <{c}%: n={r['n']} max={r['max']} median={r['median']} no_hit={r['n_no_hit']} "
                    f">=cutoff={r['n_at_or_above_cutoff']} >=cutoff+10={r['n_above_cutoff_plus_10']}"
                )


if __name__ == "__main__":
    main()
