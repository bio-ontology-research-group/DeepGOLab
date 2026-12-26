"""Collects the metrics.parquet of runs/deepfri_go_identity* and runs/deepfri_ec_flat into the markdown
tables of docs/reproductions/deepfri.md (not collected by pytest).
   python tests/integration/collect_deepfri_tables.py"""

import polars as pl

CUTS = (30, 40, 50, 70, 95)
NAMES = {
    "naive": "Naive (N_f/N)",
    "naive_max": "Naive (N_f/max N)",
    "blast_identity": "BLAST (max identity)",
    "blast_identity_e3": "BLAST (max identity, e<=1e-3)",
    "diamond_score": "DiamondScore",
    "diamond_blast": "DiamondBLAST",
}
ORDER = list(NAMES)


def go_frame():
    fr = []
    for c in CUTS:
        d = pl.read_parquet(f"runs/deepfri_go_identity{c}/metrics.parquet")
        fr.append(
            d.select(pl.lit(c).alias("cut"), "aspect", "predictor", pl.col("metric").alias("m"), "value")
        )
    d = pl.concat(fr)
    return d.with_columns(
        pl.col("m").replace({"fmax": "fmax", "aupr_micro": "aupr_micro", "aupr_macro": "aupr_macro"})
    )


def ec_frame():
    d = pl.read_parquet("runs/deepfri_ec_flat/metrics.parquet")
    d = d.with_columns(pl.col("split").str.replace("identity_", "").cast(pl.Int64).alias("cut"))
    return d.unpivot(
        index=["cut", "aspect", "predictor"], on=["fmax", "aupr_micro", "aupr_macro"], variable_name="m"
    )


def table(d, aspect, m):
    lines = [
        f"| {aspect.upper()} {m} | " + " | ".join(f"<{c}%" for c in CUTS) + " |",
        "|---|" + "---|" * len(CUTS),
    ]
    for p in ORDER:
        vals = []
        for c in CUTS:
            v = d.filter(
                (pl.col("cut") == c)
                & (pl.col("aspect") == aspect)
                & (pl.col("predictor") == p)
                & (pl.col("m") == m)
            )["value"].to_list()
            vals.append(f"{v[0]:.3f}" if v else "")
        lines.append(f"| {NAMES[p]} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    for title, d, aspects in (("GO", go_frame(), ("mf", "bp", "cc")), ("EC", ec_frame(), ("ec",))):
        print(f"## {title}\n")
        for a in aspects:
            for m in ("fmax", "aupr_micro", "aupr_macro"):
                print(table(d, a, m), "\n")


def leak_tables(name):
    import json

    r = json.load(open(f"runs/deepfri_leak_{name}/leak.json"))
    out = []
    for tool in ("diamond", "mmseqs"):
        for key, what in (("shorter/train+valid", "identity over the shorter sequence (cd-hit style)"),
                          ("global80/train+valid", "identity of alignments covering >= 80 % of both sequences")):
            out.append(f"{name.upper()}, {tool}, {what}, against train+valid\n")
            out.append("| subset | test chains | with no hit | >= cut-off | >= cut-off + 10 | >= 95 % | max |")
            out.append("|---|---|---|---|---|---|---|")
            for c, x in r[tool][key].items():
                out.append(f"| <{c}% | {x['n']} | {x['n_no_hit']} | {x['n_at_or_above_cutoff']} "
                           f"({100 * x['n_at_or_above_cutoff'] / x['n']:.0f} %) | {x['n_above_cutoff_plus_10']} "
                           f"| {x['histogram']['>=95']} | {x['max']:.0f} |")
            out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    for n in ("go", "ec"):
        print("## leak", n, "\n")
        print(leak_tables(n))
