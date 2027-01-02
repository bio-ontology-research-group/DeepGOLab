"""Normalize the targeted measures in each method's native scoring report."""

from __future__ import annotations

import math


def comparisons(method, aspect, report, *, tolerance=0.005):
    """Return only the preselected targets, never the best of multiple scoring variants."""
    if method == "protnote":
        pairs = [(key, report["targets"][key], report[key]) for key in ("macro_map", "micro_map")]
    elif method == "tale":
        rows = report[aspect]
        pairs = [
            (
                f"{name} {metric.split('.')[-1]}",
                rows[name][metric]["published"],
                rows[name][metric]["obtained"],
            )
            for name in ("TALE", "TALE+", "DIAMONDScore")
            for metric in ("tale.fmax", "tale.auprc")
        ]
    elif method == "pugo":
        pairs = [
            (
                {"pu_ranking_multi": "PU-GO", "bce": "BCE"}.get(key, key)
                + " Fmax"
                + (
                    f" ({row['selected_mode']})" if row.get("selected_mode", "raw_mean") != "raw_mean" else ""
                ),
                row["target_fmax"],
                row.get("selected_scores", row["raw_mean"])["fmax"],
            )
            for key, row in report.items()
            if isinstance(row, dict) and "raw_mean" in row and "target_fmax" in row
        ]
    elif method == "deepgo":
        row = report[aspect]
        pairs = [(key, target, row["rounded"][key]) for key, target in row["published"].items()]
    elif method == "deepgose":
        pairs = [(k, report["published"][k], report["scores"][k]) for k in report["scores"]]
    elif method == "deepgozero":
        pairs = [
            (f"{term} {col}", ref, value)
            for term, row in report["terms"].items()
            for col, ref, value in zip(report["columns"], row["published"], row["obtained"], strict=True)
        ]
    elif method == "deepfri2":
        row = report["branches"][aspect.upper()]
        pairs = [
            (name, entry["published"], entry["library"])
            for key, name, entry in (
                ("cafa.fmax", "Fmax", row),
                ("cafa.wfmax", "Weighted Fmax", row["weighted"]),
            )
            if key in row.get("selected_metrics", ("cafa.fmax", "cafa.wfmax"))
        ]
    elif method == "deepfri":
        row = report[aspect]
        pairs = [("GearNet Fmax", row["published"], row["fmax"])]
    elif method in ("clean", "deepgraphgo", "pfresgo"):
        name = "weighted_f1" if method == "clean" else "fmax"
        pairs = [(name, report["published"], report[name])]
    else:
        raise ValueError("Unknown scoring protocol")
    results = []
    for metric, reference, value in pairs:
        distance = method == "deepgose" and metric == "smin"
        for x in (reference, value):
            if x is not None and (not math.isfinite(x) or x < 0 or (not distance and x > 1)):
                raise ValueError("Score outside the metric range")
        if reference is None or (value is None and method != "deepfri"):
            raise ValueError("Missing score or target")
        delta = value - reference if value is not None else None
        results.append(
            dict(
                metric=metric,
                reference=reference,
                obtained=value,
                difference=delta,
                within_tolerance=None if delta is None else abs(delta) <= (0.05 if distance else tolerance),
            )
        )
    return results


def write_comparison(dest, spec, aspect, report, released):
    tolerance = getattr(getattr(spec, "evaluation", None), "tolerance", 0.005)
    rows = comparisons(spec.method, aspect, report, tolerance=tolerance)
    source = (
        "released weights"
        if released or (spec.method == "clean" and not spec.training.enabled)
        else "retraining"
    )
    if spec.method == "deepgo":
        source = "archived predictions, historical threshold rounding"
    if spec.method == "deepgozero":
        source = "released ROC curves and predictions"
    if spec.method == "protnote" and released:
        source = "released logits"
    if spec.method == "deepfri":
        source = report[aspect].get("training_source", source)
    lines = [
        f"# {spec.method} · {aspect} · {source}",
        "",
        "The absolute tolerance is 0.05 for Smin and 0.005 for the other scores."
        if spec.method == "deepgose"
        else f"Each match uses an absolute tolerance of {tolerance:g}. The individual measures are separate claims.",
        "",
    ]
    if spec.method == "deepfri":
        lines += [
            "GearNet evaluated an official checkpoint. The exact file and preprocessing are uncertain.",
            "",
        ]
        if not released:
            activation = {"relu": "ReLU", "elu": "ELU"}.get(spec.graph_activation, spec.graph_activation)
            pooling = "exclude padding" if spec.mask_padding else "include padding"
            lines += [
                f"Training used {activation} graph layers. "
                f"Graph sums {pooling} during training and validation.",
                "",
            ]
        row = report[aspect]
        if row.get("initial_zero_denominators"):
            lines += [
                f"Initial precision values with a zero denominator = {row['initial_zero_denominators']}. "
                f"Grouping ties gives {row['grouped_ties']:.6f} as a diagnostic only.",
                "",
            ]
    elif spec.method == "deepgo":
        raw_matches = report[aspect]["unrounded"]["matches"]
        lines += [
            "DeepGO Table 3 uses five measures. The comparison rounds predictions before thresholding. "
            f"Without that step, {raw_matches} of 5 measures match to two decimal places.",
            "",
        ]
    elif spec.method == "tale":
        lines += [f"The no-hit rule is {spec.no_hit}. DIAMOND alone is the similarity control.", ""]
    elif spec.method == "pugo":
        lines += ["Compare the paired controls before drawing conclusions about the loss function.", ""]
    elif spec.method == "deepfri2":
        lines += [f"Model stage is {spec.stage}.", ""]
    lines += ["| Measure | Published | Obtained | Difference |", "|---|---:|---:|---:|"]
    for row in rows:
        value = row["obtained"]
        result = "undefined | unknown" if value is None else f"{value:.6f} | {row['difference']:+.6f}"
        lines.append(f"| {row['metric']} | {row['reference']:.6f} | {result} |")
    passed = sum(r["within_tolerance"] is True for r in rows)
    lines += ["", f"{passed} of {len(rows)} measures within tolerance."]
    (dest / "comparison.md").write_text("\n".join(lines) + "\n")
    return rows
