"""Regenerate the human-readable summary only from completed score files."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BRANCHES = {"mf": "Molecular function", "bp": "Biological process", "cc": "Cellular component"}


def report(root):
    def load(name):
        path = root / (name + ".json")
        if path.exists():
            return json.loads(path.read_text())

    def link(key, label):
        return f"[{label}]({key}.json)"

    lines = [
        "# Retraining results",
        "",
        datetime.now(ZoneInfo("Asia/Riyadh")).strftime("Collected %d %B %Y at %H:%M Riyadh"),
        "",
        "Only completed score files appear below. "
        "The [audit](reproduction-status.md) describes the methods and tolerances. "
        "See [why scores differ](score-discrepancies.md) for the interpretation.",
        "",
        "## PU-GO compared with ordinary cross-entropy",
        "",
        "Values are raw Fmax for PU-GO followed by its baseline. Only the ten-model averages "
        "are comparable with the published ensemble targets.",
        "",
        "| Branch | First seed | Ten seeds | Targets matched |",
        "|---|---:|---:|---:|",
    ]
    for a, label in BRANCHES.items():
        key = "pugo-" + a
        arms = ("pu_ranking_multi", "bce")
        row = [label]
        for suffix, method in [("", "raw"), ("-ensemble", "raw_mean")]:
            result = load(key + suffix)
            if result:
                text = " / ".join(f"{result[k][method]['fmax']:.5f}" for k in arms)
                row.append(link(key + suffix, text))
            else:
                row.append("Pending")
        row.append(f"{sum(result[k]['within_tolerance'] for k in arms)} of 2" if result else "Pending")
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            "## Validation averaging",
            "",
            "Both rules use the same training trajectory. The match count uses batch averaging. "
            "DeepGO-SE here refers to the InterPro preprint baseline. "
            "See the [journal comparison](deepgose-versions.json).",
            "",
            "| Method and branch | Batch epoch | Protein epoch | Targets matched |",
            "|---|---:|---:|---:|",
        ]
    )
    prefixes = {"zero": "DeepGOZero", "held": "DeepGOZero zero-shot", "se": "DeepGO-SE"}
    for key in (f"{prefix}-{branch}" for prefix in prefixes for branch in BRANCHES):
        result = load(key)
        prefix, branch = key.split("-")
        label = prefixes[prefix] + " " + BRANCHES[branch].lower()
        if result:
            scores = result["batch"]["scores"]
            count = sum(v["passed"] for v in scores.values())
            lines.append(
                f"| {link(key, label)} | {result['batch']['epoch']} | "
                f"{result['protein']['epoch']} | {count} of {len(scores)} |"
            )
        else:
            lines.append(f"| {label} | Pending | Pending | Pending |")
    lines.extend(
        [
            "",
            "## TALE models",
            "",
            "Individual Fmax measurements use the same test rows. The paper reports ensemble results only.",
            "",
            "| Branch and member | Released | Original retraining | Revised retraining |",
            "|---|---:|---:|---:|",
        ]
    )
    controls = json.loads(Path(__file__).with_name("tale-member-controls.json").read_text())
    for member, pair in controls.items():
        key = "filtered-" + member
        result = load(key)
        value = link(key, f"{result['filtered']['tale.fmax']:.5f}") if result else "Pending"
        lines.append(
            f"| {BRANCHES[member[:2]]} {member[-1]} | {pair['released']['tale.fmax']:.5f} | "
            f"{pair['unfiltered']['tale.fmax']:.5f} | {value} |"
        )
    lines.extend(
        [
            "",
            "## TALE ensembles",
            "",
            "Counts include Fmax and precision–recall area. The two TALE+ columns differ only "
            "on proteins without similarity hits.",
            "",
            "| Training and branch | TALE | TALE+ equation | TALE+ script |",
            "|---|---:|---:|---:|",
        ]
    )
    for kind, label in (("retrained", "Original"), ("filtered", "Revised")):
        for a, branch in BRANCHES.items():
            if kind == "filtered" and a == "bp":
                continue
            row = [label + " " + branch.lower()]
            for model, rule in (("TALE", "equation"), ("TALE+", "equation"), ("TALE+", "script")):
                key = f"retrained-{rule}-606236" if kind == "retrained" else f"filtered-{a}-{rule}"
                result = load(key)
                if result is None and kind == "retrained" and a != "bp":
                    key = f"tale-{rule}"
                    result = load(key)
                if result is None:
                    row.append("Pending")
                    continue
                count = sum(v["within_0.005"] for v in result[a][model].values())
                row.append(link(key, f"{count} of 2"))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "reports"
    partial = root / "retraining-results.partial"
    partial.write_text(report(root))
    partial.replace(root / "retraining-results.md")
