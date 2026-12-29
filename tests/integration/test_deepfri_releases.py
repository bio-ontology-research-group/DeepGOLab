"""Keep the DeepFRI queue aligned with archived checks and optionally repeat them."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def test_deepfri_reference_tables():
    queue = yaml.safe_load((BENCH / "next.yaml").read_text())
    table = json.loads((BENCH / "deepfri-targets.json").read_text())
    first = json.loads((BENCH / "deepfri-checks.json").read_text())
    second = json.loads((BENCH / "deepfri2-checks.json").read_text())
    assert table.keys() == second.keys() == {"MF", "BP", "CC"}
    assert queue["deepfri"]["source"] == queue["deepfri2"]["source"]
    assert queue["deepfri2"]["stages"] == ["sequence", "structure", "fusion"]
    for branch, row in table.items():
        key = branch.lower()
        assert first[key]["go_order_checked"]
        assert row["missing_sequences"] == row["test_id_overlap"] == 0
        assert second[branch]["labels"] == row["labels"]
        for metric in ("test_fmax", "test_weighted_fmax"):
            assert queue["deepfri"]["targets"][metric][key] == row[metric]["deepFRI"]
            for stage in queue["deepfri2"]["stages"]:
                assert second[branch]["stages"][stage]["max_abs_error"] <= 1e-6
                target = queue["deepfri2"]["targets"][f"{metric}_{stage}"][key]
                assert target == row[metric][f"deepFRI2 ({stage})"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "script,inputs,reference",
    [
        ("check_deepfri", ["DEEPFRI_MODELS", "DEEPFRI_ANNOTATIONS"], "deepfri-checks"),
        ("check_deepfri2", ["DEEPFRI2_REPO", "DEEPFRI2_TRAINER"], "deepfri2-checks"),
        ("deepfri_targets", ["DEEPFRI2_DATA", "DEEPFRI2_REPO"], "deepfri-targets"),
    ],
)
def test_deepfri_release(script, inputs, reference):
    if any(not os.getenv(k) for k in inputs):
        pytest.skip(f"Set {' and '.join(inputs)} to rerun {script}")
    args = [Path(os.environ[k]) for k in inputs]
    if script == "deepfri_targets":
        args[1] /= "params"
    raw = subprocess.check_output([sys.executable, BENCH / f"{script}.py", *args])
    result = json.loads(raw)
    expected = json.loads((BENCH / f"{reference}.json").read_text())
    if script == "check_deepfri2":
        for r in expected.values():
            for info in r["stages"].values():
                info["max_abs_error"] = pytest.approx(info["max_abs_error"], abs=1e-6)
    assert result == expected


def test_deepfri2_sequence_report():
    scores = json.loads((BENCH / "deepfri2-sequence.json").read_text())
    audit = json.loads((BENCH / "fri-coverage.json").read_text())
    published = json.loads((BENCH / "deepfri-targets.json").read_text())
    assert scores["cafaeval"] == "1.2.1"
    assert scores["branches"].keys() == published.keys()
    for branch, row in scores["branches"].items():
        target = published[branch]
        split = audit["branches"][branch]
        assert row["proteins"] == split["denominators"]["test_scored"]
        overlap = split["overlap"]["test_scored_proteins_exact_seq_in_train"]
        assert row["without_train_duplicates"]["proteins"] == row["proteins"] - overlap
        assert row["library"] == pytest.approx(row["reference"], abs=1e-12)
        assert row["coverage"] == target["test_coverage"]["deepFRI2 (sequence)"]
        assert round(row["library"], 3) == row["published"] == target["test_fmax"]["deepFRI2 (sequence)"]
        weighted = row["weighted"]
        assert round(weighted["library"], 3) == weighted["published"]
        assert weighted["published"] == target["test_weighted_fmax"]["deepFRI2 (sequence)"]
