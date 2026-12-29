"""Compare fresh scores and input hashes with the archived, pre-training controls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


@pytest.mark.slow
@pytest.mark.parametrize("case", ["clean", "tale", "pfresgo"])
def test_reproduction_control(case):
    name = case.upper() + "_REPO"
    if not (repo := os.getenv(name)):
        pytest.skip(f"{name} should point at an upstream Git checkout")
    raw = subprocess.check_output([sys.executable, str(BENCH / "check.py"), "--" + case, repo])
    actual = json.loads(raw)[case]
    expected = json.loads((BENCH / "checks.json").read_text())[case]
    if case == "tale":
        for branch, metrics in expected.items():
            for metric, ref in metrics.items():
                result = actual[branch][metric]
                assert result["value"] == pytest.approx(ref["value"], abs=1e-7)
                assert result["target"] == ref["target"]
                assert result["matches_rounding"] == ref["matches_rounding"]
                assert abs(result["value"] - result["target"]) <= 0.005
    elif case == "clean":
        assert actual["n_price"] == expected["n_price"]
        assert actual["weighted_f1"] == pytest.approx(expected["weighted_f1"], abs=1e-7)
    else:
        assert actual == expected
