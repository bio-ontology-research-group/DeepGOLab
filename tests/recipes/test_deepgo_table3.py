"""Distinguish reproduction from saved DeepGO outputs and fitting a new model."""

import json
from pathlib import Path

import numpy as np
import pytest
from deepgolab.comparison import comparisons
from deepgolab.methods import load_method, plan

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import deepgo_table3

    return deepgo_table3


def test_historical_threshold_convention(replay):
    # Rounding merges two probabilities on opposite sides of 0.50.
    x = np.array([[0.501, 0.499], [0.001, 0.9]])
    y = np.array([[True, False], [True, False]])
    outside = np.array([1, 0])
    old = replay.scores(x, y, outside, rounded=True)
    new = replay.scores(x, y, outside, rounded=False)
    assert old["precision"] == 0.5
    assert new["precision"] == 1
    assert new["threshold"] == 0.50
    assert old["recall"] == new["recall"] == 0.25
    assert old["auc"] == new["auc"]
    with pytest.raises(ValueError, match="No positive hits"):
        replay.scores(x * 0, y, outside, rounded=False)


def test_deepgo_requires_pinned_archive(tmp_path, replay):
    archive = tmp_path / "eval_data.tar.gz"
    archive.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="pinned"):
        replay.evaluate(archive)


def test_deepgo_comparisons(tmp_path, replay):
    spec = load_method(ROOT / "recipes/methods/deepgo.yaml")
    report = json.loads((ROOT / "reports/deepgo-table3.json").read_text())
    assert set(report) == set(replay.TARGETS)
    for branch, (_, count, width, targets) in replay.TARGETS.items():
        (cmd,) = plan(spec, "score", tmp_path, tmp_path, branch, ROOT, released=True)
        assert cmd[-3:] == [str(tmp_path / "eval_data.tar.gz"), "--aspect", branch]
        row = report[branch]
        assert (count, width) == (row["proteins"], row["terms"])
        assert row["published"] == dict(zip(replay.METRICS, targets, strict=True))
        results = comparisons("deepgo", branch, report)
        assert len(results) == 5 and all(r["within_tolerance"] for r in results)
        for name in ("rounded", "unrounded"):
            assert row[name]["matches"] == sum(
                round(row[name][k], 2) == target for k, target in row["published"].items()
            )
    assert sum(row["unrounded"]["matches"] for row in report.values()) == 11
