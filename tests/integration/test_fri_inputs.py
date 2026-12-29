"""Integrity checks for the two generations of DeepFRI inputs."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def test_pdb_training_report():
    splits = json.loads((BENCH / "fri1-pdb-split.json").read_text())
    for split, expected in [("train", 29895), ("valid", 3321)]:
        row = splits[split]
        assert row["records"] == expected == row["listed"] - len(row["missing"])
        assert row["duplicates"] == row["test_overlap"] == 0
        assert row["unexpected"] == []
        assert row["label_mismatches"] == dict.fromkeys(["mf", "bp", "cc"], 0)


def test_gearnet_controls():
    report = json.loads((BENCH / "fri1-gearnet-controls.json").read_text())
    assert sum(report["parser"].values()) == 3415
    for aspect, row in report["branches"].items():
        assert row["exact_parser_subset"]["n"] == report["parser"]["identical"]
        assert row["<95%"]["n"] == 3415
        reference = json.loads((BENCH / f"fri-gear-{aspect}.json").read_text())[aspect]
        assert row["<95%"]["grouped"] == pytest.approx(reference["grouped_ties"], abs=1e-7)
        assert row["<95%"]["published"] == reference["published"]


def test_foldseek_delta_decode(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from fri2_distances import decode

    packed = (
        b"".join(struct.pack("<ihh", *axis) for axis in [(-54391, 3800, 0), (0, 0, -3800), (500, 0, 0)])
        + b"\x00\x00"
    )
    xyz = np.array([[-54.391, 0, 0.5], [-50.591, 0, 0.5], [-50.591, -3.8, 0.5]])
    np.testing.assert_allclose(decode(packed, 3), xyz)
    with pytest.raises(ValueError):
        decode(packed[:-1], 3)
    with pytest.raises(ValueError):
        decode(bytes(len(packed)), 3)


def test_combined_splits_have_no_exact_test_sequences():
    report = json.loads((BENCH.parent / "reports/deepfri-overlap.json").read_text())
    assert report["test_chains"] == report["test_sequences"] == 3416
    assert report["combined_train_test_matches"] == 0
    assert report["combined_train_valid_shared_sequences"] == 145 + 140
    for name in ("packed_train", "packed_valid", "swiss-packed_train", "swiss-packed_valid"):
        row = report[name]
        assert row["matching_test_chains"] == 0
        assert row["records"] == row["distinct_sequences"]
