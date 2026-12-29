"""Integration tests for CLEAN distance-to-call replay and pinned original verification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from deepgolab.replay import maximum_separation

from benchmarks import check, clean_replay

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
DEFAULT_CLEAN_REPO = Path.home() / "tmp/pfp-lib-agy/frameworks/repos/clean"


def _clean_repo() -> Path:
    repo = Path(os.getenv("CLEAN_REPO", str(DEFAULT_CLEAN_REPO)))
    if not (repo / ".git").exists():
        pytest.skip("CLEAN_REPO should point at an upstream CLEAN Git checkout")
    return repo


def test_maximum_separation_matches_pinned_original_synthetic():
    repo = _clean_repo()
    orig_fn = clean_replay.load_original_maximum_separation(repo)

    # Structured synthetic cases (1..5 calls + >=5 fallback) plus random matrices.
    structured = clean_replay.make_synthetic_distances(24, 15, seed=42)
    rng = np.random.default_rng(123)
    random_mat = rng.uniform(0.1, 15.0, size=(40, 20))
    distances = np.vstack([structured[:, :15], random_mat[:, :15]])

    replayed = maximum_separation(distances)
    original = clean_replay.original_calls(distances, orig_fn)
    assert np.array_equal(replayed, original)
    counts = replayed.sum(axis=1)
    assert (counts >= 1).all() and (counts <= 5).all()


def test_maximum_separation_constant_distances_safe_fallback():
    # Constant top-10 distances have zero gradient; deepgolab safely calls 1 EC instead of raising IndexError.
    x = np.full((3, 12), 2.5)
    calls = maximum_separation(x)
    assert calls.shape == (3, 12)
    assert np.array_equal(calls.sum(axis=1), np.array([1, 1, 1]))


def test_clean_replay_against_pinned_price_and_synthetic_distances():
    repo = _clean_repo()
    report = clean_replay.run_check(repo)
    expected = json.loads((BENCH / "checks.json").read_text())["clean"]

    assert report["commit"] == check.QUEUE["clean"]["commit"]
    assert report["price_release_check"]["n_price"] == expected["n_price"]
    assert report["price_release_check"]["weighted_f1"] == pytest.approx(expected["weighted_f1"], abs=1e-7)

    replay = report["distance_replay"]
    assert replay["source"] == "synthetic"
    assert replay["real_release_distances_available"] is False
    assert replay["verified_against_pinned_original"] is True
    assert replay["n_proteins"] == 149
    assert replay["calls_per_protein_min"] == 1
    assert replay["calls_per_protein_max"] == 5
    assert 0.0 <= replay["weighted_f1"] <= 1.0


def test_clean_replay_npz_roundtrip(tmp_path):
    repo = _clean_repo()
    truth, _, _ = clean_replay.load_price_release(repo)
    ec_terms = list(truth.terms.terms)
    proteins = list(truth.proteins)
    distances = clean_replay.make_synthetic_distances(len(proteins), len(ec_terms), seed=7)

    npz_path = tmp_path / "synthetic_distances.npz"
    np.savez(npz_path, proteins=np.array(proteins), ec_terms=np.array(ec_terms), distances=distances)

    report = clean_replay.run_check(repo, distances_npz=npz_path)
    replay = report["distance_replay"]
    assert replay["verified_against_pinned_original"] is True
    assert replay["n_proteins"] == 149
    assert replay["n_terms"] == len(ec_terms)
