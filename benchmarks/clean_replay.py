"""Replay CLEAN distances to EC calls and verify against the pinned original."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from deepgolab.replay import ScoreRecipe, maximum_separation
from deepgolab.types import ProteinTermMatrix, TermSpace

try:
    from benchmarks import check
except ImportError:
    import check


def load_original_maximum_separation(clean_root: Path):
    """Compile maximum_separation from the pinned CLEAN commit without importing torch."""
    source = check.pinned(clean_root, "clean", "app/src/CLEAN/evaluate.py").decode()
    tree = ast.parse(source)
    fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "maximum_separation"),
        None,
    )
    if fn_node is None:
        raise ValueError("maximum_separation not found in pinned CLEAN evaluate.py")
    module = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(module)
    ns: dict = {"np": np}
    exec(compile(module, "pinned:app/src/CLEAN/evaluate.py", "exec"), ns)
    return ns["maximum_separation"]


def original_calls(distances: np.ndarray, orig_fn) -> np.ndarray:
    """Apply the pinned CLEAN maximum_separation row-wise to a 2D distance matrix."""
    x = np.asarray(distances, dtype=float)
    if x.ndim != 2 or x.shape[1] < 10 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected at least ten finite, nonnegative distances per row")
    calls = np.zeros_like(x, dtype=bool)
    for i, row in enumerate(x):
        order = row.argsort(kind="stable")[:10]
        top10 = row[order]
        k = int(orig_fn(top10.tolist(), True, False)) + 1
        calls[i, order[:k]] = True
    return calls


def distances_to_matrix(
    proteins: list[str],
    terms: TermSpace,
    distances: np.ndarray,
    calls: np.ndarray | None = None,
) -> ProteinTermMatrix:
    """Convert a distance matrix (and optional boolean call mask) to a binary ProteinTermMatrix."""
    if calls is None:
        calls = maximum_separation(distances)
    if calls.shape != (len(proteins), len(terms)):
        raise ValueError("Shape mismatch between calls, proteins and terms")
    rows, cols = np.nonzero(calls)
    data = np.ones(len(rows), dtype=np.float32)
    csr = sp.csr_matrix((data, (rows, cols)), shape=calls.shape, dtype=np.float32)
    return ProteinTermMatrix(proteins, terms, csr, kind="scores")


def replay_distances(
    proteins: list[str],
    ec_terms: list[str],
    distances: np.ndarray,
    *,
    truth: ProteinTermMatrix | None = None,
    clean_root: Path | None = None,
) -> dict:
    """Replay distances -> calls via deepgolab.replay.maximum_separation and verify/score."""
    x = np.asarray(distances, dtype=float)
    if x.shape != (len(proteins), len(ec_terms)):
        raise ValueError(f"Expected distance matrix shape {(len(proteins), len(ec_terms))}, got {x.shape}")
    calls = maximum_separation(x)
    verified = False
    if clean_root is not None:
        orig_fn = load_original_maximum_separation(clean_root)
        orig = original_calls(x, orig_fn)
        if not np.array_equal(calls, orig):
            diff = int(np.sum(calls != orig))
            raise AssertionError(f"Replay calls diverged from pinned CLEAN original in {diff} entries")
        verified = True

    terms = truth.terms if truth is not None else TermSpace("ec", ec_terms)
    if list(terms.terms) != list(ec_terms):
        raise ValueError("EC term order must match truth.terms")
    pred = distances_to_matrix(proteins, terms, x, calls)
    counts = calls.sum(axis=1)
    result = {
        "n_proteins": len(proteins),
        "n_terms": len(ec_terms),
        "total_calls": int(calls.sum()),
        "calls_per_protein_min": int(counts.min()),
        "calls_per_protein_max": int(counts.max()),
        "verified_against_pinned_original": verified,
    }
    if truth is not None:
        scored = ScoreRecipe.load(check.PROTOCOLS, "clean").score(pred, truth)
        result["weighted_f1"] = float(scored["flat.weighted_f1"]["all"])
    return result


def load_price_release(clean_root: Path):
    """Load pinned Price truth and released maxsep calls; validate released call structure."""

    def read(file: str) -> list[str]:
        return check.pinned(clean_root, "clean", "app/" + file).decode().splitlines()

    truth_rows = [
        (r["Entry"], r["EC number"].split(";"))
        for r in csv.DictReader(read("data/datasets/price.csv"), delimiter="\t")
    ]
    call_rows = [
        (
            r[0],
            [c.split("/")[0].removeprefix("EC:") for c in r[1:]],
            [float(c.split("/")[1]) for c in r[1:]],
        )
        for r in csv.reader(read("results/inputs/price_maxsep.csv"))
    ]
    for protein, ecs, dists in call_rows:
        if not (1 <= len(ecs) <= 5):
            raise ValueError(f"Unexpected maxsep call count for {protein}: {len(ecs)}")
        if dists != sorted(dists):
            raise ValueError(f"Non-sorted distances in price_maxsep.csv for {protein}")
    terms = TermSpace(
        "price",
        sorted({c for _, cs in truth_rows for c in cs} | {c for _, cs, _ in call_rows for c in cs}),
    )
    truth = ProteinTermMatrix.from_triples(
        [p for p, _ in truth_rows],
        terms,
        [(p, c, 1) for p, cs in truth_rows for c in cs],
        kind="labels",
    )
    release_score = check.clean(clean_root)
    return truth, call_rows, release_score


def make_synthetic_distances(n_proteins: int, n_terms: int, seed: int = 0) -> np.ndarray:
    """Create a deterministic synthetic distance matrix exercising 1..5 calls and fallbacks."""
    if n_terms < 10:
        raise ValueError("Need at least 10 EC terms for CLEAN maximum_separation")
    rng = np.random.default_rng(seed)
    distances = rng.uniform(8.0, 20.0, size=(n_proteins, n_terms))
    for i in range(n_proteins):
        perm = rng.permutation(n_terms)[:10]
        mode = i % 6
        if mode == 0:
            # Clear single-call separation after the closest EC.
            top10 = np.array([1.0, 5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6])
        elif mode in (1, 2, 3, 4):
            # Separation after k = mode + 1 ECs (2..5 calls).
            k = mode + 1
            base = np.linspace(1.0, 1.0 + 0.1 * (k - 1), k)
            tail = np.linspace(6.0, 6.8, 10 - k)
            top10 = np.concatenate([base, tail])
        else:
            # Late jump (index >= 5) -> falls back to 1 call.
            top10 = np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 9.0, 9.2, 9.4])
        distances[i, perm] = top10 + rng.uniform(0.0, 0.02, size=10)
    return distances


def run_check(clean_root: Path, distances_npz: Path | None = None) -> dict:
    """Run released Price scoring check and distance->call replay (real if supplied, else synthetic)."""
    truth, _, release_score = load_price_release(clean_root)
    if distances_npz is not None:
        with np.load(distances_npz, allow_pickle=False) as data:
            proteins = [str(p) for p in data["proteins"]]
            ec_terms = [str(t) for t in data["ec_terms"]]
            distances = np.asarray(data["distances"], dtype=float)
        replay = replay_distances(
            proteins,
            ec_terms,
            distances,
            truth=truth if set(proteins) == set(truth.proteins) else None,
            clean_root=clean_root,
        )
        replay["source"] = "real_release_distances"
        replay["real_release_distances_available"] = True
    else:
        ec_terms = list(truth.terms.terms)
        proteins = list(truth.proteins)
        distances = make_synthetic_distances(len(proteins), len(ec_terms), seed=0)
        replay = replay_distances(
            proteins,
            ec_terms,
            distances,
            truth=truth,
            clean_root=clean_root,
        )
        replay["source"] = "synthetic"
        replay["real_release_distances_available"] = False
        replay["note"] = (
            "Pinned CLEAN checkout contains post-maxsep calls (price_maxsep.csv) only, "
            "not full distance matrices."
        )

    return {
        "commit": check.QUEUE["clean"]["commit"],
        "price_release_check": release_score,
        "distance_replay": replay,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--clean-root",
        type=Path,
        default=Path(os.environ["CLEAN_REPO"]) if os.getenv("CLEAN_REPO") else None,
        help="Path to local CLEAN git checkout (or set CLEAN_REPO)",
    )
    ap.add_argument(
        "--distances", type=Path, default=None, help="Optional .npz with proteins, ec_terms, distances"
    )
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)
    if args.clean_root is None:
        ap.error("Supply --clean-root or set CLEAN_REPO")
    report = run_check(args.clean_root, args.distances)
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
