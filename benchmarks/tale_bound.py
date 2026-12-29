"""Bound TALE+ Fmax over every convex mixture of the released predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from score_fri_gearnet import grouped_fmax
from score_tale import HERE, bitscore_transfer

GRID = (np.arange(1, 101, dtype=np.float32) / 100).astype(np.float64)
# The two float32 products and sum on [0, 1] incur less than this absolute error,
# including rounding the two weights separately.
MARGIN = 1e-6


def upper_bound(
    network,
    transfer,
    truth,
    depth=26,
    refine_above=0.445,
    detail=None,
    minimum_weight=0.0,
    maximum_weight=1.0,
):
    """Bound each weight interval at all 100 strict thresholds in the released evaluator."""
    if not 0 <= minimum_weight <= maximum_weight <= 1:
        raise ValueError("Invalid minimum weight")
    if network.dtype != np.float32 or transfer.dtype != np.float32:
        raise ValueError("Expected float32 inputs")
    if depth < 0 or network.shape != transfer.shape or network.shape != truth.shape:
        raise ValueError("Invalid grid or incompatible score matrices")
    for scores in (network, transfer):
        if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1.001:
            raise ValueError("Expected probabilities")
    positives = truth.sum(axis=1)
    if not np.all(positives):
        raise ValueError("Remove unlabelled rows first")
    rows, cols = np.nonzero(np.maximum(network, transfer) >= GRID[0] - MARGIN)
    hits = truth[rows, cols].astype(bool)
    a = network[rows, cols].astype(np.float64)
    b = transfer[rows, cols].astype(np.float64)
    fa = a.astype(np.float32)
    fb = b.astype(np.float32)
    n = len(network)
    slope = a - b
    best = 0.0

    def interval(threshold, candidates, lo, hi, remaining, tp, fp):
        nonlocal best
        # Only pairs which could cross the threshold inside the parent interval
        # have to be reconsidered. Others contribute fixed counts per protein.
        d = slope[candidates]
        intercept = b[candidates]
        left, right = intercept + lo * d, intercept + hi * d
        lower = np.minimum(left, right) - MARGIN
        upper = np.maximum(left, right) + MARGIN
        if remaining <= 8:
            # For narrow intervals, also bound each nonnegative term by
            # monotonicity in its separately rounded float32 coefficient.
            x, z = fa[candidates], fb[candidates]
            lower = np.maximum(lower, np.float32(lo) * x + np.float32(1 - hi) * z)
            upper = np.minimum(upper, np.float32(hi) * x + np.float32(1 - lo) * z)
        # When identical inputs represent a no-hit fallback, include the
        # untouched neural score as well as the rounded weighted sum.
        same = d == 0
        lower[same] = np.minimum(lower[same], intercept[same])
        upper[same] = np.maximum(upper[same], intercept[same])
        certain = candidates[lower > threshold]
        possible = candidates[(lower <= threshold) & (upper > threshold)]
        tp = tp + np.bincount(rows[certain[hits[certain]]], minlength=n)
        fp = fp + np.bincount(rows[certain[~hits[certain]]], minlength=n)
        # All possible hits, only forced misses. A protein with no forced
        # predictions can contribute at most one to precision if a hit is possible.
        optimistic = tp + np.bincount(rows[possible[hits[possible]]], minlength=n)
        active = np.count_nonzero(optimistic + fp)
        if not active:
            return
        precision = (optimistic / np.maximum(1, optimistic + fp)).sum() / active
        recall = (optimistic / positives).mean()
        bound = 2 * precision * recall / max(1e-15, precision + recall)
        if bound <= best:
            return
        if bound <= refine_above or remaining == 0 or not len(possible):
            best = float(bound)
            if detail is not None:
                detail.update(threshold=float(threshold), interval=[lo, hi])
            return
        mid = (lo + hi) / 2
        interval(threshold, possible, lo, mid, remaining - 1, tp, fp)
        interval(threshold, possible, mid, hi, remaining - 1, tp, fp)

    highest = np.maximum(a, b) + MARGIN
    zero = np.zeros(n, dtype=np.int64)
    for threshold in GRID:
        interval(
            threshold, np.flatnonzero(highest > threshold), minimum_weight, maximum_weight, depth, zero, zero
        )
    return best


def area_bound(
    network, transfer, truth, depth=12, refine_above=0.315, minimum_weight=0.0, maximum_weight=1.0
):
    """Upper-bound the trapezoidal precision-recall area for any fixed convex mix."""
    if not 0 <= minimum_weight <= maximum_weight <= 1 or depth < 0:
        raise ValueError("Invalid weight interval")
    if not truth.any() or truth.dtype != bool:
        raise ValueError("Need a nonempty Boolean truth matrix")
    if network.shape != truth.shape or transfer.shape != truth.shape:
        raise ValueError("Mismatched score matrices")
    for x in (network, transfer):
        if x.dtype != np.float32 or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1.001:
            raise ValueError("Expected float32 probabilities")
    # Ignoring low-scoring negatives can only raise the precision bound.
    keep = (~truth) & (np.maximum(network, transfer) >= 0.001)
    p, q = network[truth].astype(float), transfer[truth].astype(float)
    x, z = network[keep].astype(float), transfer[keep].astype(float)

    def bound(lo, hi, remaining):
        left = q + lo * (p - q)
        right = q + hi * (p - q)
        lower = np.minimum(left, right) - MARGIN
        upper = np.maximum(left, right) + MARGIN
        # For each positive, consider the tie group that includes it.
        # Before and after the group there are at most TP positives and at
        # least FP negatives. This bounds both ends of its trapezoid.
        tp = len(p) - np.searchsorted(np.sort(upper), lower)
        neg = np.minimum(z + lo * (x - z), z + hi * (x - z)) - MARGIN
        fp = len(x) - np.searchsorted(np.sort(neg), upper, side="right")
        value = float(np.mean(tp / (tp + fp)))
        if remaining == 0 or value <= refine_above:
            return value
        mid = (lo + hi) / 2
        return max(bound(lo, mid, remaining - 1), bound(mid, hi, remaining - 1))

    return bound(minimum_weight, maximum_weight, depth)


def diagnostic(scores, truth):
    from deepgolab.registry import resolve
    from deepgolab.types import ProteinTermMatrix, TermSpace

    ids = list(map(str, range(len(scores))))
    space = TermSpace("bp", list(map(str, range(scores.shape[1]))))
    p = ProteinTermMatrix(ids, space, scores)
    t = ProteinTermMatrix(ids, space, truth, kind="labels")
    return {m: resolve("metric", m)(p, t)["all"] for m in ("tale.fmax", "tale.auprc")}


def audit(data, runs, hits):
    checkpoints = json.loads((HERE / "tale-checkpoints.json").read_text())
    baseline = json.loads((HERE / "tale-released.json").read_text())
    report = {}
    for aspect in ("mf", "bp"):
        meta = json.loads((data / f"{aspect}.json").read_text())
        count, n, width = meta["counts"]
        with np.load(data / f"{aspect}-truth.npz") as f:
            y = np.zeros((n, width), dtype=bool)
            labels = f["labels"]
            rows, cols = np.nonzero(labels < width)
            y[rows, labels[rows, cols]] = True
        path = hits / f"{aspect}-hits.tsv"
        with np.load(data / f"{aspect}.npz") as f:
            transfer = bitscore_transfer(path, f["labels"], n, width).toarray()
        members = []
        for i in (1, 2, 3):
            d = runs / f"{aspect}-{i}"
            record = json.loads((d / "run.json").read_text())
            if record["data"] != meta or record["checkpoint"] != checkpoints[d.name]:
                raise ValueError("Mismatched release")
            members.append(np.load(d / "test.npy", mmap_mode="r"))
        keep = y.any(axis=1)
        network = np.mean(members, axis=0)[keep]
        transfer, y = transfer[keep], y[keep]
        method = "TALE" if aspect == "mf" else "TALE+"
        ref = baseline[aspect][method]["tale.fmax"]
        out = dict(
            training=count,
            test=n,
            labelled=int(keep.sum()),
            terms=width,
            method=method,
            published=ref["published"],
            released_grid=ref["obtained"],
        )
        if aspect == "mf":
            out["all_thresholds"] = grouped_fmax(network, y)
        else:
            out["hits_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            out["weight_half"] = diagnostic((network + transfer) / 2, y)
            if abs(out["weight_half"]["tale.fmax"] - ref["obtained"]) > 1e-10:
                raise ValueError("Wrong reference inputs. Use the DIAMOND build 131 hits")
            out["post_hoc_weight_tenth"] = diagnostic(0.1 * network + 0.9 * transfer, y)
            out["area_target"] = baseline[aspect][method]["tale.auprc"]["published"]
            out["weight_splits"] = [0.005, 0.25]
            out["area_upper_bound_middle"] = area_bound(
                network, transfer, y, minimum_weight=0.005, maximum_weight=0.25
            )
            out["fmax_upper_bound_low"] = upper_bound(network, transfer, y, maximum_weight=0.005)
            out["fmax_upper_bound_high"] = upper_bound(network, transfer, y, minimum_weight=0.25)
            out["all_thresholds_weight_half"] = grouped_fmax((network + transfer) / 2, y)
            out["initial_bins"] = 1
            out["max_bisections"] = 26
            out["refine_above"] = 0.445
            out["equation_max_bound_location"] = {}
            out["equation_upper_bound"] = upper_bound(
                network, transfer, y, detail=out["equation_max_bound_location"]
            )
            missing = ~transfer.any(axis=1)
            transfer[missing] = network[missing]
            out["script_upper_bound"] = upper_bound(network, transfer, y)
        report[aspect] = out
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "hits"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
