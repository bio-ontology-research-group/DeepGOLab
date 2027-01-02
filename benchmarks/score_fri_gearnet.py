"""Evaluate released DeepFRI predictions in GearNet's label space and test order."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from check_gearnet import reference_metric
from deepgolab.metrics import flat_fmax
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinTermMatrix, TermSpace
from score_matrix import RECIPES


def grouped_fmax(x, y):
    """Sweep dense arrays at all distinct scores, consuming equal scores together."""
    local = np.argsort(-x, axis=1)
    hits = np.take_along_axis(y, local, axis=1)
    precision = hits.cumsum(1) / np.arange(1, x.shape[1] + 1)
    increments = np.diff(precision, axis=1, prepend=0)
    recall_steps = hits / np.maximum(1, y.sum(1, keepdims=True))
    scores = np.take_along_axis(x, local, axis=1).ravel()
    order = np.argsort(-scores)
    last = np.r_[np.diff(scores[order]) != 0, True]
    active = (order % x.shape[1] == 0).cumsum()[last]
    pr = increments.ravel()[order].cumsum()[last] / active
    rc = recall_steps.ravel()[order].cumsum()[last] / len(x)
    return float(np.max(2 * pr * rc / np.maximum(pr + rc, 1e-15)))


def csv_export_control(scores, labels, threshold=0.1):
    """Recreate Predictor.export_csv and treat omitted predictions as zeros."""
    keep = scores >= float(threshold)
    values = np.zeros_like(scores)
    values[keep] = [float(f"{float(x):.5f}") for x in scores[keep]]
    return dict(
        csv_grouped_fmax=grouped_fmax(values, labels),
        csv_empty_rows=int(np.sum(~keep.any(axis=1))),
    )


def first_active_index(scores):
    """First nonzero precision denominator in TorchDrug's two independent sorts."""
    x = torch.from_numpy(scores)
    first = x.argsort(descending=True, dim=1)[:, 0]
    by_score = x.flatten().argsort(descending=True)
    rows = by_score // x.shape[1]
    active = first[rows] == by_score % x.shape[1]
    return int(active.byte().argmax())


def score(
    path,
    a,
    repo=None,
    *,
    tolerance=0.005,
    csv_threshold=0.1,
    max_batch_error=0.001,
    metrics=("gearnet.fmax", "grouped_ties", "flat.fmax"),
):
    data = np.load(path / (a + ".npz"))
    spec = ScoreRecipe.load(RECIPES, "gearnet")
    targets = yaml.safe_load(Path(__file__).with_name("next.yaml").read_text())["deepfri"][
        "external_comparison"
    ]["fmax"]
    space = TermSpace("gearnet-" + a, data["terms"])
    truth = ProteinTermMatrix(data["ids"], space, data["labels"], kind="labels")
    pred = ProteinTermMatrix(data["ids"], space, data["scores"])
    if len(pred.proteins) != 3415 or not 0 <= float(data["max_batch_error"]) <= float(max_batch_error):
        raise ValueError("Incomplete or unverified prediction batch")
    value = spec.score(pred, truth)["gearnet.fmax"]["all"]
    if repo:
        original = float(
            reference_metric(repo)(
                torch.from_numpy(data["scores"]), torch.from_numpy(data["labels"].astype("f4"))
            )
        )
        if not np.isclose(original, value, atol=1e-6, rtol=0, equal_nan=True):
            raise ValueError((original, value))
    defined = bool(np.isfinite(value))
    extra = {}
    if "weights_sha256" in data:
        extra["weights_sha256"] = str(data["weights_sha256"])
    if str(data.get("training_source", "")) == "released":
        extra.update(csv_export_control(data["scores"], data["labels"], threshold=csv_threshold))
    selected = set(metrics)
    if "grouped_ties" in selected or not defined:
        extra["grouped_ties"] = grouped_fmax(data["scores"], data["labels"])
    if "flat.fmax" in selected:
        extra["fixed_grid_control"] = flat_fmax(pred, truth)
    extra["selected_metrics"] = list(metrics)
    return dict(
        **extra,
        proteins=len(pred.proteins),
        terms=len(space),
        fmax=value if defined else None,
        original_checked=repo is not None,
        initial_zero_denominators=first_active_index(data["scores"]) if not defined else 0,
        n_at_maximum=int(np.count_nonzero(data["scores"] == data["scores"].max())),
        published=targets[a],
        within_tolerance=abs(value - targets[a]) <= float(tolerance) if defined else None,
        max_batch_error=float(data["max_batch_error"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--aspects", nargs="+", default=["mf", "cc", "bp"])
    p.add_argument("--torchdrug", type=Path)
    p.add_argument("--tolerance", type=float, default=0.005)
    p.add_argument("--csv-threshold", type=float, default=0.1)
    p.add_argument("--max-batch-error", type=float, default=0.001)
    p.add_argument(
        "--metrics",
        nargs="+",
        default=["gearnet.fmax", "grouped_ties", "flat.fmax"],
    )
    args = p.parse_args()
    print(
        json.dumps(
            {
                a: score(
                    args.root,
                    a,
                    args.torchdrug,
                    tolerance=args.tolerance,
                    csv_threshold=args.csv_threshold,
                    max_batch_error=args.max_batch_error,
                    metrics=args.metrics,
                )
                for a in args.aspects
            },
            indent=2,
            allow_nan=False,
        )
    )
