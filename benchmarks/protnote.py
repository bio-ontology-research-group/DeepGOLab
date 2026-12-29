"""ProtNote benchmark control: description-level and 5-seed metric aggregation.

Models the ProtNote evaluation protocol from char2025_protnote (Fig. 2, Sec. 2.5)
and microsoft/protnote README.md without claiming paper reproduction:
- Each model scores a protein-term pair using multiple text descriptions (e.g.
  short ``name`` and long ``label``) and averages those description scores.
- Five independently trained models (seeds 12, 22, 32, 42, 52) are evaluated
  separately with ``ScoreRecipe`` (``term.aupr_macro_zero``, ``pair.aupr_micro``),
  and their metrics are averaged across models (distinct from averaging
  predictions across models before scoring).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinTermMatrix, TermSpace

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes/benchmarks/scores.yaml"
PINNED_COMMIT = "b29e17fa308d8c0fc1d9692f705b37dff3a8cf5e"
SEEDS: tuple[int, ...] = (12, 22, 32, 42, 52)
METRICS: tuple[str, str] = ("term.aupr_macro_zero", "pair.aupr_micro")


def load_recipe(path: Path = RECIPES) -> ScoreRecipe:
    """Load the ProtNote scoring recipe from ``recipes/benchmarks/scores.yaml``."""
    return ScoreRecipe.load(path, "protnote")


def verify_pinned_repo(repo: Path) -> dict[str, Any]:
    """Verify the local ProtNote checkout commit and README without lazy fetching."""
    env = {"GIT_NO_LAZY_FETCH": "1", "PATH": "/usr/bin:/bin"}
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
        env=env,
    ).strip()
    if head != PINNED_COMMIT:
        raise ValueError(f"Expected ProtNote commit {PINNED_COMMIT}, got {head}")
    readme = repo / "README.md"
    if not readme.is_file():
        raise FileNotFoundError(f"Missing ProtNote README at {readme}")
    text = readme.read_text()
    for seed in SEEDS:
        marker = f"seed_replicates_v9_{seed}_sum_last_epoch.pt"
        if marker not in text:
            raise ValueError(f"Missing expected seed checkpoint reference {marker!r} in README")
    return {"commit": head, "readme": str(readme), "seeds": list(SEEDS)}


def _align_score_matrix(mat: ProteinTermMatrix, ref: ProteinTermMatrix) -> np.ndarray:
    if mat.kind != "scores":
        raise ValueError(f"Expected kind='scores', got {mat.kind!r}")
    ref.terms.check_same_release(mat.terms)
    if set(mat.proteins) != set(ref.proteins):
        raise ValueError("Protein identifiers differ across score matrices")
    if set(mat.terms.terms) != set(ref.terms.terms):
        raise ValueError("Term identifiers differ across score matrices")
    aligned = mat.select_proteins(ref.proteins).select_terms(ref.terms)
    arr = aligned.matrix.toarray().astype(np.float64, copy=False)
    if not np.isfinite(arr).all() or np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("Scores must be finite and in [0, 1]")
    return arr


def aggregate_descriptions(description_scores: Sequence[ProteinTermMatrix]) -> ProteinTermMatrix:
    """Average per-description score matrices (e.g. short and long GO descriptions)."""
    if not description_scores:
        raise ValueError("Expected at least one description score matrix")
    ref = description_scores[0]
    total = np.zeros((len(ref.proteins), len(ref.terms)), dtype=np.float64)
    for mat in description_scores:
        total += _align_score_matrix(mat, ref)
    mean_scores = np.clip(total / len(description_scores), 0.0, 1.0)
    return ProteinTermMatrix(
        ref.proteins,
        ref.terms,
        mean_scores,
        kind="scores",
        meta={"aggregation": "description_mean", "n_descriptions": len(description_scores)},
    )


def _validate_models_by_seed(
    models_by_seed: Mapping[int, Sequence[ProteinTermMatrix]],
    expected_seeds: Sequence[int] | None = SEEDS,
) -> list[int]:
    if not models_by_seed:
        raise ValueError("Expected at least one model")
    seeds = sorted(models_by_seed)
    if expected_seeds is not None and seeds != sorted(expected_seeds):
        raise ValueError(f"Expected seeds {sorted(expected_seeds)}, got {seeds}")
    return seeds


def aggregate_model_descriptions(
    models_by_seed: Mapping[int, Sequence[ProteinTermMatrix]],
    *,
    expected_seeds: Sequence[int] | None = SEEDS,
) -> dict[int, ProteinTermMatrix]:
    """Aggregate per-description scores for each model seed."""
    seeds = _validate_models_by_seed(models_by_seed, expected_seeds)
    return {seed: aggregate_descriptions(models_by_seed[seed]) for seed in seeds}


def average_predictions(
    models_by_seed: Mapping[int, Sequence[ProteinTermMatrix]],
    *,
    expected_seeds: Sequence[int] | None = SEEDS,
) -> ProteinTermMatrix:
    """Average per-model description-aggregated predictions across all model seeds."""
    per_model = aggregate_model_descriptions(models_by_seed, expected_seeds=expected_seeds)
    ordered = [per_model[s] for s in sorted(per_model)]
    ref = ordered[0]
    total = np.zeros((len(ref.proteins), len(ref.terms)), dtype=np.float64)
    for mat in ordered:
        total += _align_score_matrix(mat, ref)
    mean_scores = np.clip(total / len(ordered), 0.0, 1.0)
    return ProteinTermMatrix(
        ref.proteins,
        ref.terms,
        mean_scores,
        kind="scores",
        meta={"aggregation": "prediction_mean", "n_models": len(ordered)},
    )


def score_models(
    models_by_seed: Mapping[int, Sequence[ProteinTermMatrix]],
    truth: ProteinTermMatrix,
    recipe: ScoreRecipe | None = None,
    *,
    expected_seeds: Sequence[int] | None = SEEDS,
) -> dict[str, Any]:
    """Score each model after description averaging, then average metrics across models."""
    recipe = recipe or load_recipe()
    per_model_preds = aggregate_model_descriptions(models_by_seed, expected_seeds=expected_seeds)
    per_model_scores: dict[int, dict[str, float]] = {}
    for seed, pred in per_model_preds.items():
        raw = recipe.score(pred, truth)
        per_model_scores[seed] = {metric: float(raw[metric]["all"]) for metric in recipe.metrics}

    summary: dict[str, dict[str, float]] = {}
    for metric in recipe.metrics:
        vals = np.array([per_model_scores[s][metric] for s in sorted(per_model_scores)], dtype=np.float64)
        summary[metric] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return {"per_model": per_model_scores, "summary": summary}


def compare_aggregation_modes(
    models_by_seed: Mapping[int, Sequence[ProteinTermMatrix]],
    truth: ProteinTermMatrix,
    recipe: ScoreRecipe | None = None,
    *,
    expected_seeds: Sequence[int] | None = SEEDS,
) -> dict[str, Any]:
    """Compare averaging metrics across 5 models vs scoring 5-model averaged predictions."""
    recipe = recipe or load_recipe()
    metric_avg = score_models(models_by_seed, truth, recipe, expected_seeds=expected_seeds)
    ens_pred = average_predictions(models_by_seed, expected_seeds=expected_seeds)
    ens_raw = recipe.score(ens_pred, truth)
    pred_avg = {metric: float(ens_raw[metric]["all"]) for metric in recipe.metrics}
    return {
        "metric_average": metric_avg,
        "prediction_average": pred_avg,
    }


def make_synthetic_control(
    n_proteins: int = 24,
    n_terms: int = 6,
    seed: int = 0,
) -> tuple[ProteinTermMatrix, dict[int, tuple[ProteinTermMatrix, ProteinTermMatrix]]]:
    """Build a deterministic synthetic 5-model x 2-description control dataset."""
    rng = np.random.default_rng(seed)
    proteins = [f"P{i:03d}" for i in range(n_proteins)]
    terms = TermSpace("synthetic:protnote", [f"GO:{1000 + j:07d}" for j in range(n_terms)])

    # Ensure every term has at least one positive and one negative protein.
    y = (rng.random((n_proteins, n_terms)) < 0.3).astype(np.float32)
    for j in range(n_terms):
        if y[:, j].sum() == 0:
            y[j % n_proteins, j] = 1.0
        if y[:, j].sum() == n_proteins:
            y[(j + 1) % n_proteins, j] = 0.0
    truth = ProteinTermMatrix(proteins, terms, y, kind="labels")

    # Model-specific skill + description-specific noise so neither averaging mode collapses.
    models_by_seed: dict[int, tuple[ProteinTermMatrix, ProteinTermMatrix]] = {}
    for idx, model_seed in enumerate(SEEDS):
        model_rng = np.random.default_rng(seed + model_seed)
        signal = 0.52 * y + 0.32 * (1.0 - y)
        # Vary per-model calibration slightly and per-description perturbations.
        scale = 0.85 + 0.06 * idx
        short_scores = np.clip(scale * signal + model_rng.normal(0.0, 0.24, size=y.shape), 0.0, 1.0)
        long_scores = np.clip(scale * signal + model_rng.normal(0.0, 0.24, size=y.shape), 0.0, 1.0)
        # Inject exact zeros and ties to exercise sparse-matrix / sklearn tie handling.
        short_scores[0, 0] = 0.0
        long_scores[1, 0] = short_scores[1, 0]
        models_by_seed[model_seed] = (
            ProteinTermMatrix(proteins, terms, short_scores, kind="scores", meta={"desc": "short"}),
            ProteinTermMatrix(proteins, terms, long_scores, kind="scores", meta={"desc": "long"}),
        )
    return truth, models_by_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None, help="Optional local ProtNote checkout to verify")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.repo is not None:
        out["repo"] = verify_pinned_repo(args.repo)
    truth, models_by_seed = make_synthetic_control()
    out["synthetic_control"] = compare_aggregation_modes(models_by_seed, truth)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
