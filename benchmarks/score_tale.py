"""Score DIAMOND alone, then TALE and TALE+ once all declared ensemble checkpoints have produced scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml
from check import HERE, QUEUE
from deepgolab.pugo_config import TaleConfig, strip_tale_defaults
from deepgolab.registry import resolve
from deepgolab.types import ProteinTermMatrix, TermSpace

# Cao et al. journal Table 3, same label space as the TALE+ targets in next.yaml.
TARGETS = {
    "DIAMONDScore": {"mf": [0.582, 0.505], "bp": [0.359, 0.207], "cc": [0.548, 0.448]},
    "TALE": {"mf": [0.578, 0.514], "bp": [0.336, 0.247], "cc": [0.658, 0.635]},
}
METRICS = ("tale.fmax", "tale.auprc")


def bitscore_transfer(hits, labels, ntest, width):
    """Follow src/predict.py, including rounding after each individual hit.

    Pooling in float64 and casting once changes ties among the highest scores.
    Keep one working row in memory and emit only the nonzero columns.
    """
    queries = {}
    with open(hits) as stream:
        for line in stream:
            q, target, score = line.split()
            q, target = int(q), int(target)
            if not 0 <= q < ntest or not 0 <= target < len(labels):
                raise ValueError("DIAMOND row outside the pinned split")
            queries.setdefault(q, []).append((target, float(score)))
    indptr = [0]
    columns, values = [], []
    row = np.zeros(width, dtype=np.float32)
    for q in range(ntest):
        matches = queries.get(q, [])
        if matches:
            row.fill(0)
            scores = np.asarray([s for _, s in matches])
            for (target, _), weight in zip(matches, scores / scores.sum(), strict=True):
                ids = labels[target]
                ids = ids[ids < width]
                row[ids] = row[ids].astype(np.float64) + weight
            cols = np.flatnonzero(row)
            columns.extend(cols)
            values.extend(row[cols])
        indptr.append(len(columns))
    return sp.csr_matrix((values, columns, indptr), shape=(ntest, width), dtype=np.float32)


def _load_tale_cfg(recipe, released):
    raw = yaml.safe_load((recipe or HERE.parent / "recipes/tale/ours.yaml").read_text())
    if not isinstance(raw, dict):
        raise ValueError("Invalid TALE recipe YAML")
    clean = {k: v for k, v in raw.items() if k not in ("method", "protocol", "no_hit")}
    parsed = TaleConfig.model_validate(clean)
    cfg = strip_tale_defaults(parsed.model_dump(exclude_none=True))
    if released:
        ours_raw = yaml.safe_load((HERE.parent / "recipes/tale/ours.yaml").read_text())
        ours_clean = strip_tale_defaults(TaleConfig.model_validate(ours_raw).model_dump(exclude_none=True))
        # Released checkpoints represent the 3 original TF models; network_weight is an evaluation mixing choice
        # verified below only if recipe changed model/training settings.
        if cfg != ours_clean:
            raise ValueError("Released models require the original settings")
    return parsed, cfg


def score(data, runs, aspect, *, released=False, hits=None, equation=True, recipe=None, single=None):
    parsed, cfg = _load_tale_cfg(recipe, released)
    n_members = len(parsed.aspects[aspect].regular_lambda)
    valid_members = tuple(range(1, n_members + 1))
    if single is not None and (runs is None or single not in valid_members):
        raise ValueError(f"An individual comparison needs runs and member in 1..{n_members}")
    info = json.loads((data / f"{aspect}.json").read_text())
    with np.load(data / f"{aspect}-truth.npz") as inp:
        ids = inp["ids"]
        space = TermSpace("tale-ours-" + aspect, inp["terms"])
        idx = inp["labels"]
    rows, cols = np.nonzero(idx < len(space))
    truth = ProteinTermMatrix(
        ids,
        space,
        sp.csr_matrix((np.ones(len(rows)), (rows, idx[rows, cols])), shape=(len(ids), len(space))),
        kind="labels",
    )
    if single is None:
        with np.load(data / f"{aspect}.npz") as inp:
            sim = bitscore_transfer(
                (hits or data) / f"{aspect}-hits.tsv", inp["labels"], len(ids), len(space)
            )
    results = {}

    def measure(name, values):
        mat = ProteinTermMatrix(ids, space, values)
        result = {}
        for i, metric in enumerate(METRICS):
            value = resolve("metric", metric)(mat, truth)["all"]
            target = QUEUE["tale"]["targets"][metric][aspect] if name == "TALE+" else TARGETS[name][aspect][i]
            result[metric] = {
                "obtained": value,
                "published": target,
                "within_0.005": abs(value - target) <= 0.005,
            }
        results[name] = result

    if single is None:
        measure("DIAMONDScore", sim)
    if runs is None:
        return results
    checkpoints = json.loads((HERE / "tale-checkpoints.json").read_text()) if released else {}
    preds = []
    for member in valid_members if single is None else (single,):
        folder = runs / f"{aspect}-{member}"
        run = json.loads((folder / "run.json").read_text())
        # Released predictions predate the benchmark field. Only those pinned
        # checkpoints use the original split, verified below against its data.
        saved_recipe = strip_tale_defaults(run["recipe"]) if isinstance(run.get("recipe"), dict) else None
        if released and isinstance(saved_recipe, dict) and "benchmark" not in saved_recipe:
            saved_recipe = {**saved_recipe, "benchmark": "tale-ours"}
        if (
            saved_recipe != cfg
            or run["data"] != info
            or run["member"] != member
            or run["aspect"] != aspect
            or run.get("source", "retrained") != ("released" if released else "retrained")
            or (not released and run.get("seed") != parsed.seed + member - 1)
            or (
                released
                and (
                    run.get("checkpoint") != checkpoints[folder.name]
                    or not 0 <= run.get("max_error", float("inf")) <= 1e-3
                )
            )
        ):
            raise ValueError(f"Incompatible run {folder}")
        x = np.load(folder / "test.npy")
        if x.shape != truth.matrix.shape or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError(f"Invalid probabilities {folder}")
        preds.append(x)
    if single is not None:
        # No paper target applies to a single ensemble member.
        mat = ProteinTermMatrix(ids, space, preds[0])
        return {"member": single, **{m: resolve("metric", m)(mat, truth)["all"] for m in METRICS}}
    avg = np.mean(preds, axis=0)
    measure("TALE", avg)
    w = parsed.aspects[aspect].network_weight
    use = np.ones(len(ids), dtype=bool) if equation else np.diff(sim.indptr) > 0
    avg[use] = w * avg[use] + (1 - w) * sim[use].toarray()
    measure("TALE+", avg)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--member", type=int)
    parser.add_argument("--aspects", nargs="+", default=["mf", "cc", "bp"])
    parser.add_argument("--released", action="store_true", help="Require the pinned TensorFlow checkpoints")
    parser.add_argument("--hits", type=Path, help="Use a separate DIAMOND search directory")
    parser.add_argument(
        "--no-hit",
        choices=("equation", "script"),
        default="equation",
        help="Equation 6 uses a zero similarity vector. The prediction script uses TALE alone.",
    )
    args = parser.parse_args()
    if args.released and not args.runs:
        parser.error("--released requires --runs")
    print(
        json.dumps(
            {
                a: score(
                    args.data,
                    args.runs,
                    a,
                    released=args.released,
                    hits=args.hits,
                    equation=args.no_hit == "equation",
                    recipe=args.recipe,
                    single=args.member,
                )
                for a in args.aspects
            },
            indent=2,
        )
    )
