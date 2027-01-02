"""Score individual paired PU-GO arms or full ensembles after training, or replay released weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from deepgolab.pugo_config import validate_config
from pugo import propagate, propagation, replay, score, test_inputs


def member(run, aspect, seed, cfg, metadata, truth, space, loss):
    data = json.loads((run / (loss + ".json")).read_text())
    validate_config(data["config"], cfg)
    if (
        data["loss"] != loss
        or data["aspect"] != aspect
        or data["seed"] != seed
        or any(data["datasets"][f] != str(metadata[f + "_sha256"]) for f in ("train", "valid", "test"))
    ):
        raise ValueError("Run metadata differs")
    history = data["validation"]
    if data["best"] != dict(epoch=1 + int(np.argmax(history)), score=max(history)):
        raise ValueError("Unexpected checkpoint selection")
    x = np.load(run / (loss + ".npy"))
    if x.shape != (len(truth.proteins), len(space)) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid test probabilities")
    return data, x


def _call_score(x, space, truth, go, floor):
    return score(x, space, truth, go) if floor == 0.01 else score(x, space, truth, go, floor=floor)


def evaluate(root, frozen, run, aspect, seed, ensemble=False, *, recipe=None, released=False):
    if released:
        if not ensemble:
            raise ValueError("Released PU-GO scoring evaluates the ensemble from models.tar.gz")
        return replay(root, aspect, run, recipe=recipe, report_mode=True)
    cfg, go, space, _, truth = (
        test_inputs(root, aspect) if recipe is None else test_inputs(root, aspect, recipe=recipe)
    )
    floor = float(cfg.get("score_floor", 0.01))
    prop_mode = cfg.get("propagation_mode", "raw_mean")
    metadata = np.load(frozen / aspect / "data.npz")
    np.testing.assert_array_equal(metadata["terms"], space.terms)
    np.testing.assert_array_equal(metadata["test"], truth.proteins)
    tree = propagation(go, space)
    result = dict(aspect=aspect, seed=seed)
    for fold in ("train", "valid", "test"):
        with (root / aspect / (fold + "_data.pkl")).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != str(metadata[fold + "_sha256"]):
                raise ValueError("Original split changed")
    arms = [(cfg["loss"], "fmax")]
    if cfg.get("baseline") is not None:
        arms.append((cfg["baseline"], "mlp_fmax"))
    if ensemble:
        seeds = [m - 1 for m in cfg["members"]]
        result = dict(aspect=aspect, seeds=seeds)
        if prop_mode != "raw_mean":
            result["propagation_mode"] = prop_mode
        if floor != 0.01:
            result["score_floor"] = floor
        targets = yaml.safe_load(Path(__file__).with_name("next.yaml").read_text())["pugo"]["targets"]
        for loss, key in arms:
            shape = (len(truth.proteins), len(space))
            total = np.zeros(shape, dtype="f4")
            expanded = np.zeros_like(total)
            best = []
            for n in seeds:
                folder = run / f"pugo-{aspect}-{n}"
                data, x = member(folder, aspect, n, cfg, metadata, truth, space, loss)
                total += x
                expanded += propagate(x, tree)
                best.append(data["best"])
            total /= len(seeds)
            expanded /= len(seeds)
            target = targets[key][aspect]
            raw = _call_score(total, space, truth, go, floor)
            mtp = _call_score(propagate(total, tree), space, truth, go, floor)
            ptm = _call_score(expanded, space, truth, go, floor)
            chosen = {"raw_mean": raw, "mean_then_propagate": mtp, "propagate_then_mean": ptm}[prop_mode]
            entry = dict(
                raw_mean=raw,
                target_fmax=target,
                within_tolerance=abs(chosen["fmax"] - target) <= 0.005,
                mean_then_propagate=mtp,
                propagate_then_mean=ptm,
                selected=best,
            )
            if prop_mode != "raw_mean":
                entry["selected_mode"] = prop_mode
                entry["selected_scores"] = chosen
            result[loss] = entry
        return result
    for loss, _ in arms:
        data, x = member(run, aspect, seed, cfg, metadata, truth, space, loss)
        history = data["validation"]
        result[loss] = dict(
            best=data["best"],
            epochs=len(history),
            raw=_call_score(x, space, truth, go, floor),
            propagated=_call_score(propagate(x, tree), space, truth, go, floor),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "run"):
        p.add_argument(name, type=Path)
    p.add_argument("aspect", choices=("mf", "cc", "bp"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--ensemble", action="store_true", help="Run contains subdirectories for all declared seeds"
    )
    p.add_argument("--recipe", type=Path, help="Method or PU-GO recipe YAML")
    p.add_argument("--released", action="store_true", help="Replay released checkpoints from models.tar.gz")
    args = p.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))
