"""Score individual paired PU-GO arms after training. The paper uses ten-model ensembles."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from deepgolab.pugo_config import validate_config
from pugo import propagate, propagation, score, test_inputs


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


def evaluate(root, frozen, run, aspect, seed, ensemble=False):
    cfg, go, space, _, truth = test_inputs(root, aspect)
    metadata = np.load(frozen / aspect / "data.npz")
    np.testing.assert_array_equal(metadata["terms"], space.terms)
    np.testing.assert_array_equal(metadata["test"], truth.proteins)
    tree = propagation(go, space)
    result = dict(aspect=aspect, seed=seed)
    for fold in ("train", "valid", "test"):
        with (root / aspect / (fold + "_data.pkl")).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != str(metadata[fold + "_sha256"]):
                raise ValueError("Original split changed")
    if ensemble:
        seeds = list(range(len(cfg["members"])))
        result = dict(aspect=aspect, seeds=seeds)
        targets = yaml.safe_load(Path(__file__).with_name("next.yaml").read_text())["pugo"]["targets"]
        for loss, key in ((cfg["loss"], "fmax"), (cfg["baseline"], "mlp_fmax")):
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
            raw = score(total, space, truth, go)
            result[loss] = dict(
                raw_mean=raw,
                target_fmax=target,
                within_tolerance=abs(raw["fmax"] - target) <= 0.005,
                mean_then_propagate=score(propagate(total, tree), space, truth, go),
                propagate_then_mean=score(expanded, space, truth, go),
                selected=best,
            )
        return result
    for loss in (cfg["loss"], cfg["baseline"]):
        data, x = member(run, aspect, seed, cfg, metadata, truth, space, loss)
        history = data["validation"]
        result[loss] = dict(
            best=data["best"],
            epochs=len(history),
            raw=score(x, space, truth, go),
            propagated=score(propagate(x, tree), space, truth, go),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "run"):
        p.add_argument(name, type=Path)
    p.add_argument("aspect", choices=("mf", "cc", "bp"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ensemble", action="store_true", help="Run contains subdirectories for all ten seeds")
    args = p.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))
