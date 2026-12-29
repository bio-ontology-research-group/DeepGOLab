"""Compare all released deepFRI2 weights in the trainer and inference code on a fixed synthetic probe."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import torch
from check import QUEUE


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_checkout(root, expected, paths):
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != expected:
        raise ValueError(f"Expected {expected}, got {head}")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--exit-code", "--quiet", "HEAD", "--", *paths], check=True
    )


@torch.no_grad()
def check(repo, trainer):
    entry = QUEUE["deepfri2"]
    files = ["config.py", "model.py", "load_model.py"]
    verify_checkout(repo, entry["commit"], ["src/deepFRI2/model.py", "src/deepFRI2/config.py", "params"])
    verify_checkout(
        trainer, entry["trainer_commit"], ["configs", *["src/deepfri2_trainer/" + f for f in files]]
    )
    src = repo / "src/deepFRI2"
    params = repo / "params"
    cfg = load("fri_inference_config", src / "config.py")
    infer = load("fri_inference_model", src / "model.py")
    # Only load the architecture and configuration code. No dataset or logging dependencies needed.
    pkg = types.ModuleType("fri_train")
    pkg.__path__ = [str(trainer / "src/deepfri2_trainer")]
    sys.modules["fri_train"] = pkg
    loader = load("fri_train.load_model", trainer / "src/deepfri2_trainer/load_model.py")
    torch.manual_seed(0)
    seq = torch.randn(2, 81, cfg.ESM_DIM)
    dist = torch.rand(2, 80, 80)
    dist = (dist + dist.transpose(1, 2)) / 2
    mask = torch.ones(2, 80)
    mask[1, 63:] = 0
    result = {}
    for branch, names in cfg.MODEL_NAMES.items():
        folder = params / branch
        labels = json.loads((folder / f"labels_{names['fusion']}.json").read_text())
        n = len(labels)
        if len(set(labels.values())) != n or set(map(int, labels)) != set(range(n)):
            raise ValueError("Invalid label map")
        result[branch] = dict(labels=n, stages={})
        for stage, name in names.items():
            conf = sys.modules["fri_train.config"].load_config(stage, branch, config_dir=trainer / "configs")
            a = loader.build_model_from(loader.model_defs, conf, stage, n, cfg.ESM_DIM).eval()
            path = folder / f"{name}.pth"
            state = torch.load(path, weights_only=True, map_location="cpu")
            a.load_state_dict(state.get("state_dict", state), strict=True)
            b = infer.build_deepfri2_model(branch, names, n, "cpu", params_dir=params, model_type=stage)
            b.load_state_dict(state.get("state_dict", state), strict=True)
            x, y = a(seq, dist, mask), b(seq, dist, mask)
            if x.shape != (2, n) or not torch.isfinite(x).all():
                raise ValueError(f"Bad logits for {branch} {stage}")
            torch.testing.assert_close(x, y, rtol=0, atol=1e-6)
            result[branch]["stages"][stage] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), max_abs_error=float((x - y).abs().max())
            )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("trainer", type=Path)
    args = ap.parse_args()
    print(json.dumps(check(args.repo.resolve(), args.trainer.resolve()), indent=2))
