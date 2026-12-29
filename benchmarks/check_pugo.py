"""Compare PU-GO logits and ranking loss to a pinned local copy of the authors' model."""

import argparse
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
import yaml
from check import pinned
from deepgolab.nn.losses import PURankingMulti
from deepgolab.nn.predictor import NeuralPredictor
from deepgolab.types import TermSpace
from pugo import HERE, convert


def compare(repo, root, frozen):
    path = repo / "nn.py"
    if path.read_bytes() != pinned(repo, "pugo", "nn.py"):
        raise ValueError("Unexpected model source")
    spec = importlib.util.spec_from_file_location("reference_pugo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = yaml.safe_load((HERE.parent / "recipes/pugo/similarity.yaml").read_text())
    result = {}
    for a, opts in cfg["aspects"].items():
        with tarfile.open(root / a / "models.tar.gz") as f:
            first = next(iter(f))
            if first.name != "pu_10.th":
                raise ValueError("Unexpected checkpoint")
            state = torch.load(io.BytesIO(f.extractfile(first).read()), weights_only=True, map_location="cpu")
        data = np.load(frozen / a / "data.npz")
        b, n = opts["batch_size"], opts["terms"]
        x = torch.from_numpy(np.load(frozen / a / "train.npy", mmap_mode="r")[:b].copy())
        y = torch.zeros((b, n))
        rows, cols = data["train_r"], data["train_c"]
        y[rows[rows < b], cols[rows < b]] = 1
        counts = np.bincount(cols, minlength=n)
        source = mod.PUModel(
            n, opts["prior"], opts["margin_factor"], cfg["loss"], dict(enumerate(counts)), device="cpu"
        )
        source.load_state_dict(state)
        source.eval()
        model = NeuralPredictor(**cfg["network"])._build_net(TermSpace(a, data["terms"]))
        model.load_state_dict(convert(state))
        model.eval()
        loss = PURankingMulti(opts["prior"], opts["margin_factor"])
        loss.prepare(counts[None, :])
        with torch.no_grad():
            actual = model(x)
            expected = source.logits(x)
            value, ref = loss(actual, y), source(x, y)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
            torch.testing.assert_close(value, ref, rtol=1e-6, atol=1e-7)
        result[a] = dict(
            proteins=b,
            terms=n,
            max_logit_error=float((actual - expected).abs().max()),
            loss=float(value),
            reference_loss=float(ref),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "root", "frozen"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
