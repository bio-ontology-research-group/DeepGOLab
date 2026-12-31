"""Paired PU-GO control. Both arms see the same initial weights, order, dropout and rate schedule."""

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import deepgolab.recipe  # noqa: F401  registers recipe feature adapters
import numpy as np
import torch
import yaml
from deepgolab.nn.predictor import NeuralPredictor
from deepgolab.nn.trainer import seed_everything
from deepgolab.pugo_config import validate_config
from deepgolab.registry import build
from deepgolab.types import TermSpace


@torch.no_grad()
def pooled_fmax(scores, truth):
    """Match PU-GO's rounded precision_recall_curve F1, grouping equal scores."""
    sorted_scores, indices = scores.flatten().sort(descending=True)
    tp = truth.flatten()[indices].cumsum(0, dtype=torch.int64)
    predicted = torch.arange(1, len(tp) + 1, device=tp.device)
    f1 = 2.0 * tp.double() / (predicted + tp[-1])
    f1[:-1].masked_fill_(sorted_scores[1:] == sorted_scores[:-1], 0.0)
    return round(float(f1.max()), 3)


def rates(cfg, steps, epochs, cycle_up_epochs):
    # Triangular CyclicLR, stepped after every optimizer update, momentum unchanged.
    peak = cfg["max_lr"]
    low = peak * cfg["min_lr_factor"]
    phase = np.arange(steps * epochs, dtype=np.float64) / (cycle_up_epochs * steps)
    return (low + (peak - low) * (1 - np.abs(phase % 2 - 1))).astype("f4")


def run_arm(data, tensors, loss, out, seed, go):
    start = time.monotonic()
    cfg = validate_config(
        json.loads(str(data["config"])),
        yaml.safe_load((Path(__file__).resolve().parents[1] / "recipes/pugo/similarity.yaml").read_text()),
    )
    opt_cfg = cfg["aspects"][str(data["aspect"])]
    bs = opt_cfg["batch_size"]
    x, y, valid, labels, test = tensors
    seed_everything(seed)
    net = NeuralPredictor(**cfg["network"])._build_net(TermSpace(go, data["terms"])).cuda()
    kwargs = {} if loss == "bce" else {k: opt_cfg[k] for k in ("prior", "margin_factor")}
    criterion = build("loss", loss, **kwargs)
    criterion.prepare(y)
    criterion.cuda()
    steps = math.ceil(len(x) / bs)
    schedule = torch.as_tensor(rates(opt_cfg, steps, cfg["epochs"], cfg["cycle_up_epochs"]), device=x.device)
    lr = schedule[0].clone()
    opt = torch.optim.Adam(net.parameters(), lr=lr, capturable=True, fused=True)
    history, best, graph = [], None, None
    static = torch.empty(bs, dtype=torch.long, device=x.device)

    def step(idx):
        opt.zero_grad(set_to_none=True)
        value = criterion(net(x.index_select(0, idx)), y.index_select(0, idx))
        value.backward()
        opt.step()

    for epoch in range(cfg["epochs"]):
        net.train()
        order = np.random.RandomState([seed, epoch]).permutation(len(x))
        batches = torch.as_tensor(order, device=x.device).split(bs)
        for i, idx in enumerate(batches):
            lr.copy_(schedule[epoch * steps + i])
            if len(idx) != bs or (graph is None and i < 5):
                step(idx)
            else:
                static.copy_(idx)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        step(static)
                graph.replay()
        net.eval()
        with torch.no_grad():
            probs = torch.cat([net(v).sigmoid() for v in valid.split(bs)])
            if not torch.isfinite(probs).all():
                raise ValueError("Invalid validation probabilities")
            score = pooled_fmax(probs, labels)
        history.append(score)
        print(loss, epoch + 1, score, round(time.monotonic() - start, 2), flush=True)
        if best is None or score > best["score"]:
            best = dict(epoch=epoch + 1, score=score, state=deepcopy(net.state_dict()))
        elif epoch + 1 - best["epoch"] >= cfg["patience"]:
            break
    net.load_state_dict(best.pop("state"))
    with torch.no_grad():
        probs = torch.cat([net(v).sigmoid() for v in test.split(bs)])
        np.save(out / (loss + ".npy"), probs.cpu().numpy())
    result = dict(
        loss=loss,
        seed=seed,
        best=best,
        validation=history,
        device=torch.cuda.get_device_name(),
        seconds=time.monotonic() - start,
        aspect=str(data["aspect"]),
        config=cfg,
        datasets={f: str(data[f + "_sha256"]) for f in ("train", "valid", "test")},
    )
    (out / (loss + ".json")).write_text(json.dumps(result, indent=2))


def run(root, out, seed, end=None):
    import os

    if os.getenv("PROTFUNC_NO_TRAIN") or not torch.cuda.is_available():
        raise RuntimeError("Training requires a cluster GPU")
    data = np.load(root / "data.npz")
    cfg = validate_config(
        json.loads(str(data["config"])),
        yaml.safe_load((Path(__file__).resolve().parents[1] / "recipes/pugo/similarity.yaml").read_text()),
    )
    out.mkdir(parents=True, exist_ok=True)
    tensors = []
    for fold in ("train", "valid", "test"):
        tensors.append(torch.from_numpy(np.load(root / (fold + ".npy"))).cuda())
        if fold != "test":
            y = torch.zeros((len(data[fold]), len(data["terms"])), device="cuda")
            y[
                torch.as_tensor(data[fold + "_r"], device="cuda"),
                torch.as_tensor(data[fold + "_c"], device="cuda"),
            ] = 1
            tensors.append(y)
    if end is not None and not 0 <= seed <= end < len(cfg["members"]):
        raise ValueError("Invalid ensemble range")
    for n in range(seed, 1 + (seed if end is None else end)):
        dest = out if end is None else out / f"pugo-{data['aspect']}-{n}"
        dest.mkdir(exist_ok=True, parents=True)
        print("Seed", n, flush=True)
        for loss in (cfg["loss"], cfg["baseline"]):
            if (dest / (loss + ".json")).exists():
                raise FileExistsError(loss)
            run_arm(data, tensors, loss, dest, n, "pugo-similarity")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--end", type=int, help="Last seed inclusive. Create per-seed subdirectories.")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.root, args.out, args.seed, args.end)
