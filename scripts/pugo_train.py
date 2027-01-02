"""Paired PU-GO control. Both arms see the same initial weights, order, dropout and rate schedule."""

import argparse
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import deepgolab.recipe  # noqa: F401  registers recipe feature adapters
import numpy as np
import torch
import yaml
from deepgolab.nn.predictor import NeuralPredictor
from deepgolab.nn.trainer import KerasAdam, seed_everything
from deepgolab.pugo_config import PUConfig, normalize_pugo_dict, validate_config
from deepgolab.registry import build
from deepgolab.types import TermSpace

DEFAULT_RECIPE = Path(__file__).resolve().parents[1] / "recipes/pugo/similarity.yaml"
PU_LOSS_NAMES = {"pu", "pu_ranking", "pu_ranking_multi"}


@torch.no_grad()
def pooled_fmax(scores, truth):
    """Match PU-GO's rounded precision_recall_curve F1, grouping equal scores."""
    sorted_scores, indices = scores.flatten().sort(descending=True)
    tp = truth.flatten()[indices].cumsum(0, dtype=torch.int64)
    predicted = torch.arange(1, len(tp) + 1, device=tp.device)
    denom = predicted + tp[-1]
    f1 = torch.where(
        denom > 0, 2.0 * tp.double() / denom.clamp_min(1), torch.zeros_like(predicted, dtype=torch.float64)
    )
    if len(f1) > 1:
        f1[:-1].masked_fill_(sorted_scores[1:] == sorted_scores[:-1], 0.0)
    return round(float(f1.max()) if len(f1) else 0.0, 3)


def rates(cfg, steps, epochs, cycle_up_epochs, *, scheduler="cyclic"):
    peak = cfg["max_lr"] if isinstance(cfg, dict) else cfg.max_lr
    if scheduler == "constant":
        return np.full(steps * epochs, peak, dtype="f4")
    if scheduler != "cyclic":
        raise ValueError(f"Unsupported PU-GO scheduler {scheduler!r}")
    # Triangular CyclicLR, stepped after every optimizer update, momentum unchanged.
    low = peak * (cfg["min_lr_factor"] if isinstance(cfg, dict) else cfg.min_lr_factor)
    phase = np.arange(steps * epochs, dtype=np.float64) / (cycle_up_epochs * steps)
    return (low + (peak - low) * (1 - np.abs(phase % 2 - 1))).astype("f4")


def _load_recipe_dict(recipe_path: Path | None) -> tuple[PUConfig, dict]:
    raw = yaml.safe_load((recipe_path or DEFAULT_RECIPE).read_text())
    if not isinstance(raw, dict):
        raise ValueError("Invalid PU-GO recipe YAML")
    clean = {k: v for k, v in raw.items() if k not in ("method", "protocol")}
    if isinstance(clean.get("members"), int) and not isinstance(clean.get("members"), bool):
        clean["members"] = list(range(1, clean["members"] + 1))
    parsed = PUConfig.model_validate(clean)
    return parsed, normalize_pugo_dict(clean)


def _resolve_device() -> torch.device:
    if os.getenv("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training requires a cluster GPU")
    req = os.getenv("PROTFUNC_PUGO_DEVICE")
    if req:
        return torch.device(req)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a cluster GPU")
    return torch.device("cuda")


def _make_optimizer(params, parsed: PUConfig, lr_tensor: torch.Tensor, device: torch.device):
    use_cuda = device.type == "cuda"
    if parsed.optimizer == "adam":
        if use_cuda:
            return torch.optim.Adam(
                params,
                lr=lr_tensor,
                eps=parsed.adam_eps,
                weight_decay=parsed.weight_decay,
                capturable=True,
                fused=True,
            ), True
        return torch.optim.Adam(
            params, lr=float(lr_tensor.item()), eps=parsed.adam_eps, weight_decay=parsed.weight_decay
        ), False
    if parsed.optimizer == "adamw":
        if use_cuda:
            return torch.optim.AdamW(
                params,
                lr=lr_tensor,
                eps=parsed.adam_eps,
                weight_decay=parsed.weight_decay,
                capturable=True,
                fused=True,
            ), True
        return torch.optim.AdamW(
            params, lr=float(lr_tensor.item()), eps=parsed.adam_eps, weight_decay=parsed.weight_decay
        ), False
    if parsed.optimizer == "keras_adam":
        return KerasAdam(
            params, lr=float(lr_tensor.item()), eps=parsed.adam_eps, weight_decay=parsed.weight_decay
        ), False
    if parsed.optimizer == "sgd":
        return torch.optim.SGD(
            params, lr=float(lr_tensor.item()), weight_decay=parsed.weight_decay, momentum=0.9
        ), False
    raise ValueError(f"Unsupported PU-GO optimizer {parsed.optimizer!r}")


def run_arm(data, tensors, loss, out, seed, go, *, recipe_path=None):
    start = time.monotonic()
    parsed, recipe_dict = _load_recipe_dict(recipe_path)
    cfg = validate_config(json.loads(str(data["config"])), recipe_dict)
    aspect_name = str(data["aspect"])
    opt_cfg = parsed.aspects[aspect_name]
    bs = opt_cfg.batch_size
    x, y, valid, labels, test = tensors
    device = x.device
    seed_everything(seed)
    net = (
        NeuralPredictor(**parsed.network.model_dump(exclude_none=True))
        ._build_net(TermSpace(go, data["terms"]))
        .to(device)
    )
    kwargs = {k: getattr(opt_cfg, k) for k in ("prior", "margin_factor")} if loss in PU_LOSS_NAMES else {}
    criterion = build("loss", loss, **kwargs)
    criterion.prepare(y)
    criterion.to(device)
    steps = math.ceil(len(x) / bs)
    sched_arr = rates(opt_cfg, steps, parsed.epochs, parsed.cycle_up_epochs, scheduler=parsed.scheduler)
    schedule = torch.as_tensor(sched_arr, device=device)
    lr = schedule[0].clone()
    opt, can_graph = _make_optimizer(net.parameters(), parsed, lr, device)
    use_graph = can_graph and device.type == "cuda"
    history, best, graph = [], None, None
    static = torch.empty(bs, dtype=torch.long, device=device) if use_graph else None

    def step(idx):
        opt.zero_grad(set_to_none=True)
        value = criterion(net(x.index_select(0, idx)), y.index_select(0, idx))
        value.backward()
        opt.step()

    for epoch in range(parsed.epochs):
        net.train()
        order = np.random.RandomState([seed, epoch]).permutation(len(x))
        batches = torch.as_tensor(order, device=device).split(bs)
        for i, idx in enumerate(batches):
            cur_lr = schedule[epoch * steps + i]
            if can_graph:
                lr.copy_(cur_lr)
            else:
                val_lr = float(cur_lr.item())
                for g in opt.param_groups:
                    g["lr"] = val_lr
            if not use_graph or len(idx) != bs or (graph is None and i < 5):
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
            if parsed.selection_metric == "val_loss":
                val_losses = [
                    float(criterion(net(v), vy).item()) * len(v)
                    for v, vy in zip(valid.split(bs), labels.split(bs), strict=True)
                ]
                val_loss = sum(val_losses) / max(len(valid), 1)
                if not math.isfinite(val_loss):
                    raise ValueError("Invalid validation loss")
                score = round(-val_loss, 6)
            else:
                probs = torch.cat([net(v).sigmoid() for v in valid.split(bs)])
                if not torch.isfinite(probs).all():
                    raise ValueError("Invalid validation probabilities")
                score = pooled_fmax(probs, labels)
        history.append(score)
        print(loss, epoch + 1, score, round(time.monotonic() - start, 2), flush=True)
        if best is None or score > best["score"]:
            best = dict(epoch=epoch + 1, score=score, state=deepcopy(net.state_dict()))
        elif epoch + 1 - best["epoch"] >= parsed.patience:
            break
    net.load_state_dict(best.pop("state"))
    with torch.no_grad():
        probs = torch.cat([net(v).sigmoid() for v in test.split(bs)])
        np.save(out / (loss + ".npy"), probs.cpu().numpy())
    dev_name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    result = dict(
        loss=loss,
        seed=seed,
        best=best,
        validation=history,
        device=dev_name,
        seconds=time.monotonic() - start,
        aspect=aspect_name,
        config=cfg,
        datasets={f: str(data[f + "_sha256"]) for f in ("train", "valid", "test")},
    )
    (out / (loss + ".json")).write_text(json.dumps(result, indent=2))


def run(root, out, seed, end=None, *, recipe=None):
    device = _resolve_device()
    data = np.load(root / "data.npz")
    parsed, recipe_dict = _load_recipe_dict(recipe)
    validate_config(json.loads(str(data["config"])), recipe_dict)
    out.mkdir(parents=True, exist_ok=True)
    tensors = []
    for fold in ("train", "valid", "test"):
        tensors.append(torch.from_numpy(np.load(root / (fold + ".npy"))).to(device))
        if fold != "test":
            y = torch.zeros((len(data[fold]), len(data["terms"])), device=device)
            if len(data[fold + "_r"]):
                y[
                    torch.as_tensor(data[fold + "_r"], device=device),
                    torch.as_tensor(data[fold + "_c"], device=device),
                ] = 1
            tensors.append(y)
    if end is not None and not 0 <= seed <= end < len(parsed.members):
        raise ValueError("Invalid ensemble range")
    arms = [parsed.loss] + ([parsed.baseline] if parsed.baseline is not None else [])
    for idx in range(seed, 1 + (seed if end is None else end)):
        # Preserve 0-based directory & seed convention for standard [1..N] members,
        # while honoring explicit custom member numbers (e.g. [3, 7] -> seeds 2, 6).
        actual_seed = parsed.members[idx] - 1
        dest = out if end is None else out / f"pugo-{data['aspect']}-{actual_seed}"
        dest.mkdir(exist_ok=True, parents=True)
        print("Seed", actual_seed, flush=True)
        for loss in arms:
            if (dest / (loss + ".json")).exists():
                raise FileExistsError(loss)
            run_arm(data, tensors, loss, dest, actual_seed, "pugo-similarity", recipe_path=recipe)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--end", type=int, help="Last seed index inclusive. Create per-seed subdirectories.")
    p.add_argument("--recipe", type=Path, help="Method or PU-GO recipe YAML")
    args = p.parse_args()
    if torch.cuda.is_available() and os.getenv("PROTFUNC_PUGO_DEVICE", "cuda") != "cpu":
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.root, args.out, args.seed, args.end, recipe=args.recipe)
    else:
        run(args.root, args.out, args.seed, args.end, recipe=args.recipe)
