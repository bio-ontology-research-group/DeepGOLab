"""Train a TALE submodel on a prepared split. Evaluate at the predeclared epoch only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from deepgolab.nn.tale import TALE
from deepgolab.nn.trainer import KerasAdam
from deepgolab.pugo_config import TaleConfig, strip_tale_defaults


def batch_tokens(tokens, offsets, rows, positions, train, *, window="first"):
    start = offsets[rows]
    size = offsets[rows + 1] - start
    # Random contiguous training window. Use the first or center window for final inference.
    if train:
        choices = (size - len(positions) + 1).clamp_min(1)
        start = start + (torch.rand(len(rows), device=start.device) * choices).long()
    elif window == "center":
        extra = (size - len(positions)).clamp_min(0)
        start = start + (extra // 2)
    elif window != "first":
        raise ValueError(f"Unsupported inference window {window!r}")
    idx = (start[:, None] + positions).clamp_max(len(tokens) - 1)
    x = tokens[idx]
    return x.masked_fill(positions >= size[:, None], 0).long()


def _resolve_device():
    if os.environ.get("PROTFUNC_NO_TRAIN") == "1":
        raise RuntimeError("Use a cluster GPU allocation")
    requested = os.environ.get("PROTFUNC_TALE_DEVICE")
    if requested:
        return torch.device(requested)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a cluster GPU allocation")
    return torch.device("cuda")


def _make_optimizer(params, cfg: TaleConfig, device: torch.device):
    fused = device.type == "cuda"
    if cfg.optimizer == "keras_adam":
        return KerasAdam(
            params, lr=cfg.learning_rate, eps=cfg.adam_eps, weight_decay=cfg.weight_decay, fused=fused
        )
    if cfg.optimizer == "adam":
        return torch.optim.Adam(
            params, lr=cfg.learning_rate, eps=cfg.adam_eps, weight_decay=cfg.weight_decay, fused=fused
        )
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            params, lr=cfg.learning_rate, eps=cfg.adam_eps, weight_decay=cfg.weight_decay, fused=fused
        )
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9)
    raise ValueError(f"Unsupported TALE optimizer {cfg.optimizer!r}")


def _get_rng_state(device: torch.device):
    return torch.cuda.get_rng_state() if device.type == "cuda" else torch.get_rng_state()


def _set_rng_state(state, device: torch.device):
    if device.type == "cuda":
        torch.cuda.set_rng_state(state)
    else:
        torch.set_rng_state(state)


def train(args):
    device = _resolve_device()
    start = time.monotonic()
    raw_cfg = yaml.safe_load(args.recipe.read_text())
    if not isinstance(raw_cfg, dict):
        raise ValueError("Invalid TALE recipe YAML")
    # Support passing either a full method YAML (with method/protocol/no_hit) or a standalone TALE recipe
    clean_input = {k: v for k, v in raw_cfg.items() if k not in ("method", "protocol", "no_hit")}
    parsed = TaleConfig.model_validate(clean_input)
    cfg = strip_tale_defaults(parsed.model_dump(exclude_none=True))
    settings = parsed.aspects[args.aspect]
    if not 1 <= args.member <= len(settings.regular_lambda):
        raise ValueError(f"TALE member {args.member} outside 1..{len(settings.regular_lambda)}")
    lam = settings.regular_lambda[args.member - 1]
    batch_size = settings.batch_size
    dest = args.out / f"{args.aspect}-{args.member}"
    dest.mkdir(exist_ok=True, parents=True)
    path = args.data / (args.aspect + ".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Input checksum mismatch")
    seed = parsed.seed + args.member - 1
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    provenance = dict(recipe=cfg, data=info, seed=seed, aspect=args.aspect, member=args.member)
    model_cfg = parsed.model_dump(exclude_none=True)
    with np.load(path) as data:
        model = TALE(model_cfg, data["ancestors"], data["edges"]).to(device)
        tokens = torch.as_tensor(data["train_tokens"], device=device)
        offsets = torch.as_tensor(data["train_offsets"], device=device)
        labels = torch.as_tensor(data["labels"], device=device, dtype=torch.long)
    optimizer = _make_optimizer(model.parameters(), parsed, device)
    n, _, width = info["counts"]
    use_filter = parsed.filter_training == "standard_residues_max_length" or (
        parsed.filter_training is None and settings.eligible_sha256 is not None
    )
    if use_filter:
        index = args.data / (args.aspect + "-eligible.npy")
        if index.exists():
            rows = np.load(index)
        elif (args.recipe.parent / index.name).exists():
            rows = np.load(args.recipe.parent / index.name)
        else:
            # Compute deterministically from training tokens/offsets when running novel length variants
            raw_tok = tokens.cpu().numpy()[: int(offsets[-1])]
            raw_off = offsets.cpu().numpy()
            standard = np.logical_and(raw_tok >= 1, raw_tok <= 20)
            rows = np.flatnonzero(
                np.logical_and.reduceat(standard, raw_off[:-1]) & (np.diff(raw_off) <= parsed.length)
            ).astype("<i8")
        if settings.eligible_sha256 is not None and (
            hashlib.sha256(rows.tobytes()).hexdigest() != settings.eligible_sha256
        ):
            raise ValueError("Wrong training filter")
        if (
            rows.dtype != np.dtype("<i8")
            or len(rows) == 0
            or not 0 <= rows[0] <= rows[-1] < n
            or np.any(np.diff(rows) <= 0)
        ):
            raise ValueError("Wrong training filter")
        order = torch.as_tensor(rows, device=device)
        n = len(rows)
    else:
        order = torch.arange(n, device=device)
    steps = n // batch_size
    if steps < 1:
        raise ValueError(f"batch_size ({batch_size}) exceeds available training proteins ({n})")
    pos = torch.arange(parsed.length, device=device)
    first = 0
    path_ckpt = dest / "latest.pt"
    if path_ckpt.exists():
        saved = torch.load(path_ckpt, weights_only=True, map_location="cpu")
        if saved["provenance"] != provenance:
            raise ValueError("Different data, seed or recipe in checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        order = saved["order"].to(device)
        _set_rng_state(saved["rng"], device)
        first = saved["next_step"]
    member_epochs = settings.member_epochs or [parsed.epochs] * len(settings.regular_lambda)
    epochs = member_epochs[args.member - 1]
    total = epochs * steps
    dev_name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    print(
        f"{args.aspect} member {args.member} lambda {lam} {steps} batches per epoch "
        f"device {dev_name} restarting at {first}/{total}",
        flush=True,
    )
    (dest / "run.json").write_text(json.dumps(provenance, indent=2))
    clock = time.monotonic()
    for step in range(first, total):
        i = step % steps
        if step and not i:
            order = order[torch.randperm(n, device=device)]
        rows = order[i * batch_size : (i + 1) * batch_size]
        x = batch_tokens(tokens, offsets, rows, pos, train=True)
        y = torch.zeros(batch_size, width + 1, device=device).scatter_(1, labels[rows], 1.0)[:, :-1]
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(model(x), y, lam)
        loss.backward()
        optimizer.step()
        done = step + 1
        if done % 100 == 0 or done % steps == 0 or step == first:
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError("nonfinite loss")
            elapsed = max(time.monotonic() - clock, 1e-9)
            print(
                f"step {done}/{total} loss {value:.7f} seconds {elapsed:.2f} "
                f"steps/s {(done - first) / elapsed:.3f}",
                flush=True,
            )
        stop = args.budget and time.monotonic() - start >= args.budget
        if stop or done % steps == 0 or done % 3000 == 0:
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    order=order.cpu(),
                    next_step=done,
                    rng=_get_rng_state(device),
                    provenance=provenance,
                ),
                dest / "next.pt",
            )
            os.replace(dest / "next.pt", path_ckpt)
        if stop and done < total:
            print(f"checkpointed {done}/{total}", flush=True)
            return
    model.eval()
    with torch.inference_mode(), np.load(path) as data:
        test = torch.as_tensor(data["test_tokens"], device=device)
        test_off = torch.as_tensor(data["test_offsets"], device=device)
        outputs = []
        for rows in torch.arange(len(test_off) - 1, device=device).split(batch_size):
            outputs.append(
                model(
                    batch_tokens(test, test_off, rows, pos, False, window=parsed.inference_window)
                ).sigmoid()
            )
        np.save(dest / "test.partial.npy", torch.cat(outputs).cpu().numpy())
        os.replace(dest / "test.partial.npy", dest / "test.npy")
    print("training complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("aspect", choices=["mf", "bp", "cc"])
    ap.add_argument("member", type=int)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--recipe", type=Path, default=Path("ours.yaml"))
    ap.add_argument("--budget", type=int, default=0, help="Checkpoint after this many seconds")
    train(ap.parse_args())
