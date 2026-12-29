"""Train a TALE submodel on the fixed data/ours split. Evaluate at the predeclared epoch only."""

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


def batch_tokens(tokens, offsets, rows, positions, train):
    start = offsets[rows]
    size = offsets[rows + 1] - start
    # Random contiguous training window. Use the first window for final inference.
    if train:
        choices = (size - len(positions) + 1).clamp_min(1)
        start = start + (torch.rand(len(rows), device=start.device) * choices).long()
    x = tokens[start[:, None] + positions]
    return x.masked_fill(positions >= size[:, None], 0).long()


def train(args):
    if os.environ.get("PROTFUNC_NO_TRAIN") == "1" or not torch.cuda.is_available():
        raise RuntimeError("Use a cluster GPU allocation")
    start = time.monotonic()
    cfg = yaml.safe_load(args.recipe.read_text())
    settings = cfg["aspects"][args.aspect]
    lam = settings["regular_lambda"][args.member - 1]
    batch_size = settings["batch_size"]
    dest = args.out / f"{args.aspect}-{args.member}"
    dest.mkdir(exist_ok=True, parents=True)
    path = args.data / (args.aspect + ".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Input checksum mismatch")
    seed = cfg["seed"] + args.member - 1
    torch.manual_seed(seed)
    provenance = dict(recipe=cfg, data=info, seed=seed, aspect=args.aspect, member=args.member)
    with np.load(path) as data:
        model = TALE(cfg, data["ancestors"], data["edges"]).cuda()
        tokens = torch.as_tensor(data["train_tokens"], device="cuda")
        offsets = torch.as_tensor(data["train_offsets"], device="cuda")
        labels = torch.as_tensor(data["labels"], device="cuda", dtype=torch.long)
    optimizer = KerasAdam(model.parameters(), lr=cfg["learning_rate"], eps=1e-8, fused=True)
    n, _, width = info["counts"]
    if "eligible_sha256" in settings:
        index = args.data / (args.aspect + "-eligible.npy")
        rows = np.load(index if index.exists() else args.recipe.parent / index.name)
        if (
            hashlib.sha256(rows.tobytes()).hexdigest() != settings["eligible_sha256"]
            or rows.dtype != np.dtype("<i8")
            or not 0 <= rows[0] <= rows[-1] < n
            or np.any(np.diff(rows) <= 0)
        ):
            raise ValueError("Wrong training filter")
        order = torch.as_tensor(rows, device="cuda")
        n = len(rows)
    else:
        order = torch.arange(n, device="cuda")
    steps = n // batch_size
    pos = torch.arange(cfg["length"], device="cuda")
    first = 0
    path_ckpt = dest / "latest.pt"
    if path_ckpt.exists():
        saved = torch.load(path_ckpt, weights_only=True, map_location="cpu")
        if saved["provenance"] != provenance:
            raise ValueError("Different data, seed or recipe in checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        order = saved["order"].cuda()
        torch.cuda.set_rng_state(saved["rng"])
        first = saved["next_step"]
    epochs = settings.get("member_epochs", [cfg["epochs"]] * 3)[args.member - 1]
    total = epochs * steps
    print(
        f"{args.aspect} member {args.member} lambda {lam} {steps} batches per epoch "
        f"GPU {torch.cuda.get_device_name()} restarting at {first}/{total}",
        flush=True,
    )
    (dest / "run.json").write_text(json.dumps(provenance, indent=2))
    clock = time.monotonic()
    for step in range(first, total):
        i = step % steps
        if step and not i:
            order = order[torch.randperm(n, device="cuda")]
        rows = order[i * batch_size : (i + 1) * batch_size]
        x = batch_tokens(tokens, offsets, rows, pos, train=True)
        y = torch.zeros(batch_size, width + 1, device="cuda").scatter_(1, labels[rows], 1.0)[:, :-1]
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(model(x), y, lam)
        loss.backward()
        optimizer.step()
        done = step + 1
        if done % 100 == 0 or done % steps == 0 or step == first:
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError("nonfinite loss")
            elapsed = time.monotonic() - clock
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
                    order=order,
                    next_step=done,
                    rng=torch.cuda.get_rng_state(),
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
        test = torch.as_tensor(data["test_tokens"], device="cuda")
        test_off = torch.as_tensor(data["test_offsets"], device="cuda")
        outputs = []
        for rows in torch.arange(len(test_off) - 1, device="cuda").split(batch_size):
            outputs.append(model(batch_tokens(test, test_off, rows, pos, False)).sigmoid())
        np.save(dest / "test.partial.npy", torch.cat(outputs).cpu().numpy())
        os.replace(dest / "test.partial.npy", dest / "test.npy")
    print("training complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("aspect", choices=["mf", "bp", "cc"])
    ap.add_argument("member", type=int, choices=[1, 2, 3])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--recipe", type=Path, default=Path("ours.yaml"))
    ap.add_argument("--budget", type=int, default=0, help="Checkpoint after this many seconds")
    train(ap.parse_args())
