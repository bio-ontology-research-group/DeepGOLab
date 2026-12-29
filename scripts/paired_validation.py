"""Track both validation rules on one GPU training trajectory. Inputs from prepare_dense.py."""

import argparse
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import deepgolab.recipe  # noqa: F401  registers recipe feature adapters
import torch
from deepgolab.axioms import NormalizedAxioms
from deepgolab.nn.data import EpochBatches
from deepgolab.nn.predictor import NeuralPredictor
from deepgolab.nn.trainer import make_scheduler, seed_everything
from deepgolab.registry import build
from deepgolab.types import TermSpace


def unpack(data, key, device):
    x = torch.zeros(tuple(data[key + "_shape"]), device=device)
    i, j, values = [torch.as_tensor(data[key + s], device=device) for s in ("_r", "_c", "_v")]
    x[i, j] = values
    return x


def model(data, meta):
    params = deepcopy(meta["params"])
    if "held" in meta:
        held = set(meta["held"])
        if not held or held.intersection(data["terms"]) or not held <= set(params.pop("hold_out")):
            raise ValueError("Invalid held-out classes")
    if "axioms" in meta:
        ax = NormalizedAxioms(
            release=meta["ontology"], **meta["axioms"], **{k: data[k] for k in ("nf1", "nf2", "nf3", "nf4")}
        )
        params["scorer"]["axioms"] = ax
    p = NeuralPredictor(**params)
    cfg = p.trainer_cfg
    if (
        cfg.optimizer != "adam"
        or cfg.grad_clip
        or cfg.amp
        or params["loss"] != "bce"
        or cfg.early_stopping.metric != "val_loss"
        or cfg.early_stopping.patience < cfg.epochs
    ):
        raise ValueError("Expected full-length Adam/BCE run")
    seed_everything(cfg.seed)
    return p._build_net(TermSpace(meta["ontology"], data["terms"])), cfg, build("loss", p.loss_spec)


def summarize(losses, sizes):
    return {"protein": float(np.average(losses, weights=sizes)), "batch": float(np.mean(losses))}


def predict(net, x, held_ids):
    if held_ids is None:
        return net(x).sigmoid()
    return net.scorer.score_classes(net.encoder(x), held_ids).sigmoid()


def train(path, out, budget):
    start = time.monotonic()
    if os.getenv("PROTFUNC_NO_TRAIN") or not torch.cuda.is_available():
        raise RuntimeError("Training requires a cluster GPU")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError(out)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    net, cfg, criterion = model(data, meta)
    net.cuda()
    criterion.cuda()
    x, y, vx, vy, tx = [
        unpack(data, k, "cuda") for k in ("train_x", "train_y", "valid_x", "valid_y", "test_x")
    ]
    bs = cfg.batch_size
    batches = EpochBatches(len(x), bs, cfg.shuffle, cfg.seed)
    val = list(zip(vx.split(bs), vy.split(bs), strict=True))
    sizes = [len(i) for i, _ in val]
    opt = torch.optim.Adam(
        net.parameters(),
        lr=torch.tensor(cfg.lr, device="cuda"),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=True,
        capturable=True,
    )
    sched = make_scheduler(opt, cfg)
    history, best = [], {}
    resume = out / "progress.pt"
    if resume.exists():
        ck = torch.load(resume, map_location="cuda", weights_only=True)
        if ck["digest"] != digest:
            raise ValueError("Inputs have changed")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        if sched:
            sched.load_state_dict(ck["sched"])
        history, best = ck["history"], ck["best"]
        torch.cuda.set_rng_state(ck["rng"].cpu())
        del ck
    print("device", torch.cuda.get_device_name(), "torch", torch.__version__, "resume", len(history))

    def step(idx):
        opt.zero_grad(set_to_none=True)
        loss = criterion(net(x.index_select(0, idx)), y.index_select(0, idx))
        if "axioms" in meta:
            loss = loss + net.regularizer()
        loss.backward()
        opt.step()

    # Capture full batches only. Capture records operations, the first replay performs the step.
    static = torch.empty(bs, dtype=torch.long, device="cuda")
    graph = None
    for epoch in range(len(history), cfg.epochs):
        net.train()
        batches.set_epoch(epoch)
        ids = torch.as_tensor(np.concatenate(list(batches)), device="cuda")
        for i, idx in enumerate(ids.split(bs)):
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
            losses = torch.stack([criterion(net(u), v) for u, v in val]).double().cpu().numpy()
        metrics = summarize(losses, sizes)
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite validation loss")
        for rule, value in metrics.items():
            if rule not in best or value < best[rule]["loss"]:
                best[rule] = dict(loss=value, epoch=epoch + 1, state=deepcopy(net.state_dict()))
        history.append(dict(epoch=epoch + 1, lr=float(opt.param_groups[0]["lr"]), **metrics))
        if sched:
            sched.step()
        elapsed = time.monotonic() - start
        print(history[-1], "seconds", round(elapsed, 2), flush=True)
        if elapsed >= budget and epoch + 1 < cfg.epochs:
            # Timestamp the end of compute separately from checkpoint I/O.
            (out / "compute_end").write_text(str(time.time()))
            tmp = out / "progress.partial"
            torch.save(
                dict(
                    digest=digest,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    sched=sched.state_dict() if sched else None,
                    rng=torch.cuda.get_rng_state(),
                    history=history,
                    best=best,
                ),
                tmp,
            )
            tmp.replace(resume)
            return
    with torch.no_grad():
        held_ids = None
        if "held" in meta:
            index = net.scorer.axioms.class_index()
            held_ids = torch.tensor([index[t] for t in meta["held"]], device="cuda")
        written = set()
        for row in best.values():
            net.load_state_dict(row.pop("state"))
            epoch = row["epoch"]
            if epoch in written:
                continue
            for fold, inputs in (("valid", vx), ("test", tx)):
                pred = torch.cat([predict(net, u, held_ids) for u in inputs.split(bs)])
                np.save(out / f"{fold}-{epoch}.npy", pred.cpu().numpy())
            written.add(epoch)
    result = dict(
        digest=digest,
        best=best,
        history=history,
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        seconds_last_segment=time.monotonic() - start,
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(best)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--budget", type=int, default=3200)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.data, args.out, args.budget)
