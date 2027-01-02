"""GPU-only fits from the archived DeepGO split or prepared yeast deepNF matrices."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from deepgolab.deepgo import DeepGONetwork, _apply_activation, build_hierarchy, validate_params
from deepgolab.deepnf import train_autoencoder
from torch.nn import functional as F


def deepgo(data, out, branch, config, rate):
    config = validate_params(config)
    fixed = dict(
        max_seq_len=1002,
        ngram_len=3,
        max_ngrams=1000,
        pad_mode="pre",
        strict_sequences=True,
        ppi_dim=256,
        use_ppi=True,
        hierarchical=True,
        architecture="journal",
        propagate_train_labels=True,
        propagate_eval_labels=True,
        evaluate_only=False,
    )
    changed = [k for k, v in fixed.items() if config[k] != v]
    if changed or not config["val_fraction"]:
        raise ValueError(
            f"Archived Swiss-Prot needs a validation fold and fixed inputs and output wiring: {changed}"
        )
    torch.manual_seed(config["seed"])
    with np.load(data / f"{branch}_terms.npz") as spec:
        hierarchy = build_hierarchy(spec["terms"].tolist(), is_a_edges=spec["is_a_edges"])
    # Pin the published output wiring without reading any learned parameters.
    layout = json.loads((data / f"{branch}_merge.json").read_text())
    source = torch.tensor([i for group in layout for i in group], device="cuda")
    dest = torch.tensor([i for i, group in enumerate(layout) for _ in group], device="cuda")
    model = DeepGONetwork(
        hierarchy,
        **{
            k: config[k]
            for k in (
                "max_ngrams",
                "embedding_dim",
                "embedding_dropout",
                "conv_filters",
                "conv_kernel",
                "pool_length",
                "pool_stride",
                "ppi_dim",
                "shared_dim",
                "architecture",
                "conv_activation",
                "dense_activation",
                "weight_init",
            )
        },
    ).cuda()
    options = dict(lr=rate, weight_decay=config["weight_decay"])
    if config["optimizer"] == "rmsprop":
        options.update(alpha=config["rmsprop_alpha"], eps=1e-8)
    optimizer = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "rmsprop": torch.optim.RMSprop,
        "sgd": torch.optim.SGD,
    }[config["optimizer"]]
    opt = optimizer(model.parameters(), **options)
    with np.load(data / f"{branch}_train.npz") as d:
        seq = torch.as_tensor(d["ngrams"], device="cuda", dtype=torch.long)
        net = torch.as_tensor(d["ppi"], device="cuda")
        y = torch.as_tensor(d["labels"], device="cuda", dtype=torch.float32)
    n = int(len(seq) * (1 - config["val_fraction"]))
    order = torch.randperm(len(seq), device="cuda")
    tr, va = order[:n], order[n:]
    batch = config["batch_size"]

    def predict(s, p):
        features = torch.cat([model.encode_sequence(s), p], dim=1)
        raw = model.flat_out(_apply_activation(model.flat_hidden(features), model.dense_activation)).sigmoid()
        return torch.zeros_like(raw).scatter_reduce(1, dest.expand(len(s), -1), raw[:, source], "amax")

    def loss(idx):
        return F.binary_cross_entropy(predict(seq[idx], net[idx]), y[idx])

    best = float("inf")
    history = []
    for epoch in range(config["epochs"]):
        model.train()
        for idx in tr[torch.randperm(n, device="cuda")].split(batch):
            opt.zero_grad(set_to_none=True)
            obj = loss(idx)
            obj.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            cur = float(sum(loss(i) * len(i) for i in va.split(batch)) / len(va))
        if not np.isfinite(cur):
            raise ValueError("Non-finite validation loss")
        history.append(cur)
        if cur < best:
            best = cur
            best_epoch = epoch + 1
            state = copy.deepcopy(model.state_dict())
        print(branch, rate, epoch + 1, cur, flush=True)
        if config["patience"] and epoch + 1 - best_epoch >= config["patience"]:
            break
    model.load_state_dict(state)
    with np.load(data / f"{branch}_test.npz") as t, torch.no_grad():
        s = torch.as_tensor(t["ngrams"], device="cuda", dtype=torch.long)
        p = torch.as_tensor(t["ppi"], device="cuda")
        scores = torch.cat([predict(a, b) for a, b in zip(s.split(batch), p.split(batch), strict=True)])
    np.save(out / "scores.npy", scores.cpu().numpy())
    np.savez(out / "model.npz", **{key: v.cpu().numpy() for key, v in state.items()})
    return dict(
        branch=branch,
        learning_rate=rate,
        seed=config["seed"],
        batch=batch,
        train=n,
        valid=len(va),
        validation_loss=history,
        best_epoch=best_epoch,
        held_out=len(scores),
    )


def fit_yeast(data, out, cfg):
    matrices = [np.load(data / f"network{i}.npy") for i in range(6)]
    x, model, stats = train_autoencoder(
        matrices,
        device="cuda",
        optimizer_name=cfg["optimizer"],
        activation=cfg.get("activation", "sigmoid"),
        loss_name=cfg.get("loss", "bce"),
        nesterov=cfg.get("nesterov", False),
        weight_decay=cfg.get("weight_decay", 0.0),
        **{
            k: cfg[k]
            for k in (
                "branch_dim",
                "shared_dims",
                "bottleneck_dim",
                "noise_factor",
                "noise_std",
                "epochs",
                "batch_size",
                "learning_rate",
                "momentum",
                "valid_fraction",
                "patience",
                "min_delta",
                "seed",
            )
        },
    )
    np.save(out / "deepnf.npy", x)
    return stats


if __name__ == "__main__":
    if os.getenv("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--aspect", choices=("bp", "mf", "cc"))
    parser.add_argument("--rate", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load(args.recipe.read_text())
    if args.seed is not None:
        cfg["params"]["seed"] = args.seed
    start = time.time()
    if cfg["method"] == "deepnf":
        stats = fit_yeast(args.data, args.output, cfg["params"])
    elif cfg["method"] == "deepgo":
        if not args.aspect or (args.rate is not None and args.rate <= 0):
            parser.error("DeepGO needs --aspect and a positive learning rate")
        if cfg["params"]["architecture"] != "journal" or not all(
            cfg["params"][k] for k in ("use_ppi", "hierarchical")
        ):
            parser.error("This experiment requires the hierarchical journal model with interaction features")
        stats = deepgo(
            args.data, args.output, args.aspect, cfg["params"], args.rate or cfg["params"]["learning_rate"]
        )
    else:
        raise ValueError("Expected deepgo or deepnf")
    stats.update(seconds=time.time() - start, hardware=torch.cuda.get_device_name(), torch=torch.__version__)
    (args.output / "fit.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(stats)
