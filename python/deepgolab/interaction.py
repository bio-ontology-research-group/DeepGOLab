"""Train and score the DeepGraphGO protocol on the published network and split files."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping

import numpy as np
import scipy.sparse as sp

DEFAULT_INPUTS = {
    "features": "interpro",
    "feature_file": "ppi_interpro.npz",
    "network_file": "ppi_mat.npz",
    "network_ids_file": "ppi_pid_list.txt",
    "homology": "matched_hits",
    "hits_file": "matched.tsv",
    "min_hit_score": 0.0,
    "top": 100,
    "normalization": "asymmetric",
    "self_loop": 1.0,
}
DEFAULT_MODEL = {
    "encoder": "interaction_gcn",
    "hidden": 512,
    "depth": 2,
    "dropout": 0.5,
    "residual": True,
    "activation": "relu",
    "input_pooling": "sum",
}
DEFAULT_TRAINING = {
    "loss": "bce",
    "pos_weight": 1.0,
    "focal_gamma": 2.0,
    "optimizer": "adamw",
    "learning_rate": 1e-3,
    "weight_decay": 1e-2,
    "grad_clip": None,
    "epochs": 10,
    "batch_size": 40,
    "selection": "val_fmax",
    "seeds": [0, 1, 2],
    "device": "auto",
}
DEFAULT_INFERENCE = {
    "batch_size": None,
    "ensemble": "mean",
}
DEFAULT_EVALUATION = {
    "metric": "deepgraphgo.fmax",
    "exclude_roots": True,
    "top_pair_aupr": 200,
    "postprocess": [],
}

ROOT_TERMS = frozenset({"GO:0003674", "GO:0008150", "GO:0005575"})


def _safe_relpath(name: str) -> str:
    if not isinstance(name, str) or not name or os.path.isabs(name) or ".." in name.split("/"):
        raise ValueError(f"Expected relative filename inside root, got {name!r}")
    return name


def resolve_config(cfg: Mapping[str, object]) -> dict[str, object]:
    """Normalize both legacy flat InteractionRecipe dicts and structured component dicts."""
    raw = dict(cfg)
    inputs = dict(DEFAULT_INPUTS)
    model = dict(DEFAULT_MODEL)
    training = dict(DEFAULT_TRAINING)
    inference = dict(DEFAULT_INFERENCE)
    evaluation = dict(DEFAULT_EVALUATION)

    if isinstance(raw.get("inputs"), Mapping):
        inputs.update(raw["inputs"])
    if isinstance(raw.get("model"), Mapping):
        model.update(raw["model"])
    if isinstance(raw.get("training"), Mapping):
        training.update(raw["training"])
    if isinstance(raw.get("inference"), Mapping):
        inference.update(raw["inference"])
    if isinstance(raw.get("evaluation"), Mapping):
        evaluation.update(raw["evaluation"])

    # Legacy top-level keys remain authoritative when flat dicts are passed directly.
    if "top" in raw and raw["top"] is not None and not isinstance(raw.get("inputs"), Mapping):
        inputs["top"] = int(raw["top"])
    for key in ("hidden", "depth", "dropout"):
        if key in raw and raw[key] is not None and not isinstance(raw.get("model"), Mapping):
            model[key] = raw[key]
    for key in ("epochs", "batch_size", "seeds"):
        if key in raw and raw[key] is not None and not isinstance(raw.get("training"), Mapping):
            training[key] = raw[key]

    for key in ("feature_file", "network_file", "network_ids_file", "hits_file"):
        inputs[key] = _safe_relpath(str(inputs[key]))
    if inputs["features"] not in ("interpro", "identity", "degree"):
        raise ValueError(f"Unsupported input feature mode {inputs['features']!r}")
    if inputs["homology"] not in ("matched_hits", "direct_only"):
        raise ValueError(f"Unsupported homology mode {inputs['homology']!r}")
    if float(inputs["min_hit_score"]) < 0 or not np.isfinite(float(inputs["min_hit_score"])):
        raise ValueError("min_hit_score must be finite and nonnegative")
    if int(inputs["top"]) <= 0:
        raise ValueError("top must be positive")
    if inputs["normalization"] not in ("asymmetric", "symmetric", "row", "none"):
        raise ValueError(f"Unsupported normalization {inputs['normalization']!r}")
    if float(inputs["self_loop"]) <= 0 or not np.isfinite(float(inputs["self_loop"])):
        raise ValueError("self_loop must be finite and positive")

    if model["encoder"] != "interaction_gcn":
        raise ValueError(f"Unsupported encoder {model['encoder']!r}")
    if int(model["hidden"]) <= 0 or int(model["depth"]) < 0:
        raise ValueError("hidden must be positive and depth must be nonnegative")
    if not (0.0 <= float(model["dropout"]) < 1.0):
        raise ValueError("dropout must be in [0, 1)")
    if model["activation"] not in ("relu", "elu", "gelu", "silu", "tanh"):
        raise ValueError(f"Unsupported activation {model['activation']!r}")
    if model["input_pooling"] not in ("sum", "mean", "max"):
        raise ValueError(f"Unsupported input_pooling {model['input_pooling']!r}")

    if training["loss"] not in ("bce", "weighted_bce", "focal"):
        raise ValueError(f"Unsupported loss {training['loss']!r}")
    if float(training["pos_weight"]) <= 0 or not np.isfinite(float(training["pos_weight"])):
        raise ValueError("pos_weight must be positive")
    if float(training["focal_gamma"]) < 0 or not np.isfinite(float(training["focal_gamma"])):
        raise ValueError("focal_gamma must be nonnegative")
    if training["optimizer"] not in ("adamw", "adam", "sgd"):
        raise ValueError(f"Unsupported optimizer {training['optimizer']!r}")
    if float(training["learning_rate"]) <= 0 or not np.isfinite(float(training["learning_rate"])):
        raise ValueError("learning_rate must be positive")
    if float(training["weight_decay"]) < 0 or not np.isfinite(float(training["weight_decay"])):
        raise ValueError("weight_decay must be nonnegative")
    if training["grad_clip"] is not None and (
        float(training["grad_clip"]) <= 0 or not np.isfinite(float(training["grad_clip"]))
    ):
        raise ValueError("grad_clip must be positive when set")
    if int(training["epochs"]) <= 0 or int(training["batch_size"]) <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if training["selection"] not in ("val_fmax", "val_loss", "last"):
        raise ValueError(f"Unsupported selection criterion {training['selection']!r}")
    seeds = [int(s) for s in training["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected at least one seed and all seeds distinct")
    training["seeds"] = seeds
    if training["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device {training['device']!r}")

    if inference["batch_size"] is not None and int(inference["batch_size"]) <= 0:
        raise ValueError("inference.batch_size must be positive when set")
    if inference["ensemble"] not in ("mean", "max", "median"):
        raise ValueError(f"Unsupported ensemble aggregation {inference['ensemble']!r}")

    if evaluation["metric"] not in ("deepgraphgo.fmax", "flat.fmax", "pair.aupr_micro"):
        raise ValueError(f"Unsupported evaluation metric {evaluation['metric']!r}")
    if evaluation["top_pair_aupr"] is not None and int(evaluation["top_pair_aupr"]) <= 0:
        raise ValueError("top_pair_aupr must be positive when set")

    post_steps = list(evaluation.get("postprocess", []))
    normalized_steps = []
    for step in post_steps:
        if not isinstance(step, Mapping) or "name" not in step:
            raise ValueError("Each postprocess step must be a mapping with 'name'")
        name = step["name"]
        if name == "threshold":
            t = float(step.get("t", 0.0))
            if not np.isfinite(t) or t < 0.0 or t > 1.0:
                raise ValueError("threshold postprocess requires t in [0, 1]")
            normalized_steps.append({"name": "threshold", "t": t})
        elif name == "top_k":
            k = int(step.get("k", 0))
            if k < 1:
                raise ValueError("top_k postprocess requires k >= 1")
            normalized_steps.append({"name": "top_k", "k": k})
        else:
            raise ValueError(f"Unsupported postprocess step {name!r}")
    evaluation["postprocess"] = normalized_steps

    return {
        "benchmark": raw.get("benchmark"),
        "method": "deepgraphgo",
        "inputs": inputs,
        "model": model,
        "training": training,
        "inference": inference,
        "evaluation": evaluation,
    }


def _config_for_prepare(resolved: Mapping[str, object]) -> dict[str, object]:
    return dict(resolved["inputs"])


def _config_for_member(resolved: Mapping[str, object]) -> dict[str, object]:
    return {
        "inputs": resolved["inputs"],
        "model": resolved["model"],
        "training": resolved["training"],
        "inference": {"batch_size": resolved["inference"]["batch_size"]},
    }


def labels(path):
    by_id = {}
    for line in path.read_text().splitlines():
        pid, term, *_ = line.split()
        by_id.setdefault(pid, set()).add(term)
    return by_id


def ids(root, prefix, *, list_file: str | None = None, check_fasta: bool = True):
    pid_path = root / (list_file if list_file is not None else f"{prefix}_pid_list.txt")
    names = pid_path.read_text().splitlines()
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate protein identifiers in {pid_path.name}")
    fasta_path = root / f"{prefix}.fasta"
    if check_fasta and fasta_path.is_file():
        with fasta_path.open() as stream:
            if names != [line[1:].split()[0] for line in stream if line.startswith(">")]:
                raise ValueError(f"Invalid protein order for {prefix}")
    elif check_fasta:
        raise FileNotFoundError(fasta_path)
    return names


def map_rows(root, index, *, hits_file="matched.tsv", min_score=0.0):
    hits = {}
    with (root / hits_file).open() as stream:
        for line in stream:
            q, t, value = line.split()
            score = float(value)
            if t not in index or not np.isfinite(score) or score < 0:
                raise ValueError("Invalid similarity hit")
            if score < min_score:
                continue
            if q != t and (q not in hits or hits[q][0] < score):
                hits[q] = (score, index[t])
    return {k: v for k, (_, v) in hits.items()} | index


def _build_features(root, n_nodes, network, inputs_cfg):
    mode = inputs_cfg["features"]
    if mode == "interpro":
        features = sp.load_npz(root / inputs_cfg["feature_file"]).tocsr().astype("f4")
        if features.shape[0] != n_nodes or not np.isfinite(features.data).all():
            raise ValueError("Network and InterPro indices disagree")
        return features
    if mode == "identity":
        return sp.eye(n_nodes, dtype="f4", format="csr")
    if mode == "degree":
        deg_row = np.asarray(network.sum(axis=1)).ravel()
        deg_col = np.asarray(network.sum(axis=0)).ravel()
        nnz_row = np.diff(network.tocsr().indptr).astype("f4")
        dense = np.stack(
            [np.log1p(np.maximum(deg_row, 0.0)), np.log1p(np.maximum(deg_col, 0.0)), np.log1p(nnz_row)],
            axis=1,
        ).astype("f4")
        return sp.csr_matrix(dense)
    raise ValueError(f"Unsupported input feature mode {mode!r}")


def prepare(root, out, aspect, cfg):
    from .nn.interaction import incoming

    resolved = resolve_config(cfg)
    inp = resolved["inputs"]
    ppi_fasta = (root / "ppi.fasta").is_file()
    names = ids(root, "ppi", list_file=inp["network_ids_file"], check_fasta=ppi_fasta)
    index = {s: i for i, s in enumerate(names)}
    if inp["homology"] == "matched_hits":
        merged = map_rows(root, index, hits_file=inp["hits_file"], min_score=float(inp["min_hit_score"]))
    else:
        merged = index
    network = sp.load_npz(root / inp["network_file"])
    if network.shape != (len(names), len(names)):
        raise ValueError("Network and InterPro indices disagree")
    features = _build_features(root, len(names), network, inp)
    data = {
        "top": int(inp["top"]),
        "inputs_config": json.dumps(_config_for_prepare(resolved), sort_keys=True),
    }
    seen = set()
    for fold in ["train", "valid", "test"]:
        prefix = aspect + "_" + fold
        proteins = ids(root, prefix)
        if seen.intersection(proteins):
            raise ValueError("Overlapping partitions")
        seen.update(proteins)
        idx = index if fold == "train" else merged
        nodes = np.array([idx.get(pid, -1) for pid in proteins])
        data[fold + "_ids"] = np.array(proteins)
        data[fold + "_nodes"] = nodes
        if fold == "test":
            continue
        by_id = labels(root / (prefix + "_go.txt"))
        if not set(proteins).issubset(by_id):
            raise ValueError("Training or validation labels missing")
        if fold == "train":
            terms = sorted(set.union(*(by_id[p] for p in proteins)))
            cols = {t: i for i, t in enumerate(terms)}
            data["terms"] = np.asarray(terms)
        pairs = [(i, cols[t]) for i, p in enumerate(proteins) for t in by_id[p] if t in cols]
        row, col = zip(*pairs, strict=True)
        y = sp.csr_matrix((np.ones(len(row), "f4"), (row, col)), shape=(len(proteins), len(cols)))
        sp.save_npz(out / (fold + ".npz"), y, compressed=False)
    graph = incoming(
        network,
        int(inp["top"]),
        normalization=str(inp["normalization"]),
        self_loop=float(inp["self_loop"]),
    )
    sp.save_npz(out / "graph.npz", graph, compressed=False)
    sp.save_npz(out / "features.npz", features, compressed=False)
    np.savez(out / "split.npz", **data)
    for fold in ["train", "valid", "test"]:
        nodes = data[fold + "_nodes"]
        print(fold, len(nodes), int((nodes >= 0).sum()), flush=True)


def validation_fmax(y, x):
    # The legacy validation implementation averages over every mapped protein.
    # A row with no training-vocabulary truth makes its recall undefined.
    counts = y.sum(1)
    if np.any(counts == 0):
        raise ValueError("Empty validation truth in training vocabulary")
    best = 0.0
    for threshold in np.arange(101) / 100:
        calls = x >= threshold
        size = calls.sum(1)
        active = size > 0
        if not active.any():
            continue
        correct = (calls * y).sum(1)
        p = (correct[active] / size[active]).mean()
        r = (correct / counts).mean()
        if p + r:
            best = max(best, float(2 * p * r / (p + r)))
    return best


def tensor_fmax(truth, scores):
    """Evaluate the official threshold grid in small slices on the training device."""
    import torch

    counts = truth.sum(dim=1)
    values = []
    for cut in (torch.arange(101, device=scores.device) / 100).split(4):
        calls = scores[None, :, :] >= cut[:, None, None]
        size = calls.sum(dim=2)
        correct = (calls & truth.bool()).sum(dim=2)
        precision = (correct.double() / size.clamp_min(1)).sum(1) / (size > 0).sum(1).clamp_min(1)
        recall = (correct.double() / counts).mean(1)
        values.append((2 * precision * recall / (precision + recall).clamp_min(1e-15)).amax())
    return torch.stack(values).amax().item()


def _make_loss(trn_cfg):
    import torch
    import torch.nn.functional as F

    kind = trn_cfg["loss"]
    if kind == "bce":
        return F.binary_cross_entropy_with_logits
    if kind == "weighted_bce":
        pw = float(trn_cfg["pos_weight"])
        return lambda logits, target: F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(pw, dtype=logits.dtype, device=logits.device)
        )
    if kind == "focal":
        gamma = float(trn_cfg["focal_gamma"])

        def focal_loss(logits, target):
            ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            p = torch.sigmoid(logits)
            p_t = p * target + (1.0 - p) * (1.0 - target)
            return (ce * (1.0 - p_t) ** gamma).mean()

        return focal_loss
    raise ValueError(f"Unsupported loss {kind!r}")


def _make_optimizer(params, trn_cfg):
    import torch

    opt_name = trn_cfg["optimizer"]
    lr = float(trn_cfg["learning_rate"])
    wd = float(trn_cfg["weight_decay"])
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"Unsupported optimizer {opt_name!r}")


def _select_device(requested: str, *, check: bool) -> str:
    import torch

    if check or requested == "cpu":
        return "cpu"
    if requested == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def train(out, cfg, member, *, check=False, pilot=False):
    import torch

    from .nn.interaction import InteractionNetwork, neighbourhood

    resolved = resolve_config(cfg)
    inp = resolved["inputs"]
    mdl = resolved["model"]
    trn = resolved["training"]
    inf = resolved["inference"]

    if not 1 <= member <= len(trn["seeds"]):
        raise ValueError(f"Member {member} outside configured seeds (1..{len(trn['seeds'])})")
    device = _select_device(str(trn["device"]), check=check)
    graph = sp.load_npz(out / "graph.npz")
    feats = sp.load_npz(out / "features.npz")
    data = dict(np.load(out / "split.npz"))
    if int(data["top"]) != int(inp["top"]):
        raise ValueError("Graph fan-in differs from the recipe")
    if "inputs_config" in data:
        saved_inputs = json.loads(str(data["inputs_config"]))
        if saved_inputs != _config_for_prepare(resolved):
            raise ValueError("Prepared inputs configuration differs from the recipe")
    batch = int(trn["batch_size"])
    infer_batch = int(inf["batch_size"] or batch)
    train_nodes = data["train_nodes"]
    y = sp.load_npz(out / "train.npz")
    valid = data["valid_nodes"] >= 0
    if not valid.any():
        raise ValueError("No mapped validation proteins")
    vy = sp.load_npz(out / "valid.npz")[valid].toarray()
    if trn["selection"] == "val_fmax" and (vy.sum(1) == 0).any():
        raise ValueError("Validation labels outside the training vocabulary")
    seed = int(trn["seeds"][member - 1])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    depth = int(mdl["depth"])
    net = InteractionNetwork(
        feats.shape[1],
        len(data["terms"]),
        int(mdl["hidden"]),
        depth,
        float(mdl["dropout"]),
        residual=bool(mdl["residual"]),
        activation=str(mdl["activation"]),
        input_pooling=str(mdl["input_pooling"]),
    ).to(device)
    opt = _make_optimizer(net.parameters(), trn)
    loss_fn = _make_loss(trn)
    grad_clip = trn["grad_clip"]

    def forward(nodes):
        return net(neighbourhood(graph, feats, nodes, depth))

    @torch.no_grad()
    def predict(nodes):
        net.eval()
        predictions = np.zeros((len(nodes), len(data["terms"])), "f4")
        for start in range(0, len(nodes), infer_batch):
            chunk = nodes[start : start + infer_batch]
            rows = np.flatnonzero(chunk >= 0)
            if len(rows):
                predictions[start + rows] = forward(chunk[rows]).sigmoid().cpu().numpy()
        return predictions

    if check:
        sample = predict(data["valid_nodes"][valid][:infer_batch])
        if not np.isfinite(sample).all():
            raise ValueError("Nonfinite model outputs")
        check_metric = (
            validation_fmax(vy[:infer_batch], sample)
            if not (vy[:infer_batch].sum(1) == 0).any()
            else float(sample.mean())
        )
        print("checked", sample.shape, check_metric)
        return
    valid_truth = torch.as_tensor(vy, device=device)
    selection = str(trn["selection"])
    best = -float("inf")
    dest = out / f"model-{member}.pt"
    if not pilot and dest.exists():
        raise FileExistsError(dest)
    mapped_train = np.flatnonzero(train_nodes >= 0)
    if not len(mapped_train):
        raise ValueError("No mapped training proteins")
    for epoch in range(int(trn["epochs"])):
        net.train()
        order = rng.permutation(mapped_train)
        for offset in range(0, len(order), batch):
            rows = order[offset : offset + batch]
            opt.zero_grad(set_to_none=True)
            logits = forward(train_nodes[rows])
            loss = loss_fn(logits, torch.as_tensor(y[rows].toarray(), device=device))
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=float(grad_clip))
            opt.step()
            if offset % (100 * batch) == 0:
                print(epoch, offset, loss.item(), flush=True)
            if pilot and epoch == 2 and offset >= 849 * batch:
                return
        if pilot and epoch == 2:
            return
        net.eval()
        with torch.no_grad():
            nodes = data["valid_nodes"][valid]
            val_logits = torch.cat(
                [forward(nodes[i : i + infer_batch]) for i in range(0, len(nodes), infer_batch)]
            )
            scores = val_logits.sigmoid()
            if selection == "val_fmax":
                criterion = tensor_fmax(valid_truth, scores)
                reported = criterion
            elif selection == "val_loss":
                val_loss = float(loss_fn(val_logits, valid_truth).item())
                criterion = -val_loss
                reported = val_loss
            else:
                criterion = float(epoch)
                reported = (
                    tensor_fmax(valid_truth, scores)
                    if not (vy.sum(1) == 0).any()
                    else float(-loss_fn(val_logits, valid_truth).item())
                )
        print("validation", epoch, reported, flush=True)
        if not pilot and (selection == "last" or criterion > best):
            best = reported if selection == "last" else criterion
            torch.save(net.state_dict(), dest.with_suffix(".partial"))
            os.replace(dest.with_suffix(".partial"), dest)
    if pilot:
        return
    net.load_state_dict(torch.load(dest, weights_only=True, map_location=device))
    val_summary = -best if selection == "val_loss" else best
    np.savez(
        out / f"member-{member}.npz",
        scores=predict(data["test_nodes"]),
        seed=seed,
        config=json.dumps(cfg, sort_keys=True),
        member_config=json.dumps(_config_for_member(resolved), sort_keys=True),
        selection=selection,
        validation=val_summary,
        inputs=fingerprint(out),
    )


def fingerprint(out):
    h = hashlib.sha256()
    for name in ["graph", "features", "split", "train", "valid"]:
        with (out / (name + ".npz")).open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def _aggregate_ensemble(member_scores: list[np.ndarray], mode: str) -> np.ndarray:
    stacked = np.stack([s.astype("f8") for s in member_scores], axis=0)
    if mode == "mean":
        return stacked.mean(axis=0)
    if mode == "max":
        return stacked.max(axis=0)
    if mode == "median":
        return np.median(stacked, axis=0)
    raise ValueError(f"Unsupported ensemble aggregation {mode!r}")


def _apply_postprocess(pred, steps):
    from .postprocess import Threshold, TopK

    for step in steps:
        if step["name"] == "threshold":
            pred = Threshold(step["t"])(pred)
        elif step["name"] == "top_k":
            pred = TopK(step["k"])(pred)
        else:
            raise ValueError(f"Unsupported postprocess step {step['name']!r}")
    return pred


def _pair_aupr_top(truth_csr: sp.csr_matrix, scores: np.ndarray, top: int | None) -> float:
    from sklearn.metrics import average_precision_score

    work = scores.astype("f8", copy=True)
    if top is not None and top < work.shape[1]:
        drop = work.argpartition(work.shape[1] - top, axis=1)[:, :-top]
        work[np.arange(work.shape[0])[:, None], drop] = -1e100
    y = truth_csr.toarray().ravel()
    if y.sum() == 0:
        return 0.0
    return float(average_precision_score(y, work.ravel()))


def score(root, out, aspect, cfg, target):
    from .datasets._convert import sets_to_matrix
    from .metrics import deepgraphgo_fmax, flat_fmax, pair_aupr_micro
    from .types import ProteinTermMatrix, TermSpace

    resolved = resolve_config(cfg)
    trn = resolved["training"]
    inf = resolved["inference"]
    ev = resolved["evaluation"]

    data = dict(np.load(out / "split.npz"))
    if "inputs_config" in data:
        saved_inputs = json.loads(str(data["inputs_config"]))
        if saved_inputs != _config_for_prepare(resolved):
            raise ValueError("Prepared inputs configuration differs from the recipe")
    proteins = data["test_ids"].tolist()
    truth = labels(root / (aspect + "_test_go.txt"))
    if set(truth) != set(proteins) or proteins != ids(root, aspect + "_test"):
        raise ValueError("Incorrect test roster")
    shape = (len(proteins), len(data["terms"]))
    digest = fingerprint(out)
    expected_member_cfg = _config_for_member(resolved)
    member_scores = []
    member_summaries = []
    for i, seed in enumerate(trn["seeds"], 1):
        with np.load(out / f"member-{i}.npz") as result:
            saved_ok = False
            if "member_config" in result:
                saved_ok = json.loads(str(result["member_config"])) == expected_member_cfg
            elif "config" in result:
                saved_raw = json.loads(str(result["config"]))
                saved_ok = (
                    saved_raw == cfg or _config_for_member(resolve_config(saved_raw)) == expected_member_cfg
                )
            if int(result["seed"]) != seed or str(result["inputs"]) != digest or not saved_ok:
                raise ValueError("Ensemble members disagree on configuration or split")
            scores = result["scores"]
            if (
                scores.shape != shape
                or not np.isfinite(scores).all()
                or (scores < 0).any()
                or (scores > 1).any()
            ):
                raise ValueError("Invalid probabilities")
            if scores[data["test_nodes"] < 0].any():
                raise ValueError("Predictions for unmapped proteins")
            member_scores.append(scores)
            entry = {"seed": int(seed)}
            if "validation" in result:
                entry["validation"] = float(result["validation"])
            member_summaries.append(entry)
    combined = _aggregate_ensemble(member_scores, str(inf["ensemble"]))
    excluded = ROOT_TERMS if ev["exclude_roots"] else frozenset()
    space = TermSpace(
        "deepgraphgo-" + aspect, sorted((set(data["terms"]) | set.union(*truth.values())) - excluded)
    )
    pred = ProteinTermMatrix(proteins, TermSpace(space.ontology, data["terms"]), combined)
    pred = pred.select_terms(space, missing="empty")
    if ev["postprocess"]:
        pred = _apply_postprocess(pred, ev["postprocess"])
    labels_mat = ProteinTermMatrix(
        proteins, space, sets_to_matrix(proteins, truth, space.terms), kind="labels"
    )
    fmax_val = (
        deepgraphgo_fmax(pred, labels_mat)["all"]
        if pred.matrix.nnz > 0 and np.all(np.diff(labels_mat.matrix.indptr) > 0)
        else float(flat_fmax(pred, labels_mat, thresholds=np.arange(0, 101) / 100))
    )
    flat_fmax_val = float(flat_fmax(pred, labels_mat, thresholds=np.arange(1, 101) / 100))
    pair_aupr_val = float(pair_aupr_micro(pred, labels_mat)["all"])
    top_aupr_val = _pair_aupr_top(labels_mat.matrix, pred.matrix.toarray(), ev["top_pair_aupr"])

    primary_metric = str(ev["metric"])
    if primary_metric == "deepgraphgo.fmax":
        primary_value = fmax_val
    elif primary_metric == "flat.fmax":
        primary_value = flat_fmax_val
    else:
        primary_value = pair_aupr_val

    return dict(
        proteins=len(proteins),
        mapped=int((data["test_nodes"] >= 0).sum()),
        ensemble=str(inf["ensemble"]),
        members=member_summaries,
        primary_metric=primary_metric,
        fmax=primary_value if primary_metric in ("deepgraphgo.fmax", "flat.fmax") else fmax_val,
        deepgraphgo_fmax=fmax_val,
        flat_fmax=flat_fmax_val,
        pair_aupr_micro=pair_aupr_val,
        pair_aupr_top=top_aupr_val,
        published=target,
        within_tolerance=abs(primary_value - target) <= 0.005 if target is not None else None,
    )
