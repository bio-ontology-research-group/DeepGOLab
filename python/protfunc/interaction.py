"""Train and score the DeepGraphGO protocol on the published network and split files."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import scipy.sparse as sp


def labels(path):
    by_id = {}
    for line in path.read_text().splitlines():
        pid, term, *_ = line.split()
        by_id.setdefault(pid, set()).add(term)
    return by_id


def ids(root, prefix):
    names = (root / f"{prefix}_pid_list.txt").read_text().splitlines()
    with (root / f"{prefix}.fasta").open() as stream:
        if names != [line[1:].split()[0] for line in stream if line.startswith(">")] or len(
            set(names)
        ) != len(names):
            raise ValueError(f"Invalid protein order for {prefix}")
    return names


def map_rows(root, index):
    hits = {}
    with (root / "matched.tsv").open() as stream:
        for line in stream:
            q, t, value = line.split()
            score = float(value)
            if t not in index or not np.isfinite(score) or score < 0:
                raise ValueError("Invalid similarity hit")
            if q != t and (q not in hits or hits[q][0] < score):
                hits[q] = (score, index[t])
    return {k: v for k, (_, v) in hits.items()} | index


def prepare(root, out, aspect, cfg):
    from .nn.interaction import incoming

    names = ids(root, "ppi")
    index = {s: i for i, s in enumerate(names)}
    merged = map_rows(root, index)
    features = sp.load_npz(root / "ppi_interpro.npz").tocsr().astype("f4")
    network = sp.load_npz(root / "ppi_mat.npz")
    if (
        network.shape != (len(names), len(names))
        or features.shape[0] != len(names)
        or not np.isfinite(features.data).all()
    ):
        raise ValueError("Network and InterPro indices disagree")
    data = {"top": cfg["top"]}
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
    graph = incoming(network, cfg["top"])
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


def train(out, cfg, member, *, check=False, pilot=False):
    import torch

    from .nn.interaction import InteractionNetwork, neighbourhood

    device = "cpu" if check else "cuda"
    graph = sp.load_npz(out / "graph.npz")
    feats = sp.load_npz(out / "features.npz")
    data = dict(np.load(out / "split.npz"))
    if int(data["top"]) != cfg["top"]:
        raise ValueError("Graph fan-in differs from the recipe")
    batch = cfg["batch_size"]
    train_nodes = data["train_nodes"]
    y = sp.load_npz(out / "train.npz")
    valid = data["valid_nodes"] >= 0
    vy = sp.load_npz(out / "valid.npz")[valid].toarray()
    if (vy.sum(1) == 0).any():
        raise ValueError("Validation labels outside the training vocabulary")
    seed = cfg["seeds"][member - 1]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = InteractionNetwork(
        feats.shape[1], len(data["terms"]), cfg["hidden"], cfg["depth"], cfg["dropout"]
    ).to(device)
    opt = torch.optim.AdamW(net.parameters())

    def forward(nodes):
        return net(neighbourhood(graph, feats, nodes, cfg["depth"]))

    @torch.no_grad()
    def predict(nodes):
        net.eval()
        predictions = np.zeros((len(nodes), len(data["terms"])), "f4")
        for start in range(0, len(nodes), batch):
            chunk = nodes[start : start + batch]
            rows = np.flatnonzero(chunk >= 0)
            if len(rows):
                predictions[start + rows] = forward(chunk[rows]).sigmoid().cpu().numpy()
        return predictions

    if check:
        sample = predict(data["valid_nodes"][valid][:batch])
        if not np.isfinite(sample).all():
            raise ValueError("Nonfinite model outputs")
        print("checked", sample.shape, validation_fmax(vy[:batch], sample))
        return
    valid_truth = torch.as_tensor(vy, device=device)
    best = -1.0
    dest = out / f"model-{member}.pt"
    if not pilot and dest.exists():
        raise FileExistsError(dest)
    for epoch in range(cfg["epochs"]):
        net.train()
        order = rng.permutation(np.flatnonzero(train_nodes >= 0))
        for offset in range(0, len(order), batch):
            rows = order[offset : offset + batch]
            opt.zero_grad(set_to_none=True)
            logits = forward(train_nodes[rows])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.as_tensor(y[rows].toarray(), device=device)
            )
            loss.backward()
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
            scores = torch.cat([forward(nodes[i : i + batch]).sigmoid() for i in range(0, len(nodes), batch)])
            score = tensor_fmax(valid_truth, scores)
        print("validation", epoch, score, flush=True)
        if not pilot and score > best:
            best = score
            torch.save(net.state_dict(), dest.with_suffix(".partial"))
            os.replace(dest.with_suffix(".partial"), dest)
    if pilot:
        return
    net.load_state_dict(torch.load(dest, weights_only=True, map_location=device))
    np.savez(
        out / f"member-{member}.npz",
        scores=predict(data["test_nodes"]),
        seed=seed,
        config=json.dumps(cfg, sort_keys=True),
        validation=best,
        inputs=fingerprint(out),
    )


def fingerprint(out):
    h = hashlib.sha256()
    for name in ["graph", "features", "split", "train", "valid"]:
        with (out / (name + ".npz")).open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def score(root, out, aspect, cfg, target):
    from .datasets._convert import sets_to_matrix
    from .metrics import deepgraphgo_fmax
    from .types import ProteinTermMatrix, TermSpace

    data = dict(np.load(out / "split.npz"))
    proteins = data["test_ids"].tolist()
    truth = labels(root / (aspect + "_test_go.txt"))
    if set(truth) != set(proteins) or proteins != ids(root, aspect + "_test"):
        raise ValueError("Incorrect test roster")
    mean = np.zeros((len(proteins), len(data["terms"])))
    digest = fingerprint(out)
    for i, seed in enumerate(cfg["seeds"], 1):
        with np.load(out / f"member-{i}.npz") as result:
            if (
                int(result["seed"]) != seed
                or str(result["inputs"]) != digest
                or json.loads(str(result["config"])) != cfg
            ):
                raise ValueError("Ensemble members disagree on configuration or split")
            scores = result["scores"]
            if (
                scores.shape != mean.shape
                or not np.isfinite(scores).all()
                or (scores < 0).any()
                or (scores > 1).any()
            ):
                raise ValueError("Invalid probabilities")
            if scores[data["test_nodes"] < 0].any():
                raise ValueError("Predictions for unmapped proteins")
            mean += scores.astype("f8") / float(len(cfg["seeds"]))
    roots = {"GO:0003674", "GO:0008150", "GO:0005575"}
    space = TermSpace(
        "deepgraphgo-" + aspect, sorted((set(data["terms"]) | set.union(*truth.values())) - roots)
    )
    pred = ProteinTermMatrix(proteins, TermSpace(space.ontology, data["terms"]), mean)
    pred = pred.select_terms(space, missing="empty")
    labels_mat = ProteinTermMatrix(
        proteins, space, sets_to_matrix(proteins, truth, space.terms), kind="labels"
    )
    value = deepgraphgo_fmax(pred, labels_mat)["all"]
    return dict(
        proteins=len(proteins), fmax=value, published=target, within_tolerance=abs(value - target) <= 0.005
    )
