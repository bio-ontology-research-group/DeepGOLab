"""CLEAN split100 → new, from released projection weights and ESM-1b to enzyme calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
from collections import OrderedDict

import numpy as np

FILES = {
    "esm1b_t33_650M_UR50S.pt": "0569754efaff7dcb7e068c27367bc73f10afb4b450ea30aac30d9bc60783a8b1",
    "new.csv": "33e1ff5356c206b99449b3b2a3903bff41b1f30317be057f66f821d32534e259",
    "split100.csv": "daa045ea3ccf332b95ce1074cfacc0734481d4191ff1b496b61809cc1fd17ed0",
    "split100.pth": "02ba4f54d44cef4e5c3ff0b94e7cafeeeaaa649cd45dc109ed701ee01b8fad99",
    "100.pt": "a8dfe7e3401d356c771e84467d7649ee43ee80e2b688f0b4b9778536e693bcb8",
}


def verify(root, name):
    with (root / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
            raise ValueError(f"Unexpected CLEAN input {name}")


def read(root, name):
    verify(root, name)
    with (root / name).open() as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        for row in rows:
            yield row[0], row[1].split(";"), row[2]


def prepare(root, out):
    groups = {}
    for key, terms, _ in read(root, "split100.csv"):
        for term in terms:
            groups.setdefault(term, set()).add(key)
    ids, _, sequences = zip(*read(root, "new.csv"), strict=True)
    counts = list(map(len, groups.values()))
    if (len(groups), sum(counts), len(set(ids)), len(ids)) != (5242, 241025, 392, 392):
        raise ValueError("Unexpected split size")
    np.savez(out / "inputs.npz", ids=ids, sequences=sequences, terms=list(groups), counts=counts)


def project(state, x):
    import torch.nn.functional as F

    def affine(name, x):
        return F.linear(x, state[name + ".weight"], state[name + ".bias"])

    for i in ["1", "2"]:
        h = affine("fc" + i, x)
        x = F.layer_norm(h, (h.shape[-1],), state["ln" + i + ".weight"], state["ln" + i + ".bias"]).relu()
    return affine("fc3", x)


class LegacyESM:
    """Limit the original ESM-1b pre-zip checkpoint to its four known globals."""

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            import torch

            allowed = {
                ("collections", "OrderedDict"): OrderedDict,
                ("argparse", "Namespace"): argparse.Namespace,
                ("torch", "FloatStorage"): torch.FloatStorage,
                ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            }
            if (module, name) not in allowed:
                raise pickle.UnpicklingError("Unsupported global in ESM checkpoint")
            return allowed[module, name]

    @staticmethod
    def load(stream, **kwargs):
        return LegacyESM.Unpickler(stream, **kwargs).load()


def predict(root, out, cfg):
    import esm
    import torch

    inputs = dict(np.load(out / "inputs.npz"))
    name = "esm1b_t33_650M_UR50S"
    for file in ["100.pt", "split100.pth", name + ".pt"]:
        verify(root, file)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = torch.load(root / (name + ".pt"), map_location="cpu", weights_only=False, pickle_module=LegacyESM)
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(name, raw)
    del raw
    model = model.to(device).eval()
    layer = cfg["layer"]
    dataset = esm.FastaBatchedDataset(inputs["ids"].tolist(), inputs["sequences"].tolist())
    convert = alphabet.get_batch_converter(1022)
    reps = torch.empty(len(dataset), 1280)
    with torch.inference_mode():
        for batch in dataset.get_batch_indices(cfg["tokens"], extra_toks_per_seq=2):
            _, seq, tokens = convert([dataset[i] for i in batch])
            values = model(tokens.to(device), repr_layers=[layer])["representations"][layer]
            for row, i in enumerate(batch):
                reps[i] = values[row, 1 : 1 + len(seq[row])].mean(0).cpu()
            print("batch", len(batch), tokens.shape, flush=True)
        weights = torch.load(root / "split100.pth", map_location="cpu", weights_only=True)
        train = torch.load(root / "100.pt", map_location="cpu", weights_only=True)
        centres = torch.stack([block.mean(0) for block in train.split(inputs["counts"].tolist())])
        queries = project(weights, reps)
        distances = torch.stack([(centres - v).norm(dim=1) for v in queries])
    np.savez(out / "distances.npz", ids=inputs["ids"], terms=inputs["terms"], distances=distances.numpy())


def score(root, out, target):
    from .datasets._convert import sets_to_matrix
    from .metrics import weighted_f1
    from .replay import maximum_separation
    from .types import ProteinTermMatrix, TermSpace

    data = dict(np.load(out / "distances.npz"))
    truth = {pid: set(terms) for pid, terms, _ in read(root, "new.csv")}
    ids = data["ids"].tolist()
    if ids != list(truth) or data["terms"].tolist() != np.load(out / "inputs.npz")["terms"].tolist():
        raise ValueError("Different query or class order")
    calls = maximum_separation(data["distances"])
    pred = ProteinTermMatrix(ids, TermSpace("clean", data["terms"]), calls)
    space = TermSpace("clean", sorted(set.union(*truth.values())))
    labels = ProteinTermMatrix(ids, space, sets_to_matrix(ids, truth, space.terms), kind="labels")
    value = weighted_f1(pred.select_terms(space, missing="empty"), labels)["all"]
    return dict(
        source="released",
        proteins=len(ids),
        classes=len(space),
        centres=len(data["terms"]),
        weighted_f1=value,
        published=target,
        within_tolerance=abs(value - target) <= 0.005,
    )
