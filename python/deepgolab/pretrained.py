"""Download and run DeepGO Lab's own benchmarked models. No pickle or remote code."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from .snapshot import ChecksumError, Resource, Snapshot, SnapshotFile

ASPECTS = ("mf", "bp", "cc")
ALPHABET = "ARNDCEQGHILKMFPSTWYVBOUXZ"
BASE = "https://github.com/bio-ontology-research-group/DeepGOLab/releases/download"


def catalog():
    """Read the installed registry offline, independently of the working directory."""
    return json.loads(Path(__file__).with_name("model_catalog.json").read_text())


def entry(name):
    models = catalog()
    if name not in models:
        raise ValueError(f"Unknown model {name!r}. Available models: {', '.join(models)}")
    return models[name]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(name, aspect=None, *, root=None, offline=False):
    """Return paths keyed by GO branch. Check the digest on every cache hit."""
    model = entry(name)
    aspects = ASPECTS if aspect is None else (aspect,)
    paths = {}
    for branch in aspects:
        if branch not in model["branches"]:
            raise ValueError(f"{name} has no {branch} weights")
        meta = model["branches"][branch]
        file = f"{name}-{branch}.safetensors"
        resource = Resource(
            name=branch, url=f"{BASE}/{model['release']}/{file}", sha256=meta["sha256"], size=meta["bytes"]
        )
        snap = Snapshot(SnapshotFile(name=name, resources=[resource]), root=root)
        path = snap.path(branch)
        if not path.exists() and offline:
            raise FileNotFoundError(f"No local {name} {branch} weights. Run deepgolab models download {name}")
        if not offline:
            snap.fetch()
        if path.stat().st_size != meta["bytes"] or digest(path) != meta["sha256"]:
            raise ChecksumError(f"Invalid cached weights at {path}. Move the file aside and download again.")
        paths[branch] = path
    return paths


def _load(path, name, aspect):
    from safetensors import safe_open

    from .nn.el import ELEmbeddingScorer
    from .nn.encoders import MLPEncoder
    from .nn.predictor import Net
    from .nn.tale import TALE
    from .types import TermSpace

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["deepgolab"])
        if (meta["model"], meta["aspect"], meta["format"]) != (name, aspect, 1):
            raise ValueError("Wrong model, branch or model format")
        terms = meta["terms"]
        if not terms or len(set(terms)) != len(terms) or any(not re.fullmatch(r"GO:\d{7}", t) for t in terms):
            raise ValueError("Invalid GO vocabulary")
        nets = []
        if name == "tale":
            for member in (1, 2, 3):
                prefix = f"{member}."
                state = {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
                net = TALE(meta["config"], state["ancestors"], state["edges"].T)
                net.load_state_dict(state)
                nets.append(net.eval())
        elif name == "deepgozero":
            space = TermSpace(meta["ontology"], terms)
            encoder = MLPEncoder([len(meta["domains"])], hidden=1024)
            net = Net(encoder, ELEmbeddingScorer(1024, space))
            net.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
            nets.append(net.eval())
        else:
            raise ValueError(f"No inference adapter for {name}")
    return meta, nets


def _scores(nets, inputs):
    import torch

    with torch.inference_mode():
        return torch.stack([net(inputs).sigmoid() for net in nets]).mean(0)


def _records(path):
    """Read plain FASTA. The first field of each header must be unique."""
    seen = set()
    key = None
    seq = []
    with Path(path).open() as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if key is not None:
                    if not seq:
                        raise ValueError(f"Empty sequence for {key}")
                    yield key, "".join(seq)
                header = line[1:].split()
                if not header or header[0] in seen:
                    raise ValueError(f"Missing or duplicate FASTA ID in {line!r}")
                key, seq = header[0], []
                seen.add(key)
            else:
                if key is None:
                    raise ValueError("Expected a FASTA header starting with >")
                if not line.isascii() or set(line.upper()) - set(ALPHABET):
                    raise ValueError(f"Invalid residue for {key}. Accepted alphabet: {ALPHABET}")
                seq.append(line.upper())
    if not seq:
        raise ValueError(f"Empty sequence for {key}" if key else "No FASTA records")
    yield key, "".join(seq)


def _domains(path):
    """Group a two-column protein ID / InterPro ID table."""
    rows = {}
    with Path(path).open() as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2 or not fields[0].strip() or not re.fullmatch(r"IPR\d{6}", fields[1]):
                raise ValueError(f"Line {n}: expected protein ID and InterPro ID separated by a tab")
            rows.setdefault(fields[0], set()).add(fields[1])
    if not rows:
        raise ValueError("No protein / InterPro pairs")
    yield from rows.items()


def _encode(meta, batch):
    import torch

    if meta["model"] == "tale":
        length = meta["config"]["length"]
        lut = {aa: i for i, aa in enumerate(ALPHABET, 1)}
        tokens = torch.zeros((len(batch), length), dtype=torch.long)
        for i, (_, sequence) in enumerate(batch):
            row = [lut[aa] for aa in sequence[:length]]
            tokens[i, : len(row)] = torch.tensor(row)
        return tokens
    index = {d: i for i, d in enumerate(meta["domains"])}
    result = torch.zeros((len(batch), len(index)), dtype=torch.float32)
    for i, (key, domains) in enumerate(batch):
        indices = [index[d] for d in domains if d in index]
        if not indices:
            raise ValueError(f"No recognized InterPro IDs for {key} in the training vocabulary")
        result[i, indices] = 1
    return result


@dataclass(frozen=True)
class Prediction:
    protein: str
    aspect: str
    term: str
    score: float


def predict(name, path, *, aspect=None, top_k=10, min_score=0.0, batch_size=2, root=None, offline=False):
    """Yield highest raw term scores per protein and branch, including the branch root if ranked."""
    import torch

    if batch_size < 1 or top_k < 1 or not 0 <= min_score <= 1:
        raise ValueError("Expected positive batch size and top k, and a threshold between zero and one")
    entry(name)
    records = _records(path) if name == "tale" else _domains(path)
    batch = list(islice(records, batch_size))
    models = {
        a: _load(file, name, a) for a, file in download(name, aspect, root=root, offline=offline).items()
    }
    while batch:
        for branch, (meta, nets) in models.items():
            matrix = _scores(nets, _encode(meta, batch))
            if matrix.shape != (len(batch), len(meta["terms"])) or not torch.isfinite(matrix).all():
                raise ValueError("Invalid model output")
            for (key, _), row in zip(batch, matrix, strict=True):
                for i in torch.argsort(row, descending=True, stable=True)[:top_k].tolist():
                    if row[i] < min_score:
                        break
                    yield Prediction(key, branch, meta["terms"][i], float(row[i]))
        batch = list(islice(records, batch_size))
