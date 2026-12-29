"""PFresGO 95% test protocol with the released Keras weights."""

from __future__ import annotations

import csv
import hashlib
import json

import numpy as np

BASE = "nrPDB-GO_2019.06.18_"
CHECKSUMS = {
    BASE + "annot.tsv": "0102ee3119eca752f0c5fa397e694e1c881865c0f2b8413b3e7bcc152bf1af75",
    BASE + "sequences.fasta": "35b1e38a98a21d39725eecd7d0fbbec4ac9cd7c20ddd41c689958d58a26cc719",
    BASE + "test.csv": "0040f604ddb7e6cb4b05436e1956d5fe91a1a68067a5dfc13a8932eb4bdf6e49",
    "label-embedding-128.npy": "b21b6b7be823caa940016f49515a9d7ca23c3810a35d632a2457ca295ce60dfd",
    "go-basic.obo": "fdd73677e8c9e9b4be2d179dc07727c492b2d07aa2a34ad73ea09747130b20c9",
    "MF_PFresGO_best_train_model.h5": "691584e0275e76bddd3c4e0532bc81ec9371620e5e631cad0e989af5cac53923",
    "CC_PFresGO_best_train_model.h5": "81e8a05a2c33993ad54de3c5c1fc7acfc3a6a1d9534f1498e80ed4219e71e59c",
    "BP_PFresGO_best_train_model.h5": "3fe1137ce98559da3f8c11826d43e17bf0b53d4989af2bbcbb41600023cd1586",
}
ALPHABET = "-DGULNTKHYWCPVSOIEFXQABZRM"
ASPECTS = ("mf", "bp", "cc")


def checked(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CHECKSUMS[path.name]:
            raise ValueError(f"Unexpected PFresGO file {path.name}")
    return path


def test_ids(folder):
    with checked(folder / (BASE + "test.csv")).open() as f:
        ids = [r["PDB-chain"] for r in csv.DictReader(f) if r["<95%"] == "1"]
    if len(ids) != 3416 or len(set(ids)) != len(ids):
        raise ValueError("Unexpected PFresGO test set")
    return ids


def annotations(folder, aspect, ids=None):
    i = ASPECTS.index(aspect)
    with checked(folder / (BASE + "annot.tsv")).open() as f:
        rows = csv.reader(f, delimiter="\t")
        header = [next(rows) for _ in range(13)]
        terms = header[4 * i + 1]
        if ids is None:
            return terms
        wanted = set(ids)
        truth = {r[0]: set(r[i + 1].split(",")) - {""} for r in rows if r[0] in wanted}
    if set(truth) != wanted or not set.union(*truth.values()) <= set(terms):
        raise ValueError("Missing labels or inconsistent vocabulary")
    return terms, truth


def prepare(root, out, aspect):
    folder = root / "Datasets"
    ids = test_ids(folder)
    seq = {}
    with checked(folder / (BASE + "sequences.fasta")).open() as f:
        for line in f:
            if line.startswith(">"):
                key = line[1:].split()[0]
                seq[key] = ""
            else:
                seq[key] += line.strip().upper()
    sequences = [seq[k] for k in ids]
    if any(not s or "-" in s or set(s) - set(ALPHABET) for s in sequences):
        raise ValueError("Unexpected residue")
    terms = annotations(folder, aspect)
    path = checked(folder / "label-embedding-128.npy")
    vectors = np.load(path, allow_pickle=True).item()
    labels = np.asarray([vectors[t] for t in terms], dtype=np.float32)
    if labels.shape != (len(terms), 128) or not np.isfinite(labels).all():
        raise ValueError("Unexpected label embeddings")
    np.savez(out / "inputs.npz", ids=ids, sequences=sequences, terms=terms, vectors=labels)


def load_model(root, aspect, vectors):
    import h5py

    from .nn.pfresgo import FunctionDecoder

    with h5py.File(checked(root / (aspect.upper() + "_PFresGO_best_train_model.h5"))) as f:
        layers = json.loads(f.attrs["model_config"])["config"]["layers"]
        cfg = next(layer["config"] for layer in layers if layer["class_name"] == "Decoder")
        model = FunctionDecoder(vectors, cfg["num_layers"])
        model.load_keras(f["model_weights"])
    return model.eval()


def predict(root, out, aspect, batch):
    import h5py
    import torch

    data = dict(np.load(out / "inputs.npz"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(root, aspect, data["vectors"]).to(device)
    ids = data["ids"].tolist()
    sequences = data["sequences"].tolist()
    pred = np.empty((len(ids), len(data["terms"])), dtype="f")
    order = sorted(range(len(ids)), key=lambda i: len(sequences[i]))
    with h5py.File(root / "per_residue_embeddings.h5") as f, torch.inference_mode():
        source = f.attrs.get("revision", "provided")
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            shape = (len(rows), len(sequences[rows[-1]]))
            x = np.zeros((*shape, 1024), dtype="f")
            aa = np.zeros((*shape, 26), dtype="f")
            mask = np.ones(shape, bool)
            for i, row in enumerate(rows):
                seq = sequences[row]
                vals = f[ids[row] + " nrPDB"][:]
                if vals.shape != (len(seq), 1024) or not np.isfinite(vals).all():
                    raise ValueError(ids[row])
                x[i, : len(seq)] = vals
                aa[i, np.arange(len(seq)), [ALPHABET.index(c) for c in seq]] = 1
                mask[i, : len(seq)] = False
            tensors = [torch.as_tensor(v, device=device) for v in (aa, x, mask)]
            pred[rows] = model(*tensors).sigmoid().cpu().numpy()
            if start % (batch * 20) == 0:
                print(aspect, start, len(ids), flush=True)
    if not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    np.savez(out / "predictions.npz", ids=ids, terms=data["terms"], scores=pred, source=source)


def score(root, out, aspect, target):
    from .datasets._convert import sets_to_matrix
    from .metrics import pfresgo_fmax
    from .ontology import Ontology
    from .types import ProteinTermMatrix, TermSpace

    folder = root / "Datasets"
    ids = test_ids(folder)
    terms, truth = annotations(folder, aspect, ids)
    data = dict(np.load(out / "predictions.npz"))
    if data["ids"].tolist() != ids or data["terms"].tolist() != terms:
        raise ValueError("PFresGO protein or term order mismatch")
    # The reference uses all directed edges in go-basic, including regulation.
    relations = ("is_a", "part_of", "regulates", "positively_regulates", "negatively_regulates")
    ontology = Ontology.load(checked(folder / "go-basic.obo"), relations=relations)
    space = TermSpace(ontology.release_id, terms)
    pred = ProteinTermMatrix(ids, space, data["scores"])
    labels = ProteinTermMatrix(ids, space, sets_to_matrix(ids, truth, terms), kind="labels")
    value = pfresgo_fmax(pred, labels, ontology)["all"]
    return dict(
        source="released",
        residue_source=str(data["source"]),
        aspect=aspect,
        proteins=len(ids),
        terms=len(terms),
        fmax=value,
        published=target,
        within_tolerance=abs(value - target) <= 0.005,
    )
