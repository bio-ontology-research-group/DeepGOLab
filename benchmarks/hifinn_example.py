"""Evaluate the 83 queries in the HiFi-NN ModelData example."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from deepgolab.features.store import seq_key
from deepgolab.hifinn import EmbeddingCollection, HiFiNNProjector, knn_annotate, project_embeddings
from deepgolab.pretrained import digest

FASTA = "cluster30_seqs_missing_ec_removed.fasta"
INDEX = "reduced30_ckpt150.index"
IDS = "reduced30_ckpt150_sorted_ids.json"
LABELS = "swissprot_all_ec_nums.json"
WEIGHTS = "swissprot_reduced30_epoch_150.ckpt"
HASHES = {
    FASTA: "d6786516fdd4bce69bed172161dbe4e745ea1bbc50da83ef06e4675fe8720bd5",
    INDEX: "8d7ffba80f2c65ef6b79ef634f089f0cd4626536407fad185039ac29fc3e0d88",
    IDS: "42c2b7f5d1f661d1c4a1463babdde4f6b17f512754f28b5a3407efbe87c2bd98",
    LABELS: "be94fa6c56084258c33518895aa165e60182cef646d21a279761111a5a45122f",
    WEIGHTS: "d14f04fb4ac46b389edb13e5a815d20419f38d3f2b7606122dbae06f84859fe0",
}


class Ignored:
    """Discard Lightning configuration without importing third-party classes."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def projector(path, **kwargs):
    if digest(path) != HASHES[WEIGHTS]:
        raise ValueError("Unexpected checkpoint")
    names = [
        "omegaconf.base.ContainerMetadata",
        "omegaconf.nodes.AnyNode",
        "omegaconf.listconfig.ListConfig",
        "omegaconf.dictconfig.DictConfig",
        "typing.Any",
        "omegaconf.base.Metadata",
    ]
    passive = [(type(n.split(".")[-1], (Ignored,), {}), n) for n in names]
    with torch.serialization.safe_globals(
        passive + [int, dict, list, (lambda *args: {}, "collections.defaultdict")]
    ):
        state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
    model = HiFiNNProjector(**kwargs)
    torch.testing.assert_close(
        state.pop("per_residue_attention.self_attn.rot_emb.inv_freq"),
        model.per_residue_attention.self_attn.rot_emb.inv_freq,
    )
    model.load_state_dict(state)
    return model.eval()


def queries(path, fasta):
    seqs = {}
    for entry in fasta.read_text().split(">")[1:]:
        head, *body = entry.splitlines()
        seqs[head.split()[0]] = "".join(body)
    with np.load(path, allow_pickle=False) as f:
        ids = tuple(f["ids"].tolist())
        x = f["residue_embeddings"]
        if len(ids) != len(seqs) or set(ids) != seqs.keys():
            raise ValueError("Query IDs")
        if not np.array_equal(f["keys"], [seq_key(seqs[i]) for i in ids]):
            raise ValueError("Sequence mismatch")
        sizes = [len(seqs[i]) for i in ids]
        if (
            not np.array_equal(f["lengths"], sizes)
            or x.shape != (sum(sizes), 1280)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Residue layout")
        if str(f["model"]) != "facebook/esm2_t33_650M_UR50D" or int(f["layer"]) != 32:
            raise ValueError("Wrong ESM layer")
    residues = tuple(np.split(x.astype("float32"), np.cumsum(sizes)[:-1]))
    return EmbeddingCollection(ids=ids, kind="residue", dim=1280, residues=residues)


def evaluate(root, features, recipe=None):
    for name, h in HASHES.items():
        if digest(root / name) != h:
            raise ValueError(name)
    q = queries(features, root / FASTA)
    ids = json.loads((root / IDS).read_text())
    if set(q.ids).intersection(ids) or len(set(ids)) != len(ids):
        raise ValueError("Overlapping protein IDs")
    y = json.loads((root / LABELS).read_text())
    # The pinned FAISS IndexFlatIP payload is a contiguous little-endian float array.
    with (root / INDEX).open("rb") as f:
        if (
            struct.unpack("<4sIQ", f.read(16)) != (b"IxFI", 512, len(ids))
            or (root / INDEX).stat().st_size != 45 + len(ids) * 512 * 4
        ):
            raise ValueError("Unsupported index")
    bank = np.memmap(root / INDEX, mode="r", dtype="<f4", offset=45, shape=(len(ids), 512))
    from deepgolab.paper_profiles import parameters

    cfg = parameters("hifinn", recipe)
    net = projector(
        root / WEIGHTS,
        **{
            k: cfg[k]
            for k in (
                "embed_dim",
                "attention_heads",
                "ffn_embed_dim",
                "hidden_dim",
                "output_dim",
                "per_residue",
                "normalize",
            )
        },
    )
    vec = project_embeddings(net, q, batch_size=cfg["eval_batch_size"])
    options = {
        k: cfg[k]
        for k in ("k", "metric", "temperature", "distance_cutoff", "confidence_threshold", "exclude_self")
    }
    result = knn_annotate(vec, q.ids, bank, ids, [y[p] for p in ids], **options)
    correct = called = total = exact = covered = 0
    for i, p in enumerate(q.ids):
        true = set(y[p])
        pred = {result.terms[j] for j in result.binary_calls[i].indices}
        correct += len(true & pred)
        called += len(pred)
        total += len(true)
        exact += int(true == pred)
        covered += bool(pred)
    return dict(
        split="ModelData example",
        references=len(ids),
        queries=len(q.ids),
        covered=covered,
        exact_sets=exact,
        correct=correct,
        calls=called,
        labels=total,
        micro_f1=2 * correct / (total + called),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("--recipe", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(args.root, args.features, args.recipe), indent=2))
