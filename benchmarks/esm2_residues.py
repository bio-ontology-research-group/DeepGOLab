"""Build a sequence-keyed, label-free ESM-2 residue bundle."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

MODEL = "facebook/esm2_t33_650M_UR50D"
REVISION = "08e4846e537177426273712802403f7ba8261b6c"


def encode(fasta, out, device, layer):
    from transformers import AutoTokenizer, EsmModel

    seqs = {}
    for entry in fasta.read_text().split(">")[1:]:
        head, *body = entry.splitlines()
        name = head.split()[0]
        seq = "".join(body).strip().upper()
        if name in seqs or not 1 <= len(seq) <= 1022:
            raise ValueError(f"Invalid sequence length or duplicate ID: {name}")
        seqs[name] = seq
    if not seqs:
        raise ValueError("No sequences")
    ids = sorted(seqs, key=lambda k: (len(seqs[k]), k))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = (
        EsmModel.from_pretrained(MODEL, revision=REVISION, add_pooling_layer=False, use_safetensors=True)
        .eval()
        .to(device)
    )
    arrays = []
    with torch.inference_mode():
        for start in range(0, len(ids), 12):
            batch = [seqs[k] for k in ids[start : start + 12]]
            encoded = tokenizer(batch, return_tensors="pt", padding=True).to(device)
            if encoded.attention_mask.sum(1).tolist() != [len(s) + 2 for s in batch]:
                raise ValueError("ESM tokenizer length mismatch")
            x = model(**encoded, output_hidden_states=True).hidden_states[layer]
            arrays.extend(x[i, 1 : len(s) + 1].cpu().numpy().astype("float16") for i, s in enumerate(batch))
    x = np.concatenate(arrays)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite residue features")
    keys = [hashlib.sha1(seqs[k].encode()).hexdigest() for k in ids]
    np.savez(
        out,
        ids=ids,
        lengths=[len(seqs[k]) for k in ids],
        keys=keys,
        residue_embeddings=x,
        model=MODEL,
        revision=REVISION,
        layer=layer,
    )
    print(len(ids), x.shape, device, torch.__version__)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fasta", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--layer", type=int, choices=(31, 32, 33), default=32)
    args = p.parse_args()
    encode(args.fasta, args.output, args.device, args.layer)
