"""Regenerate the shared PFresGO residue vectors from a pinned local ProtT5 snapshot."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import T5EncoderModel, T5Tokenizer

REVISION = "94a6abc029ae13029317b140b7424e012bf8dfbf"


@torch.inference_mode()
def extract(inputs, snapshot, output):
    if snapshot.name != REVISION or not torch.cuda.is_available():
        raise ValueError("Use the pinned ProtT5 snapshot and a GPU allocation")
    data = np.load(inputs)
    seqs = sorted(zip(data["ids"].tolist(), data["sequences"].tolist(), strict=True), key=lambda x: len(x[1]))
    model = T5EncoderModel.from_pretrained(snapshot, local_files_only=True).float().cuda().eval()
    tokenizer = T5Tokenizer.from_pretrained(snapshot, do_lower_case=False, local_files_only=True)
    part = output.with_suffix(".partial")
    with h5py.File(part, "w") as f:
        f.attrs["revision"] = REVISION
        start = 0
        while start < len(seqs):
            width = len(seqs[min(start + 31, len(seqs) - 1)][1]) + 1
            size = min(32, max(1, 8000000 // (width * width)))
            batch = seqs[start : start + size]
            strings = [" ".join(s.translate(str.maketrans("UZO", "XXX"))) for _, s in batch]
            tokens = tokenizer(strings, padding=True, return_tensors="pt")
            if tokens.attention_mask.sum(1).tolist() != [len(s) + 1 for _, s in batch]:
                raise ValueError("Unexpected residue tokenization")
            vectors = model(**tokens.to("cuda")).last_hidden_state.cpu().numpy()
            for i, (key, s) in enumerate(batch):
                values = vectors[i, : len(s)]
                if values.shape != (len(s), 1024) or not np.isfinite(values).all():
                    raise ValueError(key)
                f.create_dataset(key + " nrPDB", data=values)
            print(start, len(batch), flush=True)
            start += len(batch)
    part.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "snapshot", "output"):
        p.add_argument(arg, type=Path)
    extract(**vars(p.parse_args()))
