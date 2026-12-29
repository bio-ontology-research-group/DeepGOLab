"""Write resumable FP32 ESM-2 feature shards compatible with the deepFRI2 trainer."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
from fri2_foldseek import fasta
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODEL = "facebook/esm2_t33_650M_UR50D"


def store(path, batches):
    tmp = path.with_suffix(".partial")
    with h5py.File(tmp, "w") as f:
        for members, hidden in batches:
            for (pid, seq), arr in zip(members, hidden):
                values = arr[: len(seq) + 2]
                if values.shape != (len(seq) + 2, 1280) or not np.isfinite(values).all():
                    raise ValueError(pid)
                f.create_dataset(pid, data=values)
        f.attrs["model"] = MODEL
    tmp.replace(path)


@torch.inference_mode()
def embed(root, source, tokenizer, model, part, parts):
    dataset = source.name.removesuffix("_ca.fasta")
    inputs = sorted(fasta(source).items(), key=lambda x: (len(x[1]), x[0]))
    output = root / "embeddings" / dataset
    output.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    pending = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for start in range(256 * part, len(inputs), 256 * parts):
            path = output / f"batch_{start // 256:04d}.h5"
            if path.is_file():
                continue
            shard = inputs[start : start + 256]
            batches = []
            width = len(shard[-1][1]) + 2
            size = min(64, max(1, 22000000 // (width**2)))
            for pos in range(0, len(shard), size):
                members = shard[pos : pos + size]
                tokens = tokenizer([seq for _, seq in members], padding=True, return_tensors="pt")
                if tokens.attention_mask.sum(1).tolist() != [len(seq) + 2 for _, seq in members]:
                    raise ValueError("unexpected residue tokenization")
                hidden = model.esm(**tokens.to("cuda")).last_hidden_state
                batches.append((members, hidden.cpu().numpy()))
            if pending:
                pending.result()
            pending = pool.submit(store, path, batches)
            print(dataset, start, len(shard), width, round(time.monotonic() - t, 1), flush=True)
        if pending:
            pending.result()


def index(root, source):
    name = source.name.removesuffix("_ca.fasta")
    out = root / "datasets" / name
    out.mkdir(exist_ok=True, parents=True)
    seqs = fasta(source)
    mapping = {}
    for path in sorted((root / "embeddings" / name).glob("batch_*.h5")):
        with h5py.File(path) as f:
            for pid in f:
                if pid in mapping or f[pid].shape != (len(seqs[pid]) + 2, 1280):
                    raise ValueError(pid)
                mapping[pid] = str(path.relative_to(root))
    if set(mapping) != set(seqs):
        raise ValueError((name, len(mapping), len(seqs)))
    (out / "dataset.json").write_text(
        json.dumps({"config": {"data_path": str(root.resolve())}, "embedding_size": 1280, "model": MODEL})
    )
    (out / "embeddings.idx").write_text(json.dumps(mapping))
    print(name, len(mapping), "embeddings indexed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--model", default=MODEL, help="Local copy of the pinned ESM-2 model")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if args.index:
        for file in args.files:
            index(args.root, file)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForMaskedLM.from_pretrained(args.model, local_files_only=True).float().eval().cuda()
        for file in args.files:
            embed(args.root, file, tokenizer, model, args.part, args.parts)
