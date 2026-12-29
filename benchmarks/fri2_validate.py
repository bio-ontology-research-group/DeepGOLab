"""Check deposited train IDs against both indices and use the original deepFRI2 loader."""

import argparse
import hashlib
import zipfile
from pathlib import Path

import torch
from fri2_foldseek import fasta


def validate(root, training):
    from dataloader import DeepFRIDataset
    files = (
        list((root / "needed").glob("*.fasta"))
        if training
        else [path for path in (root / "fasta").glob("*.fasta") if "_over_" not in path.name]
    )
    if len(files) != (1 if training else 2):
        raise ValueError("Unexpected FASTA count")
    for file in files:
        name = file.name.removesuffix("_ca.fasta")
        store = root / "fridata/datasets" / name
        seqs = fasta(file)
        data = DeepFRIDataset(store, dict.fromkeys(seqs, torch.zeros(1)), use_distograms=training)
        if set(data.protein_ids) != seqs.keys():
            raise ValueError("Missing training or test IDs")
        sample = sorted(range(len(seqs)), key=lambda i: len(seqs[data.protein_ids[i]]))
        for i in [sample[0], sample[len(sample) // 2], sample[-1]]:
            key, x, distances, _, mask = data[i]
            if not x.isfinite().all() or x.shape != (1020, 1280) or mask.sum() != min(1020, len(seqs[key])):
                raise ValueError(key)
            if training and (
                not distances.isfinite().all()
                or not torch.equal(distances, distances.T)
                or not torch.equal(distances.diag(), mask)
            ):
                raise ValueError(key)
            print(name, key, x.shape, distances.shape, int(mask.sum()), flush=True)
        print("Validated", name, len(data))


def unpack(root):
    archive = root / "data.zip"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "1243da0dbbc708d5cf064eda1764c35d":
            raise ValueError("Unexpected data release")
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("data/source_data/training/") and ".." not in Path(name).parts:
                z.extract(name, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    if not args.training:
        unpack(args.root)
    validate(args.root, args.training)
