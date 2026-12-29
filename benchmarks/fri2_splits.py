"""Materialize just the training/validation union, keeping the deposited chain IDs."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from fri2_foldseek import fasta


def select(archive, full, dest):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "1243da0dbbc708d5cf064eda1764c35d":
            raise ValueError("Unexpected release")
    seqs = fasta(full)
    with zipfile.ZipFile(archive) as z:
        splits = {
            name: {line.split("\t")[0] for line in z.read(name).decode().splitlines() if line.strip()}
            for name in z.namelist()
            if name.endswith(("mmseqs_output/train.tsv", "mmseqs_output/eval.tsv"))
        }
    ids = set.union(*splits.values())
    if len(splits) != 6 or len(ids) != 132667 or not ids <= seqs.keys():
        raise ValueError("Unexpected partitions")
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / full.name).open("w") as out:
        for pid in sorted(ids):
            out.write(f">{pid}\n{seqs[pid]}\n")
    print(
        json.dumps(
            {
                "original": len(seqs),
                "required": len(ids),
                "longer_than_1020": sum(len(seqs[k]) > 1020 for k in ids),
                "splits": {k: len(v) for k, v in splits.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "full", "dest"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    select(a.archive, a.full, a.dest)
