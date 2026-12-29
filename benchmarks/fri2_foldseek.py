"""Extract verified v4 coordinates from the local Foldseek AFDB. Do not substitute them for AF3."""

import argparse
import json
import struct
from pathlib import Path


def fasta(path):
    seqs = {}
    for record in path.read_text().split(">")[1:]:
        name, *lines = record.splitlines()
        pid = name.split()[0]
        if pid in seqs:
            raise ValueError("duplicate ID " + pid)
        seqs[pid] = "".join(lines)
    return seqs


def offsets(path, wanted):
    found = {}
    with path.open("rb") as f:
        for line in f:
            key = line.partition(b"\t")[0]
            if key in wanted:
                _, start, n = line.split()
                found[key] = (int(start), int(n))
    return found


def extract(db, path, dest):
    seqs = fasta(path)
    wanted = {key[:-2].encode(): key for key in seqs if key.endswith("-model_v4_A")}
    keys = {}
    with Path(str(db) + ".lookup").open("rb") as f:
        for line in f:
            idx, name, _ = line.split(b"\t")
            if name in wanted:
                keys[idx] = wanted[name]
    print("matched lookup", len(keys), len(seqs), flush=True)
    aa = offsets(Path(str(db) + ".index"), keys)
    ca = offsets(Path(str(db) + "_ca.index"), keys)
    print("matched indices", len(aa), len(ca), flush=True)
    missing = set(seqs)
    with db.open("rb") as sf, Path(str(db) + "_ca").open("rb") as cf, dest.open("wb") as out:
        for idx, pid in keys.items():
            if idx not in aa or idx not in ca:
                continue
            start, n = aa[idx]
            sf.seek(start)
            seq = sf.read(n).rstrip(b"\n\x00").decode()
            if seq != seqs[pid]:
                continue
            start, n = ca[idx]
            cf.seek(start)
            raw = cf.read(n)
            if len(raw) != n or n not in (6 * len(seq) + 8, 12 * len(seq) + 1):
                raise ValueError((pid, len(seq), n))
            out.write(struct.pack("<II", len(pid), n) + pid.encode() + raw)
            missing.remove(pid)
    dest.with_suffix(".missing.json").write_text(json.dumps(sorted(missing)))
    print("sequence verified", len(seqs) - len(missing), "missing", len(missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("db", "fasta", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    extract(args.db, args.fasta, args.output)
