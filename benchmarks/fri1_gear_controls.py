"""Check identity thresholds and the exact sequence and CA parsing used in DeepFRI."""

import argparse
import csv
import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
from Bio import SeqIO
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.SeqUtils import seq1

TARGETS = {
    "mf": [0.374, 0.383, 0.409, 0.446, 0.465],
    "bp": [0.361, 0.362, 0.371, 0.391, 0.399],
    "cc": [0.440, 0.441, 0.444, 0.451, 0.460],
}


def parse(raw):
    # Same Biopython calls as load_predicted_PDB, avoiding the quadratic distance loop.
    residues = list(PDBParser(QUIET=True).get_structure("test", io.StringIO(raw)).get_residues())
    coords = np.array([r["CA"].get_coord() for r in residues])
    seq = str(next(SeqIO.parse(io.StringIO(raw), "pdb-atom")).seq)
    if len(seq) != len(coords) or not set(seq) <= set("-DGULNTKHYWCPVSOIEFXQABZRM"):
        return "length_or_alphabet"
    atoms = {}
    for line in raw.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            k = line[21:27]
            if k not in atoms or float(line[54:60]) > float(atoms[k][54:60]):
                atoms[k] = line
    aa = seq1("".join(s[17:20] for s in atoms.values()))
    xyz = np.array([[float(s[i : i + 8]) for i in (30, 38, 46)] for s in atoms.values()], np.float32)
    return "identical" if aa == seq and np.array_equal(xyz, coords) else "different"


def check(archive, dest):
    with zipfile.ZipFile(archive) as z:
        flags = list(csv.reader(io.StringIO(z.read("GeneOntology/nrPDB-GO_test.csv").decode())))
        cutoffs = {r[0]: r[1:] for r in flags[1:]}
        result = {}
        with zipfile.ZipFile(io.BytesIO(z.read("GeneOntology/test.zip"))) as s:
            for k in sorted(s.namelist()):
                pid = Path(k).name.split("_")[0]
                if not k.endswith(".pdb") or pid not in cutoffs:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        result[pid] = parse(s.read(k).decode())
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    StopIteration,
                    PDBConstructionException,
                    TypeError,
                    RuntimeError,
                ) as e:
                    result[pid] = type(e).__name__
                if len(result) % 500 == 0:
                    print(len(result), flush=True)
    dest.write_text(json.dumps(dict(flags=flags[0][1:], ids=cutoffs, parsed=result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    check(args.archive, args.dest)
