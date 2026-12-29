"""Portable sparse protein-to-InterPro features, aligned by identifier and sequence."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ..datasets._unpickle import Unpickler
from ..pretrained import digest
from .store import seq_key

SOURCE_SHA256 = "ae1894200c76e111d4602e5243379b5a69a31f7ac6644d5d2edc75e6b961b6db"
NAME = "deepgozero-2021_04-interpro"
SCHEMA = "deepgolab.interpro.v1"


class DomainStore:
    """One row per source protein, including rows with no InterPro hits."""

    def __init__(self, ids, keys, terms, matrix):
        self.ids, self.keys, self.terms = map(np.asarray, (ids, keys, terms))
        for field in (self.ids, self.keys, self.terms):
            if field.ndim != 1 or field.dtype.kind != "U":
                raise ValueError("Expected flat string identifiers")
        self.index = {s: i for i, s in enumerate(self.ids)}
        if len(self.index) != len(self.ids) or "" in self.index or len(self.keys) != len(self.ids):
            raise ValueError("Invalid or duplicate protein identifiers")
        if not all(re.fullmatch("[0-9a-f]{40}", s) for s in self.keys):
            raise ValueError("Invalid sequence key")
        if len(set(self.terms)) != len(self.terms) or not all(
            re.fullmatch("IPR[0-9]{6}", t) for t in self.terms
        ):
            raise ValueError("Invalid domain vocabulary")
        if not isinstance(matrix, csr_matrix):
            raise ValueError("Expected CSR matrix")
        matrix.check_format(full_check=True)
        if (
            matrix.shape != (len(self.ids), len(self.terms))
            or not matrix.has_canonical_format
            or not np.all(matrix.data == 1)
        ):
            raise ValueError("Expected binary, aligned, canonical CSR")
        self.matrix = matrix

    def rows(self, ids, sequences):
        indices = []
        for name, sequence in zip(ids, sequences, strict=True):
            i = self.index[name]
            if seq_key(sequence) != self.keys[i]:
                raise ValueError(f"Sequence mismatch for {name}")
            indices.append(i)
        return self.matrix[np.asarray(indices, dtype=np.int64)]

    def write_hits(self, path, ids, sequences):
        """Write the two-column format used by the InterPro2GO recipe."""
        matrix = self.rows(ids, sequences)
        with Path(path).open("w") as f:
            for row, col in zip(*matrix.nonzero(), strict=True):
                f.write(f"{ids[row]}\t{self.terms[col]}\n")

    def save(self, root, *, deepgozero=False):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / ((NAME if deepgozero else "domains") + ".npz")
        np.savez_compressed(
            path,
            ids=self.ids,
            keys=self.keys,
            terms=self.terms,
            indptr=self.matrix.indptr,
            indices=self.matrix.indices,
        )
        meta = dict(
            schema=SCHEMA,
            file=path.name,
            sha256=digest(path),
            bytes=path.stat().st_size,
            proteins=len(self.ids),
            domains=len(self.terms),
            memberships=self.matrix.nnz,
            empty=int(np.sum(np.diff(self.matrix.indptr) == 0)),
            sequence_key="sha1 of stripped uppercase sequence",
        )
        if deepgozero:
            meta.update(
                source="deepgozero_swissprot/data/swissprot_exp.pkl",
                source_sha256=SOURCE_SHA256,
                release="Swiss-Prot 2021_04",
            )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta

    @classmethod
    def load(cls, path, sha256):
        if digest(Path(path)) != sha256:
            raise ValueError("InterPro feature checksum mismatch")
        with np.load(path, allow_pickle=False) as d:
            ids, keys, terms = d["ids"], d["keys"], d["terms"]
            i, p = d["indices"], d["indptr"]
            if i.dtype.kind != "i" or p.dtype.kind != "i" or p.shape != (len(ids) + 1,) or p[-1] != len(i):
                raise ValueError("Invalid CSR offsets")
            mat = csr_matrix((np.ones(len(i), dtype=np.uint8), i, p), shape=(len(ids), len(terms)))
        return cls(ids, keys, terms, mat)


def build(source):
    """Extract the source's domain membership column. No GO labels or predictions are stored."""
    if digest(source) != SOURCE_SHA256:
        raise ValueError("Expected the pinned DeepGOZero swissprot_exp.pkl")
    with source.open("rb") as f:
        df = Unpickler(f).load()
    vocabulary = sorted({t for hits in df.interpros for t in hits})
    index = {t: i for i, t in enumerate(vocabulary)}
    order = np.argsort(df.proteins.to_numpy())
    indices = []
    offsets = [0]
    for domains in df.interpros.iloc[order]:
        indices.extend(sorted({index[t] for t in domains}))
        offsets.append(len(indices))
    matrix = csr_matrix(
        (np.ones(len(indices), dtype=np.uint8), indices, offsets), shape=(len(df), len(vocabulary))
    )
    return DomainStore(
        df.proteins.iloc[order].tolist(), [seq_key(s) for s in df.sequences.iloc[order]], vocabulary, matrix
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(json.dumps(build(args.source).save(args.out, deepgozero=True), indent=2))
