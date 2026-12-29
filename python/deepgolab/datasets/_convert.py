"""Helpers shared by the dataset builders: OBO namespaces, frames -> lists, sparse label matrices."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from deepgolab._release import file_sha256
from deepgolab.datasets._unpickle import restricted_load
from deepgolab.datasets.base import NAMESPACE_TO_ASPECT
from deepgolab.hits import HitTable


class OboInfo:
    """Just enough of an OBO file for dataset building: namespace, alt ids and obsolescence per term.
    (The full graph lives in `deepgolab.ontology.Ontology`, which belongs to another package.)"""

    def __init__(self, path: str | Path):
        self.aspect: dict[str, str] = {}
        self.alt: dict[str, str] = {}
        self.obsolete: set[str] = set()
        cur = None
        in_term = False
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("["):
                    in_term = line == "[Term]"
                    cur = None
                elif not in_term:
                    continue
                elif line.startswith("id:") and cur is None:
                    cur = line[3:].strip()
                elif cur and line.startswith("namespace:"):
                    self.aspect[cur] = NAMESPACE_TO_ASPECT[line.split(":", 1)[1].strip()]
                elif cur and line.startswith("alt_id:"):
                    self.alt[line.split(":", 1)[1].strip()] = cur
                elif cur and line.startswith("is_obsolete:") and line.endswith("true"):
                    self.obsolete.add(cur)

    def resolve(self, term: str) -> str | None:
        """Primary id of a non-obsolete term; None for obsolete or unknown ids."""
        t = self.alt.get(term, term)
        return t if t in self.aspect and t not in self.obsolete else None


def resolve_set(obo: OboInfo, terms: Iterable[str], aspect: str | None, stats: dict[str, int]) -> set[str]:
    """Primary ids (alt ids resolved) of `terms` in `aspect` (any aspect if None); obsolete and unknown ids are
    dropped. `stats` counts alt_resolved / obsolete / unknown."""
    out = set()
    for t in terms:
        if t in obo.alt:
            stats["alt_resolved"] += 1
        r = obo.resolve(t)
        if r is None:
            stats["obsolete" if t in obo.aspect else "unknown"] += 1
        elif aspect is None or obo.aspect[r] == aspect:
            out.add(r)
    return out


def frame_columns(path: str | Path, extra: dict | None = None, columns: Sequence[str] | None = None) -> dict[str, list]:
    """Load a pandas pickle with the restricted unpickler and return {column: python list}.
    `columns` restricts the conversion to those columns (absent ones are skipped), which keeps big
    embedding columns out of the lists. No pandas object leaves this function."""
    df = restricted_load(path, extra)
    return {c: df[c].tolist() for c in df.columns if columns is None or c in columns}


def sets_to_matrix(rows: Sequence[str], annots: Mapping[str, Iterable[str]], terms: Sequence[str]) -> sp.csr_matrix:
    ti = {t: i for i, t in enumerate(terms)}
    r, c = [], []
    for i, p in enumerate(rows):
        for t in annots.get(p, ()):
            j = ti.get(t)
            if j is not None:
                r.append(i)
                c.append(j)
    return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(rows), len(terms)))


def read_hits(path: str | Path, tool_meta: dict[str, Any], columns: Sequence[str] = ("query", "target", "bitscore")) -> HitTable:
    """DIAMOND tabular files shipped by the DeepGO papers (no header): `query target bitscore [pident]`.
    Columns that are absent in the file (CAFA3: pident) are filled with nulls."""
    dt = {"query": pl.Utf8, "target": pl.Utf8, "bitscore": pl.Float32, "pident": pl.Float32}
    t = pl.read_csv(path, separator="\t", has_header=False, new_columns=list(columns),
                    schema_overrides={c: dt[c] for c in columns})
    if "pident" not in columns:
        t = t.with_columns(pl.lit(None, dtype=pl.Float32).alias("pident"))
    meta = dict(tool_meta, file=Path(path).name, sha256=file_sha256(path), columns_in_file=list(columns))
    if "pident" not in columns:
        meta["note"] = "pident is not in the published file (null)"
    return HitTable(t, meta)


def source_meta(snapshot, resource: str, files: Iterable[Path]) -> dict[str, Any]:
    r = snapshot.resource(resource)
    base = snapshot.path(resource)
    return {
        "snapshot": snapshot.name,
        "resource": {"name": r.name, "url": r.url, "sha256": r.sha256, "size": r.size,
                     "as_of": str(r.as_of), "release": r.release},
        "files": {str(Path(f).relative_to(base)): file_sha256(f) for f in sorted(set(map(Path, files)))},
    }
