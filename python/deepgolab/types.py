"""Shared data types. This file is the contract between all parts of the library.

Everything that carries GO/EC terms also carries the ontology release it belongs to, and objects
with different releases refuse to be combined (see docs/DESIGN.md, "Ontology releases").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp


class OntologyMismatch(ValueError):
    """Raised when two objects built on different ontology releases are combined."""


def _as_str_array(x: Iterable[str]) -> np.ndarray:
    a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=object)
    if a.ndim != 1:
        raise ValueError("expected a 1-d sequence of strings")
    return a


@dataclass(frozen=True, eq=False)
class TermSpace:
    """An ordered list of term identifiers of ONE ontology release.

    `ontology` is the release id given by `Ontology.release_id`, e.g. ``go:2016-06-01:3f2a9c1b``.
    """

    ontology: str
    terms: np.ndarray  # object array of str

    def __post_init__(self):
        object.__setattr__(self, "terms", _as_str_array(self.terms))
        if len(set(self.terms.tolist())) != len(self.terms):
            raise ValueError("duplicate terms in TermSpace")

    def __len__(self) -> int:
        return len(self.terms)

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, TermSpace)
            and self.ontology == other.ontology
            and len(self) == len(other)
            and bool(np.all(self.terms == other.terms))
        )

    def __hash__(self):
        return hash((self.ontology, len(self.terms)))

    def index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.terms.tolist())}

    def check_same_release(self, other: "TermSpace") -> None:
        if self.ontology != other.ontology:
            raise OntologyMismatch(
                f"ontology releases differ: {self.ontology!r} vs {other.ontology!r}; "
                "use deepgolab.ontology.rebase explicitly"
            )


@dataclass(eq=False)
class ProteinTermMatrix:
    """Sparse protein x term matrix: labels (0/1) or scores in [0, 1].

    Rows follow `proteins`, columns follow `terms`. Stored values are float32 CSR; an absent entry
    means 0 (not annotated / score 0). `kind` is "labels" or "scores". `meta` is free provenance.
    """

    proteins: np.ndarray
    terms: TermSpace
    matrix: sp.csr_matrix
    kind: str = "scores"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.proteins = _as_str_array(self.proteins)
        if self.kind not in ("labels", "scores"):
            raise ValueError("kind must be 'labels' or 'scores'")
        m = sp.csr_matrix(self.matrix, dtype=np.float32)
        m.sum_duplicates()
        m.eliminate_zeros()
        m.sort_indices()
        if m.shape != (len(self.proteins), len(self.terms)):
            raise ValueError(f"matrix shape {m.shape} != ({len(self.proteins)}, {len(self.terms)})")
        if len(set(self.proteins.tolist())) != len(self.proteins):
            raise ValueError("duplicate protein ids")
        self.matrix = m

    # ---- construction -------------------------------------------------------------------------
    @classmethod
    def from_triples(
        cls,
        proteins: Sequence[str],
        terms: TermSpace,
        rows: Iterable[tuple[str, str, float]],
        kind: str = "scores",
        duplicate: str = "max",
        ignore_unknown_terms: bool = False,
        meta: Mapping[str, Any] | None = None,
    ) -> "ProteinTermMatrix":
        """Build from (protein, term, value) rows. Duplicates are merged with max (default) or sum."""
        proteins = _as_str_array(proteins)
        pi = {p: i for i, p in enumerate(proteins.tolist())}
        ti = terms.index()
        r, c, v = [], [], []
        for p, t, x in rows:
            if t not in ti:
                if ignore_unknown_terms:
                    continue
                raise KeyError(f"term {t!r} not in TermSpace {terms.ontology}")
            r.append(pi[p])
            c.append(ti[t])
            v.append(x)
        shape = (len(proteins), len(terms))
        coo = sp.coo_matrix((np.asarray(v, dtype=np.float32), (r, c)), shape=shape)
        if duplicate == "sum":
            m = coo.tocsr()
        elif duplicate == "max":
            # max over duplicates: sort so the largest value of each cell is first, keep the first
            order = np.lexsort((-coo.data, coo.col, coo.row))
            rr, cc, dd = coo.row[order], coo.col[order], coo.data[order]
            keep = np.ones(len(rr), dtype=bool)
            keep[1:] = (rr[1:] != rr[:-1]) | (cc[1:] != cc[:-1])
            m = sp.csr_matrix((dd[keep], (rr[keep], cc[keep])), shape=shape)
        else:
            raise ValueError("duplicate must be 'max' or 'sum'")
        return cls(proteins, terms, m, kind=kind, meta=dict(meta or {}))

    # ---- views --------------------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    def triples(self) -> Iterable[tuple[str, str, float]]:
        coo = self.matrix.tocoo()
        p, t = self.proteins, self.terms.terms
        for i, j, x in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()):
            yield p[i], t[j], x

    def select_proteins(self, proteins: Sequence[str], missing: str = "error") -> "ProteinTermMatrix":
        """Rows in the given order. missing='error' or 'empty' (all-zero rows for unknown ids)."""
        proteins = _as_str_array(proteins)
        pi = {p: i for i, p in enumerate(self.proteins.tolist())}
        idx = np.array([pi.get(p, -1) for p in proteins.tolist()], dtype=np.int64)
        if (idx < 0).any():
            if missing == "error":
                raise KeyError(f"{int((idx < 0).sum())} proteins not present, e.g. {proteins[idx < 0][:3]}")
            ext = sp.vstack([self.matrix, sp.csr_matrix((1, self.matrix.shape[1]), dtype=np.float32)]).tocsr()
            idx = np.where(idx < 0, self.matrix.shape[0], idx)
            m = ext[idx]
        else:
            m = self.matrix[idx]
        return ProteinTermMatrix(proteins, self.terms, m, self.kind, dict(self.meta))

    def select_terms(self, terms: TermSpace | Sequence[str], missing: str = "error") -> "ProteinTermMatrix":
        """Columns in the given order. A TermSpace must be of the same ontology release."""
        if isinstance(terms, TermSpace):
            self.terms.check_same_release(terms)
            new = terms
        else:
            new = TermSpace(self.terms.ontology, _as_str_array(terms))
        ti = self.terms.index()
        idx = np.array([ti.get(t, -1) for t in new.terms.tolist()], dtype=np.int64)
        csc = self.matrix.tocsc()
        if (idx < 0).any():
            if missing == "error":
                raise KeyError(f"{int((idx < 0).sum())} terms not present, e.g. {new.terms[idx < 0][:3]}")
            ext = sp.hstack([csc, sp.csc_matrix((csc.shape[0], 1), dtype=np.float32)]).tocsc()
            idx = np.where(idx < 0, csc.shape[1], idx)
            m = ext[:, idx]
        else:
            m = csc[:, idx]
        return ProteinTermMatrix(self.proteins, new, m.tocsr(), self.kind, dict(self.meta))

    # ---- persistence --------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Write `<path>.npz` (matrix + ids) with the metadata embedded as JSON."""
        path = Path(path)
        m = self.matrix
        np.savez_compressed(
            path.with_suffix(".npz"),
            data=m.data,
            indices=m.indices,
            indptr=m.indptr,
            shape=np.asarray(m.shape),
            proteins=np.asarray(self.proteins.tolist(), dtype=str),
            terms=np.asarray(self.terms.terms.tolist(), dtype=str),
            header=np.asarray(
                json.dumps({"ontology": self.terms.ontology, "kind": self.kind, "meta": self.meta}, default=str)
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ProteinTermMatrix":
        z = np.load(Path(path).with_suffix(".npz"), allow_pickle=False)
        h = json.loads(str(z["header"]))
        m = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return cls(z["proteins"].astype(object), TermSpace(h["ontology"], z["terms"].astype(object)), m, h["kind"], h["meta"])


@dataclass
class Split:
    """Assignment of proteins to folds, plus how it was made.

    `fold` values are "train", "valid", "test" (or "fold0".."foldK" for cross-validation, or
    "dropped" for proteins removed to prevent leakage). `meta` records method, parameters, tool
    versions and the snapshot; `leak_report` is filled by `deepgolab.splits.leak_report`.
    """

    proteins: np.ndarray
    fold: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    leak_report: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.proteins = _as_str_array(self.proteins)
        self.fold = _as_str_array(self.fold)
        if len(self.proteins) != len(self.fold):
            raise ValueError("proteins and fold differ in length")
        if len(set(self.proteins.tolist())) != len(self.proteins):
            raise ValueError("a protein occurs twice in a split")

    def ids(self, fold: str) -> np.ndarray:
        return self.proteins[self.fold == fold]

    def counts(self) -> dict[str, int]:
        u, c = np.unique(self.fold.astype(str), return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))

    def save(self, path: str | Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        t = pa.table({"protein": self.proteins.tolist(), "fold": self.fold.tolist()})
        t = t.replace_schema_metadata(
            {"protfunc": json.dumps({"meta": self.meta, "leak_report": self.leak_report}, default=str)}
        )
        pq.write_table(t, Path(path).with_suffix(".parquet"))

    @classmethod
    def load(cls, path: str | Path) -> "Split":
        import pyarrow.parquet as pq

        t = pq.read_table(Path(path).with_suffix(".parquet"))
        h = json.loads((t.schema.metadata or {}).get(b"protfunc", b"{}"))
        return cls(
            np.asarray(t["protein"].to_pylist(), dtype=object),
            np.asarray(t["fold"].to_pylist(), dtype=object),
            h.get("meta", {}),
            h.get("leak_report", {}),
        )


class ProteinSet:
    """Protein ids plus named views (inputs) of them.

    A view is any object with ``get(ids) -> data`` in the order of ids; the standard names are
    "sequence" (list[str]), "taxon" (list[int]), "hits:<tool>" (alignment hit table),
    "embedding:<encoder-id>" (array), "structure", "domains", "network", "text".
    Views are looked up lazily, so a predictor only touches the inputs it needs.
    """

    def __init__(self, ids: Sequence[str], views: Mapping[str, Any] | None = None):
        self.ids = _as_str_array(ids)
        self.views: dict[str, Any] = dict(views or {})

    def __len__(self) -> int:
        return len(self.ids)

    def has(self, name: str) -> bool:
        return name in self.views

    def view(self, name: str):
        if name not in self.views:
            raise KeyError(f"view {name!r} not available; have {sorted(self.views)}")
        v = self.views[name]
        return v.get(self.ids) if hasattr(v, "get") and not isinstance(v, dict) else [v[i] for i in self.ids]

    def subset(self, ids: Sequence[str]) -> "ProteinSet":
        return ProteinSet(ids, self.views)
