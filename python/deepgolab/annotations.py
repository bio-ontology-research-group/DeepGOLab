"""Annotation sets, protein tables and CAFA-style time splits.

Readers for GAF 2.0/2.1/2.2, GPAD 1.1/2.0 (+ GPI) and the UniProtKB flat file live in Rust
(`crates/pf-annot`); this module wraps their Arrow buffers, adds the filtering / propagation /
storage layer and builds the no-knowledge / limited-knowledge / partial-knowledge benchmark
sets described in docs/DESIGN.md and docs/annotations.md.
"""
from __future__ import annotations

import datetime as _dt
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

from deepgolab._core import annot as _annot
from deepgolab.types import ProteinTermMatrix, TermSpace

__all__ = [
    "ASPECT_OF_NAMESPACE",
    "CAFA_EXPERIMENTAL",
    "EXPERIMENTAL",
    "AnnotationSet",
    "ProteinTable",
    "match_proteins",
    "time_split_ground_truth",
    "time_split_targets",
]

#: DeepGO / CAFA3 "experimental" evidence codes (docs/DESIGN.md).
EXPERIMENTAL = ("EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC")
#: CAFA convention including the high-throughput codes added in GO 2016.
CAFA_EXPERIMENTAL = (
    "EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC",
    "HTP", "HDA", "HMP", "HGI", "HEP",
)

#: GO namespace -> the one-letter aspect of GAF column 9.
ASPECT_OF_NAMESPACE = {
    "molecular_function": "F",
    "biological_process": "P",
    "cellular_component": "C",
}
ASPECTS = ("F", "P", "C")

ANNOTATION_SCHEMA = pa.schema(
    [
        ("protein", pa.string()),
        ("term", pa.string()),
        ("aspect", pa.string()),
        ("evidence", pa.string()),
        ("qualifier", pa.string()),
        ("date", pa.date32()),
        ("assigned_by", pa.string()),
        ("taxon", pa.int32()),
        ("reference", pa.string()),
        ("with_from", pa.string()),
    ]
)

PROTEIN_SCHEMA = pa.schema(
    [
        ("accession", pa.string()),
        ("secondary_accessions", pa.list_(pa.string())),
        ("entry_name", pa.string()),
        ("taxon", pa.int32()),
        ("sequence", pa.string()),
        ("seq_sha1", pa.string()),
        ("created", pa.date32()),
        ("seq_modified", pa.date32()),
        ("annot_modified", pa.date32()),
    ]
)

_EPOCH = _dt.date(1970, 1, 1)


# --------------------------------------------------------------------------------------------
# Arrow buffers coming out of Rust
# --------------------------------------------------------------------------------------------
def _str_array(col: Mapping[str, np.ndarray]) -> pa.Array:
    """Wrap Rust's (values, offsets) pair as an Arrow string array without copying."""
    offsets = col["offsets"]
    values = col["values"]
    n = len(offsets) - 1
    return pa.Array.from_buffers(
        pa.string(), n, [None, pa.py_buffer(offsets), pa.py_buffer(values)]
    )


def _i32_array(col: Mapping[str, np.ndarray], dtype: pa.DataType | None = None) -> pa.Array:
    arr = pa.array(col["values"], type=pa.int32(), mask=~col["valid"])
    return arr if dtype is None or dtype == pa.int32() else arr.view(dtype)


def _list_array(col: Mapping[str, np.ndarray], offsets: np.ndarray) -> pa.Array:
    return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), _str_array(col))


def _date_scalar(d: _dt.date | str | None) -> _dt.date | None:
    if d is None:
        return None
    if isinstance(d, str):
        return _dt.date.fromisoformat(d)
    if isinstance(d, _dt.datetime):
        return d.date()
    return d


def _as_set(x: Iterable[str] | None) -> set[str] | None:
    return None if x is None else set(x)


def _combined(table: pa.Table, name: str) -> pa.Array:
    col = table.column(name)
    return col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col


def _codes(table: pa.Table, name: str) -> tuple[list[str], np.ndarray]:
    """(unique values, per-row index into them) computed in Arrow's C++ layer."""
    enc = _combined(table, name).dictionary_encode()
    return enc.dictionary.to_pylist(), enc.indices.to_numpy(zero_copy_only=False)


# --------------------------------------------------------------------------------------------
# AnnotationSet
# --------------------------------------------------------------------------------------------
class AnnotationSet:
    """A table of GO annotations plus the provenance needed to reproduce it.

    Columns: protein, term, aspect (F/P/C or ""), evidence, qualifier, date (date32, nullable),
    assigned_by, taxon (int32, nullable), reference, with_from.
    `meta` always holds "source"; "ontology" (release id or None), "date" and "filters" are set
    as soon as they are known.
    """

    def __init__(self, table: pa.Table, meta: Mapping[str, Any] | None = None):
        self.table = table.cast(ANNOTATION_SCHEMA) if table.schema != ANNOTATION_SCHEMA else table
        self.meta: dict[str, Any] = dict(meta or {})
        self.meta.setdefault("ontology", None)
        self.meta.setdefault("filters", [])

    # ---- construction -----------------------------------------------------------------------
    @classmethod
    def from_table(cls, table: pa.Table, meta: Mapping[str, Any] | None = None) -> AnnotationSet:
        return cls(table, meta)

    @classmethod
    def _from_columns(cls, d: Mapping[str, Any], meta: dict[str, Any]) -> AnnotationSet:
        table = pa.table(
            {
                "protein": _str_array(d["protein"]),
                "term": _str_array(d["term"]),
                "aspect": _str_array(d["aspect"]),
                "evidence": _str_array(d["evidence"]),
                "qualifier": _str_array(d["qualifier"]),
                "date": _i32_array(d["date"], pa.date32()),
                "assigned_by": _str_array(d["assigned_by"]),
                "taxon": _i32_array(d["taxon"]),
                "reference": _str_array(d["reference"]),
                "with_from": _str_array(d["with_from"]),
            },
            schema=ANNOTATION_SCHEMA,
        )
        meta = dict(meta)
        meta["header"] = dict(d["meta"])
        meta["n_skipped_lines"] = int(d["n_skipped"])
        meta.setdefault("date", meta["header"].get("date-generated"))
        return cls(table, meta)

    @classmethod
    def read_gaf(
        cls,
        path: str | Path,
        db: str | None = "UniProtKB",
        ontology: Any | None = None,
    ) -> AnnotationSet:
        """Read a GAF 2.0/2.1/2.2 (or 1.0) file, gzipped or not. `db` filters column 1."""
        path = Path(path)
        d = _annot.read_gaf(str(path), db)
        a = cls._from_columns(d, {"source": str(path), "format": "gaf", "db_filter": db})
        return a._attach_ontology(ontology)

    @classmethod
    def read_gpad(
        cls,
        path: str | Path,
        gpi: str | Path | None = None,
        ontology: Any | None = None,
    ) -> AnnotationSet:
        """Read a GPAD 1.1/2.0 file; `gpi` supplies the gene-product taxon."""
        path = Path(path)
        d = _annot.read_gpad(str(path), str(gpi) if gpi is not None else None)
        a = cls._from_columns(
            d, {"source": str(path), "format": "gpad", "gpi": str(gpi) if gpi else None}
        )
        return a._attach_ontology(ontology)

    @classmethod
    def read_uniprot_dat(
        cls, path: str | Path, ontology: Any | None = None
    ) -> tuple[AnnotationSet, ProteinTable]:
        """Read a UniProtKB flat file: GO annotations plus the protein table.

        The flat file has no per-annotation date, so `date` is null in every row; the entry
        dates are in the `ProteinTable` (created / seq_modified / annot_modified).
        """
        path = Path(path)
        ad, pd_ = _annot.read_uniprot_dat(str(path))
        a = cls._from_columns(ad, {"source": str(path), "format": "uniprot_dat"})
        return a._attach_ontology(ontology), ProteinTable._from_columns(pd_, {"source": str(path)})

    def _attach_ontology(self, ontology: Any | None) -> AnnotationSet:
        if ontology is None:
            return self
        out, _ = self.resolve_terms(ontology)
        return out.fill_aspect(ontology)

    # ---- derived ----------------------------------------------------------------------------
    def __len__(self) -> int:
        return self.table.num_rows

    def __repr__(self) -> str:
        return (
            f"AnnotationSet({self.table.num_rows} rows, {len(self.proteins())} proteins, "
            f"ontology={self.meta.get('ontology')!r})"
        )

    def proteins(self) -> np.ndarray:
        """Sorted unique protein ids."""
        u = pc.unique(_combined(self.table, "protein")).to_pylist()
        return np.asarray(sorted(u), dtype=object)

    def terms(self) -> np.ndarray:
        u = pc.unique(_combined(self.table, "term")).to_pylist()
        return np.asarray(sorted(u), dtype=object)

    def counts(self, column: str = "evidence") -> pl.DataFrame:
        """Row counts per value of `column`, descending."""
        vc = pc.value_counts(_combined(self.table, column))
        df = pl.DataFrame(
            {
                column: [str(x["values"]) for x in vc.to_pylist()],
                "n": [int(x["counts"]) for x in vc.to_pylist()],
            }
        )
        return df.sort("n", descending=True)

    def _with(self, table: pa.Table, step: Any) -> AnnotationSet:
        meta = dict(self.meta)
        meta["filters"] = list(meta.get("filters", [])) + [step]
        return AnnotationSet(table, meta)

    # ---- transformation ---------------------------------------------------------------------
    def fill_aspect(self, ontology: Any) -> AnnotationSet:
        """Fill empty aspect letters from the ontology namespace (GPAD has no aspect column)."""
        aspect = _combined(self.table, "aspect")
        if pc.all(pc.not_equal(pc.binary_length(aspect), 0)).as_py():
            return self
        uniq, codes = _codes(self.table, "term")
        letters = np.array(
            [ASPECT_OF_NAMESPACE.get(_namespace(ontology, t) or "", "") for t in uniq],
            dtype=object,
        )
        have = np.asarray(pc.not_equal(pc.binary_length(aspect), 0).to_numpy(zero_copy_only=False))
        filled = np.where(have, np.asarray(aspect.to_pylist(), dtype=object), letters[codes])
        table = self.table.set_column(
            self.table.schema.get_field_index("aspect"),
            "aspect",
            pa.array(filled.tolist(), type=pa.string()),
        )
        return self._with(table, {"fill_aspect": getattr(ontology, "release_id", None)})

    def filter(
        self,
        evidence: Iterable[str] | None = None,
        exclude_qualifiers: Iterable[str] = ("NOT",),
        exclude_terms: Iterable[str] = (),
        taxa: Iterable[int] | None = None,
        proteins: Iterable[str] | None = None,
        before: _dt.date | str | None = None,
        on_or_after: _dt.date | str | None = None,
        aspects: Iterable[str] | None = None,
    ) -> AnnotationSet:
        """Keep the rows that pass every given condition.

        `exclude_qualifiers` matches as a substring of any `|`-separated qualifier token, so
        "NOT" removes both the bare GAF 2.1 ``NOT`` and the GAF 2.2 ``NOT|involved_in``.
        Date filters are on the annotation date: `before` is strict, `on_or_after` inclusive,
        and rows whose date is null are dropped as soon as either is given.
        """
        t = self.table
        mask: pa.Array | None = None

        def add(m: pa.Array) -> None:
            nonlocal mask
            mask = m if mask is None else pc.and_(mask, m)

        if evidence is not None:
            add(pc.is_in(_combined(t, "evidence"), value_set=pa.array(sorted(set(evidence)))))
        excl = [q for q in exclude_qualifiers or ()]
        if excl:
            uniq = pc.unique(_combined(t, "qualifier")).to_pylist()
            bad = [
                q
                for q in uniq
                if any(e in tok for tok in (q or "").split("|") for e in excl)
            ]
            if bad:
                add(pc.invert(pc.is_in(_combined(t, "qualifier"), value_set=pa.array(bad))))
        ex_terms = sorted(set(exclude_terms or ()))
        if ex_terms:
            add(pc.invert(pc.is_in(_combined(t, "term"), value_set=pa.array(ex_terms))))
        if taxa is not None:
            add(
                pc.is_in(
                    _combined(t, "taxon"), value_set=pa.array(sorted({int(x) for x in taxa}), pa.int32())
                )
            )
        if proteins is not None:
            add(pc.is_in(_combined(t, "protein"), value_set=pa.array(sorted(set(proteins)))))
        if aspects is not None:
            add(pc.is_in(_combined(t, "aspect"), value_set=pa.array(sorted(set(aspects)))))
        b, oa = _date_scalar(before), _date_scalar(on_or_after)
        if b is not None or oa is not None:
            d = _combined(t, "date")
            add(pc.is_valid(d))
            if b is not None:
                add(pc.less(d, pa.scalar(b, pa.date32())))
            if oa is not None:
                add(pc.greater_equal(d, pa.scalar(oa, pa.date32())))

        step = {
            "filter": {
                "evidence": sorted(set(evidence)) if evidence is not None else None,
                "exclude_qualifiers": list(excl),
                "exclude_terms": ex_terms,
                "taxa": sorted({int(x) for x in taxa}) if taxa is not None else None,
                "n_proteins": len(set(proteins)) if proteins is not None else None,
                "aspects": sorted(set(aspects)) if aspects is not None else None,
                "before": b.isoformat() if b else None,
                "on_or_after": oa.isoformat() if oa else None,
            }
        }
        if mask is None:
            return self._with(t, step)
        return self._with(t.filter(pc.fill_null(mask, False)), step)

    def resolve_terms(self, ontology: Any) -> tuple[AnnotationSet, dict]:
        """Map alt ids to primary ids and drop obsolete/unknown terms.

        Returns the new set and a report: how many rows were renamed, how many dropped, and
        the ten most frequent dropped term ids.
        """
        uniq, codes = _codes(self.table, "term")
        mapped = [ontology.resolve(t) for t in uniq]
        keep_u = np.array([m is not None for m in mapped], dtype=bool)
        new_u = np.array([m if m is not None else "" for m in mapped], dtype=object)
        renamed_u = np.array(
            [m is not None and m != t for t, m in zip(uniq, mapped)], dtype=bool
        )

        keep = keep_u[codes]
        n_dropped = int((~keep).sum())
        dropped_counts: dict[str, int] = {}
        if n_dropped:
            cnt = np.bincount(codes[~keep], minlength=len(uniq))
            for i in np.argsort(-cnt)[:10]:
                if cnt[i]:
                    dropped_counts[uniq[i]] = int(cnt[i])
        table = self.table.set_column(
            self.table.schema.get_field_index("term"),
            "term",
            pa.array(new_u[codes].tolist(), type=pa.string()),
        ).filter(pa.array(keep))
        report = {
            "n_rows_in": self.table.num_rows,
            "n_rows_out": int(keep.sum()),
            "n_renamed": int(renamed_u[codes].sum()),
            "n_dropped": n_dropped,
            "dropped_terms_top": dropped_counts,
        }
        out = self._with(table, {"resolve_terms": ontology.release_id})
        out.meta["ontology"] = ontology.release_id
        return out, report

    def to_labels(
        self,
        ontology: Any,
        proteins: Sequence[str] | None = None,
        propagate: bool = True,
        terms: TermSpace | None = None,
    ) -> ProteinTermMatrix:
        """Binary protein x term label matrix.

        Rows are `proteins` in the given order (default: the sorted proteins of this set);
        proteins without a row in the table get an all-zero row. Columns are `terms`
        (default: `ontology.term_space()`); terms outside that space are ignored. With
        `propagate=True` the matrix is closed upwards with `ontology.propagate(..., "max")`
        over the *full* term space and only then restricted to `terms`, so that a parent kept
        in `terms` still gets the label of a child that `terms` leaves out.
        """
        full = ontology.term_space()
        if terms is not None and propagate and terms != full:
            m = self.to_labels(ontology, proteins=proteins, propagate=True, terms=None)
            return m.select_terms(terms, missing="empty")
        ts = terms if terms is not None else full
        rows = np.asarray(list(proteins) if proteins is not None else self.proteins(), dtype=object)
        p_index = {p: i for i, p in enumerate(rows.tolist())}
        t_index = ts.index()

        p_uniq, p_codes = _codes(self.table, "protein")
        t_uniq, t_codes = _codes(self.table, "term")
        p_map = np.array([p_index.get(p, -1) for p in p_uniq], dtype=np.int64)
        t_map = np.array([t_index.get(t, -1) for t in t_uniq], dtype=np.int64)
        r = p_map[p_codes]
        c = t_map[t_codes]
        ok = (r >= 0) & (c >= 0)
        m = sp.coo_matrix(
            (np.ones(int(ok.sum()), dtype=np.float32), (r[ok], c[ok])),
            shape=(len(rows), len(ts)),
        ).tocsr()
        m.sum_duplicates()
        m.data[:] = 1.0
        out = ProteinTermMatrix(
            rows,
            ts,
            m,
            kind="labels",
            meta={"source": self.meta.get("source"), "propagated": bool(propagate)},
        )
        return ontology.propagate(out, mode="max") if propagate else out

    # ---- storage ----------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Write a Parquet file; `meta` is stored as JSON in the Arrow schema metadata."""
        path = Path(path).with_suffix(".parquet")
        t = self.table.replace_schema_metadata({"protfunc": json.dumps(self.meta, default=str)})
        pq.write_table(t, path)

    @classmethod
    def load(cls, path: str | Path) -> AnnotationSet:
        t = pq.read_table(Path(path).with_suffix(".parquet"))
        meta = json.loads((t.schema.metadata or {}).get(b"protfunc", b"{}"))
        return cls(t.replace_schema_metadata(None), meta)


def _namespace(ontology: Any, term: str) -> str | None:
    try:
        return ontology.namespace(term)
    except (KeyError, ValueError):
        return None


# --------------------------------------------------------------------------------------------
# ProteinTable
# --------------------------------------------------------------------------------------------
class ProteinTable:
    """Protein entries of one UniProt release (accession, sequence, dates, taxon)."""

    def __init__(self, table: pa.Table, meta: Mapping[str, Any] | None = None):
        self.table = table.cast(PROTEIN_SCHEMA) if table.schema != PROTEIN_SCHEMA else table
        self.meta: dict[str, Any] = dict(meta or {})

    @classmethod
    def _from_columns(cls, d: Mapping[str, Any], meta: dict[str, Any]) -> ProteinTable:
        table = pa.table(
            {
                "accession": _str_array(d["accession"]),
                "secondary_accessions": _list_array(d["secondary"], d["sec_offsets"]),
                "entry_name": _str_array(d["entry_name"]),
                "taxon": _i32_array(d["taxon"]),
                "sequence": _str_array(d["sequence"]),
                "seq_sha1": _str_array(d["seq_sha1"]),
                "created": _i32_array(d["created"], pa.date32()),
                "seq_modified": _i32_array(d["seq_modified"], pa.date32()),
                "annot_modified": _i32_array(d["annot_modified"], pa.date32()),
            },
            schema=PROTEIN_SCHEMA,
        )
        return cls(table, meta)

    @classmethod
    def from_table(cls, table: pa.Table, meta: Mapping[str, Any] | None = None) -> ProteinTable:
        return cls(table, meta)

    def __len__(self) -> int:
        return self.table.num_rows

    def __repr__(self) -> str:
        return f"ProteinTable({self.table.num_rows} entries)"

    def accessions(self) -> np.ndarray:
        return np.asarray(self.table.column("accession").to_pylist(), dtype=object)

    def index(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(self.table.column("accession").to_pylist())}

    def sequences(self, ids: Sequence[str] | None = None, missing: str = "error") -> np.ndarray:
        """Sequences in the order of `ids` (default: table order).

        `missing="error"` raises for unknown ids, `missing="empty"` yields "".
        """
        seqs = self.table.column("sequence").to_pylist()
        if ids is None:
            return np.asarray(seqs, dtype=object)
        idx = self.index()
        out = []
        unknown = []
        for i in ids:
            j = idx.get(i)
            if j is None:
                unknown.append(i)
                out.append("")
            else:
                out.append(seqs[j])
        if unknown and missing == "error":
            raise KeyError(f"{len(unknown)} accessions not in the table, e.g. {unknown[:3]}")
        return np.asarray(out, dtype=object)

    def select(self, ids: Sequence[str]) -> ProteinTable:
        idx = self.index()
        rows = [idx[i] for i in ids if i in idx]
        return ProteinTable(self.table.take(pa.array(rows, pa.int64())), dict(self.meta))

    def secondary_map(self) -> dict[str, str]:
        """secondary accession -> primary accession."""
        out: dict[str, str] = {}
        for acc, secs in zip(
            self.table.column("accession").to_pylist(),
            self.table.column("secondary_accessions").to_pylist(),
        ):
            for s in secs or ():
                out.setdefault(s, acc)
        return out

    # ---- FASTA ------------------------------------------------------------------------------
    def to_fasta(self, path: str | Path, ids: Sequence[str] | None = None, width: int = 60) -> int:
        """Write FASTA (`>accession entry_name`); returns the number of records written."""
        t = self.select(ids) if ids is not None else self
        n = 0
        with open(Path(path), "w", encoding="ascii") as f:
            for acc, name, seq in zip(
                t.table.column("accession").to_pylist(),
                t.table.column("entry_name").to_pylist(),
                t.table.column("sequence").to_pylist(),
            ):
                header = f">{acc} {name}" if name else f">{acc}"
                f.write(header + "\n")
                seq = seq or ""
                f.writelines(seq[i : i + width] + "\n" for i in range(0, len(seq), width))
                n += 1
        return n

    @classmethod
    def from_fasta(cls, path: str | Path, meta: Mapping[str, Any] | None = None) -> ProteinTable:
        """Read FASTA. `>sp|P12345|NAME_X ...` and `>P12345 NAME_X` are both understood;
        everything the file does not carry (taxon, dates, secondary accessions) stays empty."""
        accs: list[str] = []
        names: list[str] = []
        seqs: list[str] = []
        cur: list[str] = []
        with open(Path(path), encoding="ascii") as f:
            for line in f:
                line = line.rstrip("\n\r")
                if line.startswith(">"):
                    if accs:
                        seqs.append("".join(cur))
                    cur = []
                    head = line[1:].strip()
                    first, _, rest = head.partition(" ")
                    if first.count("|") >= 2:
                        parts = first.split("|")
                        accs.append(parts[1])
                        names.append(parts[2])
                    else:
                        accs.append(first)
                        names.append(rest.split(" ")[0] if rest else "")
                elif line:
                    cur.append(line.strip())
        if accs:
            seqs.append("".join(cur))
        table = pa.table(
            {
                "accession": pa.array(accs, pa.string()),
                "secondary_accessions": pa.array([[] for _ in accs], pa.list_(pa.string())),
                "entry_name": pa.array(names, pa.string()),
                "taxon": pa.array([None] * len(accs), pa.int32()),
                "sequence": pa.array(seqs, pa.string()),
                "seq_sha1": pa.array([_annot.sequence_sha1(s) for s in seqs], pa.string()),
                "created": pa.array([None] * len(accs), pa.date32()),
                "seq_modified": pa.array([None] * len(accs), pa.date32()),
                "annot_modified": pa.array([None] * len(accs), pa.date32()),
            },
            schema=PROTEIN_SCHEMA,
        )
        m = {"source": str(path), "format": "fasta"}
        m.update(meta or {})
        return cls(table, m)

    def save(self, path: str | Path) -> None:
        path = Path(path).with_suffix(".parquet")
        t = self.table.replace_schema_metadata({"protfunc": json.dumps(self.meta, default=str)})
        pq.write_table(t, path)

    @classmethod
    def load(cls, path: str | Path) -> ProteinTable:
        t = pq.read_table(Path(path).with_suffix(".parquet"))
        meta = json.loads((t.schema.metadata or {}).get(b"protfunc", b"{}"))
        return cls(t.replace_schema_metadata(None), meta)


# --------------------------------------------------------------------------------------------
# release comparison
# --------------------------------------------------------------------------------------------
def match_proteins(old: ProteinTable, new: ProteinTable) -> pl.DataFrame:
    """Match the accessions of two UniProt releases.

    Returns `old_acc, new_acc, status, seq_changed` with status in
    {same, merged, sequence_changed, deleted, new}:
    an accession that is still primary is `same`, or `sequence_changed` if the SHA-1 of its
    sequence differs; one that became a secondary accession of another entry is `merged`
    (`seq_changed` tells whether the sequence also changed); one that is gone is `deleted`;
    and a new primary accession nothing mapped to is `new`.
    """

    def side(t: ProteinTable):
        secs = t.table.column("secondary_accessions").to_pylist()
        flat: list[str] = []
        offsets = [0]
        for s in secs:
            flat.extend(s or ())
            offsets.append(len(flat))
        return (
            t.table.column("accession").to_pylist(),
            flat,
            offsets,
            [x or "" for x in t.table.column("seq_sha1").to_pylist()],
        )

    oa, osec, ooff, osha = side(old)
    na, nsec, noff, nsha = side(new)
    d = _annot.match_proteins(oa, osec, ooff, osha, na, nsec, noff, nsha)
    old_acc = np.asarray(_str_array(d["old_acc"]).to_pylist(), dtype=object)
    new_acc = np.asarray(_str_array(d["new_acc"]).to_pylist(), dtype=object)
    df = pl.DataFrame(
        {
            "old_acc": [a if v else None for a, v in zip(old_acc, d["old_valid"])],
            "new_acc": [a if v else None for a, v in zip(new_acc, d["new_valid"])],
            "status": _str_array(d["status"]).to_pylist(),
            "seq_changed": list(np.asarray(d["seq_changed"], dtype=bool)),
        }
    )
    if d["ambiguous"]:
        df = df.with_columns(
            pl.col("old_acc").is_in(list(d["ambiguous"])).alias("ambiguous_merge")
        )
    else:
        df = df.with_columns(pl.lit(False).alias("ambiguous_merge"))
    return df


# --------------------------------------------------------------------------------------------
# CAFA time split
# --------------------------------------------------------------------------------------------
def _aspect_columns(ontology: Any, ts: TermSpace) -> dict[str, np.ndarray]:
    """aspect letter -> indices of `ts` belonging to it."""
    letters = np.array(
        [ASPECT_OF_NAMESPACE.get(_namespace(ontology, t) or "", "") for t in ts.terms.tolist()],
        dtype=object,
    )
    return {a: np.flatnonzero(letters == a) for a in ASPECTS}


def _prepare(
    t0: AnnotationSet,
    t1: AnnotationSet,
    ontology: Any,
    evidence: Iterable[str] | None,
) -> tuple[AnnotationSet, AnnotationSet]:
    kw = {"evidence": tuple(evidence)} if evidence is not None else {}
    a0 = t0.filter(**kw).resolve_terms(ontology)[0].fill_aspect(ontology)
    a1 = t1.filter(**kw).resolve_terms(ontology)[0].fill_aspect(ontology)
    return a0, a1


def _direct_aspect_presence(a: AnnotationSet, proteins: np.ndarray) -> dict[str, np.ndarray]:
    """aspect letter -> boolean per protein: has at least one (direct) annotation there."""
    idx = {p: i for i, p in enumerate(proteins.tolist())}
    p_uniq, p_codes = _codes(a.table, "protein")
    p_map = np.array([idx.get(p, -1) for p in p_uniq], dtype=np.int64)
    rows = p_map[p_codes]
    asp = np.asarray(_combined(a.table, "aspect").to_pylist(), dtype=object)
    out = {}
    for letter in ASPECTS:
        m = np.zeros(len(proteins), dtype=bool)
        sel = (rows >= 0) & (asp == letter)
        m[rows[sel]] = True
        out[letter] = m
    return out


def time_split_targets(
    t0: AnnotationSet,
    t1: AnnotationSet,
    ontology: Any,
    evidence: Iterable[str] | None = EXPERIMENTAL,
) -> pl.DataFrame:
    """CAFA benchmark targets between two annotation releases.

    A target is a protein that gains at least one experimental term in an aspect between t0
    and t1, compared after resolving both sets in `ontology` and propagating them, so a term
    that was only renamed or re-parented does not count as new.

    Returns `protein, aspect, knowledge, n_new_terms, n_known_terms` with knowledge in
    {"NK", "LK", "PK"}: NK = no experimental annotation in any aspect at t0, LK = annotation
    in another aspect but not this one, PK = annotation in this aspect already at t0.
    """
    res = time_split_ground_truth(t0, t1, ontology, evidence=evidence)
    frames = [res[a]["targets"] for a in ASPECTS if res[a]["targets"].height]
    if not frames:
        return pl.DataFrame(
            schema={
                "protein": pl.String,
                "aspect": pl.String,
                "knowledge": pl.String,
                "n_new_terms": pl.Int64,
                "n_known_terms": pl.Int64,
            }
        )
    return pl.concat(frames).sort(["aspect", "protein"])


def time_split_ground_truth(
    t0: AnnotationSet,
    t1: AnnotationSet,
    ontology: Any,
    evidence: Iterable[str] | None = EXPERIMENTAL,
    exclude_roots: bool = False,
) -> dict[str, dict[str, Any]]:
    """Targets plus the ground-truth matrices for a CAFA time split.

    For every aspect letter (F/P/C) the result holds

    * ``targets``  polars.DataFrame(protein, aspect, knowledge, n_new_terms, n_known_terms)
    * ``truth``    ProteinTermMatrix(kind="labels") over the target proteins and the terms of
      that aspect: the terms newly implied at t1, i.e. propagated(t1) minus propagated(t0).
      For NK and LK targets nothing is known at t0, so this is the whole propagated t1
      annotation; for PK targets it is exactly the new part (the CAFA partial-knowledge
      ground truth).
    * ``known``    the same matrix for the terms already implied at t0 (empty rows for NK/LK);
      `deepgolab.metrics.cafa_eval(..., known=...)` takes it.

    `exclude_roots=True` drops the three aspect root terms from both matrices.
    """
    a0, a1 = _prepare(t0, t1, ontology, evidence)
    ts = ontology.term_space()
    proteins = np.asarray(sorted(set(a0.proteins().tolist()) | set(a1.proteins().tolist())), dtype=object)

    m0 = a0.to_labels(ontology, proteins=proteins, propagate=True, terms=ts).matrix.tocsr()
    m1 = a1.to_labels(ontology, proteins=proteins, propagate=True, terms=ts).matrix.tocsr()
    m0.data[:] = 1.0
    m1.data[:] = 1.0
    # new = t1 and not t0, on the propagated matrices
    new = (m1 - m1.multiply(m0)).tocsr()
    new.eliminate_zeros()

    has0 = _direct_aspect_presence(a0, proteins)
    any0 = has0["F"] | has0["P"] | has0["C"]
    cols = _aspect_columns(ontology, ts)
    roots = set(ontology.namespaces().values()) if exclude_roots else set()

    out: dict[str, dict[str, Any]] = {}
    for letter in ASPECTS:
        idx = cols[letter]
        if roots:
            keep = [i for i in idx if ts.terms[i] not in roots]
            idx = np.asarray(keep, dtype=np.int64)
        sub_terms = TermSpace(ts.ontology, ts.terms[idx])
        new_a = new[:, idx].tocsr()
        known_a = m0[:, idx].tocsr()
        n_new = np.asarray(new_a.getnnz(axis=1)).ravel()
        is_target = n_new > 0
        rows = np.flatnonzero(is_target)
        knowledge = np.where(~any0[rows], "NK", np.where(has0[letter][rows], "PK", "LK"))
        tgt_proteins = proteins[rows]
        truth = ProteinTermMatrix(
            tgt_proteins,
            sub_terms,
            new_a[rows],
            kind="labels",
            meta={"aspect": letter, "ontology": ts.ontology, "part": "new_terms"},
        )
        known = ProteinTermMatrix(
            tgt_proteins,
            sub_terms,
            known_a[rows],
            kind="labels",
            meta={"aspect": letter, "ontology": ts.ontology, "part": "known_at_t0"},
        )
        targets = pl.DataFrame(
            {
                "protein": tgt_proteins.tolist(),
                "aspect": [letter] * len(rows),
                "knowledge": knowledge.tolist(),
                "n_new_terms": n_new[rows].astype(np.int64).tolist(),
                "n_known_terms": np.asarray(known_a[rows].getnnz(axis=1))
                .ravel()
                .astype(np.int64)
                .tolist(),
            }
        ).sort("protein")
        out[letter] = {"targets": targets, "truth": truth, "known": known}
    return out
