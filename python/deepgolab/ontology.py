"""Ontology releases (OBO), term closure, propagation, information accretion and release rebasing.

See docs/ontology.md for the conventions. Parsing, closure and the sparse operations run in Rust.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import scipy.sparse as sp

from deepgolab._core import ontology as _rs
from deepgolab._release import obo_release_id
from deepgolab.types import OntologyMismatch, ProteinTermMatrix, TermSpace

if TYPE_CHECKING:  # pragma: no cover
    from deepgolab.annotations import AnnotationSet

__all__ = ["Ontology", "RebaseMap", "rebase_map"]

# relation names accepted even if a particular file never uses them
_KNOWN_RELATIONS = frozenset(
    {"is_a", "part_of", "regulates", "positively_regulates", "negatively_regulates", "has_part",
     "occurs_in", "happens_during", "ends_during"}
)
_GO_ASPECT = {"molecular_function": "F", "biological_process": "P", "cellular_component": "C"}
RULES = ("same", "alt_id", "replaced_by", "lifted", "dropped_obsolete", "dropped_ambiguous", "dropped_missing")


class Ontology:
    """One release of an OBO ontology, with the closure along `relations`.

    Instances are immutable. Use :meth:`load`; the constructor is internal.
    """

    def __init__(self, obo, release_id: str, relations: Sequence[str]):
        if isinstance(relations, str):
            relations = (relations,)
        unknown = set(relations) - _KNOWN_RELATIONS - set(obo.relations())
        if unknown:
            raise ValueError(f"unknown relations {sorted(unknown)}; file has {obo.relations()}")
        self._obo = obo
        self.release_id = release_id
        self.relations = tuple(relations)
        self.terms = np.asarray(obo.ids(), dtype=object)
        self._index = {t: i for i, t in enumerate(self.terms.tolist())}
        self._cache: dict[str, object] = {}

    @classmethod
    def load(cls, path: str | Path, name: str | None = None, relations=("is_a", "part_of")) -> Ontology:
        path = Path(path)
        return cls(_rs.Obo(path), obo_release_id(path, name), relations)

    def with_relations(self, relations) -> Ontology:
        """The same file with the closure along other relations (same release id)."""
        return Ontology(self._obo, self.release_id, relations)

    def __repr__(self) -> str:
        return f"Ontology({self.release_id!r}, terms={len(self.terms)}, relations={self.relations})"

    def __len__(self) -> int:
        return len(self.terms)

    def _cached(self, key: str, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def _graph(self):
        return self._cached("graph", lambda: self._obo.graph(list(self.relations)))

    # ---- terms --------------------------------------------------------------------------------
    def term_space(self) -> TermSpace:
        return TermSpace(self.release_id, self.terms)

    def has(self, term: str) -> bool:
        """True for any id the file knows: primary, alternative or obsolete."""
        return self._obo.has(term)

    def resolve(self, term: str) -> str | None:
        """alt_id -> primary, primary -> itself, obsolete or unknown -> None."""
        return term if term in self._index else self._obo.resolve(term)

    def is_obsolete(self, term: str) -> bool:
        return self._obo.is_obsolete(term)

    def name(self, term: str) -> str:
        return self._obo.name(self.resolve(term) or term)

    def namespace(self, term: str) -> str:
        return self._obo.namespace(self.resolve(term) or term)

    def namespaces(self) -> dict[str, str]:
        """namespace -> root term id (the is_a-parentless term with most descendants)."""

        def make():
            graph = self._obo.graph(["is_a"], True)
            indptr, _ = graph.parents()
            ns = self._obo.namespaces()
            best: dict[str, tuple[int, str]] = {}
            for i in np.flatnonzero(np.diff(indptr) == 0).tolist():
                size = len(graph.descendants(i))
                if ns[i] not in best or size > best[ns[i]][0]:
                    best[ns[i]] = (size, self.terms[i])
            return {k: v[1] for k, v in sorted(best.items())}

        return dict(self._cached("namespaces", make))

    def parents(self, term: str) -> list[tuple[str, str]]:
        """Direct (relation, parent) pairs as written in the file, all relations."""
        return self._obo.parents(self.resolve(term) or term)

    def _position(self, term: str) -> int:
        primary = self.resolve(term)
        if primary is None:
            raise KeyError(f"{term!r} is obsolete or not part of {self.release_id}")
        return self._index[primary]

    def ancestors(self, term: str, reflexive: bool = True) -> set[str]:
        i = self._position(term)
        out = set(self.terms[self._graph.ancestors(i)].tolist())
        if not reflexive:
            out.discard(self.terms[i])
        return out

    def descendants(self, term: str, reflexive: bool = True) -> set[str]:
        i = self._position(term)
        out = set(self.terms[self._graph.descendants(i)].tolist())
        if not reflexive:
            out.discard(self.terms[i])
        return out

    def _closure(self) -> sp.csr_matrix:
        def make():
            indptr, indices = self._graph.closure()
            n = len(self.terms)
            return sp.csr_matrix((np.ones(len(indices), dtype=bool), indices, indptr), shape=(n, n))

        return self._cached("closure", make)

    def closure(self) -> sp.csr_matrix:
        """Boolean [n_terms x n_terms]; row t marks t and all its ancestors along `relations`."""
        return self._closure().copy()

    def depth(self) -> np.ndarray:
        """Length of the longest path from each term up to a parentless term (root = 0)."""
        return self._graph.depth()

    def topological_order(self) -> np.ndarray:
        """Term indices with every term before its parents."""
        return self._graph.topological_order()

    def obsolete(self) -> pl.DataFrame:
        rows = self._obo.obsolete()
        return pl.DataFrame(
            {"term": [r[0] for r in rows], "replaced_by": [r[1] for r in rows],
             "consider": [r[2] for r in rows]},
            schema={"term": pl.String, "replaced_by": pl.List(pl.String), "consider": pl.List(pl.String)},
        )

    def alt_ids(self) -> dict[str, str]:
        return dict(self._obo.alt_ids())

    # ---- matrices -----------------------------------------------------------------------------
    def _columns(self, terms: TermSpace) -> np.ndarray:
        """Term indices of the columns of a matrix of this release."""
        if terms.ontology != self.release_id:
            raise OntologyMismatch(
                f"ontology releases differ: {terms.ontology!r} vs {self.release_id!r}; "
                "use deepgolab.ontology.rebase_map explicitly"
            )
        idx = np.fromiter((self._index.get(t, -1) for t in terms.terms.tolist()), np.int64, len(terms))
        if (idx < 0).any():
            bad = terms.terms[idx < 0][:3].tolist()
            raise ValueError(f"{int((idx < 0).sum())} terms are not primary terms of the release, e.g. {bad}")
        return idx

    def propagate(self, m: ProteinTermMatrix, mode: str = "max", full: bool = False) -> ProteinTermMatrix:
        """Give every term the maximum over itself and its descendants (labels: logical OR).

        The result has the TermSpace of `m`, or all terms of the release with ``full=True``. Values are
        assumed non-negative (absent = 0).
        """
        if mode != "max":
            raise ValueError("only mode='max' is implemented")
        cols = self._columns(m.terms)
        out_space = self.term_space() if full else m.terms
        up = self._closure()[cols]
        if not full:
            up = up[:, cols]
        matrix = _map_max(m.matrix, up.tocsr(), len(out_space))
        return ProteinTermMatrix(m.proteins, out_space, matrix, m.kind, dict(m.meta))

    def information_accretion(self, labels: ProteinTermMatrix, pseudocount: float = 1.0) -> np.ndarray:
        """Information accretion per column of `labels` (Clark & Radivojac 2013, CAFA ``ia.py``).

        Labels are propagated first, along `relations`, never across namespaces. ``ia(t) =
        -log2((n_t + pseudocount) / (n_parents + pseudocount))``. The default 1 is ``ia.py``'s dummy
        protein carrying all terms; with it, a term never annotated whose parents are annotated gets
        ``log2(n_parents + 1)``. ``pseudocount=0`` is the plain estimate (never annotated terms get 0).
        """
        if labels.kind != "labels":
            raise ValueError("information_accretion needs a matrix of kind 'labels'")
        cols = self._columns(labels.terms)
        graph = self._cached("ns_graph", lambda: self._obo.graph(list(self.relations), True))
        ns = self._cached(
            "ns_code",
            lambda: np.unique(np.asarray(self._obo.namespaces(), dtype=str), return_inverse=True)[1].astype(
                np.uint32
            ),
        )
        m = labels.matrix
        ia = graph.information_accretion(
            m.indptr.astype(np.int64), cols[m.indices].astype(np.int32), m.data, ns, float(pseudocount)
        )
        return ia[cols]


def _map_max(x: sp.csr_matrix, colmap: sp.csr_matrix, n_out: int) -> sp.csr_matrix:
    """Send column j of `x` to the columns stored in row j of `colmap`, merging with max (Rust)."""
    indptr, indices, data = _rs.map_max(
        x.indptr.astype(np.int64),
        x.indices.astype(np.int32),
        x.data.astype(np.float32),
        colmap.indptr.astype(np.int64),
        colmap.indices.astype(np.int32),
        n_out,
    )
    return sp.csr_matrix((data, indices, indptr), shape=(x.shape[0], n_out))


class RebaseMap:
    """How every term of release `old` translates into release `new`. Build with :func:`rebase_map`."""

    def __init__(self, old: Ontology, new: Ontology, lift: bool = False):
        self.old, self.new, self.lift = old, new, lift
        self._obsolete = {t: (rb, cons) for t, rb, cons in new._obo.obsolete()}
        self._memo: dict[str, tuple[tuple[str, ...], str]] = {}
        rows = [(t, n, rule) for t in old.terms.tolist() for targets, rule in [self.lookup(t)]
                for n in (targets or (None,))]
        self.table = pl.DataFrame(
            rows, schema={"old_term": pl.String, "new_term": pl.String, "rule": pl.String}, orient="row"
        )

    def _direct(self, term: str) -> tuple[tuple[str, ...], str]:
        primary = self.new.resolve(term)
        if primary is not None:
            return (primary,), "same" if primary == term else "alt_id"
        stanza = self.new._obo.primary(term)  # an alt id may sit on an obsolete term
        if stanza is None:
            return (), "dropped_missing"
        replaced_by, consider = self._obsolete[stanza]
        if len(replaced_by) == 1:
            target = self.new.resolve(replaced_by[0])
            if target is not None:
                return (target,), "replaced_by"
        if len(replaced_by) > 1 or (not replaced_by and consider):
            return (), "dropped_ambiguous"
        return (), "dropped_obsolete"

    def _lift(self, term: str) -> tuple[str, ...]:
        """New ids of the nearest ancestors (in `old`) of a term that have one."""
        start = self.old.resolve(term)
        if start is None:
            return ()
        indptr, indices = self.old._cached("parents", self.old._graph.parents)
        start_i = self.old._index[start]
        seen, queue, frontier = {start_i}, deque([start_i]), {}
        while queue:
            i = queue.popleft()
            for p in indices[indptr[i]:indptr[i + 1]].tolist():
                if p in seen:
                    continue
                seen.add(p)
                targets, _ = self._direct(self.old.terms[p])
                if targets:
                    frontier[p] = targets
                else:
                    queue.append(p)
        implied = set()
        for p in frontier:
            implied.update(a for a in self.old._graph.ancestors(p) if a != p)
        return tuple(sorted({t for p, ts in frontier.items() if p not in implied for t in ts}))

    def lookup(self, term: str) -> tuple[tuple[str, ...], str]:
        """(new ids, rule) for any id, also one that is not a primary term of `old`."""
        if term not in self._memo:
            targets, rule = self._direct(term)
            if not targets and self.lift:
                lifted = self._lift(term)
                if lifted:
                    targets, rule = lifted, "lifted"
            self._memo[term] = (targets, rule)
        return self._memo[term]

    def apply(
        self, m: ProteinTermMatrix, target_terms: TermSpace | None = None
    ) -> tuple[ProteinTermMatrix, dict]:
        """Move the columns of `m` into the new release. The result is NOT propagated."""
        if m.terms.ontology != self.old.release_id:
            raise OntologyMismatch(f"matrix is {m.terms.ontology!r}, map starts at {self.old.release_id!r}")
        target = self.new.term_space() if target_terms is None else target_terms
        if target.ontology != self.new.release_id:
            raise OntologyMismatch(f"target is {target.ontology!r}, map ends at {self.new.release_id!r}")
        index = target.index()
        nnz = np.bincount(m.matrix.indices, minlength=len(m.terms))
        report = self._new_report()
        report["not_in_target"] = {"terms": 0, "entries": 0}
        indptr, indices = [0], []
        for j, term in enumerate(m.terms.terms.tolist()):
            targets, rule = self.lookup(term)
            report["terms"][rule] += 1
            report["entries"][rule] += int(nnz[j])
            found = [index[t] for t in targets if t in index]
            if len(found) < len(targets):
                report["not_in_target"]["terms"] += 1
                report["not_in_target"]["entries"] += int(nnz[j])
            indices.extend(found)
            indptr.append(len(indices))
        colmap = sp.csr_matrix(
            (np.ones(len(indices), dtype=bool), np.asarray(indices, np.int32), np.asarray(indptr, np.int64)),
            shape=(len(m.terms), len(target)),
        )
        matrix = _map_max(m.matrix, colmap, len(target))
        report["entries_in"], report["entries_out"] = int(m.matrix.nnz), int(matrix.nnz)
        meta = {**m.meta, "rebased_from": self.old.release_id}
        return ProteinTermMatrix(m.proteins, target, matrix, m.kind, meta), report

    def apply_annotations(self, a: AnnotationSet) -> tuple[AnnotationSet, dict]:
        """Rewrite the `term` column (and GO `aspect`); dropped rows leave, lifted rows may multiply."""
        release = a.meta.get("ontology")
        if release is not None and release != self.old.release_id:
            raise OntologyMismatch(f"annotations are {release!r}, map starts at {self.old.release_id!r}")
        table = a.table
        column = table["term"]
        kind = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
        encoded = pc.fill_null(column.cast(pa.string()), "").combine_chunks().dictionary_encode()
        codes = encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64)
        rows_per_code = np.bincount(codes, minlength=len(encoded.dictionary))

        report = self._new_report()
        flat: list[str] = []
        width = np.zeros(len(encoded.dictionary), dtype=np.int64)
        for u, term in enumerate(encoded.dictionary.to_pylist()):
            targets, rule = self.lookup(term)
            report["terms"][rule] += 1
            report["entries"][rule] += int(rows_per_code[u])
            flat.extend(targets)
            width[u] = len(targets)
        first = np.cumsum(width) - width

        repeat = width[codes]
        take = np.repeat(np.arange(len(codes)), repeat)
        within = np.arange(len(take)) - np.repeat(np.cumsum(repeat) - repeat, repeat)
        position = pa.array(first[codes[take]] + within)
        out = table.take(pa.array(take))
        i = out.schema.get_field_index("term")
        out = out.set_column(i, "term", pa.array(flat, pa.string()).take(position).cast(kind))
        if "aspect" in out.column_names:
            j = out.schema.get_field_index("aspect")
            old_aspect = out["aspect"].cast(pa.string())
            aspects = pa.array([_GO_ASPECT.get(self.new.namespace(t)) for t in flat], pa.string())
            new_aspect = pc.coalesce(aspects.take(position), old_aspect)
            # an empty or missing aspect stays as it was
            keep = pc.fill_null(pc.equal(old_aspect, ""), True)
            merged = pc.if_else(keep, old_aspect, new_aspect)
            out = out.set_column(j, "aspect", merged.cast(out.schema.field(j).type))
        report["entries_in"], report["entries_out"] = table.num_rows, out.num_rows
        meta = {**a.meta, "ontology": self.new.release_id, "rebased_from": self.old.release_id}
        return type(a).from_table(out, meta), report

    def _new_report(self) -> dict:
        return {
            "old": self.old.release_id,
            "new": self.new.release_id,
            "terms": dict.fromkeys(RULES, 0),
            "entries": dict.fromkeys(RULES, 0),
        }

    def counts(self, terms: Iterable[str] | None = None) -> dict[str, int]:
        """Number of old terms per rule."""
        out = dict.fromkeys(RULES, 0)
        for t in self.old.terms.tolist() if terms is None else terms:
            out[self.lookup(t)[1]] += 1
        return out


def rebase_map(old: Ontology, new: Ontology, lift: bool = False) -> RebaseMap:
    """Translate terms of `old` into `new` (rules in docs/DESIGN.md and docs/ontology.md)."""
    return RebaseMap(old, new, lift=lift)
