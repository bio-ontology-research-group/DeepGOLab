"""Normalised EL axioms as integer arrays, tied to an ontology release.

DeepGOZero (Kulmanov & Hoehndorf 2022) trains class embeddings against the Gene Ontology axioms in the four
EL normal forms of ELEmbeddings (Kulmanov et al. 2019).  The authors normalise ``go-plus.owl`` with the
jCel/OWLAPI rules (``Normalizer.groovy``) and ship the result as ``data/go.norm`` in ``data.tar.gz``: one
Manchester-syntax-like line per axiom,

    GO_0000001 SubClassOf GO_0000002                    NF1   C  <= D
    GO_0000001 and GO_0000002 SubClassOf GO_0000003     NF2   C & D <= E
    RO_0002211 some GO_0000001 SubClassOf GO_0000002    NF3   R.C  <= D   (authors' ``nf3``)
    GO_0000001 SubClassOf RO_0002211 some GO_0000002    NF4   C <= R.D    (authors' ``nf4``)

``read_axioms`` reads such a file.  The numbering of NF3/NF4 follows the *authors' code*
(``deepgozero.py::load_normal_forms``): their ``nf3`` is ``exists R.C subclassOf D`` and their ``nf4`` is
``C subclassOf exists R.D``; the paper's Eq. 10-11 call these the other way round.  Lines that fit none of the
four shapes (``SubPropertyOf`` lines, ``owl:Nothing``/``owl:Thing`` on either side, complex expressions, comments) are
not axioms of the four forms: they are skipped and counted in ``NormalizedAxioms.skipped``.

Classes get integer ids as follows: the classes of the given ``TermSpace`` come first with their column index,
every other class in the file follows in order of first appearance (the authors' "zero classes", the ones
that have no training annotation in this aspect and exist only in the embedding space).  Relations are
numbered in order of first appearance.

Disjointness axioms are in the file as ``GO_a and GO_b SubClassOf Nothing``: an NF2 axiom whose right-hand side
is the token ``Nothing``.  The authors' reader treats ``Nothing`` as one more class (it gets an embedding and a radius
of its own, 1 of the extra classes); so does this reader.

The file itself carries no release id.  The caller states which ontology release the axioms were derived
from (``release``); the reader checks that against ``TermSpace.ontology`` and, if an ``Ontology`` is given,
that the classes of the file exist in it, and raises ``OntologyMismatch`` otherwise.
"""
from __future__ import annotations

import gzip
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .types import OntologyMismatch, TermSpace

OWL_NOTHING = "owl:Nothing"
OWL_THING = "owl:Thing"
NOTHING = "Nothing"  # the token ``Nothing`` of go.norm, see module doc


def _open(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def _class_id(token: str) -> str | None:
    """``GO_0000001`` / ``GO:0000001`` / ``<http://purl.obolibrary.org/obo/GO_0000001>`` -> ``GO:0000001``."""
    t = token.strip()
    if t.startswith("<") and t.endswith(">"):
        t = t[1:-1].rsplit("/", 1)[-1]
    t = t.replace("_", ":")
    if t in (OWL_NOTHING, OWL_THING) or " " in t or not t or "(" in t:
        return None
    return t


@dataclass
class NormalizedAxioms:
    """Normalised EL axioms with integer ids.

    ``nf1``: [n,2] (c, d); ``nf2``: [n,3] (c, d, e); ``nf3``: [n,3] (r, c, d) = exists r.c <= d;
    ``nf4``: [n,3] (c, r, d) = c <= exists r.d.  ``classes`` lists every class id in id order
    (first ``n_terms`` are the TermSpace), ``relations`` every relation.
    """

    release: str
    classes: list[str]
    relations: list[str]
    n_terms: int
    nf1: np.ndarray
    nf2: np.ndarray
    nf3: np.ndarray
    nf4: np.ndarray
    skipped: int = 0
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_extra(self) -> int:
        """Classes outside the TermSpace (zero-shot classes)."""
        return len(self.classes) - self.n_terms

    @property
    def n_relations(self) -> int:
        return len(self.relations)

    def counts(self) -> dict[str, int]:
        return {"nf1": len(self.nf1), "nf2": len(self.nf2), "nf3": len(self.nf3), "nf4": len(self.nf4),
                "skipped": self.skipped, "classes": self.n_classes, "terms": self.n_terms,
                "relations": self.n_relations}

    def class_index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.classes)}

    def check_release(self, terms: TermSpace) -> None:
        if terms.ontology != self.release:
            raise OntologyMismatch(
                f"axioms were derived from {self.release!r}, term space is {terms.ontology!r}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_axioms(path: str | Path, terms: TermSpace, release: str | None = None, ontology=None,
                max_unknown_fraction: float = 0.0, sha256: str | None = None, *, syntax: str = "standard") -> NormalizedAxioms:
    """Read a ``go.norm``-style file (see module doc) into integer arrays tied to ``terms.ontology``.

    ``release``: the ontology release id the axioms belong to; default = ``terms.ontology`` (the caller vouches
    for it); a different value raises ``OntologyMismatch``.  ``ontology``: when given, its release id must equal
    ``terms.ontology`` and the fraction of classes in the file that it does not know (``has``) must be at most
    ``max_unknown_fraction``, otherwise ``OntologyMismatch``.  ``path`` may contain environment variables
    (``$PROTFUNC_DATA/axioms/...``), so that a recipe is the same on every machine; ``sha256``, if given, must
    match the file.
    """
    if syntax not in ("standard", "deepgo2"):
        raise ValueError("Unknown axiom syntax")

    def identifier(token):
        if syntax == "deepgo2":
            return token.replace("_", ":")
        return _class_id(token)

    path = Path(os.path.expandvars(str(path)))
    if sha256 is not None and file_sha256(path) != sha256.lower():
        raise ValueError(f"{path}: sha256 {file_sha256(path)} does not match the expected {sha256}")
    release = terms.ontology if release is None else release
    if release != terms.ontology:
        raise OntologyMismatch(f"axioms are for {release!r}, term space is {terms.ontology!r}")
    if ontology is not None and getattr(ontology, "release_id", terms.ontology) != terms.ontology:
        raise OntologyMismatch(f"term space is {terms.ontology!r}, ontology is {ontology.release_id!r}")

    index = terms.index()
    classes = list(terms.terms.tolist())
    rels: dict[str, int] = {}

    def cls(c: str) -> int:
        i = index.get(c)
        if i is None:
            i = index[c] = len(classes)
            classes.append(c)
        return i

    def rel(r: str) -> int:
        r = identifier(r) or r  # same '_' -> ':' rewrite the authors apply to the whole line
        if r not in rels:
            rels[r] = len(rels)
        return rels[r]

    nf1: list[tuple[int, int]] = []
    nf2: list[tuple[int, int, int]] = []
    nf3: list[tuple[int, int, int]] = []
    nf4: list[tuple[int, int, int]] = []
    skipped = 0
    with _open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if " SubClassOf " not in line:
                skipped += 1
                continue
            left, right = (s.strip() for s in line.split(" SubClassOf ", 1))
            lt, rt = left.split(), right.split()
            if len(lt) == 1 and len(rt) == 1:  # C <= D
                # deepgo2/data.py restricts simple inclusions to ten-character IDs.
                if syntax == "deepgo2" and (len(left) != 10 or len(right) != 10):
                    skipped += 1
                    continue
                c, d = identifier(left), identifier(right)
                if c is None or d is None:
                    skipped += 1
                    continue
                nf1.append((cls(c), cls(d)))
            elif len(lt) == 3 and lt[1] == "and" and len(rt) == 1:  # C and D <= E
                c, d, e = identifier(lt[0]), identifier(lt[2]), identifier(right)
                if c is None or d is None or e is None:
                    skipped += 1
                    continue
                nf2.append((cls(c), cls(d), cls(e)))
            elif len(lt) == 3 and lt[1] == "some" and len(rt) == 1:  # R some C <= D
                c, d = identifier(lt[2]), identifier(right)
                if c is None or d is None:
                    skipped += 1
                    continue
                nf3.append((rel(lt[0]), cls(c), cls(d)))
            elif len(lt) == 1 and len(rt) == 3 and rt[1] == "some":  # C <= R some D
                c, d = identifier(left), identifier(rt[2])
                if c is None or d is None:
                    skipped += 1
                    continue
                nf4.append((cls(c), rel(rt[0]), cls(d)))
            else:
                skipped += 1
    unknown = None
    if ontology is not None:
        # "Nothing" is the right-hand side of the disjointness axioms ``C and D SubClassOf Nothing`` (NF2); the
        # authors' reader gives it an embedding like any class, and so does this one; it is not a GO class
        unknown = [c for c in classes[len(terms):] if c != NOTHING and not ontology.has(c)]
        extra = max(len(classes) - len(terms), 1)
        if len(unknown) / extra > max_unknown_fraction:
            raise OntologyMismatch(
                f"{len(unknown)} of {extra} classes of {path.name} are not in ontology {ontology.release_id!r} "
                f"(e.g. {unknown[:3]}); axioms come from a different release")
    arr = lambda x, k: np.asarray(x, dtype=np.int64).reshape(-1, k)  # noqa: E731
    return NormalizedAxioms(
        release=release, classes=classes, relations=list(rels), n_terms=len(terms),
        nf1=arr(nf1, 2), nf2=arr(nf2, 3), nf3=arr(nf3, 3), nf4=arr(nf4, 3), skipped=skipped,
        source=str(path), meta={"unknown_classes": len(unknown) if unknown is not None else None})
