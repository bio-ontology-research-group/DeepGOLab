"""A small pure-Python stand-in for ``deepgolab.ontology.Ontology``.

The real Ontology class belongs to another work package and is not in this worktree.  The metric
code only uses ``propagate``, ``namespaces``, ``namespace``, ``release_id`` and
``information_accretion``, so that is all this stand-in provides.  It is deliberately simple
(no alt_id handling beyond what the tests need) but it does parse real ``go-basic.obo`` files.

Not part of the library: lives under ``tests/`` only.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from deepgolab.types import ProteinTermMatrix, TermSpace


class StubOntology:
    def __init__(self, path: str | Path, relations=("is_a", "part_of"), name: str = "go"):
        self.path = Path(path)
        self.relations = tuple(relations)
        self._parse()
        self.release_id = f"{name}:{self._data_version}:{_sha8(self.path)}"
        self.term_index = {t: i for i, t in enumerate(self.terms)}
        self._closure()

    # ---- parsing -----------------------------------------------------------------------------
    def _parse(self) -> None:
        terms: dict[str, dict] = {}
        cur: dict | None = None
        self._data_version = "unknown"
        in_term = False
        with open(self.path) as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if line.startswith("data-version:"):
                    self._data_version = line.split(":", 1)[1].strip().replace("releases/", "")
                if line.startswith("["):
                    if in_term and cur is not None and not cur["obsolete"] and cur["namespace"]:
                        terms[cur["id"]] = cur
                    in_term = line.strip() == "[Term]"
                    cur = {"id": None, "namespace": None, "parents": [], "obsolete": False}
                    continue
                if not in_term or cur is None or ": " not in line:
                    continue
                k, v = line.split(": ", 1)
                if k == "id":
                    cur["id"] = v.strip()
                elif k == "namespace":
                    cur["namespace"] = v.strip()
                elif k == "is_obsolete" and v.strip() == "true":
                    cur["obsolete"] = True
                elif k == "is_a" and "is_a" in self.relations:
                    cur["parents"].append(v.split("!")[0].strip())
                elif k == "relationship":
                    parts = v.split()
                    if parts and parts[0] in self.relations:
                        cur["parents"].append(parts[1].strip())
        if in_term and cur is not None and not cur["obsolete"] and cur["namespace"]:
            terms[cur["id"]] = cur
        self._terms = terms
        self.terms = np.array(sorted(terms), dtype=object)
        # parents outside the term set (obsolete, external namespace) are dropped, as in cafaeval
        for t in terms.values():
            t["parents"] = [p for p in t["parents"] if p in terms and terms[p]["namespace"] == t["namespace"]]

    def _closure(self) -> None:
        """Ancestor closure (reflexive), as a CSR matrix term -> ancestors."""
        anc: dict[str, set[str]] = {}
        order: list[str] = []
        for t in self.terms:
            if t in anc:
                continue
            stack = [(t, False)]
            while stack:
                u, done = stack.pop()
                if done:
                    s = {u}
                    for p in self._terms[u]["parents"]:
                        s |= anc[p]
                    anc[u] = s
                    order.append(u)
                    continue
                if u in anc:
                    continue
                stack.append((u, True))
                for p in self._terms[u]["parents"]:
                    if p not in anc:
                        stack.append((p, False))
        idx = self.term_index
        indptr = [0]
        indices: list[int] = []
        for t in self.terms:
            a = sorted(idx[x] for x in anc[t])
            indices.extend(a)
            indptr.append(len(indices))
        self.closure_csr = sp.csr_matrix(
            (np.ones(len(indices), dtype=bool), np.asarray(indices, dtype=np.int64),
             np.asarray(indptr, dtype=np.int64)),
            shape=(len(self.terms), len(self.terms)),
        )
        self._ancestors = anc

    # ---- the API the metrics use --------------------------------------------------------------
    def term_space(self) -> TermSpace:
        return TermSpace(self.release_id, self.terms)

    def namespace(self, term: str) -> str:
        return self._terms[term]["namespace"]

    def namespaces(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for t in self.terms:
            if not self._terms[t]["parents"]:
                ns = self._terms[t]["namespace"]
                if ns not in out:
                    out[ns] = t
        return out

    def ancestors(self, term: str, reflexive: bool = True) -> set[str]:
        a = set(self._ancestors[term])
        if not reflexive:
            a.discard(term)
        return a

    def propagate(self, m: ProteinTermMatrix, mode: str = "max") -> ProteinTermMatrix:
        """Each term gets the max over itself and its descendants.  Same TermSpace as ``m``."""
        if mode not in ("max", "fill"):
            raise ValueError("mode must be 'max' or 'fill'")
        pos = np.array([self.term_index[t] for t in m.terms.terms.tolist()], dtype=np.int64)
        back = {int(p): j for j, p in enumerate(pos.tolist())}
        coo = m.matrix.tocoo()
        if coo.nnz == 0:
            return m
        src = pos[coo.col]
        cnt = np.diff(self.closure_csr.indptr)[src]
        rows = np.repeat(coo.row, cnt)
        vals = np.repeat(coo.data, cnt)
        start = self.closure_csr.indptr[src]
        offs = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        flat = np.repeat(start - offs, cnt) + np.arange(int(cnt.sum()))
        anc = self.closure_csr.indices[flat]
        keep = np.array([a in back for a in anc.tolist()])
        rows, vals, anc = rows[keep], vals[keep], anc[keep]
        cols = np.array([back[int(a)] for a in anc.tolist()], dtype=np.int64)
        order = np.lexsort((-vals, cols, rows))
        rows, cols, vals = rows[order], cols[order], vals[order]
        first = np.ones(len(rows), dtype=bool)
        first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
        out = sp.csr_matrix((vals[first], (rows[first], cols[first])), shape=m.matrix.shape)
        if mode == "fill":  # keep an explicitly given score instead of the propagated maximum
            orig = m.matrix.tocsr()
            out = out.tolil()
            oc = orig.tocoo()
            out[oc.row, oc.col] = oc.data
            out = out.tocsr()
        return ProteinTermMatrix(m.proteins, m.terms, out, m.kind, dict(m.meta))

    def information_accretion(self, labels: ProteinTermMatrix) -> np.ndarray:
        """``ia(t) = -log2((n(t) + 1) / (n(parents of t all annotated) + 1))``.

        A pseudocount version of Clark & Radivojac (2013), aligned with ``labels.terms``.  Terms
        without parents (the aspect roots) get 0, as the CAFA ``ia.py`` does.  This is *not* the
        CAFA ``ia.py``: the real one lives in the ontology package.  It is only used here to
        produce plausible IA inputs for the tests.
        """
        m = labels.matrix.tocsc()
        names = labels.terms.terms.tolist()
        col = {t: j for j, t in enumerate(names)}
        n_prot = m.shape[0]
        ia = np.zeros(len(names), dtype=np.float64)
        dense = np.asarray(m.todense() > 0) if n_prot * len(names) < 4_000_000 else None
        for j, t in enumerate(names):
            n_t = int(m.indptr[j + 1] - m.indptr[j])
            pars = [col[p] for p in self._terms[t]["parents"] if p in col]
            if not self._terms[t]["parents"]:
                ia[j] = 0.0  # a root is implied by every annotation of its aspect: IA 0
                continue
            if not pars:
                n_pa = n_prot
            elif dense is not None:
                n_pa = int(np.all(dense[:, pars], axis=1).sum())
            else:
                rows = None
                for p in pars:
                    r = set(m.indices[m.indptr[p] : m.indptr[p + 1]].tolist())
                    rows = r if rows is None else (rows & r)
                n_pa = len(rows or ())
            ia[j] = -math.log2((n_t + 1) / (n_pa + 1))
        return np.maximum(ia, 0.0)


def _sha8(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]
