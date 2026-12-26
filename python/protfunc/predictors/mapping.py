"""Domain / signature based baselines: transfer through a signature -> term mapping.

Two things in the literature are called a "domain baseline" and they are not the same predictor:

* **a published mapping file** -- InterPro2GO, Pfam2GO, EC2GO.  Every signature carries a hand
  curated set of GO terms; a protein is given the union of the terms of its signatures, with score 1.
  ``MappingTransfer(mapping=<file>)``.
* **a mapping estimated from the training labels** -- FunFams transfers "the annotation frequency of
  a particular GO term among the seed sequences" of the matched family, and DomainPFP-style methods
  score a term by how often it co-occurs with the domain.  ``MappingTransfer(mapping="learned")``
  does that: ``p(f | d) = |{train proteins with d and f}| / |{train proteins with d}|``.

Both need a ProteinSet view of signature membership (``"domains"`` in the DeepGOZero data): either a
sparse/dense 0-1 matrix whose columns are named by the view's ``vocab`` attribute (or by the
``signatures`` argument), or, per protein, an iterable of signature ids.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, save_state

COMBINE = ("max", "mean", "noisy_or")
#: `InterPro:IPR000003 Retinoid X receptor > GO:DNA binding ; GO:0003677`
_LINE = re.compile(r"^\s*(?P<db>[A-Za-z0-9_.-]+):(?P<sig>\S+)\s.*>\s*GO:.*?;\s*(?P<go>\S+)\s*$")


def read_mapping(path: str | Path) -> dict[str, list[str]]:
    """Read an ``interpro2go`` / ``pfam2go`` / ``ec2go`` file into ``signature -> [GO term]``.

    The format is one mapping per line, comment lines start with ``!``.  The signature id keeps the
    accession only (``IPR000003``, ``PF00104``, ``1.1.1.1``), not the ``InterPro:`` prefix.
    """
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("!"):
            continue
        m = _LINE.match(line)
        if m:
            out.setdefault(m.group("sig"), []).append(m.group("go"))
    if not out:
        raise ValueError(f"{path}: no `<db>:<signature> ... > GO:<name> ; <term>` line found")
    return out


def _membership(view: Any, ids, signatures: list[str] | None) -> tuple[sp.csr_matrix, list[str]]:
    """``(csr [len(ids) x n_signatures], signature ids)`` from a matrix view or from id lists."""
    data = view.get(list(ids)) if hasattr(view, "get") else [view[i] for i in ids]
    if sp.issparse(data) or isinstance(data, np.ndarray):
        m = sp.csr_matrix(data, dtype=np.float32)
        names = signatures or list(getattr(view, "vocab", []))
        if len(names) != m.shape[1]:
            raise ValueError(
                f"the signature view has {m.shape[1]} columns but {len(names)} names; pass `signatures=`"
            )
        return m, [str(x) for x in names]
    rows: list[int] = []
    cols: list[int] = []
    index: dict[str, int] = {s: i for i, s in enumerate(signatures or [])}
    for i, sigs in enumerate(data):
        for s in sigs if isinstance(sigs, Iterable) and not isinstance(sigs, str) else [sigs]:
            s = str(s)
            if signatures is not None and s not in index:
                continue
            rows.append(i)
            cols.append(index.setdefault(s, len(index)))
    names = [s for s, _ in sorted(index.items(), key=lambda kv: kv[1])]
    m = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(list(ids)), len(names)))
    return m, names


@register("predictor", "mapping_transfer")
class MappingTransfer(Predictor):
    """Score a protein's GO terms from the signatures it carries.

    Parameters
    ----------
    view : ProteinSet view with the signature membership (default ``"domains"``).
    mapping : ``"learned"`` (estimate ``p(f | signature)`` from the training labels) or a path to an
        ``interpro2go``-formatted file, or a ``dict[str, list[str]]``.
    combine : how the signatures of one protein are combined -- ``"max"`` (default; FunFams takes the
        matched family's frequency), ``"mean"``, or ``"noisy_or"`` (``1 - prod(1 - p)``).
    min_proteins : with ``mapping="learned"``, a signature seen in fewer training proteins is ignored
        (its frequency estimate is noise).
    signatures : names of the view's columns, if the view has no ``vocab``.
    """

    def __init__(
        self,
        view: str = "domains",
        mapping: str | Path | dict[str, list[str]] = "learned",
        *,
        combine: str = "max",
        min_proteins: int = 1,
        signatures: list[str] | None = None,
    ):
        if combine not in COMBINE:
            raise ValueError(f"combine must be one of {COMBINE}")
        if min_proteins < 1:
            raise ValueError("min_proteins must be >= 1")
        self.view, self.mapping_spec, self.combine = view, mapping, combine
        self.min_proteins, self.signatures = int(min_proteins), signatures
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.table: sp.csr_matrix | None = None  # signature x term probabilities
        self.sig_index: dict[str, int] = {}
        self.term_space = None

    # ---- fit -------------------------------------------------------------------------------------
    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None,
            valid_labels=None) -> MappingTransfer:
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        if isinstance(self.mapping_spec, str) and self.mapping_spec == "learned":
            m, names = _membership(train.views[self.view], train.ids, self.signatures)
            counts = np.asarray(m.sum(axis=0)).ravel()
            co = (m.T @ self.store.matrix).tocsr()  # signature x term co-occurrence counts
            denom = np.where(counts >= self.min_proteins, counts, 0.0)
            inv = np.divide(1.0, denom, out=np.zeros_like(denom), where=denom > 0)
            self.table = sp.diags(inv.astype(np.float32)) @ co
            self.sig_index = {s: i for i, s in enumerate(names)}
            self.n_signatures_used = int((denom > 0).sum())
        else:
            mapping = (self.mapping_spec if isinstance(self.mapping_spec, dict)
                       else read_mapping(self.mapping_spec))
            ti = self.store.terms.index()
            names = sorted(mapping)
            rows, cols = [], []
            self.n_terms_outside_space = 0
            for i, s in enumerate(names):
                for t in mapping[s]:
                    if t in ti:
                        rows.append(i)
                        cols.append(ti[t])
                    else:
                        self.n_terms_outside_space += 1
            self.table = sp.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (rows, cols)),
                shape=(len(names), len(self.store.terms)),
            )
            self.sig_index = {s: i for i, s in enumerate(names)}
            self.n_signatures_used = len(names)
        self.table.sum_duplicates()
        self.table.data = np.clip(self.table.data, 0.0, 1.0)
        return self

    # ---- predict ---------------------------------------------------------------------------------
    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.table is None:
            raise RuntimeError("fit first")
        m, names = _membership(proteins.views[self.view], proteins.ids, self.signatures)
        # map the query's signature columns onto the fitted signature order
        idx = np.array([self.sig_index.get(s, -1) for s in names], dtype=np.int64)
        keep = idx >= 0
        m = m[:, np.flatnonzero(keep)]
        m.data = np.ones_like(m.data)
        sel = self.table[idx[keep]]
        if self.combine == "mean":
            n = np.asarray(m.sum(axis=1)).ravel()
            inv = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
            out = sp.diags(inv.astype(np.float32)) @ (m @ sel)
        elif self.combine == "noisy_or":
            out = self._noisy_or(m, sel)
        else:
            out = self._max(m, sel)
        out = sp.csr_matrix(out, dtype=np.float32)
        out.data = np.clip(out.data, 0.0, 1.0)
        meta = {
            "predictor": f"mapping_transfer:{self.combine}", "view": self.view,
            "mapping": "learned" if self.mapping_spec == "learned" else str(self.mapping_spec),
            "signatures_in_mapping": len(self.sig_index),
            "signatures_of_queries_unknown": int((~keep).sum()),
            "queries_without_signature": int((np.diff(m.tocsr().indptr) == 0).sum()),
        }
        return ProteinTermMatrix(proteins.ids, self.store.terms, out, "scores", meta)

    @staticmethod
    def _max(m: sp.csr_matrix, table: sp.csr_matrix) -> sp.csr_matrix:
        """Row-wise maximum over the rows of ``table`` selected by each row of ``m``."""
        m = m.tocsr()
        rows = []
        for i in range(m.shape[0]):
            cols = m.indices[m.indptr[i]:m.indptr[i + 1]]
            rows.append(table[cols].max(axis=0) if len(cols)
                        else sp.csr_matrix((1, table.shape[1]), dtype=np.float32))
        return sp.vstack([sp.csr_matrix(r) for r in rows], format="csr") if rows else sp.csr_matrix(
            (0, table.shape[1]), dtype=np.float32)

    @staticmethod
    def _noisy_or(m: sp.csr_matrix, table: sp.csr_matrix) -> sp.csr_matrix:
        """``1 - prod_d (1 - p(f | d))`` over the signatures of each protein, kept sparse."""
        logs = table.copy().tocsr()
        logs.data = -np.log(np.maximum(1.0 - logs.data, 1e-12))
        s = (m @ logs).tocsr()
        s.data = 1.0 - np.exp(-s.data)
        return s

    # ---- misc ------------------------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "name": getattr(self, "registry_name", "mapping_transfer"), "view": self.view,
            "mapping": "learned" if self.mapping_spec == "learned" else str(self.mapping_spec),
            "combine": self.combine, "min_proteins": self.min_proteins,
            "signatures": len(self.sig_index),
        }

    def save(self, path) -> None:
        params = {"view": self.view, "mapping": ("learned" if self.mapping_spec == "learned"
                                                 else str(self.mapping_spec)),
                  "combine": self.combine, "min_proteins": self.min_proteins}
        t = self.table.tocsr()
        save_state(path, params, self.store, {
            "sig_names": np.asarray(sorted(self.sig_index, key=self.sig_index.get), dtype=str),
            "t_data": t.data, "t_indices": t.indices, "t_indptr": t.indptr,
        })

    @classmethod
    def load(cls, path) -> MappingTransfer:
        params, store, z = load_state(path)
        o = cls(params["view"], params["mapping"], combine=params["combine"],
                min_proteins=params["min_proteins"])
        names = z["sig_names"].astype(object).tolist()
        o.store, o.term_space = store, store.terms
        o.sig_index = {s: i for i, s in enumerate(names)}
        o.table = sp.csr_matrix((z["t_data"], z["t_indices"], z["t_indptr"]),
                                shape=(len(names), len(store.terms)))
        return o
