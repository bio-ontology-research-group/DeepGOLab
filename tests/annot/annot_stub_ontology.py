"""A hand-made stand-in for `deepgolab.ontology.Ontology`.

The real class is owned by another work package and is not in this worktree. The annotations
package uses exactly five members of it, so only those are implemented here:
`release_id`, `resolve`, `term_space`, `propagate`, `namespace`, `namespaces`.

The little GO-shaped graph below is drawn out so every test can be checked by hand::

    molecular_function  GO:0003674
      binding                     GO:0005488
        protein binding           GO:0005515      (alt id GO:0045309)
          identical protein b.    GO:0042802
      catalytic activity          GO:0003824
        kinase activity           GO:0004672

    biological_process  GO:0008150
      cellular process            GO:0009987
        apoptotic process         GO:0006915
      metabolic process           GO:0008152

    cellular_component  GO:0005575
      intracellular anatom. str.  GO:0005622
        cytoplasm                 GO:0005737

    obsolete: GO:0006917 (resolves to None)
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from deepgolab.types import ProteinTermMatrix, TermSpace

PARENTS: dict[str, list[str]] = {
    "GO:0003674": [],
    "GO:0005488": ["GO:0003674"],
    "GO:0005515": ["GO:0005488"],
    "GO:0042802": ["GO:0005515"],
    "GO:0003824": ["GO:0003674"],
    "GO:0004672": ["GO:0003824"],
    "GO:0008150": [],
    "GO:0009987": ["GO:0008150"],
    "GO:0006915": ["GO:0009987"],
    "GO:0008152": ["GO:0008150"],
    "GO:0005575": [],
    "GO:0005622": ["GO:0005575"],
    "GO:0005737": ["GO:0005622"],
}

NAMESPACE = {
    **{t: "molecular_function" for t in
       ("GO:0003674", "GO:0005488", "GO:0005515", "GO:0042802", "GO:0003824", "GO:0004672")},
    **{t: "biological_process" for t in
       ("GO:0008150", "GO:0009987", "GO:0006915", "GO:0008152")},
    **{t: "cellular_component" for t in ("GO:0005575", "GO:0005622", "GO:0005737")},
}

ALT_IDS = {"GO:0045309": "GO:0005515"}
OBSOLETE = {"GO:0006917"}


class StubOntology:
    """Only the members `deepgolab.annotations` is allowed to use (see docs/DESIGN.md)."""

    release_id = "go:2016-06-01:deadbeef"

    def __init__(self, release_id: str | None = None):
        if release_id is not None:
            self.release_id = release_id
        self.terms = np.asarray(sorted(PARENTS), dtype=object)
        self._index = {t: i for i, t in enumerate(self.terms.tolist())}

    # ---- the five members the annotations package relies on ---------------------------------
    def term_space(self) -> TermSpace:
        return TermSpace(self.release_id, self.terms)

    def resolve(self, term: str) -> str | None:
        if term in ALT_IDS:
            return ALT_IDS[term]
        if term in OBSOLETE or term not in PARENTS:
            return None
        return term

    def namespace(self, term: str) -> str:
        t = self.resolve(term) or term
        if t not in NAMESPACE:
            raise KeyError(term)
        return NAMESPACE[t]

    def namespaces(self) -> dict[str, str]:
        return {
            "molecular_function": "GO:0003674",
            "biological_process": "GO:0008150",
            "cellular_component": "GO:0005575",
        }

    def propagate(self, m: ProteinTermMatrix, mode: str = "max") -> ProteinTermMatrix:
        """Each term gets the max over itself and its descendants, in m's own TermSpace."""
        if mode != "max":
            raise NotImplementedError(mode)
        order = m.terms.terms.tolist()
        idx = {t: i for i, t in enumerate(order)}
        out = m.matrix.tolil(copy=True)
        dense = np.asarray(m.matrix.todense())
        acc = dense.copy()
        for t in order:
            for a in self.ancestors(t):
                if a in idx:
                    acc[:, idx[a]] = np.maximum(acc[:, idx[a]], dense[:, idx[t]])
        del out
        return ProteinTermMatrix(
            m.proteins, m.terms, sp.csr_matrix(acc, dtype=np.float32), m.kind, dict(m.meta)
        )

    # ---- helpers used only by the stub itself and by the tests ------------------------------
    def ancestors(self, term: str, reflexive: bool = True) -> set[str]:
        seen: set[str] = set()
        stack = [term]
        while stack:
            t = stack.pop()
            if t in seen or t not in PARENTS:
                continue
            seen.add(t)
            stack.extend(PARENTS[t])
        if not reflexive:
            seen.discard(term)
        return seen
