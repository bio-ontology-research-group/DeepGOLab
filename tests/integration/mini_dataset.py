"""A 30-protein synthetic dataset for the end-to-end recipe tests.

It uses the committed fixture ontology ``tests/fixtures/ontology/old.obo`` and a hand-made hit table,
so every metric of ``test_end_to_end.py`` can be computed by hand.  The builders are registered as
datasets ``mini_go`` and ``mini_mixed`` (the latter mixes two ontology releases on purpose).

Molecular-function part of the fixture ontology (``is_a`` only)::

    GO:0000001 mf root
      GO:0000002 binding          GO:0000004 catalytic activity
        GO:0000003 protein binding  GO:0000005 kinase activity

Proteins:  P00..P19 training, P20..P23 validation, P24..P29 test.
Labels:    P00..P09 (and P20, P21, P24..P26) have GO:0000003, the rest have GO:0000005.
Hits:      every validation and test protein hits exactly P00 (a GO:0000003 protein) and P10
           (a GO:0000005 protein); the bitscores are 150/50 for a GO:0000003 protein and 50/150
           for a GO:0000005 one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from deepgolab._release import obo_release_id
from deepgolab.datasets.base import Dataset
from deepgolab.hits import HitTable
from deepgolab.registry import register
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ontology"
OLD, NEW = FIXTURES / "old.obo", FIXTURES / "new.obo"

MF = ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005"]
BINDING, KINASE = "GO:0000003", "GO:0000005"
PROTEINS = [f"P{i:02d}" for i in range(30)]
TRAIN, VALID, TEST = PROTEINS[:20], PROTEINS[20:24], PROTEINS[24:]
#: the proteins that carry GO:0000003 (all others carry GO:0000005)
BINDERS = set(PROTEINS[:10]) | {"P20", "P21", "P24", "P25", "P26"}
DIRECT = {p: (BINDING if p in BINDERS else KINASE) for p in PROTEINS}
#: propagated: GO:0000003 -> {3, 2, 1}, GO:0000005 -> {5, 4, 1}
PROPAGATED = {p: ({BINDING, "GO:0000002", "GO:0000001"} if p in BINDERS
                  else {KINASE, "GO:0000004", "GO:0000001"}) for p in PROTEINS}


def _matrix(terms: list[str], sets: dict[str, set[str]]) -> sp.csr_matrix:
    col = {t: i for i, t in enumerate(terms)}
    r, c = [], []
    for i, p in enumerate(PROTEINS):
        for t in sorted(sets[p]):
            r.append(i)
            c.append(col[t])
    return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(PROTEINS), len(terms)))


def hit_table() -> HitTable:
    """Validation and test queries against the training proteins P00 (binder) and P10 (kinase)."""
    rows = []
    for q in VALID + TEST:
        strong, weak = (150.0, 50.0) if q in BINDERS else (50.0, 150.0)
        rows.append({"query": q, "target": "P00", "pident": 90.0, "bitscore": strong, "evalue": 1e-30})
        rows.append({"query": q, "target": "P10", "pident": 40.0, "bitscore": weak, "evalue": 1e-10})
    return HitTable(pl.DataFrame(rows), {"tool": "hand-made", "version": "0", "command": "none"})


def _dataset(name: str, release_of_bp: str | None = None) -> Dataset:
    release = obo_release_id(OLD, name="go")
    space = TermSpace(release, np.asarray(MF, dtype=object))
    labels = {"mf": ProteinTermMatrix(PROTEINS, space, _matrix(MF, {p: {t} for p, t in DIRECT.items()}),
                                      "labels", {"aspect": "mf"})}
    prop = {"mf": ProteinTermMatrix(PROTEINS, space, _matrix(MF, PROPAGATED), "labels", {"aspect": "mf"})}
    term_space = {"mf": space}
    if release_of_bp is not None:
        # a second aspect that claims a DIFFERENT ontology release -> the runner must refuse the recipe
        bp = TermSpace(release_of_bp, np.asarray(["GO:0000010", "GO:0000011"], dtype=object))
        m = sp.csr_matrix((np.ones(1, dtype=np.float32), ([0], [1])), shape=(len(PROTEINS), 2))
        labels["bp"] = ProteinTermMatrix(PROTEINS, bp, m, "labels", {"aspect": "bp"})
        prop["bp"] = labels["bp"]
        term_space["bp"] = bp
    fold = ["train"] * 20 + ["valid"] * 4 + ["test"] * 6
    split = Split(np.asarray(PROTEINS, dtype=object), np.asarray(fold, dtype=object),
                  meta={"method": "hand-made", "source": "tests/integration/mini_dataset.py"})
    views = {"sequence": {p: "MKV" for p in PROTEINS}, "hits:diamond": hit_table()}
    return Dataset(name, ProteinSet(PROTEINS, views), labels, term_space, OLD,
                   {"mini": split}, prop, {"paper": "none, synthetic", "source": {"files": {}}})


@register("dataset", "mini_go")
def build_mini(snapshot=None, **params) -> Dataset:
    """The synthetic dataset; `snapshot` is ignored (nothing is downloaded)."""
    return _dataset("mini_go")


@register("dataset", "mini_mixed")
def build_mixed(snapshot=None, **params) -> Dataset:
    """The same, but the `bp` aspect carries the release id of the *other* fixture ontology."""
    return _dataset("mini_mixed", release_of_bp=obo_release_id(NEW, name="go"))
