"""A 60-protein synthetic dataset with three aspects, sequences and a domain view.

It exists so that the neural recipes (DeepGOCNN with ``fit_scope: dataset``, the InterPro MLP,
``propagate full: true``, ``valid_fit_folds`` and a combiner with fixed weights) can be run
end-to-end in seconds, on the committed fixture ontology ``tests/fixtures/ontology/old.obo``.

Ontology (the part that matters), ``is_a`` unless marked:

    GO:0000001 mf root -- GO:0000002 binding -- GO:0000003 protein binding
                       \\- GO:0000004 catalytic -- GO:0000005 kinase  --part_of--> GO:0000012
    GO:0000010 bp root -- GO:0000011 process A ; GO:0000012 signaling ; GO:0000013 regulation of A
    GO:0000020 cc root -- GO:0000021 ...

The MF -> BP ``part_of`` edge is the reason ``propagate full: true`` exists: a score on GO:0000005
must reach GO:0000012, which is not a column of a molecular-function prediction.

Half the proteins are "binders": their sequence contains the motif ``WWWW`` and their domain vector
has feature 0 set; they carry GO:0000003 (MF), GO:0000012 (BP) and GO:0000021 (CC).  The others
carry GO:0000005, GO:0000013 and GO:0000022.  Both signals are perfectly predictive, so a model that
learns anything at all separates the two groups.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from deepgolab._release import obo_release_id
from deepgolab.datasets.base import Dataset, SparseView
from deepgolab.hits import HitTable
from deepgolab.registry import register
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

OLD = Path(__file__).resolve().parents[1] / "fixtures" / "ontology" / "old.obo"
PROTEINS = [f"Q{i:02d}" for i in range(60)]
TRAIN, VALID, TEST = PROTEINS[:40], PROTEINS[40:50], PROTEINS[50:]
BINDERS = {p for i, p in enumerate(PROTEINS) if i % 2 == 0}
LEN = 40
N_DOMAINS = 8

#: direct annotations per aspect
DIRECT = {
    "mf": {p: ("GO:0000003" if p in BINDERS else "GO:0000005") for p in PROTEINS},
    "bp": {p: ("GO:0000012" if p in BINDERS else "GO:0000013") for p in PROTEINS},
    "cc": {p: ("GO:0000021" if p in BINDERS else "GO:0000022") for p in PROTEINS},
}
#: propagated along is_a + part_of + regulates, inside the aspect (the dataset splits by namespace)
PROP = {
    "mf": {p: ({"GO:0000003", "GO:0000002", "GO:0000001"} if p in BINDERS
               else {"GO:0000005", "GO:0000004", "GO:0000001"}) for p in PROTEINS},
    "bp": {p: ({"GO:0000012", "GO:0000010"} if p in BINDERS
               else {"GO:0000013", "GO:0000011", "GO:0000010"}) for p in PROTEINS},
    "cc": {p: ({"GO:0000021", "GO:0000020"} if p in BINDERS
               else {"GO:0000022", "GO:0000021", "GO:0000020"}) for p in PROTEINS},
}
TERMS = {"mf": ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005"],
         "bp": ["GO:0000010", "GO:0000011", "GO:0000012", "GO:0000013"],
         "cc": ["GO:0000020", "GO:0000021", "GO:0000022"]}
#: `term_space` (the "paper" term list): the leaves only, as a `terms.pkl` with a count cut-off would be
PAPER_TERMS = {"mf": ["GO:0000003", "GO:0000005"], "bp": ["GO:0000012", "GO:0000013"],
               "cc": ["GO:0000021", "GO:0000022"]}


def sequence(p: str) -> str:
    """40 residues; binders carry the motif WWWW at position 10, the others CCCC at position 25."""
    s = ["A"] * LEN
    for i in range(4):
        s[(10 if p in BINDERS else 25) + i] = "W" if p in BINDERS else "C"
    return "".join(s)


def _matrix(terms, sets) -> sp.csr_matrix:
    col = {t: i for i, t in enumerate(terms)}
    r, c = [], []
    for i, p in enumerate(PROTEINS):
        for t in sorted(sets[p]):
            r.append(i)
            c.append(col[t])
    return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(PROTEINS), len(terms)))


def hit_table() -> HitTable:
    """Every valid/test protein hits Q00 (binder) and Q01 (non-binder); the true class scores higher."""
    rows = []
    for q in VALID + TEST:
        strong, weak = (150.0, 50.0) if q in BINDERS else (50.0, 150.0)
        rows.append({"query": q, "target": "Q00", "pident": 90.0, "bitscore": strong, "evalue": 1e-30})
        rows.append({"query": q, "target": "Q01", "pident": 40.0, "bitscore": weak, "evalue": 1e-10})
    return HitTable(pl.DataFrame(rows), {"tool": "hand-made", "version": "0", "command": "none"})


def domains() -> SparseView:
    rows, cols = [], []
    for i, p in enumerate(PROTEINS):
        rows += [i, i]
        cols += [0, 2 + (i % 3)] if p in BINDERS else [1, 2 + (i % 3)]
    m = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(PROTEINS), N_DOMAINS))
    return SparseView(PROTEINS, [f"IPR{i:03d}" for i in range(N_DOMAINS)], m)


@register("dataset", "mini_neural")
def build_mini_neural(snapshot=None, **params) -> Dataset:
    """The synthetic three-aspect dataset; `snapshot` is ignored (nothing is downloaded)."""
    release = obo_release_id(OLD, name="go")
    labels, prop, space = {}, {}, {}
    for a, terms in TERMS.items():
        ts = TermSpace(release, np.asarray(terms, dtype=object))
        labels[a] = ProteinTermMatrix(PROTEINS, ts, _matrix(terms, {p: {t} for p, t in DIRECT[a].items()}),
                                      "labels", {"aspect": a})
        prop[a] = ProteinTermMatrix(PROTEINS, ts, _matrix(terms, PROP[a]), "labels", {"aspect": a})
        space[a] = TermSpace(release, np.asarray(PAPER_TERMS[a], dtype=object))
    # the same split is also registered under the aspect names, so that a recipe can ask for a
    # per-aspect split (`split.name: "{aspect}"`) -- which `fit_scope: dataset` must refuse
    fold = ["train"] * 40 + ["valid"] * 10 + ["test"] * 10
    split = Split(np.asarray(PROTEINS, dtype=object), np.asarray(fold, dtype=object),
                  meta={"method": "hand-made", "source": "tests/integration/mini_neural.py"})
    views = {"sequence": {p: sequence(p) for p in PROTEINS}, "hits:diamond": hit_table(),
             "domains": domains()}
    return Dataset("mini_neural", ProteinSet(PROTEINS, views), labels, space, OLD,
                   {"mini": split, "mf": split, "bp": split, "cc": split}, prop,
                   {"paper": "none, synthetic", "source": {"files": {}}})
