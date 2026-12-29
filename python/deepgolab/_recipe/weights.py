"""Per-term weights for the evaluations: CAFA information accretion and DeepGO information content.

``deepgolab.metrics.deepgo_eval`` takes DeepGO's information *content* through its ``ia=`` argument but
cannot compute it, because it depends on the annotation sets the caller chooses (their scripts use the
training **and** the test annotations).  This module is that caller-side helper.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from deepgolab.types import ProteinTermMatrix, TermSpace


def term_counts(matrices: Sequence[ProteinTermMatrix], terms: TermSpace) -> np.ndarray:
    """Number of proteins annotated with each term of ``terms``, summed over the given matrices.

    Each matrix contributes each protein at most once per term (the matrices are 0/1 label matrices),
    which reproduces ``Counter.update(set_of_terms)`` of ``utils.Ontology.calculate_ic``.
    """
    out = np.zeros(len(terms), dtype=np.int64)
    index = terms.index()
    for m in matrices:
        terms.check_same_release(m.terms)
        cols = np.array([index.get(t, -1) for t in m.terms.terms.tolist()], dtype=np.int64)
        per_term = np.diff(m.matrix.tocsc().indptr)  # non-zero entries per column = annotated proteins
        ok = cols >= 0
        np.add.at(out, cols[ok], per_term[ok])
    return out


def deepgo_information_content(
    ontology: Any, matrices: Sequence[ProteinTermMatrix], terms: TermSpace
) -> tuple[np.ndarray, dict[str, Any]]:
    """``ic(t) = log2( min_{p in parents(t)} count(p) / count(t) )`` -- DeepGO's ``calculate_ic``.

    Counts come from the *propagated* annotation sets in ``matrices``.  A term that is not annotated at
    all gets 0 (``get_ic`` returns 0.0 for a missing key), a term without parents gets 0 (their
    ``min_n = n``).  Parents are the direct parents along ``ontology.relations``; the DeepGO code puts
    the target of every ``relationship:`` line into its ``is_a`` list, so load the ontology with
    ``recipe.DEEPGO_RELATIONS`` to reproduce it.

    Returns the array over ``terms`` and a report.  A parent with count 0 under an annotated child
    cannot happen with properly propagated annotations; their code would raise ``ValueError: math domain
    error``.  We set such a term's IC to 0 and count the cases in the report instead.
    """
    counts = term_counts(matrices, terms)
    return deepgo_ic_from_counts(ontology, terms, dict(zip(terms.terms, counts)))


def deepgo_ic_from_counts(ontology: Any, terms: TermSpace, counts: dict[str, int]):
    """Project counts onto evaluation terms while retaining parents from other namespaces."""
    names = terms.terms.tolist()
    relations = set(getattr(ontology, "relations", ("is_a",)))
    ic = np.zeros(len(names), dtype=np.float64)
    n_zero_parent = 0
    n_no_parent = 0
    for i, t in enumerate(names):
        n = counts.get(t, 0)
        if n == 0:
            continue
        parents = [p for rel, p in ontology.parents(t) if rel in relations]
        pc = [counts[p] for p in parents if p in counts]
        if not pc:
            n_no_parent += 1
            continue  # ic = log2(n / n) = 0
        min_n = min(pc)
        if min_n <= 0:
            n_zero_parent += 1
            continue
        ic[i] = float(np.log2(min_n / n))
    report = {
        "kind": "deepgo_ic",
        "n_terms": len(names),
        "n_annotated": sum(1 for t in names if counts.get(t, 0) > 0),
        "n_terms_without_parents": n_no_parent,
        "n_terms_with_unannotated_parent": n_zero_parent,
        "max_ic": float(ic.max()) if len(ic) else 0.0,
        "relations": sorted(relations),
    }
    return ic, report


def information_accretion(
    ontology: Any, labels: ProteinTermMatrix, terms: TermSpace
) -> tuple[np.ndarray, dict[str, Any]]:
    """CAFA information accretion of ``labels`` (``Ontology.information_accretion``), over ``terms``."""
    terms.check_same_release(labels.terms)
    ia = np.asarray(ontology.information_accretion(labels), dtype=np.float64)
    if len(ia) != len(labels.terms):
        raise ValueError("information_accretion returned one value per column of `labels`")
    index = {t: i for i, t in enumerate(labels.terms.terms.tolist())}
    out = np.array([ia[index[t]] if t in index else 0.0 for t in terms.terms.tolist()], dtype=np.float64)
    report = {
        "kind": "information_accretion",
        "n_terms": len(terms),
        "n_positive": int((out > 0).sum()),
        "max_ia": float(out.max()) if len(out) else 0.0,
    }
    return out, report


def cafa2_eia(
    ontology: Any, labels: ProteinTermMatrix, terms: TermSpace
) -> tuple[np.ndarray, dict[str, Any]]:
    """Empirical information accretion of the CAFA2/CAFA3 MATLAB assessment (``pfp_eia.m``).

    Source: github.com/yuxjiang/CAFA2.  For a term ``t`` annotated by at least one protein,
    ``eia(t) = -ln((n_t + 1) / (n_par(t) + 1))``: ``n_t`` is the number of proteins annotated with ``t`` and
    ``n_par(t)`` the number annotated with *all* direct parents of ``t`` that some protein is annotated with;
    the ``+ 1`` is the all-ones row ``pfp_eia`` appends.  A term that no protein has gets 0
    (``eia = zeros(1, m)``).  The natural logarithm is the MATLAB code's; CAFA-evaluator's ``ia.py`` uses
    log2 and gives a never-annotated term a positive value (see ``Ontology.information_accretion``).
    ``labels`` must be propagated; parents are the direct parents along ``ontology.relations`` inside the
    term's namespace.
    """
    terms.check_same_release(labels.terms)
    m = labels.matrix.tocsc()
    names = labels.terms.terms.tolist()
    index = {t: i for i, t in enumerate(names)}
    n_t = np.diff(m.indptr).astype(np.int64)
    relations = set(getattr(ontology, "relations", ("is_a", "part_of")))
    eia = np.zeros(len(names), dtype=np.float64)
    n_multi = 0
    for i, t in enumerate(names):
        if n_t[i] == 0:
            continue
        ns = ontology.namespace(t)
        par = [index[p] for rel, p in ontology.parents(t)
               if rel in relations and p in index and n_t[index[p]] > 0 and ontology.namespace(p) == ns]
        if not par:
            support = labels.matrix.shape[0]  # every protein (propagated labels: a root has n_t = all)
        elif len(par) == 1:
            support = n_t[par[0]]
        else:
            n_multi += 1
            both = m[:, par[0]]
            for j in par[1:]:
                both = both.multiply(m[:, j])
            support = both.nnz
        eia[i] = -np.log((n_t[i] + 1.0) / (support + 1.0))
    pos = {t: i for i, t in enumerate(names)}
    out = np.array([eia[pos[t]] if t in pos else 0.0 for t in terms.terms.tolist()], dtype=np.float64)
    rep = {"kind": "cafa_eia", "n_terms": len(terms), "n_positive": int((out > 0).sum()),
           "n_terms_with_several_parents": n_multi, "max_eia": float(out.max()) if len(out) else 0.0}
    return out, rep
