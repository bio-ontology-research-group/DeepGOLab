"""CAFA time split: NK / LK / PK targets and the ground-truth matrices.

Fixtures tests/fixtures/annot/split_t0.gaf and split_t1.gaf are hand-made so that every case
occurs exactly once. With the stub ontology

    F: GO:0003674 < GO:0005488 < GO:0005515 < GO:0042802 ;  GO:0003674 < GO:0003824 < GO:0004672
    P: GO:0008150 < GO:0009987 < GO:0006915 ;               GO:0008150 < GO:0008152
    C: GO:0005575 < GO:0005622 < GO:0005737
    GO:0045309 is an alt id of GO:0005515

and the default experimental evidence codes, the propagated annotations are

    protein  t0 (propagated)                              t1 (propagated)
    PK1      0005488 0003674                              + 0005515
    LK1      0008152 0008150                              + 0004672 0003824 0003674
    REN      0005515 0005488 0003674 (via the alt id)     same terms, primary id
    REP      0042802 0005515 0005488 0003674              same terms, parent stated explicitly
    NK1      -                                            0006915 0009987 0008150
    NK2      - (its t0 row is IEA, not experimental)      0004672 0003824 0003674
    NK3      - (its t0 row is NOT-qualified)              0004672 0003824 0003674

so the targets are: F -> PK1 (PK), LK1 (LK), NK2 (NK), NK3 (NK); P -> NK1 (NK); C -> none.
REN and REP gain nothing: a renamed or re-parented term is not new.
"""
from __future__ import annotations

import numpy as np
from deepgolab.annotations import (
    AnnotationSet,
    time_split_ground_truth,
    time_split_targets,
)


def test_targets_table(fixtures, ontology):
    t0 = AnnotationSet.read_gaf(fixtures / "split_t0.gaf")
    t1 = AnnotationSet.read_gaf(fixtures / "split_t1.gaf")
    df = time_split_targets(t0, t1, ontology)
    got = {(r["aspect"], r["protein"]): (r["knowledge"], r["n_new_terms"], r["n_known_terms"])
           for r in df.to_dicts()}
    assert got == {
        ("F", "PK1"): ("PK", 1, 2),
        ("F", "LK1"): ("LK", 3, 0),
        ("F", "NK2"): ("NK", 3, 0),
        ("F", "NK3"): ("NK", 3, 0),
        ("P", "NK1"): ("NK", 3, 0),
    }
    assert "REN" not in df["protein"].to_list()  # renamed term is not new
    assert "REP" not in df["protein"].to_list()  # explicitly stated parent is not new
    assert df.columns == ["protein", "aspect", "knowledge", "n_new_terms", "n_known_terms"]


def test_ground_truth_matrices(fixtures, ontology):
    t0 = AnnotationSet.read_gaf(fixtures / "split_t0.gaf")
    t1 = AnnotationSet.read_gaf(fixtures / "split_t1.gaf")
    res = time_split_ground_truth(t0, t1, ontology)

    f = res["F"]
    assert f["truth"].proteins.tolist() == ["LK1", "NK2", "NK3", "PK1"]
    # the F terms of the stub, in the order of ontology.term_space()
    assert f["truth"].terms.terms.tolist() == [
        "GO:0003674", "GO:0003824", "GO:0004672", "GO:0005488", "GO:0005515", "GO:0042802",
    ]
    truth = {p: sorted(t for _, t, _ in f["truth"].select_proteins([p]).triples())
             for p in f["truth"].proteins.tolist()}
    assert truth["PK1"] == ["GO:0005515"]                     # only the new term
    assert truth["LK1"] == ["GO:0003674", "GO:0003824", "GO:0004672"]
    assert truth["NK2"] == ["GO:0003674", "GO:0003824", "GO:0004672"]
    known = {p: sorted(t for _, t, _ in f["known"].select_proteins([p]).triples())
             for p in f["known"].proteins.tolist()}
    assert known["PK1"] == ["GO:0003674", "GO:0005488"]       # implied at t0
    assert known["LK1"] == []                                  # nothing known in F
    assert f["truth"].kind == "labels"
    assert f["truth"].terms.ontology == ontology.release_id

    p = res["P"]
    assert p["truth"].proteins.tolist() == ["NK1"]
    assert sorted(t for _, t, _ in p["truth"].triples()) == [
        "GO:0006915", "GO:0008150", "GO:0009987",
    ]
    assert res["C"]["targets"].height == 0
    assert res["C"]["truth"].shape == (0, 3)


def test_known_and_truth_are_disjoint(fixtures, ontology):
    t0 = AnnotationSet.read_gaf(fixtures / "split_t0.gaf")
    t1 = AnnotationSet.read_gaf(fixtures / "split_t1.gaf")
    for aspect, r in time_split_ground_truth(t0, t1, ontology).items():
        overlap = r["truth"].matrix.multiply(r["known"].matrix)
        assert overlap.nnz == 0, aspect


def test_exclude_roots(fixtures, ontology):
    t0 = AnnotationSet.read_gaf(fixtures / "split_t0.gaf")
    t1 = AnnotationSet.read_gaf(fixtures / "split_t1.gaf")
    res = time_split_ground_truth(t0, t1, ontology, exclude_roots=True)
    assert "GO:0003674" not in res["F"]["truth"].terms.terms.tolist()
    # NK2 loses the root from its ground truth: 3 -> 2 new terms
    row = res["F"]["targets"].filter(res["F"]["targets"]["protein"] == "NK2")
    assert row["n_new_terms"].to_list() == [2]


def test_evidence_set_changes_the_classes(fixtures, ontology):
    """With evidence=None every code counts, so NK2's IEA annotation at t0 makes it PK in F."""
    t0 = AnnotationSet.read_gaf(fixtures / "split_t0.gaf")
    t1 = AnnotationSet.read_gaf(fixtures / "split_t1.gaf")
    df = time_split_targets(t0, t1, ontology, evidence=None)
    k = {(r["aspect"], r["protein"]): r["knowledge"] for r in df.to_dicts()}
    assert k[("F", "NK2")] == "PK"
    # NK3's only t0 row is NOT-qualified and is dropped whatever the evidence set is
    assert k[("F", "NK3")] == "NK"


def test_empty_split(fixtures, ontology):
    t0 = AnnotationSet.read_gaf(fixtures / "split_t1.gaf")
    df = time_split_targets(t0, t0, ontology)
    assert df.height == 0
    assert df.columns == ["protein", "aspect", "knowledge", "n_new_terms", "n_known_terms"]


def test_targets_match_a_direct_recomputation(fixtures, ontology):
    """Recompute the F targets with plain python sets, independently of the matrix code."""
    from deepgolab.annotations import EXPERIMENTAL

    def propagated(name):
        a = AnnotationSet.read_gaf(fixtures / name).filter(evidence=EXPERIMENTAL)
        a, _ = a.resolve_terms(ontology)
        out: dict[str, set[str]] = {}
        for p, t in zip(a.table.column("protein").to_pylist(), a.table.column("term").to_pylist()):
            if ontology.namespace(t) == "molecular_function":
                out.setdefault(p, set()).update(ontology.ancestors(t))
        return out

    p0, p1 = propagated("split_t0.gaf"), propagated("split_t1.gaf")
    expected = {p: p1[p] - p0.get(p, set()) for p in p1 if p1[p] - p0.get(p, set())}
    res = time_split_ground_truth(
        AnnotationSet.read_gaf(fixtures / "split_t0.gaf"),
        AnnotationSet.read_gaf(fixtures / "split_t1.gaf"),
        ontology,
    )["F"]
    got = {p: {t for _, t, _ in res["truth"].select_proteins([p]).triples()}
           for p in res["truth"].proteins.tolist()}
    assert got == expected
    assert np.array_equal(
        np.sort(res["truth"].proteins.astype(str)), np.sort(np.array(sorted(expected)))
    )
