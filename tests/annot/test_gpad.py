"""GPAD 1.1 / 2.0 reader. Expected values read off tests/fixtures/annot/gpad*.gpad by hand.

The ECO -> GAF evidence codes come from the vendored published mapping
(crates/pf-annot/data/gaf-eco-mapping-derived.txt):
ECO:0000353 = IPI, ECO:0000315 = IMP, ECO:0000501 = IEA, ECO:0000314 = IDA,
ECO:0000305 = IC, ECO:0000304 = TAS.
"""
from __future__ import annotations

import datetime as dt

from deepgolab.annotations import AnnotationSet


def test_gpad11(fixtures):
    a = AnnotationSet.read_gpad(fixtures / "gpad11.gpad")
    t = a.table
    assert t.num_rows == 3
    assert t.column("protein").to_pylist() == ["P11111", "P11111", "P22222"]
    assert t.column("term").to_pylist() == ["GO:0005515", "GO:0006915", "GO:0004672"]
    # row 1 carries go_evidence=IPI in column 12; rows 2 and 3 only an ECO id
    assert t.column("evidence").to_pylist() == ["IPI", "IMP", "IEA"]
    assert t.column("qualifier").to_pylist() == ["enables", "NOT|involved_in", "enables"]
    assert t.column("date").to_pylist() == [
        dt.date(2015, 1, 1), dt.date(2016, 2, 2), dt.date(2018, 4, 4),
    ]
    # GPAD has no aspect column and no gene-product taxon
    assert t.column("aspect").to_pylist() == ["", "", ""]
    assert t.column("taxon").null_count == 3
    assert a.meta["header"]["gpad-version"] == "1.1"


def test_gpad20_with_gpi(fixtures):
    a = AnnotationSet.read_gpad(fixtures / "gpad20.gpad", gpi=fixtures / "gpi20.gpi")
    t = a.table
    assert t.num_rows == 3
    assert t.column("protein").to_pylist() == ["P11111", "P11111", "P33333"]
    # RO:0002327 = enables, RO:0002331 = involved_in, BFO:0000050 = part_of
    assert t.column("qualifier").to_pylist() == ["enables", "NOT|involved_in", "part_of"]
    assert t.column("evidence").to_pylist() == ["IDA", "IC", "TAS"]
    assert t.column("date").to_pylist() == [
        dt.date(2015, 1, 1), dt.date(2016, 2, 2), dt.date(2021, 11, 11),
    ]
    # the taxon comes from the GPI file
    assert t.column("taxon").to_pylist() == [9606, 9606, 10090]


def test_gpad20_without_gpi_has_no_taxon(fixtures):
    a = AnnotationSet.read_gpad(fixtures / "gpad20.gpad")
    assert a.table.column("taxon").null_count == 3


def test_aspect_filled_from_ontology(fixtures, ontology):
    a = AnnotationSet.read_gpad(fixtures / "gpad20.gpad", ontology=ontology)
    # GO:0005515 -> F, GO:0006915 -> P, GO:0008152 -> P (stub namespaces)
    assert a.table.column("aspect").to_pylist() == ["F", "P", "P"]
    assert a.meta["ontology"] == ontology.release_id


def test_not_filter_on_gpad(fixtures):
    a = AnnotationSet.read_gpad(fixtures / "gpad11.gpad")
    assert len(a.filter()) == 2


def test_gpad_labels_match_gaf_labels(fixtures, ontology):
    """gpad11.gpad holds the same three annotations as the first rows of gaf20.gaf, so the
    propagated label matrices over P11111/P22222 must be identical."""
    g = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db="UniProtKB", ontology=ontology)
    g = g.filter(proteins=["P11111", "P22222"], evidence=("IPI", "IMP", "IEA"))
    p = AnnotationSet.read_gpad(fixtures / "gpad11.gpad", ontology=ontology).filter()
    ids = ["P11111", "P22222"]
    mg = g.to_labels(ontology, proteins=ids).matrix.toarray()
    mp = p.to_labels(ontology, proteins=ids).matrix.toarray()
    assert (mg == mp).all()
