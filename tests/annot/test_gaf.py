"""GAF reader. Every expected value is read off the fixture files by hand.

Fixtures: tests/fixtures/annot/gaf20.gaf, gaf21.gaf, gaf22.gaf.gz (built by hand; the rows are
listed in the test docstrings). Dates are compared as `datetime.date`, taxon as int.
"""
from __future__ import annotations

import datetime as dt

import pytest
from deepgolab.annotations import AnnotationSet


def rows(a: AnnotationSet) -> list[tuple]:
    t = a.table
    return list(
        zip(
            t.column("protein").to_pylist(),
            t.column("term").to_pylist(),
            t.column("aspect").to_pylist(),
            t.column("evidence").to_pylist(),
            t.column("qualifier").to_pylist(),
            t.column("date").to_pylist(),
            t.column("taxon").to_pylist(),
            t.column("assigned_by").to_pylist(),
        )
    )


def test_gaf20_columns_and_db_filter(fixtures):
    """gaf20.gaf has 7 data rows, of which 6 have DB == UniProtKB and one is an RGD row."""
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None)
    assert len(a) == 7
    r = rows(a)
    assert r[0] == (
        "P11111", "GO:0005515", "F", "IPI", "", dt.date(2015, 1, 1), 9606, "UniProt",
    )
    assert r[1] == r[0]  # the fixture repeats row 1 verbatim
    assert r[2][1:5] == ("GO:0006915", "P", "IMP", "NOT")
    assert r[3][1] == "GO:0045309"  # alt id, still verbatim at read time
    assert r[4][4] == "contributes_to"
    assert r[6][0] == "R00001"
    assert r[6][6] == 10116

    only_up = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db="UniProtKB")
    assert len(only_up) == 6
    assert "R00001" not in only_up.proteins().tolist()

    assert a.meta["header"] == {
        "gaf-version": "2.0",
        "date-generated": "2015-01-02",
        "go-version": "http://purl.obolibrary.org/obo/go/releases/2015-01-01/go.owl",
    }
    assert a.meta["date"] == "2015-01-02"
    assert a.meta["n_skipped_lines"] == 0


def test_gaf21_generated_header_and_bad_date(fixtures):
    """gaf21.gaf uses the old `!Generated:` header and has one unparsable date."""
    a = AnnotationSet.read_gaf(fixtures / "gaf21.gaf")
    assert len(a) == 3
    assert a.meta["header"]["gaf-version"] == "2.1"
    assert a.meta["header"]["date-generated"] == "2021-12-01"
    r = rows(a)
    assert r[0][1:4] == ("GO:0042802", "F", "EXP")
    assert r[1][4] == "NOT|colocalizes_with"
    assert r[2][5] is None  # "notadate"


def test_gaf22_gzip_and_multi_taxon(fixtures):
    """gaf22.gaf.gz is gzipped; row 3 has `taxon:9606|taxon:10090` (only the first is kept)."""
    a = AnnotationSet.read_gaf(fixtures / "gaf22.gaf.gz")
    assert len(a) == 4
    r = rows(a)
    assert r[0][4] == "enables"
    assert r[1][4] == "NOT|involved_in"
    assert r[2] == (
        "P44444", "GO:0005622", "C", "HDA", "located_in", dt.date(2023, 4, 4), 9606, "UniProt",
    )
    assert a.meta["header"]["gaf-version"] == "2.2"


def test_filter_evidence_qualifier_taxon_date(fixtures):
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None)

    # default: NOT rows go, everything else stays -> 7 - 1 = 6
    assert len(a.filter()) == 6
    # NOT|involved_in in the 2.2 file must also be removed (substring match on '|' tokens)
    g22 = AnnotationSet.read_gaf(fixtures / "gaf22.gaf.gz")
    assert len(g22.filter()) == 3

    # IDA rows of gaf20: P11111/GO:0045309, P22222/GO:0006917, R00001/GO:0005737
    ida = a.filter(evidence=("IDA",), exclude_qualifiers=())
    assert sorted(ida.table.column("term").to_pylist()) == [
        "GO:0005737", "GO:0006917", "GO:0045309",
    ]

    # taxon 9606 rows: the four P11111 rows
    assert len(a.filter(taxa=[9606], exclude_qualifiers=())) == 4
    # proteins
    assert len(a.filter(proteins=["P22222"], exclude_qualifiers=())) == 2
    # dates: rows before 2017-01-01 are the three 2015/2016 rows
    assert len(a.filter(before="2017-01-01", exclude_qualifiers=())) == 3
    assert len(a.filter(on_or_after="2018-01-01", exclude_qualifiers=())) == 3
    # exclude_terms
    assert len(a.filter(exclude_terms=["GO:0005515"], exclude_qualifiers=())) == 5
    # the filter chain is recorded
    assert len(a.filter(taxa=[9606]).meta["filters"]) == 1


def test_null_date_rows_are_dropped_by_a_date_filter(fixtures):
    a = AnnotationSet.read_gaf(fixtures / "gaf21.gaf")
    assert len(a.filter(before="2030-01-01", exclude_qualifiers=())) == 2  # the bad-date row goes


def test_resolve_terms(fixtures, ontology):
    """GO:0045309 is an alt id of GO:0005515; GO:0006917 is obsolete; both are in gaf20.gaf."""
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None)
    b, report = a.resolve_terms(ontology)
    assert report["n_rows_in"] == 7
    assert report["n_dropped"] == 1  # GO:0006917
    assert report["n_renamed"] == 1  # GO:0045309 -> GO:0005515
    assert report["dropped_terms_top"] == {"GO:0006917": 1}
    assert len(b) == 6
    assert b.table.column("term").to_pylist().count("GO:0005515") == 3
    assert b.meta["ontology"] == ontology.release_id


def test_counts_helper(fixtures):
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None)
    d = dict(zip(a.counts("evidence")["evidence"], a.counts("evidence")["n"]))
    assert d == {"IPI": 2, "IMP": 1, "IDA": 3, "IEA": 1}


def test_save_load_roundtrip(fixtures, tmp_path):
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None)
    a.save(tmp_path / "x")
    b = AnnotationSet.load(tmp_path / "x")
    assert b.table.equals(a.table)
    assert b.meta["source"] == a.meta["source"]
    assert b.meta["header"]["gaf-version"] == "2.0"


def test_from_table(fixtures):
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None)
    b = AnnotationSet.from_table(a.table, {"source": "x"})
    assert len(b) == len(a)
    assert b.meta["source"] == "x"


def test_to_labels_direct_and_propagated(fixtures, ontology):
    """P11111 has GO:0005515 (direct) -> propagated also GO:0005488 and GO:0003674."""
    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None).filter()
    a, _ = a.resolve_terms(ontology)
    flat = a.to_labels(ontology, proteins=["P11111"], propagate=False)
    assert {t for _, t, _ in flat.triples()} == {"GO:0005515"}
    prop = a.to_labels(ontology, proteins=["P11111"], propagate=True)
    assert {t for _, t, _ in prop.triples()} == {
        "GO:0005515", "GO:0005488", "GO:0003674",
    }
    assert prop.kind == "labels"
    # an unknown protein becomes an all-zero row
    z = a.to_labels(ontology, proteins=["P11111", "NOPE"], propagate=False)
    assert z.matrix[1].nnz == 0


def test_to_labels_restricted_term_space(fixtures, ontology):
    from deepgolab.types import TermSpace

    a = AnnotationSet.read_gaf(fixtures / "gaf20.gaf", db=None).filter()
    a, _ = a.resolve_terms(ontology)
    ts = TermSpace(ontology.release_id, ["GO:0003674", "GO:0005488"])
    m = a.to_labels(ontology, proteins=["P11111"], propagate=True, terms=ts)
    assert m.shape == (1, 2)
    assert m.matrix.toarray().tolist() == [[1.0, 1.0]]


@pytest.mark.parametrize("name", ["gaf20.gaf", "gaf21.gaf", "gaf22.gaf.gz"])
def test_every_row_has_every_column(fixtures, name):
    a = AnnotationSet.read_gaf(fixtures / name, db=None)
    for col in ("protein", "term", "aspect", "evidence", "qualifier", "assigned_by"):
        assert a.table.column(col).null_count == 0


def test_header_only_file(fixtures, ontology):
    """A GAF with no data rows must give an empty, well-typed table everywhere."""
    a = AnnotationSet.read_gaf(fixtures / "empty.gaf")
    assert len(a) == 0
    assert a.proteins().tolist() == []
    assert a.meta["header"]["gaf-version"] == "2.2"
    assert len(a.filter(evidence=("IDA",))) == 0
    b, report = a.resolve_terms(ontology)
    assert report == {
        "n_rows_in": 0, "n_rows_out": 0, "n_renamed": 0, "n_dropped": 0, "dropped_terms_top": {},
    }
    assert b.to_labels(ontology).shape == (0, len(ontology.terms))
    assert a.counts("evidence").height == 0
