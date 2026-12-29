"""All expected values are computed by hand from tests/fixtures/ontology/{old,new}.obo."""
import gzip
import hashlib
import math

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from ontology_conftest import FIX, as_dict, g, matrix
from deepgolab.ontology import Ontology, rebase_map
from deepgolab.types import OntologyMismatch, ProteinTermMatrix, TermSpace


def ids(*n):
    return {g(i) for i in n}


def test_terms_names_alt_obsolete(old):
    assert old.terms.tolist() == [g(i) for i in (1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 20, 21, 22)]
    digest = hashlib.sha256((FIX / "old.obo").read_bytes()).hexdigest()[:8]
    assert old.release_id == f"go:2020-01-01:{digest}"
    assert old.name(g(3)) == "protein binding"
    assert old.name(g(30)) == "obsolete old thing"
    assert old.namespace(g(99)) == "molecular_function"
    assert old.namespaces() == {
        "biological_process": g(10), "cellular_component": g(20), "molecular_function": g(1)
    }
    assert old.resolve(g(99)) == g(2) and old.resolve(g(2)) == g(2)
    assert old.resolve(g(30)) is None and old.resolve(g(77)) is None
    assert old.has(g(30)) and old.has(g(99)) and not old.has(g(77))
    assert old.is_obsolete(g(30)) and not old.is_obsolete(g(2))
    assert old.alt_ids() == {g(99): g(2)}
    assert old.obsolete().to_dicts() == [{"term": g(30), "replaced_by": [g(3)], "consider": []}]
    assert sorted(old.parents(g(5))) == [("is_a", g(4)), ("part_of", g(12))]


def test_closure_and_relations(old):
    assert old.ancestors(g(3)) == ids(3, 2, 1)
    assert old.ancestors(g(5)) == ids(5, 4, 1, 12, 10)
    assert old.ancestors(g(5), reflexive=False) == ids(4, 1, 12, 10)
    assert old.ancestors(g(13)) == ids(13, 10)
    assert old.ancestors(g(15)) == ids(15, 11, 12, 10)
    assert old.ancestors(g(99)) == ids(2, 1)
    assert old.descendants(g(11)) == ids(11, 14, 15)
    assert old.descendants(g(10), reflexive=False) == ids(5, 11, 12, 13, 14, 15)
    with pytest.raises(KeyError):
        old.ancestors(g(30))

    reg = old.with_relations(("is_a", "part_of", "regulates"))
    assert reg.release_id == old.release_id
    assert reg.ancestors(g(13)) == ids(13, 11, 10)
    isa = old.with_relations(("is_a",))
    assert isa.ancestors(g(5)) == ids(5, 4, 1)
    with pytest.raises(ValueError):
        old.with_relations(("is_a", "partof"))

    c = old.closure()
    assert c.shape == (14, 14) and c.dtype == bool
    for i, t in enumerate(old.terms):
        assert set(old.terms[c[i].indices]) == old.ancestors(t)

    pos = {old.terms[j]: k for k, j in enumerate(old.topological_order())}
    for t in old.terms:
        assert all(pos[t] < pos[a] for a in old.ancestors(t, reflexive=False))
    depth = dict(zip(old.terms.tolist(), old.depth().tolist()))
    # longest path: 5 -> 12 -> 10 and 5 -> 4 -> 1 have two edges; 15 -> 11 -> 10 two; 22 -> 21 -> 20 two
    assert [depth[g(i)] for i in (1, 2, 3, 5, 10, 13, 14, 15, 22)] == [0, 1, 2, 2, 0, 1, 2, 2, 2]


def test_gzip_and_date_header(tmp_path):
    p = tmp_path / "x.obo.gz"
    with gzip.open(p, "wt") as f:
        f.write("format-version: 1.2\ndate: 07:03:2011 10:00\ndefault-namespace: hp\n\n"
                "[Term]\nid: HP:1\nname: a\n\n[Term]\nid: HP:2\nname: b\nis_a: HP:1 ! a\n")
    o = Ontology.load(p, name="hp")
    assert o.release_id.startswith("hp:2011-03-07:")
    assert o.ancestors("HP:2") == {"HP:1", "HP:2"} and o.namespace("HP:2") == "hp"


def test_propagate_max(old):
    scores = {"p1": {3: 0.2, 2: 0.9, 5: 0.5, 13: 0.3}, "p2": {15: 0.7, 14: 0.8, 22: 0.4}, "p3": {}}
    out = old.propagate(matrix(old, scores))
    assert out.kind == "scores" and out.terms == old.term_space()
    assert as_dict(out) == {
        "p1": {1: 0.9, 2: 0.9, 3: 0.2, 4: 0.5, 5: 0.5, 10: 0.5, 12: 0.5, 13: 0.3},
        "p2": {10: 0.8, 11: 0.8, 12: 0.7, 14: 0.8, 15: 0.7, 20: 0.4, 21: 0.4, 22: 0.4},
        "p3": {},
    }
    reg = old.with_relations(("is_a", "part_of", "regulates"))
    assert as_dict(reg.propagate(matrix(reg, scores)))["p1"][11] == 0.3


def test_propagate_subset_any_order(old):
    m = matrix(old, {"p": {5: 0.5, 13: 0.3}}, columns=(5, 1, 13))
    out = old.propagate(m)
    assert out.terms == m.terms
    assert as_dict(out) == {"p": {5: 0.5, 1: 0.5, 13: 0.3}}  # 4, 12, 10 are not columns
    full = old.propagate(m, full=True)
    assert full.terms == old.term_space()
    assert as_dict(full) == {"p": {1: 0.5, 4: 0.5, 5: 0.5, 10: 0.5, 12: 0.5, 13: 0.3}}


def test_propagate_refuses_other_release(old, new):
    with pytest.raises(OntologyMismatch):
        new.propagate(matrix(old, {"p": {3: 1.0}}))
    bad = ProteinTermMatrix.from_triples(["p"], TermSpace(old.release_id, [g(99)]), [("p", g(99), 1.0)])
    with pytest.raises(ValueError):
        old.propagate(bad)


def test_information_accretion(old):
    labels = matrix(old, {"A": {3: 1}, "B": {5: 1}, "C": {2: 1, 15: 1}, "D": {14: 1}}, kind="labels")
    # within-namespace propagation: MF annotated A,B,C (N=3), BP annotated C,D (N=2), CC none
    log = math.log2
    ratios = {  # term: (n_t, n_parents)
        1: (3, 3), 2: (2, 3), 3: (1, 2), 4: (1, 3), 5: (1, 1), 10: (2, 2), 11: (2, 2), 12: (1, 2),
        13: (0, 2), 14: (1, 2), 15: (1, 1), 20: (0, 0), 21: (0, 0), 22: (0, 0),
    }
    for pc in (1.0, 0.0):
        want = [
            0.0 if n == d or n + pc == 0 else -log((n + pc) / (d + pc))
            for n, d in (ratios[int(t[3:])] for t in old.terms)
        ]
        np.testing.assert_allclose(old.information_accretion(labels, pseudocount=pc), want, atol=1e-12)
    ia = dict(zip(old.terms.tolist(), old.information_accretion(labels)))
    assert ia[g(4)] == pytest.approx(1.0) and ia[g(13)] == pytest.approx(log(3))
    sub = labels.select_terms([g(i) for i in (15, 4)] + [g(i) for i in (3, 5, 2, 14)])
    got = old.information_accretion(sub)
    assert got.shape == (6,) and got[1] == pytest.approx(ia[g(4)])


NEW_RULES = {
    1: (1, "same"), 2: (2, "same"), 3: (2, "alt_id"), 4: (4, "same"), 5: (6, "replaced_by"),
    10: (10, "same"), 11: (11, "same"), 12: (None, "dropped_ambiguous"), 13: (None, "dropped_ambiguous"),
    14: (None, "dropped_obsolete"), 15: (None, "dropped_missing"), 20: (20, "same"), 21: (21, "same"),
    22: (22, "same"),
}


def test_rebase_table(old, new):
    table = rebase_map(old, new).table
    got = {int(o[3:]): (None if n is None else int(n[3:]), r) for o, n, r in table.iter_rows()}
    assert table.height == 14 and got == NEW_RULES


def test_alt_id_of_an_obsolete_term(old, new):
    # new.obo lists 98 as alt_id of the obsolete term 5 (replaced_by 6)
    assert new.has(g(98)) and new.is_obsolete(g(98)) and new.resolve(g(98)) is None
    assert g(98) not in new.alt_ids()
    assert rebase_map(old, new).lookup(g(98)) == ((g(6),), "replaced_by")


def test_rebase_lift(old, new):
    t = rebase_map(old, new, lift=True).table
    lifted = {int(o[3:]): int(n[3:]) for o, n, r in t.filter(pl.col("rule") == "lifted").iter_rows()}
    # 14 has parents 10 and 11 (10 is implied by 11); 15 lifts past obsolete 12 and keeps only 11
    assert lifted == {12: 10, 13: 10, 14: 11, 15: 11}
    assert t.height == 14 and t["new_term"].null_count() == 0


def test_rebase_apply_merges_with_max(old, new):
    rb = rebase_map(old, new)
    m = matrix(old, {"p": {2: 0.4, 3: 0.6, 5: 0.5, 12: 0.9}, "q": {2: 0.8, 3: 0.1, 15: 0.2}})
    out, report = rb.apply(m)
    assert out.terms == new.term_space()
    assert as_dict(out) == {"p": {2: 0.6, 6: 0.5}, "q": {2: 0.8}}  # not propagated: 1 and 4 absent
    assert report["terms"] == {
        "same": 8, "alt_id": 1, "replaced_by": 1, "lifted": 0, "dropped_obsolete": 1,
        "dropped_ambiguous": 2, "dropped_missing": 1,
    }
    assert report["entries"] == {
        "same": 2, "alt_id": 2, "replaced_by": 1, "lifted": 0, "dropped_obsolete": 0,
        "dropped_ambiguous": 1, "dropped_missing": 1,
    }
    assert report["entries_in"] == 7 and report["entries_out"] == 3
    target = TermSpace(new.release_id, [g(6)])
    out, report = rb.apply(m, target)
    assert as_dict(out) == {"p": {6: 0.5}, "q": {}}
    assert report["not_in_target"] == {"terms": 8 + 1, "entries": 2 + 2}
    with pytest.raises(OntologyMismatch):
        rb.apply(out)


class FakeAnnotations:
    """Stand-in for deepgolab.annotations.AnnotationSet (another work package)."""

    def __init__(self, table, meta):
        self.table, self.meta = table, meta

    @classmethod
    def from_table(cls, table, meta):
        return cls(table, meta)


def test_rebase_annotations(old, new):
    terms = [3, 5, 99, 30, 15, 2, 77]
    table = pa.table({
        "protein": [f"p{i}" for i in range(len(terms))],
        "term": [g(t) for t in terms],
        "aspect": ["F", "F", "F", "F", "P", "", "F"],
    })
    a = FakeAnnotations(table, {"ontology": old.release_id, "source": "x"})
    out, report = rebase_map(old, new).apply_annotations(a)
    assert isinstance(out, FakeAnnotations)
    assert out.meta["ontology"] == new.release_id and out.meta["source"] == "x"
    # 30 (obsolete in both, replaced_by 3, which is now an alt id of 2) -> replaced_by 2; 15 and 77 dropped
    assert out.table["protein"].to_pylist() == ["p0", "p1", "p2", "p3", "p5"]
    assert out.table["term"].to_pylist() == [g(t) for t in (2, 6, 2, 2, 2)]
    assert out.table["aspect"].to_pylist() == ["F", "F", "F", "F", ""]
    assert report["entries"] == {
        "same": 1, "alt_id": 2, "replaced_by": 2, "lifted": 0, "dropped_obsolete": 0,
        "dropped_ambiguous": 0, "dropped_missing": 2,
    }
    assert report["entries_in"] == 7 and report["entries_out"] == 5

    # with lift: 15 -> 11
    out, _ = rebase_map(old, new, lift=True).apply_annotations(a)
    assert out.table["term"].to_pylist() == [g(t) for t in (2, 6, 2, 2, 11, 2)]
    with pytest.raises(OntologyMismatch):
        rebase_map(new, old).apply_annotations(a)


def test_lift_to_several_ancestors(tmp_path):
    head = "format-version: 1.2\ndata-version: {v}\n\n"
    term = "[Term]\nid: X:{i}\nname: t{i}\n{extra}\n"
    a = head.format(v="a") + "".join(
        term.format(i=i, extra=e) for i, e in
        [(1, ""), (2, "is_a: X:1\n"), (3, "is_a: X:1\n"), (4, "is_a: X:2\nis_a: X:3\n")]
    )
    b = head.format(v="b") + "".join(
        term.format(i=i, extra=e) for i, e in [(1, ""), (2, "is_a: X:1\n"), (3, "is_a: X:1\n")]
    )
    (tmp_path / "a.obo").write_text(a)
    (tmp_path / "b.obo").write_text(b)
    old, new = Ontology.load(tmp_path / "a.obo", name="x"), Ontology.load(tmp_path / "b.obo", name="x")
    rb = rebase_map(old, new, lift=True)
    assert rb.lookup("X:4") == (("X:2", "X:3"), "lifted")
    m = ProteinTermMatrix.from_triples(["p"], old.term_space(), [("p", "X:4", 0.5), ("p", "X:2", 0.7)])
    out, report = rb.apply(m)
    assert {t: round(v, 6) for _, t, v in out.triples()} == {"X:2": 0.7, "X:3": 0.5}
    assert report["entries"]["lifted"] == 1 and report["entries_out"] == 2
