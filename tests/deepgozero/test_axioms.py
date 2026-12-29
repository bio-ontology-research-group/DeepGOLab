"""Reader of normalised EL axioms (go.norm format of DeepGOZero).  Expected arrays are written out by hand."""
import gzip

import numpy as np
import pytest
from deepgolab.axioms import read_axioms
from deepgolab.types import OntologyMismatch, TermSpace

REL = "toy:2021-11-16:abcd1234"
TERMS = TermSpace(REL, np.array(["GO:0000001", "GO:0000002", "GO:0000003"], dtype=object))

NORM = """\
GO_0000001 SubClassOf GO_0000002
GO_0000001 and GO_0000002 SubClassOf GO_0000003
RO_0002211 some GO_0000003 SubClassOf GO_0000009
GO_0000009 SubClassOf BFO_0000050 some GO_0000001
GO_0000001 SubClassOf owl:Thing
GO_0000007 SubClassOf GO_0000002
GO_0000009 SubClassOf RO_0002211 some GO_0000007
DisjointClasses(GO_0000001 GO_0000002)
(GO_0000001 or GO_0000002) SubClassOf GO_0000003
"""


class Stub:
    """Stand-in for deepgolab.ontology.Ontology: only `release_id` and `has`."""

    def __init__(self, release, known):
        self.release_id, self.known = release, set(known)

    def has(self, t):
        return t in self.known


def write(tmp_path, text, name="go.norm"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_ids_and_order(tmp_path):
    ax = read_axioms(write(tmp_path, NORM), TERMS)
    # term-space classes keep ids 0..2; other classes follow by first appearance:
    # GO:0000009 (line 3 'D' of nf3), then GO:0000007 (line 6)
    assert ax.classes == ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000009", "GO:0000007"]
    assert ax.n_terms == 3 and ax.n_extra == 2 and ax.n_classes == 5
    # relations in order of first appearance
    assert ax.relations == ["RO:0002211", "BFO:0000050"]
    np.testing.assert_array_equal(ax.nf1, [[0, 1], [4, 1]])           # A<=B ; X<=B
    np.testing.assert_array_equal(ax.nf2, [[0, 1, 2]])                 # A & B <= C
    np.testing.assert_array_equal(ax.nf3, [[0, 2, 3]])                 # R some C <= D  (r, c, d)
    np.testing.assert_array_equal(ax.nf4, [[3, 1, 0], [3, 0, 4]])      # D <= S some A ; D <= R some X  (c, r, d)
    # skipped: owl:Thing line, DisjointClasses line, 'or' expression
    assert ax.skipped == 3
    assert ax.release == REL


def test_gz_and_uri_forms(tmp_path):
    uri = ("<http://purl.obolibrary.org/obo/GO_0000001> SubClassOf <http://purl.obolibrary.org/obo/GO_0000002>\n")
    p = tmp_path / "x.norm.gz"
    with gzip.open(p, "wt") as f:
        f.write(uri)
    ax = read_axioms(p, TERMS)
    np.testing.assert_array_equal(ax.nf1, [[0, 1]])


def test_empty_forms_have_right_shape(tmp_path):
    ax = read_axioms(write(tmp_path, "GO_0000001 SubClassOf GO_0000002\n"), TERMS)
    assert ax.nf2.shape == (0, 3) and ax.nf3.shape == (0, 3) and ax.nf4.shape == (0, 3)
    assert ax.relations == []


def test_release_mismatch_raises(tmp_path):
    p = write(tmp_path, NORM)
    with pytest.raises(OntologyMismatch):
        read_axioms(p, TERMS, release="toy:2020-01-01:ffffffff")
    with pytest.raises(OntologyMismatch):
        read_axioms(p, TERMS, ontology=Stub("toy:2020-01-01:ffffffff", []))


def test_ontology_class_check(tmp_path):
    p = write(tmp_path, NORM)
    onto = Stub(REL, ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000009"])  # GO:0000007 unknown
    with pytest.raises(OntologyMismatch, match="1 of 2 classes"):
        read_axioms(p, TERMS, ontology=onto)
    ax = read_axioms(p, TERMS, ontology=onto, max_unknown_fraction=0.5)
    assert ax.meta["unknown_classes"] == 1
    ok = Stub(REL, ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000009", "GO:0000007"])
    assert read_axioms(p, TERMS, ontology=ok).meta["unknown_classes"] == 0


def test_disjointness_is_nf2_with_the_class_nothing(tmp_path):
    # go.norm writes disjointness as `C and D SubClassOf Nothing`; the authors' reader (load_normal_forms) makes
    # `Nothing` an ordinary extra class, so it gets id 3 here and the axiom is an NF2 row (0, 1, 3).
    ax = read_axioms(write(tmp_path, "GO_0000001 and GO_0000002 SubClassOf Nothing\n"), TERMS)
    assert ax.classes == ["GO:0000001", "GO:0000002", "GO:0000003", "Nothing"]
    np.testing.assert_array_equal(ax.nf2, [[0, 1, 3]])
    # ... and it is not counted as a class the ontology does not know
    ax = read_axioms(write(tmp_path, "GO_0000001 and GO_0000002 SubClassOf Nothing\n"), TERMS,
                     ontology=Stub(REL, {"GO:0000001", "GO:0000002", "GO:0000003"}))
    assert ax.meta["unknown_classes"] == 0


def test_environment_variable_and_sha256(tmp_path, monkeypatch):
    import hashlib

    p = write(tmp_path, "GO_0000001 SubClassOf GO_0000002\n")
    monkeypatch.setenv("PF_TEST_ROOT", str(tmp_path))
    digest = hashlib.sha256(p.read_bytes()).hexdigest()   # sha256 of the file written above
    ax = read_axioms("$PF_TEST_ROOT/go.norm", TERMS, sha256=digest)
    np.testing.assert_array_equal(ax.nf1, [[0, 1]])
    with pytest.raises(ValueError, match="sha256"):
        read_axioms("$PF_TEST_ROOT/go.norm", TERMS, sha256="0" * 64)
