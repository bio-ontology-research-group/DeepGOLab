"""UniProtKB flat-file reader, on five real Swiss-Prot entries.

Fixture: tests/fixtures/annot/swissprot5.dat.gz = the concatenation of
https://rest.uniprot.org/uniprotkb/{P62593,P0A7G6,Q9Y5J3,P0A786,P9WNK5}.txt
downloaded on 2026-12-25 (entry versions 157/169/219/172/61).

Every expected value below was read out of that file with plain shell commands:
  ids, accessions, dates, taxa:  `zcat ... | grep -E '^(ID|AC|DT|OX)'`
  GO rows per entry:             `zcat ... | awk '/^ID /{id=$2} /^DR   GO;/{c[id]++} ...'`
  sequence length and SHA-1:     joining the SQ block and hashing it in python
"""
from __future__ import annotations

import datetime as dt

import pytest
from deepgolab.annotations import AnnotationSet, ProteinTable, match_proteins

ENTRIES = [
    # accession, entry_name, n_secondary, taxon, len(seq), sha1(seq), n_GO_rows
    ("P62593", "BLAT_ECOLX", 2, 562, 286, "7c356bb40ddc6627c5748675c42fad7955048c3b", 3),
    ("P0A7G6", "RECA_ECOLI", 3, 83333, 353, "831494e9bf307fd6e348141d1a7f038a4307188d", 18),
    ("Q9Y5J3", "HEY1_HUMAN", 4, 9606, 304, "73390312daea9efbe771b721df5b18ed660b1484", 39),
    ("P0A786", "PYRB_ECOLI", 4, 83333, 311, "30e276277b2bd983733ee0149c4640a5c29db91b", 10),
    ("P9WNK5", "ESXB_MYCTU", 3, 83332, 100, "be607806f347106ec9abdb64e0fa2845ddb26071", 6),
]


@pytest.fixture
def swissprot(fixtures):
    return AnnotationSet.read_uniprot_dat(fixtures / "swissprot5.dat.gz")


def test_protein_table(swissprot):
    _, p = swissprot
    assert len(p) == 5
    t = p.table
    assert t.column("accession").to_pylist() == [e[0] for e in ENTRIES]
    assert t.column("entry_name").to_pylist() == [e[1] for e in ENTRIES]
    assert [len(x) for x in t.column("secondary_accessions").to_pylist()] == [e[2] for e in ENTRIES]
    assert t.column("taxon").to_pylist() == [e[3] for e in ENTRIES]
    assert [len(s) for s in t.column("sequence").to_pylist()] == [e[4] for e in ENTRIES]
    assert t.column("seq_sha1").to_pylist() == [e[5] for e in ENTRIES]
    # AC   P62593; P00810; Q47313;
    assert t.column("secondary_accessions").to_pylist()[0] == ["P00810", "Q47313"]
    assert p.secondary_map()["P00810"] == "P62593"


def test_entry_dates(swissprot):
    """DT lines of P0A7G6: integrated 21-JUL-1986, sequence version 23-JAN-2007,
    entry version 04-NOV-2026."""
    _, p = swissprot
    i = p.table.column("accession").to_pylist().index("P0A7G6")
    assert p.table.column("created").to_pylist()[i] == dt.date(1986, 7, 21)
    assert p.table.column("seq_modified").to_pylist()[i] == dt.date(2007, 1, 23)
    assert p.table.column("annot_modified").to_pylist()[i] == dt.date(2026, 11, 4)
    # Q9Y5J3 was integrated 21-FEB-2001 but its sequence version is older (01-NOV-1999)
    j = p.table.column("accession").to_pylist().index("Q9Y5J3")
    assert p.table.column("created").to_pylist()[j] == dt.date(2001, 2, 21)
    assert p.table.column("seq_modified").to_pylist()[j] == dt.date(1999, 11, 1)


def test_annotations(swissprot):
    a, _ = swissprot
    assert len(a) == sum(e[6] for e in ENTRIES) == 76
    per_protein = dict(zip(a.counts("protein")["protein"], a.counts("protein")["n"]))
    assert per_protein == {e[0]: e[6] for e in ENTRIES}
    # the six DR GO lines of P9WNK5 / ESXB_MYCTU, in file order
    rows = [
        (p, t, asp, ev, by)
        for p, t, asp, ev, by in zip(
            a.table.column("protein").to_pylist(),
            a.table.column("term").to_pylist(),
            a.table.column("aspect").to_pylist(),
            a.table.column("evidence").to_pylist(),
            a.table.column("assigned_by").to_pylist(),
        )
        if p == "P9WNK5"
    ]
    assert rows == [
        ("P9WNK5", "GO:0005576", "C", "IDA", "MTBBASE"),
        ("P9WNK5", "GO:0044165", "C", "EXP", "UniProtKB"),
        ("P9WNK5", "GO:0044228", "C", "EXP", "UniProtKB"),
        ("P9WNK5", "GO:0005886", "C", "HDA", "MTBBASE"),
        ("P9WNK5", "GO:0046812", "F", "IDA", "MTBBASE"),
        ("P9WNK5", "GO:0044315", "P", "IMP", "MTBBASE"),
    ]
    # a flat file carries no per-annotation date
    assert a.table.column("date").null_count == len(a)
    # the taxon is the entry taxon
    assert set(a.filter(proteins=["P9WNK5"]).table.column("taxon").to_pylist()) == {83332}


def test_filtering_experimental_codes(swissprot):
    from deepgolab.annotations import EXPERIMENTAL

    a, _ = swissprot
    exp = a.filter(evidence=EXPERIMENTAL)
    # hand count from the file: `zcat ... | grep '^DR   GO;' | grep -cE '; (EXP|IDA|IPI|IMP|IGI|IEP|TAS|IC):'`
    assert len(exp) == 37
    assert set(exp.table.column("evidence").to_pylist()) <= set(EXPERIMENTAL)


def test_sequences_and_fasta_roundtrip(swissprot, tmp_path):
    _, p = swissprot
    seqs = p.sequences(["P9WNK5", "P62593"])
    assert len(seqs[0]) == 100 and seqs[0].startswith("MAEMKTDAAT")
    assert len(seqs[1]) == 286 and seqs[1].startswith("MSIQHFRVAL")
    with pytest.raises(KeyError):
        p.sequences(["NOPE"])
    assert p.sequences(["NOPE"], missing="empty").tolist() == [""]

    n = p.to_fasta(tmp_path / "x.fa")
    assert n == 5
    back = ProteinTable.from_fasta(tmp_path / "x.fa")
    assert back.table.column("accession").to_pylist() == p.table.column("accession").to_pylist()
    assert back.table.column("sequence").to_pylist() == p.table.column("sequence").to_pylist()
    assert back.table.column("seq_sha1").to_pylist() == p.table.column("seq_sha1").to_pylist()
    assert back.table.column("entry_name").to_pylist() == p.table.column("entry_name").to_pylist()


def test_fasta_pipe_header(tmp_path):
    (tmp_path / "y.fa").write_text(">sp|P12345|TEST_HUMAN Some protein\nMKV\nAAA\n")
    t = ProteinTable.from_fasta(tmp_path / "y.fa")
    assert t.table.column("accession").to_pylist() == ["P12345"]
    assert t.table.column("entry_name").to_pylist() == ["TEST_HUMAN"]
    assert t.table.column("sequence").to_pylist() == ["MKVAAA"]


def test_protein_table_save_load(swissprot, tmp_path):
    _, p = swissprot
    p.save(tmp_path / "p")
    q = ProteinTable.load(tmp_path / "p")
    assert q.table.equals(p.table)


def test_plain_uncompressed_dat(fixtures):
    """release_old.dat is a hand-written, uncompressed 4-entry file."""
    a, p = AnnotationSet.read_uniprot_dat(fixtures / "release_old.dat")
    assert p.table.column("accession").to_pylist() == ["P1", "P2", "P3", "P4"]
    assert p.table.column("sequence").to_pylist() == ["MKV", "AAA", "CCC", "DDD"]
    assert len(a) == 2
    assert a.table.column("term").to_pylist() == ["GO:0005515", "GO:0006915"]


def test_match_proteins(fixtures):
    """release_old.dat -> release_new.dat, built so that every status occurs exactly once:
    P1 unchanged, P2 sequence AAA -> AAW, P3 became a secondary accession of P5,
    P4 disappeared, P6 is new."""
    _, old = AnnotationSet.read_uniprot_dat(fixtures / "release_old.dat")
    _, new = AnnotationSet.read_uniprot_dat(fixtures / "release_new.dat")
    df = match_proteins(old, new)
    got = {r["old_acc"] or r["new_acc"]: (r["new_acc"], r["status"]) for r in df.to_dicts()}
    assert got == {
        "P1": ("P1", "same"),
        "P2": ("P2", "sequence_changed"),
        "P3": ("P5", "merged"),
        "P4": (None, "deleted"),
        "P6": ("P6", "new"),
    }
    assert set(df["status"]) == {"same", "merged", "sequence_changed", "deleted", "new"}
    assert df.filter(df["old_acc"] == "P2")["seq_changed"].to_list() == [True]
    assert df.filter(df["old_acc"] == "P3")["seq_changed"].to_list() == [False]
    assert not any(df["ambiguous_merge"])
