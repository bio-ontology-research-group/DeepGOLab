"""BLAST+, HMMER and Foldseek wrappers on the 215 Swiss-Prot sequences of tests/fixtures/splits.

The binaries are not bundled; every test that needs one is skipped when it is missing (and
`deepgolab.tools.require` also looks under `$PROTFUNC_DATA/tools/<package>/bin`).  The parser tests
need no binary at all: they read hand-written tool output whose expected values are in the comment.
"""
import shutil
from pathlib import Path

import polars as pl
import pytest
from deepgolab import tools
from deepgolab.hits import HitTable
from deepgolab.tools import blast, foldseek, hmmer

pytestmark = pytest.mark.tools
FASTA = Path(__file__).parents[1] / "fixtures" / "splits" / "swissprot_215.fasta"


def have(name: str) -> bool:
    try:
        tools.require(name)
        return True
    except tools.ToolNotFound:
        return False


needs_blast = pytest.mark.skipif(not (have("blastp") and have("makeblastdb")), reason="BLAST+ missing")
needs_hmmer = pytest.mark.skipif(not have("phmmer"), reason="HMMER missing")
needs_foldseek = pytest.mark.skipif(not have("foldseek"), reason="foldseek missing")


def read_fasta(path):
    out, name = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split("|")[1]
            out[name] = []
        else:
            out[name].append(line.strip())
    return {k: "".join(v) for k, v in out.items()}


# ---- BLAST+ --------------------------------------------------------------------------------------
@needs_blast
def test_blastp_identical_sequences_are_100_percent(tmp_path):
    seq = read_fasta(FASTA)["P68871"]  # human haemoglobin beta
    f = tmp_path / "pair.fasta"
    f.write_text(f">sp|AAAAA1|X1\n{seq}\n>sp|BBBBB2|X2\n{seq}\n")
    h = blast.search(f, f, tmp_path / "out")
    r = h.table.filter((pl.col("query") == "AAAAA1") & (pl.col("target") == "BBBBB2"))
    assert r.height == 1
    assert r["pident"][0] == pytest.approx(100.0)
    assert r["qcov"][0] == pytest.approx(100.0) and r["tcov"][0] == pytest.approx(100.0)
    assert r["length"][0] == len(seq)


@needs_blast
def test_blastp_records_its_version_and_command(tmp_path):
    h = blast.search(FASTA, FASTA, tmp_path / "out", max_target_seqs=20)
    assert h.meta["tool"] == "blastp" and h.meta["version"] == tools.version("blastp")
    assert h.meta["version"][0].isdigit() and str(FASTA) in h.meta["command"]
    assert "-outfmt" in h.meta["command"]
    assert set(h.table.columns) == {"query", "target", "pident", "length", "evalue", "bitscore",
                                    "qlen", "tlen", "qcov", "tcov"}
    assert len(h) > 215  # at least every self hit


@needs_blast
def test_blastp_and_diamond_agree_on_the_self_hits(tmp_path):
    """Both tools must find every sequence against itself at 100 % identity."""
    from deepgolab.tools import diamond

    b = blast.search(FASTA, FASTA, tmp_path / "b", max_target_seqs=5).table
    d = diamond.search(FASTA, FASTA, tmp_path / "d", max_target_seqs=5).table
    for t in (b, d):
        self_hits = t.filter(pl.col("query") == pl.col("target"))
        assert self_hits.height == 215
        assert self_hits["pident"].min() == pytest.approx(100.0)


@needs_blast
def test_psiblast_runs_and_finds_at_least_the_blastp_hits(tmp_path):
    sub = tmp_path / "sub.fasta"
    seqs = read_fasta(FASTA)
    keep = ["P68871", "P02024", "P02067"]  # human, gorilla and pig haemoglobin beta
    sub.write_text("".join(f">sp|{k}|X\n{seqs[k]}\n" for k in keep))
    b = blast.search(sub, sub, tmp_path / "b").table
    p = blast.psiblast(sub, sub, tmp_path / "p", num_iterations=2).table
    assert p.height >= b.height
    assert set(p["query"].to_list()) == set(keep)
    assert set(zip(b["query"], b["target"])) <= set(zip(p["query"], p["target"]))


# ---- HMMER ---------------------------------------------------------------------------------------
@needs_hmmer
def test_phmmer_finds_the_globin_family(tmp_path):
    seqs = read_fasta(FASTA)
    q = tmp_path / "q.fasta"
    q.write_text(f">sp|P68871|HBB\n{seqs['P68871']}\n")
    h = hmmer.phmmer(q, FASTA, tmp_path / "out", evalue=1.0)
    assert h.meta["tool"] == "phmmer" and h.meta["version"].startswith("3.")
    t = h.table
    assert t.filter((pl.col("target") == "P68871")).height == 1  # the query itself
    assert t.filter(pl.col("target") == "P02024").height == 1    # gorilla beta globin
    best = t.sort("bitscore", descending=True)["target"].to_list()[:3]
    # P68871 is identical to the beta globin of several other primates in the fixture, so the
    # self hit only has to be among the equally-best ones
    assert "P68871" in best
    assert t["pident"].is_null().all()          # HMMER reports no identity
    assert t["bitscore"].min() > 0
    assert (t["evalue"] <= 1.0).all()


@needs_hmmer
def test_jackhmmer_is_at_least_as_sensitive_as_phmmer(tmp_path):
    seqs = read_fasta(FASTA)
    q = tmp_path / "q.fasta"
    q.write_text(f">sp|P68871|HBB\n{seqs['P68871']}\n")
    a = hmmer.phmmer(q, FASTA, tmp_path / "a", evalue=1.0).table
    b = hmmer.jackhmmer(q, FASTA, tmp_path / "b", evalue=1.0, iterations=2).table
    assert set(a["target"].to_list()) <= set(b["target"].to_list())
    assert b.height >= a.height


def test_domtbl_parser_on_a_hand_written_table(tmp_path):
    """Two --domtblout rows; the expected values are read off the columns by hand."""
    f = tmp_path / "x.domtbl"
    f.write_text(
        "# target name  acc  tlen query name acc qlen E-value score bias # of c-E i-E score bias "
        "hmm from to ali from to env from to acc description\n"
        "TGT1 - 150 QRY1 - 100 1.5e-20 70.1 0.0 1 1 1e-22 2e-20 69.5 0.0 11 60 20 70 18 72 0.95 x\n"
        "TGT1 - 150 QRY1 - 100 1.5e-20 70.1 0.0 2 2 1e-05 2e-03 12.0 0.0 80 90 95 105 90 110 0.80 x\n"
        "TGT2 - 200 QRY1 - 100 3.0e-05 25.0 0.0 1 1 1e-06 3e-05 24.0 0.0  1 100 1 190 1 200 0.90 x\n"
    )
    t = hmmer.read_domtbl(f)
    assert t.height == 2  # the second TGT1 domain is dropped, the best bit-score per pair is kept
    r = t.filter(pl.col("target") == "TGT1")
    assert r["bitscore"][0] == pytest.approx(70.1)      # the full-sequence score of column 8
    assert r["evalue"][0] == pytest.approx(1.5e-20)     # the full-sequence E-value of column 7
    assert r["length"][0] == 72 - 18 + 1 == 55          # envelope span
    assert r["qcov"][0] == pytest.approx((60 - 11 + 1) / 100 * 100)   # hmm (= query) coverage 50 %
    assert r["tcov"][0] == pytest.approx(55 / 150 * 100)
    assert r["pident"][0] is None    # HMMER reports no percentage identity
    r2 = t.filter(pl.col("target") == "TGT2")
    assert r2["qcov"][0] == pytest.approx(100.0) and r2["tcov"][0] == pytest.approx(100.0)


# ---- Foldseek ------------------------------------------------------------------------------------
@needs_foldseek
def test_foldseek_version_is_recorded():
    assert tools.version("foldseek")
    assert tools.require("foldseek").endswith("foldseek")


def test_foldseek_parser_scales_fident_to_a_percentage(tmp_path):
    """Foldseek's `fident` is a fraction; every deepgolab hit table carries `pident` in percent."""
    f = tmp_path / "hits.tsv"
    f.write_text(
        "1abc_A.pdb\t2xyz_B.pdb\t0.42\t120\t1e-12\t180.5\t150\t200\t11\t130\t21\t140\t0.78\n"
        "1abc_A.pdb\t1abc_A.pdb\t1.00\t150\t1e-40\t400.0\t150\t150\t1\t150\t1\t150\t1.00\n"
    )
    t = foldseek._read(f, with_tm=True)
    assert t["query"].to_list() == ["1abc_A", "1abc_A"]
    assert t["pident"].to_list() == pytest.approx([42.0, 100.0])
    assert t["tmscore"].to_list() == pytest.approx([0.78, 1.0])
    assert t["qcov"][0] == pytest.approx((130 - 11 + 1) / 150 * 100)
    assert t["tcov"][0] == pytest.approx((140 - 21 + 1) / 200 * 100)
    HitTable(t, {"tool": "foldseek"})  # the frame satisfies the HitTable contract


def test_tool_root_is_under_the_data_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path))
    assert tools.tool_root() == tmp_path / "tools"
    (tmp_path / "tools" / "fake" / "bin").mkdir(parents=True)
    exe = tmp_path / "tools" / "fake" / "bin" / "blastp"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    if shutil.which("blastp") is None:
        assert tools.require("blastp") == str(exe)
