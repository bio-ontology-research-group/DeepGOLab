"""Real diamond and mmseqs on the 215 Swiss-Prot sequences of tests/fixtures/splits (see its README)."""
import shutil
from pathlib import Path

import polars as pl
import pytest
from deepgolab import tools
from deepgolab.splits import DROPPED, identity_split, leak_report
from deepgolab.tools import diamond, mmseqs

pytestmark = pytest.mark.tools
FASTA = Path(__file__).parents[1] / "fixtures" / "splits" / "swissprot_215.fasta"
HAVE = shutil.which("diamond") and shutil.which("mmseqs")
needs_tools = pytest.mark.skipif(not HAVE, reason="diamond and mmseqs not on PATH")


def read_fasta(path):
    out, name = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split("|")[1]
            out[name] = []
        else:
            out[name].append(line.strip())
    return {k: "".join(v) for k, v in out.items()}


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("hits")
    return {
        "diamond": diamond.search(FASTA, FASTA, d / "diamond"),
        "mmseqs": mmseqs.search(FASTA, FASTA, d / "mmseqs"),
    }


def test_fixture_is_what_the_readme_says():
    seqs = read_fasta(FASTA)
    assert len(seqs) == 215 and FASTA.stat().st_size < 200_000


@needs_tools
def test_versions_recorded(tables):
    for name, h in tables.items():
        assert h.meta["tool"] == name and h.meta["version"] == tools.version(name)
        assert h.meta["command"].split()[0].endswith(name) and str(FASTA) in h.meta["command"]
        assert tools.version(name)[0].isdigit()


@needs_tools
def test_identical_pair_has_100_percent(tmp_path):
    seq = read_fasta(FASTA)["P68871"]  # human HBB
    other = read_fasta(FASTA)["P02024"]  # gorilla HBB (99.3 % to human), a real homologue below 100 %
    f = tmp_path / "pair.fasta"
    f.write_text(f">sp|AAAAA1|X1\n{seq}\n>sp|BBBBB2|X2\n{seq}\n>sp|CCCCC3|X3\n{other}\n")
    for mod, name in ((diamond, "diamond"), (mmseqs, "mmseqs")):
        h = mod.search(f, f, tmp_path / name).table
        r = h.filter((pl.col("query") == "AAAAA1") & (pl.col("target") == "BBBBB2"))
        assert r.height >= 1, name
        assert r["pident"].max() == pytest.approx(100.0), name
        assert r["qcov"].max() == pytest.approx(100.0) and r["tcov"].max() == pytest.approx(100.0)
        assert r["length"].max() == len(seq) and r["qlen"][0] == len(seq)
        # the other chain is a real homologue, below 100 %
        o = h.filter((pl.col("query") == "AAAAA1") & (pl.col("target") == "CCCCC3"))["pident"].max()
        assert 50 < o < 100, name


@needs_tools
def test_both_tools_agree_on_pairs_above_50(tables):
    def best(h):
        return h.without_self().table.group_by("query", "target").agg(pl.col("pident").max())

    a, b = best(tables["diamond"]), best(tables["mmseqs"])
    sa = set(a.filter(pl.col("pident") >= 50).select("query", "target").iter_rows())
    sb = set(b.filter(pl.col("pident") >= 50).select("query", "target").iter_rows())
    jacc = len(sa & sb) / len(sa | sb)
    assert len(sa) > 1000 and jacc >= 0.99, (len(sa), len(sb), jacc)   # measured 0.9999 (2 of 24,704 differ)
    j = a.join(b, on=["query", "target"], suffix="_m")
    assert (j["pident"] - j["pident_m"]).abs().mean() < 0.5           # measured 0.13 points


@needs_tools
def test_self_hits_and_columns(tables):
    for h in tables.values():
        t = h.table
        assert {"query", "target", "pident", "length", "evalue", "bitscore", "qlen", "tlen", "qcov", "tcov"} <= set(t.columns)
        assert t.select(pl.col("pident").is_between(0, 100).all()).item()
        selfs = t.filter(pl.col("query") == pl.col("target"))
        assert selfs.select("query").n_unique() == 215 and selfs["pident"].min() == pytest.approx(100.0)
        assert not t["query"].str.contains(r"\|").any()   # accessions, not FASTA headers


@needs_tools
@pytest.mark.parametrize("which", ["diamond", "mmseqs"])
@pytest.mark.parametrize("method", ["components", "prune"])
def test_end_to_end_identity_split_has_no_pair_above_threshold(tables, which, method):
    h = tables[which]
    ids = list(read_fasta(FASTA))
    s = identity_split(ids, h, 50.0, {"train": 0.6, "valid": 0.2, "test": 0.2}, seed=0, method=method)
    assert s.meta["hits_tool"] == which and s.meta["hits_version"] == tools.version(which)
    r = leak_report(s, h.without_self())
    assert r["max_identity"] < 50.0
    assert all(v["max_identity"] < 50.0 for v in r["pairs"].values())
    kept = len(ids) - s.counts().get(DROPPED, 0)
    assert kept > 0 and s.counts().get("test", 0) > 0
    # independent check without the split code: no hit row with >= 50 % joins two different folds
    fold = dict(zip(s.proteins.tolist(), s.fold.tolist()))
    for q, t, w in h.table.select("query", "target", "pident").iter_rows():
        if w >= 50 and DROPPED not in (fold[q], fold[t]):
            assert fold[q] == fold[t]


@needs_tools
@pytest.mark.parametrize("mode", ["easy-cluster", "easy-linclust", "cluster"])
def test_mmseqs_cluster_is_a_partition(mode):
    seqs = read_fasta(FASTA)
    df, meta = mmseqs.cluster(FASTA, 0.5, coverage=0.8, cov_mode=0, mode=mode, return_meta=True)
    assert df.columns == ["rep", "member"] and df["member"].n_unique() == df.height == len(seqs)
    assert set(df["member"]) == set(seqs) and set(df["rep"]) <= set(seqs)
    assert 3 <= df["rep"].n_unique() <= 40   # three unrelated families
    assert meta["version"] == tools.version("mmseqs") and "--min-seq-id 0.5" in meta["commands"][-2 if mode == "cluster" else -1]
    # identical sequences always share a cluster
    rep = dict(zip(df["member"], df["rep"]))
    by_seq = {}
    for k, v in seqs.items():
        by_seq.setdefault(v, set()).add(rep[k])
    assert all(len(r) == 1 for r in by_seq.values())
    # at 100 % identity and full coverage clusters cannot be more than the unique sequences
    full = mmseqs.cluster(FASTA, 1.0, coverage=1.0)
    assert full["rep"].n_unique() == len(by_seq)


def test_missing_binary_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(tools.ToolNotFound, match="diamond"):
        diamond.search(FASTA, FASTA, tmp_path / "x")
    with pytest.raises(tools.ToolNotFound, match="mmseqs"):
        mmseqs.cluster(FASTA, 0.5)
    with pytest.raises(tools.ToolNotFound):
        tools.version("mmseqs")


def test_unknown_options_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        diamond.search(FASTA, FASTA, tmp_path / "x", sensitivity="bogus")
    with pytest.raises(ValueError):
        mmseqs.cluster(FASTA, 50)   # percent instead of fraction
    with pytest.raises(ValueError):
        mmseqs.cluster(FASTA, 0.5, mode="nope")
