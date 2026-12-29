"""The ``deepgolab`` command line, driven through click's CliRunner.

Expected values are hand-computed on the fixture ontology ``tests/fixtures/ontology`` (see the
docstring of each test), not read back from the code under test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from click.testing import CliRunner
from deepgolab.cli import main
from deepgolab.types import ProteinTermMatrix, TermSpace

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ontology"
OLD, NEW = FIXTURES / "old.obo", FIXTURES / "new.obo"
MF = ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005"]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _matrices(tmp_path: Path) -> tuple[Path, Path]:
    """One protein; truth GO:0000003, prediction GO:0000003 at 0.9 and GO:0000005 at 0.4."""
    from deepgolab._release import obo_release_id

    space = TermSpace(obo_release_id(OLD, name="go"), np.asarray(MF, dtype=object))
    truth = ProteinTermMatrix.from_triples(["A"], space, [("A", "GO:0000003", 1.0)], kind="labels")
    pred = ProteinTermMatrix.from_triples(
        ["A"], space, [("A", "GO:0000003", 0.9), ("A", "GO:0000005", 0.4)], kind="scores")
    truth.save(tmp_path / "truth")
    pred.save(tmp_path / "pred")
    return tmp_path / "pred.npz", tmp_path / "truth.npz"


def test_list_predictors_and_metrics(runner):
    out = runner.invoke(main, ["list", "predictors"])
    assert out.exit_code == 0
    assert {"naive", "naive_deepgo", "diamond_score", "diamond_blast"} <= set(out.output.split())
    out = runner.invoke(main, ["list", "metrics"])
    assert {"cafa.fmax", "deepgo.smin", "flat.fmax"} <= set(out.output.split())
    assert "Fmax" not in out.output.split()  # a bare "Fmax" does not exist (docs/metrics.md)
    assert "cafa3_deepgoplus" in runner.invoke(main, ["list", "datasets"]).output.split()
    bad = runner.invoke(main, ["list", "wombats"])
    assert bad.exit_code != 0 and "unknown kind" in bad.output


def test_eval_cafa(runner, tmp_path):
    """Truth {GO:0000003} propagates to {GO:0000002, GO:0000003} once the root is excluded; the
    prediction reaches exactly that set for 0.41 <= tau <= 0.90, so precision = recall = Fmax = 1."""
    pred, truth = _matrices(tmp_path)
    res = runner.invoke(main, ["eval", "--pred", str(pred), "--truth", str(truth),
                               "--ontology", str(OLD), "--metric", "cafa",
                               "--out", str(tmp_path / "r.csv")])
    assert res.exit_code == 0, res.output
    assert "go:2020-01-01" in res.output
    df = pl.read_csv(tmp_path / "r.csv")
    row = df.filter(pl.col("aspect") == "molecular_function").row(0, named=True)
    assert row["fmax"] == pytest.approx(1.0)
    assert row["fmax_threshold"] == pytest.approx(0.41)
    assert row["n_proteins"] == 1


def test_eval_deepgo_with_weights_from_a_label_file(runner, tmp_path):
    """``--ia-from`` computes DeepGO's information content from a label matrix.  With one protein
    annotated to GO:0000003 only, ic(GO:0000003) = log2(count(parent)/count) = log2(1/1) = 0 for
    every annotated term, so Smin is 0 at the threshold where the prediction is exact."""
    pred, truth = _matrices(tmp_path)
    res = runner.invoke(main, ["eval", "--pred", str(pred), "--truth", str(truth),
                               "--ontology", str(OLD), "--metric", "deepgo", "--ia-from", str(truth),
                               "--out", str(tmp_path / "r.csv")])
    assert res.exit_code == 0, res.output
    row = pl.read_csv(tmp_path / "r.csv").filter(pl.col("aspect") == "molecular_function").row(0, named=True)
    assert row["fmax"] == pytest.approx(1.0)
    assert row["smin"] == pytest.approx(0.0)


def test_rebase_report(runner, tmp_path):
    """Hand-derived from the two fixture files (14 non-obsolete terms in old.obo):

    GO:0000001, 2, 4, 10, 11, 20, 21, 22 are unchanged (same = 8); GO:0000003 became an alt_id of
    GO:0000002 (alt_id = 1); GO:0000005 is obsolete with one replaced_by (replaced_by = 1);
    GO:0000012 has two replaced_by and GO:0000013 only a `consider` (dropped_ambiguous = 2);
    GO:0000014 is obsolete without a replacement (dropped_obsolete = 1); GO:0000015 is gone
    (dropped_missing = 1).
    """
    res = runner.invoke(main, ["rebase", str(OLD), str(NEW), "--out", str(tmp_path / "rb")])
    assert res.exit_code == 0, res.output
    report = json.loads((tmp_path / "rb" / "report.json").read_text())
    assert report["terms_per_rule"] == {"same": 8, "alt_id": 1, "replaced_by": 1,
                                        "dropped_ambiguous": 2, "dropped_obsolete": 1,
                                        "dropped_missing": 1}
    assert sum(report["terms_per_rule"].values()) == 14
    assert report["old"].startswith("go:2020-01-01:") and report["new"].startswith("go:2021-01-01:")
    assert (tmp_path / "rb" / "rebase_table.parquet").exists()


def test_rebase_moves_an_annotation_matrix(runner, tmp_path):
    """GO:0000003 is an alt_id of GO:0000002 in the new release, so the two columns merge with max:
    one protein with both terms keeps one non-zero entry."""
    from deepgolab._release import obo_release_id

    space = TermSpace(obo_release_id(OLD, name="go"), np.asarray(["GO:0000002", "GO:0000003"], dtype=object))
    m = ProteinTermMatrix.from_triples(["A"], space, [("A", "GO:0000002", 1.0), ("A", "GO:0000003", 1.0)],
                                       kind="labels")
    m.save(tmp_path / "ann")
    res = runner.invoke(main, ["rebase", str(OLD), str(NEW), "--annotations", str(tmp_path / "ann.npz"),
                               "--out", str(tmp_path / "rb")])
    assert res.exit_code == 0, res.output
    moved = ProteinTermMatrix.load(tmp_path / "rb" / "rebased.npz")
    assert moved.matrix.nnz == 1
    assert moved.terms.ontology.startswith("go:2021-01-01:")


@pytest.mark.tools
def test_split_with_diamond_and_leak_report(runner, tmp_path):
    """Two groups of three near-identical sequences each; at 50 % identity no group may be split,
    so the maximum identity between the test and the train fold must stay below 50 %."""
    a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"
    b = "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVYLLPRRGPRLGVRATRKTSERSQPRGRRQPIPKARRPEGRTWAQ"
    fasta = tmp_path / "p.fa"
    fasta.write_text("".join(
        f">A{i}\n{a[:70 - i]}\n>B{i}\n{b[:70 - i]}\n" for i in range(3)))
    res = runner.invoke(main, ["split", str(fasta), "--out", str(tmp_path / "s"), "--identity", "50",
                               "--fractions", "train=0.5,test=0.5"])
    assert res.exit_code == 0, res.output
    report = json.loads((tmp_path / "s" / "leak_report.json").read_text())
    assert report["max_identity"] < 50.0
    assert report["hits_tool"] == "diamond" and report["hits_version"]
    from deepgolab.types import Split

    split = Split.load(tmp_path / "s" / "split.parquet")
    folds = dict(zip(split.proteins.tolist(), split.fold.tolist()))
    assert len({folds[f"A{i}"] for i in range(3)}) == 1  # the A group is not split
    assert len({folds[f"B{i}"] for i in range(3)}) == 1


def test_run_requires_an_existing_recipe(runner, tmp_path):
    res = runner.invoke(main, ["run", str(tmp_path / "nope.yaml")])
    assert res.exit_code != 0
