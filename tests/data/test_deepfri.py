"""DeepFRI benchmark builders on hand-made files with the real layout (no network, no real data); expected values
are worked out by hand from the text written below.  The slow tests at the end use the real files."""

# ruff: noqa: E501
import os
from pathlib import Path

import pytest
import yaml
from deepgolab.datasets import SNAPSHOT_DIR, build_dataset
from deepgolab.datasets.deepfri import (
    build_ec,
    build_go,
    read_annotations,
    read_fasta,
    read_identity_flags,
)
from deepgolab.snapshot import Snapshot

OBO = Path(__file__).resolve().parents[1] / "fixtures" / "data" / "mini.obo"

GO_ANNOT = (
    "### GO-terms (molecular_function)\nGO:0003674\tGO:0003824\tGO:0099999\n"
    "### GO-names (molecular_function)\nmolecular_function\tcatalytic activity\tkinase\n"
    "### GO-terms (biological_process)\nGO:0008150\tGO:0009987\n"
    "### GO-names (biological_process)\nbp\tcellular process\n"
    "### GO-terms (cellular_component)\nGO:0005575\n"
    "### GO-names (cellular_component)\ncc\n"
    "### PDB-chain\tGO-terms (molecular_function)\tGO-terms (biological_process)\tGO-terms (cellular_component)\n"
    "1ABC-A\tGO:0003674,GO:0003824\tGO:0008150\t\n"
    "1ABC-B\tGO:0099999\t\tGO:0005575\n"
    "2XYZ-A\t\tGO:0008150,GO:0009987\t\n"
    "3DEF-A\tGO:0003674\t\tGO:0005575\n"
    "4GHI-A\tGO:0003674,GO:0003824\tGO:0009987\t\n"
)
FASTA = ">1ABC-A nrPDB\nMKT\nAAA\n>1ABC-B nrPDB\nMKV\n>2XYZ-A nrPDB\nMMM\n>3DEF-A nrPDB\nMLL\n>4GHI-A nrPDB\nMQQ\n"
CSV = "PDB-chain,<30%,<40%,<50%,<70%,<95%\n3DEF-A,0,1,1,1,1\n4GHI-A,1,0,1,1,1\n"
EC_ANNOT = (
    "### EC-numbers\n1.1.1.1\t2.7.-.-\n### PDB-chain\tEC-numbers\n"
    "1ABC-A\t1.1.1.1\n1ABC-B\t2.7.-.-,1.1.1.1\n2XYZ-A\t\n3DEF-A\t2.7.-.-\n4GHI-A\t1.1.1.1\n"
)


def test_parsers(tmp_path):
    (tmp_path / "a.tsv").write_text(GO_ANNOT)
    terms, rows = read_annotations(tmp_path / "a.tsv")
    assert terms == {
        "mf": ["GO:0003674", "GO:0003824", "GO:0099999"],
        "bp": ["GO:0008150", "GO:0009987"],
        "cc": ["GO:0005575"],
    }
    assert rows["1ABC-A"] == {"mf": ["GO:0003674", "GO:0003824"], "bp": ["GO:0008150"], "cc": []}
    assert rows["2XYZ-A"]["mf"] == [] and rows["2XYZ-A"]["bp"] == ["GO:0008150", "GO:0009987"]
    assert len(rows) == 5
    (tmp_path / "e.tsv").write_text(EC_ANNOT)
    terms, rows = read_annotations(tmp_path / "e.tsv")
    assert terms == {"ec": ["1.1.1.1", "2.7.-.-"]} and rows["1ABC-B"]["ec"] == ["2.7.-.-", "1.1.1.1"]
    assert rows["2XYZ-A"]["ec"] == []
    (tmp_path / "f.fa").write_text(FASTA)
    assert read_fasta(tmp_path / "f.fa")["1ABC-A"] == "MKTAAA"
    (tmp_path / "c.csv").write_text(CSV)
    order, flags = read_identity_flags(tmp_path / "c.csv")
    assert order == ["3DEF-A", "4GHI-A"] and flags["4GHI-A"] == {30: 1, 40: 0, 50: 1, 70: 1, 95: 1}


def test_malformed_files_are_refused(tmp_path):
    (tmp_path / "a.tsv").write_text(GO_ANNOT + "1ABC-A\tGO:0003674\t\t\n")  # duplicate chain
    with pytest.raises(ValueError, match="duplicate chain"):
        read_annotations(tmp_path / "a.tsv")
    (tmp_path / "a.tsv").write_text(GO_ANNOT.replace("### PDB-chain", "### nothing"))
    with pytest.raises(ValueError, match="PDB-chain"):
        read_annotations(tmp_path / "a.tsv")
    (tmp_path / "c.csv").write_text("PDB-chain,<30%,<40%\nA,1,1\n")
    with pytest.raises(ValueError, match="cut-offs"):
        read_identity_flags(tmp_path / "c.csv")


def _lock(tmp_path, server, task, files):
    url, www, _ = server
    res = []
    for kind, text in files.items():
        (www / f"{task}_{kind}").write_text(text) if isinstance(text, str) else (
            www / f"{task}_{kind}"
        ).write_bytes(text)
        res.append(
            {
                "name": f"{task}_{kind}",
                "url": f"{url}/{task}_{kind}",
                "filename": f"{task}_{kind}",
                "as_of": "2020-01-01",
            }
        )
    return res


def _snapshot(tmp_path, server, task):
    files = {
        "annot": GO_ANNOT if task == "go" else EC_ANNOT,
        "sequences": FASTA,
        "train": "1ABC-A\n1ABC-B\n",
        "valid": "2XYZ-A\n",
        "test": "3DEF-A\n4GHI-A\n",
        "test_identity": CSV,
    }
    res = _lock(tmp_path, server, task, files)
    if task == "go":
        url, www, _ = server
        (www / "go.obo").write_bytes(OBO.read_bytes())
        res.append({"name": "go", "url": f"{url}/go.obo", "filename": "go.obo", "as_of": "2020-06-01"})
    p = tmp_path / "lock.yaml"
    p.write_text(yaml.safe_dump({"name": "deepfri", "resources": res}))
    return Snapshot.load(p)


def test_go_builder(tmp_path, server, store):
    ds = build_go(_snapshot(tmp_path, server, "go"), hits=False)
    assert ds.proteins.ids.tolist() == ["1ABC-A", "1ABC-B", "2XYZ-A", "3DEF-A", "4GHI-A"]
    assert ds.proteins.views["sequence"]["1ABC-A"] == "MKTAAA"
    assert ds.proteins.views["structure"]["1ABC-B"] == "1ABC-B"
    # the alt id GO:0099999 is resolved to its primary term GO:0016301 (mini.obo); the header lists become 3 / 2 / 1 terms
    assert ds.term_space["mf"].terms.tolist() == ["GO:0003674", "GO:0003824", "GO:0016301"]
    assert ds.term_space["bp"].terms.tolist() == ["GO:0008150", "GO:0009987"]
    assert (
        ds.meta["label_resolution"]["alt_resolved"] == 2
    )  # once in the header list, once in the row of 1ABC-B
    mf = ds.labels["mf"]
    # rows = chains with >= 1 MF term: 1ABC-A, 1ABC-B, 3DEF-A, 4GHI-A (not 2XYZ-A)
    assert mf.proteins.tolist() == ["1ABC-A", "1ABC-B", "3DEF-A", "4GHI-A"]
    assert mf.matrix.toarray().tolist() == [[1, 1, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0]]
    assert ds.labels["cc"].proteins.tolist() == ["1ABC-B", "3DEF-A"]
    assert ds.labels_propagated["mf"].matrix.toarray().tolist() == mf.matrix.toarray().tolist()
    pub = ds.splits["published"]
    assert dict(zip(pub.proteins.tolist(), pub.fold.tolist())) == {
        "1ABC-A": "train",
        "1ABC-B": "train",
        "2XYZ-A": "valid",
        "3DEF-A": "test",
        "4GHI-A": "test",
    }
    # 3DEF-A is in the <40/50/70/95 subsets, 4GHI-A in <30/50/70/95
    def f(c):
        sp = ds.splits[f"identity_{c}"]
        return dict(zip(sp.proteins.tolist(), sp.fold.tolist()))
    assert f(30)["3DEF-A"] == "dropped" and f(30)["4GHI-A"] == "test"
    assert f(40)["3DEF-A"] == "test" and f(40)["4GHI-A"] == "dropped"
    assert f(95)["3DEF-A"] == "test" and f(95)["4GHI-A"] == "test" and f(95)["2XYZ-A"] == "valid"
    assert ds.meta["identity_subsets"]["sizes"] == {"30": 1, "40": 1, "50": 2, "70": 2, "95": 2}
    assert ds.meta["identity_subsets"]["non_nested_chains"] == ["4GHI-A"]  # 1 in <30 but 0 in <40: not nested
    assert ds.fold_counts("identity_30", "mf") == {
        "train": 2,
        "dropped": 1,
        "test": 1,
    }  # 2XYZ-A (valid) has no MF label


def test_go_dataset_save_load_keeps_structure_view(tmp_path, server, store):
    ds = build_go(_snapshot(tmp_path, server, "go"), hits=False)
    ds.save(tmp_path / "out")
    from deepgolab.datasets.base import Dataset

    back = Dataset.load(tmp_path / "out")
    assert back.proteins.views["structure"] == {p: p for p in ds.proteins.ids.tolist()}
    assert back.splits["identity_50"].counts() == ds.splits["identity_50"].counts()


def test_ec_builder_flat_labels_and_unassigned_chain(tmp_path, server, store):
    snap = _snapshot(tmp_path, server, "ec")
    ds = build_ec(snap, hits=False)
    assert ds.ontology_path is None and ds.labels["ec"].terms.ontology.startswith("ec:")
    assert ds.term_space["ec"].terms.tolist() == ["1.1.1.1", "2.7.-.-"]
    assert ds.labels["ec"].proteins.tolist() == ["1ABC-A", "1ABC-B", "3DEF-A", "4GHI-A"]
    assert ds.labels["ec"].matrix.toarray().tolist() == [[1, 0], [1, 1], [0, 1], [1, 0]]
    assert ds.meta["n_unassigned_chains"] == 0


def test_inconsistent_files_are_refused(tmp_path, server, store):
    url, www, _ = server
    snap = _snapshot(tmp_path, server, "go")
    (www / "go_train").write_text("1ABC-A\n1ABC-B\n3DEF-A\n")  # 3DEF-A also in test
    with pytest.raises(ValueError, match="more than one"):
        build_go(snap, hits=False)


# ---------------------------------------------------------------------------------------------------------------
def _real():
    s = Snapshot.load(SNAPSHOT_DIR / "deepfri.yaml")
    if not os.environ.get("PROTFUNC_DATA") or not all(
        r.sha256 and s.archive_path(r.name).exists() for r in s.spec.resources
    ):
        pytest.skip("data not downloaded (deepgolab data fetch deepfri)")
    return s


@pytest.mark.slow
def test_real_counts_vs_gearnet_table4():
    """GearNet/TorchDrug (zhang2023_gearnet.txt, Table 4): EC 15,550 / 1,729 / 1,919; GO 29,898 / 3,322 / 3,415.
    The DeepFRI lists we read have 15,551 / 1,729 / 1,919 and 29,902 / 3,323 / 3,416: +1 EC train, +4 / +1 / +1 GO
    (TorchDrug drops chains it cannot load; docs/datasets.md).  Asserted exactly so a change in the files is noticed."""
    snap = _real()
    go = build_dataset("deepfri_go", snap, hits=False)
    ec = build_dataset("deepfri_ec", snap, hits=False)
    assert go.splits["published"].counts() == {"train": 29902, "valid": 3323, "test": 3416}
    assert ec.splits["published"].counts() == {"train": 15551, "valid": 1729, "test": 1919, "dropped": 2}
    paper_go, paper_ec = (29898, 3322, 3415), (15550, 1729, 1919)
    assert tuple(
        go.splits["published"].counts()[k] - v for k, v in zip(("train", "valid", "test"), paper_go)
    ) == (4, 1, 1)
    assert tuple(
        ec.splits["published"].counts()[k] - v for k, v in zip(("train", "valid", "test"), paper_ec)
    ) == (1, 0, 0)
    assert go.meta["identity_subsets"]["sizes"] == {
        "30": 1717,
        "40": 1937,
        "50": 2199,
        "70": 2733,
        "95": 3416,
    }
    assert ec.meta["identity_subsets"]["sizes"] == {"30": 720, "40": 902, "50": 1117, "70": 1476, "95": 1919}
    # GO term lists: 489 + 1,942 + 320 distinct ids
    assert [len(go.term_space[a]) for a in ("mf", "bp", "cc")] == [489, 1943, 320]
    assert ec.labels["ec"].matrix.shape[0] == 19201
