"""The builders on tiny hand-made archives with the real files' layout (no network, no real data).
Expected values are computed by hand from the fixtures written below."""
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

pd = pytest.importorskip("pandas")

from deepgolab._release import file_sha256
from deepgolab.datasets.cafa3 import build as build_cafa3
from deepgolab.datasets.deepgozero import _union_find_groups
from deepgolab.datasets.deepgozero import build as build_dgz
from deepgolab.snapshot import Snapshot

OBO = Path(__file__).resolve().parents[1] / "fixtures" / "data" / "mini.obo"
RELEASE = "go:2016-01-16:" + file_sha256(OBO)[:8]


def pkl(path: Path, **cols):
    df = pd.DataFrame(cols, dtype=object)
    df.columns = pd.Index(list(df.columns), dtype=object)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)


def tar_dir(src: Path, dest: Path):
    with tarfile.open(dest, "w:gz") as tf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(src)))


def lock(path: Path, name: str, rname: str, url: str):
    path.write_text(yaml.safe_dump({"name": name, "resources": [
        {"name": rname, "url": url, "unpack": "tar.gz", "as_of": "2017-11-15", "filename": "a.tar.gz"}]}))
    return Snapshot.load(path)


def test_cafa3_builder(tmp_path, server, store):
    url, www, _ = server
    d = tmp_path / "src"
    d.mkdir()
    (d / "go.obo").write_bytes(OBO.read_bytes())
    pkl(d / "train_data.pkl", proteins=["P1", "P2", "P3"], sequences=["MK", "MA", "MV"],
        annotations=[{"GO:0003674", "GO:0003824", "GO:0016301"},
                     {"GO:0008150", "GO:0009987", "GO:0005575", "GO:0005622"},
                     {"GO:0003674", "GO:0003824", "GO:0099999", "GO:0005575", "GO:0005622"}])  # P3: alt id for kinase
    pkl(d / "test_data.pkl", proteins=["T1", "T2"], sequences=["MT", "MU"],
        annotations=[{"GO:0003674", "GO:0003824", "GO:0008150", "GO:0009987"}, {"GO:0005575", "GO:0005622"}])
    pkl(d / "train_data_train.pkl", proteins=["P1", "P2"], sequences=["MK", "MA"], annotations=[set(), set()])
    pkl(d / "train_data_valid.pkl", proteins=["P3"], sequences=["MV"], annotations=[set()], preds=[np.zeros(2)])
    pkl(d / "terms.pkl", terms=["GO:0003824", "GO:0016301", "GO:0009987", "GO:0005622", "GO:0003674"])
    (d / "test_diamond.res").write_text("T1\tP1\t50.5\n")
    (d / "valid_diamond.res").write_text("P3\tP1\t77.0\n")
    (d / "CAFA3_training_data").mkdir()
    (d / "CAFA3_training_data" / "uniprot_sprot_exp.txt").write_text(
        "P1\tGO:0016301\tF\nP2\tGO:0009987\tP\nP2\tGO:0005622\tC\nP3\tGO:0099999\tF\nP3\tGO:0000001\tF\n"
        "P3\tGO:0005622\tC\nP3\tGO:0777777\tC\n")
    (d / "benchmark20171115" / "groundtruth").mkdir(parents=True)
    (d / "benchmark20171115" / "groundtruth" / "leafonly_MFO.txt").write_text("T1\tGO:0003824\n")
    (d / "benchmark20171115" / "groundtruth" / "leafonly_BPO.txt").write_text("T1\tGO:0009987\n")
    (d / "benchmark20171115" / "groundtruth" / "leafonly_CCO.txt").write_text("T2\tGO:0005622\n")
    tar_dir(d, www / "a.tar.gz")
    ds = build_cafa3(lock(tmp_path / "l.yaml", "cafa3_deepgoplus", "data_cafa", url + "/a.tar.gz"))

    assert ds.meta["ontology_release"] == RELEASE and ds.ontology_release() == RELEASE
    assert ds.proteins.ids.tolist() == ["P1", "P2", "P3", "T1", "T2"]
    assert ds.proteins.view("sequence") == ["MK", "MA", "MV", "MT", "MU"]
    assert not ds.proteins.has("taxon")
    # MF: proteins with an MF annotation are P1, P3, T1 (hand-read from the fixture above)
    m = ds.labels["mf"]
    assert m.proteins.tolist() == ["P1", "P3", "T1"]
    assert m.terms.terms.tolist() == ["GO:0003674", "GO:0003824", "GO:0016301"]
    assert m.matrix.toarray().tolist() == [[0, 0, 1], [0, 0, 1], [0, 1, 0]]  # direct; P3's alt id -> GO:0016301
    assert ds.labels_propagated["mf"].matrix.toarray().tolist() == [[1, 1, 1], [1, 1, 1], [1, 1, 0]]
    assert ds.labels_propagated["mf"].kind == "labels"
    assert ds.term_space["mf"].terms.tolist() == ["GO:0003824", "GO:0016301", "GO:0003674"]  # terms.pkl order
    assert ds.term_space["bp"].terms.tolist() == ["GO:0009987"] and ds.term_space["cc"].terms.tolist() == ["GO:0005622"]
    assert ds.labels["cc"].proteins.tolist() == ["P2", "P3", "T2"]
    assert ds.labels["cc"].matrix.toarray().tolist() == [[0, 1], [0, 1], [0, 1]]
    # dropped: GO:0000001 (obsolete) and GO:0777777 (unknown); alt id resolved once in direct and once in propagated
    assert ds.meta["direct_label_resolution"] == {"unknown": 1, "obsolete": 1, "alt_resolved": 1}
    assert ds.meta["propagated_label_resolution"] == {"unknown": 0, "obsolete": 0, "alt_resolved": 1}
    sp = ds.splits["time_cafa3"]
    assert dict(zip(sp.proteins.tolist(), sp.fold.tolist())) == {"P1": "train", "P2": "train", "P3": "valid", "T1": "test", "T2": "test"}
    assert ds.fold_counts("time_cafa3", "mf") == {"train": 1, "valid": 1, "test": 1}
    h = ds.proteins.views["hits:diamond"]
    assert h.table.sort("query")["query"].to_list() == ["P3", "T1"]
    assert h.table["pident"].null_count() == 2 and h.table.filter(h.table["query"] == "T1")["bitscore"].to_list() == [50.5]
    assert ds.meta["source"]["files"]["go.obo"] == file_sha256(OBO)
    # save/load keeps all of it
    from deepgolab.datasets import Dataset

    ds.save(tmp_path / "out")
    e = Dataset.load(tmp_path / "out")
    assert (e.labels["mf"].matrix != ds.labels["mf"].matrix).nnz == 0
    assert e.splits["time_cafa3"].counts() == {"test": 2, "train": 2, "valid": 1}


def test_union_find_groups_threshold_is_inclusive_and_ignores_self_and_outsiders(tmp_path):
    f = tmp_path / "sim"
    f.write_text("A\tB\t60\nB\tC\t49.9\nD\tE\t50.0\nA\tA\t100\nA\tZ\t99\n")  # Z is not in the dataset
    g = _union_find_groups(f, {"A", "B", "C", "D", "E"})
    assert g["A"] == g["B"] and g["D"] == g["E"]
    assert len({g["A"], g["C"], g["D"]}) == 3


def test_deepgozero_builder(tmp_path, server, store):
    url, www, _ = server
    d = tmp_path / "src"
    (d / "data").mkdir(parents=True)
    (d / "data" / "go.obo").write_bytes(OBO.read_bytes())
    pkl(d / "data" / "mf" / "interpros.pkl", interpros=["IPR1", "IPR2"])

    def part(aspect, fold, rows):
        pkl(d / "data" / aspect / f"{fold}_data.pkl", proteins=[r[0] for r in rows], sequences=[r[1] for r in rows],
            orgs=[r[2] for r in rows], interpros=[r[3] for r in rows], exp_annotations=[r[4] for r in rows],
            prop_annotations=[r[5] for r in rows])

    kin = ["GO:0003674", "GO:0003824", "GO:0016301"]
    part("mf", "train", [("A_X", "MK", "9606", ["IPR1"], ["GO:0016301"], kin)])
    part("mf", "valid", [("B_X", "MA", "10090", [], ["GO:0003824"], kin[:2])])
    part("mf", "test", [("C_X", "MV", "", ["IPR2", "IPR1"], ["GO:0099999"], ["GO:0003674", "GO:0003824", "GO:0099999"])])
    part("bp", "train", [("A_X", "MK", "9606", ["IPR1"], ["GO:0009987"], ["GO:0008150", "GO:0009987"])])
    part("bp", "valid", [("D_X", "MD", "7", [], ["GO:0000001"], ["GO:0008150"])])  # obsolete direct term
    part("bp", "test", [("E_X", "ME", "8", [], ["GO:0009987"], ["GO:0008150", "GO:0009987"])])
    part("cc", "train", [("A_X", "MK", "9606", ["IPR1"], ["GO:0005622"], ["GO:0005575", "GO:0005622"])])
    part("cc", "valid", [("E_X", "ME", "8", [], ["GO:0005622"], ["GO:0005575", "GO:0005622"])])
    part("cc", "test", [("D_X", "MD", "7", [], ["GO:0005622"], ["GO:0005575", "GO:0005622"])])
    for a, gos in (("mf", ["GO:0003824", "GO:0016301"]), ("bp", ["GO:0009987"]), ("cc", ["GO:0005622"])):
        pkl(d / "data" / a / "terms.pkl", gos=gos)
        (d / "data" / a / "test_diamond.res").write_text("Q1\tT1\t55.5\t41.2\n")
    # sim: C_X (MF test) and E_X (BP train? no: BP test) are linked; they are never in the same aspect's folds
    # in conflict: MF has A,B,C and BP has A,D,E, CC has A,E,D. Link A-B? no. D-E 99 would span BP valid/test.
    (d / "data" / "swissprot_exp.sim").write_text("A_X\tB_X\t30\nC_X\tE_X\t99\nD_X\tE_X\t49\n")
    tar_dir(d, www / "a.tar.gz")
    ds = build_dgz(lock(tmp_path / "l.yaml", "deepgozero_swissprot", "data", url + "/a.tar.gz"))

    assert ds.ontology_release() == RELEASE
    assert ds.proteins.ids.tolist() == ["A_X", "B_X", "C_X", "D_X", "E_X"]
    assert ds.proteins.view("taxon") == [9606, 10090, None, 7, 8]  # C_X has an empty 'orgs' field
    dom = ds.proteins.view("domains")
    assert dom.toarray().tolist() == [[1, 0], [0, 0], [1, 1], [0, 0], [0, 0]]
    assert ds.term_space["mf"].terms.tolist() == ["GO:0003824", "GO:0016301"]
    mf = ds.labels["mf"]
    assert mf.proteins.tolist() == ["A_X", "B_X", "C_X"] and mf.terms.terms.tolist() == ["GO:0003674", "GO:0003824", "GO:0016301"]
    assert mf.matrix.toarray().tolist() == [[0, 0, 1], [0, 1, 0], [0, 0, 1]]  # C_X: alt id GO:0099999 -> GO:0016301
    assert ds.labels_propagated["mf"].matrix.toarray().tolist() == [[1, 1, 1], [1, 1, 0], [1, 1, 1]]
    assert ds.labels["bp"].matrix.toarray().tolist() == [[0, 1], [0, 0], [0, 1]]  # D_X's only direct term is obsolete -> empty row kept
    assert ds.meta["direct_label_resolution"] == {"unknown": 0, "obsolete": 1, "alt_resolved": 1}
    for a, expected in (("mf", {"train": 1, "valid": 1, "test": 1}), ("bp", {"train": 1, "valid": 1, "test": 1})):
        assert ds.fold_counts(f"identity50_{a}", a) == expected
    assert ds.splits["identity50_cc"].counts() == {"train": 1, "valid": 1, "test": 1}
    # 3 proteins per aspect, links >= 50: only C_X-E_X, which are never in one aspect together -> 3 groups, none split
    assert ds.meta["groups"] == {a: {"n_groups": 3, "groups_spanning_folds": 0} for a in ("mf", "bp", "cc")}
    h = ds.proteins.views["hits:diamond_mf"]
    assert h.table["pident"].to_list() == [pytest.approx(41.2, abs=1e-4)] and h.table["bitscore"].to_list() == [pytest.approx(55.5)]
    assert set(ds.proteins.views) == {"sequence", "taxon", "domains", "hits:diamond_mf", "hits:diamond_bp", "hits:diamond_cc"}
    # DeepGO-SE uses the same layout; the root directory (the one holding go.obo) is found automatically
    from deepgolab.datasets.deepgozero import build_se

    se = build_se(lock(tmp_path / "l2.yaml", "deepgo_se", "training_data", url + "/a.tar.gz"))
    assert se.name == "deepgo_se" and "nohit_mf" in se.splits
    assert (se.labels["mf"].matrix != ds.labels["mf"].matrix).nnz == 0
