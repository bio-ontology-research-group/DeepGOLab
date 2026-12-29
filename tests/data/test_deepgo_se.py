"""The DeepGO-SE builder on a tiny archive with the real layout: streamed aspect pickles (never unpacked),
the `esm2` column going into the EmbeddingStore, the saved dataset finding its embeddings again.
Expected values are computed by hand from the fixture below."""
import hashlib
import tarfile

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from deepgolab.datasets.base import Dataset
from deepgolab.datasets.deepgozero import ESM2_VIEW, build_se
from deepgolab.features.store import seq_key
import yaml
from deepgolab.snapshot import Snapshot
from test_builders import OBO, pkl  # noqa: E402


def lock(path, name, rname, url):
    """Like the lockfile of the real snapshot: only the small members are unpacked."""
    path.write_text(yaml.safe_dump({"name": name, "resources": [
        {"name": rname, "url": url, "unpack": "tar.gz", "as_of": "2021-11-16", "filename": "a.tar.gz",
         "members": ["*go.obo", "*terms.pkl", "*interpros.pkl"]}]}))
    return Snapshot.load(path)

DIM = 2560
KIN = ["GO:0003674", "GO:0003824", "GO:0016301"]


def vec(i: int) -> np.ndarray:
    return np.full(DIM, float(i), dtype=np.float32) + np.arange(DIM, dtype=np.float32) / DIM


def make_archive(tmp_path, with_esm=True):
    d = tmp_path / "src" / "data"
    d.mkdir(parents=True)
    (d / "go.obo").write_bytes(OBO.read_bytes())
    pkl(d / "mf" / "interpros.pkl", interpros=["IPR1", "IPR2"])

    def part(aspect, fold, rows):
        cols = dict(proteins=[r[0] for r in rows], sequences=[r[1] for r in rows], orgs=[r[2] for r in rows],
                    interpros=[r[3] for r in rows], exp_annotations=[r[4] for r in rows],
                    prop_annotations=[r[5] for r in rows], esm=[np.zeros(3, np.float32) for _ in rows])
        if with_esm:
            cols["esm2"] = [vec(r[6]) for r in rows]
        pkl(d / aspect / f"{fold}_data.pkl", **cols)

    # (protein, sequence, taxon, interpros, direct, propagated, vector id)
    part("mf", "train", [("A_X", "MK", "9606", ["IPR1"], ["GO:0016301"], KIN, 1)])
    part("mf", "valid", [("B_X", "MA", "10090", [], ["GO:0003824"], KIN[:2], 2)])
    part("mf", "test", [("C_X", "MV", "7", ["IPR2"], ["GO:0016301"], KIN, 3)])
    part("bp", "train", [("A_X", "MK", "9606", ["IPR1"], ["GO:0009987"], ["GO:0008150", "GO:0009987"], 1)])
    part("bp", "valid", [("D_X", "MD", "7", [], ["GO:0009987"], ["GO:0008150", "GO:0009987"], 4)])
    part("bp", "test", [("E_X", "MV", "8", [], ["GO:0009987"], ["GO:0008150", "GO:0009987"], 3)])  # same sequence as C_X
    part("cc", "train", [("A_X", "MK", "9606", ["IPR1"], ["GO:0005622"], ["GO:0005575", "GO:0005622"], 1)])
    part("cc", "valid", [("E_X", "MV", "8", [], ["GO:0005622"], ["GO:0005575", "GO:0005622"], 3)])
    part("cc", "test", [("D_X", "MD", "7", [], ["GO:0005622"], ["GO:0005575", "GO:0005622"], 4)])
    for a, gos in (("mf", ["GO:0003824", "GO:0016301"]), ("bp", ["GO:0009987"]), ("cc", ["GO:0005622"])):
        pkl(d / a / "terms.pkl", gos=gos)
    (d / "mf" / "nextprot_data.pkl").write_bytes(b"not a pickle: must never be read")
    return tmp_path / "src"


def pack(src, dest):
    with tarfile.open(dest, "w:gz") as tf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(src)))


def test_embeddings_are_exposed_without_recomputing(tmp_path, server, store):
    url, www, _ = server
    pack(make_archive(tmp_path), www / "a.tar.gz")
    ds = build_se(lock(tmp_path / "l.yaml", "deepgo_se", "training_data", url + "/a.tar.gz"))
    # counts: one protein per fold and aspect, 5 distinct proteins
    assert ds.proteins.ids.tolist() == ["A_X", "B_X", "C_X", "D_X", "E_X"]
    assert ds.fold_counts("nohit_mf", "mf") == {"train": 1, "valid": 1, "test": 1}
    v = ds.proteins.views[ESM2_VIEW]
    x = v.get(["C_X", "A_X", "E_X"])
    assert x.shape == (3, DIM) and x.dtype == np.float32
    # vectors are the ones in the pickles, bit for bit; C_X and E_X share a sequence hence a row
    assert np.array_equal(x, np.stack([vec(3), vec(1), vec(3)]))
    assert v.id_to_key["C_X"] == v.id_to_key["E_X"] == seq_key("MV")
    e = ds.meta["embedding"]
    assert e["dim"] == DIM and e["rows_in_store"] == 4  # MK, MA, MV, MD
    # the archive is read in sorted order bp, cc, mf; a row whose sequence is already stored is compared with it:
    # bp: MK, MD, MV are new; cc: MK, MV, MD are all stored (3); mf: MK, MV stored, MA new (2) = 5, none different
    assert e["same_sequence_other_aspect_compared"] == {"rows_compared": 5, "rows_different": 0}
    # the streamed members carry the sha256 of their bytes
    raw = (tmp_path / "src" / "data" / "mf" / "train_data.pkl").read_bytes()
    assert ds.meta["streamed_members_sha256"]["data/mf/train_data.pkl"] == hashlib.sha256(raw).hexdigest()
    # the big pickles are not unpacked, only go.obo, terms.pkl, interpros.pkl are
    unpacked = [p.name for p in (ds.ontology_path.parent).rglob("*") if p.is_file()]
    assert sorted(unpacked) == ["go.obo", "interpros.pkl", "terms.pkl", "terms.pkl", "terms.pkl"]


def test_saved_dataset_reopens_the_embedding_store(tmp_path, server, store, monkeypatch):
    url, www, _ = server
    pack(make_archive(tmp_path), www / "a.tar.gz")
    ds = build_se(lock(tmp_path / "l.yaml", "deepgo_se", "training_data", url + "/a.tar.gz"))
    d = ds.save(tmp_path / "saved")
    back = Dataset.load(d)
    assert np.array_equal(back.proteins.views[ESM2_VIEW].get(["B_X"]), vec(2)[None])
    # copied to another machine: the recorded store path is gone, $PROTFUNC_DATA/embeddings is used
    other = tmp_path / "other"
    (other).mkdir()
    import shutil

    shutil.copytree(store / "embeddings", other / "embeddings")
    shutil.rmtree(store / "embeddings")
    monkeypatch.setenv("PROTFUNC_DATA", str(other))
    assert np.array_equal(Dataset.load(d).proteins.views[ESM2_VIEW].get(["D_X"]), vec(4)[None])


def test_without_esm2_column_there_is_no_embedding_view(tmp_path, server, store):
    url, www, _ = server
    pack(make_archive(tmp_path, with_esm=False), www / "a.tar.gz")
    ds = build_se(lock(tmp_path / "l.yaml", "deepgo_se", "training_data", url + "/a.tar.gz"))
    assert ESM2_VIEW not in ds.proteins.views and "embedding" not in ds.meta


def test_wrong_embedding_dimension_is_refused(tmp_path, server, store, monkeypatch):
    url, www, _ = server
    monkeypatch.setattr("deepgolab.datasets.deepgozero.ESM2_DIM", 5)
    pack(make_archive(tmp_path), www / "a.tar.gz")
    with pytest.raises(ValueError, match="dimension"):
        build_se(lock(tmp_path / "l.yaml", "deepgo_se", "training_data", url + "/a.tar.gz"))


@pytest.mark.tools
def test_diamond_hits_test_vs_train_and_valid(tmp_path, monkeypatch):
    """A test protein that is a database protein's exact copy hits only that protein with 100 % identity;
    an unrelated one has no hit. (DIAMOND itself is the oracle here; needs `diamond` on PATH.)"""
    import shutil

    if shutil.which("diamond") is None:
        pytest.skip("diamond not installed")
    from deepgolab.datasets.deepgozero import _diamond_hits

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    s1 = "MKVLAAGIVGLLLAQPSFAEEKTYHIDGSNPLRRTQWYFCDNMKVLAAGIVGLLLAQ"
    s2 = "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVYLLPRRGPRLGVRATRKTSERSQPR"
    s3 = "WWHHCCMMYYFFWWHHCCMMYYFFWWHHCCMMYYFFWWHHCCMMYYFFWWHHCCMMYYFF"
    frames = {}
    for a in ("mf", "bp", "cc"):
        frames[(a, "train")] = {"proteins": ["P1"], "sequences": [s1]}
        frames[(a, "valid")] = {"proteins": ["P2"], "sequences": [s2]}
        frames[(a, "test")] = {"proteins": ["Q1", "Q2"], "sequences": [s2, s3]}
    out = _diamond_hits(frames, evalue=10.0, threads=1, sensitivity="more-sensitive")
    t = out["hits:diamond_mf"].table
    assert t["query"].to_list() == ["Q1"] and t["target"].to_list() == ["P2"]
    assert t["pident"].to_list() == [pytest.approx(100.0)]
