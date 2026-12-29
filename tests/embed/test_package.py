"""Packaging an EmbeddingStore for download, and installing it again.

Checked against values computed here, not against the code under test: the packed `pooled.npy` is
read with plain numpy and compared row by row with what the source store returns, the index's
`length` / `truncated` columns are compared with the FASTA, and the manifest's sha256 are
recomputed with `hashlib`.
"""
from __future__ import annotations

import hashlib
import json
import tarfile

import numpy as np
import pyarrow.parquet as pq
import pytest
from deepgolab.features import package
from deepgolab.features.store import EmbeddingStore, seq_key

SEQS = ["MKV", "ACDEFGHIKLMNPQRSTVWY", "M" * 30, "MKWVTFISLLFLFSSAYS", "GG"]
MAX_LEN = 20


@pytest.fixture
def filled_store(tmp_path):
    root = tmp_path / "stores"
    st = EmbeddingStore(root, "toy.L-1.mean.len20.float16", dim=4, dtype="float16",
                        config={"model": "toy", "layer": -1, "pooling": "mean", "max_len": MAX_LEN,
                                "long": "truncate", "dtype": "float16"})
    keys = [seq_key(s) for s in SEQS]
    rng = np.random.default_rng(0)
    vals = rng.normal(size=(len(SEQS), 4)).astype(np.float16)
    for i in range(0, len(keys), 2):            # several `put` calls -> several index parts
        st.put(keys[i:i + 2], vals[i:i + 2])
    fasta = tmp_path / "seqs.fasta"
    fasta.write_text("".join(f">{k}\n{s}\n" for k, s in zip(keys, SEQS)))
    return st, keys, vals, fasta


def test_pack_writes_three_files_with_correct_rows_and_index(filled_store, tmp_path):
    st, keys, vals, fasta = filled_store
    man = package.pack(st.dir, tmp_path / "packed", fasta=fasta,
                       stats={"revision": "cafe1234", "device": "cuda", "seconds": 1.0})
    d = tmp_path / "packed" / st.dir.name

    assert sorted(p.name for p in d.iterdir()) == ["index.parquet", "manifest.json", "pooled.npy"]
    arr = np.load(d / "pooled.npy")
    assert arr.shape == (len(SEQS), 4) and arr.dtype == np.float16

    idx = pq.read_table(d / "index.parquet").to_pydict()
    assert idx["row"] == list(range(len(SEQS)))
    # every row of the packed array is the vector the source store holds for that key
    for k, r in zip(idx["key"], idx["row"]):
        np.testing.assert_array_equal(arr[r], st.get([k], dtype=None)[0])
    # lengths and the truncation flag come from the FASTA, hand-checked against MAX_LEN = 20
    want_len = {seq_key(s): len(s) for s in SEQS}
    assert dict(zip(idx["key"], idx["length"])) == want_len
    assert dict(zip(idx["key"], idx["truncated"])) == {k: v > 20 for k, v in want_len.items()}
    assert man["n_truncated"] == 1 and man["n_proteins"] == 5     # only "M" * 30 is longer than 20
    assert man["residues"] == sum(len(s) for s in SEQS)
    assert man["model"] == "toy" and man["model_revision"] == "cafe1234" and man["dtype"] == "float16"

    for fn, rec in man["files"].items():
        assert rec["sha256"] == hashlib.sha256((d / fn).read_bytes()).hexdigest()
        assert rec["size"] == (d / fn).stat().st_size
    tgz = tmp_path / "packed" / f"{st.dir.name}.tar.gz"
    assert man["archive"]["sha256"] == hashlib.sha256(tgz.read_bytes()).hexdigest()
    with tarfile.open(tgz) as tar:
        assert sorted(tar.getnames()) == sorted(f"{st.dir.name}/{f}" for f in
                                                ("manifest.json", "index.parquet", "pooled.npy"))


def test_install_gives_back_a_readable_writable_store(filled_store, tmp_path):
    st, keys, vals, fasta = filled_store
    package.pack(st.dir, tmp_path / "packed", fasta=fasta)
    root = tmp_path / "installed"
    root.mkdir()
    dest = package.install(tmp_path / "packed" / st.dir.name, root)

    back = EmbeddingStore(root, dest.name, create=False)
    assert len(back) == len(SEQS)
    np.testing.assert_array_equal(back.get(keys, dtype=None), st.get(keys, dtype=None))
    # and it is a normal store: a new sequence can be added on top of the downloaded rows
    new = seq_key("WWWW")
    assert back.missing(keys + [new]) == [new]
    back.put([new], np.ones((1, 4), np.float16))
    assert len(back) == len(SEQS) + 1


def test_install_detects_a_corrupted_download(filled_store, tmp_path):
    st, keys, vals, fasta = filled_store
    package.pack(st.dir, tmp_path / "packed", fasta=fasta)
    d = tmp_path / "packed" / st.dir.name
    raw = bytearray((d / "pooled.npy").read_bytes())
    raw[-1] ^= 0xFF
    (d / "pooled.npy").write_bytes(bytes(raw))
    (tmp_path / "installed").mkdir()
    with pytest.raises(ValueError, match="sha256"):
        package.install(d, tmp_path / "installed")


def test_install_accepts_the_directory_an_archive_unpacks_into(filled_store, tmp_path):
    st, keys, vals, fasta = filled_store
    package.pack(st.dir, tmp_path / "packed", fasta=fasta)
    unpacked = tmp_path / "unpacked"
    with tarfile.open(tmp_path / "packed" / f"{st.dir.name}.tar.gz") as tar:
        tar.extractall(unpacked, filter="data")
    (tmp_path / "installed").mkdir()
    dest = package.install(unpacked, tmp_path / "installed")       # one level deeper, found by itself
    assert len(EmbeddingStore(tmp_path / "installed", dest.name, create=False)) == len(SEQS)


def test_pack_refuses_a_fasta_that_does_not_cover_the_store(filled_store, tmp_path):
    st, keys, vals, fasta = filled_store
    short = tmp_path / "short.fasta"
    short.write_text(f">{keys[0]}\n{SEQS[0]}\n")
    with pytest.raises(ValueError, match="not in"):
        package.pack(st.dir, tmp_path / "packed2", fasta=short)


def test_fetch_store_says_what_to_do_while_the_url_is_a_placeholder(tmp_path):
    snap = tmp_path / "embeddings.yaml"
    snap.write_text("name: embeddings\nresources:\n- name: toy\n  url: PLACEHOLDER_DECIDE_THE_HOST\n")
    with pytest.raises(RuntimeError, match="no download URL yet"):
        package.fetch_store("toy", snapshot=snap)


def test_manifest_is_json_and_self_describing(filled_store, tmp_path):
    st, keys, vals, fasta = filled_store
    package.pack(st.dir, tmp_path / "packed", fasta=fasta)
    man = json.loads((tmp_path / "packed" / st.dir.name / "manifest.json").read_text())
    for field in ("encoder_id", "model", "layer", "pooling", "max_len", "dtype", "dim",
                  "n_proteins", "tool_versions", "files", "key"):
        assert field in man, field
    assert man["tool_versions"]["numpy"] == np.__version__


def test_fetch_store_downloads_verifies_and_installs_a_real_archive(filled_store, tmp_path, monkeypatch):
    """The whole lockfile path, with a file:// url standing in for the (undecided) host.

    Checks what a user would get: the installed store holds exactly the packed vectors, and the
    sha256 in the lockfile is the one `hashlib` computes for the archive that was served.
    """
    st, keys, vals, fasta = filled_store
    man = package.pack(st.dir, tmp_path / "packed", fasta=fasta)
    tgz = tmp_path / "packed" / man["archive"]["name"]
    assert hashlib.sha256(tgz.read_bytes()).hexdigest() == man["archive"]["sha256"]

    snap = tmp_path / "embeddings.yaml"
    snap.write_text(
        "name: embeddings\nresources:\n"
        f"- name: toy\n  url: file://{tgz}\n  sha256: {man['archive']['sha256']}\n"
        f"  size: {man['archive']['size']}\n  filename: {man['archive']['name']}\n  unpack: tar.gz\n")
    data = tmp_path / "data"
    monkeypatch.setenv("PROTFUNC_DATA", str(data))

    store = package.fetch_store("toy", snapshot=snap)
    assert store.encoder == st.dir.name
    assert len(store) == len(keys)
    np.testing.assert_array_equal(store.get(keys), vals.astype(np.float32))
    assert (data / "embeddings" / st.dir.name / "manifest.json").exists()

    store2 = package.fetch_store("toy", snapshot=snap)   # second call: already installed, no refetch
    assert len(store2) == len(keys)


def test_the_committed_embeddings_lockfile_is_valid_and_has_no_real_url_yet():
    """`snapshots/embeddings.yaml` loads, pins every resource, and still says the host is undecided.

    The URLs are placeholders on purpose (see reports/embed.md).  This fails the day somebody fills
    one in without also pinning the sha256 and size of what is actually served.
    """
    from pathlib import Path

    from deepgolab.snapshot import Snapshot

    snap = Snapshot.load(Path(__file__).resolve().parents[2] / "snapshots" / "embeddings.yaml")
    assert set(snap.resources) == {"esm2_t33_650M", "prot_t5_xl_u50", "esm1b_t33_650M", "esm2_t36_3B"}
    for name, r in snap.resources.items():
        assert r.sha256 and r.size and r.as_of and r.unpack == "tar.gz", name
        assert r.file_name().endswith(".tar.gz"), name
        assert "116400 sequences" in (r.release or ""), name
        if not r.url.startswith("PLACEHOLDER"):
            assert r.url.startswith("https://"), f"{name}: a real url must be https"
