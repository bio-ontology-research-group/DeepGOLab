import hashlib
import io
import sys
import tarfile
import types
import zipfile
from datetime import date

import pytest
import yaml
from deepgolab.snapshot import ChecksumError, LeakError, Snapshot, UnsafeArchiveError, safe_extract

PAYLOAD = b"hello protfunc\n" * 1000  # 15000 bytes
SHA = hashlib.sha256(PAYLOAD).hexdigest()  # computed with hashlib here, independent of the code under test


def write_lock(path, url, **res):
    r = {"name": "blob", "url": url, "filename": "blob.bin", "as_of": "2020-01-01"}
    r.update(res)
    path.write_text(yaml.safe_dump({"name": "t", "resources": [r]}))
    return path


def test_lockfile_round_trip(tmp_path):
    p = write_lock(tmp_path / "a.yaml", "http://x/blob", sha256=SHA, size=15000, release="r1", unpack=None)
    s = Snapshot.load(p)
    r = s.resource("blob")
    assert (r.sha256, r.size, r.as_of, r.release, r.filename) == (SHA, 15000, date(2020, 1, 1), "r1", "blob.bin")
    s.save(tmp_path / "b.yaml")
    s2 = Snapshot.load(tmp_path / "b.yaml")
    assert s2.spec == s.spec
    with pytest.raises(KeyError):
        s.resource("nope")


def test_lockfile_rejects_bad_sha_and_unknown_keys(tmp_path):
    with pytest.raises(ValueError):
        Snapshot.load(write_lock(tmp_path / "a.yaml", "http://x", sha256="abc"))
    with pytest.raises(ValueError):
        Snapshot.load(write_lock(tmp_path / "b.yaml", "http://x", surprise=1))


def test_first_fetch_pins_hash_and_size(server, store, tmp_path):
    url, www, _ = server
    (www / "blob").write_bytes(PAYLOAD)
    lock = write_lock(tmp_path / "a.yaml", url + "/blob")
    s = Snapshot.load(lock)
    s.fetch()
    # content-addressed location
    p = s.path("blob")
    assert p == store / "resources" / SHA[:2] / SHA / "blob.bin"
    assert p.read_bytes() == PAYLOAD
    # lockfile on disk now carries the pin
    pinned = yaml.safe_load(lock.read_text())["resources"][0]
    assert pinned["sha256"] == SHA and pinned["size"] == len(PAYLOAD)
    # reload: pinned; fetching again does not hit the server
    s2 = Snapshot.load(lock)
    n = len(server[2])
    s2.fetch()
    assert len(server[2]) == n


def test_mismatch_after_pin_fails(server, store, tmp_path):
    url, www, _ = server
    (www / "blob").write_bytes(PAYLOAD)
    lock = write_lock(tmp_path / "a.yaml", url + "/blob")
    Snapshot.load(lock).fetch()
    # the server content changes; a fresh store must refuse it
    (www / "blob").write_bytes(PAYLOAD + b"tampered")
    fresh = tmp_path / "store2"
    s = Snapshot.load(lock)
    s._root = fresh
    with pytest.raises(ChecksumError):
        s.fetch()
    assert not (fresh / "resources" / SHA[:2] / SHA / "blob.bin").exists()  # nothing was stored


def test_size_mismatch_without_hash_fails(server, store, tmp_path):
    url, www, _ = server
    (www / "blob").write_bytes(PAYLOAD)
    s = Snapshot.load(write_lock(tmp_path / "a.yaml", url + "/blob", size=14999))
    with pytest.raises(ChecksumError):
        s.fetch()


def test_resume_partial_download(server, store, tmp_path):
    url, www, log = server
    (www / "blob").write_bytes(PAYLOAD)
    s = Snapshot.load(write_lock(tmp_path / "a.yaml", url + "/blob", sha256=SHA, size=15000))
    part = s._part_path(s.resource("blob"))
    part.write_bytes(PAYLOAD[:6000])  # an interrupted earlier download
    s.fetch()
    assert s.path("blob").read_bytes() == PAYLOAD
    assert log[-1][1] == "bytes=6000-"  # only the rest was requested
    assert not part.exists()


def test_assert_not_after(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(yaml.safe_dump({"name": "t", "resources": [
        {"name": "old", "url": "http://x/1", "as_of": "2016-06-01"},
        {"name": "new", "url": "http://x/2", "as_of": "2021-11-16"},
        {"name": "undated", "url": "http://x/3"}]}))
    s = Snapshot.load(p)
    s.assert_not_after(date(2016, 6, 1), ["old"])  # equal date is fine
    s.assert_not_after(date(2022, 1, 1), ["old", "new"])
    with pytest.raises(LeakError, match="new"):
        s.assert_not_after(date(2020, 12, 31))
    with pytest.raises(LeakError, match="undated"):
        s.assert_not_after(date(2030, 1, 1))


def make_tar(entries, links=()):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in entries:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for name, target in links:
            ti = tarfile.TarInfo(name)
            ti.type = tarfile.SYMTYPE
            ti.linkname = target
            tf.addfile(ti)
    return buf.getvalue()


@pytest.mark.parametrize("bad", ["../evil.txt", "/abs/evil.txt", "a/../../evil.txt"])
def test_unpack_rejects_escaping_paths(tmp_path, bad):
    arc = tmp_path / "a.tar.gz"
    arc.write_bytes(make_tar([("ok.txt", b"1"), (bad, b"x")]))
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(UnsafeArchiveError):
        safe_extract(arc, dest, "tar.gz")
    assert not (tmp_path / "evil.txt").exists()


def test_unpack_rejects_escaping_symlink(tmp_path):
    arc = tmp_path / "a.tar.gz"
    arc.write_bytes(make_tar([("ok.txt", b"1")], links=[("d/link", "../../etc/passwd")]))
    with pytest.raises(UnsafeArchiveError):
        safe_extract(arc, tmp_path / "out", "tar.gz")


def test_unpack_zip_rejects_dotdot(tmp_path):
    arc = tmp_path / "a.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(UnsafeArchiveError):
        safe_extract(arc, tmp_path / "out", "zip")


def test_unpack_members_selection_and_fetch(server, store, tmp_path):
    url, www, _ = server
    (www / "a.tar.gz").write_bytes(make_tar([("data/keep.txt", b"K"), ("data/big.bin", b"B" * 100), ("data/sub/keep2.txt", b"K2")]))
    lock = tmp_path / "a.yaml"
    lock.write_text(yaml.safe_dump({"name": "t", "resources": [
        {"name": "arc", "url": url + "/a.tar.gz", "unpack": "tar.gz", "members": ["data/keep*.txt", "data/sub/*"]}]}))
    s = Snapshot.load(lock)
    s.fetch()
    d = s.path("arc")
    assert sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()) == ["data/keep.txt", "data/sub/keep2.txt"]
    assert (d / "data/keep.txt").read_bytes() == b"K"
    assert s.archive_path("arc").exists()
    # changing the selection re-extracts
    s.resource("arc").members = ["data/big.bin"]
    s.fetch()
    assert [p.name for p in d.rglob("*") if p.is_file()] == ["big.bin"]


def test_ontology_is_loaded_lazily_from_the_resource(server, store, tmp_path, monkeypatch):
    url, www, _ = server
    (www / "go.obo").write_bytes(b"format-version: 1.2\n")
    lock = tmp_path / "a.yaml"
    lock.write_text(yaml.safe_dump({"name": "t", "resources": [{"name": "go", "url": url + "/go.obo", "as_of": "2020-01-01"}]}))
    calls = []
    fake = types.ModuleType("deepgolab.ontology")

    class Ontology:  # stand-in for the other package's class
        @classmethod
        def load(cls, path, name=None, relations=("is_a", "part_of")):
            calls.append((path, relations))
            return "ONTOLOGY"

    fake.Ontology = Ontology
    monkeypatch.setitem(sys.modules, "deepgolab.ontology", fake)
    s = Snapshot.load(lock)
    s.fetch()
    assert s.ontology("go", relations=("is_a",)) == "ONTOLOGY"
    assert calls == [(s.path("go"), ("is_a",))]
