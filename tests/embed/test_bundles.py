import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from deepgolab.features import bundles
from deepgolab.snapshot import ChecksumError


def test_pinned_bundles():
    catalog = bundles.catalog()
    assert len(catalog) >= 6
    for name, meta in catalog.items():
        assert meta["file"] == name + ".npz"
        assert len(bytes.fromhex(meta["sha256"])) == 32
        assert meta["bytes"] > 0 and meta["proteins"] > 0
    assert catalog["hifinn-83-esm2-t33-l32"]["layer"] == 32
    assert catalog["dpfunc-mf-test1-32"]["layer"] == 31


def test_feature_mirror_and_local_checks(tmp_path, monkeypatch):
    path = tmp_path / "example.npz"
    path.write_bytes(b"abc")
    meta = {"file": path.name, "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    monkeypatch.setattr(bundles, "catalog", lambda: {"example": meta})
    with pytest.raises(ValueError):
        bundles.resolve("example")
    with pytest.raises(ValueError):
        bundles.resolve("unknown", directory=tmp_path)
    assert bundles.resolve("example", directory=tmp_path) == path
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            cached = bundles.resolve("example", base_url=url, root=tmp_path / "cache")
            assert cached != path and cached.read_bytes() == b"abc"
        finally:
            server.shutdown()
            worker.join()
    path.write_bytes(b"xyz")
    with pytest.raises(ChecksumError):
        bundles.resolve("example", directory=tmp_path)
