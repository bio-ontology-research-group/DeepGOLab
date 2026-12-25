"""Fixtures for the data tests: a local HTTP server with Range support (no network is used)."""
from __future__ import annotations

import http.server
import re
import threading
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "data"


class _Handler(http.server.BaseHTTPRequestHandler):
    root: Path
    log: list

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):
        p = self.root / self.path.lstrip("/")
        if not p.is_file():
            self.send_error(404)
            return
        data = p.read_bytes()
        rng = self.headers.get("Range")
        self.log.append((self.path, rng))
        if rng:
            m = re.match(r"bytes=(\d+)-", rng)
            start = int(m.group(1))
            if start >= len(data):
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            body = data[start:]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def server(tmp_path):
    """Serve tmp_path/'www'; returns (base_url, www_dir, request_log)."""
    www = tmp_path / "www"
    www.mkdir()
    handler = type("H", (_Handler,), {"root": www, "log": []})
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", www, handler.log
    httpd.shutdown()


@pytest.fixture()
def store(tmp_path, monkeypatch):
    root = tmp_path / "store"
    monkeypatch.setenv("PROTFUNC_DATA", str(root))
    return root
