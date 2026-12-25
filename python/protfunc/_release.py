"""Ontology release id, shared by the ontology loader and the dataset builders."""
from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def obo_release_id(path: str | Path, name: str | None = None) -> str:
    """`<name>:<data-version>:<sha256[:8]>` as defined in docs/DESIGN.md (sha256 of the file as stored)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    version = date = ontology = None
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("["):
                break
            if line.startswith("data-version:"):
                version = line.split(":", 1)[1].strip()
            elif line.startswith("date:"):
                date = line.split(":", 1)[1].strip()
            elif line.startswith("ontology:"):
                ontology = line.split(":", 1)[1].strip()
    if version:
        version = re.sub(r"^releases/", "", version)
    elif date:
        m = re.match(r"(\d{2}):(\d{2}):(\d{4})", date)  # OBO date is dd:mm:yyyy hh:mm
        version = f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else "unknown"
    else:
        version = "unknown"
    if name is None:
        name = (ontology or path.name.split(".")[0]).split("/")[-1].split(".")[0].replace("-basic", "")
        name = re.sub(r"[_-]\d{4}-\d{2}-\d{2}$", "", name)
    return f"{name}:{version}:{file_sha256(path)[:8]}"
