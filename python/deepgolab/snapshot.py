"""Snapshots: lockfiles of downloadable resources, fetched into a content-addressed store.

A snapshot is a YAML file::

    name: cafa3_deepgoplus
    description: ...
    resources:
      - {name: data, url: https://..., sha256: <hex>|null, size: 123|null, as_of: 2017-11-15,
         release: "...", filename: data.tar.gz, unpack: tar.gz|zip|null, members: [glob, ...],
         as_of_note: "how the date was determined"}

* `Snapshot.fetch` downloads to ``$PROTFUNC_DATA/resources/<sha256[:2]>/<sha256>/<filename>``
  (default root ``~/.cache/protfunc``), resumable (HTTP Range), verified, moved into place atomically.
* The first fetch of a resource without ``sha256`` pins sha256 and size into the lockfile; every later
  fetch whose content differs raises `ChecksumError`.
* ``unpack`` extracts a tar.gz/zip into ``<store dir>/unpacked/`` after safety checks (no absolute
  paths, no ``..``, no links leaving the target, no device files); ``members`` limits extraction to
  names matching one of the glob patterns (saves disk).
* `assert_not_after` is the leakage guard: it raises `LeakError` when a resource is newer than a cutoff.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable
from datetime import date
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

if TYPE_CHECKING:  # pragma: no cover
    from deepgolab.ontology import Ontology

CHUNK = 1 << 20


class LeakError(RuntimeError):
    """A resource is newer than the cutoff it is supposed to respect."""


class ChecksumError(RuntimeError):
    """Downloaded bytes do not match the sha256 or size pinned in the lockfile."""


class UnsafeArchiveError(RuntimeError):
    """An archive member would be written outside the target directory (or is a device/escaping link)."""


def data_root() -> Path:
    """`$PROTFUNC_DATA` (default ``~/.cache/protfunc``)."""
    return Path(os.environ.get("PROTFUNC_DATA") or Path.home() / ".cache" / "protfunc")


class Resource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    sha256: str | None = None
    size: int | None = None
    as_of: date | None = None
    release: str | None = None
    filename: str | None = None  # default: last component of the url path
    unpack: Literal["tar.gz", "zip"] | None = None
    members: list[str] | None = None  # fnmatch patterns; only these archive members are extracted
    as_of_note: str | None = None  # how `as_of` was determined

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v):
        if v is not None:
            v = v.lower()
            if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
                raise ValueError("sha256 must be 64 hex characters")
        return v

    @field_validator("filename")
    @classmethod
    def _plain_name(cls, v):
        if v is not None and (os.sep in v or "/" in v or v in ("", ".", "..")):
            raise ValueError("filename must be a plain file name")
        return v

    def file_name(self) -> str:
        return self.filename or PurePosixPath(urllib.request.urlparse(self.url).path).name or self.name


class SnapshotFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    resources: list[Resource]

    @field_validator("resources")
    @classmethod
    def _unique(cls, v):
        names = [r.name for r in v]
        if len(set(names)) != len(names):
            raise ValueError("duplicate resource names")
        return v


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


class Snapshot:
    """A loaded lockfile. Mutations (pinning) are written back to the same YAML file."""

    def __init__(self, spec: SnapshotFile, yaml_path: str | Path | None = None, root: str | Path | None = None):
        self.spec = spec
        self.yaml_path = Path(yaml_path) if yaml_path else None
        self._root = Path(root) if root else None

    # ---- lockfile -----------------------------------------------------------------------------
    @classmethod
    def load(cls, yaml_path: str | Path) -> Snapshot:
        p = Path(yaml_path)
        return cls(SnapshotFile.model_validate(yaml.safe_load(p.read_text())), p)

    def save(self, yaml_path: str | Path | None = None) -> None:
        p = Path(yaml_path) if yaml_path else self.yaml_path
        if p is None:
            raise ValueError("snapshot has no file; give a path")
        doc = self.spec.model_dump(mode="json", exclude_none=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, width=110))
        os.replace(tmp, p)
        self.yaml_path = p

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def resources(self) -> dict[str, Resource]:
        return {r.name: r for r in self.spec.resources}

    def resource(self, name: str) -> Resource:
        try:
            return self.resources[name]
        except KeyError:
            raise KeyError(f"snapshot {self.name!r} has no resource {name!r}; have {sorted(self.resources)}") from None

    @property
    def root(self) -> Path:
        return self._root or data_root()

    # ---- paths --------------------------------------------------------------------------------
    def _dir(self, r: Resource) -> Path:
        if not r.sha256:
            raise FileNotFoundError(f"resource {r.name!r} is not pinned yet; call fetch() first")
        return self.root / "resources" / r.sha256[:2] / r.sha256

    def archive_path(self, name: str) -> Path:
        """The downloaded file itself (the archive, if the resource is unpacked)."""
        r = self.resource(name)
        return self._dir(r) / r.file_name()

    def path(self, name: str) -> Path:
        """The file, or the directory of extracted members if the resource has `unpack`."""
        r = self.resource(name)
        p = self._dir(r)
        return p / "unpacked" if r.unpack else p / r.file_name()

    # ---- fetching -----------------------------------------------------------------------------
    def fetch(self, names: Iterable[str] | None = None, progress: bool = False) -> None:
        for name in list(names) if names is not None else [r.name for r in self.spec.resources]:
            self._fetch_one(self.resource(name), progress)

    def _fetch_one(self, r: Resource, progress: bool) -> None:
        if r.sha256:
            dest = self._dir(r) / r.file_name()
            if not dest.exists():
                self._download_verified(r, progress)
        else:
            self._download_and_pin(r, progress)
        if r.unpack:
            self._unpack(r)

    def _part_path(self, r: Resource) -> Path:
        key = hashlib.sha256(r.url.encode()).hexdigest()[:16]
        d = self.root / "resources" / "_partial"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{key}.part"

    def _download(self, r: Resource, progress: bool) -> Path:
        """Download (resuming a partial file) and return the path of the complete partial file."""
        part = self._part_path(r)
        for _attempt in range(2):
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(r.url, headers={"User-Agent": "protfunc-snapshot"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            try:
                resp = urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code == 416 and have:  # range not satisfiable: partial is complete or stale
                    if r.size is not None and have == r.size:
                        return part
                    part.unlink()
                    continue
                raise
            with resp:
                if have and resp.status != 206:  # server ignored Range: start over
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                bar = None
                if progress:
                    from tqdm import tqdm

                    total = resp.headers.get("Content-Length")
                    bar = tqdm(total=int(total) + have if total else None, initial=have, unit="B", unit_scale=True)
                with open(part, mode) as f:
                    while chunk := resp.read(CHUNK):
                        f.write(chunk)
                        if bar:
                            bar.update(len(chunk))
                if bar:
                    bar.close()
            return part
        raise ChecksumError(f"could not download {r.url}")

    def _download_verified(self, r: Resource, progress: bool) -> None:
        part = self._download(r, progress)
        size, digest = part.stat().st_size, _sha256_of(part)
        if r.size is not None and size != r.size or digest != r.sha256:
            bad = part.with_suffix(".bad")
            os.replace(part, bad)
            raise ChecksumError(
                f"{r.name}: expected sha256 {r.sha256} size {r.size}, got {digest} size {size} "
                f"(kept as {bad}; remove it, or re-pin deliberately by deleting sha256 from the lockfile)"
            )
        self._place(part, r)

    def _download_and_pin(self, r: Resource, progress: bool) -> None:
        part = self._download(r, progress)
        size, digest = part.stat().st_size, _sha256_of(part)
        if r.size is not None and size != r.size:
            raise ChecksumError(f"{r.name}: lockfile size {r.size}, downloaded {size}")
        r.sha256, r.size = digest, size
        self._place(part, r)
        if self.yaml_path is not None:
            self.save()

    def _place(self, part: Path, r: Resource) -> None:
        d = self._dir(r)
        d.mkdir(parents=True, exist_ok=True)
        os.replace(part, d / r.file_name())  # atomic on one filesystem (the store is one directory tree)

    # ---- unpacking ----------------------------------------------------------------------------
    def _unpack(self, r: Resource) -> None:
        target = self._dir(r) / "unpacked"
        marker = self._dir(r) / "unpacked.done"
        want = json.dumps({"format": r.unpack, "members": r.members}, sort_keys=True)
        if marker.exists() and marker.read_text() == want:
            return  # already extracted with exactly this member selection
        tmp = self._dir(r) / "unpacked.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        if target.exists():
            shutil.rmtree(target)
        tmp.mkdir()
        safe_extract(self._dir(r) / r.file_name(), tmp, r.unpack, r.members)
        os.replace(tmp, target)
        marker.write_text(want)

    # ---- leakage guard and ontology -----------------------------------------------------------
    def assert_not_after(self, cutoff: date, names: Iterable[str] | None = None) -> None:
        """Raise `LeakError` if a used resource has `as_of` later than `cutoff` (or no `as_of` at all)."""
        bad = []
        for name in list(names) if names is not None else [r.name for r in self.spec.resources]:
            r = self.resource(name)
            if r.as_of is None:
                bad.append(f"{name} (no as_of date)")
            elif r.as_of > cutoff:
                bad.append(f"{name} (as_of {r.as_of})")
        if bad:
            raise LeakError(f"resources newer than cutoff {cutoff}: " + ", ".join(bad))

    def ontology(self, name: str = "go", relations=("is_a", "part_of")) -> Ontology:
        from deepgolab.ontology import Ontology  # lazy: owned by another package

        return Ontology.load(self.path(name), relations=tuple(relations))


def _check_member_name(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":"):
        raise UnsafeArchiveError(f"absolute path in archive: {name!r}")
    if ".." in p.parts or "\\" in name and ".." in name.split("\\"):
        raise UnsafeArchiveError(f"'..' in archive path: {name!r}")
    return p


def _link_escapes(member_name: str, link: str) -> bool:
    if link.startswith("/"):
        return True
    base = PurePosixPath(member_name).parent
    depth = len(base.parts)
    for part in PurePosixPath(link).parts:
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        elif part != ".":
            depth += 1
    return False


def _wanted(name: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatchcase(name, pat) for pat in patterns)


def safe_extract(archive: Path, dest: Path, fmt: str, members: list[str] | None = None) -> list[str]:
    """Extract `archive` (tar.gz or zip) into `dest`; return the extracted member names.

    The whole member list is validated first (absolute paths, `..`, links leaving `dest`, device and
    fifo entries are rejected, even for members that would be skipped by `members`).
    """
    done: list[str] = []
    dest = dest.resolve()
    if fmt == "tar.gz":
        with tarfile.open(archive, "r:gz") as tf:
            for m in tf:  # streaming pass: validate every member, extract the wanted regular files
                _check_member_name(m.name)
                if m.isdev() or m.isfifo():
                    raise UnsafeArchiveError(f"device or fifo in archive: {m.name!r}")
                if m.issym() and _link_escapes(m.name, m.linkname):
                    raise UnsafeArchiveError(f"symlink leaves target directory: {m.name!r} -> {m.linkname!r}")
                if m.islnk():
                    _check_member_name(m.linkname)  # hard link target must be a safe relative path
                if not m.isfile() or not _wanted(m.name, members):
                    continue  # directories are created on demand; links are never recreated
                out = (dest / m.name).resolve()
                if dest not in out.parents:
                    raise UnsafeArchiveError(f"member escapes target: {m.name!r}")
                out.parent.mkdir(parents=True, exist_ok=True)
                with open(out, "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f, CHUNK)
                os.chmod(out, 0o644)
                done.append(m.name)
    elif fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            for zi in infos:
                _check_member_name(zi.filename)
            for zi in infos:
                if zi.is_dir() or not _wanted(zi.filename, members):
                    continue
                out = (dest / zi.filename).resolve()
                if dest not in out.parents:
                    raise UnsafeArchiveError(f"member escapes target: {zi.filename!r}")
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(zi) as src, open(out, "wb") as f:
                    shutil.copyfileobj(src, f, CHUNK)
                done.append(zi.filename)
    else:
        raise ValueError(f"unknown archive format {fmt!r}")
    return done
