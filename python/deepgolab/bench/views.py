"""Configurable benchmark protein views with provenance, digests, and incremental caching."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import numpy as np
import polars as pl
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from deepgolab.datasets.base import SparseView
from deepgolab.features.store import EmbeddingStore, EmbeddingView, encoder_id, seq_key
from deepgolab.hits import HitTable
from deepgolab.types import ProteinSet

__all__ = ["build_views"]

SCHEMA = "deepgolab.bench.views.v1"
_VIEW_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
_SEQ_RE = re.compile(r"^[A-Z]+$")
_TOKEN_RE = re.compile(r"^\S+$")
_HUB_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")
_RESERVED_VIEWS = frozenset({"sequence", "taxon"})


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_sha256(directory: Path) -> str:
    files = sorted(p for p in directory.rglob("*") if p.is_file() and not p.name.startswith("."))
    _req(bool(files), f"directory contains no files: {directory}")
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(directory).as_posix()}\0".encode() + bytes.fromhex(_file_sha256(p)))
    return h.hexdigest()


def _safe_tag(text: str, max_chars: int = 40) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._-")
    _req(bool(cleaned), f"identifier tag is empty after sanitization: {text!r}")
    return cleaned[:max_chars]


def _validate_rel_str(rel: str, field_name: str = "path") -> str:
    _req(
        bool(rel) and rel == rel.strip() and "\\" not in rel and "\x00" not in rel,
        f"bad {field_name}: {rel!r}",
    )
    p = Path(rel)
    _req(not p.is_absolute() and ".." not in p.parts, f"{field_name} must be relative to base: {rel!r}")
    norm = PurePosixPath(p.as_posix()).as_posix()
    _req(norm not in ("", "."), f"{field_name} must not be '.'")
    return norm


def _resolve_rel_file(base: Path, rel: str, label: str) -> tuple[Path, str]:
    norm = _validate_rel_str(rel, label)
    full = base / norm
    try:
        full.resolve().relative_to(base.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes base directory: {rel!r}") from exc
    if not full.exists():
        raise FileNotFoundError(f"{label} file not found: {full}")
    _req(full.is_file(), f"{label} is not a regular file: {full}")
    return full, norm


def _iter_tsv(path: Path, header: bool) -> Iterator[tuple[int, list[str]]]:
    skipped = False
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.rstrip("\r\n")
            if not line or line.lstrip().startswith("#"):
                continue
            if header and not skipped:
                skipped = True
                continue
            yield lineno, line.split("\t")


@dataclass(frozen=True)
class _Ctx:
    pids: list[str]
    known: frozenset[str]
    pid_row: dict[str, int]
    seqs: dict[str, str]
    keys: dict[str, str]
    id_to_key: dict[str, str]
    key_to_seq: dict[str, str]
    u_keys: list[str]
    dedup: int
    seqs_sha: str
    base: Path
    cache: Path

    def ckey(self, spec: BaseModel, src_sha: str) -> str:
        return _json_sha256(
            {"schema": SCHEMA, "spec": spec.model_dump(), "src": src_sha, "seqs": self.seqs_sha}
        )


class _SpecBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str

    @model_validator(mode="after")
    def _chk_name(self) -> _SpecBase:
        n, is_st = self.name, getattr(self, "kind", None) == "structure"
        _req(
            bool(n) and bool(_VIEW_NAME_RE.fullmatch(n)) and ".." not in n and n[-1] not in ":/",
            f"bad name {n!r}",
        )
        _req(n not in _RESERVED_VIEWS, f"view name {n!r} is reserved by Dataset")
        _req((n == "structure") == is_st, "view name 'structure' must be used iff kind='structure'")
        return self


class _PlmSpec(_SpecBase):
    kind: Literal["plm"]
    model: str
    revision: str | None = None
    layer: int = -1
    pooling: Literal["mean", "cls", "max", "none"] = "mean"
    max_len: int = Field(default=1022, ge=1)
    long: Literal["truncate", "window"] = "truncate"
    stride: int | None = Field(default=None, ge=1)
    dtype: Literal["float16", "float32"] = "float16"
    device: str = "auto"
    token_budget: int = Field(default=8192, ge=1)
    max_batch: int = Field(default=128, ge=1)
    flush_every: int = Field(default=1024, ge=1)
    local_files_only: bool = False
    precomputed: bool = False

    @field_validator("model", "device")
    @classmethod
    def _chk_str(cls, v: str) -> str:
        _req(bool(v) and v == v.strip(), "string parameter must be non-empty without whitespace")
        return v

    @field_validator("revision")
    @classmethod
    def _chk_rev(cls, v: str | None) -> str | None:
        if v is not None:
            _safe_tag(v)
        return v


class _DomainsSpec(_SpecBase):
    kind: Literal["domains"]
    path: str
    values: Literal["binary", "count", "score"] = "binary"
    protein_col: int = Field(default=0, ge=0)
    domain_col: int = Field(default=1, ge=0)
    score_col: int | None = Field(default=None, ge=0)
    seq_key_col: int | None = Field(default=None, ge=0)
    header: bool = False
    vocabulary: list[str] | None = None
    allow_unknown_proteins: bool = True

    @model_validator(mode="after")
    def _chk_dom(self) -> _DomainsSpec:
        self.path = _validate_rel_str(self.path)
        cols = [
            c for c in (self.protein_col, self.domain_col, self.score_col, self.seq_key_col) if c is not None
        ]
        _req(len(set(cols)) == len(cols), "domains column indices must be distinct")
        _req((self.values == "score") == (self.score_col is not None), "score_col valid iff values='score'")
        if self.vocabulary is not None:
            _req(
                bool(self.vocabulary) and len(set(self.vocabulary)) == len(self.vocabulary), "bad vocabulary"
            )
            _req(
                all(d and _TOKEN_RE.fullmatch(d) and d != "-" for d in self.vocabulary),
                "invalid domain token",
            )
        return self


class _MatrixSpec(_SpecBase):
    kind: Literal["matrix"]
    path: str
    storage: Literal["auto", "dense", "sparse"] = "auto"
    missing: Literal["error", "zero"] = "error"
    allow_unknown_proteins: bool = True

    @field_validator("path")
    @classmethod
    def _chk_path(cls, v: str) -> str:
        return _validate_rel_str(v)


class _NetworkSpec(_SpecBase):
    kind: Literal["network"]
    path: str
    output: Literal["auto", "hits", "sparse"] = "auto"
    symmetric: bool = True
    self_loops: bool = False
    header: bool = False
    restrict_to_sequences: bool = True
    allow_unknown_proteins: bool = True

    @model_validator(mode="after")
    def _chk_net(self) -> _NetworkSpec:
        self.path = _validate_rel_str(self.path)
        _req(self.output != "hits" or ":" in self.name, "network output='hits' requires ':' in view name")
        return self

    def resolved_output(self) -> Literal["hits", "sparse"]:
        return (
            ("hits" if self.name.startswith("hits:") else "sparse") if self.output == "auto" else self.output
        )


class _StructureSpec(_SpecBase):
    kind: Literal["structure"]
    path: str | None = None
    directory: str | None = None
    mode: Literal["id", "path"] = "id"
    must_exist: bool = True
    missing: Literal["error", "none"] = "none"
    header: bool = False
    allow_unknown_proteins: bool = True
    extensions: list[str] = Field(default_factory=lambda: [".pdb", ".cif", ".mmcif"])

    @model_validator(mode="after")
    def _chk_struct(self) -> _StructureSpec:
        _req((self.path is None) != (self.directory is None), "require exactly one of 'path' or 'directory'")
        if self.path is not None:
            self.path = _validate_rel_str(self.path, "path")
        if self.directory is not None:
            self.directory = _validate_rel_str(self.directory, "directory")
            _req(self.mode == "path", "structure directory scan requires mode='path'")
        _req(bool(self.extensions) and len(set(self.extensions)) == len(self.extensions), "bad extensions")
        _req(
            all(e.startswith(".") and len(e) >= 2 for e in self.extensions), "extensions must start with '.'"
        )
        return self


class _CustomSpec(_SpecBase):
    kind: Literal["custom"]
    feature: Literal["aa_composition"] = "aa_composition"
    alphabet: str = "ACDEFGHIKLMNPQRSTVWY"
    include_unknown: bool = False
    normalize: bool = True
    dtype: Literal["float32", "float16"] = "float32"
    precomputed: bool = False

    @field_validator("alphabet")
    @classmethod
    def _chk_alpha(cls, v: str) -> str:
        _req(bool(v) and bool(_SEQ_RE.fullmatch(v)) and len(set(v)) == len(v), "bad custom alphabet")
        return v


_AnySpec = Annotated[
    _PlmSpec | _DomainsSpec | _MatrixSpec | _NetworkSpec | _StructureSpec | _CustomSpec,
    Field(discriminator="kind"),
]
_SPEC_ADAPTER = TypeAdapter(_AnySpec)


def _save_slot(name: str, view: Any) -> str:
    if name == "structure":
        return "col:structure"
    if isinstance(view, HitTable):
        return "views/hits_" + name.split(":", 1)[1].replace("/", "_") + ".parquet"
    if isinstance(view, EmbeddingView):
        return "views/embedding_" + name.replace(":", "_").replace("/", "_") + ".parquet"
    return "views/sparse_" + name.replace(":", "_").replace("/", "_") + ".npz"


def _digest_view(view: Any, pids: list[str]) -> str:
    h = hashlib.sha256()
    if isinstance(view, EmbeddingView):
        # Bound memory even for per-residue features with different lengths.
        for offset in range(0, len(pids), 32):
            for row in view.get(pids[offset : offset + 32]):
                arr = np.ascontiguousarray(row, dtype=np.float32)
                h.update(f"EmbeddingView:{arr.shape}\0".encode())
                h.update(arr.tobytes())
    elif isinstance(view, SparseView):
        mat = view.get(pids).tocsr()
        mat.sort_indices()
        h.update(
            f"SparseView:{mat.shape}\0".encode() + "\t".join(map(str, view.vocab.tolist())).encode() + b"\0"
        )
        for b in (mat.indptr.astype(np.int64), mat.indices.astype(np.int64), mat.data.astype(np.float32)):
            h.update(np.ascontiguousarray(b).tobytes())
    elif isinstance(view, HitTable):
        t = view.table.select(["query", "target", "pident", "bitscore"]).sort(["query", "target"])
        h.update(f"HitTable:{t.height}\0".encode())
        for q, tg, pi, bs in t.iter_rows():
            h.update(f"{q}\t{tg}\t{float(pi):.7g}\t{float(bs):.7g}\n".encode())
    else:
        h.update(b"StructureDict\0")
        for p in pids:
            h.update(f"{p}\t{view.get(p) or ''}\n".encode())
    return h.hexdigest()


def _prov(
    ckey: str, spath: str | None, ssha: str | None, cov: int, r: int, c: int, extra: dict, d: int = 0
) -> dict:
    base = {"cache_key": ckey, "source_path": spath, "source_sha256": ssha, "covered_proteins": cov}
    return {**base, "reused_count": r, "computed_count": c, "deduplicated_count": d, **extra}


def _cached_sparse(path: Path, n_pids: int, produce: Callable[[], SparseView]) -> tuple[SparseView, int, int]:
    if path.is_file():
        return SparseView.load(path), n_pids, 0
    view = produce()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    view.save(tmp)
    os.replace(tmp, path)
    return view, 0, n_pids


def _assert_precomputed(root: Path, enc: str, keys: list[str], name: str) -> EmbeddingStore:
    _req((root / enc / "meta.json").is_file(), f"view {name!r} is precomputed-only, store {enc!r} missing")
    st = EmbeddingStore(root, enc, create=False)
    miss = st.missing_residue(keys) if st.config.get("pooling") == "none" else st.missing(keys)
    _req(not miss, f"view {name!r} is precomputed-only, missing {len(miss)}/{len(keys)} sequences in {enc!r}")
    return st


def _build_plm(spec: _PlmSpec, ctx: _Ctx) -> tuple[EmbeddingView, dict]:
    p = Path(spec.model)
    _req(".." not in p.parts and "\\" not in spec.model, f"invalid PLM model identifier: {spec.model!r}")
    local_dir, src_path, src_sha = None, None, None
    if not p.is_absolute() and (ctx.base / p).exists():
        local_dir, src_path = ctx.base / p, PurePosixPath(p.as_posix()).as_posix()
        try:
            local_dir.resolve().relative_to(ctx.base.resolve())
        except ValueError as exc:
            raise ValueError(f"PLM model path escapes base: {spec.model!r}") from exc
        disp = src_path
    elif p.is_absolute():
        _req(p.is_dir(), f"absolute PLM model path is not a directory: {spec.model!r}")
        local_dir, disp = p, p.name
    else:
        _req(bool(_HUB_MODEL_RE.fullmatch(spec.model)), f"invalid PLM model id: {spec.model!r}")
        disp = spec.model

    if local_dir is not None:
        _req(local_dir.is_dir() and (local_dir / "config.json").is_file(), f"no config.json in {local_dir}")
        src_sha, model_arg = _dir_sha256(local_dir), str(local_dir)
    else:
        model_arg = spec.model

    def _enc(r_rev: str) -> str:
        bid = encoder_id(model_arg, spec.layer, spec.pooling, spec.max_len, spec.dtype, spec.long)
        if spec.long == "window" and spec.stride is not None and spec.stride != max(1, spec.max_len // 2):
            bid = f"{bid}.s{spec.stride}"
        return f"{bid}.rev-{_safe_tag(r_rev)}"

    def _meta(enc: str, st: EmbeddingStore, r_rev: str, r: int, c: int) -> dict:
        ex = dict(model=disp, model_revision=r_rev, dim=st.dim, dtype=str(st.dtype), pooling=spec.pooling)
        ex.update(layer=spec.layer, max_len=spec.max_len, long=spec.long, precomputed=spec.precomputed)
        return _prov(enc, src_path, src_sha, len(ctx.pids), r, c, ex, ctx.dedup)

    s_root, rev = ctx.cache / "embeddings", f"local-{src_sha[:16]}" if src_sha else spec.revision
    if rev is not None:
        enc_id = _enc(rev)
        if spec.precomputed:
            st = _assert_precomputed(s_root, enc_id, ctx.u_keys, spec.name)
            return EmbeddingView(st, ctx.id_to_key), _meta(enc_id, st, rev, len(ctx.u_keys), 0)
        if (s_root / enc_id / "meta.json").is_file():
            st = EmbeddingStore(s_root, enc_id, create=False)
            if not (st.missing_residue(ctx.u_keys) if spec.pooling == "none" else st.missing(ctx.u_keys)):
                return EmbeddingView(st, ctx.id_to_key), _meta(enc_id, st, rev, len(ctx.u_keys), 0)

    from deepgolab.features.plm import PLMEmbedding

    fkw = dict(
        layer=spec.layer, pooling=spec.pooling, max_len=spec.max_len, long=spec.long, stride=spec.stride
    )
    fkw.update(device=spec.device, dtype=spec.dtype, token_budget=spec.token_budget, max_batch=spec.max_batch)
    fkw.update(store_root=s_root, local_files_only=spec.local_files_only, flush_every=spec.flush_every)
    if spec.revision and local_dir is None:
        fkw["revision"] = spec.revision
    feat = PLMEmbedding(model=model_arg, **fkw)
    r_rev = rev or feat.model_revision()
    if not r_rev:
        raise ValueError("Cannot identify the model revision. Pin revision in the feature spec.")
    if local_dir is None:
        feat.revision = r_rev
    enc_id = _enc(r_rev)
    if spec.precomputed:
        st, miss = _assert_precomputed(s_root, enc_id, ctx.u_keys, spec.name), []
    else:
        cfg = {**feat.config(), "store_root": None, "model": disp, "model_revision": r_rev}
        st = EmbeddingStore(s_root, enc_id, dim=feat.dim, dtype=feat.dtype, config=cfg)
        miss = st.missing_residue(ctx.u_keys) if spec.pooling == "none" else st.missing(ctx.u_keys)
        if miss:
            feat.id, feat._store = enc_id, st
            m_seqs = {f"__m{i}": ctx.key_to_seq[k] for i, k in enumerate(miss)}
            feat.compute(ProteinSet(list(m_seqs), {"sequence": m_seqs}))
    return EmbeddingView(st, ctx.id_to_key), _meta(enc_id, st, r_rev, len(ctx.u_keys) - len(miss), len(miss))


def _build_custom(spec: _CustomSpec, ctx: _Ctx) -> tuple[EmbeddingView, dict]:
    dim = len(spec.alphabet) + int(spec.include_unknown)
    cfg = dict(feature=spec.feature, version=1, alphabet=spec.alphabet, include_unknown=spec.include_unknown)
    cfg.update(normalize=spec.normalize, dtype=spec.dtype)
    enc_id, s_root = (
        f"custom.{spec.feature}.d{dim}.{spec.dtype}.{_json_sha256(cfg)[:16]}",
        ctx.cache / "embeddings",
    )
    if spec.precomputed:
        st, miss = _assert_precomputed(s_root, enc_id, ctx.u_keys, spec.name), []
    else:
        st = EmbeddingStore(s_root, enc_id, dim=dim, dtype=spec.dtype, config=cfg)
        miss = st.missing(ctx.u_keys)
        if miss:
            lut = np.full(128, -1, dtype=np.int64)
            for idx, ch in enumerate(spec.alphabet):
                lut[ord(ch)] = idx
            base, out = len(spec.alphabet), np.zeros((len(miss), dim), dtype=np.float32)
            for row, k in enumerate(miss):
                seq = ctx.key_to_seq[k]
                codes = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
                vals = np.where(codes >= 0, codes, base) if spec.include_unknown else codes[codes >= 0]
                cnt = np.bincount(vals, minlength=dim).astype(np.float32)
                out[row] = cnt / float(len(seq)) if spec.normalize else cnt
            st.put(miss, out)
    ex = dict(feature=spec.feature, dim=dim, dtype=spec.dtype, precomputed=spec.precomputed)
    return EmbeddingView(st, ctx.id_to_key), _prov(
        enc_id, None, None, len(ctx.pids), len(ctx.u_keys) - len(miss), len(miss), ex, ctx.dedup
    )


def _build_domains(spec: _DomainsSpec, ctx: _Ctx) -> tuple[SparseView, dict]:
    full_p, rel_p = _resolve_rel_file(ctx.base, spec.path, "domains")
    ssha = _file_sha256(full_p)
    ckey = ctx.ckey(spec, ssha)

    def _produce() -> SparseView:
        need = max(
            c for c in (spec.protein_col, spec.domain_col, spec.score_col, spec.seq_key_col) if c is not None
        )
        fixed = set(spec.vocabulary) if spec.vocabulary is not None else None
        cells: dict[tuple[str, str], float] = {}
        for ln, parts in _iter_tsv(full_p, spec.header):
            _req(len(parts) > need, f"{rel_p}:{ln}: expected >= {need + 1} columns")
            pid = parts[spec.protein_col].strip()
            _req(bool(pid and _TOKEN_RE.fullmatch(pid)), f"{rel_p}:{ln}: invalid protein id {pid!r}")
            if pid not in ctx.known:
                _req(spec.allow_unknown_proteins, f"{rel_p}:{ln}: unknown protein {pid!r}")
                continue
            if spec.seq_key_col is not None:
                _req(
                    parts[spec.seq_key_col].strip().lower() == ctx.keys[pid],
                    f"{rel_p}:{ln}: stale key for {pid!r}",
                )
            raw_dom = parts[spec.domain_col].strip()
            if not raw_dom or raw_dom == "-":
                continue
            val = float(parts[spec.score_col].strip()) if spec.score_col is not None else 1.0
            _req(math.isfinite(val) and val >= 0.0, f"{rel_p}:{ln}: domain score must be finite and >= 0")
            for tok in re.split(r"[;|,]", raw_dom):
                dom = tok.strip().removeprefix("InterPro:")
                if not dom or dom == "-":
                    continue
                _req(bool(_TOKEN_RE.fullmatch(dom)), f"{rel_p}:{ln}: invalid domain token {dom!r}")
                if fixed is None or dom in fixed:
                    pair = (pid, dom)
                    if spec.values == "binary":
                        cells[pair] = 1.0
                    elif spec.values == "count":
                        cells[pair] = cells.get(pair, 0.0) + 1.0
                    else:
                        cells[pair] = max(cells.get(pair, 0.0), val)
        vocab = list(spec.vocabulary) if spec.vocabulary is not None else sorted({d for _, d in cells})
        d_col = {d: j for j, d in enumerate(vocab)}
        tri = [(ctx.pid_row[p], d_col[d], v) for (p, d), v in sorted(cells.items()) if v > 0.0]
        rows, cols, vals = ([t[i] for t in tri] for i in range(3)) if tri else ([], [], [])
        return SparseView(
            ctx.pids,
            vocab,
            sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), (len(ctx.pids), len(vocab))),
        )

    v, r, c = _cached_sparse(ctx.cache / "views" / "domains" / f"{ckey}.npz", len(ctx.pids), _produce)
    cov, ex = (
        int((np.diff(v.matrix.indptr) > 0).sum()),
        dict(features=len(v.vocab), nnz=int(v.matrix.nnz), values=spec.values),
    )
    return v, _prov(ckey, rel_p, ssha, cov, r, c, ex)


def _check_npz_ids(z: Any, rel: str, ctx: _Ctx, allow_unk: bool) -> tuple[list[str], dict[str, int]]:
    _req("ids" in z, f"{rel}: NPZ lacks required 'ids' array")
    arr = np.asarray(z["ids"])
    _req(arr.ndim == 1 and arr.dtype.kind in ("U", "S"), f"{rel}: 'ids' must be a 1-D string array")
    f_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in arr.tolist()]
    _req(all(p and _TOKEN_RE.fullmatch(p) for p in f_ids), f"{rel}: invalid protein id in 'ids'")
    f_idx = {p: i for i, p in enumerate(f_ids)}
    _req(len(f_idx) == len(f_ids), f"{rel}: duplicate protein ids in 'ids'")
    _req(allow_unk or set(f_ids).issubset(ctx.known), f"{rel}: unknown proteins outside dataset sequences")
    if "keys" in z:
        ka = np.asarray(z["keys"])
        _req(ka.shape == (len(f_ids),) and ka.dtype.kind in ("U", "S"), f"{rel}: 'keys' shape/type mismatch")
        fk = [x.decode() if isinstance(x, bytes) else str(x) for x in ka.tolist()]
        for p in ctx.pids:
            _req(
                p not in f_idx or fk[f_idx[p]].lower() == ctx.keys[p], f"{rel}: stale sequence key for {p!r}"
            )
    return f_ids, f_idx


def _npz_vocab(z: Any, names: set[str], rel: str, n_rows: int) -> tuple[list[str], int]:
    if "vocab" in names or "terms" in names:
        raw = np.asarray(z["vocab" if "vocab" in names else "terms"])
        _req(raw.ndim == 1 and raw.dtype.kind in ("U", "S"), f"{rel}: 'vocab' must be 1-D strings")
        voc = [x.decode() if isinstance(x, bytes) else str(x) for x in raw.tolist()]
        _req(bool(voc) and len(set(voc)) == len(voc), f"{rel}: 'vocab' must be non-empty and unique")
        return voc, len(voc)
    _req("shape" in names, f"{rel}: sparse NPZ requires 'shape' or 'vocab'")
    shp = tuple(int(x) for x in np.asarray(z["shape"]).tolist())
    _req(len(shp) == 2 and shp[0] == n_rows and shp[1] >= 1, f"{rel}: invalid sparse shape {shp}")
    return [f"f{j}" for j in range(shp[1])], shp[1]


def _npz_csr(z: Any, names: set[str], rel: str, nr: int, nc: int) -> sp.csr_matrix:
    if "indptr" in names and "indices" in names:
        idx, ptr = np.asarray(z["indices"], np.int64), np.asarray(z["indptr"], np.int64)
        dat = np.asarray(z["data"], np.float32) if "data" in names else np.ones(len(idx), np.float32)
        _req(ptr.shape == (nr + 1,) and ptr[0] == 0 and ptr[-1] == len(idx) == len(dat), f"{rel}: bad CSR")
        _req(not len(dat) or bool(np.isfinite(dat).all()), f"{rel}: non-finite sparse values")
        _req(not len(idx) or (idx.min() >= 0 and idx.max() < nc), f"{rel}: CSR column out of bounds")
        mat = sp.csr_matrix((dat, idx, ptr), shape=(nr, nc), dtype=np.float32)
    else:
        r, c = np.asarray(z["row"], np.int64), np.asarray(z["col"], np.int64)
        dat = np.asarray(z["data"], np.float32) if "data" in names else np.ones(len(r), np.float32)
        _req(r.ndim == 1 and r.shape == c.shape == dat.shape, f"{rel}: bad COO arrays")
        _req(not len(dat) or bool(np.isfinite(dat).all()), f"{rel}: non-finite COO values")
        _req(
            not len(r) or (r.min() >= 0 and r.max() < nr and c.min() >= 0 and c.max() < nc),
            f"{rel}: bad COO idx",
        )
        mat = sp.coo_matrix((dat, (r, c)), shape=(nr, nc), dtype=np.float32).tocsr()
    mat.check_format(full_check=True)
    return mat


def _build_matrix(spec: _MatrixSpec, ctx: _Ctx) -> tuple[SparseView | EmbeddingView, dict]:
    full_p, rel_p = _resolve_rel_file(ctx.base, spec.path, "matrix")
    ssha = _file_sha256(full_p)
    ckey = ctx.ckey(spec, ssha)
    enc_id = f"matrix.{_safe_tag(spec.name, 24)}.{ckey[:16]}"
    s_root, sp_p = ctx.cache / "embeddings", ctx.cache / "views" / "matrix" / f"{ckey}.npz"

    if spec.storage != "dense" and sp_p.is_file():
        v = SparseView.load(sp_p)
        cov, ex = (
            int((np.diff(v.matrix.indptr) > 0).sum()),
            dict(storage="sparse", features=len(v.vocab), nnz=int(v.matrix.nnz)),
        )
        return v, _prov(ckey, rel_p, ssha, cov, len(ctx.pids), 0, ex)
    if spec.storage != "sparse" and (s_root / enc_id / "meta.json").is_file():
        st = EmbeddingStore(s_root, enc_id, create=False)
        imap = {p: (f"{p}:{ctx.keys[p]}" if f"{p}:{ctx.keys[p]}" in st else "__zero__") for p in ctx.pids}
        cov, ex = (
            sum(1 for k in imap.values() if k != "__zero__"),
            dict(storage="dense", features=st.dim, nnz=None),
        )
        return EmbeddingView(st, imap), _prov(enc_id, rel_p, ssha, cov, len(ctx.pids), 0, ex)

    with np.load(full_p, allow_pickle=False) as z:
        names = set(z.files)
        f_ids, f_idx = _check_npz_ids(z, rel_p, ctx, spec.allow_unknown_proteins)
        is_sp = ("indptr" in names and "indices" in names) or ("row" in names and "col" in names)
        df = next((f for f in ("matrix", "values", "embeddings", "data") if f in names), None)
        if is_sp:
            voc, nc = _npz_vocab(z, names, rel_p, len(f_ids))
            raw_m: sp.csr_matrix | np.ndarray = _npz_csr(z, names, rel_p, len(f_ids), nc)
        else:
            _req(df is not None, f"{rel_p}: NPZ lacks dense or sparse matrix arrays")
            arr = np.asarray(z[df])
            _req(
                arr.ndim == 2
                and arr.shape[0] == len(f_ids)
                and arr.shape[1] >= 1
                and arr.dtype.kind in "fiu",
                f"{rel_p}: bad dense",
            )
            raw_m = arr.astype(np.float32, copy=False)
            _req(bool(np.isfinite(raw_m).all()), f"{rel_p}: dense matrix contains NaN or Inf")
            nc = int(raw_m.shape[1])
            voc = (
                _npz_vocab(z, names, rel_p, len(f_ids))[0]
                if "vocab" in names
                else [f"f{j}" for j in range(nc)]
            )
            _req(len(voc) == nc, f"{rel_p}: 'vocab' length != dense column count")

    miss = [p for p in ctx.pids if p not in f_idx]
    _req(not miss or spec.missing == "zero", f"{rel_p}: missing {len(miss)} dataset proteins")
    if (("sparse" if is_sp else "dense") if spec.storage == "auto" else spec.storage) == "sparse":
        csr = raw_m if isinstance(raw_m, sp.csr_matrix) else sp.csr_matrix(raw_m, dtype=np.float32)
        ext = sp.vstack([csr, sp.csr_matrix((1, nc), dtype=np.float32)], format="csr")
        aln = ext[np.array([f_idx.get(p, len(f_ids)) for p in ctx.pids], np.int64)].tocsr()
        v, r, c = _cached_sparse(sp_p, len(ctx.pids), lambda: SparseView(ctx.pids, voc, aln))
        cov, ex = (
            int((np.diff(v.matrix.indptr) > 0).sum()),
            dict(storage="sparse", features=nc, nnz=int(v.matrix.nnz)),
        )
        return v, _prov(ckey, rel_p, ssha, cov, r, c, ex)

    d_arr = raw_m.toarray() if isinstance(raw_m, sp.csr_matrix) else raw_m
    st = EmbeddingStore(
        s_root, enc_id, dim=nc, dtype="float32", config={"source_path": rel_p, "source_sha256": ssha}
    )
    pres = [p for p in ctx.pids if p in f_idx]
    if pres:
        st.put([f"{p}:{ctx.keys[p]}" for p in pres], d_arr[[f_idx[p] for p in pres]])
    if miss:
        st.put(["__zero__"], np.zeros((1, nc), dtype=np.float32))
    imap = {p: (f"{p}:{ctx.keys[p]}" if p in f_idx else "__zero__") for p in ctx.pids}
    return EmbeddingView(st, imap), _prov(
        enc_id, rel_p, ssha, len(pres), 0, len(ctx.pids), dict(storage="dense", features=nc, nnz=None)
    )


def _build_network(spec: _NetworkSpec, ctx: _Ctx) -> tuple[HitTable | SparseView, dict]:
    full_p, rel_p = _resolve_rel_file(ctx.base, spec.path, "network")
    ssha, mode = _file_sha256(full_p), spec.resolved_output()
    ckey, net_dir = ctx.ckey(spec, ssha), ctx.cache / "views" / "network"
    if mode == "hits" and (net_dir / ckey).with_suffix(".parquet").is_file():
        vh = HitTable.load(net_dir / ckey)
        cov = len(set(vh.table["query"].to_list()) & ctx.known)
        return vh, _prov(
            ckey,
            rel_p,
            ssha,
            cov,
            len(ctx.pids),
            0,
            dict(output=mode, edges=len(vh), symmetric=spec.symmetric),
        )
    if mode == "sparse" and (net_dir / f"{ckey}.npz").is_file():
        vs = SparseView.load(net_dir / f"{ckey}.npz")
        cov = int((np.diff(vs.matrix.indptr) > 0).sum())
        return vs, _prov(
            ckey,
            rel_p,
            ssha,
            cov,
            len(ctx.pids),
            0,
            dict(output=mode, edges=int(vs.matrix.nnz), symmetric=spec.symmetric),
        )

    if full_p.suffix == ".npz":
        with np.load(full_p, allow_pickle=False) as z:
            f_ids, _ = _check_npz_ids(z, rel_p, ctx, spec.allow_unknown_proteins)
            names = set(z.files)
            _req(
                ("indptr" in names and "indices" in names) or ("row" in names and "col" in names),
                f"{rel_p}: need sparse NPZ",
            )
            mat = _npz_csr(z, names, rel_p, len(f_ids), len(f_ids))
            _req(not mat.nnz or bool((mat.data >= 0).all()), f"{rel_p}: negative network weight")
            coo = mat.tocoo()
            pairs = [(f_ids[r], f_ids[c], float(w)) for r, c, w in zip(coo.row, coo.col, coo.data)]
    else:
        pairs = []
        for ln, parts in _iter_tsv(full_p, spec.header):
            _req(len(parts) in (2, 3), f"{rel_p}:{ln}: expected 2 or 3 columns")
            u, v = parts[0].strip(), parts[1].strip()
            _req(
                bool(u and v and _TOKEN_RE.fullmatch(u) and _TOKEN_RE.fullmatch(v)),
                f"{rel_p}:{ln}: bad endpoint",
            )
            w = float(parts[2].strip()) if len(parts) == 3 else 1.0
            _req(math.isfinite(w) and w >= 0.0, f"{rel_p}:{ln}: weight must be finite and >= 0")
            _req(
                spec.allow_unknown_proteins or (u in ctx.known and v in ctx.known),
                f"{rel_p}:{ln}: unknown protein",
            )
            pairs.append((u, v, w))

    edges: dict[tuple[str, str], float] = {}
    for u, v, w in pairs:
        if (
            w <= 0.0
            or (not spec.self_loops and u == v)
            or (spec.restrict_to_sequences and (u not in ctx.known or v not in ctx.known))
        ):
            continue
        edges[(u, v)] = max(edges.get((u, v), 0.0), w)
        if spec.symmetric and u != v:
            edges[(v, u)] = max(edges.get((v, u), 0.0), w)

    s_edges = sorted(edges.items())
    if mode == "sparse":
        voc = ctx.pids if spec.restrict_to_sequences else sorted(ctx.known | {v for (_, v), _ in s_edges})
        c_ix = {p: j for j, p in enumerate(voc)}
        tri = [(ctx.pid_row[u], c_ix[v], w) for (u, v), w in s_edges if u in ctx.pid_row and v in c_ix]
        rl, cl, vl = ([x[i] for x in tri] for i in range(3)) if tri else ([], [], [])
        adj = sp.csr_matrix((np.asarray(vl, np.float32), (rl, cl)), shape=(len(ctx.pids), len(voc)))
        vs, r, c = _cached_sparse(
            net_dir / f"{ckey}.npz", len(ctx.pids), lambda: SparseView(ctx.pids, voc, adj)
        )
        cov = int((np.diff(vs.matrix.indptr) > 0).sum())
        return vs, _prov(
            ckey,
            rel_p,
            ssha,
            cov,
            r,
            c,
            dict(output=mode, edges=int(vs.matrix.nnz), symmetric=spec.symmetric),
        )

    ql, tl, wl = [u for (u, _), _ in s_edges], [v for (_, v), _ in s_edges], [w for _, w in s_edges]
    mw = max(wl, default=1.0)
    sc = 100.0 if mw <= 1.0 else (100.0 / mw)
    cols = {"query": pl.Series(ql, dtype=pl.Utf8), "target": pl.Series(tl, dtype=pl.Utf8)}
    cols.update(
        pident=pl.Series([w * sc for w in wl], dtype=pl.Float32), bitscore=pl.Series(wl, dtype=pl.Float32)
    )
    cols["weight"] = pl.Series(wl, dtype=pl.Float32)
    vh = HitTable(
        pl.DataFrame(cols),
        {"kind": "network", "source_path": rel_p, "source_sha256": ssha, "symmetric": spec.symmetric},
    )
    net_dir.mkdir(parents=True, exist_ok=True)
    tmp = net_dir / f".{ckey}.{os.getpid()}"
    vh.save(tmp)
    os.replace(tmp.with_suffix(".parquet"), (net_dir / ckey).with_suffix(".parquet"))
    os.replace(tmp.with_suffix(".json"), (net_dir / ckey).with_suffix(".json"))
    return vh, _prov(
        ckey,
        rel_p,
        ssha,
        len(set(ql) & ctx.known),
        0,
        len(ctx.pids),
        dict(output=mode, edges=len(vh), symmetric=spec.symmetric),
    )


def _build_structure(spec: _StructureSpec, ctx: _Ctx) -> tuple[dict[str, str | None], dict]:
    raw_map, h_src = {}, hashlib.sha256()
    if spec.path is not None:
        full_p, src_rel = _resolve_rel_file(ctx.base, spec.path, "structure")
        h_src.update(bytes.fromhex(_file_sha256(full_p)))
        for ln, parts in _iter_tsv(full_p, spec.header):
            _req(len(parts) in (2, 3), f"{src_rel}:{ln}: expected 2 or 3 columns")
            pid, val = parts[0].strip(), parts[1].strip()
            _req(bool(pid and _TOKEN_RE.fullmatch(pid) and val), f"{src_rel}:{ln}: invalid structure entry")
            if pid not in ctx.known:
                _req(spec.allow_unknown_proteins, f"{src_rel}:{ln}: unknown protein {pid!r}")
                continue
            if len(parts) == 3:
                _req(
                    parts[2].strip().lower() == ctx.keys[pid],
                    f"{src_rel}:{ln}: stale sequence key for {pid!r}",
                )
            if spec.mode == "path":
                if spec.must_exist:
                    sf, nval = _resolve_rel_file(ctx.base, val, f"structure[{pid}]")
                    h_src.update(f"{pid}:{nval}\0".encode() + bytes.fromhex(_file_sha256(sf)))
                else:
                    nval = _validate_rel_str(val, f"structure[{pid}]")
            else:
                _req(bool(_TOKEN_RE.fullmatch(val)), f"{src_rel}:{ln}: structure id has whitespace: {val!r}")
                nval = val
            _req(
                pid not in raw_map or raw_map[pid] == nval,
                f"{src_rel}:{ln}: conflicting structure for {pid!r}",
            )
            raw_map[pid] = nval
    else:
        assert spec.directory is not None
        src_rel = _validate_rel_str(spec.directory, "directory")
        s_dir = ctx.base / src_rel
        try:
            s_dir.resolve().relative_to(ctx.base.resolve())
        except ValueError as exc:
            raise ValueError(f"structure directory escapes base: {spec.directory!r}") from exc
        if not s_dir.exists():
            raise FileNotFoundError(f"structure directory not found: {s_dir}")
        _req(s_dir.is_dir(), f"not a directory: {s_dir}")
        for ent in sorted(s_dir.iterdir(), key=lambda p: p.name):
            if not ent.is_file() or ent.name.startswith("."):
                continue
            ext = next((e for e in spec.extensions if ent.name.endswith(e)), None)
            if ext is None:
                continue
            pid = ent.name[: -len(ext)]
            if not pid or pid not in ctx.known:
                _req(not pid or spec.allow_unknown_proteins, f"unknown structure file {ent.name!r}")
                continue
            _req(pid not in raw_map, f"ambiguous structure files for {pid!r}")
            rel_e = f"{src_rel}/{ent.name}"
            raw_map[pid] = rel_e
            h_src.update(f"{pid}:{rel_e}\0".encode() + bytes.fromhex(_file_sha256(ent)))

    ssha, miss = h_src.hexdigest(), [p for p in ctx.pids if p not in raw_map]
    _req(not miss or spec.missing == "none", f"structure missing {len(miss)} proteins")
    _req(bool(raw_map), "structure view matched zero dataset proteins")
    ckey = ctx.ckey(spec, ssha)
    cfile = ctx.cache / "views" / "structure" / f"{ckey}.json"
    if cfile.is_file():
        ld: dict[str, str | None] = json.loads(cfile.read_text(encoding="utf-8"))
        cov = sum(1 for v in ld.values() if v is not None)
        return ld, _prov(
            ckey,
            src_rel,
            ssha,
            cov,
            len(ctx.pids),
            0,
            dict(mode=spec.mode, unmapped_proteins=len(ctx.pids) - cov),
        )
    mp: dict[str, str | None] = {p: raw_map.get(p) for p in ctx.pids}
    cfile.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_name(f".{ckey}.{os.getpid()}.json")
    tmp.write_text(json.dumps(mp, sort_keys=True), encoding="utf-8")
    os.replace(tmp, cfile)
    ex = dict(mode=spec.mode, unmapped_proteins=len(ctx.pids) - len(raw_map))
    return mp, _prov(ckey, src_rel, ssha, len(raw_map), 0, len(ctx.pids), ex)


def build_views(
    specs: list[dict], sequences: dict[str, str], base: Path, cache: Path
) -> tuple[dict[str, Any], dict]:
    """Construct `Dataset.save`/`Dataset.load`-compatible protein views and deterministic provenance."""
    _req(isinstance(specs, list) and all(isinstance(s, dict) for s in specs), "specs must be a list of dicts")
    _req(isinstance(sequences, dict) and bool(sequences), "sequences must be a non-empty dict[str, str]")
    _req(isinstance(base, (str, Path)) and bool(str(base).strip()), "base must be a directory Path")
    _req(isinstance(cache, (str, Path)) and bool(str(cache).strip()), "cache must be a directory Path")
    base_dir, cache_dir = Path(base), Path(cache)
    _req(base_dir.exists() and base_dir.is_dir(), f"base directory does not exist: {base_dir}")
    _req(not cache_dir.exists() or cache_dir.is_dir(), f"cache path is not a directory: {cache_dir}")

    norm_seqs, seq_keys = {}, {}
    for pid, raw_seq in sequences.items():
        _req(
            isinstance(pid, str) and bool(pid) and bool(_TOKEN_RE.fullmatch(pid)),
            f"invalid protein id {pid!r}",
        )
        _req(isinstance(raw_seq, str), f"sequence for {pid!r} must be a str")
        cl = raw_seq.strip().upper()
        _req(bool(cl) and bool(_SEQ_RE.fullmatch(cl)), f"invalid sequence for {pid!r}")
        norm_seqs[pid], seq_keys[pid] = cl, seq_key(cl)

    pids = sorted(norm_seqs)
    id_to_key, key_to_seq = {p: seq_keys[p] for p in pids}, {}
    for p in pids:
        key_to_seq.setdefault(id_to_key[p], norm_seqs[p])
    u_keys = list(key_to_seq)
    ssha = hashlib.sha256("".join(f"{p}\t{seq_keys[p]}\n" for p in pids).encode()).hexdigest()
    prow = {p: i for i, p in enumerate(pids)}
    ctx = _Ctx(
        pids,
        frozenset(pids),
        prow,
        norm_seqs,
        seq_keys,
        id_to_key,
        key_to_seq,
        u_keys,
        len(pids) - len(u_keys),
        ssha,
        base_dir,
        cache_dir,
    )

    parsed, seen = [], set()
    for raw in specs:
        sp_obj = _SPEC_ADAPTER.validate_python(raw)
        _req(sp_obj.name not in seen, f"duplicate view name {sp_obj.name!r}")
        seen.add(sp_obj.name)
        parsed.append(sp_obj)

    cache_dir.mkdir(parents=True, exist_ok=True)
    views, v_meta, slots = {}, {}, {}
    dispatch: dict[str, Callable[[Any, _Ctx], tuple[Any, dict]]] = dict(
        plm=_build_plm,
        custom=_build_custom,
        domains=_build_domains,
        matrix=_build_matrix,
        network=_build_network,
        structure=_build_structure,
    )
    for sp_obj in parsed:
        view, det = dispatch[sp_obj.kind](sp_obj, ctx)
        slot = _save_slot(sp_obj.name, view)
        _req(slot not in slots, f"view {sp_obj.name!r} collides in Dataset.save target {slot!r}")
        slots[slot], views[sp_obj.name] = sp_obj.name, view
        r, c = int(det.pop("reused_count")), int(det.pop("computed_count"))
        entry = dict(name=sp_obj.name, kind=sp_obj.kind, view_type=type(view).__name__)
        entry.update(spec_sha256=_json_sha256(sp_obj.model_dump()), digest=_digest_view(view, pids))
        entry.update(
            proteins=len(pids), cache_hit=bool(r > 0 and c == 0), reused_count=r, computed_count=c, **det
        )
        v_meta[sp_obj.name] = entry

    tots = dict(
        views=len(parsed),
        cache_hits=sum(1 for m in v_meta.values() if m["cache_hit"]),
        reused_count=sum(int(m["reused_count"]) for m in v_meta.values()),
        computed_count=sum(int(m["computed_count"]) for m in v_meta.values()),
    )
    meta = dict(schema=SCHEMA, proteins=len(pids), unique_sequences=len(u_keys), sequences_sha256=ssha)
    meta.update(specs_sha256=_json_sha256([s.model_dump() for s in parsed]), totals=tots, views=v_meta)
    return views, meta
