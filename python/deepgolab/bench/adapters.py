"""Adapters converting ``Dataset`` splits to ``ReferenceRecipe`` method input directories.

Exports a :class:`~deepgolab.datasets.base.Dataset` and :class:`~deepgolab.types.Split` into the
pickle-free on-disk schemas consumed by ``deepgolab.<method>.run`` with zero test-label leakage
and strict refusal of unavailable or unapproximable feature modalities.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, field_validator

from deepgolab.datasets.base import Dataset, SparseView
from deepgolab.features.store import EmbeddingView
from deepgolab.hits import HitTable
from deepgolab.types import ProteinTermMatrix, Split, TermSpace

__all__ = [
    "ALL_REFERENCE_METHODS",
    "EC_METHODS",
    "GO_ASPECTS",
    "GO_METHODS",
    "METHOD_ALLOWED_ROLES",
    "SUPPORTED_METHODS",
    "UNSUPPORTED_METHODS",
    "ViewsConfig",
    "export_method",
]

GO_ASPECTS: tuple[str, ...] = ("mf", "bp", "cc")
UNSUPPORTED_METHODS: dict[str, str] = {
    "dpfunc": (
        "DPFunc requires per-protein 3D C-alpha residue contact graphs (edge_ptr/edge_src/edge_dst) "
        "paired with residue-level PLM tensors; Dataset views do not store 3D coordinates or contact "
        "graphs, and synthetic graphs are never fabricated."
    )
}
_IPR_RE = re.compile(r"^(?:InterPro:)?(IPR\d{6})$")
_GO_RE = re.compile(r"^GO:\d{7}$")
_MAX_DENSE_NODES = 20_000


class ViewsConfig(BaseModel):
    """Strict role-to-view mapping schema for :func:`export_method`."""

    model_config = ConfigDict(extra="forbid", strict=True)
    sequence: str | None = None
    embedding: str | None = None
    projected_embedding: str | None = None
    domains: str | None = None
    hits: str | None = None
    network: str | None = None
    profet: str | None = None
    ppi: str | None = None

    @field_validator("*")
    @classmethod
    def _non_empty(cls, val: str | None) -> str | None:
        if val is not None and not val.strip():
            raise ValueError("view name override must be a non-empty string")
        return val


@dataclass(frozen=True)
class _Ctx:
    ds: Dataset
    split: Split
    aspect: str
    method: str
    out: Path
    vcfg: ViewsConfig
    known: frozenset[str]
    train_ids: list[str]
    valid_ids: list[str]
    test_ids: list[str]
    label_mat: ProteinTermMatrix
    train_csr: sp.csr_matrix
    terms: list[str]


def _sarr(xs: Sequence[str]) -> np.ndarray:
    return np.asarray(list(xs), dtype=str)


def _csr_dict(mat: sp.spmatrix, prefix: str = "", *, shape: bool = True) -> dict[str, np.ndarray]:
    csr = sp.csr_matrix(mat, dtype=np.float32)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    p = f"{prefix}_" if prefix else ""
    d = {f"{p}data": csr.data, f"{p}indices": csr.indices.astype(np.int32)}
    d[f"{p}indptr"] = csr.indptr.astype(np.int32)
    if shape:
        d[f"{p}shape"] = np.asarray(csr.shape, dtype=np.int64)
    return d


def _copy_obo(ds: Dataset, dest: Path) -> None:
    if ds.ontology_path is None:
        raise ValueError(f"Dataset {ds.name!r} has no ontology_path (.obo file required)")
    src = Path(ds.ontology_path)
    if not src.is_file():
        raise FileNotFoundError(f"Dataset ontology_path does not exist: {src}")
    shutil.copyfile(src, dest)


def _select_csr(label_mat: ProteinTermMatrix, ids: Sequence[str]) -> sp.csr_matrix:
    csr = (label_mat.select_proteins(ids, missing="empty").matrix > 0.0).astype(np.float32).tocsr()
    csr.eliminate_zeros()
    csr.sort_indices()
    return csr


def _view(
    ds: Dataset, exp: str | None, role: str, dflt: str | None = None, pred: Any = None, req: bool = True
):
    avail = ds.proteins.views
    if exp is not None:
        if exp not in avail:
            raise KeyError(f"View {exp!r} for role {role!r} not in Dataset views {sorted(avail)}")
        return exp, avail[exp]
    if dflt and dflt in avail and (pred is None or pred(dflt, avail[dflt])):
        return dflt, avail[dflt]
    if pred is not None:
        hits = sorted(k for k, v in avail.items() if pred(k, v))
        if len(hits) == 1:
            return hits[0], avail[hits[0]]
        if len(hits) > 1:
            raise ValueError(
                f"Multiple candidate views for role {role!r}: {hits}; pass views={{{role!r}: ...}}"
            )
    if req:
        raise ValueError(f"Missing required {role!r} view in Dataset {ds.name!r} (have {sorted(avail)})")
    return None, None


def _get_seqs(ctx: _Ctx, ids: Sequence[str]) -> tuple[str, dict[str, str]]:
    vname, raw = _view(ctx.ds, ctx.vcfg.sequence, "sequence", dflt="sequence")
    if isinstance(raw, Mapping):
        if miss := [p for p in ids if p not in raw or raw[p] is None]:
            raise ValueError(f"Sequence view {vname!r} lacks {len(miss)} protein(s), e.g. {miss[:3]}")
        vals = [raw[p] for p in ids]
    elif hasattr(raw, "get"):
        vals = list(raw.get(list(ids)))
        if len(vals) != len(ids):
            raise ValueError(f"Sequence view {vname!r} returned {len(vals)} rows for {len(ids)} IDs")
    else:
        raise TypeError(f"Unsupported sequence view type {type(raw).__name__} for {vname!r}")
    out: dict[str, str] = {}
    for p, s in zip(ids, vals, strict=True):
        if s is None or not str(s).strip():
            raise ValueError(f"Empty sequence for protein {p!r} in view {vname!r}")
        out[p] = str(s).strip()
    return vname, out


def _is_emb(name: str, obj: Any) -> bool:
    return isinstance(obj, EmbeddingView) or name == "embedding" or name.startswith("embedding:")


def _get_emb(ds: Dataset, exp: str | None, ids: Sequence[str], role: str = "embedding", auto: bool = True):
    vname, v = _view(ds, exp, role, dflt="embedding" if auto else None, pred=_is_emb if auto else None)
    if isinstance(v, (SparseView, HitTable, Mapping)) or not hasattr(v, "get"):
        raise TypeError(f"View {vname!r} for role {role!r} is not a dense embedding view")
    arr = np.asarray(v.get(list(ids)), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(ids) or arr.shape[1] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Embedding view {vname!r} must return finite 2D array ({len(ids)}, D>=1)")
    return vname, v, arr


def _get_domains(ctx: _Ctx) -> tuple[str, SparseView]:
    vname, v = _view(ctx.ds, ctx.vcfg.domains, "domains", dflt="domains")
    if not isinstance(v, SparseView) or (v.matrix.nnz and not np.all(np.isfinite(v.matrix.data))):
        raise ValueError(f"Domains view {vname!r} must be a finite SparseView")
    return vname, v


def _get_hits(ctx: _Ctx) -> tuple[str, HitTable]:
    is_hit = lambda k, x: isinstance(x, HitTable) or k.startswith("hits:")  # noqa: E731
    vname, v = _view(ctx.ds, ctx.vcfg.hits, "hits", dflt="hits", pred=is_hit)
    if not isinstance(v, HitTable):
        raise TypeError(f"Hits view {vname!r} must be a HitTable, got {type(v).__name__}")
    return vname, v


def _get_nets(ctx: _Ctx, inc_ids: Sequence[str], *, filt: Any = None):
    avail = ctx.ds.proteins.views
    if ctx.vcfg.network is not None:
        raw = [t.strip() for t in ctx.vcfg.network.split(",")]
        if any(not k or k not in avail for k in raw):
            raise KeyError(f"Network specification {ctx.vcfg.network!r} not in views {sorted(avail)}")
        names = list(dict.fromkeys(raw))
    else:
        ext = sorted(k for k in avail if k.startswith("network:"))
        names = (["network"] if "network" in avail else []) + ext
    if not names:
        raise ValueError(f"Missing required 'network' SparseView in Dataset {ctx.ds.name!r}")

    kept: list[tuple[str, SparseView]] = []
    for nm in names:
        sv = avail[nm]
        if not isinstance(sv, SparseView):
            raise TypeError(f"Network view {nm!r} must be a SparseView, got {type(sv).__name__}")
        if not (set(sv.vocab.tolist()) & ctx.known):
            raise ValueError(f"Network SparseView {nm!r} vocab has no overlap with Dataset protein IDs")
        if sv.matrix.nnz and (not np.all(np.isfinite(sv.matrix.data)) or np.any(sv.matrix.data < 0.0)):
            raise ValueError(f"Network SparseView {nm!r} contains negative or non-finite weights")
        if filt is None or filt(nm):
            kept.append((nm, sv))
    if not kept:
        raise ValueError("netgo rejects textmining-only interaction networks (literature leakage guard)")

    nodes, seen = [], set()
    net_pids = (str(p) for _, sv in kept for arr in (sv.ids, sv.vocab) for p in arr.tolist())
    for pid in [*inc_ids, *net_pids]:
        if pid in ctx.known and pid not in seen:
            seen.add(pid)
            nodes.append(pid)

    n, idx = len(nodes), {p: i for i, p in enumerate(nodes)}
    snames, mats = [], []
    for vname, sv in kept:
        sh = vname.split(":", 1)[1] if ":" in vname else vname
        snames.append(sh if sh not in snames else vname)
        cm = np.asarray([idx.get(str(c), -1) for c in sv.vocab.tolist()], dtype=np.int64)
        sub = sv.get(nodes).tocoo()
        mc = cm[sub.col]
        ok = (mc >= 0) & (sub.row != mc) & (sub.data > 0.0)
        adj = sp.coo_matrix((sub.data[ok].astype(np.float64), (sub.row[ok], mc[ok])), shape=(n, n)).tocsr()
        adj.sum_duplicates()
        adj = adj.maximum(adj.T).tocsr()
        adj.setdiag(0.0)
        adj.eliminate_zeros()
        mats.append(adj)
    return [n for n, _ in kept], nodes, snames, mats


def _export_gopredsim(ctx: _Ctx):
    ename, _, emb = _get_emb(ctx.ds, ctx.vcfg.embedding, ctx.train_ids + ctx.test_ids)
    ntr, fn = len(ctx.train_ids), f"{ctx.aspect}_inputs.npz"
    p = {"train_ids": _sarr(ctx.train_ids), "train_x": emb[:ntr], "test_ids": _sarr(ctx.test_ids)}
    p.update(test_x=emb[ntr:], terms=_sarr(ctx.terms), train_y=ctx.train_csr.toarray().astype(np.uint8))
    np.savez_compressed(ctx.out / fn, **p)
    return {"embedding": ename}, [fn], {"embedding_dim": int(emb.shape[1])}, False, {}, []


def _export_domainpfp(ctx: _Ctx):
    has_any_emb = any(_is_emb(k, v) for k, v in ctx.ds.proteins.views.items())
    if ctx.vcfg.embedding is None and not has_any_emb and "domains" in ctx.ds.proteins.views:
        msg = "domainpfp requires DomainGO-prob embeddings; raw binary domain SparseView cannot substitute"
        raise ValueError(msg)
    ename, _, emb = _get_emb(ctx.ds, ctx.vcfg.embedding, ctx.train_ids + ctx.test_ids)
    dim, lf, ef = int(emb.shape[1]), f"{ctx.aspect}_labels.npz", f"{ctx.aspect}_embeddings.npz"
    lp = {"train_ids": _sarr(ctx.train_ids), "test_ids": _sarr(ctx.test_ids), "terms": _sarr(ctx.terms)}
    np.savez_compressed(ctx.out / lf, **lp, **_csr_dict(ctx.train_csr, "train_labels"))
    np.savez_compressed(ctx.out / ef, ids=_sarr(ctx.train_ids + ctx.test_ids), embeddings=emb)
    used, files = {"embedding": ename}, [lf, ef]
    rec: dict[str, Any] = {} if dim in (256, 768) else {"embedding_dim": dim}
    counts: dict[str, int] = {"embedding_dim": dim}

    if ctx.vcfg.hits is not None:
        hname, hview = _get_hits(ctx)
        sub = hview.restrict(queries=ctx.test_ids, targets=ctx.train_ids).table
        bf = f"{ctx.aspect}_blast_hits.tsv"
        rows = [
            f"{q}\t{t}\t{float(b):.6g}" for q, t, b in sub.select(["query", "target", "bitscore"]).iter_rows()
        ]
        (ctx.out / bf).write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
        used["hits"], rec["use_blast"], counts["blast_hits_exported"] = hname, True, int(sub.height)
        files.append(bf)

    if ctx.vcfg.network is not None:
        vkeys, nodes, _, mats = _get_nets(ctx, ctx.train_ids + ctx.test_ids)
        comp = mats[0].copy()
        for m in mats[1:]:
            comp = comp.maximum(m).tocsr()
        ni = {p: i for i, p in enumerate(nodes)}
        sm = comp[[ni[p] for p in ctx.test_ids]][:, [ni[p] for p in ctx.train_ids]].tocoo()
        pf = f"{ctx.aspect}_ppi_edges.tsv"
        lines = [
            f"{ctx.test_ids[r]}\t{ctx.train_ids[c]}\t{float(v):.6g}"
            for r, c, v in zip(sm.row, sm.col, sm.data)
        ]
        (ctx.out / pf).write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        used["network"], rec["use_ppi"], counts["ppi_edges_exported"] = ",".join(vkeys), True, int(sm.nnz)
        files.append(pf)
    return used, sorted(files), counts, False, rec, []


def _export_hifinn(ctx: _Ctx):
    from deepgolab.hifinn import normalize_ec_number

    if ctx.vcfg.embedding is not None and ctx.vcfg.projected_embedding is not None:
        raise ValueError("hifinn accepts either 'embedding' or 'projected_embedding', not both")
    nterms = [normalize_ec_number(t) for t in ctx.terms]
    if len(set(nterms)) != len(nterms):
        raise ValueError("Normalized EC identifiers in term_space['ec'] contain duplicates")

    pm = np.asarray(ctx.train_csr.sum(axis=1)).ravel() > 0
    ann_tr = [pid for pid, k in zip(ctx.train_ids, pm.tolist(), strict=True) if k]
    if len(ann_tr) < 2:
        raise ValueError("hifinn requires at least 2 positively annotated training/lookup proteins")
    ann_csr = ctx.train_csr[pm].tocsr()

    if (pe_key := ctx.vcfg.projected_embedding) is not None:
        vn, _, proj = _get_emb(ctx.ds, pe_key, ann_tr + ctx.test_ids, "projected_embedding", False)
        nlk, dim = len(ann_tr), int(proj.shape[1])
        lk = {"ids": _sarr(ann_tr), "hifinn_embeddings": proj[:nlk], "terms": _sarr(nterms)}
        np.savez_compressed(ctx.out / "lookup.npz", **lk, **_csr_dict(ann_csr, "labels", shape=False))
        np.savez_compressed(ctx.out / "queries.npz", ids=_sarr(ctx.test_ids), hifinn_embeddings=proj[nlk:])
        counts, rec = {"lookup_proteins": nlk, "embedding_dim": dim}, {"output_dim": dim, "k": min(20, nlk)}
        return {"projected_embedding": vn}, ["lookup.npz", "queries.npz"], counts, False, rec, []

    vn, view, _ = _get_emb(ctx.ds, ctx.vcfg.embedding, ann_tr[:1])
    ann_va, va_csr = [], None
    if ctx.valid_ids:
        vc = _select_csr(ctx.label_mat, ctx.valid_ids)
        vm = np.asarray(vc.sum(axis=1)).ravel() > 0
        if int(vm.sum()) >= 2:
            ann_va = [pid for pid, k in zip(ctx.valid_ids, vm.tolist(), strict=True) if k]
            va_csr = vc[vm].tocsr()

    need = ann_tr + ann_va + ctx.test_ids
    has_res = isinstance(view, EmbeddingView) and all(p in view.id_to_key for p in need)
    has_res = has_res and not view.store.missing_residue([view.id_to_key[p] for p in need])

    def _pack(pids: list[str]) -> tuple[dict[str, np.ndarray], int]:
        if has_res:
            res = view.store.get_residue([view.id_to_key[p] for p in pids], dtype="float32")
            cat = np.concatenate(res, axis=0).astype(np.float32, copy=False)
            if not np.all(np.isfinite(cat)):
                raise ValueError(f"Per-residue embeddings in {vn!r} contain non-finite values")
            lens = np.asarray([len(a) for a in res], dtype=np.int64)
            return {"residue_embeddings": cat, "lengths": lens}, int(cat.shape[1])
        _, _, mat = _get_emb(ctx.ds, vn, pids)
        return {"embeddings": mat}, int(mat.shape[1])

    lk_e, dim = _pack(ann_tr)
    q_e, _ = _pack(ctx.test_ids)
    lk_d = {"ids": _sarr(ann_tr), "terms": _sarr(nterms), **_csr_dict(ann_csr, "labels", shape=False), **lk_e}
    np.savez_compressed(ctx.out / "lookup.npz", **lk_d)
    np.savez_compressed(ctx.out / "queries.npz", ids=_sarr(ctx.test_ids), **q_e)
    files = ["lookup.npz", "queries.npz"]
    if ann_va and va_csr is not None:
        v_e, _ = _pack(ann_va)
        vd = {"ids": _sarr(ann_va), "terms": _sarr(nterms), **_csr_dict(va_csr, "labels", shape=False), **v_e}
        np.savez_compressed(ctx.out / "val.npz", **vd)
        files.append("val.npz")
    rec = {"train": True, "per_residue": bool(has_res), "embed_dim": dim, "k": min(20, len(ann_tr))}
    counts = {"lookup_proteins": len(ann_tr), "embedding_dim": dim}
    return {"embedding": vn}, sorted(files), counts, True, rec, ["Supply projector_weights or train=True."]


def _export_interpro2go(ctx: _Ctx):
    if any(not _GO_RE.match(t) for t in ctx.terms):
        raise ValueError("interpro2go requires canonical GO:####### term IDs")
    _copy_obo(ctx.ds, ctx.out / "go.obo")
    dname, dsv = _get_domains(ctx)
    vocab: list[str] = []
    for tok in dsv.vocab.tolist():
        if (m := _IPR_RE.match(str(tok).strip())) is None:
            raise ValueError(f"interpro2go requires IPR###### accessions in {dname!r}, got {tok!r}")
        vocab.append(m.group(1))

    def _write_hits(pids: list[str], dest: Path) -> int:
        sub = (dsv.get(pids) > 0.0).tocsr()
        ptr, ind = sub.indptr, sub.indices
        lines = [f"{p}\t{vocab[c]}" for i, p in enumerate(pids) for c in ind[ptr[i] : ptr[i + 1]].tolist()]
        dest.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        return len(lines)

    fi, fhf = f"{ctx.aspect}_inputs.npz", f"{ctx.aspect}_hits.tsv"
    fti, fth = f"{ctx.aspect}_train_inputs.npz", f"{ctx.aspect}_train_hits.tsv"
    np.savez_compressed(ctx.out / fi, ids=_sarr(ctx.test_ids), terms=_sarr(ctx.terms))
    tr_d = {
        "ids": _sarr(ctx.train_ids),
        "terms": _sarr(ctx.terms),
        **_csr_dict(ctx.train_csr, "labels", shape=False),
    }
    np.savez_compressed(ctx.out / fti, **tr_d)
    te_c, tr_c = _write_hits(ctx.test_ids, ctx.out / fhf), _write_hits(ctx.train_ids, ctx.out / fth)
    files, notes = ["go.obo", fi, fhf, fti, fth], []

    if (map_src := ctx.ds.meta.get("interpro2go_path")) is not None:
        from deepgolab.interpro2go import parse_interpro2go

        mp = Path(str(map_src))
        if not mp.is_file():
            raise FileNotFoundError(f"Dataset meta['interpro2go_path'] does not exist: {mp}")
        parse_interpro2go(mp)
        shutil.copyfile(mp, ctx.out / "interpro2go")
        files.append("interpro2go")
        rec, req_tr = {"mapping_mode": "official"}, False
    else:
        rec, req_tr = {"mapping_mode": "empirical"}, True
        notes.append(
            "No official interpro2go file in ds.meta['interpro2go_path']; exported empirical inputs."
        )
    counts = {"domain_vocab": len(vocab), "train_domain_hits": tr_c, "test_domain_hits": te_c}
    return {"domains": dname}, sorted(files), counts, req_tr, rec, notes


def _export_homology(ctx: _Ctx):
    _copy_obo(ctx.ds, ctx.out / "go.obo")
    hname, hview = _get_hits(ctx)
    df = hview.table
    if "evalue" not in df.columns or (df.height > 0 and df["evalue"].is_null().all()):
        raise ValueError(f"{ctx.method} requires a non-null 'evalue' column in HitTable {hname!r}")
    has_sim = any(
        c in df.columns and (df.height == 0 or not df[c].is_null().all()) for c in ("ppos", "pident")
    )
    if ctx.method == "blast2go" and not has_sim:
        raise ValueError(f"blast2go requires non-null 'pident' or 'ppos' in HitTable {hname!r}")

    sub = hview.restrict(queries=ctx.test_ids, targets=ctx.train_ids)
    rdf = sub.table
    if rdf.height > 0 and rdf["evalue"].is_null().any():
        raise ValueError(f"{ctx.method} cannot export HitTable {hname!r} with null evalue rows")
    if ctx.method == "blast2go" and rdf.height > 0:
        sc = "ppos" if ("ppos" in rdf.columns and not rdf["ppos"].is_null().any()) else "pident"
        if rdf[sc].is_null().any():
            raise ValueError(f"blast2go cannot export HitTable {hname!r} with null {sc} rows")

    sub.save(ctx.out / "hits")
    (ctx.out / "queries.txt").write_text("\n".join(ctx.test_ids) + "\n", encoding="utf-8")
    coo = ctx.train_csr.tocoo()
    with (ctx.out / "annotations.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["protein", "term", "evidence"])
        for r, c in zip(coo.row.tolist(), coo.col.tolist(), strict=True):
            w.writerow([ctx.train_ids[r], ctx.terms[c], "NR"])
    files = ["annotations.tsv", "go.obo", "hits.json", "hits.parquet", "queries.txt"]
    counts = {"alignment_hits_exported": int(rdf.height)}
    return {"hits": hname}, files, counts, False, {}, ["Training annotations exported with evidence='NR'."]


def _export_network(ctx: _Ctx):
    fusion = ctx.method in ("mashup", "deepnf")
    inc = ctx.train_ids + (ctx.valid_ids if fusion else []) + ctx.test_ids
    vkeys, nodes, nnames, mats = _get_nets(ctx, inc)
    edges = sum(int(m.nnz // 2) for m in mats)
    counts = {"network_nodes": len(nodes), "networks": len(mats), "undirected_edges": edges}

    if not fusion:
        coos = [m.tocoo() for m in mats]
        rows = np.concatenate([c.row.astype(np.int64) for c in coos]) if coos else np.empty(0, np.int64)
        cols = np.concatenate([c.col.astype(np.int64) for c in coos]) if coos else np.empty(0, np.int64)
        wts = np.concatenate([c.data.astype(np.float64) for c in coos]) if coos else np.empty(0, np.float64)
        ni_arr = (
            np.concatenate([np.full(c.nnz, i, np.int64) for i, c in enumerate(coos)])
            if coos
            else np.empty(0, np.int64)
        )
        nd = {"nodes": _sarr(nodes), "network_names": _sarr(nnames), "row": rows, "col": cols}
        np.savez_compressed(ctx.out / "networks.npz", **nd, weight=wts, net_idx=ni_arr)
        af = f"{ctx.aspect}.npz"
        ap = {"train_ids": _sarr(ctx.train_ids), "test_ids": _sarr(ctx.test_ids), "terms": _sarr(ctx.terms)}
        np.savez_compressed(ctx.out / af, **ap, **_csr_dict(ctx.train_csr, "train_labels", shape=False))
        return {"network": ",".join(vkeys)}, sorted([af, "networks.npz"]), counts, False, {}, []

    if len(nodes) > _MAX_DENSE_NODES:
        raise ValueError(
            f"{ctx.method} dense ({len(nodes)}, {len(nodes)}) matrix exceeds {_MAX_DENSE_NODES} nodes"
        )
    np_net: dict[str, np.ndarray] = {"proteins": _sarr(nodes), "network_names": _sarr(nnames)}
    for i, m in enumerate(mats):
        np_net[f"net_{i}_data"], np_net[f"net_{i}_indices"] = m.data, m.indices.astype(np.int32)
        np_net[f"net_{i}_indptr"] = m.indptr.astype(np.int32)
    np.savez_compressed(ctx.out / "networks.npz", **np_net)

    ni, tc = {p: i for i, p in enumerate(nodes)}, ctx.train_csr.tocoo()
    rl, cl = [ni[ctx.train_ids[r]] for r in tc.row.tolist()], tc.col.tolist()
    if ctx.valid_ids:
        vc = _select_csr(ctx.label_mat, ctx.valid_ids).tocoo()
        rl.extend(ni[ctx.valid_ids[r]] for r in vc.row.tolist())
        cl.extend(vc.col.tolist())
    full = sp.csr_matrix((np.ones(len(rl), dtype=np.float32), (rl, cl)), shape=(len(nodes), len(ctx.terms)))
    lf = f"{ctx.aspect}_labels.npz"
    lp = {"proteins": _sarr(nodes), "terms": _sarr(ctx.terms), **_csr_dict(full, shape=False)}
    lp.update(train_ids=_sarr(ctx.train_ids), test_ids=_sarr(ctx.test_ids))
    if ctx.valid_ids:
        lp["valid_ids"] = _sarr(ctx.valid_ids)
    np.savez_compressed(ctx.out / lf, **lp)
    return (
        {"network": ",".join(vkeys)},
        sorted([lf, "networks.npz"]),
        counts,
        True,
        {"split": "explicit"},
        ["Test rows masked to zero."],
    )


def _export_ltr(ctx: _Ctx):
    from deepgolab.golabeler import save_dataset_npz
    from deepgolab.netgo import CHANNEL_ALIASES

    ltr1 = ctx.split.ids("ltr1").tolist() or ctx.split.ids("ltr").tolist() or ctx.split.ids("valid").tolist()
    ltr2 = ctx.split.ids("ltr2").tolist() if len(ctx.split.ids("ltr2")) > 0 else []
    if not ltr1:
        raise ValueError(
            f"{ctx.method} requires a disjoint held-out LTR fold ('valid', 'ltr', or 'ltr1') in Split"
        )
    l1_csr = _select_csr(ctx.label_mat, ltr1)
    if l1_csr.nnz == 0:
        raise ValueError(f"{ctx.method} requires at least one positive annotation in the LTR/valid fold")
    l2_csr = _select_csr(ctx.label_mat, ltr2) if ltr2 else None

    all_ids = ctx.train_ids + ltr1 + ltr2 + ctx.test_ids
    sname, smap = _get_seqs(ctx, all_ids)
    dname, dsv = _get_domains(ctx)
    hname, hview = _get_hits(ctx)

    ds_kw = dict(train_ids=ctx.train_ids, train_labels=ctx.train_csr, ltr1_ids=ltr1, ltr1_labels=l1_csr)
    save_dataset_npz(
        ctx.out / "dataset.npz",
        **ds_kw,
        ltr2_ids=ltr2 or None,
        ltr2_labels=l2_csr,
        test_ids=ctx.test_ids,
        terms=ctx.terms,
    )
    np.savez_compressed(
        ctx.out / "sequences.npz", ids=_sarr(all_ids), sequences=_sarr([smap[p] for p in all_ids])
    )

    dall = (dsv.get(all_ids) > 0.0).astype(np.float32).tocsr()
    ac = np.flatnonzero(np.asarray(dall[: len(ctx.train_ids)].sum(axis=0)).ravel() > 0)
    dk = dall.tocsc()[:, ac].tocsr() if ac.size else sp.csr_matrix((len(all_ids), 1), dtype=np.float32)
    np.savez_compressed(ctx.out / "interpro.npz", ids=_sarr(all_ids), **_csr_dict(dk, "features"))

    hs = hview.restrict(queries=ltr1 + ltr2 + ctx.test_ids, targets=ctx.train_ids).table
    hp = {"query": _sarr(hs["query"].to_list()), "target": _sarr(hs["target"].to_list())}
    hp["bitscore"] = np.asarray(hs["bitscore"].to_list(), np.float32)
    if "evalue" in hs.columns and (hs.height == 0 or not hs["evalue"].is_null().any()):
        hp["evalue"] = np.asarray(hs["evalue"].to_list(), np.float64)
    np.savez_compressed(ctx.out / "blast_hits.npz", **hp)

    files = ["blast_hits.npz", "dataset.npz", "interpro.npz", "sequences.npz"]
    used = {"sequence": sname, "domains": dname, "hits": hname}
    counts = {"ltr_proteins": len(ltr1) + len(ltr2), "train_domain_features": int(ac.size)}
    counts["alignment_hits_exported"] = int(hs.height)
    notes: list[str] = []
    if ctx.ds.ontology_path is not None:
        _copy_obo(ctx.ds, ctx.out / "ontology.obo")
        files.append("ontology.obo")

    pf_n, pf_v = _view(ctx.ds, ctx.vcfg.profet, "profet", dflt="profet", req=False)
    if pf_v is not None and pf_n is not None:
        if isinstance(pf_v, SparseView):
            pm = pf_v.get(all_ids).astype(np.float32).tocsr()
            if not np.all(np.isfinite(pm.data)):
                raise ValueError(f"ProFET SparseView {pf_n!r} contains non-finite values")
            np.savez_compressed(ctx.out / "profet.npz", ids=_sarr(all_ids), **_csr_dict(pm, "features"))
        else:
            _, _, pa = _get_emb(ctx.ds, pf_n, all_ids, "profet", auto=False)
            np.savez_compressed(ctx.out / "profet.npz", ids=_sarr(all_ids), features=pa)
        used["profet"] = pf_n
        files.append("profet.npz")
    else:
        notes.append("No external profet view supplied; lr_profet uses built-in biophysical descriptors.")

    if ctx.method == "netgo":
        no_tm = lambda nm: CHANNEL_ALIASES.get(t := nm.split(":", 1)[-1].lower(), t) != "textmining"  # noqa: E731
        vkeys, nodes, ch_names, mats = _get_nets(ctx, all_ids, filt=no_tm)
        if any(m.nnz and float(m.data.max()) > 1000.0 for m in mats):
            raise ValueError("netgo STRING network weights exceed 1000.0 scale")
        uc = sp.triu(sum(mats[1:], mats[0].copy()), k=1).tocoo()
        if all(c.lower() in CHANNEL_ALIASES for c in ch_names):
            cp: dict[str, np.ndarray] = {"nodes": _sarr(nodes), "source": _sarr([nodes[i] for i in uc.row])}
            cp["target"] = _sarr([nodes[j] for j in uc.col])
            for ch, mat in zip(ch_names, mats, strict=True):
                k = f"channel_{CHANNEL_ALIASES[ch.lower()]}"
                v = np.asarray(mat[uc.row, uc.col]).ravel().astype(np.float32)
                cp[k] = np.maximum(cp[k], v) if k in cp else v
            np.savez_compressed(ctx.out / "string_network.npz", **cp)
        else:
            comp = np.ones(uc.nnz, dtype=np.float64)
            for mat in mats:
                sc = 1000.0 if (mat.nnz and float(mat.data.max()) > 1.0) else 1.0
                comp *= 1.0 - np.clip(np.asarray(mat[uc.row, uc.col]).ravel() / sc, 0.0, 1.0)
            n_nd = len(nodes)
            half = sp.coo_matrix(
                ((1.0 - comp).astype(np.float32), (uc.row, uc.col)), shape=(n_nd, n_nd)
            ).tocsr()
            np.savez_compressed(
                ctx.out / "string_network.npz",
                nodes=_sarr(nodes),
                **_csr_dict(half.maximum(half.T).tocsr(), "weights"),
            )
        used["network"], counts["network_nodes"] = ",".join(vkeys), len(nodes)
        files.append("string_network.npz")
    return used, sorted(files), counts, True, {}, notes


def _filter_train_seqs(
    ctx: _Ctx, smap: Mapping[str, str], pred: Any, err: str
) -> tuple[list[str], list[str], np.ndarray]:
    kept = [(i, p, s) for i, p in enumerate(ctx.train_ids) if pred(s := smap[p].strip().upper())]
    if len(kept) < 2:
        raise ValueError(err)
    tr_y = ctx.train_csr[[x[0] for x in kept]].toarray().astype(np.float32)
    if float(tr_y.sum()) == 0.0:
        raise ValueError(f"{ctx.method} retained training sequences have zero positive annotations")
    return [x[1] for x in kept], [x[2] for x in kept], tr_y


def _export_deepgo(ctx: _Ctx):
    from deepgolab.deepgo import filter_sequences, validate_sequence

    if any(not _GO_RE.match(t) for t in ctx.terms):
        raise ValueError("deepgo requires canonical GO:####### term IDs")
    _copy_obo(ctx.ds, ctx.out / "go.obo")
    sname, smap = _get_seqs(ctx, ctx.train_ids + ctx.test_ids)
    tr_ids, tr_seqs, tr_y = _filter_train_seqs(
        ctx,
        smap,
        lambda s: validate_sequence(s, max_seq_len=1002, strict=True)[0],
        "deepgo requires at least 2 canonical training sequences of length <= 1002 aa",
    )
    te_valid, _, _ = filter_sequences(
        ctx.test_ids, [smap[p] for p in ctx.test_ids], max_seq_len=1002, strict=True
    )
    if not te_valid:
        raise ValueError("deepgo requires at least 1 admissible test sequence (canonical AA20, <= 1002 aa)")

    tf, inf, trf = f"{ctx.aspect}_terms.txt", f"{ctx.aspect}_inputs.npz", f"{ctx.aspect}_train.npz"
    (ctx.out / tf).write_text("\n".join(ctx.terms) + "\n", encoding="utf-8")
    tr_p: dict[str, np.ndarray] = {"ids": _sarr(tr_ids), "sequences": _sarr(tr_seqs), "labels": tr_y}
    in_p: dict[str, np.ndarray] = {
        "ids": _sarr(ctx.test_ids),
        "sequences": _sarr([smap[p] for p in ctx.test_ids]),
    }
    used, has_ppi = {"sequence": sname}, False
    if ctx.vcfg.ppi is not None or "ppi" in ctx.ds.proteins.views:
        pn, _, pa = _get_emb(ctx.ds, ctx.vcfg.ppi or "ppi", tr_ids + ctx.test_ids, "ppi", auto=False)
        if pa.shape[1] != 256:
            raise ValueError(f"deepgo PPI embedding view {pn!r} must have dim 256, got {pa.shape[1]}")
        tr_p["ppi"], in_p["ppi"], used["ppi"], has_ppi = pa[: len(tr_ids)], pa[len(tr_ids) :], pn, True
    np.savez_compressed(ctx.out / trf, **tr_p)
    np.savez_compressed(ctx.out / inf, **in_p)
    counts = {"admissible_train_sequences": len(tr_ids), "admissible_test_sequences": len(te_valid)}
    return (
        used,
        sorted(["go.obo", inf, tf, trf]),
        counts,
        True,
        {"train": True, "use_ppi": has_ppi},
        ["Supply weights or train=True."],
    )


def _export_deepec(ctx: _Ctx):
    from deepgolab.deepec import DEEPEC_AA_SET, _ec_parts, ec3_parent

    t3: list[str] = []
    for t in ctx.terms:
        if len(_ec_parts(t)) != 4:
            raise ValueError(f"deepec requires 4-digit EC classes in term_space['ec'], got {t!r}")
        if (p3 := ec3_parent(t)) not in t3:
            t3.append(p3)
    sname, smap = _get_seqs(ctx, ctx.train_ids + ctx.test_ids)
    tr_ids, tr_seqs, tr_y4 = _filter_train_seqs(
        ctx,
        smap,
        lambda s: 10 <= len(s) <= 1000 and set(s) <= DEEPEC_AA_SET,
        "deepec requires at least 2 valid training sequences (10..1000 aa, 21-AA alphabet)",
    )
    adm_te = sum(
        1 for p in ctx.test_ids if len(s := smap[p].strip().upper()) >= 10 and set(s) <= DEEPEC_AA_SET
    )
    if adm_te == 0:
        raise ValueError("deepec requires at least 1 valid query sequence (>= 10 aa, 21-AA alphabet)")

    tr_d = {"ids": _sarr(tr_ids), "sequences": _sarr(tr_seqs), "terms_3d": _sarr(t3)}
    np.savez_compressed(ctx.out / "train.npz", **tr_d, terms_4d=_sarr(ctx.terms), labels_4d=tr_y4)
    np.savez_compressed(
        ctx.out / "inputs.npz", ids=_sarr(ctx.test_ids), sequences=_sarr([smap[p] for p in ctx.test_ids])
    )
    used, files = {"sequence": sname}, ["inputs.npz", "train.npz"]
    counts = {
        "terms_3d": len(t3),
        "admissible_train_sequences": len(tr_ids),
        "admissible_test_sequences": adm_te,
    }

    if ctx.vcfg.hits is not None:
        hname, hview = _get_hits(ctx)
        hdf = hview.restrict(queries=ctx.test_ids, targets=ctx.train_ids).table
        for col in ("pident", "qlen", "length"):
            if col not in hdf.columns or (hdf.height > 0 and hdf[col].is_null().any()):
                raise ValueError(f"deepec homology export requires non-null {col!r} in HitTable {hname!r}")
        tr_pos: dict[str, list[str]] = {}
        for r, c in zip(*ctx.train_csr.tocoo().coords, strict=True):
            tr_pos.setdefault(ctx.train_ids[int(r)], []).append(ctx.terms[int(c)])
        it = hdf.select(["query", "target", "bitscore", "pident", "qlen", "length"]).iter_rows()
        rows = [
            (str(q), ec, float(b), float(pv), int(ql), int(al))
            for q, t, b, pv, ql, al in it
            for ec in tr_pos.get(str(t), ())
        ]
        hp = {"query_ids": _sarr([r[0] for r in rows]), "ec_numbers": _sarr([r[1] for r in rows])}
        hp.update(
            scores=np.asarray([r[2] for r in rows], np.float32),
            pident=np.asarray([r[3] for r in rows], np.float32),
        )
        hp.update(
            qlen=np.asarray([r[4] for r in rows], np.int32),
            aln_len=np.asarray([r[5] for r in rows], np.int32),
        )
        np.savez_compressed(ctx.out / "hits.npz", **hp)
        used["hits"], counts["homology_ec_hits_exported"] = hname, len(rows)
        files.append("hits.npz")
    return used, sorted(files), counts, True, {"train": True}, ["Supply cascade_weights.npz or train=True."]


_SPECS: dict[str, tuple[str, frozenset[str], Any]] = {
    "blast2go": ("homology_transfer", frozenset({"hits"}), _export_homology),
    "wei2go": ("homology_transfer", frozenset({"hits"}), _export_homology),
    "genemania": ("network_propagation", frozenset({"network"}), _export_network),
    "fastsinksource": ("network_propagation", frozenset({"network"}), _export_network),
    "mashup": ("network_fusion", frozenset({"network"}), _export_network),
    "deepnf": ("network_fusion", frozenset({"network"}), _export_network),
    "deepgo": ("sequence_neural", frozenset({"sequence", "ppi"}), _export_deepgo),
    "deepec": ("sequence_neural", frozenset({"sequence", "hits"}), _export_deepec),
    "golabeler": ("learning_to_rank", frozenset({"sequence", "hits", "domains", "profet"}), _export_ltr),
    "netgo": (
        "learning_to_rank",
        frozenset({"sequence", "hits", "domains", "profet", "network"}),
        _export_ltr,
    ),
    "gopredsim": ("embedding_knn", frozenset({"embedding"}), _export_gopredsim),
    "domainpfp": ("embedding_knn", frozenset({"embedding", "hits", "network"}), _export_domainpfp),
    "hifinn": ("embedding_knn", frozenset({"embedding", "projected_embedding"}), _export_hifinn),
    "interpro2go": ("signature_transfer", frozenset({"domains"}), _export_interpro2go),
}
SUPPORTED_METHODS: tuple[str, ...] = tuple(_SPECS)
ALL_REFERENCE_METHODS: tuple[str, ...] = (*SUPPORTED_METHODS, *UNSUPPORTED_METHODS)
EC_METHODS: frozenset[str] = frozenset({"deepec", "hifinn"})
GO_METHODS: frozenset[str] = frozenset(m for m in SUPPORTED_METHODS if m not in EC_METHODS)
METHOD_ALLOWED_ROLES: dict[str, frozenset[str]] = {m: s[1] for m, s in _SPECS.items()}


def export_method(
    ds: Dataset, split: Split, aspect: str, method: str, out: Path, views: dict[str, str] | None = None
) -> dict[str, Any]:
    """Export ``ds`` and ``split`` into the on-disk schema expected by ``deepgolab.<method>.run``."""
    if not isinstance(ds, Dataset):
        raise TypeError(f"ds must be a deepgolab.datasets.base.Dataset, got {type(ds).__name__}")
    if not isinstance(split, Split):
        raise TypeError(f"split must be a deepgolab.types.Split, got {type(split).__name__}")
    if not isinstance(aspect, str) or not aspect.strip():
        raise TypeError("aspect must be a non-empty string")
    if not isinstance(method, str) or not method.strip():
        raise TypeError("method must be a non-empty string")
    if not isinstance(out, (Path, str)):
        raise TypeError(f"out must be a pathlib.Path, got {type(out).__name__}")
    if views is not None and not isinstance(views, dict):
        raise TypeError(f"views must be a dict[str, str] or None, got {type(views).__name__}")

    if method in UNSUPPORTED_METHODS:
        raise ValueError(
            f"Method {method!r} is unsupported for Dataset export: {UNSUPPORTED_METHODS[method]}"
        )
    if method not in _SPECS:
        raise ValueError(f"Unknown ReferenceRecipe method {method!r}; expected {list(ALL_REFERENCE_METHODS)}")
    if method in EC_METHODS and aspect != "ec":
        raise ValueError(f"Method {method!r} requires aspect='ec', got {aspect!r}")
    if method not in EC_METHODS and aspect not in GO_ASPECTS:
        raise ValueError(f"Method {method!r} requires GO aspect in {list(GO_ASPECTS)}, got {aspect!r}")

    family, allowed_roles, handler = _SPECS[method]
    vcfg = ViewsConfig.model_validate(views or {})
    if disallowed := sorted({k for k, v in vcfg.model_dump().items() if v is not None} - allowed_roles):
        raise ValueError(
            f"Unsupported view role(s) {disallowed} for {method!r}; allowed: {sorted(allowed_roles)}"
        )

    known = frozenset(ds.proteins.ids.tolist())
    if bad_ids := [p for p in split.proteins.tolist() if p not in known]:
        raise ValueError(
            f"Split references {len(bad_ids)} protein(s) absent from Dataset, e.g. {bad_ids[:3]}"
        )

    train_ids = [str(p) for p in split.ids("train").tolist()]
    valid_ids = [str(p) for p in split.ids("valid").tolist()]
    test_ids = [str(p) for p in split.ids("test").tolist()]
    if not train_ids or not test_ids:
        raise ValueError("Split must contain non-empty 'train' and 'test' protein folds")
    if set(train_ids) & set(test_ids):
        raise ValueError("Split 'train' and 'test' protein IDs must be disjoint")

    if aspect not in ds.term_space or len(ds.term_space[aspect]) == 0:
        raise ValueError(f"Dataset {ds.name!r} lacks non-empty term_space for aspect {aspect!r}")
    tspace: TermSpace = ds.term_space[aspect]
    if ds.labels_propagated and aspect in ds.labels_propagated:
        raw, labels_source = ds.labels_propagated[aspect], "propagated"
    elif aspect in ds.labels:
        raw, labels_source = ds.labels[aspect], "direct"
    else:
        raise ValueError(f"Dataset {ds.name!r} has no labels for aspect {aspect!r}")
    label_mat = raw.select_terms(tspace, missing="empty")
    d = label_mat.matrix.data
    if d.size and (not np.all(np.isfinite(d)) or not np.all((d == 0.0) | (d == 1.0))):
        raise ValueError(f"Labels for aspect {aspect!r} must be strictly binary in {{0, 1}}")

    terms = [str(t) for t in tspace.terms.tolist()]
    train_csr = _select_csr(label_mat, train_ids)
    if train_csr.nnz == 0:
        raise ValueError(f"Training split has zero positive annotations in term_space[{aspect!r}]")

    out_path = Path(out)
    if out_path.exists() and not out_path.is_dir():
        raise NotADirectoryError(f"Export path exists and is not a directory: {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    ctx = _Ctx(
        ds,
        split,
        aspect,
        method,
        out_path,
        vcfg,
        known,
        train_ids,
        valid_ids,
        test_ids,
        label_mat,
        train_csr,
        terms,
    )
    views_used, files, extra_counts, req_train, rec_params, notes = handler(ctx)
    counts = {"terms": len(terms), "train_proteins": len(train_ids), "valid_proteins": len(valid_ids)}
    counts.update(test_proteins=len(test_ids), train_positive_annotations=int(train_csr.nnz), **extra_counts)
    report: dict[str, Any] = {
        "dataset": str(ds.name),
        "method": method,
        "protocol": "reference",
        "aspect": aspect,
        "adapter_family": family,
        "out_dir": str(out_path),
        "ontology_release": str(tspace.ontology),
        "labels_source": labels_source,
        "views_used": dict(views_used),
        "files": list(files),
        "counts": counts,
        "test_labels_exported": False,
        "requires_training": bool(req_train),
        "recommended_params": rec_params,
        "notes": notes,
    }
    json.dumps(report, allow_nan=False)
    return report
