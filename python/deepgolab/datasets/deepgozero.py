"""DeepGOZero's UniProtKB/Swiss-Prot dataset (release 2021_04, GO 2021-11-16) and, with the same file layout,
the DeepGO-SE (deepgo2) training data. See docs/datasets.md."""
from __future__ import annotations

import glob
import hashlib
import re
import tarfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from deepgolab._release import obo_release_id
from deepgolab.datasets._convert import (
    OboInfo,
    frame_columns,
    read_hits,
    resolve_set,
    sets_to_matrix,
    source_meta,
)
from deepgolab.datasets._unpickle import restricted_load
from deepgolab.datasets.base import ASPECTS, Dataset, SparseView
from deepgolab.features.store import EmbeddingStore, EmbeddingView, encoder_id, seq_key
from deepgolab.registry import register
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

PAPER_DGZ = ("Kulmanov, Guzman-Vega, ... Hoehndorf 2022, Protein function prediction as approximate semantic entailment"
             " (DeepGOZero), Bioinformatics 38(Suppl 2) / bioRxiv 10.1101/2022.01.14.476325")
PAPER_SE = "Kulmanov et al. 2024, Protein function prediction as approximate semantic entailment (DeepGO-SE), Nat. Mach. Intell."
EXPERIMENTAL = "EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC, HTP, HDA, HMP, HGI, HEP (CAFA experimental incl. high-throughput codes)"


def _union_find_groups(sim_file: Path, proteins: set[str], min_pident: float = 50.0) -> dict[str, int]:
    """Connected components of the graph with an edge where the published all-vs-all DIAMOND identity is
    >= min_pident (the grouping rule of deepgozero_data.py: `score < 0.5 -> skip`)."""
    t = pl.read_csv(sim_file, separator="\t", has_header=False, new_columns=["a", "b", "pident"],
                    schema_overrides={"a": pl.Utf8, "b": pl.Utf8, "pident": pl.Float64})
    t = t.filter((pl.col("pident") >= min_pident) & (pl.col("a") != pl.col("b"))
                 & pl.col("a").is_in(list(proteins)) & pl.col("b").is_in(list(proteins)))
    idx = {p: i for i, p in enumerate(sorted(proteins))}
    parent = np.arange(len(idx))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(t["a"].to_list(), t["b"].to_list()):
        ra, rb = find(idx[a]), find(idx[b])
        if ra != rb:
            parent[ra] = rb
    return {p: find(i) for p, i in idx.items()}


def build_deepgo_style(snapshot, *, resource: str, name: str, root: str | None, paper: str, split_name: str,
                       split_method: str, sim_file: str | None = None, published_counts: bool = False,
                       frame_loader: Callable[[str, str], dict[str, list]] | None = None,
                       extra_views: Callable[[list[str]], tuple[dict[str, Any], dict[str, Any]]] | None = None,
                       extra_meta: dict[str, Any] | None = None, **params) -> Dataset:
    """Common conversion of the DeepGO-family pickles `<root>/<aspect>/{train,valid,test}_data.pkl`,
    `terms.pkl` (column gos), `interpros.pkl`, `<root>/go.obo`, and `<aspect>/test_diamond.res`.

    `frame_loader(aspect, fold)` replaces reading `<aspect>/<fold>_data.pkl` from the unpacked directory (the
    DeepGO-SE pickles are streamed out of the archive, see `build_se`); `extra_views(ids)` returns
    (views, meta) added after the proteins are known."""
    snapshot.fetch([resource])
    base = snapshot.path(resource)
    if root is None:
        found = sorted(glob.glob(str(base / "**" / "go.obo"), recursive=True))
        if not found:
            raise FileNotFoundError(f"no go.obo under {base}")
        R = Path(found[0]).parent
    else:
        R = base / root
    obo = OboInfo(R / "go.obo")
    release = obo_release_id(R / "go.obo", name="go")
    used: list[Path] = [R / "go.obo"]

    seqs: dict[str, str] = {}
    taxon: dict[str, int | None] = {}
    iprs: dict[str, list[str]] = {}
    ids: list[str] = []
    seen: set[str] = set()
    labels, labels_prop, tspace, splits, hits = {}, {}, {}, {}, {}
    dropped = {"unknown": 0, "obsolete": 0, "alt_resolved": 0}  # direct (exp_annotations)
    dropped_prop = {"unknown": 0, "obsolete": 0, "alt_resolved": 0}  # propagated (prop_annotations)
    vocab: list[str] = []

    for a in ASPECTS:
        direct: dict[str, set[str]] = {}
        prop: dict[str, set[str]] = {}
        counts = {}
        fold: dict[str, str] = {}
        order: list[str] = []
        for f in ("train", "valid", "test"):
            path = R / a / f"{f}_data.pkl"
            if frame_loader is None:
                used.append(path)
                c = frame_columns(path)
            else:
                c = frame_loader(a, f)
            if published_counts:
                # Their evaluator counts whole-protein annotations before resolving IDs
                # or slicing by namespace. Keep folds separate for evaluation only.
                counts[f] = dict(Counter(t for row in c["prop_annotations"] for t in set(row)))
            for k, p in enumerate(c["proteins"]):
                fold[p] = f
                order.append(p)
                seqs.setdefault(p, c["sequences"][k])
                if "orgs" in c:
                    o = str(c["orgs"][k]).strip()
                    taxon.setdefault(p, int(o) if o.isdigit() else None)
                if "interpros" in c:
                    iprs.setdefault(p, list(c["interpros"][k]))
                direct[p] = resolve_set(obo, c["exp_annotations"][k], a, dropped)
                prop[p] = resolve_set(obo, c["prop_annotations"][k], a, dropped_prop)
        terms_a = frame_columns(R / a / "terms.pkl")["gos"]
        used.append(R / a / "terms.pkl")
        all_terms = sorted(set(terms_a) | {t for s in prop.values() for t in s} | {t for s in direct.values() for t in s})
        ts = TermSpace(release, np.asarray(all_terms, dtype=object))
        labels[a] = ProteinTermMatrix(order, ts, sets_to_matrix(order, direct, all_terms), "labels",
                                      {"aspect": a, "kind_of_labels": "direct experimental (exp_annotations)"})
        labels_prop[a] = ProteinTermMatrix(order, ts, sets_to_matrix(order, prop, all_terms), "labels",
                                           {"aspect": a, "kind_of_labels": "propagated (prop_annotations)"})
        tspace[a] = TermSpace(release, np.asarray(terms_a, dtype=object))
        splits[f"{split_name}_{a}"] = Split(np.asarray(order, dtype=object), np.asarray([fold[p] for p in order], dtype=object),
                                            meta={"method": split_method, "aspect": a, "source": name})
        if published_counts:
            splits[f"{split_name}_{a}"].meta["propagated_counts"] = counts
        for p in order:
            if p not in seen:
                seen.add(p)
                ids.append(p)
        dres = R / a / "test_diamond.res"
        if dres.exists():
            used.append(dres)
            hits[f"hits:diamond_{a}"] = read_hits(dres, {"tool": "diamond", "version": "not stated in the data",
                                                         "role": f"test queries vs train+valid of {a}",
                                                         "command": "diamond blastp --more-sensitive --outfmt 6 qseqid sseqid bitscore pident (run_diamond.sh)"},
                                                  columns=("query", "target", "bitscore", "pident"))
        if (R / a / "interpros.pkl").exists() and not vocab:
            vocab = frame_columns(R / a / "interpros.pkl")["interpros"]
            used.append(R / a / "interpros.pkl")

    views: dict[str, Any] = {"sequence": seqs, "taxon": taxon}
    views.update(hits)
    view_meta: dict[str, Any] = {}
    if extra_views is not None:
        ev, view_meta = extra_views(ids)
        views.update(ev)
    if vocab and iprs:
        vi = {v: i for i, v in enumerate(vocab)}
        r, c = [], []
        for i, p in enumerate(ids):
            for x in iprs.get(p, ()):
                j = vi.get(x)
                if j is not None:
                    r.append(i)
                    c.append(j)
        views["domains"] = SparseView(ids, vocab, sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(ids), len(vocab))))

    meta: dict[str, Any] = {
        "paper": paper, "experimental": EXPERIMENTAL, "ontology_release": release,
        "source": source_meta(snapshot, resource, used), "direct_label_resolution": dropped, "propagated_label_resolution": dropped_prop,
        "views": "sequence, taxon (NCBI taxon id, from 'orgs'), domains (InterPro, sparse), hits:diamond_<aspect> (per-aspect test hits)",
    }
    meta.update(view_meta)
    meta.update(extra_meta or {})
    sf = R / sim_file if sim_file else None
    if sf is not None and sf.exists():
        from deepgolab._release import file_sha256

        meta["groups"] = {}
        for a in ASPECTS:
            sp_ = splits[f"{split_name}_{a}"]
            grp = _union_find_groups(sf, set(sp_.proteins.tolist()))
            folds_per_group: dict[int, set[str]] = {}
            for p, f in zip(sp_.proteins.tolist(), sp_.fold.tolist()):
                folds_per_group.setdefault(grp[p], set()).add(f)
            meta["groups"][a] = {"n_groups": len(folds_per_group),
                                 "groups_spanning_folds": sum(1 for v in folds_per_group.values() if len(v) > 1)}
        meta["source"]["files"][str(sf.relative_to(base))] = file_sha256(sf)
    return Dataset(name, ProteinSet(ids, views), labels, tspace, R / "go.obo", splits, labels_prop, meta)


@register("dataset", "deepgozero_swissprot")
def build(snapshot, **params) -> Dataset:
    """DeepGOZero UniProtKB-SwissProt dataset: proteins with experimental annotations (CAFA codes incl.
    high-throughput), split per aspect into groups of proteins linked by >= 50 % DIAMOND identity, 81 / 9 / 10 %
    of the groups for train / valid / test (random, seed 0). `labels` = exp_annotations, `labels_propagated`
    = prop_annotations, `term_space` = terms.pkl (root excluded), views: sequence, taxon, domains (InterPro),
    hits:diamond_<aspect>. Splits: identity50_mf / identity50_bp / identity50_cc."""
    return build_deepgo_style(
        snapshot, resource="data", name="deepgozero_swissprot", root="data", paper=PAPER_DGZ,
        split_name="identity50", split_method="groups of proteins >= 50 % identical (DIAMOND), whole groups to one fold",
        sim_file="swissprot_exp.sim", **params)


ESM2_MODEL = "esm2_t36_3B_UR50D"
ESM2_LAYER = 36
ESM2_DIM = 2560
ESM2_VIEW = "embedding:esm2_t36_3B"
_SE_KEEP = ("proteins", "sequences", "orgs", "interpros", "exp_annotations", "prop_annotations")
_SE_FRAME = re.compile(r"(?:^|/)(mf|bp|cc)/(train|valid|test)_data\.pkl$")


class _HashingReader:
    """Read-only file wrapper that sha256-hashes every byte read (so a streamed member gets a checksum)."""

    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        self.n += len(b)
        return b

    def readline(self, n=-1):
        b = self.f.readline(n)
        self.h.update(b)
        self.n += len(b)
        return b

    def readinto(self, buf):
        n = self.f.readinto(buf)
        self.h.update(memoryview(buf)[:n])
        self.n += n
        return n

    def drain(self) -> str:
        while self.read(1 << 22):
            pass
        return self.h.hexdigest()


def _stream_se_frames(archive: Path, store: EmbeddingStore, mismatch: dict[str, int]) -> tuple[dict, dict]:
    """One pass over `training-data.tar.gz`: for every `<aspect>/<fold>_data.pkl` keep the non-embedding columns
    (`_SE_KEEP`) and write the `esm2` column into `store` (keyed by the sequence hash). The 3.7 GB pickles are
    never written to disk. Returns ({(aspect, fold): columns}, {member: sha256})."""
    frames: dict[tuple[str, str], dict[str, list]] = {}
    sha: dict[str, str] = {}
    with tarfile.open(archive, "r|gz") as tf:
        for m in tf:
            hit = _SE_FRAME.search(m.name) if m.isfile() else None
            if hit is None:
                continue
            rd = _HashingReader(tf.extractfile(m))
            df = restricted_load(rd)
            cols = {c: df[c].tolist() for c in df.columns if c in _SE_KEEP}
            if "esm2" in df.columns:
                x = np.stack([np.asarray(v, dtype=np.float32) for v in df["esm2"].tolist()])
                if x.shape[1] != ESM2_DIM:
                    raise ValueError(f"{m.name}: esm2 has dimension {x.shape[1]}, expected {ESM2_DIM}")
                keys = [seq_key(q) for q in cols["sequences"]]
                have = [i for i, k in enumerate(keys) if k in store]
                if have:  # same sequence already stored (other aspect): must carry the identical vector
                    old = store.get([keys[i] for i in have])
                    mismatch["rows_compared"] += len(have)
                    mismatch["rows_different"] += int((np.abs(old - x[have]).max(axis=1) > 0).sum())
                store.put(keys, x)
                mismatch["seen"] += len(keys)
                del x
            del df
            frames[(hit.group(1), hit.group(2))] = cols
            sha[m.name] = rd.drain()
    return frames, sha


def _diamond_hits(frames: dict, evalue: float, threads: int, sensitivity: str) -> dict[str, Any]:
    """`hits:diamond_<aspect>`: the test proteins of each aspect against its train+valid proteins, as
    DeepGOZero's run_diamond.sh does (the DeepGO-SE archive ships no DIAMOND output). Run on the sequences of
    the dataset itself, so every hit table is reproducible from the pinned archive and the DIAMOND version in `meta`."""
    import tempfile

    from deepgolab.tools import diamond

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="deepgo_se_diamond_", dir=None) as td:
        td = Path(td)
        for a in ASPECTS:
            db = {p: q for f in ("train", "valid") for p, q in zip(frames[(a, f)]["proteins"], frames[(a, f)]["sequences"])}
            qr = dict(zip(frames[(a, "test")]["proteins"], frames[(a, "test")]["sequences"]))
            for name, d in (("db", db), ("q", qr)):
                with open(td / f"{a}_{name}.fa", "w") as f:
                    for p, q in d.items():
                        f.write(f">{p}\n{q}\n")
            h = diamond.search(td / f"{a}_q.fa", td / f"{a}_db.fa", td / f"{a}_hits", sensitivity=sensitivity,
                               evalue=evalue, threads=threads)
            h.meta["role"] = f"test queries vs train+valid of {a}"
            out[f"hits:diamond_{a}"] = h
    return out


@register("dataset", "deepgo_se")
def build_se(snapshot, **params) -> Dataset:
    """DeepGO-SE (deepgo2) training data: same pickle layout as DeepGOZero's, split by groups of proteins that
    share any DIAMOND hit with e-value <= 1e-3 (so test proteins have no detectable similarity to training).
    `labels` = exp_annotations, `labels_propagated` = prop_annotations, `term_space` = terms.pkl. Views: sequence,
    taxon, domains (InterPro) and, if the pickles carry them, `embedding:esm2_t36_3B`: the ESM2 (esm2_t36_3B_UR50D,
    layer 36, mean over residues) vectors shipped in the column `esm2`, written to the EmbeddingStore under
    `$PROTFUNC_DATA/embeddings/` without recomputing. The aspect pickles are streamed from the archive (they are
    about 8 GB unpacked); neXtProt files and PPI graphs are not converted. `diamond=True` adds
    `hits:diamond_<aspect>` (test vs train+valid, `diamond_evalue` default 10 so a predictor can filter,
    `diamond_sensitivity` default more-sensitive, as run_diamond.sh of DeepGOZero). See docs/datasets.md."""
    snapshot.fetch(["training_data"])
    root = params.pop("root", None)
    want_diamond = bool(params.pop("diamond", False))
    d_evalue = float(params.pop("diamond_evalue", 10.0))
    d_sens = str(params.pop("diamond_sensitivity", "more-sensitive"))
    d_threads = int(params.pop("diamond_threads", 8))
    from deepgolab.snapshot import data_root

    eid = encoder_id(ESM2_MODEL, ESM2_LAYER, "mean", 1022, "float32")
    store = EmbeddingStore(
        params.pop("embedding_root", None) or data_root() / "embeddings", eid, dim=ESM2_DIM, dtype="float32",
        config={"model": ESM2_MODEL, "layer": ESM2_LAYER, "pooling": "mean", "max_len": 1022,
                "source": "column `esm2` of the DeepGO-SE training pickles (deepgo2 deepgo/extract_esm.py)"})
    mismatch = {"rows_compared": 0, "rows_different": 0, "seen": 0}
    frames, sha = _stream_se_frames(snapshot.archive_path("training_data"), store, mismatch)

    def loader(a: str, f: str) -> dict[str, list]:
        return frames[(a, f)]

    def views(ids: list[str]):
        extra = _diamond_hits(frames, d_evalue, d_threads, d_sens) if want_diamond else {}
        if not mismatch["seen"]:
            return extra, {}
        seq = {p: q for (a, f), c in frames.items() for p, q in zip(c["proteins"], c["sequences"])}
        v = EmbeddingView(store, {p: seq_key(seq[p]) for p in ids})
        return {ESM2_VIEW: v, **extra}, {"embedding": {
            "view": ESM2_VIEW, "store": str(store.dir), "encoder": eid, "dim": ESM2_DIM, "model": ESM2_MODEL,
            "layer": ESM2_LAYER, "pooling": "mean over residues (BOS/EOS excluded), sequences cut at 1022",
            "rows_in_store": len(store),
            "same_sequence_other_aspect_compared": {k: v for k, v in mismatch.items() if k != "seen"},
            "note": "column `esm2`, 2560 values = hidden size of esm2_t36_3B_UR50D; the pickles also carry `esm` "
                    "(1280, ESM-1b), which is not exposed"}}

    ds = build_deepgo_style(
        snapshot, resource="training_data", name="deepgo_se", root=root, paper=PAPER_SE,
        split_name="nohit", split_method="groups of proteins with any DIAMOND hit (e-value <= 0.001), whole groups to one fold",
        frame_loader=loader, extra_views=views, extra_meta={"streamed_members_sha256": sha}, **params)
    return ds
