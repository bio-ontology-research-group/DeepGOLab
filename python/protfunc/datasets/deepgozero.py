"""DeepGOZero's UniProtKB/Swiss-Prot dataset (release 2021_04, GO 2021-11-16) and, with the same file layout,
the DeepGO-SE (deepgo2) training data. See docs/datasets.md."""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from protfunc._release import obo_release_id
from protfunc.datasets._convert import (
    OboInfo,
    frame_columns,
    read_hits,
    resolve_set,
    sets_to_matrix,
    source_meta,
)
from protfunc.datasets.base import ASPECTS, Dataset, SparseView
from protfunc.registry import register
from protfunc.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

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
                       split_method: str, sim_file: str | None = None, **params) -> Dataset:
    """Common conversion of the DeepGO-family pickles `<root>/<aspect>/{train,valid,test}_data.pkl`,
    `terms.pkl` (column gos), `interpros.pkl`, `<root>/go.obo`, and `<aspect>/test_diamond.res`."""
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
        fold: dict[str, str] = {}
        order: list[str] = []
        for f in ("train", "valid", "test"):
            path = R / a / f"{f}_data.pkl"
            used.append(path)
            c = frame_columns(path)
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
    sf = R / sim_file if sim_file else None
    if sf is not None and sf.exists():
        from protfunc._release import file_sha256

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


@register("dataset", "deepgo_se")
def build_se(snapshot, **params) -> Dataset:
    """DeepGO-SE (deepgo2) training data: same pickle layout as DeepGOZero's, split by groups of proteins that
    share any DIAMOND hit with e-value <= 1e-3 (so test proteins have no detectable similarity to training).
    NOT verified against the real files (not downloaded, disk budget); see docs/datasets.md."""
    return build_deepgo_style(
        snapshot, resource="training_data", name="deepgo_se", root=params.pop("root", None), paper=PAPER_SE,
        split_name="nohit", split_method="groups of proteins with any DIAMOND hit (e-value <= 0.001), whole groups to one fold",
        **params)
