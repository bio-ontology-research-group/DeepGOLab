"""The structure-based benchmark of DeepFRI (Gligorijevic et al. 2021): non-redundant PDB chains with GO and EC
labels, the published train/valid/test lists and the test subsets at <30/40/50/70/95 % sequence identity.
See docs/datasets.md.

No coordinate files are read: the `structure` view only records the PDB chain ids (`PDBID-CHAIN`)."""

# ruff: noqa: E501
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np

from deepgolab._release import obo_release_id
from deepgolab.datasets._convert import OboInfo, sets_to_matrix
from deepgolab.datasets.base import ASPECTS, Dataset
from deepgolab.registry import register
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

PAPER = (
    "Gligorijevic et al. 2021, Structure-based protein function prediction using graph convolutional networks, "
    "Nature Communications 12:3168 (DeepFRI); data: github.com/flatironinstitute/DeepFRI preprocessing/data"
)
CUTOFFS = (30, 40, 50, 70, 95)
_CHAIN = re.compile(r"^[0-9A-Za-z]{4}-\S+$")
_SECTION_TO_ASPECT = {"molecular_function": "mf", "biological_process": "bp", "cellular_component": "cc"}


def read_fasta(path: Path) -> dict[str, str]:
    """`>ID description` records (id = first word); sequence lines are concatenated."""
    out: dict[str, list[str]] = {}
    cur = None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            cur = line[1:].split()[0]
            if cur in out:
                raise ValueError(f"duplicate FASTA id {cur} in {path}")
            out[cur] = []
        elif cur is not None and line.strip():
            out[cur].append(line.strip())
    return {k: "".join(v) for k, v in out.items()}


def read_annotations(path: Path) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """Parse `*_annot.tsv`: header blocks `### GO-terms (<namespace>)` / `### EC-numbers` followed by one line of
    tab-separated ids (and `### GO-names` lines, ignored), then `### PDB-chain<TAB>...` and one row per chain:
    chain, then one comma-separated column per block. Returns ({block: term list in file order},
    {chain: {block: [terms]}})."""
    lines = Path(path).read_text().split("\n")
    terms: dict[str, list[str]] = {}
    blocks: list[str] = []
    i = 0
    while i < len(lines) and not lines[i].startswith("### PDB-chain"):
        m = re.match(r"^### (GO-terms|EC-numbers)(?: \((\w+)\))?$", lines[i])
        if m:
            key = _SECTION_TO_ASPECT[m.group(2)] if m.group(2) else "ec"
            terms[key] = [t for t in lines[i + 1].split("\t") if t]
            blocks.append(key)
            i += 1
        i += 1
    if i >= len(lines):
        raise ValueError(f"{path}: no '### PDB-chain' header line")
    head = lines[i].split("\t")
    if len(head) != 1 + len(blocks):
        raise ValueError(f"{path}: header has {len(head)} columns for {len(blocks)} term blocks")
    rows: dict[str, dict[str, list[str]]] = {}
    for line in lines[i + 1 :]:
        if not line:
            continue
        f = line.split("\t")
        if not _CHAIN.match(f[0]) or len(f) > len(head):
            raise ValueError(f"{path}: malformed row {line[:60]!r}")
        if f[0] in rows:
            raise ValueError(f"{path}: duplicate chain {f[0]}")
        f += [""] * (len(head) - len(f))
        rows[f[0]] = {b: [t for t in f[1 + k].split(",") if t] for k, b in enumerate(blocks)}
    return terms, rows


def read_identity_flags(path: Path) -> tuple[list[str], dict[str, dict[int, int]]]:
    """`*_test.csv`: `PDB-chain,<30%,<40%,<50%,<70%,<95%`, 1 = the chain belongs to the test subset of that
    cut-off. Returns (chain order, {chain: {cutoff: 0|1}})."""
    with open(path, newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        cut = [int(re.fullmatch(r"<(\d+)%", h).group(1)) for h in head[1:]]
        if tuple(cut) != CUTOFFS:
            raise ValueError(f"{path}: unexpected cut-offs {cut}")
        order, flags = [], {}
        for r in rd:
            if r[0] in flags:
                raise ValueError(f"{path}: duplicate chain {r[0]}")
            order.append(r[0])
            flags[r[0]] = {c: int(v) for c, v in zip(cut, r[1:])}
    return order, flags


def _read_list(path: Path) -> list[str]:
    ids = Path(path).read_text().split()
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate chains")
    return ids


def build_deepfri(
    snapshot, *, task: str, name: str, hits: bool = True, diamond_threads: int | None = None, **params
) -> Dataset:
    """Common builder of `deepfri_go` (`task='go'`) and `deepfri_ec` (`task='ec'`)."""
    names = [f"{task}_{k}" for k in ("annot", "sequences", "train", "valid", "test", "test_identity")]
    if task == "go":
        names.append("go")
    snapshot.fetch(names)
    P = {
        k: snapshot.path(f"{task}_{k}")
        for k in ("annot", "sequences", "train", "valid", "test", "test_identity")
    }

    seqs = read_fasta(P["sequences"])
    block_terms, rows = read_annotations(P["annot"])
    folds = {"train": _read_list(P["train"]), "valid": _read_list(P["valid"]), "test": _read_list(P["test"])}
    order, flags = read_identity_flags(P["test_identity"])
    if set(order) != set(folds["test"]):
        raise ValueError("test.csv and test.txt list different chains")
    if set(rows) != set(seqs):
        raise ValueError("annotation file and sequence FASTA list different chains")
    listed = {p for v in folds.values() for p in v}
    if not listed <= set(rows):
        raise ValueError("a listed chain has no annotation row")
    if sum(len(v) for v in folds.values()) != len(listed):
        raise ValueError("a chain is in more than one of train/valid/test")

    ids = list(seqs)
    fold_of = {p: f for f, v in folds.items() for p in v}
    unassigned = [p for p in ids if p not in fold_of]  # EC: two chains of 4UDF are in no list

    meta: dict[str, Any] = {
        "paper": PAPER,
        "views": "sequence; structure = PDB chain ids only (no coordinates); hits:diamond (valid and test chains "
        "against train+valid, computed here)",
        "labels": "flat term lists as published: nothing is propagated or added by deepgolab. `labels` and "
        "`labels_propagated` are the same matrix: no direct-only set is published, and for GO the "
        "published lists are closed under is_a within the published term lists (docs/datasets.md)",
        "n_chains": len(ids),
        "n_unassigned_chains": len(unassigned),
        "unassigned_chains": unassigned,
        "published_fold_sizes": {f: len(v) for f, v in folds.items()},
        "identity_subsets": {
            "meaning": "test.csv column `<X%` = 1: the test chain has less than X % sequence identity to every "
            "train chain (as stated by the DeepFRI/GearNet papers; cd-hit; see docs/datasets.md)",
            "sizes": {str(c): sum(flags[p][c] for p in order) for c in CUTOFFS},
            "non_nested_chains": [
                p for p in order if any(flags[p][a] > flags[p][b] for a, b in zip(CUTOFFS, CUTOFFS[1:]))
            ],
        },
    }

    labels: dict[str, ProteinTermMatrix] = {}
    tspace: dict[str, TermSpace] = {}
    if task == "go":
        go = snapshot.path("go")
        obo = OboInfo(go)
        release = obo_release_id(go, name="go")
        ontology_path = go
        resolution = {"alt_resolved": 0, "unknown": 0, "obsolete": 0, "other_namespace": 0}
        for a in ASPECTS:

            def prim(t, a=a):
                if t in obo.alt:
                    resolution["alt_resolved"] += 1
                r = obo.resolve(t)
                if r is None:
                    resolution["obsolete" if t in obo.aspect else "unknown"] += 1
                elif obo.aspect[r] != a:
                    resolution["other_namespace"] += 1
                    return None
                return r

            terms = list(dict.fromkeys(x for x in map(prim, block_terms[a]) if x))
            annots = {p: {x for x in map(prim, r[a]) if x} for p, r in rows.items()}
            have = [p for p in ids if annots[p]]
            ts = TermSpace(release, np.asarray(terms, dtype=object))
            mat = sets_to_matrix(have, annots, terms)
            labels[a] = ProteinTermMatrix(
                have, ts, mat, "labels", {"aspect": a, "kind_of_labels": "as published"}
            )
            tspace[a] = ts
        meta.update(
            ontology_release=release,
            label_resolution=resolution,
            ontology_note="the data ship no go.obo and state no GO release (SIFTS 2019/06/18, PDB 24.19, "
            "UniProtKB 2019.06); release 2020-06-01 was identified by experiment: the only one "
            "of 13 releases (2019-12-09 .. 2020-12-08) under which every label set is closed "
            "under is_a within the published term lists",
        )
    else:
        release = f"ec:{Path(P['annot']).name.split('_annot')[0]}"
        ontology_path = None
        terms = list(dict.fromkeys(block_terms["ec"]))
        annots = {p: set(r["ec"]) for p, r in rows.items()}
        stray = sorted({t for s in annots.values() for t in s} - set(terms))
        if stray:
            raise ValueError(f"EC numbers in rows but not in the header list: {stray[:5]}")
        have = [p for p in ids if annots[p]]
        ts = TermSpace(release, np.asarray(terms, dtype=object))
        labels["ec"] = ProteinTermMatrix(
            have,
            ts,
            sets_to_matrix(have, annots, terms),
            "labels",
            {"aspect": "ec", "kind_of_labels": "as published (leaf and partial EC)"},
        )
        tspace["ec"] = ts
        meta.update(
            ontology_release=release,
            ontology_note="EC numbers are used as flat labels (partial numbers such as 3.2.2.- are separate "
            "labels, as published); there is no ontology file",
        )

    views: dict[str, Any] = {"sequence": seqs, "structure": {p: p for p in ids}}
    splits: dict[str, Split] = {}
    pub_fold = [fold_of.get(p, "dropped") for p in ids]
    splits["published"] = Split(
        np.asarray(ids, dtype=object),
        np.asarray(pub_fold, dtype=object),
        meta={"method": "published train/valid/test lists of DeepFRI", "source": name},
    )
    for c in CUTOFFS:
        f = [
            ("test" if flags[p][c] else "dropped") if fold_of.get(p) == "test" else fold_of.get(p, "dropped")
            for p in ids
        ]
        splits[f"identity_{c}"] = Split(
            np.asarray(ids, dtype=object),
            np.asarray(f, dtype=object),
            meta={
                "method": f"published train/valid; test = chains of the published test set flagged <{c}% in test.csv; "
                "other test chains are fold 'dropped'",
                "cutoff": c,
                "source": name,
            },
        )

    if hits:
        views["hits:diamond"] = _diamond_hits(ids, seqs, fold_of, diamond_threads)
    meta["source"] = {
        "snapshot": snapshot.name,
        "resources": {
            n: {
                "url": snapshot.resource(n).url,
                "sha256": snapshot.resource(n).sha256,
                "size": snapshot.resource(n).size,
            }
            for n in names
        },
    }
    return Dataset(name, ProteinSet(ids, views), labels, tspace, ontology_path, splits, dict(labels), meta)


def _diamond_hits(ids, seqs, fold_of, threads):
    """valid and test chains (queries) against train+valid chains with DIAMOND --ultra-sensitive, e-value 10, all
    hits, self hits removed. Sensitive on purpose: the leak report needs the weak hits, and the CAFA-style BLAST
    baseline uses no e-value filter."""
    import polars as pl

    from deepgolab.hits import HitTable
    from deepgolab.tools import diamond, workdir

    db = [p for p in ids if fold_of.get(p) in ("train", "valid")]
    qs = [p for p in ids if fold_of.get(p) in ("valid", "test")]
    with workdir("deepfri") as wd:
        for fn, sel in (("db.fa", db), ("q.fa", qs)):
            (wd / fn).write_text("".join(f">{p}\n{seqs[p]}\n" for p in sel))
        h = diamond.search(
            wd / "q.fa",
            wd / "db.fa",
            wd / "hits",
            sensitivity="ultra-sensitive",
            evalue=10.0,
            max_target_seqs=0,
            threads=threads,
        )
        tab = h.table.filter(pl.col("query") != pl.col("target"))
        meta = dict(
            h.meta,
            note="queries = valid+test chains, targets = train+valid chains; self hits removed",
            n_queries=len(qs),
            n_targets=len(db),
        )
    return HitTable(tab, meta)


@register("dataset", "deepfri_go")
def build_go(snapshot, **params) -> Dataset:
    """DeepFRI GO benchmark (nrPDB-GO_2019.06.18): 36,641 PDB chains, MF/BP/CC term lists as published (flat,
    not propagated by deepgolab), splits `published` and `identity_{30,40,50,70,95}`."""
    return build_deepfri(snapshot, task="go", name="deepfri_go", **params)


@register("dataset", "deepfri_ec")
def build_ec(snapshot, **params) -> Dataset:
    """DeepFRI EC benchmark (nrPDB-EC_2020.04): 19,201 PDB chains with EC numbers as flat labels (aspect `ec`),
    same split names as `deepfri_go`."""
    return build_deepfri(snapshot, task="ec", name="deepfri_ec", **params)
