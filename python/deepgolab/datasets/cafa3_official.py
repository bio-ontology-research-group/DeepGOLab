# ruff: noqa: E501  (long provenance strings)
"""The OFFICIAL CAFA3 data (Zhou et al. 2019): training set, targets, benchmark20171115 and its NK/LK lists.

See docs/datasets.md ("cafa3_official").  Nothing here is a pickle: every file is plain text (FASTA, TSV, OBO),
so the restricted unpickler is only used when ``deepgoplus_hits`` is asked for.
"""

from __future__ import annotations

import re
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import polars as pl

from deepgolab._release import file_sha256, obo_release_id
from deepgolab.datasets._convert import OboInfo, resolve_set, sets_to_matrix
from deepgolab.datasets.base import ASPECTS, LETTER_TO_ASPECT, Dataset
from deepgolab.hits import HitTable
from deepgolab.registry import register
from deepgolab.snapshot import UnsafeArchiveError, _check_member_name, data_root
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

PAPER = (
    "Zhou et al. 2019, The CAFA challenge reports improved protein function prediction and new functional "
    "annotations for hundreds of genes through experimental screens, Genome Biology 20:244"
)
EXPERIMENTAL = "EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC (benchmark20171115/00README.txt)"
ONT = {"mf": "MFO", "bp": "BPO", "cc": "CCO"}
LIST_RE = re.compile(r"^(mfo|bpo|cco)_([A-Za-z0-9]+)_(type1|type2|typex)\.txt$")
TYPE_NAME = {"type1": "nk", "type2": "lk", "typex": "nklk"}
RELATIONS = ("is_a", "part_of")


def read_tar_members(path: Path) -> dict[str, bytes]:
    """All regular files of a (possibly gzip-compressed) tar archive, read into memory and never written to disk;
    member names are checked like the snapshot unpacker does."""
    out: dict[str, bytes] = {}
    with tarfile.open(path, "r:*") as tf:
        for m in tf:
            _check_member_name(m.name)
            if m.isdev() or m.isfifo():
                raise UnsafeArchiveError(f"device or fifo in archive: {m.name!r}")
            if m.isfile():
                out[m.name] = tf.extractfile(m).read()
    return out


def read_fasta(text: str, wanted: set[str] | None = None) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith(">"):
            cur = line[1:].split()[0]
            if wanted is not None and cur not in wanted:
                cur = None
            else:
                seqs[cur] = []
        elif cur is not None:
            seqs[cur].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def write_fasta(path: Path, seqs: dict[str, str], ids) -> None:
    with open(path, "w") as f:
        for p in ids:
            f.write(f">{p}\n{seqs[p]}\n")


def _pairs(text: str, cols: int) -> list[list[str]]:
    return [ln.split() for ln in text.splitlines() if ln.strip() and len(ln.split()) >= cols]


def official_paths(snapshot) -> dict[str, Path]:
    snapshot.fetch(["cafa3_supplement", "cafa3_training_data", "go_cafa3"])
    sup = snapshot.path("cafa3_supplement") / "supplementary_data"
    train = snapshot.path("cafa3_training_data") / "CAFA3_training_data"
    return {
        "benchmark_tar": sup / "cafa3" / "benchmark20171115.tar",
        "targets_tgz": sup / "cafa3" / "CAFA3_targets.tgz",
        "sheets": sup / "cafa3" / "sheets",
        "train_fasta": train / "uniprot_sprot_exp.fasta",
        "train_txt": train / "uniprot_sprot_exp.txt",
        "obo": snapshot.path("go_cafa3"),
    }


@register("dataset", "cafa3_official")
def build(
    snapshot,
    *,
    blast: bool = False,
    blast_bin: str | None = None,
    blast_threads: int | None = None,
    blast_self_hits: str = "remove",
    deepgoplus_hits: bool = False,
    **params,
) -> Dataset:
    """Official CAFA3: 66,841 Swiss-Prot training proteins (Sept 2016), the benchmark20171115 proteins with their
    leaf-only ground truth, and the official no-knowledge / limited-knowledge lists.

    * `labels[a]` direct annotations: training = `uniprot_sprot_exp.txt`, benchmark = the leaf-only ground truth
      `leafonly_{MFO,BPO,CCO}.txt` (rows = proteins with >= 1 annotation in the aspect).
    * `labels_propagated[a]`: the same, propagated along `is_a` and `part_of` inside the aspect with the CAFA3
      ontology (`go_cafa3.obo`, data-version 2016-05-31) by us; the release ships no propagated annotations.
    * `term_space[a]`: the terms with a (propagated) training annotation.
    * `splits`: `nk_<a>`, `lk_<a>`, `nklk_<a>` (train = all training proteins, test = the official list `<a>o_all_type1/2/x`).
    * `meta["benchmark_lists"][a][type][category]`: every official list (categories `all`, `eukarya`, `prokarya`, species).
    * `blast=True` adds `hits:blast` (BLAST+ 2.2.29 `blastp` of the benchmark proteins against the training
      sequences, defaults, the CAFA baseline README's command); with `blast_self_hits="remove"` (default) hits to a
      training protein of identical sequence are dropped, as `pfp_importblastp.m` drops self hits; `deepgoplus_hits=True` adds `hits:diamond`, the
      DIAMOND result file DeepGOPlus published for the same targets (bitscores only) from the
      `cafa3_deepgoplus` snapshot, for comparing the two evaluation protocols.
    """
    P = official_paths(snapshot)
    obo = OboInfo(P["obo"])
    release = obo_release_id(P["obo"], name="go")
    from deepgolab.ontology import Ontology

    go = Ontology.load(P["obo"], name="go", relations=RELATIONS)
    if go.release_id != release:
        raise RuntimeError("ontology release id mismatch")

    # ---- training ----------------------------------------------------------------------------
    train_seqs = read_fasta(P["train_fasta"].read_text())
    stats_tr = {
        "unknown": 0,
        "obsolete": 0,
        "alt_resolved": 0,
        "aspect_letter_mismatch": 0,
        "not_in_fasta": 0,
    }
    raw_tr: dict[str, set[str]] = defaultdict(set)
    for p, t, letter in _pairs(P["train_txt"].read_text(), 3):
        if p not in train_seqs:
            stats_tr["not_in_fasta"] += 1
            continue
        r = obo.resolve(t)
        if r is not None and obo.aspect[r] != LETTER_TO_ASPECT[letter]:
            stats_tr["aspect_letter_mismatch"] += 1
        raw_tr[p].add(t)
    direct_tr = {p: resolve_set(obo, s, None, stats_tr) for p, s in raw_tr.items()}

    # ---- benchmark ---------------------------------------------------------------------------
    bench = read_tar_members(P["benchmark_tar"])
    stats_bm = {"unknown": 0, "obsolete": 0, "alt_resolved": 0}
    direct_bm: dict[str, dict[str, set[str]]] = {}
    for a in ASPECTS:
        raw: dict[str, set[str]] = defaultdict(set)
        for p, t in _pairs(bench[f"benchmark20171115/groundtruth/leafonly_{ONT[a]}.txt"].decode(), 2):
            raw[p].add(t)
        direct_bm[a] = {p: resolve_set(obo, s, a, stats_bm) for p, s in raw.items()}
    lists: dict[str, dict[str, dict[str, list[str]]]] = {a: {} for a in ASPECTS}
    lists_too_few: dict[str, list[str]] = defaultdict(list)
    for name, data in bench.items():
        pp = PurePosixPath(name)
        if pp.parent.name == "too_few":
            lists_too_few[pp.name] = [x.strip() for x in data.decode().splitlines() if x.strip()]
            continue
        m = LIST_RE.match(pp.name)
        if m and pp.parent.name == "lists":
            a = {"mfo": "mf", "bpo": "bp", "cco": "cc"}[m.group(1)]
            lists[a].setdefault(TYPE_NAME[m.group(3)], {})[m.group(2)] = [
                x.strip() for x in data.decode().splitlines() if x.strip()
            ]
    bench_ids = sorted(
        {p for a in ASPECTS for p in direct_bm[a]}
        | {p for a in ASPECTS for t in lists[a].values() for ids in t.values() for p in ids}
    )

    # target sequences and taxa
    tg = read_tar_members(P["targets_tgz"])
    seqs_bm: dict[str, str] = {}
    taxon: dict[str, int] = {}
    want = set(bench_ids)
    for name, data in tg.items():
        m = re.match(r"^Target files/target\.(\d+)\.fasta$", name)
        if m:
            s = read_fasta(data.decode(), want)
            seqs_bm.update(s)
            taxon.update({p: int(m.group(1)) for p in s})
    missing = [p for p in bench_ids if p not in seqs_bm]
    bench_ids = [p for p in bench_ids if p in seqs_bm]

    # ---- labels ------------------------------------------------------------------------------
    anc_cache: dict[str, frozenset[str]] = {}

    def lift(t: str) -> frozenset[str]:
        if t not in anc_cache:
            a = obo.aspect[t]
            anc_cache[t] = frozenset(x for x in go.ancestors(t, reflexive=True) if obo.aspect.get(x) == a)
        return anc_cache[t]

    def propagate(s: set[str]) -> set[str]:
        out: set[str] = set()
        for t in s:
            out |= lift(t)
        return out

    train_ids = list(train_seqs)
    labels, labels_prop, tspace = {}, {}, {}
    for a in ASPECTS:
        d_tr = {p: {t for t in s if obo.aspect[t] == a} for p, s in direct_tr.items()}
        d_tr = {p: s for p, s in d_tr.items() if s}
        d_bm = {p: s for p, s in direct_bm[a].items() if s and p in seqs_bm}
        pr_tr = {p: propagate(s) for p, s in d_tr.items()}
        pr_bm = {p: propagate(s) for p, s in d_bm.items()}
        rows = [p for p in train_ids if p in d_tr] + [p for p in bench_ids if p in d_bm]
        cols = sorted({t for s in pr_tr.values() for t in s} | {t for s in pr_bm.values() for t in s})
        ts = TermSpace(release, np.asarray(cols, dtype=object))
        direct = d_tr | d_bm
        prop = pr_tr | pr_bm
        meta = {"aspect": a}
        labels[a] = ProteinTermMatrix(
            rows,
            ts,
            sets_to_matrix(rows, direct, cols),
            "labels",
            dict(
                meta,
                kind_of_labels="direct experimental (train: CAFA3 uniprot_sprot_exp.txt; "
                "benchmark: leaf-only ground truth of benchmark20171115)",
            ),
        )
        labels_prop[a] = ProteinTermMatrix(
            rows,
            ts,
            sets_to_matrix(rows, prop, cols),
            "labels",
            dict(
                meta,
                kind_of_labels="direct labels propagated by deepgolab along is_a/part_of within the aspect",
            ),
        )
        in_train = sorted({t for s in pr_tr.values() for t in s})
        tspace[a] = TermSpace(release, np.asarray(in_train, dtype=object))

    # ---- splits ------------------------------------------------------------------------------
    splits: dict[str, Split] = {}
    for a in ASPECTS:
        for ty, cats in lists[a].items():
            ids = [p for p in cats.get("all", []) if p in seqs_bm]
            splits[f"{ty}_{a}"] = Split(
                np.asarray(train_ids + ids, dtype=object),
                np.asarray(["train"] * len(train_ids) + ["test"] * len(ids), dtype=object),
                meta={
                    "method": "time-based (CAFA3 benchmark20171115)",
                    "aspect": a,
                    "benchmark_type": ty,
                    "train": "CAFA3 Swiss-Prot experimental annotations (Sept 2016)",
                    "test": f"official list {ONT[a].lower()}_all_{ {'nk': 'type1', 'lk': 'type2', 'nklk': 'typex'}[ty] }.txt: "
                    + {"nk": "no-knowledge", "lk": "limited-knowledge", "nklk": "NK + LK"}[ty]
                    + " benchmark proteins",
                    "source": "figshare 8135393 supplementary_data/cafa3/benchmark20171115.tar",
                },
            )

    # ---- views -------------------------------------------------------------------------------
    seqs = dict(train_seqs) | seqs_bm
    ids = train_ids + bench_ids
    views: dict[str, object] = {"sequence": seqs, "taxon": {p: taxon[p] for p in bench_ids}}
    view_meta: dict[str, object] = {}
    if blast:
        from deepgolab.tools import blast_bindir as blast_tool

        if blast_bin is None:
            snapshot.fetch(["blast_plus"])
            blast_bin = str(snapshot.path("blast_plus") / "ncbi-blast-2.2.29+" / "bin")
        from deepgolab.tools import workdir

        with workdir("cafa3off") as wd:
            write_fasta(wd / "queries.fa", seqs_bm, bench_ids)
            cache = data_root() / "cache" / "blast"
            h = blast_tool.search(
                wd / "queries.fa", P["train_fasta"], bin_dir=blast_bin, threads=blast_threads, cache_dir=cache
            )
        if blast_self_hits not in ("remove", "keep"):
            raise ValueError("blast_self_hits must be 'remove' or 'keep'")
        if blast_self_hits == "remove":
            # pfp_importblastp.m of the CAFA2 code drops every hit whose subject id equals the query id (`ksh` false):
            # a benchmark protein that is already in the training database must not find itself.  Our queries carry
            # CAFA target ids, so the same protein is recognised by its identical sequence.
            by_seq: dict[str, list[str]] = defaultdict(list)
            for p in train_ids:
                by_seq[train_seqs[p]].append(p)
            twins = pl.DataFrame(
                [(q, t) for q in bench_ids for t in by_seq.get(seqs_bm[q], ())],
                schema=["query", "target"],
                orient="row",
            )
            n0 = h.table.height
            h = HitTable(
                h.table.join(twins, on=["query", "target"], how="anti"),
                dict(
                    h.meta,
                    self_hits="removed: target sequence identical to the query sequence",
                    n_hits_before=n0,
                    n_self_hits_removed=None,
                ),
            )
            h.meta["n_self_hits_removed"] = n0 - h.table.height
            h.meta["n_benchmark_proteins_with_identical_training_sequence"] = int(twins["query"].n_unique())
        views["hits:blast"] = h
        view_meta["hits:blast"] = h.meta
    if deepgoplus_hits:
        from deepgolab.datasets import SNAPSHOT_DIR
        from deepgolab.datasets._convert import read_hits
        from deepgolab.snapshot import Snapshot

        dg = Snapshot.load(SNAPSHOT_DIR / "cafa3_deepgoplus.yaml")
        dg.fetch(["data_cafa"])
        f = dg.path("data_cafa") / "test_diamond.res"
        h = read_hits(
            f,
            {
                "tool": "diamond",
                "role": "test queries vs train_data.fa (train+valid of DeepGOPlus)",
                "as_published_by": "DeepGOPlus (Kulmanov & Hoehndorf 2020)",
            },
        )
        h = HitTable(
            h.table.filter(pl.col("target").is_in(train_ids) & pl.col("query").is_in(bench_ids)), h.meta
        )
        views["hits:diamond"] = h
        view_meta["hits:diamond"] = h.meta

    files = {k: P[k] for k in ("benchmark_tar", "targets_tgz", "train_fasta", "train_txt", "obo")}
    meta = {
        "paper": PAPER,
        "experimental": EXPERIMENTAL,
        "ontology_release": release,
        "ontology_note": "go_cafa3.obo of the CAFA3 assessment tool (data-version releases/2016-05-31); the paper text names no GO release",
        "source": {
            "snapshot": snapshot.name,
            "files": {k: {"path": str(v), "sha256": file_sha256(v)} for k, v in files.items()},
            "resources": {
                n: {
                    "url": r.url,
                    "sha256": r.sha256,
                    "size": r.size,
                    "as_of": str(r.as_of),
                    "release": r.release,
                }
                for n, r in snapshot.resources.items()
            },
        },
        "training_set": {
            "proteins": len(train_ids),
            "annotation_pairs": int(sum(len(s) for s in direct_tr.values())),
            "as_of": "2016-09-23 (Swiss-Prot, experimental annotations); the paper trains its baselines on Swiss-Prot at t0 = 2017-02-13",
        },
        "direct_label_resolution_train": stats_tr,
        "direct_label_resolution_benchmark": stats_bm,
        "benchmark": {
            "t0": "2017-02-13",
            "t1": "2017-11-15",
            "proteins": len(bench_ids),
            "not_in_target_fasta": len(missing),
            "proteins_per_aspect": {a: len(direct_bm[a]) for a in ASPECTS},
            "list_sizes_all": {a: {ty: len(c.get("all", [])) for ty, c in lists[a].items()} for a in ASPECTS},
        },
        "benchmark_lists": lists,
        "benchmark_lists_too_few": lists_too_few,
        "benchmark_ids": "CAFA3 target ids (T<taxon><7 digits>), not UniProt accessions; ground truth lists leaf terms only",
        "taxon": "benchmark proteins only (the target file's taxon); training proteins have none in the published files",
        "views": view_meta,
        "nk_lk": "NK = no experimental annotation in any aspect at t0; LK = none in this aspect but some in another (cafa_bm_build_go.m of github.com/yuxjiang/CAFA2)",
    }
    return Dataset(
        "cafa3_official", ProteinSet(ids, views), labels, tspace, P["obo"], splits, labels_prop, meta
    )
