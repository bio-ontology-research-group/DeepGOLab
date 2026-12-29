"""CAFA3 as published by DeepGOPlus (Kulmanov & Hoehndorf 2020), see docs/datasets.md."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from deepgolab._release import obo_release_id
from deepgolab.datasets._convert import (
    OboInfo,
    frame_columns,
    read_hits,
    resolve_set,
    sets_to_matrix,
    source_meta,
)
from deepgolab.datasets.base import ASPECTS, Dataset
from deepgolab.registry import register
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

LOCKFILE = "cafa3_deepgoplus.yaml"
PAPER = "Kulmanov & Hoehndorf 2020, DeepGOPlus: improved protein function prediction from sequence, Bioinformatics 36(2)"
EXPERIMENTAL = "EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC (CAFA3 convention, DeepGOPlus paper, Materials and Methods)"


def _read_pairs(path: Path, cols: int) -> list[list[str]]:
    return [ln.split() for ln in path.read_text().splitlines() if ln.strip() and len(ln.split()) >= cols]


@register("dataset", "cafa3_deepgoplus")
def build(snapshot, *, published_order: bool = False, **params) -> Dataset:
    """CAFA3 training data (annotations known before Sept 2016) and the CAFA3 benchmark (gained between
    t0 = 2017-02-13 and t1 = 2017-11-15), as converted by DeepGOPlus.

    Labels: `labels` are the direct experimental annotations (training: CAFA3 `uniprot_sprot_exp.txt`;
    test: CAFA3 ground truth `leafonly_*.txt`, which lists only the most specific terms); `labels_propagated`
    are the propagated annotations of DeepGOPlus's pickles (`annotations` column). `term_space` is DeepGOPlus's
    `terms.pkl` (terms with >= 50 training annotations after propagation), split by GO namespace.
    """
    snapshot.fetch()
    D = snapshot.path("data_cafa")
    obo = OboInfo(D / "go.obo")
    release = obo_release_id(D / "go.obo", name="go")

    full = frame_columns(D / "train_data.pkl")
    test = frame_columns(D / "test_data.pkl")
    sub_tr = frame_columns(D / "train_data_train.pkl")
    sub_va = frame_columns(D / "train_data_valid.pkl")
    terms_all = frame_columns(D / "terms.pkl")["terms"]

    ids = full["proteins"] + test["proteins"]
    seqs = dict(zip(full["proteins"], full["sequences"])) | dict(zip(test["proteins"], test["sequences"]))
    prop: dict[str, set[str]] = {p: set(a) for p, a in zip(ids, full["annotations"] + test["annotations"])}

    # direct annotations, resolved against the go.obo shipped with the data (alt ids -> primary; obsolete or
    # unknown ids dropped and counted)
    dropped = {"unknown": 0, "obsolete": 0, "alt_resolved": 0}
    dropped_prop = {"unknown": 0, "obsolete": 0, "alt_resolved": 0}
    prop = {p: resolve_set(obo, s, None, dropped_prop) for p, s in prop.items()}
    raw: dict[str, set[str]] = defaultdict(set)
    for p, t, _ns in _read_pairs(D / "CAFA3_training_data" / "uniprot_sprot_exp.txt", 3):
        if p in prop:
            raw[p].add(t)
    for a in ASPECTS:
        for p, t in _read_pairs(D / "benchmark20171115" / "groundtruth" / f"leafonly_{a.upper()}O.txt", 2):
            if p in prop:
                raw[p].add(t)
    direct = {p: resolve_set(obo, s, None, dropped) for p, s in raw.items()}

    labels, labels_prop, tspace = {}, {}, {}
    for a in ASPECTS:
        aspect_terms = sorted({t for s in prop.values() for t in s if obo.aspect.get(t) == a}
                              | {t for s in direct.values() for t in s if obo.aspect.get(t) == a})
        rows = [p for p in ids if any(obo.aspect.get(t) == a for t in prop[p])]
        ts = TermSpace(release, np.asarray(aspect_terms, dtype=object))
        meta = {"aspect": a, "kind_of_labels": ""}
        labels[a] = ProteinTermMatrix(rows, ts, sets_to_matrix(rows, direct, aspect_terms), "labels",
                                      dict(meta, kind_of_labels="direct experimental (train: sprot_exp; test: CAFA3 leaf-only ground truth)"))
        labels_prop[a] = ProteinTermMatrix(rows, ts, sets_to_matrix(rows, prop, aspect_terms), "labels",
                                           dict(meta, kind_of_labels="propagated as published by DeepGOPlus"))
        tspace[a] = TermSpace(release, np.asarray([t for t in terms_all if obo.aspect.get(t) == a], dtype=object))

    fold_of = {p: "train" for p in sub_tr["proteins"]} | {p: "valid" for p in sub_va["proteins"]} | {p: "test" for p in test["proteins"]}
    # The 2019 generator iterated the same shuffled rows in every epoch.
    # Preserve the actual order in the shipped partitions, without changing membership.
    ordered = sub_tr["proteins"] + sub_va["proteins"] + test["proteins"] if published_order else ids
    if len(ordered) != len(ids) or set(ordered) != set(ids):
        raise ValueError("CAFA3 partition files disagree with the full protein list")
    split = Split(
        np.asarray(ordered, dtype=object), np.asarray([fold_of[p] for p in ordered], dtype=object),
        meta={"method": "time-based (CAFA3)", "train": "experimental annotations known before September 2016",
              "test": "CAFA3 benchmark: no-knowledge proteins that gained experimental annotation between t0=2017-02-13 and t1=2017-11-15",
              "valid": "train_data_valid.pkl of DeepGOPlus (random 10 % of the training proteins)",
              "source": "DeepGOPlus data-cafa.tar.gz"})

    # DIAMOND hits (bitscore only): test queries against train_data (train+valid), valid queries against train
    import polars as pl

    from deepgolab.hits import HitTable

    h_test = read_hits(D / "test_diamond.res", {"tool": "diamond", "role": "test queries vs train_data.fa (train+valid)", "as_published_by": "DeepGOPlus"})
    h_val = read_hits(D / "valid_diamond.res", {"tool": "diamond", "role": "valid queries vs train_data_train.fa", "as_published_by": "DeepGOPlus"})
    hits = HitTable(pl.concat([h_test.table, h_val.table]), {
        "tool": "diamond", "version": "not stated in the data (DeepGOPlus paper: Diamond, Buchfink et al. 2015)",
        "parts": [h_test.meta, h_val.meta], "note": "targets are training proteins; test hits include the validation proteins"})

    used = [D / n for n in ("go.obo", "train_data.pkl", "test_data.pkl", "train_data_train.pkl", "train_data_valid.pkl", "terms.pkl",
                            "test_diamond.res", "valid_diamond.res", "CAFA3_training_data/uniprot_sprot_exp.txt")]
    used += [D / "benchmark20171115" / "groundtruth" / f"leafonly_{a.upper()}O.txt" for a in ASPECTS]
    meta = {
        "paper": PAPER, "experimental": EXPERIMENTAL, "ontology_release": release,
        "ontology_note": "the paper states GO of 1 June 2016; the go.obo in the tarball has data-version 2016-01-16 (see release id)",
        "source": source_meta(snapshot, "data_cafa", used),
        "direct_label_resolution": dropped, "propagated_label_resolution": dropped_prop,
        "taxon": "not available in the published files, no 'taxon' view",
        "test_ids": "CAFA3 target ids (T1009...), not UniProt accessions",
        "diamond": "published files hold query, target, bitscore only; HitTable.pident is null",
    }
    return Dataset("cafa3_deepgoplus", ProteinSet(ids, {"sequence": seqs, "hits:diamond": hits}), labels, tspace,
                   D / "go.obo", {"time_cafa3": split}, labels_prop, meta)
