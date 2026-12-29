"""ProteInfer EC hierarchy audit, parent propagation and pair.fmax_micro controls.

Reads committed files from a local google-research/proteinfer checkout without
TensorFlow 1.15, network access or training. Controls on committed fixtures are
kept strictly separate from paper targets on the external Swiss-Prot split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import struct
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import yaml
from deepgolab.registry import build
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace

HERE = Path(__file__).resolve().parent
PROTOCOLS = HERE.parent / "recipes/benchmarks/scores.yaml"
QUEUE = yaml.safe_load((HERE / "next.yaml").read_text())

_EC_TOKEN_RE = re.compile(r"\d+|n\d+")
_NON_LEAF_LINE_RE = re.compile(r"^\d\.")
_RELEASE_RE = re.compile(r"Release(?:\s+of)?:\s*([0-9A-Za-z-]+)|Release of ([0-9A-Za-z-]+)")
_PRICE_EC_RE = re.compile(r"\bEC[: ]\s*(\d+\.[\d\-n]+\.[\d\-n]+\.[\d\-n]+)")


def pinned(root: Path, path: str) -> bytes:
    """Read committed bytes at the pinned ProteInfer revision."""
    commit = QUEUE["proteinfer"]["commit"]
    return subprocess.check_output(
        ["git", "-C", str(root), "show", f"{commit}:{path}"],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )


def ec_parents(label: str) -> set[str]:
    """Return transitive EC ancestors including self and excluding -.-.-.-."""
    raw = label.removeprefix("EC:")
    parts = raw.split(".")
    if len(parts) != 4 or not parts[0].isdigit():
        raise ValueError(f"Invalid EC label: {label!r}")
    depth = next((i for i, p in enumerate(parts) if p == "-"), 4)
    if depth < 1 or any(p != "-" for p in parts[depth:]):
        raise ValueError(f"Invalid EC hyphenation: {label!r}")
    if not all(_EC_TOKEN_RE.fullmatch(p) for p in parts[:depth]):
        raise ValueError(f"Invalid EC token in {label!r}")
    return {"EC:" + ".".join(parts[:k] + ["-"] * (4 - k)) for k in range(1, depth + 1)}


def _parse_enzyme_dat(contents: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    leaves: list[tuple[str, str]] = []
    dr_pairs: list[tuple[str, str]] = []
    for block in contents.split("\nID")[1:]:
        lines = block.split("\n")
        term = lines[0].strip()
        desc = "".join(line[2:].lstrip() for line in lines if line.startswith("DE"))
        leaves.append((term, desc))
        ec_term = "EC:" + term
        for line in lines:
            if line.startswith("DR   "):
                for entry in line[5:].split(";"):
                    token = entry.strip()
                    if token:
                        dr_pairs.append((token.split(",")[0].strip(), ec_term))
    return leaves, dr_pairs


def _parse_enzclass(contents: str) -> list[str]:
    out = []
    for line in contents.split("\n"):
        if _NON_LEAF_LINE_RE.match(line):
            out.append("".join(line.strip()[:9]).replace(" ", ""))
    return out


def parse_ec_parenthood(enzyme_dat: str, enzclass_txt: str) -> dict[str, set[str]]:
    """Replicate parenthood_lib.parse_full_ec_file_to_transitive_parenthood."""
    leaves, _ = _parse_enzyme_dat(enzyme_dat)
    non_leaves = _parse_enzclass(enzclass_txt)
    parenthood: dict[str, set[str]] = {}
    for label in [t for t, _ in leaves] + non_leaves:
        for ancestor in ec_parents(label):
            if ancestor not in parenthood:
                parenthood[ancestor] = ec_parents(ancestor)
    return parenthood


def propagate_ec(
    matrix: ProteinTermMatrix,
    parenthood: Mapping[str, Iterable[str]],
    eval_terms: TermSpace | None = None,
) -> ProteinTermMatrix:
    """Propagate EC confidences (max over descendants) or binary labels to ancestors."""
    out_terms = matrix.terms if eval_terms is None else eval_terms
    if eval_terms is not None:
        matrix.terms.check_same_release(out_terms)
    out_idx = out_terms.index()
    anc: list[list[int]] = []
    for term in matrix.terms.terms.tolist():
        if term not in parenthood:
            raise KeyError(f"Term {term!r} missing from parenthood map")
        anc.append(sorted({out_idx[p] for p in parenthood[term] if p in out_idx}))

    shape = (len(matrix.proteins), len(out_terms))
    coo = matrix.matrix.tocoo()
    if not np.isfinite(coo.data).all() or np.any(coo.data < 0):
        raise ValueError("Expected finite, nonnegative matrix entries")
    if matrix.kind == "labels" and np.any(coo.data != 1):
        raise ValueError("Expected binary label matrix")
    width = max((len(a) for a in anc), default=0)
    if not coo.nnz or not width:
        empty = sp.csr_matrix(shape, dtype=np.float32)
        return ProteinTermMatrix(matrix.proteins, out_terms, empty, kind=matrix.kind)

    table = np.full((len(anc), width), -1, dtype=np.int32)
    for i, row in enumerate(anc):
        table[i, : len(row)] = row
    mapped = table[coo.col]
    mask = mapped >= 0
    rr = np.broadcast_to(coo.row[:, None], mapped.shape)[mask]
    cc = mapped[mask]
    if not len(rr):
        empty = sp.csr_matrix(shape, dtype=np.float32)
        return ProteinTermMatrix(matrix.proteins, out_terms, empty, kind=matrix.kind)

    if matrix.kind == "labels":
        csr = sp.csr_matrix((np.ones(len(rr), dtype=np.float32), (rr, cc)), shape=shape)
        csr.sum_duplicates()
        csr.data.fill(1.0)
    else:
        dd = np.broadcast_to(coo.data[:, None], mapped.shape)[mask]
        keys = rr.astype(np.int64) * shape[1] + cc
        order = np.lexsort((-dd, keys))
        keys, rr, cc, dd = keys[order], rr[order], cc[order], dd[order]
        keep = np.ones(len(keys), dtype=bool)
        keep[1:] = keys[1:] != keys[:-1]
        csr = sp.csr_matrix((dd[keep], (rr[keep], cc[keep])), shape=shape)
    return ProteinTermMatrix(matrix.proteins, out_terms, csr, kind=matrix.kind)


def score_ec(
    pred: ProteinTermMatrix,
    truth: ProteinTermMatrix,
    parenthood: Mapping[str, Iterable[str]] | None = None,
    *,
    propagate_pred: bool = True,
    propagate_truth: bool = False,
    eval_terms: TermSpace | None = None,
) -> dict[str, dict[str, float]]:
    """Propagate EC hierarchy as requested and score with pair.fmax_micro."""
    if (propagate_pred or propagate_truth) and parenthood is None:
        raise ValueError("parenthood is required when propagating predictions or truth")
    if propagate_pred:
        pred = propagate_ec(pred, parenthood, eval_terms=eval_terms)
    elif eval_terms is not None:
        pred = pred.select_terms(eval_terms)
    if propagate_truth:
        truth = propagate_ec(truth, parenthood, eval_terms=eval_terms)
    elif eval_terms is not None:
        truth = truth.select_terms(eval_terms)
    return ScoreRecipe.load(PROTOCOLS, "proteinfer").score(pred, truth)


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    value, shift = 0, 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7


def _pb_fields(buf: bytes) -> list[tuple[int, bytes]]:
    pos, out = 0, []
    while pos < len(buf):
        tag, pos = _varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire != 2:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        length, pos = _varint(buf, pos)
        out.append((field, buf[pos : pos + length]))
        pos += length
    return out


def parse_tfrecord_examples(raw: bytes) -> list[dict[str, Any]]:
    """Decode committed protein_dataset.py TFRecord shards without TensorFlow."""
    pos, records = 0, []
    while pos < len(raw):
        if pos + 12 > len(raw):
            raise ValueError("Truncated TFRecord header")
        length = struct.unpack("<Q", raw[pos : pos + 8])[0]
        pos += 12
        if pos + length + 4 > len(raw):
            raise ValueError("Truncated TFRecord payload")
        payload = raw[pos : pos + length]
        pos += length + 4
        features: dict[str, list[str]] = {}
        for _, feat_map in _pb_fields(payload):
            for _, entry in _pb_fields(feat_map):
                key: str | None = None
                vals: list[str] = []
                for ef, ev in _pb_fields(entry):
                    if ef == 1:
                        key = ev.decode("utf-8")
                    elif ef == 2:
                        for vf, vv in _pb_fields(ev):
                            if vf == 1:
                                vals.extend(bv.decode("utf-8") for _, bv in _pb_fields(vv))
                if key is not None:
                    features[key] = vals
        records.append(
            {
                "id": features["id"][0],
                "sequence_length": len(features["sequence"][0]),
                "labels": features.get("label", []),
            }
        )
    return records


def _extract_release(text: str) -> str:
    match = _RELEASE_RE.search(text[:1024])
    if not match:
        raise ValueError("Missing ENZYME release header")
    return match.group(1) or match.group(2)


def _paper_reference() -> dict[str, Any]:
    spec = QUEUE["proteinfer"]
    return {
        "comparable_to_controls": False,
        "method": spec["method"],
        "repo": spec["repo"],
        "commit": spec["commit"],
        "source": spec["source"],
        "split": spec["split"],
        "reported_split_counts": {"train": 438522, "dev": 55453, "test": 54289},
        "targets": spec["targets"],
        "colab_random_ec_fmax": {
            "single_cnn": 0.976851,
            "ensemble_35_cnn": 0.980681,
            "blast": 0.984229,
            "blast_plus_ensemble": 0.986397,
        },
        "missing_from_git_checkout": [
            "SWISSPROT_RANDOM_EC/train.fasta",
            "SWISSPROT_RANDOM_EC/eval_test.fasta",
            "colab_support/parenthood.json.gz",
            "models/zipped_models/noxpnd_cnn_swissprot_ec_random_swiss-cnn_for_swissprot_ec_random-13685140.tar.gz",
            "swissprot_inference_results/ec_random_test/-00000-of-00064.predictions.gz..00063",
        ],
    }


def check(root: Path) -> dict[str, Any]:
    """Audit committed ProteInfer EC metadata and run offline pair.fmax_micro controls."""
    paths = {
        "enzyme_dat": "testdata/enzyme.dat",
        "enzclass_txt": "testdata/enzclass.txt",
        "price_s12_csv": "misc/price_et_al_table_s12.csv",
        "test_tfrecord": "testdata/test-00000-of-00001.tfrecord",
    }
    blobs = {k: pinned(root, rel) for k, rel in paths.items()}
    digests = {rel: hashlib.sha256(blobs[k]).hexdigest() for k, rel in paths.items()}

    dat_text = blobs["enzyme_dat"].decode("utf-8")
    cls_text = blobs["enzclass_txt"].decode("utf-8")
    rel_dat, rel_cls = _extract_release(dat_text), _extract_release(cls_text)
    if rel_dat != rel_cls:
        raise ValueError(f"Mismatched ENZYME releases: {rel_dat} vs {rel_cls}")

    leaves, dr_pairs = _parse_enzyme_dat(dat_text)
    non_leaves = _parse_enzclass(cls_text)
    parenthood = parse_ec_parenthood(dat_text, cls_text)
    vocab = sorted(parenthood)
    space = TermSpace(f"enzyme-{rel_dat}", vocab)
    term_idx = space.index()

    deleted = sum(desc.startswith("Deleted entry") for _, desc in leaves)
    transferred = sum(desc.startswith("Transferred entry") for _, desc in leaves)
    provisional_n = sum("n" in term for term in vocab)
    levels = Counter(4 - term.count("-") for term in vocab)
    leaf_ancestors = {p for t, _ in leaves for p in ec_parents(t)} - {"EC:" + t for t, _ in leaves}
    childless_non_leaves = sorted({"EC:" + t for t in non_leaves} - leaf_ancestors)
    leaves_with_dr = len({ec for _, ec in dr_pairs})

    # Audit committed TFRecord shards (train, dev, test) to confirm stub contents.
    tfrecords = {
        fold: parse_tfrecord_examples(pinned(root, f"testdata/{fold}-00000-of-00001.tfrecord"))
        for fold in ("train", "dev", "test")
    }
    if not (tfrecords["train"] == tfrecords["dev"] == tfrecords["test"]):
        raise ValueError("Expected identical unit-test TFRecord stubs across folds")
    tf_ids = [r["id"] for r in tfrecords["test"]]
    tf_ec_count = sum(lbl.startswith("EC:") for r in tfrecords["test"] for lbl in r["labels"])

    # Build Price et al. Table S12 matrices over the full 8,163-term EC hierarchy.
    price_rows = list(csv.DictReader(blobs["price_s12_csv"].decode("utf-8").splitlines()))
    pids = [f"{r['orgId']}:{r['locusId']}" for r in price_rows]
    if len(set(pids)) != len(pids):
        raise ValueError("Duplicate Price locus identifiers")
    dup_seqs = len(price_rows) - len({r["protein_sequence"] for r in price_rows})
    price_uniprot = {r["uniprotId"].split("|")[1] for r in price_rows if "|" in r["uniprotId"]}

    def price_matrix(column: str, kind: str) -> tuple[ProteinTermMatrix, list[list[str]]]:
        extracted: list[list[str]] = []
        triples: list[tuple[str, str, float]] = []
        for pid, row in zip(pids, price_rows, strict=True):
            ecs = ["EC:" + e for e in _PRICE_EC_RE.findall(row[column])]
            extracted.append(ecs)
            for ec in set(ecs):
                triples.append((pid, ec, 1.0))
        return ProteinTermMatrix.from_triples(pids, space, triples, kind=kind), extracted

    truth_raw, truth_lists = price_matrix("new_annotation", "labels")
    seed_raw, _ = price_matrix("SEED_description", "scores")
    orig_raw, _ = price_matrix("original_description", "scores")
    ec_pids = [pid for pid, ecs in zip(pids, truth_lists, strict=True) if ecs]

    # Build Swiss-Prot enzyme.dat DR matrix, then exclude accessions present in Price S12.
    sp_all_ids = sorted({acc for acc, _ in dr_pairs})
    overlap = sorted(price_uniprot.intersection(sp_all_ids))
    excluded = set(overlap)
    sp_ids = [acc for acc in sp_all_ids if acc not in excluded]
    all_idx = {acc: i for i, acc in enumerate(sp_all_ids)}
    sp_all_leaf = ProteinTermMatrix(
        sp_all_ids,
        space,
        sp.csr_matrix(
            (
                np.ones(len(dr_pairs), dtype=np.float32),
                ([all_idx[a] for a, _ in dr_pairs], [term_idx[e] for _, e in dr_pairs]),
            ),
            shape=(len(sp_all_ids), len(space)),
        ),
        kind="labels",
    )
    sp_all_expanded = propagate_ec(sp_all_leaf, parenthood)
    sp_all_expanded_nnz = int(sp_all_expanded.matrix.nnz)
    sp_expanded = sp_all_expanded.select_proteins(sp_ids)

    naive = build("predictor", {"name": "naive"})
    naive.fit(ProteinSet(sp_expanded.proteins), sp_expanded)
    naive_one = naive.predict(ProteinSet(pids[:1]))
    max_prop_diff = float(
        np.abs((propagate_ec(naive_one, parenthood).matrix - naive_one.matrix).data).max(initial=0.0)
    )
    naive_all = naive.predict(ProteinSet(pids))
    truth_exp = propagate_ec(truth_raw, parenthood)
    truth_ec_exp = truth_exp.select_proteins(ec_pids)

    truth_ec_raw = truth_raw.select_proteins(ec_pids)
    seed_ec_raw = seed_raw.select_proteins(ec_pids)
    orig_ec_raw = orig_raw.select_proteins(ec_pids)
    naive_ec = naive_all.select_proteins(ec_pids)

    return {
        "protocol": {"recipe": "proteinfer", "metrics": ["pair.fmax_micro"]},
        "committed_sha256": digests,
        "ec_hierarchy": {
            "release": rel_dat,
            "total_terms": len(vocab),
            "terms_by_level": {str(k): levels[k] for k in sorted(levels)},
            "enzyme_dat_leaves": {
                "total": len(leaves),
                "active": len(leaves) - deleted - transferred,
                "transferred": transferred,
                "deleted": deleted,
                "provisional_n": provisional_n,
            },
            "enzclass_non_leaves": len(non_leaves),
            "childless_non_leaves": childless_non_leaves,
            "swissprot_dr": {
                "leaves_with_dr": leaves_with_dr,
                "proteins": len(sp_all_ids),
                "leaf_pairs": len(dr_pairs),
                "expanded_pairs": sp_all_expanded_nnz,
            },
        },
        "testdata_tfrecords": {
            "folds_identical": True,
            "proteins": tf_ids,
            "ec_labels": tf_ec_count,
        },
        "controls": {
            "fixture": "misc/price_et_al_table_s12.csv",
            "comparable_to_paper_targets": False,
            "term_space": space.ontology,
            "n_terms": len(space),
            "n_proteins": len(pids),
            "n_ec_proteins": len(ec_pids),
            "n_multi_ec_proteins": sum(len(set(ecs)) > 1 for ecs in truth_lists),
            "n_partial_ec_annotations": sum("-" in ec for ecs in truth_lists for ec in ecs),
            "duplicate_sequences": dup_seqs,
            "excluded_swissprot_overlap": overlap,
            "n_swissprot_train_disjoint": len(sp_ids),
            "all_rows": {
                "seed_calls": {
                    "leaf_only": score_ec(
                        seed_raw, truth_raw, parenthood, propagate_pred=False, propagate_truth=False
                    )["pair.fmax_micro"]["all"],
                    "unpropagated_pred_vs_expanded_truth": score_ec(
                        seed_raw, truth_raw, parenthood, propagate_pred=False, propagate_truth=True
                    )["pair.fmax_micro"]["all"],
                    "propagated": score_ec(
                        seed_raw, truth_raw, parenthood, propagate_pred=True, propagate_truth=True
                    )["pair.fmax_micro"]["all"],
                },
                "original_calls": {
                    "propagated": score_ec(
                        orig_raw, truth_raw, parenthood, propagate_pred=True, propagate_truth=True
                    )["pair.fmax_micro"]["all"],
                },
                "swissprot_dr_naive": {
                    "max_propagation_diff": max_prop_diff,
                    "propagated": score_ec(
                        naive_all, truth_exp, propagate_pred=False, propagate_truth=False
                    )["pair.fmax_micro"]["all"],
                },
            },
            "ec_rows_only": {
                "seed_calls_propagated": score_ec(
                    seed_ec_raw, truth_ec_raw, parenthood, propagate_pred=True, propagate_truth=True
                )["pair.fmax_micro"]["all"],
                "original_calls_propagated": score_ec(
                    orig_ec_raw, truth_ec_raw, parenthood, propagate_pred=True, propagate_truth=True
                )["pair.fmax_micro"]["all"],
                "swissprot_dr_naive_propagated": score_ec(
                    naive_ec, truth_ec_exp, propagate_pred=False, propagate_truth=False
                )["pair.fmax_micro"]["all"],
            },
        },
        "paper_reference": _paper_reference(),
    }


def main(argv: list[str] | None = None) -> int:
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path, help="Local google-research/proteinfer Git checkout")
    ap.add_argument("--predictions", type=Path, help="Optional ProteinTermMatrix .npz to propagate and score")
    ap.add_argument("--truth", type=Path, help="Optional ground-truth ProteinTermMatrix .npz")
    ap.add_argument(
        "--propagate-truth", action="store_true", help="Expand ground-truth EC parents before scoring"
    )
    ap.add_argument(
        "--no-propagate-pred", action="store_true", help="Skip EC parent propagation on predictions"
    )
    args = ap.parse_args(argv)

    if bool(args.predictions) != bool(args.truth):
        ap.error("Supply both --predictions and --truth or neither")

    if args.predictions:
        dat = pinned(args.repo, "testdata/enzyme.dat").decode("utf-8")
        cls = pinned(args.repo, "testdata/enzclass.txt").decode("utf-8")
        parenthood = parse_ec_parenthood(dat, cls)
        pred = ProteinTermMatrix.load(args.predictions)
        truth = ProteinTermMatrix.load(args.truth)
        observed = score_ec(
            pred,
            truth,
            parenthood,
            propagate_pred=not args.no_propagate_pred,
            propagate_truth=args.propagate_truth,
        )
        payload = {
            "evaluation": {
                "n_proteins": len(truth.proteins),
                "n_terms": len(truth.terms),
                "propagate_pred": not args.no_propagate_pred,
                "propagate_truth": args.propagate_truth,
                "scores": observed,
            },
            "paper_reference": _paper_reference(),
        }
    else:
        payload = check(args.repo)

    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
