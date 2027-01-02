"""Wei2GO weighted sequence and domain similarity predictor (Reijnders 2022).

Implements Wei2GO from precomputed DIAMOND/BLAST sequence-alignment tables and HMMScan Pfam
domain tables through GOA evidence-weighted ``-log10(E)`` aggregation, DAG cumulative weight
propagation, Internal Confidence (InC), Lin semantic similarity Group Scores (GS), Information
Content (IC), and Total Score (TS) prediction.

Primary references:
- Reijnders MJMF (2022) PeerJ 10:e12931, DOI: 10.7717/peerj.12931 (PMC8855713)
- Reference repository: https://gitlab.com/mreijnders/Wei2GO
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from deepgolab.blast2go import (
    _KNOWN_GO_RELATIONS,
    ASPECT_NAMESPACES,
    AspectDAG,
    _find_file,
    _load_signature_mapping,
    _maybe_evaluate,
    _open_text,
    _strip_uniprot_pipe,
    _validate_relative_file_arg,
    build_aspect_dag,
    load_alignment_hits,
    load_ontology,
    load_queries,
    load_reference_annotations,
)
from deepgolab.ontology import Ontology
from deepgolab.types import ProteinTermMatrix, TermSpace

__all__ = [
    "DEFAULT_PARAMS",
    "Wei2GOResult",
    "Wei2GOTermScore",
    "annotate_wei2go",
    "compute_information_content",
    "lin_similarity_matrix",
    "read_hmmscan_hits",
    "run",
    "validate_params",
]

DEFAULT_PARAMS: dict[str, Any] = {
    "max_evalue": 1.0,
    "min_evalue": 2.225074e-308,
    "sim_threshold": 0.7,
    "min_total_score": 500.0,
    "exclude_self": False,
    "use_diamond": True,
    "use_hmmscan": True,
    "pfam_non_iea_multiplier": False,
    "iea_ratio_p": None,
    "propagate_predictions": True,
    "ic_count_mode": "proteins",
    "implementation": "paper",
    "relations": ["is_a", "part_of"],
}

_WEI2GO_OPTIONAL_FILE_KEYS: frozenset[str] = frozenset(
    {
        "ontology_file",
        "annotations_file",
        "go_counts_file",
        "hits_file",
        "pfam2go_file",
        "hmmscan_file",
        "queries_file",
        "truth_file",
        "gaf_db",
    }
)


@dataclass
class Wei2GOTermScore:
    """Wei2GO score components (Eqs. 1-7 of Reijnders 2022) for one (protein, term) pair."""

    term: str
    direct_weight: float
    cumulative_weight: float
    internal_confidence: float
    group_score: float
    information_content: float
    total_score: float


@dataclass
class Wei2GOResult:
    """Complete per-aspect Wei2GO prediction result."""

    queries: list[str]
    term_space: TermSpace
    ic_by_term: dict[str, float]
    term_scores: dict[str, dict[str, Wei2GOTermScore]]
    score_matrix: ProteinTermMatrix
    propagated_score_matrix: ProteinTermMatrix
    iea_count: int
    non_iea_count: int
    ratio_p: float | None
    non_iea_multiplier: float
    max_total_score: float
    counts: dict[str, int]
    limitations: list[str]


def _resolve_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    allowed = set(DEFAULT_PARAMS) | _WEI2GO_OPTIONAL_FILE_KEYS
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {unknown}")

    cfg = dict(DEFAULT_PARAMS)
    cfg["relations"] = list(DEFAULT_PARAMS["relations"])
    cfg.update(raw)

    for bool_key in (
        "exclude_self",
        "use_diamond",
        "use_hmmscan",
        "pfam_non_iea_multiplier",
        "propagate_predictions",
    ):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean, got {cfg[bool_key]!r}")

    if not cfg["use_diamond"] and not cfg["use_hmmscan"]:
        raise ValueError("At least one of use_diamond or use_hmmscan must be True")
    if (
        not cfg["use_hmmscan"]
        and "pfam_non_iea_multiplier" in raw
        and cfg["pfam_non_iea_multiplier"]
    ):
        raise ValueError("pfam_non_iea_multiplier=True has no effect when use_hmmscan=False")

    for fkey in ("max_evalue", "min_evalue", "sim_threshold", "min_total_score"):
        v = cfg[fkey]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)):
            raise ValueError(f"{fkey} must be a finite number, got {v!r}")
        cfg[fkey] = float(v)

    if cfg["max_evalue"] <= 0.0:
        raise ValueError("max_evalue must be > 0")
    if cfg["min_evalue"] <= 0.0:
        raise ValueError("min_evalue must be > 0")
    if cfg["min_evalue"] > cfg["max_evalue"]:
        raise ValueError("min_evalue must be <= max_evalue")
    if not (0.0 <= cfg["sim_threshold"] <= 1.0):
        raise ValueError("sim_threshold must be in [0, 1]")
    if cfg["min_total_score"] < 0.0:
        raise ValueError("min_total_score must be >= 0")

    if cfg["iea_ratio_p"] is not None:
        rp = cfg["iea_ratio_p"]
        if isinstance(rp, bool) or not isinstance(rp, (int, float)) or not np.isfinite(float(rp)) or float(rp) <= 0.0:
            raise ValueError("iea_ratio_p must be a positive finite float or None")
        cfg["iea_ratio_p"] = float(rp)

    if cfg["ic_count_mode"] not in ("proteins", "annotations"):
        raise ValueError("ic_count_mode must be 'proteins' or 'annotations'")
    if cfg["implementation"] not in ("paper", "reference_script"):
        raise ValueError("implementation must be 'paper' or 'reference_script'")

    rels = cfg["relations"]
    if isinstance(rels, (str, bytes)) or not isinstance(rels, Sequence) or not rels:
        raise ValueError("relations must be a non-empty list of GO relation names")
    clean_rels: list[str] = []
    for r in rels:
        if not isinstance(r, str) or r not in _KNOWN_GO_RELATIONS:
            raise ValueError(f"Invalid GO relation {r!r}; expected one of {sorted(_KNOWN_GO_RELATIONS)}")
        if r not in clean_rels:
            clean_rels.append(r)
    cfg["relations"] = clean_rels

    for file_key in _WEI2GO_OPTIONAL_FILE_KEYS:
        if file_key in cfg:
            _validate_relative_file_arg(file_key, cfg.get(file_key))
    return cfg


validate_params = _resolve_params


def _load_wei2go_split_goa(
    root: Path,
    ontology: Ontology,
) -> tuple[list[tuple[str, str, str]], dict[str, int]] | None:
    """Load native Wei2GO ``goaUniprot_IEA.tab`` + ``goaUniprot_noIEA.tab`` if present."""
    iea_path = _find_file(root, None, ("goaUniprot_IEA.tab", "data/goaUniprot_IEA.tab"))
    noiea_path = _find_file(root, None, ("goaUniprot_noIEA.tab", "data/goaUniprot_noIEA.tab"))
    if iea_path is None or noiea_path is None:
        return None
    records: list[tuple[str, str, str]] = []
    rows_in = 0
    unres = 0
    for path, ev in ((iea_path, "IEA"), (noiea_path, "EXP")):
        with _open_text(path) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("Protein") or s.startswith("#"):
                    continue
                parts = s.split("\t")
                if len(parts) < 2:
                    continue
                rows_in += 1
                t = ontology.resolve(parts[1].strip())
                if t is None:
                    unres += 1
                    continue
                records.append((_strip_uniprot_pipe(parts[0]), t, ev))
    stats = {
        "reference_rows_in": rows_in,
        "reference_rows_negative_dropped": 0,
        "reference_rows_unresolved_dropped": unres,
        "reference_rows_resolved": len(records),
        "reference_proteins": len({p for p, _, _ in records}),
    }
    return records, stats


def _load_optional_go_counts(
    root: Path,
    ontology: Ontology,
    config: Mapping[str, Any],
) -> dict[str, int] | None:
    path = _find_file(root, config.get("go_counts_file"), ("goCounts.tab", "data/goCounts.tab"))
    if path is None:
        return None
    counts: dict[str, int] = defaultdict(int)
    with _open_text(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2 or parts[0].lower() in ("term", "go_term", "go"):
                continue
            t = ontology.resolve(parts[0].strip())
            if t is not None:
                counts[t] += int(float(parts[1].strip()))
    return dict(counts)


def read_hmmscan_hits(
    path: Path,
    pfam_keys: set[str] | None = None,
) -> pl.DataFrame:
    """Parse HMMER3 ``hmmscan --tblout`` or 3-column ``query<TAB>pfam<TAB>evalue`` domain hits.

    In standard ``Pfam-A.hmm`` ``--tblout`` files, column 1 is the profile name (e.g. ``7tm_1``),
    column 2 is the versioned accession (e.g. ``PF00001.21``), column 3 is the query protein ID,
    and column 5 is the full-sequence E-value. Wei2GO's preprocessed tables may also place the
    Pfam accession in column 1; both layouts are resolved here.
    """
    rows: list[tuple[str, str, float]] = []
    with _open_text(path) as f:
        for raw_line in f:
            s = raw_line.strip()
            if not s or s.startswith("#") or s.startswith("!"):
                continue
            if "\t" in raw_line and len(raw_line.split("\t")) in (3, 4):
                parts = [c.strip() for c in raw_line.split("\t")]
                if parts[0].lower() in ("query", "protein", "qseqid"):
                    continue
                q = _strip_uniprot_pipe(parts[0])
                sig = parts[1].split(":")[-1].split(".")[0]
                ev = float(parts[2])
                rows.append((q, sig, ev))
                continue

            fields = s.split()
            if len(fields) < 5:
                continue
            if fields[0].lower() in ("target", "query", "protein") and fields[1].lower() in (
                "accession",
                "pfam",
                "signature",
            ):
                continue
            if len(fields) == 3:
                q = _strip_uniprot_pipe(fields[0])
                sig = fields[1].split(":")[-1].split(".")[0]
                rows.append((q, sig, float(fields[2])))
                continue

            cand_acc = fields[1].split(".")[0]
            cand_name = fields[0].split(".")[0]
            if pfam_keys is not None:
                if cand_acc in pfam_keys:
                    sig = cand_acc
                elif cand_name in pfam_keys:
                    sig = cand_name
                else:
                    sig = cand_acc if cand_acc.startswith("PF") else cand_name
            else:
                sig = cand_acc if cand_acc.startswith("PF") else cand_name
            q = _strip_uniprot_pipe(fields[2])
            ev = float(fields[4])
            rows.append((q, sig, ev))

    if not rows:
        return pl.DataFrame(schema={"query": pl.Utf8, "pfam": pl.Utf8, "evalue": pl.Float64})
    return pl.DataFrame(rows, schema=["query", "pfam", "evalue"], orient="row")


def compute_information_content(
    dag: AspectDAG,
    reference_annotations: Sequence[tuple[str, str, str]],
    *,
    count_mode: str = "proteins",
    precomputed_direct_counts: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Compute Reijnders (2022) Eq. (6) ``IC(i) = -log10(P(i))`` over ``dag``."""
    if precomputed_direct_counts is not None:
        cum_counts: dict[str, float] = {}
        for t in dag.terms:
            cum_counts[t] = float(
                sum(precomputed_direct_counts.get(c, 0) for c in dag.descendants[t])
            )
        root_total = (
            cum_counts[dag.root]
            if dag.root is not None and dag.root in cum_counts
            else float(sum(precomputed_direct_counts.get(t, 0) for t in dag.terms))
        )
    elif count_mode == "proteins":
        prots_by_term: dict[str, set[str]] = defaultdict(set)
        all_aspect_prots: set[str] = set()
        for prot, term, _ev in reference_annotations:
            if term in dag.term_set:
                all_aspect_prots.add(prot)
                for anc in dag.ancestors[term]:
                    prots_by_term[anc].add(prot)
        cum_counts = {t: float(len(prots_by_term.get(t, ()))) for t in dag.terms}
        root_total = (
            cum_counts[dag.root]
            if dag.root is not None and dag.root in cum_counts and cum_counts[dag.root] > 0
            else float(len(all_aspect_prots))
        )
    else:
        direct_counts: dict[str, int] = defaultdict(int)
        for _prot, term, _ev in reference_annotations:
            if term in dag.term_set:
                direct_counts[term] += 1
        cum_counts = {
            t: float(sum(direct_counts.get(c, 0) for c in dag.descendants[t])) for t in dag.terms
        }
        root_total = (
            cum_counts[dag.root]
            if dag.root is not None and dag.root in cum_counts and cum_counts[dag.root] > 0
            else float(sum(direct_counts.values()))
        )

    ic: dict[str, float] = {}
    if root_total <= 0.0:
        return {t: 0.0 for t in dag.terms}
    for t in dag.terms:
        if t == dag.root:
            ic[t] = 0.0
            continue
        c = min(max(cum_counts.get(t, 0.0), 1.0), root_total)
        val = -math.log10(c / root_total)
        ic[t] = 0.0 if val <= 0.0 else val
    return ic


def lin_similarity_matrix(
    active_terms: Sequence[str],
    dag: AspectDAG,
    ic: Mapping[str, float],
) -> np.ndarray:
    """Compute pairwise Lin (1998) semantic similarity (Reijnders 2022 Eq. 5) on ``active_terms``.

    Vectorized via a sparse boolean term-by-ancestor indicator matrix so MICA lookup over
    thousands of active terms runs in milliseconds on CPU.
    """
    n = len(active_terms)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    all_ancs: set[str] = set()
    for t in active_terms:
        all_ancs.update(dag.ancestors[t])
    # Sort ancestors by descending IC so the first shared ancestor column is the MICA.
    ordered_ancs = sorted(all_ancs, key=lambda a: (-float(ic.get(a, 0.0)), a))
    anc_ic = np.asarray([float(ic.get(a, 0.0)) for a in ordered_ancs], dtype=np.float64)
    anc_idx = {a: k for k, a in enumerate(ordered_ancs)}

    rows: list[int] = []
    cols: list[int] = []
    for i, t in enumerate(active_terms):
        for a in dag.ancestors[t]:
            rows.append(i)
            cols.append(anc_idx[a])
    mat = np.zeros((n, len(ordered_ancs)), dtype=bool)
    mat[rows, cols] = True

    ic_vec = np.asarray([float(ic.get(t, 0.0)) for t in active_terms], dtype=np.float64)
    sim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        shared = mat & mat[i]  # [n, n_anc], sorted by descending ancestor IC
        has_any = shared.any(axis=1)
        first_col = np.argmax(shared, axis=1)
        mica_ic = np.where(has_any, anc_ic[first_col], 0.0)
        denom = ic_vec[i] + ic_vec
        sim[i] = np.divide(2.0 * mica_ic, denom, out=np.zeros(n, dtype=np.float64), where=denom > 0.0)
        sim[i, i] = 1.0
    return sim


def annotate_wei2go(
    *,
    ontology: Ontology,
    aspect: str,
    queries: Sequence[str],
    reference_annotations: Sequence[tuple[str, str, str]],
    diamond_hits: pl.DataFrame | None = None,
    hmmscan_hits: pl.DataFrame | None = None,
    pfam_to_go: Mapping[str, Sequence[str]] | None = None,
    precomputed_go_counts: Mapping[str, int] | None = None,
    config: Mapping[str, Any] | None = None,
) -> Wei2GOResult:
    """Run Wei2GO scoring in memory and return score decompositions and ``ProteinTermMatrix`` objects."""
    cfg = _resolve_params(config)
    relations = tuple(cfg["relations"])
    dag = build_aspect_dag(ontology, aspect, relations)
    limitations: list[str] = []

    max_ev = float(cfg["max_evalue"])
    min_ev = float(cfg["min_evalue"])
    sim_thresh = float(cfg["sim_threshold"])
    min_ts = float(cfg["min_total_score"])
    exclude_self = bool(cfg["exclude_self"])
    impl = str(cfg["implementation"])
    pfam_mult_flag = bool(cfg["pfam_non_iea_multiplier"]) or (impl == "reference_script")

    if impl == "reference_script":
        limitations.append("reference_script_mode_reproduces_upstream_wei2go_py_quirks")

    # Evidence counts across full GOA (Reijnders 2022 Eq. 2).
    iea_count = sum(1 for _p, _t, ev in reference_annotations if ev.upper() == "IEA")
    non_iea_count = len(reference_annotations) - iea_count

    explicit_p = cfg.get("iea_ratio_p")
    if explicit_p is not None:
        ratio_p: float | None = float(explicit_p)
        if ratio_p <= 1.0:
            raise ValueError("iea_ratio_p must be > 1.0 so log2(P) > 0")
        non_iea_mult = math.log2(ratio_p)
    elif iea_count > 0 and non_iea_count > 0 and iea_count > non_iea_count:
        ratio_p = iea_count / non_iea_count
        non_iea_mult = math.log2(ratio_p)
    else:
        ratio_p = (iea_count / non_iea_count) if non_iea_count > 0 else None
        non_iea_mult = 1.0
        limitations.append("iea_noniea_ratio_not_gt_one_unit_multiplier_used")

    pfam_mult = non_iea_mult if pfam_mult_flag else 1.0

    ic_by_term = compute_information_content(
        dag,
        reference_annotations,
        count_mode=str(cfg["ic_count_mode"]),
        precomputed_direct_counts=precomputed_go_counts,
    )

    # Index direct GOA annotations per protein separately for IEA and non-IEA (deduplicated per protein-term).
    iea_by_prot: dict[str, set[str]] = defaultdict(set)
    non_iea_by_prot: dict[str, set[str]] = defaultdict(set)
    n_aspect_ref = 0
    for prot, term, ev in reference_annotations:
        if term not in dag.term_set:
            continue
        n_aspect_ref += 1
        if ev.upper() == "IEA":
            iea_by_prot[prot].add(term)
        else:
            non_iea_by_prot[prot].add(term)

    # Resolve pfam2go into aspect terms.
    pfam_aspect: dict[str, list[str]] = {}
    for sig, raw_terms in (pfam_to_go or {}).items():
        clean_sig = sig.split(":")[-1].split(".")[0]
        kept: list[str] = []
        for raw_t in raw_terms:
            t = ontology.resolve(raw_t)
            if t is not None and t in dag.term_set and t not in kept:
                kept.append(t)
        if kept:
            pfam_aspect[clean_sig] = kept

    w0_by_query: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    raw_diamond = 0
    kept_diamond = 0
    if diamond_hits is not None:
        raw_diamond = diamond_hits.height
        if "evalue" not in diamond_hits.columns or (
            diamond_hits.height > 0 and diamond_hits["evalue"].is_null().any()
        ):
            raise ValueError("Wei2GO requires a non-null 'evalue' column in DIAMOND/BLAST hits")
        df_d = diamond_hits
        if exclude_self and df_d.height > 0:
            df_d = df_d.filter(pl.col("query") != pl.col("target"))
        df_d = df_d.filter(pl.col("evalue") <= max_ev)
        kept_diamond = df_d.height
        for q, tgt, ev_val in zip(
            df_d["query"].to_list(),
            df_d["target"].to_list(),
            df_d["evalue"].to_list(),
        ):
            clamped = min_ev if float(ev_val) <= min_ev else float(ev_val)
            base_w = max(-math.log10(clamped), 0.0)
            if base_w <= 0.0:
                continue
            q_str, t_str = str(q), str(tgt)
            for go_t in iea_by_prot.get(t_str, ()):
                w0_by_query[q_str][go_t] += base_w
            for go_t in non_iea_by_prot.get(t_str, ()):
                w0_by_query[q_str][go_t] += base_w * non_iea_mult
    else:
        limitations.append("no_diamond_hits_supplied_pfam_only")

    raw_hmm = 0
    kept_hmm = 0
    if hmmscan_hits is not None:
        raw_hmm = hmmscan_hits.height
        df_h = hmmscan_hits.filter(pl.col("evalue") <= max_ev)
        kept_hmm = df_h.height
        for q, pfam_id, ev_val in zip(
            df_h["query"].to_list(),
            df_h["pfam"].to_list(),
            df_h["evalue"].to_list(),
        ):
            if impl == "reference_script" and float(ev_val) < 1.0e250:
                clamped = min_ev
            else:
                clamped = min_ev if float(ev_val) <= min_ev else float(ev_val)
            base_w = max(-math.log10(clamped), 0.0)
            if base_w <= 0.0:
                continue
            q_str = str(q)
            for go_t in pfam_aspect.get(str(pfam_id), ()):
                w0_by_query[q_str][go_t] += base_w * pfam_mult
    else:
        limitations.append("no_pfam_hits_supplied_diamond_only")

    query_list = list(queries)

    # Collect all active non-root terms across queries to precompute Lin semantic similarity once.
    all_active_set: set[str] = set()
    w_cum_by_query: dict[str, dict[str, float]] = {}
    root_w_by_query: dict[str, float] = {}

    for q in query_list:
        direct_map = w0_by_query.get(q)
        if not direct_map:
            w_cum_by_query[q] = {}
            root_w_by_query[q] = 0.0
            continue

        if impl == "paper":
            cum: dict[str, float] = defaultdict(float)
            root_w = 0.0
            for t, val in direct_map.items():
                if val <= 0.0:
                    continue
                root_w += val
                for anc in dag.ancestors[t]:
                    cum[anc] += val
            if dag.root is not None:
                cum.pop(dag.root, None)
            w_cum_by_query[q] = dict(cum)
            root_w_by_query[q] = root_w
            all_active_set.update(cum.keys())
        else:
            # Upstream wei2go.py get_go_weight_dict passes parents_dict in place of children_dict.
            cum = {}
            root_w = 0.0
            direct_keys = list(direct_map.keys())
            for t in direct_keys:
                w_t = float(direct_map[t])
                root_w += w_t
                if t == dag.root:
                    continue
                acc = w_t
                for t2 in direct_keys:
                    if t2 != t and t2 in dag.strict_ancestors[t]:
                        acc += w_t
                cum[t] = acc
            w_cum_by_query[q] = cum
            root_w_by_query[q] = root_w
            all_active_set.update(cum.keys())

    active_terms = sorted(all_active_set)
    active_idx = {t: i for i, t in enumerate(active_terms)}
    sim_mat = (
        lin_similarity_matrix(active_terms, dag, ic_by_term)
        if impl == "paper" and active_terms
        else np.zeros((0, 0), dtype=np.float64)
    )

    term_scores: dict[str, dict[str, Wei2GOTermScore]] = {}
    max_ts = 0.0
    above_threshold_count = 0
    all_pred_count = 0

    for q in query_list:
        cum = w_cum_by_query[q]
        root_w = root_w_by_query[q]
        if not cum or root_w <= 0.0:
            term_scores[q] = {}
            continue

        direct_map = w0_by_query[q]
        q_terms = sorted(cum.keys())
        inc_map = {t: cum[t] / root_w for t in q_terms}

        if impl == "paper":
            idxs = np.asarray([active_idx[t] for t in q_terms], dtype=np.int64)
            inc_vec = np.asarray([inc_map[t] for t in q_terms], dtype=np.float64)
            sub_sim = sim_mat[np.ix_(idxs, idxs)]
            gs_vec = (sub_sim >= sim_thresh).astype(np.float64) @ inc_vec
            gs_map = {t: float(gs_vec[k]) for k, t in enumerate(q_terms)}
        else:
            gs_acc: dict[str, float] = defaultdict(float)
            for t in q_terms:
                inc_t = inc_map[t]
                gs_acc[t] += inc_t
                ic_t = ic_by_term.get(t, 0.0)
                for anc in dag.strict_ancestors[t]:
                    ic_a = ic_by_term.get(anc, 0.0)
                    denom = ic_t + ic_a
                    sim_bug = (2.0 * max(ic_t, ic_a) / denom) if denom > 0.0 else 0.0
                    if sim_bug >= sim_thresh:
                        gs_acc[anc] += inc_t
            gs_map = {t: gs_acc[t] for t in q_terms}

        q_out: dict[str, Wei2GOTermScore] = {}
        for t in q_terms:
            w0_val = float(direct_map.get(t, 0.0))
            w_val = float(cum[t])
            inc_val = float(inc_map[t])
            gs_val = float(gs_map[t])
            ic_val = float(ic_by_term.get(t, 0.0))
            weight_for_ts = w_val if impl == "paper" else w0_val
            ts_val = (ic_val * (inc_val / gs_val) * weight_for_ts) if gs_val > 0.0 else 0.0
            q_out[t] = Wei2GOTermScore(
                term=t,
                direct_weight=w0_val,
                cumulative_weight=w_val,
                internal_confidence=inc_val,
                group_score=gs_val,
                information_content=ic_val,
                total_score=ts_val,
            )
            all_pred_count += 1
            if ts_val >= min_ts:
                above_threshold_count += 1
            if ts_val > max_ts:
                max_ts = ts_val
        term_scores[q] = q_out

    term_space = TermSpace(ontology.release_id, np.asarray(dag.terms, dtype=object))
    scale = max_ts if max_ts > 0.0 else 1.0
    norm_triples = [
        (q, t, min(max(sc.total_score / scale, 0.0), 1.0))
        for q in query_list
        for t, sc in term_scores[q].items()
        if sc.total_score > 0.0
    ]
    score_matrix = ProteinTermMatrix.from_triples(
        query_list,
        term_space,
        norm_triples,
        kind="scores",
        duplicate="max",
        meta={"method": "wei2go", "aspect": aspect.lower(), "max_total_score": max_ts},
    )
    propagated_score_matrix = ontology.propagate(score_matrix, mode="max").select_terms(term_space)
    propagated_score_matrix.meta["propagated"] = True

    annotated_any = sum(1 for q in query_list if term_scores[q])
    annotated_thresh = sum(
        1 for q in query_list if any(s.total_score >= min_ts for s in term_scores[q].values())
    )
    counts = {
        "queries": len(query_list),
        "reference_annotations_aspect": n_aspect_ref,
        "raw_diamond_hits": raw_diamond,
        "kept_diamond_hits": kept_diamond,
        "raw_hmmscan_hits": raw_hmm,
        "kept_hmmscan_hits": kept_hmm,
        "pfam_mappings_aspect": len(pfam_aspect),
        "queries_with_predictions": annotated_any,
        "queries_without_predictions": len(query_list) - annotated_any,
        "queries_above_min_total_score": annotated_thresh,
        "all_predictions": all_pred_count,
        "thresholded_predictions": above_threshold_count,
        "nonzero_normalized_scores": int(score_matrix.matrix.nnz),
    }
    return Wei2GOResult(
        queries=query_list,
        term_space=term_space,
        ic_by_term=ic_by_term,
        term_scores=term_scores,
        score_matrix=score_matrix,
        propagated_score_matrix=propagated_score_matrix,
        iea_count=iea_count,
        non_iea_count=non_iea_count,
        ratio_p=ratio_p,
        non_iea_multiplier=non_iea_mult,
        max_total_score=max_ts,
        counts=counts,
        limitations=limitations,
    )


def _save_raw_scores_npz(path: Path, result: Wei2GOResult) -> None:
    """Write Wei2GO score components (W0, W, InC, GS, IC, TS) to CSR NPZ (``allow_pickle=False``)."""
    ti = result.term_space.index()
    indptr = [0]
    indices: list[int] = []
    w0_data: list[float] = []
    w_data: list[float] = []
    inc_data: list[float] = []
    gs_data: list[float] = []
    ts_data: list[float] = []

    for q in result.queries:
        q_map = result.term_scores.get(q, {})
        ordered = sorted((ti[t], sc) for t, sc in q_map.items() if t in ti)
        for col_idx, sc in ordered:
            indices.append(col_idx)
            w0_data.append(sc.direct_weight)
            w_data.append(sc.cumulative_weight)
            inc_data.append(sc.internal_confidence)
            gs_data.append(sc.group_score)
            ts_data.append(sc.total_score)
        indptr.append(len(indices))

    ic_vec = [float(result.ic_by_term.get(t, 0.0)) for t in result.term_space.terms.tolist()]
    shape = (len(result.queries), len(result.term_space))
    np.savez_compressed(
        path,
        proteins=np.asarray(result.queries, dtype=str),
        terms=np.asarray(result.term_space.terms.tolist(), dtype=str),
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int32),
        shape=np.asarray(shape, dtype=np.int64),
        w0_data=np.asarray(w0_data, dtype=np.float64),
        w_data=np.asarray(w_data, dtype=np.float64),
        inc_data=np.asarray(inc_data, dtype=np.float64),
        gs_data=np.asarray(gs_data, dtype=np.float64),
        ts_data=np.asarray(ts_data, dtype=np.float64),
        ic=np.asarray(ic_vec, dtype=np.float64),
        ontology=np.asarray(result.term_space.ontology, dtype=str),
    )


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute Wei2GO prediction for ``aspect`` from files in ``root`` and write outputs to ``out``."""
    root = Path(root)
    out = Path(out)
    asp = aspect.lower()
    if asp not in ASPECT_NAMESPACES:
        raise ValueError(f"Wei2GO supports GO aspects 'mf', 'bp', 'cc'; got {aspect!r}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = _resolve_params(config)
    ontology = load_ontology(root, cfg)
    dag = build_aspect_dag(ontology, asp, cfg["relations"])

    split_goa = (
        None
        if cfg.get("annotations_file") is not None
        else _load_wei2go_split_goa(root, ontology)
    )
    if split_goa is not None:
        ref_records, ref_stats = split_goa
    else:
        ref_records, ref_stats = load_reference_annotations(root, ontology, cfg)

    go_counts = _load_optional_go_counts(root, ontology, cfg)
    known_targets = {p for p, _, _ in ref_records}

    diamond_df = None
    if bool(cfg["use_diamond"]):
        hits_candidate = _find_file(
            root,
            cfg.get("hits_file"),
            (
                f"{asp}-hits.parquet",
                "hits.parquet",
                f"{asp}-hits.tsv",
                "hits.tsv",
                "diamond.tsv",
                "diamond.tab",
                "blast.tsv",
                "blast.tab",
            ),
        )
        if hits_candidate is not None:
            diamond_df = load_alignment_hits(
                root, asp, known_targets, {**cfg, "hits_file": str(hits_candidate.relative_to(root))}
            )

    pfam_to_go = {}
    hmm_df = None
    hmm_path = None
    if bool(cfg["use_hmmscan"]):
        pfam_map_path = _find_file(
            root,
            cfg.get("pfam2go_file"),
            ("pfam2go", "data/pfam2go", "pfam2go.tsv", "interpro2go", "data/interpro2go"),
        )
        pfam_to_go = _load_signature_mapping(pfam_map_path) if pfam_map_path is not None else {}

        hmm_path = _find_file(
            root,
            cfg.get("hmmscan_file"),
            ("hmmscan.tbl", "hmmscan.tab", "hmmscan.tblout", "pfam_hits.tsv", "domain_hits.tsv"),
        )
        hmm_df = read_hmmscan_hits(hmm_path, set(pfam_to_go.keys()) or None) if hmm_path is not None else None

    if diamond_df is None and hmm_df is None:
        raise FileNotFoundError(
            f"Wei2GO requires at least one of DIAMOND/BLAST hits or HMMScan Pfam hits under {root}"
        )
    if hmm_df is not None and not pfam_to_go:
        raise FileNotFoundError(
            f"HMMScan hits found at {hmm_path}, but no pfam2go mapping file found under {root}"
        )

    inferred_queries: set[str] = set()
    if diamond_df is not None:
        inferred_queries.update(diamond_df["query"].to_list())
    if hmm_df is not None:
        inferred_queries.update(hmm_df["query"].to_list())
    queries = load_queries(root, asp, inferred_queries, cfg)

    result = annotate_wei2go(
        ontology=ontology,
        aspect=asp,
        queries=queries,
        reference_annotations=ref_records,
        diamond_hits=diamond_df,
        hmmscan_hits=hmm_df,
        pfam_to_go=pfam_to_go,
        precomputed_go_counts=go_counts,
        config=cfg,
    )

    min_ts = float(cfg["min_total_score"])
    tsv_thresh = out / "wei2go.tsv"
    tsv_all = out / "wei2go.all_preds.tsv"
    with (
        tsv_thresh.open("w", encoding="utf-8", newline="") as ft,
        tsv_all.open("w", encoding="utf-8", newline="") as fa,
    ):
        wt = csv.writer(ft, delimiter="\t", lineterminator="\n")
        wa = csv.writer(fa, delimiter="\t", lineterminator="\n")
        wt.writerow(["Protein", "GO term", "Score"])
        wa.writerow(["Protein", "GO term", "Score"])
        for q in result.queries:
            ordered = sorted(
                result.term_scores[q].values(),
                key=lambda s: (-s.total_score, s.term),
            )
            for sc in ordered:
                row = [q, sc.term, f"{sc.total_score:.6f}"]
                wa.writerow(row)
                if sc.total_score >= min_ts:
                    wt.writerow(row)

    _save_raw_scores_npz(out / "raw_scores.npz", result)
    result.score_matrix.save(out / "predictions")
    result.propagated_score_matrix.save(out / "propagated_predictions")

    eval_matrix = (
        result.propagated_score_matrix if bool(cfg["propagate_predictions"]) else result.score_matrix
    )
    evaluation = _maybe_evaluate(
        root, asp, ontology, eval_matrix, result.term_space, cfg
    )

    summary: dict[str, Any] = {
        "method": "wei2go",
        "protocol": "reference",
        "aspect": asp,
        "namespace": dag.namespace,
        "ontology_release": ontology.release_id,
        "params": {
            "max_evalue": float(cfg["max_evalue"]),
            "min_evalue": float(cfg["min_evalue"]),
            "sim_threshold": float(cfg["sim_threshold"]),
            "min_total_score": float(cfg["min_total_score"]),
            "exclude_self": bool(cfg["exclude_self"]),
            "use_diamond": bool(cfg["use_diamond"]),
            "use_hmmscan": bool(cfg["use_hmmscan"]),
            "pfam_non_iea_multiplier": bool(cfg["pfam_non_iea_multiplier"]),
            "iea_ratio_p": cfg["iea_ratio_p"],
            "propagate_predictions": bool(cfg["propagate_predictions"]),
            "ic_count_mode": str(cfg["ic_count_mode"]),
            "implementation": str(cfg["implementation"]),
            "relations": list(cfg["relations"]),
        },
        "evidence_weighting": {
            "iea_annotations": result.iea_count,
            "non_iea_annotations": result.non_iea_count,
            "ratio_p": result.ratio_p,
            "log2_p_multiplier": result.non_iea_multiplier,
        },
        "input_counts": {
            "queries": result.counts["queries"],
            "aspect_terms": len(dag.terms),
            "reference_proteins": ref_stats["reference_proteins"],
            "reference_annotations_total": ref_stats["reference_rows_resolved"],
            "reference_annotations_aspect": result.counts["reference_annotations_aspect"],
            "raw_diamond_hits": result.counts["raw_diamond_hits"],
            "kept_diamond_hits": result.counts["kept_diamond_hits"],
            "raw_hmmscan_hits": result.counts["raw_hmmscan_hits"],
            "kept_hmmscan_hits": result.counts["kept_hmmscan_hits"],
            "pfam_mappings_aspect": result.counts["pfam_mappings_aspect"],
        },
        "output_counts": {
            "queries_with_predictions": result.counts["queries_with_predictions"],
            "queries_without_predictions": result.counts["queries_without_predictions"],
            "queries_above_min_total_score": result.counts["queries_above_min_total_score"],
            "all_predictions": result.counts["all_predictions"],
            "thresholded_predictions": result.counts["thresholded_predictions"],
            "nonzero_normalized_scores": result.counts["nonzero_normalized_scores"],
            "max_total_score": result.max_total_score,
        },
        "outputs": {
            "thresholded_tsv": "wei2go.tsv",
            "all_predictions_tsv": "wei2go.all_preds.tsv",
            "raw_scores_npz": "raw_scores.npz",
            "predictions_npz": "predictions.npz",
            "propagated_predictions_npz": "propagated_predictions.npz",
            "summary_json": "summary.json",
        },
        "evaluation": evaluation,
        "limitations": result.limitations,
    }
    assert not any(
        isinstance(v, (np.ndarray, sp.spmatrix)) for v in summary.values()
    ), "summary must be JSON-serializable without matrices"
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(serialized + "\n", encoding="utf-8")
    return summary
