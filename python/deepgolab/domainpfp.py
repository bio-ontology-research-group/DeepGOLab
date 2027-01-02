"""Domain-PFP protein function prediction via DomainGO-prob embeddings and weighted KNN.

Implements Domain-PFP (Ibtehaz, Kagaya & Kihara 2023) for GO sub-ontologies (``mf``, ``bp``, ``cc``):
  1. Protein embedding generation from precomputed protein domain assignments (InterProScan TSV,
     2-column TSV/CSV, JSON, or pickle-free NPZ) and DomainGO-prob domain embedding weights
     (column-wise min-max normalization + unweighted mean pooling over known domains, Eq. 4),
     plus the pure-NumPy DomainGO-prob Hadamard forward scorer (Eq. 3) and 3-aspect
     concatenation + mean normalization helper (Eq. 7).
  2. Safe pickle-free adapter for reading released/exported DomainGO-prob feature vectors from
     CSV, TSV, NPY (+ companion ID list), or pickle-free NPZ (including 768-d concatenated
     ``[MF, BP, CC]`` PROBE feature tables), strictly rejecting any pickled input archives.
  3. Weighted Euclidean K-Nearest Neighbors GO transfer (Eq. 5 / actual inverse-Euclidean
     distance weighting with zero-distance cap ``1000.0``) with optional precomputed DIAMOND/BLAST
     bit-score transfer (Eq. 8), STRING PPI edge-weight transfer (Eq. 9), and adaptive modality
     averaging (Eq. 10).

Primary references
------------------
- Ibtehaz N, Kagaya Y, Kihara D (2023). "Domain-PFP allows protein function prediction using
  function-aware domain embedding representations." *Communications Biology*, 6, 1103.
  https://doi.org/10.1038/s42003-023-05476-9
- Upstream repository: https://github.com/kiharalab/Domain-PFP
- Data archive: https://kiharalab.org/domainpfp/
"""

from __future__ import annotations

import csv
import json
import os
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

__all__ = [
    "ASPECT_SLICE_OFFSETS",
    "DEFAULT_PARAMS",
    "LIMITATIONS",
    "VALID_ASPECTS",
    "DomainEmbeddingTable",
    "WeightedDomainKNN",
    "assert_not_pickled",
    "check_training_allowed",
    "combine_modality_scores",
    "compute_protein_embeddings_from_domains",
    "concat_and_mean_normalize",
    "domaingo_prob_forward",
    "evaluate_predictions",
    "load_domain_hits",
    "load_domain_weights",
    "load_released_feature_vectors",
    "minmax_scale_domain_weights",
    "resolve_params",
    "run",
    "score_blast_transfer",
    "score_ppi_transfer",
]

VALID_ASPECTS: tuple[str, ...] = ("mf", "bp", "cc")
ASPECT_SLICE_OFFSETS: dict[str, tuple[int, int]] = {
    "mf": (0, 256),
    "bp": (256, 512),
    "cc": (512, 768),
}
PICKLE_EXTENSIONS: frozenset[str] = frozenset({".p", ".pkl", ".pickle", ".pt", ".pth", ".joblib"})

DEFAULT_PARAMS: dict[str, Any] = {
    "feature_source": "auto",
    "embedding_dim": 256,
    "k_neighbors": None,
    "k_neighbors_by_aspect": {"mf": 1000, "bp": 800, "cc": 1200},
    "knn_weighting": "inverse_distance",
    "zero_distance_weight": 1000.0,
    "tie_policy": "exact_k",
    "minmax_scale_domains": True,
    "deduplicate_domains": True,
    "drop_domainless_train": True,
    "unknown_query_policy": "zero_embedding",
    "rounding_decimals": 12,
    "released_vector_slice": "auto",
    "use_blast": False,
    "blast_hsp_aggregation": "sum",
    "exclude_self_hits": False,
    "use_ppi": False,
    "ppi_edge_aggregation": "max",
    "domain_weight": 1.0,
    "blast_weight": 1.0,
    "ppi_weight": 1.0,
    "thresholds_by_aspect": {"mf": 0.36, "bp": 0.31, "cc": 0.36},
    "eval_num_thresholds": 101,
    "batch_size": 512,
    "pretrained_knn": None,
    "evaluate_only": False,
}

LIMITATIONS: tuple[str, ...] = (
    "Proteins with no InterPro domains or only unseen domains absent from the DomainGO-prob "
    "training vocabulary receive an all-zero protein embedding (or zero scores when "
    "unknown_query_policy='zero_scores').",
    "Protein embeddings average all assigned domain embeddings with equal weight (Eq. 4), "
    "ignoring domain multiplicity, sequence order, domain length, and E-value confidence.",
    "Manuscript Eq. 5 prints squared Euclidean distance ||D(p_i) - D(p_k)||^2 in the numerator, "
    "which is a typographic inversion that upweights distant neighbors; the actual Domain-PFP "
    "KNN weights neighbors by inverse Euclidean distance 1 / ||D(p_i) - D(p_k)||_2 (capped at "
    "1000.0 for zero distance), used here by default (knn_weighting='inverse_distance').",
    "Upstream Domain-PFP distributes model mappers, KNN objects, and single-protein embeddings "
    "as Python pickle (.p/.pkl) and PyTorch pickle-backed checkpoints; this module refuses all "
    "pickled inputs and requires pickle-free NPZ, NPY, CSV, TSV, or JSON artifacts.",
    "KNN label transfer scores each GO term independently over the fixed training vocabulary "
    "without explicit post-hoc GO DAG true-path enforcement unless training annotations are "
    "already ancestor-propagated.",
)


# ---------------------------------------------------------------------------
# Guards & strict validation helpers
# ---------------------------------------------------------------------------


def check_training_allowed() -> None:
    """Abort KNN index fitting when ``PROTFUNC_NO_TRAIN`` is set in the environment."""
    if os.environ.get("PROTFUNC_NO_TRAIN") not in (None, "", "0"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")


def normalize_aspect(aspect: str) -> str:
    """Validate and normalize GO aspect identifier (``mf``, ``bp``, or ``cc``)."""
    if not isinstance(aspect, str):
        raise ValueError(f"aspect must be a string, got {type(aspect).__name__}")
    key = aspect.strip().lower()
    if key not in VALID_ASPECTS:
        raise ValueError(f"Unsupported aspect {aspect!r}; expected one of {list(VALID_ASPECTS)}")
    return key


def assert_not_pickled(path: Path) -> None:
    """Strictly reject Python pickle files and ZIP archives containing embedded ``.pkl`` payloads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    suffixes = {s.lower() for s in p.suffixes}
    if suffixes & PICKLE_EXTENSIONS:
        raise ValueError(
            f"Untrusted pickle extension rejected for {p.name}; "
            "convert inputs to pickle-free .npz, .npy, .tsv, .csv, or .json"
        )
    with p.open("rb") as fh:
        header = fh.read(16)
    if len(header) >= 2 and header[0] == 0x80 and 1 <= header[1] <= 6:
        raise ValueError(f"Binary pickle stream rejected in {p.name}")
    if header.startswith((b"(dp0", b"(lp0", b"ccopy_reg\n", b"c__builtin__\n", b"cbuiltins\n")):
        raise ValueError(f"ASCII protocol-0 pickle stream rejected in {p.name}")
    if header.startswith(b"PK\x03\x04"):
        if not zipfile.is_zipfile(p):
            raise ValueError(f"Corrupt ZIP/NPZ archive: {p.name}")
        with zipfile.ZipFile(p, "r") as zf:
            for member in zf.namelist():
                lower = member.lower()
                if lower.endswith((".pkl", ".p", ".pickle")) or Path(lower).name == "data.pkl":
                    raise ValueError(
                        f"Archive {p.name} contains pickled payload {member!r}; "
                        "untrusted pickle archives are not allowed"
                    )


def _safe_np_load(path: Path) -> Any:
    """Load ``.npy`` or ``.npz`` strictly with ``allow_pickle=False`` after magic-byte screening."""
    assert_not_pickled(path)
    try:
        return np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise ValueError(f"Rejected {path.name} under allow_pickle=False: {exc}") from exc


def _validate_unique_ids(values: Sequence[Any], label: str, *, allow_empty: bool = False) -> np.ndarray:
    arr = np.asarray([str(v).strip() for v in values], dtype=str)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be 1-dimensional")
    if arr.size == 0 and not allow_empty:
        raise ValueError(f"{label} must not be empty")
    if any(v == "" for v in arr.tolist()):
        raise ValueError(f"{label} contains empty identifier strings")
    if len(set(arr.tolist())) != int(arr.size):
        raise ValueError(f"{label} contains duplicate identifiers")
    return arr


def _validate_float_matrix(
    mat: Any,
    label: str,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
    allow_zero_rows: bool = False,
) -> np.ndarray:
    arr = np.asarray(mat)
    if arr.dtype == object:
        raise ValueError(f"{label} must be numeric, not object dtype")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{label} must be a 2-D matrix, got shape {arr.shape}")
    if arr.shape[0] == 0 and not allow_zero_rows:
        raise ValueError(f"{label} must have at least 1 row")
    if arr.shape[1] < 1:
        raise ValueError(f"{label} must have at least 1 column")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(f"{label} row count {arr.shape[0]} != expected {expected_rows}")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise ValueError(f"{label} column count {arr.shape[1]} != expected {expected_cols}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains NaN or infinite values")
    return arr


def _validate_binary_labels(
    labels: np.ndarray | sp.spmatrix,
    label_name: str,
    *,
    n_rows: int,
    n_cols: int,
) -> sp.csr_matrix:
    if sp.issparse(labels):
        csr = sp.csr_matrix(labels, dtype=np.float64)
        csr.sum_duplicates()
        if csr.shape != (n_rows, n_cols):
            raise ValueError(f"{label_name} shape {csr.shape} != ({n_rows}, {n_cols})")
        if csr.nnz > 0:
            if not np.all(np.isfinite(csr.data)):
                raise ValueError(f"{label_name} contains NaN or infinite values")
            if not np.all((csr.data == 0.0) | (csr.data == 1.0)):
                raise ValueError(f"{label_name} must contain binary {{0, 1}} values only")
        csr.eliminate_zeros()
        return csr.astype(np.float32)

    arr = np.asarray(labels)
    if arr.dtype == object:
        raise ValueError(f"{label_name} must be numeric, not object dtype")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (n_rows, n_cols):
        raise ValueError(f"{label_name} shape {arr.shape} != ({n_rows}, {n_cols})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label_name} contains NaN or infinite values")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError(f"{label_name} must contain binary {{0, 1}} values only")
    csr = sp.csr_matrix(arr, dtype=np.float32)
    csr.eliminate_zeros()
    return csr


def _strip_uniprot_pipe(raw_id: str) -> str:
    token = raw_id.strip()
    if "|" in token:
        parts = token.split("|")
        if len(parts) >= 2 and parts[1].strip():
            return parts[1].strip()
    return token


def resolve_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate configuration keys and parameter domains against ``DEFAULT_PARAMS``."""
    cfg: dict[str, Any] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_PARAMS.items()}
    if config is not None:
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")
        unknown = sorted(set(config.keys()) - set(DEFAULT_PARAMS.keys()))
        if unknown:
            raise ValueError(f"Unknown domainpfp config parameter(s): {unknown}")
        for k, v in config.items():
            if k in ("k_neighbors_by_aspect", "thresholds_by_aspect"):
                if not isinstance(v, Mapping):
                    raise ValueError(f"{k} must be a mapping of aspect -> value")
                bad_asp = sorted(set(v.keys()) - set(VALID_ASPECTS))
                if bad_asp:
                    raise ValueError(f"Invalid aspect key(s) in {k}: {bad_asp}")
                merged = dict(cfg[k])
                merged.update(dict(v))
                cfg[k] = merged
            else:
                cfg[k] = v

    if cfg["feature_source"] not in ("auto", "embeddings", "domains", "released_vectors"):
        raise ValueError("feature_source must be 'auto', 'embeddings', 'domains', or 'released_vectors'")

    emb_dim = cfg["embedding_dim"]
    if emb_dim is not None:
        if isinstance(emb_dim, bool) or not isinstance(emb_dim, int) or emb_dim < 1:
            raise ValueError("embedding_dim must be a positive integer or None")

    k_override = cfg["k_neighbors"]
    if k_override is not None:
        if isinstance(k_override, bool) or not isinstance(k_override, int) or k_override < 1:
            raise ValueError("k_neighbors must be a positive integer or None")

    for asp, kval in cfg["k_neighbors_by_aspect"].items():
        if isinstance(kval, bool) or not isinstance(kval, int) or kval < 1:
            raise ValueError(f"k_neighbors_by_aspect[{asp!r}] must be a positive integer")

    if cfg["knn_weighting"] not in (
        "inverse_distance",
        "inverse_squared_distance",
        "uniform",
        "paper_eq5_literal",
    ):
        raise ValueError(
            "knn_weighting must be 'inverse_distance', 'inverse_squared_distance', "
            "'uniform', or 'paper_eq5_literal'"
        )

    zdw = cfg["zero_distance_weight"]
    if isinstance(zdw, bool) or not isinstance(zdw, (int, float)) or not np.isfinite(zdw) or zdw <= 0:
        raise ValueError("zero_distance_weight must be a finite positive float")
    cfg["zero_distance_weight"] = float(zdw)

    if cfg["tie_policy"] not in ("exact_k", "include_ties", "upstream"):
        raise ValueError("tie_policy must be exact_k, include_ties or upstream")

    for bool_key in (
        "minmax_scale_domains",
        "deduplicate_domains",
        "drop_domainless_train",
        "use_blast",
        "exclude_self_hits",
        "use_ppi",
        "evaluate_only",
    ):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean")

    if cfg["unknown_query_policy"] not in ("zero_embedding", "zero_scores"):
        raise ValueError("unknown_query_policy must be 'zero_embedding' or 'zero_scores'")

    rdec = cfg["rounding_decimals"]
    if rdec is not None:
        if isinstance(rdec, bool) or not isinstance(rdec, int) or rdec < 0 or rdec > 15:
            raise ValueError("rounding_decimals must be an integer in [0, 15] or None")

    if cfg["released_vector_slice"] not in ("auto", "aspect", "full"):
        raise ValueError("released_vector_slice must be 'auto', 'aspect', or 'full'")

    if cfg["blast_hsp_aggregation"] not in ("sum", "max"):
        raise ValueError("blast_hsp_aggregation must be 'sum' or 'max'")
    if cfg["ppi_edge_aggregation"] not in ("sum", "max"):
        raise ValueError("ppi_edge_aggregation must be 'sum' or 'max'")

    for wkey in ("domain_weight", "blast_weight", "ppi_weight"):
        wv = cfg[wkey]
        if isinstance(wv, bool) or not isinstance(wv, (int, float)) or not np.isfinite(float(wv)) or float(wv) <= 0.0:
            raise ValueError(f"{wkey} must be a finite positive float")
        cfg[wkey] = float(wv)

    ent = cfg["eval_num_thresholds"]
    if isinstance(ent, bool) or not isinstance(ent, int) or ent < 2:
        raise ValueError("eval_num_thresholds must be an integer >= 2")

    for asp, tval in cfg["thresholds_by_aspect"].items():
        if (
            isinstance(tval, bool)
            or not isinstance(tval, (int, float))
            or not np.isfinite(tval)
            or not (0.0 <= float(tval) <= 1.0)
        ):
            raise ValueError(f"thresholds_by_aspect[{asp!r}] must lie in [0.0, 1.0]")
        cfg["thresholds_by_aspect"][asp] = float(tval)

    bsize = cfg["batch_size"]
    if isinstance(bsize, bool) or not isinstance(bsize, int) or bsize < 1:
        raise ValueError("batch_size must be a positive integer")

    if cfg["pretrained_knn"] is not None and not isinstance(cfg["pretrained_knn"], (str, Path)):
        raise ValueError("pretrained_knn must be a file path string or None")

    raw = dict(config or {})
    if not cfg["use_blast"]:
        for bkey in ("blast_hsp_aggregation", "blast_weight"):
            if bkey in raw and cfg[bkey] != DEFAULT_PARAMS[bkey]:
                raise ValueError(f"{bkey} has no effect when use_blast=False")
    if not cfg["use_ppi"]:
        for pkey in ("ppi_edge_aggregation", "ppi_weight"):
            if pkey in raw and cfg[pkey] != DEFAULT_PARAMS[pkey]:
                raise ValueError(f"{pkey} has no effect when use_ppi=False")
    if (
        not cfg["use_blast"]
        and not cfg["use_ppi"]
        and "exclude_self_hits" in raw
        and cfg["exclude_self_hits"]
    ):
        raise ValueError("exclude_self_hits=True has no effect when both use_blast and use_ppi are False")
    if (
        cfg["k_neighbors"] is not None
        and "k_neighbors_by_aspect" in raw
        and cfg["k_neighbors_by_aspect"] != DEFAULT_PARAMS["k_neighbors_by_aspect"]
    ):
        raise ValueError("k_neighbors overrides k_neighbors_by_aspect; do not customize both")
    if cfg["evaluate_only"]:
        if cfg["pretrained_knn"] is not None:
            raise ValueError("Cannot set both evaluate_only=True and pretrained_knn")
        allowed_eval = {"evaluate_only", "thresholds_by_aspect", "eval_num_thresholds"}
        ignored = sorted(k for k in raw if k not in allowed_eval and cfg[k] != DEFAULT_PARAMS[k])
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )

    return cfg


validate_params = resolve_params


# ---------------------------------------------------------------------------
# DomainGO-prob forward score (Eq. 3) & domain -> protein embeddings (Eqs. 4, 7)
# ---------------------------------------------------------------------------


def domaingo_prob_forward(
    domain_vec: np.ndarray,
    go_vec: np.ndarray,
    dense1_weight: np.ndarray,
    dense1_bias: np.ndarray,
    out_weight: np.ndarray,
    out_bias: np.ndarray | float,
    *,
    clip_01: bool = True,
) -> np.ndarray:
    """Evaluate the DomainGO-prob bivariate predictor ``f(phi(d), psi(g))`` (Ibtehaz 2023 Eq. 3).

    Computes ``W_2 * ReLU(W_1 * (phi(d) (*) psi(g)) + b_1) + b_2`` for paired rows of
    ``domain_vec`` and ``go_vec`` (shape ``(N, D)`` or ``(D,)``).
    """
    d_arr = np.asarray(domain_vec, dtype=np.float64)
    g_arr = np.asarray(go_vec, dtype=np.float64)
    scalar_input = d_arr.ndim == 1 and g_arr.ndim == 1
    if d_arr.ndim == 1:
        d_arr = d_arr[None, :]
    if g_arr.ndim == 1:
        g_arr = g_arr[None, :]
    d_arr = _validate_float_matrix(d_arr, "domain_vec")
    g_arr = _validate_float_matrix(
        g_arr, "go_vec", expected_rows=d_arr.shape[0], expected_cols=d_arr.shape[1]
    )

    w1 = _validate_float_matrix(dense1_weight, "dense1_weight", expected_cols=d_arr.shape[1])
    b1 = np.asarray(dense1_bias, dtype=np.float64).reshape(-1)
    if b1.size != w1.shape[0] or not np.all(np.isfinite(b1)):
        raise ValueError("dense1_bias must be finite with length matching dense1_weight rows")

    w2 = np.asarray(out_weight, dtype=np.float64)
    if w2.ndim == 1:
        w2 = w2[None, :]
    w2 = _validate_float_matrix(w2, "out_weight", expected_rows=1, expected_cols=w1.shape[0])
    b2_arr = np.asarray(out_bias, dtype=np.float64).reshape(-1)
    if b2_arr.size != 1 or not np.all(np.isfinite(b2_arr)):
        raise ValueError("out_bias must be a finite scalar")

    hadamard = d_arr * g_arr
    hidden = np.maximum(0.0, hadamard @ w1.T + b1[None, :])
    pred = (hidden @ w2.T).reshape(-1) + float(b2_arr[0])
    if clip_01:
        pred = np.clip(pred, 0.0, 1.0)
    return pred[0] if scalar_input else pred


def minmax_scale_domain_weights(
    weights: np.ndarray,
    *,
    rounding_decimals: int | None = 12,
) -> np.ndarray:
    """Apply column-wise ``[0, 1]`` min-max normalization across the domain vocabulary.

    Matches ``DomainEmbedding`` normalization in ``kiharalab/Domain-PFP``: raw weights are
    optionally rounded to ``rounding_decimals``, min-max scaled per feature dimension across
    all domains (constant columns map to ``0.0``), and rounded again.
    """
    mat = _validate_float_matrix(weights, "domain_weights")
    if rounding_decimals is not None:
        mat = np.round(mat, rounding_decimals)
    col_min = mat.min(axis=0, keepdims=True)
    col_max = mat.max(axis=0, keepdims=True)
    span = col_max - col_min
    scaled = np.zeros_like(mat, dtype=np.float64)
    nonzero = span > 0.0
    np.divide(mat - col_min, span, out=scaled, where=nonzero)
    if rounding_decimals is not None:
        scaled = np.round(scaled, rounding_decimals)
    return scaled


@dataclass(frozen=True)
class DomainEmbeddingTable:
    """Precomputed DomainGO-prob domain vocabulary and embedding matrix."""

    domains: np.ndarray
    weights: np.ndarray
    index: dict[str, int]

    @classmethod
    def create(
        cls,
        domains: Sequence[str],
        weights: np.ndarray,
        *,
        minmax_scale: bool = True,
        rounding_decimals: int | None = 12,
    ) -> DomainEmbeddingTable:
        dom_arr = _validate_unique_ids(domains, "domains")
        raw = _validate_float_matrix(weights, "domain_weights", expected_rows=int(dom_arr.size))
        if minmax_scale:
            proc = minmax_scale_domain_weights(raw, rounding_decimals=rounding_decimals)
        else:
            proc = np.round(raw, rounding_decimals) if rounding_decimals is not None else raw.copy()
        idx = {d: i for i, d in enumerate(dom_arr.tolist())}
        return cls(domains=dom_arr, weights=proc, index=idx)


def compute_protein_embeddings_from_domains(
    protein_ids: Sequence[str],
    protein_domains: Mapping[str, Sequence[str]],
    domain_table: DomainEmbeddingTable,
    *,
    deduplicate_domains: bool = True,
    rounding_decimals: int | None = 12,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Compute protein embeddings as the mean of known domain embeddings (Ibtehaz 2023 Eq. 4).

    Returns ``(embeddings, known_domain_counts, stats)`` where ``embeddings`` has shape
    ``(len(protein_ids), D)`` and proteins without known domains receive an all-zero row.
    """
    pids = _validate_unique_ids(protein_ids, "protein_ids", allow_empty=True)
    dim = int(domain_table.weights.shape[1])
    out = np.zeros((int(pids.size), dim), dtype=np.float64)
    known_counts = np.zeros(int(pids.size), dtype=np.int32)

    no_domains = 0
    only_unknown = 0
    with_known = 0
    total_raw_hits = 0
    total_known_hits = 0

    for row_idx, pid in enumerate(pids.tolist()):
        raw_list = [str(d).strip() for d in protein_domains.get(pid, ()) if str(d).strip() not in ("", "-")]
        if deduplicate_domains:
            seen: set[str] = set()
            doms: list[str] = []
            for d in raw_list:
                if d not in seen:
                    seen.add(d)
                    doms.append(d)
        else:
            doms = raw_list

        total_raw_hits += len(doms)
        if not doms:
            no_domains += 1
            continue

        accum = np.zeros(dim, dtype=np.float64)
        cnt = 0
        for d in doms:
            d_idx = domain_table.index.get(d)
            if d_idx is not None:
                accum += domain_table.weights[d_idx]
                if rounding_decimals is not None:
                    accum = np.round(accum, rounding_decimals)
                cnt += 1

        known_counts[row_idx] = cnt
        total_known_hits += cnt
        if cnt == 0:
            only_unknown += 1
        else:
            with_known += 1
            vec = accum / float(cnt)
            if rounding_decimals is not None:
                vec = np.round(vec, rounding_decimals)
            out[row_idx] = vec

    stats = {
        "proteins": int(pids.size),
        "proteins_with_known_domains": with_known,
        "proteins_without_domains": no_domains,
        "proteins_only_unknown_domains": only_unknown,
        "total_assigned_domains": total_raw_hits,
        "total_known_domains": total_known_hits,
    }
    return out, known_counts, stats


def concat_and_mean_normalize(
    mf_embeddings: np.ndarray,
    bp_embeddings: np.ndarray,
    cc_embeddings: np.ndarray,
) -> np.ndarray:
    """Concatenate ``(D_MF, D_BP, D_CC)`` and apply feature-wise mean normalization (Eq. 7).

    For each feature column ``c`` over ``N >= 2`` proteins with non-zero range, computes
    ``(X[:, c] - mean(X[:, c])) / (max(X[:, c]) - min(X[:, c]))``; for a single protein row
    (``N == 1``), centers the row around its own mean and scales by its peak-to-peak range if positive.
    """
    mf = _validate_float_matrix(mf_embeddings, "mf_embeddings")
    bp = _validate_float_matrix(bp_embeddings, "bp_embeddings", expected_rows=mf.shape[0])
    cc = _validate_float_matrix(cc_embeddings, "cc_embeddings", expected_rows=mf.shape[0])
    cat = np.concatenate([mf, bp, cc], axis=1)
    if cat.shape[0] == 1:
        span = float(cat.max() - cat.min())
        centered = cat - float(cat.mean())
        return centered / span if span > 0.0 else np.zeros_like(cat)
    mean = cat.mean(axis=0, keepdims=True)
    span = cat.max(axis=0, keepdims=True) - cat.min(axis=0, keepdims=True)
    normed = np.zeros_like(cat, dtype=np.float64)
    valid = span > 0.0
    np.divide(cat - mean, span, out=normed, where=valid)
    return normed


# ---------------------------------------------------------------------------
# Safe pickle-free adapters for domain weights, domain hits & released vectors
# ---------------------------------------------------------------------------


def load_domain_weights(
    path: Path,
    *,
    domains_path: Path | None = None,
    minmax_scale: bool = True,
    rounding_decimals: int | None = 12,
    expected_dim: int | None = None,
) -> DomainEmbeddingTable:
    """Load precomputed DomainGO-prob domain embedding weights from pickle-free files.

    Supported formats:
      - ``.npz`` with ``domains`` (or ``domain_ids``) and ``weights`` (or ``domain_embeddings``).
      - ``.npy`` numeric matrix ``(M, D)`` paired with ``domains_path`` (``.txt`` one domain per line
        or ``.json`` list/dict ``{domain: row_index}``).
      - ``.tsv`` or ``.csv`` where column 0 is ``domain_id`` and columns ``1..D`` are floats.
    """
    assert_not_pickled(path)
    suffix = path.suffix.lower()

    if suffix == ".npz":
        with _safe_np_load(path) as z:
            keys = set(z.files)
            d_key = "domains" if "domains" in keys else ("domain_ids" if "domain_ids" in keys else None)
            w_key = (
                "weights"
                if "weights" in keys
                else ("domain_embeddings" if "domain_embeddings" in keys else None)
            )
            if d_key is None or w_key is None:
                raise ValueError(
                    f"{path.name} must contain ('domains' or 'domain_ids') and "
                    "('weights' or 'domain_embeddings')"
                )
            domains = [str(x) for x in z[d_key].tolist()]
            weights = np.asarray(z[w_key], dtype=np.float64)
    elif suffix == ".npy":
        if domains_path is None:
            raise ValueError(f"Loading .npy domain weights from {path.name} requires domains_path")
        assert_not_pickled(domains_path)
        weights = np.asarray(_safe_np_load(path), dtype=np.float64)
        domains = _read_id_list_or_mapper(domains_path, expected_len=weights.shape[0])
    elif suffix in (".tsv", ".csv", ".txt"):
        delim = "," if suffix == ".csv" else "\t"
        domains, weights = _read_delimited_vector_table(path, delimiter=delim, companion_ids=None)
    else:
        raise ValueError(f"Unsupported domain weights format for {path.name}")

    if expected_dim is not None and weights.ndim == 2 and weights.shape[1] != expected_dim:
        raise ValueError(
            f"Domain weights dimension {weights.shape[1]} != configured embedding_dim={expected_dim}"
        )
    return DomainEmbeddingTable.create(
        domains,
        weights,
        minmax_scale=minmax_scale,
        rounding_decimals=rounding_decimals,
    )


def _read_id_list_or_mapper(path: Path, *, expected_len: int | None = None) -> list[str]:
    assert_not_pickled(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            ids = [str(x).strip() for x in payload]
        elif isinstance(payload, dict):
            # Support upstream-style mapper dict {domain_or_protein: int_index} exported as JSON
            pairs = sorted(((int(idx), str(key).strip()) for key, idx in payload.items()), key=lambda t: t[0])
            if [idx for idx, _ in pairs] != list(range(len(pairs))):
                raise ValueError(f"JSON mapper indices in {path.name} must be contiguous 0..N-1")
            ids = [key for _, key in pairs]
        else:
            raise ValueError(f"JSON ID file {path.name} must be a list or {{id: index}} object")
    else:
        ids = [
            _strip_uniprot_pipe(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if expected_len is not None and len(ids) != expected_len:
        raise ValueError(f"ID count {len(ids)} in {path.name} != matrix rows {expected_len}")
    return ids


def _is_float_token(token: str) -> bool:
    try:
        val = float(token)
        return bool(np.isfinite(val))
    except ValueError:
        return False


def _read_delimited_vector_table(
    path: Path,
    *,
    delimiter: str,
    companion_ids: Sequence[str] | None,
) -> tuple[list[str], np.ndarray]:
    ids: list[str] = []
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        first_checked = False
        has_inline_id = companion_ids is None
        for line_no, raw_row in enumerate(reader, start=1):
            if not raw_row or (len(raw_row) == 1 and not raw_row[0].strip()):
                continue
            if raw_row[0].lstrip().startswith("#"):
                continue
            cells = [c.strip() for c in raw_row]
            if not first_checked:
                first_checked = True
                if companion_ids is None:
                    if len(cells) < 2:
                        raise ValueError(f"Expected ID + >=1 float columns in {path.name}:{line_no}")
                    # Detect optional header row if column 1 is non-numeric
                    if not _is_float_token(cells[1]):
                        continue
                else:
                    if not _is_float_token(cells[0]):
                        if len(cells) >= 2 and _is_float_token(cells[1]):
                            has_inline_id = True
                        else:
                            continue
                    else:
                        has_inline_id = False

            if has_inline_id:
                if len(cells) < 2:
                    raise ValueError(f"Malformed vector row at {path.name}:{line_no}")
                ids.append(_strip_uniprot_pipe(cells[0]))
                vec_tokens = cells[1:]
            else:
                vec_tokens = cells

            try:
                vec = [float(x) for x in vec_tokens]
            except ValueError as exc:
                raise ValueError(f"Non-numeric feature value at {path.name}:{line_no}") from exc
            rows.append(vec)

    if not rows:
        raise ValueError(f"No feature vectors found in {path.name}")
    width = len(rows[0])
    if width < 1 or any(len(r) != width for r in rows):
        raise ValueError(f"Inconsistent vector dimensionality across rows in {path.name}")
    mat = _validate_float_matrix(np.asarray(rows, dtype=np.float64), path.name)

    if not has_inline_id:
        assert companion_ids is not None
        if len(companion_ids) != mat.shape[0]:
            raise ValueError(
                f"Companion ID list length {len(companion_ids)} != {mat.shape[0]} rows in {path.name}"
            )
        ids = [_strip_uniprot_pipe(str(x)) for x in companion_ids]
    elif companion_ids is not None and [_strip_uniprot_pipe(str(x)) for x in companion_ids] != ids:
        raise ValueError(f"Inline IDs in {path.name} do not match companion ID list")

    _validate_unique_ids(ids, f"{path.name} IDs")
    return ids, mat


def load_released_feature_vectors(
    path: Path,
    *,
    aspect: str,
    ids_path: Path | None = None,
    slice_mode: str = "auto",
    expected_dim: int | None = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Safe pickle-free adapter for reading authors' released or exported feature vectors.

    Refuses all untrusted pickle files (``.p``, ``.pkl``, ``.pickle``, ``.pt``, ``.pth``, raw pickle
    streams, or object-dtype NumPy archives). Supports:
      1. Pickle-free ``.npz`` with ``ids`` (or ``proteins``) and either an aspect array (``mf``,
         ``bp``, ``cc``) or ``embeddings`` / ``vectors`` (256-d single-aspect or 768-d concatenated
         ``[MF, BP, CC]`` PROBE vectors).
      2. Pickle-free ``.npy`` float matrix ``(N, D)`` paired with ``ids_path`` (``.txt`` or ``.json``).
      3. Delimited ``.csv`` or ``.tsv`` feature tables (with inline column-0 protein IDs or paired
         with ``ids_path``, e.g. PROBE benchmark feature tables).
    """
    asp = normalize_aspect(aspect)
    if slice_mode not in ("auto", "aspect", "full"):
        raise ValueError("slice_mode must be 'auto', 'aspect', or 'full'")
    assert_not_pickled(path)
    companion = _read_id_list_or_mapper(ids_path) if ids_path is not None else None
    suffix = path.suffix.lower()

    selected_aspect_array = False
    if suffix == ".npz":
        with _safe_np_load(path) as z:
            keys = set(z.files)
            id_key = "ids" if "ids" in keys else ("proteins" if "proteins" in keys else None)
            if id_key is not None:
                raw_ids = [_strip_uniprot_pipe(str(x)) for x in z[id_key].tolist()]
            elif companion is not None:
                raw_ids = companion
            else:
                raise ValueError(f"{path.name} is missing 'ids'/'proteins' and no ids_path was given")

            if asp in keys:
                mat = np.asarray(z[asp], dtype=np.float64)
                selected_aspect_array = True
            elif asp.upper() in keys:
                mat = np.asarray(z[asp.upper()], dtype=np.float64)
                selected_aspect_array = True
            elif "embeddings" in keys:
                mat = np.asarray(z["embeddings"], dtype=np.float64)
            elif "vectors" in keys:
                mat = np.asarray(z["vectors"], dtype=np.float64)
            else:
                raise ValueError(f"{path.name} must contain '{asp}', 'embeddings', or 'vectors' array")
    elif suffix == ".npy":
        if companion is None:
            raise ValueError(f"Loading .npy feature vectors from {path.name} requires ids_path")
        mat = np.asarray(_safe_np_load(path), dtype=np.float64)
        raw_ids = companion
    elif suffix in (".csv", ".tsv", ".txt"):
        delim = "," if suffix == ".csv" else "\t"
        raw_ids, mat = _read_delimited_vector_table(path, delimiter=delim, companion_ids=companion)
    else:
        raise ValueError(f"Unsupported feature vector file format: {path.name}")

    ids_arr = _validate_unique_ids(raw_ids, f"{path.name} protein IDs")
    mat = _validate_float_matrix(mat, f"{path.name} vectors", expected_rows=int(ids_arr.size))

    if not selected_aspect_array:
        if slice_mode == "aspect":
            if mat.shape[1] != 768:
                raise ValueError(
                    f"slice_mode='aspect' expects 768-d concatenated [MF, BP, CC] vectors, "
                    f"got {mat.shape[1]}-d in {path.name}"
                )
            lo, hi = ASPECT_SLICE_OFFSETS[asp]
            mat = mat[:, lo:hi]
        elif slice_mode == "auto" and mat.shape[1] == 768 and expected_dim == 256:
            lo, hi = ASPECT_SLICE_OFFSETS[asp]
            mat = mat[:, lo:hi]

    if expected_dim is not None and slice_mode != "full" and mat.shape[1] != expected_dim:
        raise ValueError(f"Feature vector dimension {mat.shape[1]} in {path.name} != expected {expected_dim}")
    return ids_arr, mat


def load_domain_hits(path: Path) -> dict[str, list[str]]:
    """Parse precomputed protein -> InterPro domain assignments from TSV, CSV, JSON, or NPZ.

    Supported layouts:
      - Standard InterProScan TSV (``>= 12`` tab-separated columns: protein ID in col 0,
        InterPro accession ``IPR...`` in col 11, ``'-'`` ignored, matching upstream ``parse_domains``).
      - 2-column TSV/CSV ``protein_id<TAB>domain_id`` (or ``;`` / ``,`` separated domain list in col 1),
        with optional header row.
      - JSON mapping ``{protein_id: [domain_id, ...]}``.
      - Pickle-free NPZ with ``proteins`` (or ``domain_hit_proteins``) and ``domains`` (or
        ``domain_hit_domains``) parallel edge arrays.
    """
    assert_not_pickled(path)
    suffix = path.suffix.lower()
    hits: dict[str, list[str]] = {}

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path.name} must contain a JSON object mapping protein_id -> [domains]")
        for raw_pid, dom_list in payload.items():
            pid = _strip_uniprot_pipe(str(raw_pid))
            if not pid:
                raise ValueError(f"Empty protein ID in {path.name}")
            if not isinstance(dom_list, list):
                raise ValueError(f"Domain entry for {pid!r} in {path.name} must be a list")
            hits[pid] = [str(d).strip() for d in dom_list if str(d).strip() not in ("", "-")]
        return hits

    if suffix == ".npz":
        with _safe_np_load(path) as z:
            keys = set(z.files)
            p_key = "domain_hit_proteins" if "domain_hit_proteins" in keys else "proteins"
            d_key = "domain_hit_domains" if "domain_hit_domains" in keys else "domains"
            if p_key not in keys or d_key not in keys:
                raise ValueError(f"{path.name} must contain ({p_key!r}, {d_key!r}) arrays")
            p_arr = np.asarray(z[p_key], dtype=str)
            d_arr = np.asarray(z[d_key], dtype=str)
            if p_arr.ndim != 1 or d_arr.ndim != 1 or p_arr.size != d_arr.size:
                raise ValueError(f"Domain hit edge arrays in {path.name} must be 1-D of equal length")
            for raw_p, raw_d in zip(p_arr.tolist(), d_arr.tolist()):
                pid = _strip_uniprot_pipe(raw_p)
                dom = raw_d.strip()
                if not pid:
                    raise ValueError(f"Empty protein ID in {path.name}")
                hits.setdefault(pid, [])
                if dom and dom != "-":
                    hits[pid].append(dom)
        return hits

    delim = "," if suffix == ".csv" else "\t"
    with path.open("r", encoding="utf-8", newline="") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = [c.strip() for c in raw_line.rstrip("\r\n").split(delim)]
            if len(parts) >= 12 and delim == "\t":
                # Standard InterProScan 5 TSV output: col 0 = protein ID, col 11 = InterPro accession
                pid = _strip_uniprot_pipe(parts[0])
                ipr = parts[11]
                if not pid:
                    raise ValueError(f"Empty protein ID at {path.name}:{line_no}")
                hits.setdefault(pid, [])
                if ipr and ipr != "-":
                    hits[pid].append(ipr)
            elif len(parts) >= 2:
                if line_no == 1 and parts[0].lower() in ("protein", "protein_id", "proteins", "id", "query"):
                    continue
                pid = _strip_uniprot_pipe(parts[0])
                if not pid:
                    raise ValueError(f"Empty protein ID at {path.name}:{line_no}")
                hits.setdefault(pid, [])
                raw_dom_field = parts[1]
                if raw_dom_field and raw_dom_field != "-":
                    sep = (
                        ";"
                        if ";" in raw_dom_field
                        else ("," if (delim != "," and "," in raw_dom_field) else None)
                    )
                    tokens = raw_dom_field.split(sep) if sep else [raw_dom_field]
                    for tok in tokens:
                        t = tok.strip()
                        if t and t != "-":
                            hits[pid].append(t)
            else:
                raise ValueError(f"Expected >=2 columns or 12-col InterProScan row at {path.name}:{line_no}")
    return hits


# ---------------------------------------------------------------------------
# Domain-PFP Weighted KNN & Optional BLAST / PPI Ensembling (Eqs. 5, 8-10)
# ---------------------------------------------------------------------------


class WeightedDomainKNN:
    """Domain-PFP weighted Euclidean K-Nearest Neighbors multi-label GO predictor."""

    def __init__(
        self,
        *,
        k_neighbors: int = 1000,
        weighting: str = "inverse_distance",
        zero_distance_weight: float = 1000.0,
        tie_policy: str = "exact_k",
        batch_size: int = 512,
    ) -> None:
        if isinstance(k_neighbors, bool) or not isinstance(k_neighbors, int) or k_neighbors < 1:
            raise ValueError("k_neighbors must be a positive integer")
        if weighting not in (
            "inverse_distance",
            "inverse_squared_distance",
            "uniform",
            "paper_eq5_literal",
        ):
            raise ValueError(f"Unsupported KNN weighting {weighting!r}")
        if not np.isfinite(zero_distance_weight) or zero_distance_weight <= 0.0:
            raise ValueError("zero_distance_weight must be a finite positive float")
        if tie_policy not in ("exact_k", "include_ties", "upstream"):
            raise ValueError("tie_policy must be exact_k, include_ties or upstream")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        self.k_neighbors = int(k_neighbors)
        self.weighting = weighting
        self.zero_distance_weight = float(zero_distance_weight)
        self.tie_policy = tie_policy
        self.batch_size = int(batch_size)

        self.train_ids_: np.ndarray | None = None
        self.train_embeddings_: np.ndarray | None = None
        self.terms_: np.ndarray | None = None
        self.train_labels_: sp.csr_matrix | None = None

    def fit(
        self,
        train_ids: Sequence[str],
        train_embeddings: np.ndarray,
        train_labels: np.ndarray | sp.spmatrix,
        terms: Sequence[str],
    ) -> WeightedDomainKNN:
        """Fit the KNN reference index over training embeddings and GO annotations."""
        check_training_allowed()
        t_ids = _validate_unique_ids(train_ids, "train_ids")
        term_arr = _validate_unique_ids(terms, "terms")
        x_train = _validate_float_matrix(
            train_embeddings,
            "train_embeddings",
            expected_rows=int(t_ids.size),
        )
        y_train = _validate_binary_labels(
            train_labels,
            "train_labels",
            n_rows=int(t_ids.size),
            n_cols=int(term_arr.size),
        )
        self.train_ids_ = t_ids
        self.train_embeddings_ = x_train
        self.terms_ = term_arr
        self.train_labels_ = y_train
        return self

    def save_npz(self, path: Path) -> None:
        """Persist fitted KNN reference index to a pickle-free ``.npz`` archive."""
        if (
            self.train_ids_ is None
            or self.train_embeddings_ is None
            or self.terms_ is None
            or self.train_labels_ is None
        ):
            raise RuntimeError("WeightedDomainKNN must be fitted before saving")
        np.savez_compressed(
            path,
            train_ids=np.asarray(self.train_ids_, dtype=str),
            train_embeddings=self.train_embeddings_.astype(np.float64),
            terms=np.asarray(self.terms_, dtype=str),
            train_labels_data=self.train_labels_.data.astype(np.float32),
            train_labels_indices=self.train_labels_.indices.astype(np.int32),
            train_labels_indptr=self.train_labels_.indptr.astype(np.int32),
            train_labels_shape=np.asarray(self.train_labels_.shape, dtype=np.int64),
        )

    @classmethod
    def load_npz(
        cls,
        path: Path,
        *,
        k_neighbors: int,
        weighting: str = "inverse_distance",
        zero_distance_weight: float = 1000.0,
        tie_policy: str = "exact_k",
        batch_size: int = 512,
    ) -> WeightedDomainKNN:
        """Load a pre-fitted pickle-free KNN index without fitting (safe under PROTFUNC_NO_TRAIN)."""
        with _safe_np_load(path) as z:
            keys = set(z.files)
            required = {
                "train_ids",
                "train_embeddings",
                "terms",
                "train_labels_data",
                "train_labels_indices",
                "train_labels_indptr",
                "train_labels_shape",
            }
            missing = sorted(required - keys)
            if missing:
                raise ValueError(f"Pretrained KNN archive {path.name} missing array(s): {missing}")
            t_ids = _validate_unique_ids(z["train_ids"].tolist(), "pretrained train_ids")
            terms = _validate_unique_ids(z["terms"].tolist(), "pretrained terms")
            x_train = _validate_float_matrix(
                z["train_embeddings"],
                "pretrained train_embeddings",
                expected_rows=int(t_ids.size),
            )
            shape_arr = np.asarray(z["train_labels_shape"], dtype=np.int64).reshape(-1)
            if shape_arr.size != 2:
                raise ValueError("pretrained train_labels_shape must have length 2")
            csr = sp.csr_matrix(
                (
                    np.asarray(z["train_labels_data"], dtype=np.float32),
                    np.asarray(z["train_labels_indices"], dtype=np.int32),
                    np.asarray(z["train_labels_indptr"], dtype=np.int32),
                ),
                shape=(int(shape_arr[0]), int(shape_arr[1])),
            )
            y_train = _validate_binary_labels(
                csr,
                "pretrained train_labels",
                n_rows=int(t_ids.size),
                n_cols=int(terms.size),
            )

        model = cls(
            k_neighbors=k_neighbors,
            weighting=weighting,
            zero_distance_weight=zero_distance_weight,
            tie_policy=tie_policy,
            batch_size=batch_size,
        )
        model.train_ids_ = t_ids
        model.train_embeddings_ = x_train
        model.terms_ = terms
        model.train_labels_ = y_train
        return model

    def _distances_to_weights(self, dists: np.ndarray) -> np.ndarray:
        if self.weighting == "inverse_distance":
            weights = np.empty_like(dists, dtype=np.float64)
            zero_mask = dists <= 0.0
            weights[zero_mask] = self.zero_distance_weight
            weights[~zero_mask] = 1.0 / dists[~zero_mask]
            return weights
        if self.weighting == "inverse_squared_distance":
            weights = np.empty_like(dists, dtype=np.float64)
            zero_mask = dists <= 0.0
            weights[zero_mask] = self.zero_distance_weight
            weights[~zero_mask] = 1.0 / np.square(dists[~zero_mask])
            return weights
        if self.weighting == "uniform":
            return np.ones_like(dists, dtype=np.float64)
        # paper_eq5_literal
        return np.square(dists)

    def predict_scores(
        self,
        query_embeddings: np.ndarray,
        *,
        zero_score_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict ``(N_query, N_terms)`` GO confidence scores in ``[0, 1]``."""
        if self.train_embeddings_ is None or self.train_labels_ is None or self.terms_ is None:
            raise RuntimeError("WeightedDomainKNN is not fitted")

        x_train = self.train_embeddings_
        y_train = self.train_labels_
        n_train, dim = x_train.shape
        n_terms = int(self.terms_.size)

        x_query = _validate_float_matrix(
            query_embeddings,
            "query_embeddings",
            expected_cols=dim,
            allow_zero_rows=True,
        )
        n_query = x_query.shape[0]
        if n_query == 0:
            return np.zeros((0, n_terms), dtype=np.float32)

        if zero_score_mask is not None:
            mask_arr = np.asarray(zero_score_mask, dtype=bool)
            if mask_arr.shape != (n_query,):
                raise ValueError(f"zero_score_mask shape {mask_arr.shape} != ({n_query},)")
        else:
            mask_arr = None

        k_eff = min(self.k_neighbors + (self.tie_policy == "upstream"), n_train)
        scores = np.zeros((n_query, n_terms), dtype=np.float32)
        train_sq = np.sum(np.square(x_train), axis=1)

        for start in range(0, n_query, self.batch_size):
            stop = min(start + self.batch_size, n_query)
            q_chunk = x_query[start:stop]
            # Exact Euclidean distances: refine near-zero/small distances carefully
            q_sq = np.sum(np.square(q_chunk), axis=1, keepdims=True)
            sq_dists = q_sq + train_sq[None, :] - 2.0 * (q_chunk @ x_train.T)
            np.maximum(sq_dists, 0.0, out=sq_dists)
            dists = np.sqrt(sq_dists)

            # Recompute exact norm for very small entries where catastrophic cancellation can occur
            tiny_q, tiny_t = np.nonzero(dists < 1e-6)
            if tiny_q.size > 0:
                diff = q_chunk[tiny_q] - x_train[tiny_t]
                dists[tiny_q, tiny_t] = np.linalg.norm(diff, axis=1)

            if self.tie_policy == "exact_k":
                # Deterministic tie-breaking by training index via stable mergesort when needed
                if k_eff == n_train:
                    top_idx = np.broadcast_to(np.arange(n_train, dtype=np.int64), (stop - start, n_train))
                else:
                    order = np.argsort(dists, axis=1, kind="mergesort")
                    top_idx = order[:, :k_eff]
                top_dists = np.take_along_axis(dists, top_idx, axis=1)
                w = self._distances_to_weights(top_dists)
                denom = w.sum(axis=1)
                # Build sparse (chunk, n_train) weight matrix for fast CSR matmul
                rows = np.repeat(np.arange(stop - start, dtype=np.int32), k_eff)
                cols = top_idx.reshape(-1).astype(np.int32)
                vals = w.reshape(-1)
                w_csr = sp.csr_matrix((vals, (rows, cols)), shape=(stop - start, n_train))
                numer = (w_csr @ y_train).toarray()
                valid = denom > 0.0
                chunk_scores = np.zeros((stop - start, n_terms), dtype=np.float64)
                chunk_scores[valid] = numer[valid] / denom[valid, None]
                scores[start:stop] = chunk_scores.astype(np.float32)
            else:
                # include_ties: include all neighbors j with dists[i, j] <= k_eff-th sorted distance
                part = np.partition(dists, k_eff - 1, axis=1)[:, k_eff - 1]
                row_idx_list: list[np.ndarray] = []
                col_idx_list: list[np.ndarray] = []
                val_list: list[np.ndarray] = []
                denoms = np.zeros(stop - start, dtype=np.float64)
                for local_i in range(stop - start):
                    nbrs = np.flatnonzero(dists[local_i] <= part[local_i])
                    w_i = self._distances_to_weights(dists[local_i, nbrs])
                    denoms[local_i] = float(w_i.sum())
                    row_idx_list.append(np.full(nbrs.size, local_i, dtype=np.int32))
                    col_idx_list.append(nbrs.astype(np.int32))
                    val_list.append(w_i)
                w_csr = sp.csr_matrix(
                    (
                        np.concatenate(val_list),
                        (np.concatenate(row_idx_list), np.concatenate(col_idx_list)),
                    ),
                    shape=(stop - start, n_train),
                )
                numer = (w_csr @ y_train).toarray()
                valid = denoms > 0.0
                chunk_scores = np.zeros((stop - start, n_terms), dtype=np.float64)
                chunk_scores[valid] = numer[valid] / denoms[valid, None]
                scores[start:stop] = chunk_scores.astype(np.float32)

        if mask_arr is not None and np.any(mask_arr):
            scores[mask_arr] = 0.0
        return np.clip(scores, 0.0, 1.0)


def _score_weighted_neighbor_transfer(
    query_ids: Sequence[str],
    train_ids: Sequence[str],
    train_labels: sp.csr_matrix,
    edges: Sequence[tuple[str, str, float]],
    *,
    aggregation: str = "sum",
    exclude_self: bool = False,
    weight_label: str = "weight",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Eq. 8 (BLAST bitscore) or Eq. 9 (PPI edge weight) normalized transfer scores."""
    q_arr = _validate_unique_ids(query_ids, "query_ids", allow_empty=True)
    t_arr = _validate_unique_ids(train_ids, "train_ids")
    n_q = int(q_arr.size)
    n_t = int(t_arr.size)
    n_terms = int(train_labels.shape[1])
    if n_q == 0:
        return np.zeros((0, n_terms), dtype=np.float32), np.zeros(0, dtype=bool)

    q_index = {q: i for i, q in enumerate(q_arr.tolist())}
    t_index = {t: i for i, t in enumerate(t_arr.tolist())}

    pair_weights: dict[tuple[int, int], float] = {}
    for raw_q, raw_t, raw_w in edges:
        q = _strip_uniprot_pipe(str(raw_q))
        t = _strip_uniprot_pipe(str(raw_t))
        w = float(raw_w)
        if not np.isfinite(w) or w < 0.0:
            raise ValueError(f"{weight_label} must be finite and >= 0, got {raw_w!r}")
        if w == 0.0 or (exclude_self and q == t):
            continue
        qi = q_index.get(q)
        ti = t_index.get(t)
        if qi is None or ti is None:
            continue
        key = (qi, ti)
        if aggregation == "max":
            if w > pair_weights.get(key, 0.0):
                pair_weights[key] = w
        else:
            pair_weights[key] = pair_weights.get(key, 0.0) + w

    if not pair_weights:
        return np.zeros((n_q, n_terms), dtype=np.float32), np.zeros(n_q, dtype=bool)

    rows = np.fromiter((k[0] for k in pair_weights), dtype=np.int32, count=len(pair_weights))
    cols = np.fromiter((k[1] for k in pair_weights), dtype=np.int32, count=len(pair_weights))
    vals = np.fromiter(pair_weights.values(), dtype=np.float64, count=len(pair_weights))

    w_csr = sp.csr_matrix((vals, (rows, cols)), shape=(n_q, n_t))
    denom = np.asarray(w_csr.sum(axis=1)).reshape(-1)
    has_match = denom > 0.0
    numer = (w_csr @ train_labels).toarray()
    out = np.zeros((n_q, n_terms), dtype=np.float64)
    out[has_match] = numer[has_match] / denom[has_match, None]
    return np.clip(out.astype(np.float32), 0.0, 1.0), has_match


def score_blast_transfer(
    query_ids: Sequence[str],
    train_ids: Sequence[str],
    train_labels: sp.csr_matrix,
    blast_hits: Sequence[tuple[str, str, float]],
    *,
    hsp_aggregation: str = "sum",
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DIAMOND/BLAST bit-score weighted GO scores ``S_B`` and indicator ``I_B`` (Eq. 8)."""
    if hsp_aggregation not in ("sum", "max"):
        raise ValueError("hsp_aggregation must be 'sum' or 'max'")
    return _score_weighted_neighbor_transfer(
        query_ids,
        train_ids,
        train_labels,
        blast_hits,
        aggregation=hsp_aggregation,
        exclude_self=exclude_self,
        weight_label="blast_bitscore",
    )


def score_ppi_transfer(
    query_ids: Sequence[str],
    train_ids: Sequence[str],
    train_labels: sp.csr_matrix,
    ppi_edges: Sequence[tuple[str, str, float]],
    *,
    aggregation: str = "max",
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute STRING PPI edge-weight GO scores ``S_N`` and indicator ``I_N`` (Eq. 9)."""
    if aggregation not in ("sum", "max"):
        raise ValueError("aggregation must be 'sum' or 'max'")
    return _score_weighted_neighbor_transfer(
        query_ids,
        train_ids,
        train_labels,
        ppi_edges,
        aggregation=aggregation,
        exclude_self=exclude_self,
        weight_label="ppi_weight",
    )


def combine_modality_scores(
    domain_scores: np.ndarray,
    *,
    blast_scores: np.ndarray | None = None,
    has_blast: np.ndarray | None = None,
    ppi_scores: np.ndarray | None = None,
    has_ppi: np.ndarray | None = None,
    domain_weight: float = 1.0,
    blast_weight: float = 1.0,
    ppi_weight: float = 1.0,
) -> np.ndarray:
    """Combine ``S_D``, ``S_B``, and ``S_N`` using adaptive weighted mean (Ibtehaz 2023 Eq. 10)."""
    s_d = _validate_float_matrix(domain_scores, "domain_scores", allow_zero_rows=True)
    n_q, n_terms = s_d.shape
    w_d = float(domain_weight)
    w_b = float(blast_weight)
    w_n = float(ppi_weight)
    numer = w_d * s_d.copy()
    denom = np.full(n_q, w_d, dtype=np.float64)

    if blast_scores is not None:
        if has_blast is None:
            raise ValueError("has_blast indicator array required when blast_scores is provided")
        s_b = _validate_float_matrix(
            blast_scores, "blast_scores", expected_rows=n_q, expected_cols=n_terms, allow_zero_rows=True
        )
        i_b = np.asarray(has_blast, dtype=bool)
        if i_b.shape != (n_q,):
            raise ValueError(f"has_blast shape {i_b.shape} != ({n_q},)")
        numer[i_b] += w_b * s_b[i_b]
        denom[i_b] += w_b

    if ppi_scores is not None:
        if has_ppi is None:
            raise ValueError("has_ppi indicator array required when ppi_scores is provided")
        s_n = _validate_float_matrix(
            ppi_scores, "ppi_scores", expected_rows=n_q, expected_cols=n_terms, allow_zero_rows=True
        )
        i_n = np.asarray(has_ppi, dtype=bool)
        if i_n.shape != (n_q,):
            raise ValueError(f"has_ppi shape {i_n.shape} != ({n_q},)")
        numer[i_n] += w_n * s_n[i_n]
        denom[i_n] += w_n

    combined = numer / denom[:, None]
    return np.clip(combined.astype(np.float32), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Evaluation metrics (Eqs. 14-17: protein-centric Fmax & trapezoidal AUPR)
# ---------------------------------------------------------------------------


def evaluate_predictions(
    scores: np.ndarray,
    truth: np.ndarray | sp.spmatrix,
    *,
    num_thresholds: int = 101,
) -> dict[str, float]:
    """Compute protein-centric ``fmax``, ``best_threshold``, and ``aupr`` (Eqs. 14–17)."""
    s = _validate_float_matrix(scores, "scores", allow_zero_rows=True)
    y_csr = _validate_binary_labels(truth, "truth", n_rows=s.shape[0], n_cols=s.shape[1])
    y = y_csr.toarray() > 0.0

    pos_per_protein = y.sum(axis=1)
    keep = pos_per_protein > 0
    if not np.any(keep):
        return {"fmax": 0.0, "best_threshold": 0.0, "aupr": 0.0, "evaluated_proteins": 0.0}

    s_eval = s[keep]
    y_eval = y[keep]
    pos_counts = pos_per_protein[keep].astype(np.float64)
    n_total = float(s_eval.shape[0])

    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    precisions = np.zeros(num_thresholds, dtype=np.float64)
    recalls = np.zeros(num_thresholds, dtype=np.float64)
    f1s = np.zeros(num_thresholds, dtype=np.float64)

    for idx, tau in enumerate(thresholds):
        pred = s_eval >= tau
        pred_counts = pred.sum(axis=1)
        tp = (pred & y_eval).sum(axis=1).astype(np.float64)
        rc = float(np.sum(tp / pos_counts) / n_total)
        active = pred_counts > 0
        h_tau = int(np.sum(active))
        pr = float(np.sum(tp[active] / pred_counts[active]) / float(h_tau)) if h_tau > 0 else 0.0
        precisions[idx] = pr
        recalls[idx] = rc
        f1s[idx] = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0

    best_idx = int(np.argmax(f1s))
    # Sort by increasing recall for non-negative trapezoidal PR area
    order = np.argsort(recalls, kind="mergesort")
    r_sorted = recalls[order]
    p_sorted = precisions[order]
    aupr = (
        float(np.trapezoid(p_sorted, r_sorted))
        if hasattr(np, "trapezoid")
        else float(np.trapz(p_sorted, r_sorted))
    )
    return {
        "fmax": round(float(f1s[best_idx]), 6),
        "best_threshold": round(float(thresholds[best_idx]), 6),
        "aupr": round(max(0.0, min(1.0, aupr)), 6),
        "evaluated_proteins": float(int(n_total)),
    }


# ---------------------------------------------------------------------------
# Root directory input resolution & dataset loading
# ---------------------------------------------------------------------------


def _first_existing(root: Path, candidates: Sequence[str]) -> Path | None:
    for rel in candidates:
        p = root / rel
        if p.is_file():
            return p
    return None


def _reject_any_pickled_candidates(root: Path, aspect: str) -> None:
    """Detect and reject upstream-named ``.p`` / ``.pkl`` files if placed in ``root``."""
    suspect_names = (
        f"knn_netgo_{aspect}.p",
        f"domain_mapper_netgo_{aspect}.p",
        f"go_mapper_netgo_{aspect}.p",
        f"domain_mapper_swissprot_{aspect}.p",
        f"go_mapper_swissprot_{aspect}.p",
        f"{aspect}_train_data.pkl",
        f"{aspect}_test_data.pkl",
        "emb.p",
        "embeddings.pkl",
        "inputs.pkl",
    )
    for name in suspect_names:
        p = root / name
        if p.is_file():
            assert_not_pickled(p)


def _extract_labels_from_npz(
    z: Any,
    prefix: str,
    *,
    n_rows: int,
    n_cols: int,
) -> sp.csr_matrix | None:
    keys = set(z.files)
    if prefix in keys:
        return _validate_binary_labels(z[prefix], prefix, n_rows=n_rows, n_cols=n_cols)
    sparse_keys = {f"{prefix}_data", f"{prefix}_indices", f"{prefix}_indptr"}
    if sparse_keys <= keys:
        shape = (
            tuple(int(x) for x in np.asarray(z[f"{prefix}_shape"]).reshape(-1).tolist())
            if f"{prefix}_shape" in keys
            else (n_rows, n_cols)
        )
        csr = sp.csr_matrix(
            (
                np.asarray(z[f"{prefix}_data"], dtype=np.float32),
                np.asarray(z[f"{prefix}_indices"], dtype=np.int32),
                np.asarray(z[f"{prefix}_indptr"], dtype=np.int32),
            ),
            shape=shape,
        )
        return _validate_binary_labels(csr, prefix, n_rows=n_rows, n_cols=n_cols)
    return None


def _load_blast_edges(root: Path, aspect: str, inline_npz: Path | None) -> list[tuple[str, str, float]]:
    if inline_npz is not None:
        with _safe_np_load(inline_npz) as z:
            keys = set(z.files)
            if {"blast_query", "blast_target", "blast_bitscore"} <= keys:
                q = np.asarray(z["blast_query"], dtype=str).tolist()
                t = np.asarray(z["blast_target"], dtype=str).tolist()
                b = np.asarray(z["blast_bitscore"], dtype=np.float64).tolist()
                if not (len(q) == len(t) == len(b)):
                    raise ValueError("blast_query, blast_target, blast_bitscore must have equal length")
                return list(zip(q, t, b))

    path = _first_existing(
        root,
        (
            f"{aspect}_blast_hits.tsv",
            f"{aspect}_diamond.res",
            f"{aspect}_hits.tsv",
            "blast_hits.tsv",
            "diamond.tab",
        ),
    )
    if path is None:
        raise FileNotFoundError(
            f"use_blast=True requires {aspect}_blast_hits.tsv (or blast_hits.tsv / inline blast_* arrays)"
        )
    assert_not_pickled(path)
    edges: list[tuple[str, str, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = [c.strip() for c in s.split("\t")]
            if line_no == 1 and parts[0].lower() in ("query", "qseqid", "protein1"):
                continue
            if len(parts) in (3, 4):
                # Upstream Domain-PFP 4-col format: qseqid sseqid bitscore pident (or 3-col q t bitscore)
                bitscore = float(parts[2])
            elif len(parts) >= 12:
                # Standard BLAST/DIAMOND 12-col outfmt 6: bitscore in column 12 (index 11)
                bitscore = float(parts[11])
            else:
                raise ValueError(f"Expected 3, 4, or >=12 tab columns in {path.name}:{line_no}")
            edges.append((parts[0], parts[1], bitscore))
    return edges


def _load_ppi_edges(root: Path, aspect: str, inline_npz: Path | None) -> list[tuple[str, str, float]]:
    if inline_npz is not None:
        with _safe_np_load(inline_npz) as z:
            keys = set(z.files)
            if {"ppi_source", "ppi_target", "ppi_weight"} <= keys:
                u = np.asarray(z["ppi_source"], dtype=str).tolist()
                v = np.asarray(z["ppi_target"], dtype=str).tolist()
                w = np.asarray(z["ppi_weight"], dtype=np.float64).tolist()
                if not (len(u) == len(v) == len(w)):
                    raise ValueError("ppi_source, ppi_target, ppi_weight must have equal length")
                return list(zip(u, v, w))

    path = _first_existing(
        root,
        (
            f"{aspect}_ppi_edges.tsv",
            f"{aspect}_ppi_scores.tsv",
            "ppi_scores.tsv",
            "ppi_edges.tsv",
        ),
    )
    if path is None:
        raise FileNotFoundError(
            f"use_ppi=True requires {aspect}_ppi_edges.tsv (or ppi_scores.tsv / inline ppi_* arrays)"
        )
    assert_not_pickled(path)
    edges: list[tuple[str, str, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = [c.strip() for c in s.split("\t")]
            if line_no == 1 and parts[0].lower() in ("protein1", "source", "u", "query"):
                continue
            if len(parts) < 3:
                raise ValueError(f"Expected 3 tab-separated columns in {path.name}:{line_no}")
            edges.append((parts[0], parts[1], float(parts[2])))
    return edges


@dataclass
class PreparedDataset:
    """Validated inputs ready for Domain-PFP KNN fitting or inference."""

    feature_source: str
    train_ids: np.ndarray | None
    train_embeddings: np.ndarray | None
    train_labels: sp.csr_matrix | None
    test_ids: np.ndarray
    test_embeddings: np.ndarray
    terms: np.ndarray | None
    truth: sp.csr_matrix | None
    zero_query_mask: np.ndarray
    domain_stats: dict[str, Any] | None
    inline_npz: Path | None


def _load_split_labels_npz(
    root: Path, aspect: str
) -> tuple[
    np.ndarray | None,
    sp.csr_matrix | None,
    np.ndarray,
    np.ndarray | None,
    sp.csr_matrix | None,
    Path,
]:
    path = _first_existing(
        root,
        (
            f"{aspect}_inputs.npz",
            "inputs.npz",
            f"{aspect}_labels.npz",
            "labels.npz",
        ),
    )
    if path is None:
        raise FileNotFoundError(
            f"Missing input/label archive in {root}: expected {aspect}_inputs.npz or {aspect}_labels.npz"
        )
    with _safe_np_load(path) as z:
        keys = set(z.files)
        q_key = "test_ids" if "test_ids" in keys else ("query_ids" if "query_ids" in keys else None)
        if q_key is None:
            raise ValueError(f"{path.name} must contain 'test_ids' (or 'query_ids')")
        test_ids = _validate_unique_ids(z[q_key].tolist(), "test_ids", allow_empty=True)
        terms = _validate_unique_ids(z["terms"].tolist(), "terms") if "terms" in keys else None

        train_ids: np.ndarray | None = None
        train_labels: sp.csr_matrix | None = None
        if "train_ids" in keys:
            train_ids = _validate_unique_ids(z["train_ids"].tolist(), "train_ids")
            if terms is not None:
                train_labels = _extract_labels_from_npz(
                    z, "train_labels", n_rows=int(train_ids.size), n_cols=int(terms.size)
                )

        truth: sp.csr_matrix | None = None
        if terms is not None:
            truth = _extract_labels_from_npz(z, "truth", n_rows=int(test_ids.size), n_cols=int(terms.size))
            if truth is None:
                truth = _extract_labels_from_npz(
                    z, "test_labels", n_rows=int(test_ids.size), n_cols=int(terms.size)
                )
    return train_ids, train_labels, test_ids, terms, truth, path


def _prepare_dataset(
    root: Path,
    aspect: str,
    cfg: Mapping[str, Any],
    *,
    using_pretrained_knn: bool,
    pretrained_terms: np.ndarray | None,
    pretrained_dim: int | None,
) -> PreparedDataset:
    _reject_any_pickled_candidates(root, aspect)
    train_ids, train_labels, test_ids, terms, truth, label_npz = _load_split_labels_npz(root, aspect)

    if using_pretrained_knn:
        assert pretrained_terms is not None
        if terms is not None and terms.tolist() != pretrained_terms.tolist():
            raise ValueError("terms in input archive do not match pretrained_knn terms order")
        terms = pretrained_terms
        if truth is None:
            with _safe_np_load(label_npz) as z:
                truth = _extract_labels_from_npz(
                    z, "truth", n_rows=int(test_ids.size), n_cols=int(terms.size)
                ) or _extract_labels_from_npz(
                    z, "test_labels", n_rows=int(test_ids.size), n_cols=int(terms.size)
                )
    else:
        if train_ids is None or terms is None or train_labels is None:
            raise ValueError(
                f"{label_npz.name} must define 'train_ids', 'terms', and 'train_labels' "
                "unless pretrained_knn is set"
            )

    requested = str(cfg["feature_source"])
    expected_dim = pretrained_dim if pretrained_dim is not None else cfg["embedding_dim"]

    # Detect available sources when feature_source == "auto"
    has_inline_emb = False
    with _safe_np_load(label_npz) as z:
        zkeys = set(z.files)
        if ("test_embeddings" in zkeys or "query_embeddings" in zkeys) and (
            using_pretrained_knn or "train_embeddings" in zkeys
        ):
            has_inline_emb = True

    emb_npz = _first_existing(root, (f"{aspect}_embeddings.npz", "embeddings.npz"))
    domain_weights_file = _first_existing(
        root,
        (
            f"{aspect}_domain_weights.npz",
            "domain_weights.npz",
            f"{aspect}_domain_weights.npy",
            "domain_weights.npy",
            f"{aspect}_domain_weights.tsv",
            "domain_weights.tsv",
            f"{aspect}_domain_weights.csv",
            "domain_weights.csv",
        ),
    )
    released_file = _first_existing(
        root,
        (
            f"{aspect}_released_vectors.npz",
            "released_vectors.npz",
            f"{aspect}_released_vectors.npy",
            "released_vectors.npy",
            f"{aspect}_released_vectors.csv",
            "released_vectors.csv",
            f"{aspect}_released_vectors.tsv",
            "released_vectors.tsv",
            "probe_embeddings.csv",
            "probe_embeddings.tsv",
            "probe_embeddings.npz",
        ),
    )

    chosen = requested
    if chosen == "auto":
        if has_inline_emb or emb_npz is not None:
            chosen = "embeddings"
        elif domain_weights_file is not None:
            chosen = "domains"
        elif released_file is not None:
            chosen = "released_vectors"
        else:
            raise FileNotFoundError(
                f"Could not resolve features in {root} for aspect={aspect!r}: provide precomputed "
                "embeddings, domain_weights + domain_hits, or released_vectors"
            )

    if chosen == "embeddings":
        if has_inline_emb:
            with _safe_np_load(label_npz) as z:
                q_emb_key = "test_embeddings" if "test_embeddings" in z.files else "query_embeddings"
                test_emb = _validate_float_matrix(
                    z[q_emb_key],
                    q_emb_key,
                    expected_rows=int(test_ids.size),
                    expected_cols=expected_dim,
                    allow_zero_rows=True,
                )
                train_emb = (
                    None
                    if using_pretrained_knn
                    else _validate_float_matrix(
                        z["train_embeddings"],
                        "train_embeddings",
                        expected_rows=int(train_ids.size),  # type: ignore[union-attr]
                        expected_cols=test_emb.shape[1] if test_emb.shape[0] > 0 else expected_dim,
                    )
                )
        elif emb_npz is not None:
            vec_ids, vec_mat = load_released_feature_vectors(
                emb_npz,
                aspect=aspect,
                slice_mode=str(cfg["released_vector_slice"]),
                expected_dim=expected_dim,
            )
            lookup = {pid: i for i, pid in enumerate(vec_ids.tolist())}
            test_emb = _gather_vectors(test_ids, lookup, vec_mat, "test_ids")
            train_emb = (
                None if using_pretrained_knn else _gather_vectors(train_ids, lookup, vec_mat, "train_ids")  # type: ignore[arg-type]
            )
        else:
            raise FileNotFoundError(f"feature_source='embeddings' requires inline or {aspect}_embeddings.npz")

        zero_mask = (
            ~np.any(test_emb != 0.0, axis=1)
            if cfg["unknown_query_policy"] == "zero_scores"
            else np.zeros(int(test_ids.size), dtype=bool)
        )
        return PreparedDataset(
            feature_source="embeddings",
            train_ids=train_ids,
            train_embeddings=train_emb,
            train_labels=train_labels,
            test_ids=test_ids,
            test_embeddings=test_emb,
            terms=terms,
            truth=truth,
            zero_query_mask=zero_mask,
            domain_stats=None,
            inline_npz=label_npz,
        )

    if chosen == "released_vectors":
        target_file = released_file or emb_npz
        if target_file is None:
            raise FileNotFoundError(
                f"feature_source='released_vectors' requires {aspect}_released_vectors.(npz|npy|csv|tsv)"
            )
        companion_ids = _first_existing(
            root,
            (
                f"{aspect}_released_ids.txt",
                "released_ids.txt",
                "proteins.txt",
                "ids.txt",
                "ids.json",
            ),
        )
        vec_ids, vec_mat = load_released_feature_vectors(
            target_file,
            aspect=aspect,
            ids_path=companion_ids
            if target_file.suffix.lower() in (".npy", ".csv", ".tsv", ".txt")
            else None,
            slice_mode=str(cfg["released_vector_slice"]),
            expected_dim=expected_dim,
        )
        lookup = {pid: i for i, pid in enumerate(vec_ids.tolist())}
        test_emb = _gather_vectors(test_ids, lookup, vec_mat, "test_ids")
        train_emb = (
            None if using_pretrained_knn else _gather_vectors(train_ids, lookup, vec_mat, "train_ids")  # type: ignore[arg-type]
        )
        zero_mask = (
            ~np.any(test_emb != 0.0, axis=1)
            if cfg["unknown_query_policy"] == "zero_scores"
            else np.zeros(int(test_ids.size), dtype=bool)
        )
        return PreparedDataset(
            feature_source="released_vectors",
            train_ids=train_ids,
            train_embeddings=train_emb,
            train_labels=train_labels,
            test_ids=test_ids,
            test_embeddings=test_emb,
            terms=terms,
            truth=truth,
            zero_query_mask=zero_mask,
            domain_stats=None,
            inline_npz=label_npz,
        )

    # chosen == "domains"
    if domain_weights_file is None:
        raise FileNotFoundError(
            f"feature_source='domains' requires {aspect}_domain_weights.(npz|npy|tsv|csv) in {root}"
        )
    domains_id_file = _first_existing(
        root,
        (
            f"{aspect}_domains.txt",
            "domains.txt",
            f"{aspect}_domains.json",
            "domains.json",
            f"domain_mapper_{aspect}.json",
        ),
    )
    dom_table = load_domain_weights(
        domain_weights_file,
        domains_path=domains_id_file,
        minmax_scale=bool(cfg["minmax_scale_domains"]),
        rounding_decimals=cfg["rounding_decimals"],
        expected_dim=expected_dim,
    )
    hits_file = _first_existing(
        root,
        (
            f"{aspect}_domain_hits.tsv",
            "domain_hits.tsv",
            "interproscan.tsv",
            f"{aspect}_interproscan.tsv",
            "domain_hits.csv",
            "protein_domains.json",
            f"{aspect}_protein_domains.json",
            "domain_hits.npz",
        ),
    )
    if hits_file is None:
        # Check if domain_hit_proteins / domain_hit_domains live inline inside label_npz
        with _safe_np_load(label_npz) as z:
            if {"domain_hit_proteins", "domain_hit_domains"} <= set(z.files):
                hits_file = label_npz
    if hits_file is None:
        raise FileNotFoundError(
            f"feature_source='domains' requires domain_hits.tsv, interproscan.tsv, "
            f"or protein_domains.json in {root}"
        )
    protein_domains = load_domain_hits(hits_file)

    test_emb, test_known_cnt, test_stats = compute_protein_embeddings_from_domains(
        test_ids.tolist(),
        protein_domains,
        dom_table,
        deduplicate_domains=bool(cfg["deduplicate_domains"]),
        rounding_decimals=cfg["rounding_decimals"],
    )

    train_stats: dict[str, int] | None = None
    dropped_train = 0
    if not using_pretrained_knn:
        assert train_ids is not None and train_labels is not None
        if bool(cfg["drop_domainless_train"]):
            keep_mask = np.array(
                [len(protein_domains.get(pid, ())) > 0 for pid in train_ids.tolist()],
                dtype=bool,
            )
            dropped_train = int((~keep_mask).sum())
            if not np.any(keep_mask):
                raise ValueError(
                    "All training proteins lack domain assignments under drop_domainless_train=True"
                )
            train_ids = train_ids[keep_mask]
            train_labels = train_labels[keep_mask]

        train_emb, _, train_stats = compute_protein_embeddings_from_domains(
            train_ids.tolist(),
            protein_domains,
            dom_table,
            deduplicate_domains=bool(cfg["deduplicate_domains"]),
            rounding_decimals=cfg["rounding_decimals"],
        )
    else:
        train_emb = None

    zero_mask = (
        (test_known_cnt == 0)
        if cfg["unknown_query_policy"] == "zero_scores"
        else np.zeros(int(test_ids.size), dtype=bool)
    )
    return PreparedDataset(
        feature_source="domains",
        train_ids=train_ids,
        train_embeddings=train_emb,
        train_labels=train_labels,
        test_ids=test_ids,
        test_embeddings=test_emb,
        terms=terms,
        truth=truth,
        zero_query_mask=zero_mask,
        domain_stats={
            "domain_vocabulary": int(dom_table.domains.size),
            "embedding_dim": int(dom_table.weights.shape[1]),
            "dropped_domainless_train": dropped_train,
            "train": train_stats,
            "test": test_stats,
        },
        inline_npz=label_npz,
    )


def _gather_vectors(
    target_ids: np.ndarray,
    lookup: Mapping[str, int],
    mat: np.ndarray,
    label: str,
) -> np.ndarray:
    missing = [pid for pid in target_ids.tolist() if pid not in lookup]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"{len(missing)} {label} absent from feature vector table (e.g. {preview})")
    idx = [lookup[pid] for pid in target_ids.tolist()]
    if not idx:
        return np.zeros((0, mat.shape[1]), dtype=np.float64)
    return mat[idx]


# ---------------------------------------------------------------------------
# Entry point: run(root: Path, out: Path, aspect: str, config: dict) -> dict
# ---------------------------------------------------------------------------


def _run_evaluate_only(
    root: Path,
    out: Path,
    aspect: str,
    cfg: Mapping[str, Any],
    started: float,
) -> dict[str, Any]:
    pred_path = out / "predictions.npz"
    if not pred_path.is_file():
        alt = root / f"{aspect}_predictions.npz"
        if alt.is_file():
            pred_path = alt
        else:
            raise FileNotFoundError(
                f"evaluate_only=True requires existing {out / 'predictions.npz'} or {alt}"
            )
    with _safe_np_load(pred_path) as z:
        keys = set(z.files)
        for req in ("ids", "terms", "scores"):
            if req not in keys:
                raise ValueError(f"{pred_path.name} is missing required array {req!r}")
        ids = _validate_unique_ids(z["ids"].tolist(), "predictions ids", allow_empty=True)
        terms = _validate_unique_ids(z["terms"].tolist(), "predictions terms")
        scores = _validate_float_matrix(
            z["scores"],
            "predictions scores",
            expected_rows=int(ids.size),
            expected_cols=int(terms.size),
            allow_zero_rows=True,
        )
        truth = (
            _validate_binary_labels(
                z["truth"], "predictions truth", n_rows=int(ids.size), n_cols=int(terms.size)
            )
            if "truth" in keys
            else None
        )

    metrics = (
        evaluate_predictions(scores, truth, num_thresholds=int(cfg["eval_num_thresholds"]))
        if (truth is not None and ids.size > 0)
        else None
    )
    if pred_path != out / "predictions.npz":
        save_payload: dict[str, Any] = {
            "ids": np.asarray(ids, dtype=str),
            "terms": np.asarray(terms, dtype=str),
            "scores": scores.astype(np.float32),
        }
        if truth is not None:
            save_payload["truth"] = truth.toarray().astype(np.uint8)
        np.savez_compressed(out / "predictions.npz", **save_payload)

    return {
        "method": "domainpfp",
        "protocol": "reference",
        "aspect": aspect,
        "mode": "evaluate_only",
        "counts": {
            "test_proteins": int(ids.size),
            "terms": int(terms.size),
        },
        "metrics": metrics,
        "outputs": ["predictions.npz"],
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(float(time.perf_counter() - started), 6),
    }


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute Domain-PFP for ``aspect`` and write pickle-free ``predictions.npz`` to ``out``."""
    started = time.perf_counter()
    asp = normalize_aspect(aspect)
    cfg = resolve_params(config)
    root_path = Path(root)
    out_path = Path(out)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Input root directory does not exist: {root_path}")
    if not out_path.is_dir():
        raise FileNotFoundError(f"Output directory must already exist: {out_path}")

    if bool(cfg["evaluate_only"]):
        return _run_evaluate_only(root_path, out_path, asp, cfg, started)

    k_neighbors = (
        int(cfg["k_neighbors"]) if cfg["k_neighbors"] is not None else int(cfg["k_neighbors_by_aspect"][asp])
    )
    threshold = float(cfg["thresholds_by_aspect"][asp])

    pretrained_spec = cfg["pretrained_knn"]
    knn: WeightedDomainKNN
    if pretrained_spec is not None:
        knn_path = Path(pretrained_spec)
        if not knn_path.is_absolute():
            knn_path = root_path / knn_path
        knn = WeightedDomainKNN.load_npz(
            knn_path,
            k_neighbors=k_neighbors,
            weighting=str(cfg["knn_weighting"]),
            zero_distance_weight=float(cfg["zero_distance_weight"]),
            tie_policy=str(cfg["tie_policy"]),
            batch_size=int(cfg["batch_size"]),
        )
        assert knn.terms_ is not None and knn.train_embeddings_ is not None
        dataset = _prepare_dataset(
            root_path,
            asp,
            cfg,
            using_pretrained_knn=True,
            pretrained_terms=knn.terms_,
            pretrained_dim=int(knn.train_embeddings_.shape[1]),
        )
        fitted_here = False
    else:
        check_training_allowed()
        dataset = _prepare_dataset(
            root_path,
            asp,
            cfg,
            using_pretrained_knn=False,
            pretrained_terms=None,
            pretrained_dim=None,
        )
        assert (
            dataset.train_ids is not None
            and dataset.train_embeddings is not None
            and dataset.train_labels is not None
            and dataset.terms is not None
        )
        knn = WeightedDomainKNN(
            k_neighbors=k_neighbors,
            weighting=str(cfg["knn_weighting"]),
            zero_distance_weight=float(cfg["zero_distance_weight"]),
            tie_policy=str(cfg["tie_policy"]),
            batch_size=int(cfg["batch_size"]),
        ).fit(
            dataset.train_ids.tolist(),
            dataset.train_embeddings,
            dataset.train_labels,
            dataset.terms.tolist(),
        )
        knn.save_npz(out_path / "knn_index.npz")
        fitted_here = True

    assert knn.train_ids_ is not None and knn.train_labels_ is not None and knn.terms_ is not None
    domain_scores = knn.predict_scores(
        dataset.test_embeddings,
        zero_score_mask=dataset.zero_query_mask,
    )

    blast_scores: np.ndarray | None = None
    has_blast: np.ndarray | None = None
    if bool(cfg["use_blast"]):
        blast_edges = _load_blast_edges(root_path, asp, dataset.inline_npz)
        blast_scores, has_blast = score_blast_transfer(
            dataset.test_ids.tolist(),
            knn.train_ids_.tolist(),
            knn.train_labels_,
            blast_edges,
            hsp_aggregation=str(cfg["blast_hsp_aggregation"]),
            exclude_self=bool(cfg["exclude_self_hits"]),
        )

    ppi_scores: np.ndarray | None = None
    has_ppi: np.ndarray | None = None
    if bool(cfg["use_ppi"]):
        ppi_edges = _load_ppi_edges(root_path, asp, dataset.inline_npz)
        ppi_scores, has_ppi = score_ppi_transfer(
            dataset.test_ids.tolist(),
            knn.train_ids_.tolist(),
            knn.train_labels_,
            ppi_edges,
            aggregation=str(cfg["ppi_edge_aggregation"]),
            exclude_self=bool(cfg["exclude_self_hits"]),
        )

    final_scores = combine_modality_scores(
        domain_scores,
        blast_scores=blast_scores,
        has_blast=has_blast,
        ppi_scores=ppi_scores,
        has_ppi=has_ppi,
        domain_weight=float(cfg["domain_weight"]),
        blast_weight=float(cfg["blast_weight"]),
        ppi_weight=float(cfg["ppi_weight"]),
    )

    outputs: list[str] = ["predictions.npz"]
    if fitted_here:
        outputs.append("knn_index.npz")

    if dataset.feature_source == "domains":
        emb_payload: dict[str, Any] = {
            "test_ids": np.asarray(dataset.test_ids, dtype=str),
            "test_embeddings": dataset.test_embeddings.astype(np.float32),
        }
        if dataset.train_ids is not None and dataset.train_embeddings is not None:
            emb_payload["train_ids"] = np.asarray(dataset.train_ids, dtype=str)
            emb_payload["train_embeddings"] = dataset.train_embeddings.astype(np.float32)
        np.savez_compressed(out_path / "computed_embeddings.npz", **emb_payload)
        outputs.append("computed_embeddings.npz")

    pred_payload: dict[str, Any] = {
        "ids": np.asarray(dataset.test_ids, dtype=str),
        "terms": np.asarray(knn.terms_, dtype=str),
        "scores": final_scores.astype(np.float32),
    }
    if dataset.truth is not None:
        pred_payload["truth"] = dataset.truth.toarray().astype(np.uint8)
    np.savez_compressed(out_path / "predictions.npz", **pred_payload)

    metrics = (
        evaluate_predictions(
            final_scores, dataset.truth, num_thresholds=int(cfg["eval_num_thresholds"])
        )
        if (dataset.truth is not None and dataset.test_ids.size > 0)
        else None
    )

    summary: dict[str, Any] = {
        "method": "domainpfp",
        "protocol": "reference",
        "aspect": asp,
        "mode": "fit_predict" if fitted_here else "pretrained_predict",
        "feature_source": dataset.feature_source,
        "hyperparameters": {
            "k_neighbors": k_neighbors,
            "effective_k_neighbors": int(
                min(k_neighbors + (knn.tie_policy == "upstream"), int(knn.train_ids_.size))
            ),
            "knn_weighting": str(cfg["knn_weighting"]),
            "zero_distance_weight": float(cfg["zero_distance_weight"]),
            "tie_policy": str(cfg["tie_policy"]),
            "minmax_scale_domains": bool(cfg["minmax_scale_domains"]),
            "unknown_query_policy": str(cfg["unknown_query_policy"]),
            "confidence_threshold": threshold,
        },
        "modalities": {
            "domain_knn": True,
            "use_blast": bool(cfg["use_blast"]),
            "queries_with_blast_hits": int(has_blast.sum()) if has_blast is not None else 0,
            "use_ppi": bool(cfg["use_ppi"]),
            "queries_with_ppi_neighbors": int(has_ppi.sum()) if has_ppi is not None else 0,
        },
        "counts": {
            "train_proteins": int(knn.train_ids_.size),
            "test_proteins": int(dataset.test_ids.size),
            "terms": int(knn.terms_.size),
            "embedding_dim": int(dataset.test_embeddings.shape[1]),
            "train_annotations": int(knn.train_labels_.nnz),
            "predictions_above_threshold": int((final_scores > threshold).sum()),
        },
        "domain_embedding_generation": dataset.domain_stats,
        "metrics": metrics,
        "outputs": outputs,
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(float(time.perf_counter() - started), 6),
    }
    # Verify strict JSON serializability (no NaN/Inf/numpy scalars)
    json.dumps(summary, allow_nan=False)
    return summary
