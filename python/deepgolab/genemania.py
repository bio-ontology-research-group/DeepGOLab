"""GeneMANIA multiple association network integration and Gaussian-field label propagation.

Implements the two-stage GeneMANIA algorithm from the primary publications:

* Mostafavi, S., Ray, D., Warde-Farley, D., Grouios, C. & Morris, Q. (2008).
  GeneMANIA: a real-time multiple association network integration algorithm for predicting gene function.
  Genome Biology, 9(Suppl 1), S4. https://doi.org/10.1186/gb-2008-9-s1-s4
* Mostafavi, S. & Morris, Q. (2010).
  Fast integration of heterogeneous data sources for predicting gene function with limited annotation.
  Bioinformatics, 26(14), 1759-1765. https://doi.org/10.1093/bioinformatics/btq262
* Warde-Farley, D. et al. (2010).
  The GeneMANIA prediction server: biological network integration for gene prioritization and predicting
  gene function. Nucleic Acids Research, 38(suppl_2), W214-W220. https://doi.org/10.1093/nar/gkq537
"""

from __future__ import annotations

import csv
import json
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

WEIGHTING_MODES = (
    "auto",
    "precomputed",
    "simultaneous",
    "class_ridge",
    "class_mean_prior",
    "class_ols",
    "equal",
)
NEGATIVE_MODES = ("all_other_train", "explicit_only")
SCORE_SCALES = ("unit_interval", "discriminant")
SOLVERS = ("cg", "direct")
UNKNOWN_QUERY_POLICIES = ("prior", "zero")

DEFAULT_PARAMS: dict[str, Any] = {
    "weighting": "auto",
    "normalize_networks": True,
    "normalize_composite": False,
    "top_k": 0,
    "reg_scale": 1.0,
    "negative_mode": "all_other_train",
    "score_scale": "unit_interval",
    "unknown_query_policy": "prior",
    "solver": "cg",
    "tol": 1e-10,
    "max_iters": 500,
    "evaluate_only": False,
}


@dataclass(frozen=True)
class NetworkDataset:
    """Validated transductive network and annotation inputs for a single ontology aspect."""

    nodes: np.ndarray
    networks: list[sp.csr_matrix]
    network_names: list[str]
    network_weights: np.ndarray | None
    train_ids: np.ndarray
    test_ids: np.ndarray
    terms: np.ndarray
    train_labels: np.ndarray
    test_labels: np.ndarray | None


def _check_no_train() -> None:
    if os.environ.get("PROTFUNC_NO_TRAIN") not in (None, "", "0"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")


def _validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    allowed = set(DEFAULT_PARAMS) | {"network_weights"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown GeneMANIA parameter(s): {', '.join(unknown)}")
    params = dict(DEFAULT_PARAMS)
    params.update(raw)

    if params["weighting"] not in WEIGHTING_MODES:
        raise ValueError(f"weighting must be one of {WEIGHTING_MODES}")
    for bkey in ("normalize_networks", "normalize_composite", "evaluate_only"):
        if not isinstance(params[bkey], bool):
            raise ValueError(f"{bkey} must be a boolean")
    top_k = params["top_k"]
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("top_k must be None or a non-negative integer")
    if isinstance(params["reg_scale"], bool) or not isinstance(params["reg_scale"], (int, float)):
        raise ValueError("reg_scale must be finite and >= 0")
    reg_scale = float(params["reg_scale"])
    if not np.isfinite(reg_scale) or reg_scale < 0.0:
        raise ValueError("reg_scale must be finite and >= 0")
    params["reg_scale"] = reg_scale
    if params["negative_mode"] not in NEGATIVE_MODES:
        raise ValueError(f"negative_mode must be one of {NEGATIVE_MODES}")
    if params["score_scale"] not in SCORE_SCALES:
        raise ValueError(f"score_scale must be one of {SCORE_SCALES}")
    if params["unknown_query_policy"] not in UNKNOWN_QUERY_POLICIES:
        raise ValueError(f"unknown_query_policy must be one of {UNKNOWN_QUERY_POLICIES}")
    if params["solver"] not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    if isinstance(params["tol"], bool) or not isinstance(params["tol"], (int, float)):
        raise ValueError("tol must be > 0")
    tol = float(params["tol"])
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be > 0")
    params["tol"] = tol
    max_iters = params["max_iters"]
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters < 1:
        raise ValueError("max_iters must be an integer >= 1")

    if (
        params["weighting"] in ("equal", "precomputed")
        and "reg_scale" in raw
        and params["reg_scale"] != DEFAULT_PARAMS["reg_scale"]
    ):
        raise ValueError("reg_scale has no effect when weighting is 'equal' or 'precomputed'")
    if (
        "network_weights" in raw
        and raw["network_weights"] is not None
        and params["weighting"] not in ("precomputed", "auto")
    ):
        raise ValueError("network_weights has no effect unless weighting is 'precomputed' or 'auto'")
    if params["solver"] == "direct":
        for skey in ("tol", "max_iters"):
            if skey in raw and params[skey] != DEFAULT_PARAMS[skey]:
                raise ValueError(f"{skey} has no effect when solver='direct'")
    if params["evaluate_only"]:
        ignored = sorted(
            k for k in raw if k not in ("evaluate_only", "score_scale") and params[k] != DEFAULT_PARAMS.get(k)
        )
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )
    return params


validate_params = _validate_params


def _top_k_rows(mat: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Retain only the k largest positive entries per row (ties broken by smaller column index)."""
    mat = mat.tocsr()
    if k <= 0 or mat.nnz == 0:
        return mat
    keep = np.zeros(mat.nnz, dtype=bool)
    counts = np.zeros(mat.shape[0], dtype=np.int64)
    for i in range(mat.shape[0]):
        lo, hi = int(mat.indptr[i]), int(mat.indptr[i + 1])
        deg = hi - lo
        if deg <= k:
            keep[lo:hi] = True
            counts[i] = deg
        else:
            order = np.lexsort((mat.indices[lo:hi], -mat.data[lo:hi]))[:k]
            keep[lo + order] = True
            counts[i] = k
    indptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    return sp.csr_matrix((mat.data[keep], mat.indices[keep], indptr), shape=mat.shape, dtype=np.float64)


def sanitize_network(
    adj: sp.spmatrix | np.ndarray,
    *,
    top_k: int | None = None,
    normalize: bool = True,
) -> sp.csr_matrix:
    """Clean, optionally top-k sparsify, symmetrize and degree-normalize one association network.

    Follows Mostafavi et al. (2008) Methods: negative entries are clipped to zero, self-edges are
    removed, optional top-k links per node are kept prior to symmetrization, and when ``normalize``
    is ``True`` each edge is divided by ``sqrt(d_i * d_j)``.
    """
    mat = sp.csr_matrix(adj, dtype=np.float64).copy()
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square adjacency matrix, got {mat.shape}")
    if mat.nnz:
        if not np.all(np.isfinite(mat.data)):
            raise ValueError("Network edge weights must be finite")
        mat.data = np.maximum(mat.data, 0.0)
    mat.setdiag(0.0)
    mat.eliminate_zeros()
    mat = mat.maximum(mat.T).tocsr()
    if top_k is not None and top_k > 0:
        mat = _top_k_rows(mat, top_k)
        mat = mat.maximum(mat.T).tocsr()
    mat.setdiag(0.0)
    mat.eliminate_zeros()
    if not normalize or mat.nnz == 0:
        return mat
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv_sqrt = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg, dtype=np.float64), where=deg > 0.0)
    scale = sp.diags(inv_sqrt)
    out = (scale @ mat @ scale).tocsr()
    out.eliminate_zeros()
    return out


def _class_gram_and_rhs(
    networks: Sequence[sp.csr_matrix],
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact (D+1)x(D+1) Gram matrix Omega^T Omega and RHS Omega^T t without O(n^2) materialization.

    Matches Mostafavi et al. (2008) Eq. (3) and Mostafavi & Morris (2010) Eq. (2):
    ordered off-diagonal positive-positive pairs have target ``(n_neg / (n_pos + n_neg))^2`` and
    ordered positive-negative / negative-positive pairs have target ``-(n_pos * n_neg) / (n_pos + n_neg)^2``.
    Negative-negative pairs are excluded. Column 0 of Omega is the unconstrained intercept of ones.
    """
    pos = np.unique(np.asarray(pos_idx, dtype=np.int64))
    neg = np.unique(np.asarray(neg_idx, dtype=np.int64))
    n_pos = int(pos.size)
    n_neg = int(neg.size)
    if n_pos < 2 or n_neg < 1:
        return None

    d = len(networks)
    total_labeled = float(n_pos + n_neg)
    t_pp = (n_neg / total_labeled) ** 2
    t_pn = -(n_pos * n_neg) / (total_labeled**2)
    m_pp = float(n_pos * (n_pos - 1))
    m_pn = float(2 * n_pos * n_neg)

    pp_blocks = [w[pos][:, pos].tocsr() for w in networks]
    pn_blocks = [w[pos][:, neg].tocsr() for w in networks]
    sum_pp = np.array([float(b.sum()) for b in pp_blocks], dtype=np.float64)
    sum_pn = np.array([float(b.sum()) for b in pn_blocks], dtype=np.float64)

    gram = np.zeros((d + 1, d + 1), dtype=np.float64)
    rhs = np.zeros(d + 1, dtype=np.float64)

    gram[0, 0] = m_pp + m_pn
    col_sums = sum_pp + 2.0 * sum_pn
    gram[0, 1:] = col_sums
    gram[1:, 0] = col_sums

    rhs[0] = m_pp * t_pp + m_pn * t_pn
    rhs[1:] = t_pp * sum_pp + 2.0 * t_pn * sum_pn

    for h in range(d):
        for g in range(h, d):
            val = float(pp_blocks[h].multiply(pp_blocks[g]).sum()) + 2.0 * float(
                pn_blocks[h].multiply(pn_blocks[g]).sum()
            )
            gram[h + 1, g + 1] = val
            gram[g + 1, h + 1] = val

    return gram, rhs


def _solve_nonnegative_regression(
    gram: np.ndarray,
    rhs: np.ndarray,
    *,
    precision_diag: np.ndarray | None = None,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """Iterative negative-weight elimination from Mostafavi et al. (2008) Methods.

    Index 0 is the unconstrained bias term alpha_0 (discarded after solving); indices 1..D are
    network weights constrained to be >= 0. If all network weights become <= 0, falls back to 1/D.
    """
    d = gram.shape[0] - 1
    if d == 1:
        return np.ones(1, dtype=np.float64)

    s_diag = np.zeros(d + 1, dtype=np.float64)
    alpha_prior = np.zeros(d + 1, dtype=np.float64)
    if precision_diag is not None:
        s_diag[1:] = np.asarray(precision_diag, dtype=np.float64)
    if prior is not None:
        alpha_prior[1:] = np.asarray(prior, dtype=np.float64)

    active = list(range(1, d + 1))
    while active:
        idx = [0, *active]
        sub_g = gram[np.ix_(idx, idx)].copy()
        sub_s = s_diag[idx]
        sub_g[np.diag_indices_from(sub_g)] += sub_s
        sub_rhs = rhs[idx] + sub_s * alpha_prior[idx]

        # Tiny numerical jitter only if unregularized columns are collinear.
        try:
            sol = np.linalg.solve(sub_g, sub_rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(sub_g, sub_rhs, rcond=None)

        net_sol = sol[1:]
        neg_mask = net_sol < -1e-12
        if not np.any(neg_mask):
            clipped = np.maximum(net_sol, 0.0)
            total = float(clipped.sum())
            if total <= 1e-15:
                break
            weights = np.zeros(d, dtype=np.float64)
            for pos_i, col_i in enumerate(active):
                weights[col_i - 1] = clipped[pos_i] / total
            return weights
        active = [col_i for pos_i, col_i in enumerate(active) if not neg_mask[pos_i]]

    return np.full(d, 1.0 / d, dtype=np.float64)


def validate_precomputed_weights(weights: Sequence[float] | np.ndarray, n_networks: int) -> np.ndarray:
    """Validate and normalize user-supplied non-negative network weights to sum to 1."""
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or arr.size != n_networks:
        raise ValueError(f"Expected {n_networks} network weights, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("Precomputed network weights must be finite and non-negative")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Precomputed network weights must have positive sum")
    return arr / total


def fit_network_weights(
    networks: Sequence[sp.csr_matrix],
    pos_sets: Sequence[np.ndarray],
    neg_sets: Sequence[np.ndarray],
    *,
    mode: str = "simultaneous",
    reg_scale: float = 1.0,
    precomputed: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Compute per-term network weights ``(n_terms, n_networks)`` and record effective mode."""
    n_networks = len(networks)
    n_terms = len(pos_sets)
    if n_networks < 1:
        raise ValueError("At least one network is required")
    if len(neg_sets) != n_terms:
        raise ValueError("pos_sets and neg_sets must have matching length")

    effective = mode
    if mode == "auto":
        if precomputed is not None:
            effective = "precomputed"
        elif n_networks == 1:
            effective = "equal"
        elif n_terms > 1:
            effective = "simultaneous"
        else:
            effective = "class_ridge"

    if effective == "precomputed":
        if precomputed is None:
            raise ValueError("weighting='precomputed' requires network_weights in config or input NPZ")
        w = validate_precomputed_weights(precomputed, n_networks)
        return np.tile(w, (max(n_terms, 1), 1))[:n_terms], "precomputed"

    if n_networks == 1 or effective == "equal":
        w = np.full((n_terms, n_networks), 1.0 / n_networks, dtype=np.float64)
        return w, ("single_network" if n_networks == 1 else "equal")

    traces = np.array([float(net.multiply(net).sum()) for net in networks], dtype=np.float64)
    uniform_prior = np.full(n_networks, 1.0 / n_networks, dtype=np.float64)

    if effective == "simultaneous":
        total_gram = np.zeros((n_networks + 1, n_networks + 1), dtype=np.float64)
        total_rhs = np.zeros(n_networks + 1, dtype=np.float64)
        valid_terms = 0
        for pos_idx, neg_idx in zip(pos_sets, neg_sets, strict=True):
            pair = _class_gram_and_rhs(networks, pos_idx, neg_idx)
            if pair is not None:
                total_gram += pair[0]
                total_rhs += pair[1]
                valid_terms += 1
        if valid_terms == 0:
            shared = uniform_prior
        else:
            shared = _solve_nonnegative_regression(total_gram, total_rhs)
        return np.tile(shared, (n_terms, 1)), "simultaneous"

    if effective == "class_ols":
        out = np.zeros((n_terms, n_networks), dtype=np.float64)
        for t_i, (pos_idx, neg_idx) in enumerate(zip(pos_sets, neg_sets, strict=True)):
            pair = _class_gram_and_rhs(networks, pos_idx, neg_idx)
            out[t_i] = uniform_prior if pair is None else _solve_nonnegative_regression(*pair)
        return out, "class_ols"

    if effective == "class_mean_prior":
        ols_weights, _ = fit_network_weights(networks, pos_sets, neg_sets, mode="class_ols")
        prior_vec = ols_weights.mean(axis=0) if n_terms > 0 else uniform_prior
        prior_sum = float(prior_vec.sum())
        prior_vec = prior_vec / prior_sum if prior_sum > 0 else uniform_prior
    elif effective == "class_ridge":
        prior_vec = uniform_prior
    else:
        raise ValueError(f"Unsupported weighting mode: {effective}")

    precision = reg_scale * np.where(traces > 0.0, traces, 1.0)
    out = np.zeros((n_terms, n_networks), dtype=np.float64)
    for t_i, (pos_idx, neg_idx) in enumerate(zip(pos_sets, neg_sets, strict=True)):
        pair = _class_gram_and_rhs(networks, pos_idx, neg_idx)
        if pair is None:
            out[t_i] = prior_vec
        else:
            out[t_i] = _solve_nonnegative_regression(
                pair[0],
                pair[1],
                precision_diag=precision,
                prior=prior_vec,
            )
    return out, effective


def combine_networks(
    networks: Sequence[sp.csr_matrix],
    weights: Sequence[float] | np.ndarray,
    *,
    normalize_composite: bool = False,
) -> sp.csr_matrix:
    """Weighted linear combination ``W* = sum_d alpha_d W_d`` of association networks."""
    w = validate_precomputed_weights(weights, len(networks))
    n = networks[0].shape[0]
    acc = sp.csr_matrix((n, n), dtype=np.float64)
    for weight, net in zip(w, networks, strict=True):
        if weight > 0.0:
            acc = acc + float(weight) * net
    acc = acc.tocsr()
    acc.setdiag(0.0)
    acc.eliminate_zeros()
    if normalize_composite:
        acc = sanitize_network(acc, top_k=None, normalize=True)
    return acc


def build_label_bias(n_nodes: int, pos_idx: np.ndarray, neg_idx: np.ndarray) -> np.ndarray:
    """Construct the GeneMANIA initial bias vector ``y in {+1, k, -1}^n``.

    Unlabeled nodes receive the class-imbalance prior ``k = (n_pos - n_neg) / (n_pos + n_neg)``
    from Mostafavi et al. (2008). When ``n_pos == 0``, returns all ``-1``.
    """
    pos = np.unique(np.asarray(pos_idx, dtype=np.int64))
    neg = np.unique(np.asarray(neg_idx, dtype=np.int64))
    if np.intersect1d(pos, neg).size:
        raise ValueError("Positive and negative node index sets must be disjoint")
    n_pos = int(pos.size)
    n_neg = int(neg.size)
    if n_pos == 0:
        return np.full(n_nodes, -1.0, dtype=np.float64)
    if n_neg == 0:
        # Positive-only fallback: treat remaining nodes as implicit negatives for prior calculation.
        n_other = n_nodes - n_pos
        k = 1.0 if n_other == 0 else float(n_pos - n_other) / float(n_nodes)
    else:
        k = float(n_pos - n_neg) / float(n_pos + n_neg)
    y = np.full(n_nodes, k, dtype=np.float64)
    y[pos] = 1.0
    if n_neg > 0:
        y[neg] = -1.0
    return y


def propagate_labels(
    composite: sp.spmatrix,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    *,
    solver: str = "cg",
    tol: float = 1e-10,
    max_iters: int = 500,
) -> tuple[np.ndarray, int, bool]:
    """Solve the GeneMANIA Gaussian-field linear system ``(I + D - W) f = y``.

    Returns ``(discriminants, iterations, converged)`` with ``discriminants`` in ``[-1, 1]``.
    """
    w = sp.csr_matrix(composite, dtype=np.float64)
    n = w.shape[0]
    y = build_label_bias(n, pos_idx, neg_idx)
    if np.unique(pos_idx).size == 0 or w.nnz == 0:
        return y, 0, True

    deg = np.asarray(w.sum(axis=1)).ravel()
    system = (sp.eye(n, format="csr", dtype=np.float64) + sp.diags(deg, dtype=np.float64) - w).tocsr()

    if solver == "direct":
        sol = np.asarray(spla.spsolve(system, y), dtype=np.float64)
        return np.clip(sol, -1.0, 1.0), 1, True

    if solver != "cg":
        raise ValueError(f"solver must be 'cg' or 'direct', got {solver!r}")

    # Jacobi (diagonal) preconditioner accelerates CG on heterogeneous-degree biological graphs.
    diag = 1.0 + deg
    precond = spla.LinearOperator((n, n), matvec=lambda x: x / diag, dtype=np.float64)
    steps = 0

    def _on_step(_xk: np.ndarray) -> None:
        nonlocal steps
        steps += 1

    # SciPy 1.11 uses tol, newer versions use rtol.
    import inspect

    tolerance = {"rtol" if "rtol" in inspect.signature(spla.cg).parameters else "tol": tol}
    sol, info = spla.cg(
        system, y, x0=y, atol=0.0, maxiter=max_iters, M=precond, callback=_on_step, **tolerance
    )
    converged = info == 0
    return np.clip(np.asarray(sol, dtype=np.float64), -1.0, 1.0), steps, converged


def extract_term_sets(
    n_nodes: int,
    train_node_idx: np.ndarray,
    train_labels: np.ndarray,
    *,
    negative_mode: str = "all_other_train",
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Map ``(n_train, n_terms)`` label matrix onto graph node positive/negative index lists."""
    in_graph = train_node_idx >= 0
    mapped_nodes = train_node_idx[in_graph]
    mapped_labels = train_labels[in_graph]
    n_terms = train_labels.shape[1]

    pos_sets: list[np.ndarray] = []
    neg_sets: list[np.ndarray] = []
    explicit_neg_pairs = 0

    has_explicit_neg = bool(np.any(mapped_labels < 0))
    for col in range(n_terms):
        vals = mapped_labels[:, col]
        pos_mask = vals > 0
        if negative_mode == "explicit_only" or has_explicit_neg:
            neg_mask = vals < 0
        else:
            neg_mask = vals == 0
        explicit_neg_pairs += int(np.sum(vals < 0))
        pos = np.unique(mapped_nodes[pos_mask])
        neg = np.setdiff1d(np.unique(mapped_nodes[neg_mask]), pos, assume_unique=True)
        pos_sets.append(pos)
        neg_sets.append(neg)
    return pos_sets, neg_sets, explicit_neg_pairs


def _binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Exact Mann-Whitney / trapezoidal ROC AUC handling score ties without external dependencies."""
    pos = y_true > 0
    n_pos = int(pos.sum())
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(y_score.size, dtype=np.float64)
    i = 0
    n = y_score.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        # Average 1-based rank across tied block [i, j).
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    pos_rank_sum = float(ranks[pos].sum())
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def _binary_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Exact group-aware average precision (ties collapsed to a single PR step)."""
    pos = (y_true > 0).astype(np.int64)
    n_pos = int(pos.sum())
    if n_pos == 0 or n_pos == pos.size:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = pos[order]
    change = np.flatnonzero(np.concatenate((s_sorted[:-1] != s_sorted[1:], [True])))
    tp_cum = np.cumsum(y_sorted)[change].astype(np.float64)
    fp_cum = (change + 1).astype(np.float64) - tp_cum
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    rec = tp_cum / float(n_pos)
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def _protein_fmax(y_true: np.ndarray, y_score_unit: np.ndarray) -> float | None:
    """Protein-centric Fmax across 101 thresholds in [0.00, 1.00] over annotated test proteins."""
    truth = y_true > 0
    keep = truth.any(axis=1)
    if not np.any(keep):
        return None
    truth = truth[keep]
    scores = y_score_unit[keep]
    true_counts = truth.sum(axis=1).astype(np.float64)
    n_eval = float(truth.shape[0])
    best = 0.0
    for tau in np.linspace(0.0, 1.0, 101):
        pred = scores >= tau
        pred_counts = pred.sum(axis=1).astype(np.float64)
        tp = (pred & truth).sum(axis=1).astype(np.float64)
        predicted_any = pred_counts > 0
        n_pred = float(predicted_any.sum())
        prec = float((tp[predicted_any] / pred_counts[predicted_any]).sum() / n_pred) if n_pred > 0 else 0.0
        rec = float((tp / true_counts).sum() / n_eval)
        if prec + rec > 0.0:
            best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def evaluate_predictions(test_labels: np.ndarray, unit_scores: np.ndarray) -> dict[str, Any]:
    """Compute optional evaluation diagnostics on supplied test labels (no paper target claim)."""
    rocs = []
    auprs = []
    for col in range(test_labels.shape[1]):
        auc_val = _binary_roc_auc(test_labels[:, col], unit_scores[:, col])
        if auc_val is not None:
            rocs.append(auc_val)
        ap_val = _binary_average_precision(test_labels[:, col], unit_scores[:, col])
        if ap_val is not None:
            auprs.append(ap_val)
    fmax = _protein_fmax(test_labels, unit_scores)
    return {
        "evaluated_terms_roc": len(rocs),
        "mean_term_roc_auc": float(np.mean(rocs)) if rocs else None,
        "evaluated_terms_aupr": len(auprs),
        "mean_term_aupr": float(np.mean(auprs)) if auprs else None,
        "protein_fmax": fmax,
    }


def _decode_str_array(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=str)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D string array, got shape {out.shape}")
    return out


def _extract_label_matrix(data: Mapping[str, np.ndarray], prefix: str, shape: tuple[int, int]) -> np.ndarray:
    if prefix in data:
        mat = np.asarray(data[prefix], dtype=np.float64)
        if mat.shape != shape:
            raise ValueError(f"{prefix} shape {mat.shape} does not match expected {shape}")
        return mat
    data_key = f"{prefix}_data"
    idx_key = f"{prefix}_indices"
    ptr_key = f"{prefix}_indptr"
    if data_key in data and idx_key in data and ptr_key in data:
        csr = sp.csr_matrix(
            (data[data_key], data[idx_key], data[ptr_key]),
            shape=shape,
            dtype=np.float64,
        )
        return csr.toarray()
    raise ValueError(f"Missing {prefix} (or sparse {data_key}/{idx_key}/{ptr_key}) in input NPZ")


def _extract_networks_from_mapping(
    data: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, list[sp.csr_matrix], list[str], np.ndarray | None]:
    if "nodes" not in data:
        raise ValueError("Network NPZ must contain 'nodes'")
    nodes = _decode_str_array(data["nodes"], "nodes")
    n = int(nodes.size)
    if len(set(nodes.tolist())) != n:
        raise ValueError("Network 'nodes' must be unique")

    networks: list[sp.csr_matrix] = []
    if "adjacencies" in data:
        adjs = np.asarray(data["adjacencies"], dtype=np.float64)
        if adjs.ndim != 3 or adjs.shape[1:] != (n, n):
            raise ValueError(f"adjacencies must have shape (D, {n}, {n}), got {adjs.shape}")
        networks = [sp.csr_matrix(adjs[d], dtype=np.float64) for d in range(adjs.shape[0])]
    elif "adjacency" in data:
        adj = np.asarray(data["adjacency"], dtype=np.float64)
        if adj.shape != (n, n):
            raise ValueError(f"adjacency must have shape ({n}, {n}), got {adj.shape}")
        networks = [sp.csr_matrix(adj, dtype=np.float64)]
    elif "adj_data" in data and "adj_indices" in data and "adj_indptr" in data:
        networks = [
            sp.csr_matrix(
                (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
                shape=(n, n),
                dtype=np.float64,
            )
        ]
    elif ("row" in data and "col" in data) or ("src" in data and "dst" in data):
        rk, ck = ("row", "col") if "row" in data else ("src", "dst")
        rows = np.asarray(data[rk], dtype=np.int64)
        cols = np.asarray(data[ck], dtype=np.int64)
        weights = (
            np.asarray(data["weight"], dtype=np.float64)
            if "weight" in data
            else np.ones(rows.size, dtype=np.float64)
        )
        if rows.ndim != 1 or cols.shape != rows.shape or weights.shape != rows.shape:
            raise ValueError("COO edge arrays row/col/weight must be 1D with identical length")
        if rows.size and (rows.min() < 0 or rows.max() >= n or cols.min() < 0 or cols.max() >= n):
            raise ValueError("COO edge indices out of bounds for nodes")
        if "net_idx" in data:
            net_idx = np.asarray(data["net_idx"], dtype=np.int64)
            if net_idx.shape != rows.shape:
                raise ValueError("net_idx must match row/col length")
            n_nets = (
                int(data["network_names"].size)
                if "network_names" in data
                else (int(net_idx.max()) + 1 if net_idx.size else 1)
            )
            if net_idx.size and (net_idx.min() < 0 or net_idx.max() >= n_nets):
                raise ValueError("net_idx out of bounds")
            for d in range(n_nets):
                mask = net_idx == d
                mat = sp.coo_matrix((weights[mask], (rows[mask], cols[mask])), shape=(n, n)).tocsr()
                mat.sum_duplicates()
                networks.append(mat)
        else:
            mat = sp.coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
            mat.sum_duplicates()
            networks = [mat]
    else:
        raise ValueError(
            "Network NPZ must provide 'adjacencies', 'adjacency', CSR 'adj_data/adj_indices/adj_indptr', "
            "or COO 'row/col/weight' (with optional 'net_idx')"
        )

    d_count = len(networks)
    if "network_names" in data:
        names_arr = _decode_str_array(data["network_names"], "network_names")
        if names_arr.size != d_count:
            raise ValueError(f"network_names length {names_arr.size} != {d_count} networks")
        names = names_arr.tolist()
    else:
        names = [f"network_{i}" for i in range(d_count)]

    pre_weights = None
    if "network_weights" in data:
        pre_weights = validate_precomputed_weights(data["network_weights"], d_count)
    return nodes, networks, names, pre_weights


def _load_tsv_networks(path: Path) -> tuple[np.ndarray, list[sp.csr_matrix], list[str], None]:
    """Load a tab-separated edge list ``source<TAB>target<TAB>weight[<TAB>network]``."""
    edges_by_net: dict[str, list[tuple[str, str, float]]] = {}
    node_set: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_no, row in enumerate(reader, start=1):
            if not row or row[0].startswith("#"):
                continue
            if line_no == 1 and row[0].lower() in ("source", "gene1", "protein1", "node1"):
                continue
            if len(row) < 2:
                raise ValueError(f"Expected at least 2 columns at {path}:{line_no}")
            u, v = row[0].strip(), row[1].strip()
            w = float(row[2]) if len(row) >= 3 and row[2].strip() else 1.0
            net_name = row[3].strip() if len(row) >= 4 and row[3].strip() else "network_0"
            node_set.add(u)
            node_set.add(v)
            edges_by_net.setdefault(net_name, []).append((u, v, w))
    if not node_set:
        raise ValueError(f"No edges found in {path}")
    nodes = np.asarray(sorted(node_set), dtype=str)
    index = {p: i for i, p in enumerate(nodes.tolist())}
    names = sorted(edges_by_net)
    networks: list[sp.csr_matrix] = []
    for name in names:
        triples = edges_by_net[name]
        r = np.fromiter((index[u] for u, _, _ in triples), dtype=np.int64, count=len(triples))
        c = np.fromiter((index[v] for _, v, _ in triples), dtype=np.int64, count=len(triples))
        w = np.fromiter((val for _, _, val in triples), dtype=np.float64, count=len(triples))
        mat = sp.coo_matrix((w, (r, c)), shape=(nodes.size, nodes.size)).tocsr()
        mat.sum_duplicates()
        networks.append(mat)
    return nodes, networks, names, None


def load_inputs(root: Path, aspect: str) -> NetworkDataset:
    """Load network(s) and aspect annotations from ``root`` using ``allow_pickle=False`` NPZ files.

    Supported layouts under ``root``:
    1. Single self-contained bundle: ``root / f"{aspect}.npz"``, ``root / aspect / "inputs.npz"``,
       or ``root / "inputs.npz"`` containing both network keys and annotation keys.
    2. Shared network + per-aspect annotations:
       Network in ``root / "networks.npz"``, ``root / "network.npz"``, or ``root / "networks.tsv"`` /
       ``root / "network.tsv"``; annotations in ``root / f"{aspect}.npz"``,
       ``root / f"annotations_{aspect}.npz"``, or ``root / aspect / "annotations.npz"``.
    """
    if not aspect or not isinstance(aspect, str):
        raise ValueError("aspect must be a non-empty string")
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Input root does not exist: {root}")

    annot_candidates = [
        root / f"{aspect}.npz",
        root / aspect / "inputs.npz",
        root / aspect / "annotations.npz",
        root / f"annotations_{aspect}.npz",
        root / "inputs.npz",
    ]
    annot_path = next((p for p in annot_candidates if p.is_file()), None)
    if annot_path is None:
        raise FileNotFoundError(
            f"No annotation NPZ found for aspect {aspect!r} under {root}; "
            f"checked {[str(p.relative_to(root)) for p in annot_candidates]}"
        )

    with np.load(annot_path, allow_pickle=False) as annot_npz:
        annot_data = {k: annot_npz[k] for k in annot_npz.files}

    has_embedded_net = "nodes" in annot_data and any(
        k in annot_data for k in ("adjacencies", "adjacency", "adj_data", "row", "src")
    )
    if has_embedded_net:
        nodes, networks, net_names, net_weights = _extract_networks_from_mapping(annot_data)
    else:
        net_npz_candidates = [root / "networks.npz", root / "network.npz", root / aspect / "networks.npz"]
        net_tsv_candidates = [root / "networks.tsv", root / "network.tsv", root / aspect / "network.tsv"]
        net_npz_path = next((p for p in net_npz_candidates if p.is_file()), None)
        net_tsv_path = next((p for p in net_tsv_candidates if p.is_file()), None)
        if net_npz_path is not None:
            with np.load(net_npz_path, allow_pickle=False) as net_npz:
                net_data = {k: net_npz[k] for k in net_npz.files}
            nodes, networks, net_names, net_weights = _extract_networks_from_mapping(net_data)
            if net_weights is None and "network_weights" in annot_data:
                net_weights = validate_precomputed_weights(annot_data["network_weights"], len(networks))
        elif net_tsv_path is not None:
            nodes, networks, net_names, net_weights = _load_tsv_networks(net_tsv_path)
            if "network_weights" in annot_data:
                net_weights = validate_precomputed_weights(annot_data["network_weights"], len(networks))
        else:
            raise FileNotFoundError(
                f"No network data found in {annot_path.name} or shared "
                f"networks.npz / network.tsv under {root}"
            )

    if "train_ids" not in annot_data or "terms" not in annot_data:
        raise ValueError(f"{annot_path} must contain 'train_ids' and 'terms'")
    train_ids = _decode_str_array(annot_data["train_ids"], "train_ids")
    terms = _decode_str_array(annot_data["terms"], "terms")
    if train_ids.size == 0 or terms.size == 0:
        raise ValueError("train_ids and terms must be non-empty")
    if len(set(train_ids.tolist())) != train_ids.size:
        raise ValueError("train_ids must be unique")
    if len(set(terms.tolist())) != terms.size:
        raise ValueError("terms must be unique")

    train_labels = _extract_label_matrix(annot_data, "train_labels", (train_ids.size, terms.size))

    if "test_ids" in annot_data:
        test_ids = _decode_str_array(annot_data["test_ids"], "test_ids")
        if test_ids.size == 0:
            raise ValueError("test_ids must be non-empty when provided")
    else:
        train_set = set(train_ids.tolist())
        remaining = [p for p in nodes.tolist() if p not in train_set]
        test_ids = np.asarray(remaining if remaining else nodes.tolist(), dtype=str)

    if len(set(test_ids.tolist())) != test_ids.size:
        raise ValueError("test_ids must be unique")
    test_labels = None
    if "test_labels" in annot_data or "test_labels_data" in annot_data:
        if np.intersect1d(train_ids, test_ids).size:
            raise ValueError("Evaluation proteins overlap the training set")
        test_labels = _extract_label_matrix(annot_data, "test_labels", (test_ids.size, terms.size))

    return NetworkDataset(
        nodes=nodes,
        networks=networks,
        network_names=net_names,
        network_weights=net_weights,
        train_ids=train_ids,
        test_ids=test_ids,
        terms=terms,
        train_labels=train_labels,
        test_labels=test_labels,
    )


class GeneMANIA:
    """Programmatic GeneMANIA estimator for multi-network integration and label propagation."""

    def __init__(self, **params: Any) -> None:
        self.params = _validate_params(params)
        self.nodes_: np.ndarray | None = None
        self.node_index_: dict[str, int] = {}
        self.terms_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.effective_weighting_: str | None = None
        self.discriminants_all_: np.ndarray | None = None
        self.priors_: np.ndarray | None = None
        self.cg_iterations_: np.ndarray | None = None
        self.converged_: np.ndarray | None = None

    def fit(
        self,
        nodes: Sequence[str] | np.ndarray,
        networks: Sequence[sp.spmatrix | np.ndarray],
        train_ids: Sequence[str] | np.ndarray,
        train_labels: np.ndarray,
        terms: Sequence[str] | np.ndarray,
        *,
        network_weights: Sequence[float] | np.ndarray | None = None,
    ) -> GeneMANIA:
        _check_no_train()
        node_arr = _decode_str_array(np.asarray(nodes, dtype=str), "nodes")
        term_arr = _decode_str_array(np.asarray(terms, dtype=str), "terms")
        train_arr = _decode_str_array(np.asarray(train_ids, dtype=str), "train_ids")
        labels = np.asarray(train_labels, dtype=np.float64)
        if labels.shape != (train_arr.size, term_arr.size):
            raise ValueError("train_labels shape does not match (len(train_ids), len(terms))")

        top_k = self.params["top_k"] if self.params["top_k"] else None
        clean_nets = [
            sanitize_network(net, top_k=top_k, normalize=self.params["normalize_networks"])
            for net in networks
        ]
        node_index = {p: i for i, p in enumerate(node_arr.tolist())}
        train_idx = np.array([node_index.get(p, -1) for p in train_arr.tolist()], dtype=np.int64)
        pos_sets, neg_sets, _ = extract_term_sets(
            node_arr.size,
            train_idx,
            labels,
            negative_mode=self.params["negative_mode"],
        )

        supplied = self.params.get("network_weights")
        if supplied is None:
            supplied = network_weights
        weights, effective = fit_network_weights(
            clean_nets,
            pos_sets,
            neg_sets,
            mode=self.params["weighting"],
            reg_scale=self.params["reg_scale"],
            precomputed=supplied,
        )

        n_nodes = node_arr.size
        n_terms = term_arr.size
        disc_all = np.empty((n_nodes, n_terms), dtype=np.float64)
        priors = np.empty(n_terms, dtype=np.float64)
        iters = np.zeros(n_terms, dtype=np.int32)
        conv = np.ones(n_terms, dtype=bool)

        shared_composite = (
            combine_networks(
                clean_nets,
                weights[0],
                normalize_composite=self.params["normalize_composite"],
            )
            if effective in ("precomputed", "simultaneous", "equal", "single_network")
            else None
        )

        for t_i in range(n_terms):
            comp = (
                shared_composite
                if shared_composite is not None
                else combine_networks(
                    clean_nets,
                    weights[t_i],
                    normalize_composite=self.params["normalize_composite"],
                )
            )
            bias_vec = build_label_bias(n_nodes, pos_sets[t_i], neg_sets[t_i])
            unlabeled_mask = np.ones(n_nodes, dtype=bool)
            unlabeled_mask[pos_sets[t_i]] = False
            unlabeled_mask[neg_sets[t_i]] = False
            # A fully labeled graph has no spare node from which to read k.
            # Its mean signed label is exactly (n_pos - n_neg) / (n_pos + n_neg).
            priors[t_i] = float(bias_vec[unlabeled_mask][0] if np.any(unlabeled_mask) else bias_vec.mean())

            f_vec, steps, ok = propagate_labels(
                comp,
                pos_sets[t_i],
                neg_sets[t_i],
                solver=self.params["solver"],
                tol=self.params["tol"],
                max_iters=self.params["max_iters"],
            )
            disc_all[:, t_i] = f_vec
            iters[t_i] = steps
            conv[t_i] = ok

        self.nodes_ = node_arr
        self.node_index_ = node_index
        self.terms_ = term_arr
        self.weights_ = weights
        self.effective_weighting_ = effective
        self.discriminants_all_ = disc_all
        self.priors_ = priors
        self.cg_iterations_ = iters
        self.converged_ = conv
        return self

    def predict_discriminants(self, query_ids: Sequence[str] | np.ndarray) -> np.ndarray:
        if self.discriminants_all_ is None or self.priors_ is None:
            raise RuntimeError("Call fit() before predict_discriminants()")
        queries = _decode_str_array(np.asarray(query_ids, dtype=str), "query_ids")
        if self.params["unknown_query_policy"] == "zero":
            out = np.full((queries.size, self.priors_.size), -1.0, dtype=np.float64)
        else:
            out = np.tile(self.priors_, (queries.size, 1))
        idx = np.array([self.node_index_.get(p, -1) for p in queries.tolist()], dtype=np.int64)
        in_net = idx >= 0
        out[in_net] = self.discriminants_all_[idx[in_net]]
        return out

    def predict(self, query_ids: Sequence[str] | np.ndarray) -> np.ndarray:
        disc = self.predict_discriminants(query_ids)
        if self.params["score_scale"] == "unit_interval":
            return np.clip(0.5 * (disc + 1.0), 0.0, 1.0)
        return disc


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run GeneMANIA network integration and label propagation for ``aspect``.

    Parameters
    ----------
    root:
        Input directory holding ``allow_pickle=False`` NPZ (or TSV network + NPZ annotation) files.
    out:
        Already-created aspect output directory where ``predictions.npz``, ``network_weights.npz``
        and ``summary.json`` are written.
    aspect:
        Ontology aspect identifier (e.g. ``"mf"``, ``"bp"``, ``"cc"``).
    config:
        Recipe ``params`` dictionary.

    Returns
    -------
    dict
        JSON-serializable summary dictionary containing input counts, timing, hardware metadata,
        network weight summary, optional evaluation diagnostics and explicit method limitations.
    """
    started = time.perf_counter()
    root_path = Path(root)
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    params = _validate_params(config)
    if params["evaluate_only"]:
        pred_path = out_path / "predictions.npz"
        if not pred_path.is_file():
            alt = root_path / f"{aspect}_predictions.npz"
            if alt.is_file():
                pred_path = alt
            else:
                raise FileNotFoundError(
                    f"evaluate_only=True requires {pred_path} or {alt}"
                )
        with np.load(pred_path, allow_pickle=False) as pz:
            q_ids = [str(x) for x in pz["ids"].tolist()]
            terms_saved = [str(x) for x in pz["terms"].tolist()]
            if "discriminants" in pz:
                disc_saved = np.asarray(pz["discriminants"], dtype=np.float64)
                unit_saved = np.clip(0.5 * (disc_saved + 1.0), 0.0, 1.0)
            else:
                unit_saved = np.asarray(pz["scores"], dtype=np.float64)
        dataset_rep = load_inputs(root_path, aspect)
        metrics_rep = (
            evaluate_predictions(dataset_rep.test_labels, unit_saved)
            if dataset_rep.test_labels is not None
            else None
        )
        serializable_rep = {
            k: (list(v) if isinstance(v, (np.ndarray, tuple)) else v) for k, v in params.items()
        }
        summary_rep: dict[str, Any] = {
            "method": "genemania",
            "protocol": "reference",
            "aspect": aspect,
            "mode": "evaluate_only",
            "params": serializable_rep,
            "counts": {"test_proteins": len(q_ids), "terms": len(terms_saved)},
            "metrics": metrics_rep,
            "timing_seconds": float(time.perf_counter() - started),
            "outputs": ["summary.json"],
            "limitations": [
                "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without fitting network weights."
            ],
        }
        (out_path / "summary.json").write_text(
            json.dumps(summary_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary_rep

    _check_no_train()
    dataset = load_inputs(root_path, aspect)

    top_k = params["top_k"] if params["top_k"] else None
    clean_nets = [
        sanitize_network(net, top_k=top_k, normalize=params["normalize_networks"])
        for net in dataset.networks
    ]
    edges_per_net = [int(net.nnz // 2) for net in clean_nets]

    node_index = {p: i for i, p in enumerate(dataset.nodes.tolist())}
    train_idx = np.array([node_index.get(p, -1) for p in dataset.train_ids.tolist()], dtype=np.int64)
    test_idx = np.array([node_index.get(p, -1) for p in dataset.test_ids.tolist()], dtype=np.int64)
    pos_sets, neg_sets, explicit_neg_pairs = extract_term_sets(
        dataset.nodes.size,
        train_idx,
        dataset.train_labels,
        negative_mode=params["negative_mode"],
    )

    model = GeneMANIA(**params)
    model.fit(
        dataset.nodes,
        dataset.networks,
        dataset.train_ids,
        dataset.train_labels,
        dataset.terms,
        network_weights=dataset.network_weights,
    )

    discriminants = model.predict_discriminants(dataset.test_ids)
    unit_scores = np.clip(0.5 * (discriminants + 1.0), 0.0, 1.0)
    scores = unit_scores if params["score_scale"] == "unit_interval" else discriminants

    assert model.weights_ is not None
    assert model.cg_iterations_ is not None
    assert model.converged_ is not None
    mean_weights = model.weights_.mean(axis=0)

    np.savez_compressed(
        out_path / "predictions.npz",
        ids=np.asarray(dataset.test_ids, dtype=str),
        terms=np.asarray(dataset.terms, dtype=str),
        scores=scores.astype(np.float32),
        discriminants=discriminants.astype(np.float32),
    )
    np.savez_compressed(
        out_path / "network_weights.npz",
        network_names=np.asarray(dataset.network_names, dtype=str),
        terms=np.asarray(dataset.terms, dtype=str),
        weights=model.weights_.astype(np.float64),
        mean_weights=mean_weights.astype(np.float64),
    )

    metrics = (
        evaluate_predictions(dataset.test_labels, unit_scores)
        if dataset.test_labels is not None
        else None
    )
    elapsed = time.perf_counter() - started
    terms_without_positives = int(sum(1 for p in pos_sets if p.size == 0))
    positive_pairs_in_graph = int(sum(int(p.size) for p in pos_sets))

    limitations = [
        "Transductive propagation over the supplied graph only: query proteins absent from 'nodes' "
        "cannot receive neighbour diffusion and fall back to the class prior bias k = (n+ - n-) / (n+ + n-).",
        "Independent binary propagation per GO term without post-hoc ontology true-path enforcement; "
        "ancestor closure should be applied to training annotations beforehand and optionally after.",
        "Results depend on the fixed user-supplied network snapshot rather than the continuously updated "
        "747-network GeneMANIA web-server database (Warde-Farley et al., 2010).",
    ]
    if params["score_scale"] == "unit_interval":
        limitations.append(
            "Saved 'scores' apply the exact monotone affine map (f + 1) / 2 in [0, 1] for threshold-based "
            "evaluators; raw [-1, 1] Mostafavi et al. (2008) discriminants are saved in 'discriminants'."
        )

    serializable_params = {
        k: (list(v) if isinstance(v, (np.ndarray, tuple)) else v) for k, v in params.items()
    }
    summary: dict[str, Any] = {
        "method": "genemania",
        "protocol": "reference",
        "aspect": aspect,
        "mode": "fit_and_propagate",
        "params": serializable_params,
        "effective_weighting": model.effective_weighting_,
        "counts": {
            "nodes": int(dataset.nodes.size),
            "networks": len(clean_nets),
            "total_undirected_edges": int(sum(edges_per_net)),
            "terms": int(dataset.terms.size),
            "terms_without_positives": terms_without_positives,
            "train_proteins": int(dataset.train_ids.size),
            "train_in_network": int(np.sum(train_idx >= 0)),
            "test_proteins": int(dataset.test_ids.size),
            "test_in_network": int(np.sum(test_idx >= 0)),
            "test_not_in_network": int(np.sum(test_idx < 0)),
            "positive_annotations_in_network": positive_pairs_in_graph,
            "explicit_negative_annotations_in_network": explicit_neg_pairs,
        },
        "network_weights_summary": {
            name: float(w)
            for name, w in zip(dataset.network_names, mean_weights.tolist(), strict=True)
        },
        "solver_summary": {
            "solver": params["solver"],
            "all_converged": bool(np.all(model.converged_)),
            "max_iterations": int(model.cg_iterations_.max()) if model.cg_iterations_.size else 0,
            "mean_iterations": float(model.cg_iterations_.mean()) if model.cg_iterations_.size else 0.0,
        },
        "metrics": metrics,
        "hardware": {
            "device": "cpu",
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "timing_seconds": float(elapsed),
        "outputs": ["predictions.npz", "network_weights.npz", "summary.json"],
        "limitations": limitations,
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
