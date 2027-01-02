"""Mashup multi-network diffusion fusion and multi-label SVM function prediction (Cho et al. 2016).

Reference
---------
Hyunghoon Cho, Bonnie Berger, Jian Peng (2016). "Compact Integration of Multi-Network Topology
for Functional Analysis of Genes." *Cell Systems*, 3(6), 540-548.e5.
DOI: 10.1016/j.cels.2016.10.017
Upstream MATLAB archive: https://groups.csail.mit.edu/cb/mashup/ (mashup.tar.gz)
"""

from __future__ import annotations

import inspect
import json
import os
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as sp
from sklearn import svm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold

_TRAPEZOID = getattr(np, "trapezoid", None)
_SVC_HAS_PROBABILITY = "probability" in inspect.signature(svm.SVC.__init__).parameters

SVM_KERNELS: tuple[str, ...] = ("rbf", "linear", "cosine", "poly")
SPLIT_MODES: tuple[str, ...] = ("auto", "explicit", "cv", "holdout")

DEFAULT_PARAMS: dict[str, Any] = {
    "restart_prob": 0.5,
    "ndim": 500,
    "svd_approx": True,
    "max_iter": 1000,
    "scale_embeddings": True,
    "svm_kernel": "rbf",
    "svm_c_grid": [0.01, 0.1, 1.0, 10.0, 100.0],
    "svm_gamma_grid": [0.001, 0.01, 0.1, 1.0],
    "cv_folds": 5,
    "top_k_f1": 3,
    "decision_threshold": 0.5,
    "split": "auto",
    "use_precomputed_embeddings": False,
    "evaluate_only": False,
    "seed": 42,
}

LIMITATIONS: tuple[str, ...] = (
    "Transductive single-species node embedding: proteins absent from the input interaction networks "
    "have no topological diffusion profile and cannot be scored inductively without rebuilding networks.",
    "Unfiltered functional association channels (such as STRING database or textmining edges) encode "
    "known pathway/literature associations across train and test nodes; callers must filter channels "
    "and match release dates to prevent label leakage.",
    "Per-term One-vs-Rest SVMs predict each functional term independently without enforcing Gene "
    "Ontology true-path DAG consistency; labels should be ancestor-propagated during preprocessing.",
    "Upstream trapezoidal PR integration (code/auc.m) omits the recall=0 anchor, capping a term with "
    "P test positives at (P-1)/P; both standard anchored AUPR and upstream unanchored AUPR are reported.",
)


@dataclass(frozen=True)
class MultiNetworkData:
    """Aligned collection of interaction networks over a shared ordered protein list."""

    proteins: list[str]
    network_names: list[str]
    adjacencies: list[np.ndarray]


@dataclass(frozen=True)
class AspectAnnotationData:
    """Multi-label binary annotations and optional explicit train/valid/test indices."""

    terms: list[str]
    labels: np.ndarray  # uint8 shape (n_proteins, n_terms)
    train_idx: np.ndarray | None = None
    valid_idx: np.ndarray | None = None
    test_idx: np.ndarray | None = None


def check_training_allowed() -> None:
    """Abort fitting when PROTFUNC_NO_TRAIN is set in the environment."""
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError(
            "Training disabled with PROTFUNC_NO_TRAIN: run fitting in an allowed job "
            "or pass evaluate_only=True"
        )


def _validate_common_svm_and_replay_params(
    merged: dict[str, Any],
    raw: Mapping[str, Any],
    defaults: Mapping[str, Any],
) -> None:
    for bkey in ("scale_embeddings", "use_precomputed_embeddings", "evaluate_only"):
        if bkey in merged and not isinstance(merged[bkey], bool):
            raise ValueError(f"{bkey} must be a boolean, got {merged[bkey]!r}")
    if merged.get("evaluate_only") and merged.get("use_precomputed_embeddings"):
        raise ValueError("Cannot set both evaluate_only=True and use_precomputed_embeddings=True")

    if merged["svm_kernel"] not in SVM_KERNELS:
        raise ValueError(f"svm_kernel must be one of {SVM_KERNELS}, got {merged['svm_kernel']!r}")
    if merged["split"] not in SPLIT_MODES:
        raise ValueError(f"split must be one of {SPLIT_MODES}, got {merged['split']!r}")

    for grid_key in ("svm_c_grid", "svm_gamma_grid"):
        g = merged[grid_key]
        if isinstance(g, (str, bytes)) or not isinstance(g, Sequence) or len(g) == 0:
            raise ValueError(f"{grid_key} must be a non-empty list of positive floats")
        clean_g: list[float] = []
        for item in g:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not np.isfinite(float(item)) or float(item) <= 0.0:
                raise ValueError(f"{grid_key} entries must be positive finite numbers, got {item!r}")
            clean_g.append(float(item))
        merged[grid_key] = clean_g

    if isinstance(merged["cv_folds"], bool) or not isinstance(merged["cv_folds"], int) or merged["cv_folds"] < 2:
        raise ValueError("cv_folds must be an integer >= 2")
    if isinstance(merged["top_k_f1"], bool) or not isinstance(merged["top_k_f1"], int) or merged["top_k_f1"] < 1:
        raise ValueError("top_k_f1 must be an integer >= 1")
    if isinstance(merged["seed"], bool) or not isinstance(merged["seed"], int):
        raise ValueError("seed must be an integer")

    if "decision_threshold" in merged:
        dt = merged["decision_threshold"]
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not np.isfinite(float(dt)) or not (0.0 <= float(dt) <= 1.0):
            raise ValueError("decision_threshold must lie in [0, 1]")
        merged["decision_threshold"] = float(dt)

    if (
        merged["svm_kernel"] in ("linear", "cosine")
        and "svm_gamma_grid" in raw
        and merged["svm_gamma_grid"] != list(defaults["svm_gamma_grid"])
    ):
        raise ValueError(f"svm_gamma_grid has no effect when svm_kernel={merged['svm_kernel']!r}")

    if merged.get("evaluate_only"):
        allowed_eval = {"evaluate_only", "top_k_f1", "decision_threshold", "device"}
        ignored = sorted(
            k for k in raw if k not in allowed_eval and merged[k] != defaults[k]
        )
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}; "
                "set evaluate_only=False to fit embeddings/SVMs"
            )


def resolve_params(config: Mapping[str, Any] | None, defaults: Mapping[str, Any] = DEFAULT_PARAMS) -> dict[str, Any]:
    """Merge recipe params with defaults and reject unknown or invalid parameter values."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = sorted(set(raw) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {unknown}")
    merged = {k: (list(v) if isinstance(v, list) else v) for k, v in defaults.items()}
    merged.update(raw)
    _validate_common_svm_and_replay_params(merged, raw, defaults)

    if "restart_prob" in merged:
        rp = merged["restart_prob"]
        if isinstance(rp, bool) or not isinstance(rp, (int, float)) or not np.isfinite(float(rp)) or not (0.0 < float(rp) <= 1.0):
            raise ValueError("restart_prob must lie in (0, 1]")
        merged["restart_prob"] = float(rp)
    if "ndim" in merged:
        if isinstance(merged["ndim"], bool) or not isinstance(merged["ndim"], int) or merged["ndim"] < 1:
            raise ValueError("ndim must be a positive integer")
    if "svd_approx" in merged:
        if not isinstance(merged["svd_approx"], bool):
            raise ValueError("svd_approx must be a boolean")
    if "max_iter" in merged:
        if isinstance(merged["max_iter"], bool) or not isinstance(merged["max_iter"], int) or merged["max_iter"] < 1:
            raise ValueError("max_iter must be a positive integer")
    if (
        merged.get("svd_approx") is True
        and "max_iter" in raw
        and merged["max_iter"] != defaults["max_iter"]
    ):
        raise ValueError("max_iter only applies when svd_approx=False (L-BFGS optimization)")
    if merged.get("use_precomputed_embeddings"):
        for mkey in ("restart_prob", "svd_approx", "max_iter"):
            if mkey in raw and merged[mkey] != defaults[mkey]:
                raise ValueError(f"{mkey} has no effect when use_precomputed_embeddings=True")
    return merged


def validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return resolve_params(config, DEFAULT_PARAMS)


def prepare_adjacency(adj: np.ndarray | sp.spmatrix) -> tuple[np.ndarray, int, int]:
    """Validate, strip self-loops, and symmetrize a weighted adjacency matrix as in mashup.m.

    Returns ``(sym_adj, undirected_edges, isolated_nodes)`` prior to adding isolated self-loops.
    """
    a = np.asarray(adj.toarray() if sp.issparse(adj) else adj, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"Expected non-empty square adjacency matrix, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("Adjacency matrix contains non-finite values")
    if (a < 0).any():
        raise ValueError("Adjacency matrix must have non-negative edge weights")
    a = a.copy()
    np.fill_diagonal(a, 0.0)
    if not np.array_equal(a, a.T):
        a = a + a.T
    deg = a.sum(axis=0)
    isolated = int(np.count_nonzero(deg == 0.0))
    undirected_edges = int(np.count_nonzero(np.triu(a, k=1) > 0.0))
    return a, undirected_edges, isolated


def rwr(adj: np.ndarray | sp.spmatrix, restart_prob: float = 0.5) -> np.ndarray:
    """Stationary Random Walk with Restart matrix matching Mashup's ``code/rwr.m``.

    Column ``j`` of the returned ``(n, n)`` matrix ``Q`` is the equilibrium probability
    distribution of an RWR starting from node ``j`` with restart probability ``restart_prob``:
    ``Q = r * (I - (1 - r) * P)^(-1)`` where ``P = A * D^(-1)`` is column-stochastic after
    removing self-loops and placing a unit self-loop on isolated nodes.
    """
    if not (0.0 < restart_prob <= 1.0) or not np.isfinite(restart_prob):
        raise ValueError(f"restart_prob must lie in (0, 1], got {restart_prob}")
    a, _, _ = prepare_adjacency(adj)
    n = a.shape[0]
    col_sum = a.sum(axis=0)
    isolated = col_sum == 0.0
    if np.any(isolated):
        a[isolated, isolated] = 1.0
        col_sum = a.sum(axis=0)
    p = a / col_sum[None, :]
    eye = np.eye(n, dtype=np.float64)
    q = la.solve(eye - (1.0 - float(restart_prob)) * p, float(restart_prob) * eye)
    q = np.maximum(q, 0.0)
    q /= q.sum(axis=0, keepdims=True)
    return q


def _canonicalize_eigenvectors(vecs: np.ndarray) -> np.ndarray:
    """Fix column signs so the largest-magnitude coordinate of each eigenvector is positive."""
    out = vecs.copy()
    for col in range(out.shape[1]):
        v = out[:, col]
        pivot = int(np.argmax(np.abs(v)))
        if v[pivot] < 0.0:
            out[:, col] = -v
    return out


def mashup_svd(
    adjacencies: Sequence[np.ndarray | sp.spmatrix],
    ndim: int = 500,
    restart_prob: float = 0.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute fused Mashup embeddings via the log-diffusion SVD formulation (``mashup.m``).

    For each network ``k``, computes ``Q_k = rwr(A_k, restart_prob)`` and ``R_k = ln(Q_k + 1/n)``,
    accumulates ``G = sum_k R_k @ R_k.T``, and returns ``X = U_d * (lambda_d ** 0.25)`` of shape
    ``(n, min(ndim, n))`` together with the per-network diffusion matrices ``[Q_1, ..., Q_M]``.
    """
    if not adjacencies:
        raise ValueError("Expected at least one network adjacency matrix")
    if ndim < 1:
        raise ValueError(f"ndim must be >= 1, got {ndim}")
    diffusions = [rwr(a, restart_prob=restart_prob) for a in adjacencies]
    n = diffusions[0].shape[0]
    if any(q.shape != (n, n) for q in diffusions):
        raise ValueError("All networks must have identical node dimension")
    gram = np.zeros((n, n), dtype=np.float64)
    smooth = 1.0 / float(n)
    for q in diffusions:
        r_mat = np.log(q + smooth)
        gram += r_mat @ r_mat.T
    gram = 0.5 * (gram + gram.T)
    d = min(int(ndim), n)
    eigvals, eigvecs = la.eigh(gram, subset_by_index=(n - d, n - 1))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = _canonicalize_eigenvectors(eigvecs[:, order])
    scales = np.power(eigvals, 0.25)
    embeddings = eigvecs * scales[None, :]
    return embeddings, diffusions


def mashup_kl_loss_and_grad(
    params: np.ndarray,
    q_concat: np.ndarray,
    ndim: int,
) -> tuple[float, np.ndarray]:
    """Multinomial logistic KL-divergence objective and gradient matching ``vector_embedding.m``.

    ``q_concat`` has shape ``(M * n, n)`` with each column summing to 1 (stacked ``Q_k / M``).
    ``params`` packs ``W`` of shape ``(ndim, n)`` (shared gene vectors) followed by ``X`` of
    shape ``(ndim, M * n)`` (network-specific context vectors) in column-major/contiguous blocks.
    """
    n_context_rows, n_genes = q_concat.shape
    split = ndim * n_genes
    w = params[:split].reshape(ndim, n_genes)
    x = params[split:].reshape(ndim, n_context_rows)

    logits = x.T @ w  # (M * n, n)
    logits_shifted = logits - logits.max(axis=0, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    log_z = np.log(exp_logits.sum(axis=0, keepdims=True))
    log_p = logits_shifted - log_z
    p = exp_logits / exp_logits.sum(axis=0, keepdims=True)

    mask = q_concat > 0.0
    q_pos = q_concat[mask]
    kl = float(np.sum(q_pos * (np.log(q_pos) - log_p[mask])))

    diff = p - q_concat  # (M * n, n)
    grad_w = x @ diff  # (ndim, n)
    grad_x = w @ diff.T  # (ndim, M * n)
    grad = np.concatenate([grad_w.ravel(), grad_x.ravel()])
    return kl, grad


def mashup_lbfgs(
    adjacencies: Sequence[np.ndarray | sp.spmatrix],
    ndim: int = 500,
    restart_prob: float = 0.5,
    max_iter: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Compute fused Mashup embeddings via L-BFGS-B KL-divergence minimization."""
    if not adjacencies:
        raise ValueError("Expected at least one network adjacency matrix")
    if ndim < 1 or max_iter < 1:
        raise ValueError("ndim and max_iter must be >= 1")
    diffusions = [rwr(a, restart_prob=restart_prob) for a in adjacencies]
    n = diffusions[0].shape[0]
    if any(q.shape != (n, n) for q in diffusions):
        raise ValueError("All networks must have identical node dimension")
    d = min(int(ndim), n)
    q_concat = np.vstack(diffusions) / float(len(diffusions))
    n_rows = q_concat.shape[0]
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-0.05, 0.05, size=d * (n + n_rows))
    res = opt.minimize(
        mashup_kl_loss_and_grad,
        x0,
        args=(q_concat, d),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8},
    )
    w_opt = res.x[: d * n].reshape(d, n)
    return w_opt.T.copy(), diffusions, float(res.fun)


def minmax_scale_columns(x: np.ndarray) -> np.ndarray:
    """Scale each column independently to ``[0, 1]``, mapping constant columns to ``0.0``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D matrix for min-max scaling, got shape {arr.shape}")
    lo = arr.min(axis=0, keepdims=True)
    hi = arr.max(axis=0, keepdims=True)
    span = hi - lo
    out = np.zeros_like(arr, dtype=np.float64)
    np.divide(arr - lo, span, out=out, where=span > 0.0)
    return np.clip(out, 0.0, 1.0)


def kernel_gram(
    x: np.ndarray,
    y: np.ndarray | None = None,
    *,
    kernel: str = "rbf",
    gamma: float = 0.1,
) -> np.ndarray:
    """Compute precomputed RBF, linear, cosine, or polynomial kernel Gram matrix."""
    xa = np.asarray(x, dtype=np.float64)
    ya = xa if y is None else np.asarray(y, dtype=np.float64)
    if kernel == "linear":
        return xa @ ya.T
    if kernel == "cosine":
        xn = np.linalg.norm(xa, axis=1, keepdims=True)
        yn = np.linalg.norm(ya, axis=1, keepdims=True)
        xa_u = np.divide(xa, xn, out=np.zeros_like(xa), where=xn > 0.0)
        ya_u = np.divide(ya, yn, out=np.zeros_like(ya), where=yn > 0.0)
        return xa_u @ ya_u.T
    if kernel == "poly":
        if gamma <= 0.0 or not np.isfinite(gamma):
            raise ValueError(f"Polynomial gamma must be positive, got {gamma}")
        return (float(gamma) * (xa @ ya.T) + 1.0) ** 2
    if kernel != "rbf":
        raise ValueError(f"Unsupported SVM kernel {kernel!r}; expected one of {SVM_KERNELS}")
    if gamma <= 0.0 or not np.isfinite(gamma):
        raise ValueError(f"RBF gamma must be positive, got {gamma}")
    x_norm = np.sum(xa * xa, axis=1, keepdims=True)
    y_norm = np.sum(ya * ya, axis=1, keepdims=True).T
    sq_dist = np.maximum(x_norm + y_norm - 2.0 * (xa @ ya.T), 0.0)
    return np.exp(-float(gamma) * sq_dist)


def upstream_real_aupr(label: np.ndarray, score: np.ndarray) -> float:
    """Exact unanchored trapezoidal PR area from ``code/auc.m`` and ``deepNF/validation.py``."""
    y = (np.asarray(label).ravel() > 0).astype(np.float64)
    s = np.asarray(score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"Label/score shape mismatch: {y.shape} vs {s.shape}")
    pos = int(np.count_nonzero(y))
    if pos == 0 or len(y) == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    pp = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    recall = tp / float(pos)
    precision = tp / pp
    if _TRAPEZOID is not None:
        return float(_TRAPEZOID(precision, recall))
    return float(np.sum(0.5 * (precision[1:] + precision[:-1]) * np.diff(recall)))


def average_precision(label: np.ndarray, score: np.ndarray) -> float:
    """Tie-grouped standard Average Precision (recall anchored at 0; perfect ranking = 1.0)."""
    y = (np.asarray(label).ravel() > 0).astype(np.int64)
    s = np.asarray(score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"Label/score shape mismatch: {y.shape} vs {s.shape}")
    pos = int(y.sum())
    if pos == 0 or len(y) == 0:
        return 0.0
    unique_neg_scores, inv = np.unique(-s, return_inverse=True)
    counts = np.bincount(inv, minlength=len(unique_neg_scores))
    hits = np.bincount(inv[y == 1], minlength=len(unique_neg_scores))
    active = np.flatnonzero(hits > 0)
    cum_counts = np.cumsum(counts)
    cum_hits = np.cumsum(hits)
    prec_at_bins = cum_hits[active] / cum_counts[active]
    return float(np.dot(prec_at_bins, hits[active]) / float(pos))


def protein_fmax(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """CAFA-style protein-centric Fmax across thresholds 0.01..0.99."""
    truth = np.asarray(y_true) > 0
    scores = np.asarray(y_score, dtype=np.float64)
    row_totals = truth.sum(axis=1)
    keep = row_totals > 0
    if not np.any(keep):
        return 0.0
    truth = truth[keep]
    scores = scores[keep]
    row_totals = row_totals[keep].astype(np.float64)
    best = 0.0
    for tau in np.arange(0.01, 1.00, 0.01):
        calls = scores >= float(tau)
        pred_counts = calls.sum(axis=1)
        active = pred_counts > 0
        if not np.any(active):
            continue
        tp = (calls & truth).sum(axis=1).astype(np.float64)
        precision = float(np.mean(tp[active] / pred_counts[active]))
        recall = float(np.mean(tp / row_totals))
        if precision + recall > 0.0:
            best = max(best, 2.0 * precision * recall / (precision + recall))
    return float(best)


def evaluate_multilabel(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    *,
    top_k: int = 3,
) -> dict[str, float]:
    """Compute multi-label function prediction metrics for Mashup and deepNF."""
    truth = (np.asarray(y_true) > 0).astype(np.uint8)
    scores = np.asarray(y_score, dtype=np.float64)
    preds = (np.asarray(y_pred) > 0).astype(np.uint8)
    if truth.ndim != 2 or truth.shape != scores.shape or truth.shape != preds.shape:
        raise ValueError(f"Mismatched evaluation shapes: {truth.shape}, {scores.shape}, {preds.shape}")
    n_samples, n_terms = truth.shape
    if n_samples == 0 or n_terms == 0:
        return {
            "micro_aupr": 0.0,
            "macro_aupr": 0.0,
            "upstream_micro_aupr": 0.0,
            "upstream_macro_aupr": 0.0,
            "top3_f1": 0.0,
            "top1_acc": 0.0,
            "subset_acc": 0.0,
            "fmax": 0.0,
        }

    micro_ap = average_precision(truth, scores)
    upstream_micro = upstream_real_aupr(truth, scores)

    active_terms = [t for t in range(n_terms) if int(truth[:, t].sum()) > 0]
    if active_terms:
        macro_ap = float(np.mean([average_precision(truth[:, t], scores[:, t]) for t in active_terms]))
        upstream_macro = float(
            np.mean([upstream_real_aupr(truth[:, t], scores[:, t]) for t in active_terms])
        )
    else:
        macro_ap = 0.0
        upstream_macro = 0.0

    # Top-1 accuracy (Cho et al. 2016 evaluate_performance.m)
    top1_cols = np.argmax(scores, axis=1)
    top1_acc = float(np.mean(truth[np.arange(n_samples), top1_cols] > 0))

    # Subset accuracy (Gligorijevic et al. 2018 validation.py)
    subset_acc = float(np.mean(np.all(preds == truth, axis=1)))

    # Top-k micro-F1 (alpha = 3 in both Cho 2016 and Gligorijevic 2018)
    k = min(max(int(top_k), 1), n_terms)
    top_calls = np.zeros_like(truth)
    for row in range(n_samples):
        # Deterministic descending tie-break by column index
        chosen = np.argsort(-scores[row], kind="mergesort")[:k]
        top_calls[row, chosen] = 1
    tp = int(np.count_nonzero((top_calls == 1) & (truth == 1)))
    fp = int(np.count_nonzero((top_calls == 1) & (truth == 0)))
    fn = int(np.count_nonzero((top_calls == 0) & (truth == 1)))
    denom = 2 * tp + fp + fn
    top3_f1 = float(2 * tp / denom) if denom > 0 else 0.0

    return {
        "micro_aupr": float(micro_ap),
        "macro_aupr": float(macro_ap),
        "upstream_micro_aupr": float(upstream_micro),
        "upstream_macro_aupr": float(upstream_macro),
        "top3_f1": float(top3_f1),
        "top1_acc": float(top1_acc),
        "subset_acc": float(subset_acc),
        "fmax": float(protein_fmax(truth, scores)),
    }


def fit_predict_ovr_svm(
    k_train: np.ndarray,
    y_train: np.ndarray,
    k_eval: np.ndarray,
    *,
    c: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit per-term LIBSVM classifiers on precomputed Gram matrix ``k_train`` and score ``k_eval``."""
    check_training_allowed()
    y_tr = (np.asarray(y_train) > 0).astype(np.int32)
    n_train, n_terms = y_tr.shape
    n_eval = k_eval.shape[0]
    scores = np.zeros((n_eval, n_terms), dtype=np.float64)
    preds = np.zeros((n_eval, n_terms), dtype=np.uint8)
    fitted_terms = 0

    for t in range(n_terms):
        col = y_tr[:, t]
        n_pos = int(col.sum())
        if n_pos == 0:
            continue
        if n_pos == n_train:
            scores[:, t] = 1.0
            preds[:, t] = 1
            continue
        fitted_terms += 1
        if _SVC_HAS_PROBABILITY:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                clf = svm.SVC(C=float(c), kernel="precomputed", probability=True, random_state=int(seed))
                clf.fit(k_train, col)
                prob = clf.predict_proba(k_eval)
                pos_idx = int(np.flatnonzero(clf.classes_ == 1)[0])
                scores[:, t] = prob[:, pos_idx]
                preds[:, t] = (clf.predict(k_eval) > 0).astype(np.uint8)
        else:  # pragma: no cover - forward compatibility for scikit-learn >= 1.11
            n_min = min(n_pos, n_train - n_pos)
            base = svm.SVC(C=float(c), kernel="precomputed", random_state=int(seed))
            if n_min >= 2:
                cal = CalibratedClassifierCV(base, cv=min(5, n_min), ensemble=False)
                cal.fit(k_train, col)
                prob = cal.predict_proba(k_eval)
                pos_idx = int(np.flatnonzero(cal.classes_ == 1)[0])
                scores[:, t] = prob[:, pos_idx]
                preds[:, t] = (cal.predict(k_eval) > 0).astype(np.uint8)
            else:
                base.fit(k_train, col)
                dec = np.asarray(base.decision_function(k_eval), dtype=np.float64)
                scores[:, t] = 1.0 / (1.0 + np.exp(-np.clip(dec, -40.0, 40.0)))
                preds[:, t] = (base.predict(k_eval) > 0).astype(np.uint8)

    return np.clip(scores, 0.0, 1.0), preds, fitted_terms


def _select_svm_hyperparams(
    grams: Mapping[float, np.ndarray],
    labels: np.ndarray,
    train_idx: np.ndarray,
    valid_idx: np.ndarray | None,
    *,
    c_grid: Sequence[float],
    gamma_grid: Sequence[float],
    cv_folds: int,
    seed: int,
) -> tuple[float, float, float]:
    """Select ``(C, gamma)`` maximizing validation or nested-CV median micro-AUPR."""
    best_c = float(c_grid[0])
    best_g = float(gamma_grid[0])
    best_score = -1.0

    if valid_idx is not None and len(valid_idx) > 0:
        y_tr = labels[train_idx]
        y_va = labels[valid_idx]
        for c in c_grid:
            for g in gamma_grid:
                k_mat = grams[float(g)]
                k_tr = k_mat[np.ix_(train_idx, train_idx)]
                k_va = k_mat[np.ix_(valid_idx, train_idx)]
                va_scores, _, _ = fit_predict_ovr_svm(k_tr, y_tr, k_va, c=float(c), seed=seed)
                val_ap = average_precision(y_va, va_scores)
                if val_ap > best_score:
                    best_score = val_ap
                    best_c = float(c)
                    best_g = float(g)
        return best_c, best_g, float(max(best_score, 0.0))

    if len(train_idx) < 2 or cv_folds < 2:
        return best_c, best_g, 0.0

    n_splits = min(int(cv_folds), len(train_idx))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    inner_splits = list(kf.split(train_idx))
    best_key = (-1.0, -1.0)
    for c in c_grid:
        for g in gamma_grid:
            k_mat = grams[float(g)]
            fold_aps = []
            for inner_tr, inner_va in inner_splits:
                tr_nodes = train_idx[inner_tr]
                va_nodes = train_idx[inner_va]
                k_tr = k_mat[np.ix_(tr_nodes, tr_nodes)]
                k_va = k_mat[np.ix_(va_nodes, tr_nodes)]
                va_scores, _, _ = fit_predict_ovr_svm(
                    k_tr, labels[tr_nodes], k_va, c=float(c), seed=seed
                )
                fold_aps.append(average_precision(labels[va_nodes], va_scores))
            med_ap = float(np.median(fold_aps))
            mean_ap = float(np.mean(fold_aps))
            if (med_ap, mean_ap) > best_key:
                best_key = (med_ap, mean_ap)
                best_score = med_ap
                best_c = float(c)
                best_g = float(g)
    return best_c, best_g, float(max(best_score, 0.0))


def select_and_evaluate_svm(
    scaled_embeddings: np.ndarray,
    proteins: Sequence[str],
    annot: AspectAnnotationData,
    *,
    kernel: str = "rbf",
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
    gamma_grid: Sequence[float] = (0.001, 0.01, 0.1, 1.0),
    cv_folds: int = 5,
    top_k_f1: int = 3,
    split_mode: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train One-vs-Rest SVMs on scaled node embeddings under explicit split or k-fold CV."""
    if not c_grid:
        raise ValueError("svm_c_grid must be non-empty")
    gammas = [0.0] if kernel == "linear" else [float(g) for g in gamma_grid]
    if not gammas:
        raise ValueError("svm_gamma_grid must be non-empty")

    grams = {g: kernel_gram(scaled_embeddings, kernel=kernel, gamma=(1.0 if g == 0.0 else g)) for g in gammas}
    has_explicit = annot.train_idx is not None and annot.test_idx is not None
    if split_mode not in ("auto", "explicit", "cv"):
        raise ValueError(f"split must be 'auto', 'explicit', or 'cv', got {split_mode!r}")
    use_explicit = has_explicit if split_mode == "auto" else (split_mode == "explicit")

    if use_explicit:
        if not has_explicit:
            raise ValueError("split='explicit' requested, but train/test indices were not provided")
        tr_idx = np.asarray(annot.train_idx, dtype=np.int64)
        va_idx = (
            np.asarray(annot.valid_idx, dtype=np.int64)
            if annot.valid_idx is not None and len(annot.valid_idx) > 0
            else None
        )
        te_idx = np.asarray(annot.test_idx, dtype=np.int64)
        if len(tr_idx) == 0 or len(te_idx) == 0:
            raise ValueError("Explicit split requires non-empty train and test protein sets")
        c_opt, g_opt, sel_ap = _select_svm_hyperparams(
            grams,
            annot.labels,
            tr_idx,
            va_idx,
            c_grid=c_grid,
            gamma_grid=gammas,
            cv_folds=cv_folds,
            seed=seed,
        )
        k_best = grams[g_opt]
        scores, preds, fitted_terms = fit_predict_ovr_svm(
            k_best[np.ix_(tr_idx, tr_idx)],
            annot.labels[tr_idx],
            k_best[np.ix_(te_idx, tr_idx)],
            c=c_opt,
            seed=seed,
        )
        y_test = annot.labels[te_idx]
        metrics = evaluate_multilabel(y_test, scores, preds, top_k=top_k_f1)
        return {
            "split_mode": "explicit_with_valid" if va_idx is not None else "explicit",
            "eval_proteins": [proteins[int(i)] for i in te_idx],
            "eval_labels": y_test,
            "scores": scores,
            "preds": preds,
            "fitted_terms": int(fitted_terms),
            "train_count": int(len(tr_idx)),
            "valid_count": int(len(va_idx)) if va_idx is not None else 0,
            "test_count": int(len(te_idx)),
            "selected_svm": {
                "kernel": kernel,
                "C": float(c_opt),
                "gamma": float(g_opt),
                "selection_micro_aupr": float(sel_ap),
            },
            "metrics": metrics,
        }

    # Cross-validation over annotated proteins (matching cross_validation.m & validation.py)
    annotated_idx = np.flatnonzero(annot.labels.sum(axis=1) > 0)
    if len(annotated_idx) < 2:
        raise ValueError("Cross-validation requires at least 2 positively annotated proteins")
    n_splits = min(max(int(cv_folds), 2), len(annotated_idx))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))

    oof_scores = np.zeros((len(annotated_idx), len(annot.terms)), dtype=np.float64)
    oof_preds = np.zeros((len(annotated_idx), len(annot.terms)), dtype=np.uint8)
    fold_metrics: list[dict[str, float]] = []
    fold_selections: list[dict[str, float | str]] = []
    fitted_counts: list[int] = []

    for fold_num, (rel_tr, rel_te) in enumerate(kf.split(annotated_idx)):
        tr_nodes = annotated_idx[rel_tr]
        te_nodes = annotated_idx[rel_te]
        c_opt, g_opt, sel_ap = _select_svm_hyperparams(
            grams,
            annot.labels,
            tr_nodes,
            None,
            c_grid=c_grid,
            gamma_grid=gammas,
            cv_folds=n_splits,
            seed=seed + fold_num,
        )
        k_best = grams[g_opt]
        f_scores, f_preds, f_fitted = fit_predict_ovr_svm(
            k_best[np.ix_(tr_nodes, tr_nodes)],
            annot.labels[tr_nodes],
            k_best[np.ix_(te_nodes, tr_nodes)],
            c=c_opt,
            seed=seed,
        )
        oof_scores[rel_te] = f_scores
        oof_preds[rel_te] = f_preds
        fitted_counts.append(int(f_fitted))
        fold_metrics.append(
            evaluate_multilabel(annot.labels[te_nodes], f_scores, f_preds, top_k=top_k_f1)
        )
        fold_selections.append(
            {
                "fold": int(fold_num + 1),
                "kernel": kernel,
                "C": float(c_opt),
                "gamma": float(g_opt),
                "selection_micro_aupr": float(sel_ap),
            }
        )

    y_eval = annot.labels[annotated_idx]
    mean_metrics = {
        key: float(np.mean([m[key] for m in fold_metrics])) for key in fold_metrics[0]
    }
    oof_overall = evaluate_multilabel(y_eval, oof_scores, oof_preds, top_k=top_k_f1)
    return {
        "split_mode": "cv",
        "eval_proteins": [proteins[int(i)] for i in annotated_idx],
        "eval_labels": y_eval,
        "scores": oof_scores,
        "preds": oof_preds,
        "fitted_terms": int(max(fitted_counts, default=0)),
        "train_count": int(len(annotated_idx)),
        "valid_count": 0,
        "test_count": int(len(annotated_idx)),
        "selected_svm": {"folds": fold_selections},
        "metrics": mean_metrics,
        "oof_metrics": oof_overall,
    }


def _load_sparse_npz_no_pickle(path: Path) -> np.ndarray:
    """Load a SciPy sparse NPZ file safely using allow_pickle=False."""
    with np.load(path, allow_pickle=False) as z:
        fmt = z["format"].item()
        if isinstance(fmt, bytes):
            fmt = fmt.decode("ascii")
        shape = tuple(int(v) for v in z["shape"])
        if fmt == "csr":
            mat = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
        elif fmt == "csc":
            mat = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
        elif fmt == "coo":
            mat = sp.coo_matrix((z["data"], (z["row"], z["col"])), shape=shape)
        else:
            raise ValueError(f"Unsupported sparse NPZ format {fmt!r} in {path}")
        return np.asarray(mat.toarray(), dtype=np.float64)


def _load_edgelist(path: Path, proteins: Sequence[str]) -> np.ndarray:
    """Load a 2- or 3-column whitespace/TSV edge list using protein IDs or 1-based indices."""
    n = len(proteins)
    index = {pid: i for i, pid in enumerate(proteins)}
    mat = np.zeros((n, n), dtype=np.float64)
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) not in (2, 3):
            raise ValueError(f"{path}:{lineno}: expected 2 or 3 columns (u v [weight]), got {len(parts)}")
        u_tok, v_tok = parts[0], parts[1]
        weight = float(parts[2]) if len(parts) == 3 else 1.0
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"{path}:{lineno}: edge weight must be finite and non-negative, got {weight}")
        if u_tok in index and v_tok in index:
            u, v = index[u_tok], index[v_tok]
        elif u_tok.isdigit() and v_tok.isdigit():
            u, v = int(u_tok) - 1, int(v_tok) - 1
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"{path}:{lineno}: 1-based node index out of range 1..{n}")
        else:
            raise ValueError(f"{path}:{lineno}: unknown protein identifier in ({u_tok!r}, {v_tok!r})")
        mat[u, v] += weight
    return mat


def load_multinetwork_inputs(root: Path) -> MultiNetworkData:
    """Load multi-network protein interaction graphs from ``root`` without pickle."""
    bundle = root / "networks.npz"
    if bundle.is_file():
        with np.load(bundle, allow_pickle=False) as z:
            if "proteins" not in z:
                raise ValueError(f"{bundle} must contain 'proteins'")
            proteins = [str(p) for p in z["proteins"].tolist()]
            if len(set(proteins)) != len(proteins) or not proteins:
                raise ValueError("Protein identifiers in networks.npz must be non-empty and unique")
            n = len(proteins)
            if "adjacencies" in z:
                adj_arr = np.asarray(z["adjacencies"], dtype=np.float64)
                if adj_arr.ndim == 2:
                    adj_arr = adj_arr[None, :, :]
                if adj_arr.ndim != 3 or adj_arr.shape[1:] != (n, n):
                    raise ValueError(
                        f"adjacencies in {bundle} must have shape (M, {n}, {n}), got {adj_arr.shape}"
                    )
                adjacencies = [adj_arr[i] for i in range(adj_arr.shape[0])]
            else:
                net_keys = sorted(k for k in z.files if k.startswith("net_") and k.endswith("_data"))
                if not net_keys:
                    raise ValueError(f"{bundle} must contain 'adjacencies' or sparse 'net_<i>_*' arrays")
                adjacencies = []
                for key in net_keys:
                    prefix = key[: -len("_data")]
                    mat = sp.csr_matrix(
                        (z[f"{prefix}_data"], z[f"{prefix}_indices"], z[f"{prefix}_indptr"]),
                        shape=(n, n),
                    )
                    adjacencies.append(np.asarray(mat.toarray(), dtype=np.float64))
            if "network_names" in z:
                names = [str(x) for x in z["network_names"].tolist()]
                if len(names) != len(adjacencies):
                    raise ValueError("network_names length does not match number of networks")
            else:
                names = [f"net_{i}" for i in range(len(adjacencies))]
            return MultiNetworkData(proteins=proteins, network_names=names, adjacencies=adjacencies)

    proteins_file = root / "proteins.txt"
    nets_dir = root / "networks"
    if proteins_file.is_file() and nets_dir.is_dir():
        proteins = [
            line.strip()
            for line in proteins_file.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if len(set(proteins)) != len(proteins) or not proteins:
            raise ValueError(f"{proteins_file} must list unique, non-empty protein IDs")
        net_files = sorted(
            p for p in nets_dir.iterdir() if p.is_file() and p.suffix in (".npz", ".tsv", ".txt")
        )
        if not net_files:
            raise ValueError(f"No network files (.npz, .tsv, .txt) found under {nets_dir}")
        adjacencies = []
        names = []
        for nf in net_files:
            names.append(nf.stem)
            if nf.suffix == ".npz":
                mat = _load_sparse_npz_no_pickle(nf)
                if mat.shape != (len(proteins), len(proteins)):
                    raise ValueError(f"{nf} shape {mat.shape} != ({len(proteins)}, {len(proteins)})")
                adjacencies.append(mat)
            else:
                adjacencies.append(_load_edgelist(nf, proteins))
        return MultiNetworkData(proteins=proteins, network_names=names, adjacencies=adjacencies)

    raise FileNotFoundError(
        f"Expected either {bundle} or ({proteins_file} + {nets_dir}/) for multi-network inputs"
    )


def _resolve_split_indices(
    z: Any,
    prefix: str,
    protein_index: Mapping[str, int],
    n_proteins: int,
) -> np.ndarray | None:
    idx_key = f"{prefix}_idx"
    ids_key = f"{prefix}_ids"
    if idx_key in z:
        arr = np.asarray(z[idx_key], dtype=np.int64).ravel()
        if len(arr) and ((arr < 0).any() or (arr >= n_proteins).any()):
            raise ValueError(f"{idx_key} contains out-of-range node index")
        if len(set(arr.tolist())) != len(arr):
            raise ValueError(f"{idx_key} contains duplicate indices")
        return arr
    if ids_key in z:
        ids = [str(p) for p in z[ids_key].tolist()]
        missing = [p for p in ids if p not in protein_index]
        if missing:
            raise ValueError(f"{ids_key} references unknown proteins, e.g. {missing[:3]}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{ids_key} contains duplicate protein IDs")
        return np.asarray([protein_index[p] for p in ids], dtype=np.int64)
    return None


def load_aspect_annotations(
    root: Path,
    aspect: str,
    proteins: Sequence[str],
) -> AspectAnnotationData:
    """Load multi-label annotations and optional explicit split for ``aspect`` without pickle."""
    if not aspect or not aspect.strip():
        raise ValueError("aspect must be a non-empty string")
    protein_index = {pid: i for i, pid in enumerate(proteins)}
    n_proteins = len(proteins)

    for candidate in (root / f"{aspect}_labels.npz", root / f"labels_{aspect}.npz"):
        if candidate.is_file():
            with np.load(candidate, allow_pickle=False) as z:
                if "terms" not in z:
                    raise ValueError(f"{candidate} must contain 'terms'")
                terms = [str(t) for t in z["terms"].tolist()]
                if not terms or len(set(terms)) != len(terms):
                    raise ValueError(f"{candidate} 'terms' must be non-empty and unique")
                if "proteins" in z:
                    label_proteins = [str(p) for p in z["proteins"].tolist()]
                    if label_proteins != list(proteins):
                        raise ValueError(f"{candidate} 'proteins' order disagrees with network proteins")
                if "labels" in z:
                    raw = np.asarray(z["labels"])
                    if raw.shape != (n_proteins, len(terms)):
                        raise ValueError(
                            f"{candidate} 'labels' shape {raw.shape} != ({n_proteins}, {len(terms)})"
                        )
                    labels = (raw > 0).astype(np.uint8)
                elif {"data", "indices", "indptr"}.issubset(z.files):
                    mat = sp.csr_matrix(
                        (z["data"], z["indices"], z["indptr"]), shape=(n_proteins, len(terms))
                    )
                    labels = (np.asarray(mat.toarray()) > 0).astype(np.uint8)
                else:
                    raise ValueError(f"{candidate} must contain dense 'labels' or CSR arrays")

                tr = _resolve_split_indices(z, "train", protein_index, n_proteins)
                va = _resolve_split_indices(z, "valid", protein_index, n_proteins)
                te = _resolve_split_indices(z, "test", protein_index, n_proteins)
                if tr is not None and te is not None:
                    if set(tr.tolist()) & set(te.tolist()):
                        raise ValueError("Train and test splits overlap")
                    if va is not None and (
                        (set(tr.tolist()) & set(va.tolist())) or (set(va.tolist()) & set(te.tolist()))
                    ):
                        raise ValueError("Validation split overlaps with train or test split")
                return AspectAnnotationData(
                    terms=terms, labels=labels, train_idx=tr, valid_idx=va, test_idx=te
                )

    tsv_path = root / f"{aspect}_annotations.tsv"
    if tsv_path.is_file():
        pairs: list[tuple[int, str]] = []
        discovered_terms: set[str] = set()
        for lineno, raw in enumerate(tsv_path.read_text().splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"{tsv_path}:{lineno}: expected 'protein_id term_id'")
            pid, tid = parts[0], parts[1]
            val = float(parts[2]) if len(parts) >= 3 else 1.0
            if pid not in protein_index:
                raise ValueError(f"{tsv_path}:{lineno}: unknown protein {pid!r}")
            if val > 0.0:
                pairs.append((protein_index[pid], tid))
                discovered_terms.add(tid)

        terms_file = root / f"{aspect}_terms.txt"
        if terms_file.is_file():
            terms = [
                line.strip()
                for line in terms_file.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        else:
            terms = sorted(discovered_terms)
        if not terms or len(set(terms)) != len(terms):
            raise ValueError(f"No valid unique terms found for aspect {aspect!r}")
        term_index = {t: i for i, t in enumerate(terms)}
        labels = np.zeros((n_proteins, len(terms)), dtype=np.uint8)
        for p_idx, tid in pairs:
            if tid in term_index:
                labels[p_idx, term_index[tid]] = 1

        tr, va, te = None, None, None
        split_file = root / f"{aspect}_split.tsv"
        if split_file.is_file():
            buckets: dict[str, list[int]] = {"train": [], "valid": [], "test": []}
            seen: set[int] = set()
            for lineno, raw in enumerate(split_file.read_text().splitlines(), start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) != 2 or parts[1] not in buckets:
                    raise ValueError(
                        f"{split_file}:{lineno}: expected 'protein_id train|valid|test'"
                    )
                pid, fold = parts[0], parts[1]
                if pid not in protein_index:
                    raise ValueError(f"{split_file}:{lineno}: unknown protein {pid!r}")
                p_idx = protein_index[pid]
                if p_idx in seen:
                    raise ValueError(f"{split_file}:{lineno}: duplicate split assignment for {pid!r}")
                seen.add(p_idx)
                buckets[fold].append(p_idx)
            tr = np.asarray(buckets["train"], dtype=np.int64)
            va = np.asarray(buckets["valid"], dtype=np.int64) if buckets["valid"] else None
            te = np.asarray(buckets["test"], dtype=np.int64)
        return AspectAnnotationData(terms=terms, labels=labels, train_idx=tr, valid_idx=va, test_idx=te)

    raise FileNotFoundError(
        f"Expected {root / (aspect + '_labels.npz')} or {tsv_path} for aspect {aspect!r}"
    )


def evaluate_saved_predictions(
    root: Path,
    out: Path,
    aspect: str,
    *,
    method_name: str,
    params: Mapping[str, Any],
    limitations: Sequence[str],
    started: float,
) -> dict[str, Any]:
    """Score pre-existing predictions.npz without fitting (safe when PROTFUNC_NO_TRAIN=1)."""
    pred_path = out / "predictions.npz"
    if not pred_path.is_file():
        alt = root / f"{aspect}_predictions.npz"
        if alt.is_file():
            pred_path = alt
        else:
            raise FileNotFoundError(
                f"evaluate_only=True requires {out / 'predictions.npz'} or {alt}"
            )
    with np.load(pred_path, allow_pickle=False) as z:
        proteins = [str(p) for p in z["proteins"].tolist()]
        terms = [str(t) for t in z["terms"].tolist()]
        scores = np.asarray(z["scores"], dtype=np.float64)
        labels = (np.asarray(z["labels"]) > 0).astype(np.uint8)
        thresh = float(params.get("decision_threshold", 0.5))
        if "binary_predictions" in z and thresh == 0.5:
            preds = (np.asarray(z["binary_predictions"]) > 0).astype(np.uint8)
        else:
            preds = (scores >= thresh).astype(np.uint8)

    metrics = evaluate_multilabel(labels, scores, preds, top_k=int(params["top_k_f1"]))
    summary: dict[str, Any] = {
        "method": method_name,
        "protocol": "reference",
        "aspect": aspect,
        "mode": "evaluate_only",
        "split_mode": "evaluate_only",
        "counts": {
            "evaluated_proteins": int(len(proteins)),
            "terms": int(len(terms)),
            "annotations_total": int(labels.sum()),
        },
        "params": dict(params),
        "metrics": metrics,
        "artifacts": ["scores.json"],
        "elapsed_seconds": float(time.time() - started),
        "limitations": list(limitations),
    }
    (out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def save_method_outputs(
    out: Path,
    *,
    proteins: Sequence[str],
    network_names: Sequence[str],
    embeddings: np.ndarray,
    scaled_embeddings: np.ndarray,
    terms: Sequence[str],
    svm_result: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> None:
    """Persist pickle-free NPZ embeddings, predictions, and JSON summary to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "embeddings.npz",
        proteins=np.asarray(list(proteins), dtype=str),
        network_names=np.asarray(list(network_names), dtype=str),
        embeddings=np.asarray(embeddings, dtype=np.float32),
        scaled_embeddings=np.asarray(scaled_embeddings, dtype=np.float32),
    )
    np.savez_compressed(
        out / "predictions.npz",
        proteins=np.asarray(list(svm_result["eval_proteins"]), dtype=str),
        terms=np.asarray(list(terms), dtype=str),
        scores=np.asarray(svm_result["scores"], dtype=np.float32),
        binary_predictions=np.asarray(svm_result["preds"], dtype=np.uint8),
        labels=np.asarray(svm_result["eval_labels"], dtype=np.uint8),
    )
    (out / "scores.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run Mashup network fusion and multi-label SVM prediction for ``aspect``."""
    started = time.time()
    root_path, out_path = Path(root), Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_cfg = dict(config or {})
    params = resolve_params(raw_cfg, DEFAULT_PARAMS)

    if bool(params["evaluate_only"]):
        return evaluate_saved_predictions(
            root_path,
            out_path,
            aspect,
            method_name="mashup",
            params=params,
            limitations=LIMITATIONS,
            started=started,
        )

    check_training_allowed()

    kl_objective: float | None = None
    if bool(params["use_precomputed_embeddings"]):
        emb_file = root_path / "embeddings.npz"
        with np.load(emb_file, allow_pickle=False) as z:
            proteins = [str(p) for p in z["proteins"].tolist()]
            embeddings = np.asarray(z["embeddings"], dtype=np.float64)
            network_names = (
                [str(n) for n in z["network_names"].tolist()]
                if "network_names" in z
                else ["precomputed"]
            )
        if "ndim" in raw_cfg and embeddings.shape[1] != int(params["ndim"]):
            raise ValueError(
                f"Configured ndim={params['ndim']} does not match precomputed embeddings width {embeddings.shape[1]}"
            )
        edges_by_net: dict[str, int] = {}
        isolated_by_net: dict[str, int] = {}
    else:
        net_data = load_multinetwork_inputs(root_path)
        proteins = net_data.proteins
        network_names = net_data.network_names
        edges_by_net = {}
        isolated_by_net = {}
        for name, mat in zip(network_names, net_data.adjacencies, strict=True):
            _, n_edges, n_iso = prepare_adjacency(mat)
            edges_by_net[name] = int(n_edges)
            isolated_by_net[name] = int(n_iso)

        if bool(params["svd_approx"]):
            embeddings, _ = mashup_svd(
                net_data.adjacencies,
                ndim=int(params["ndim"]),
                restart_prob=float(params["restart_prob"]),
            )
        else:
            embeddings, _, kl_objective = mashup_lbfgs(
                net_data.adjacencies,
                ndim=int(params["ndim"]),
                restart_prob=float(params["restart_prob"]),
                max_iter=int(params["max_iter"]),
                seed=int(params["seed"]),
            )

    scaled_embeddings = (
        minmax_scale_columns(embeddings) if bool(params["scale_embeddings"]) else embeddings.copy()
    )
    annot = load_aspect_annotations(root_path, aspect, proteins)
    svm_result = select_and_evaluate_svm(
        scaled_embeddings,
        proteins,
        annot,
        kernel=str(params["svm_kernel"]),
        c_grid=[float(c) for c in params["svm_c_grid"]],
        gamma_grid=[float(g) for g in params["svm_gamma_grid"]],
        cv_folds=int(params["cv_folds"]),
        top_k_f1=int(params["top_k_f1"]),
        split_mode=str(params["split"]),
        seed=int(params["seed"]),
    )

    limitations = list(LIMITATIONS)
    if embeddings.shape[1] < int(params["ndim"]):
        limitations.append(
            f"Requested ndim={int(params['ndim'])} exceeded protein count {len(proteins)}; "
            f"effective embedding dimension was capped at {embeddings.shape[1]}."
        )

    summary: dict[str, Any] = {
        "method": "mashup",
        "protocol": "reference",
        "aspect": str(aspect),
        "mode": (
            "precomputed_embeddings_svm"
            if bool(params["use_precomputed_embeddings"])
            else "train_and_predict"
        ),
        "split_mode": str(svm_result["split_mode"]),
        "embedding_mode": (
            "precomputed"
            if bool(params["use_precomputed_embeddings"])
            else ("svd" if bool(params["svd_approx"]) else "lbfgs")
        ),
        "embedding_dim": int(embeddings.shape[1]),
        "counts": {
            "proteins": int(len(proteins)),
            "networks": int(len(network_names)),
            "edges_per_network": edges_by_net,
            "isolated_nodes_per_network": isolated_by_net,
            "terms": int(len(annot.terms)),
            "fitted_terms": int(svm_result["fitted_terms"]),
            "train_proteins": int(svm_result["train_count"]),
            "valid_proteins": int(svm_result["valid_count"]),
            "test_proteins": int(svm_result["test_count"]),
            "annotations_total": int(annot.labels.sum()),
        },
        "params": params,
        "selected_svm": svm_result["selected_svm"],
        "metrics": svm_result["metrics"],
        "artifacts": ["embeddings.npz", "predictions.npz", "scores.json"],
        "elapsed_seconds": float(time.time() - started),
        "limitations": limitations,
    }
    if kl_objective is not None:
        summary["kl_divergence"] = float(kl_objective)
    if "oof_metrics" in svm_result:
        summary["oof_metrics"] = svm_result["oof_metrics"]

    save_method_outputs(
        out_path,
        proteins=proteins,
        network_names=network_names,
        embeddings=embeddings,
        scaled_embeddings=scaled_embeddings,
        terms=annot.terms,
        svm_result=svm_result,
        summary=summary,
    )
    return summary
