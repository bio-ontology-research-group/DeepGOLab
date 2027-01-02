"""FastSinkSource and SinkSource(+) network propagation for protein function prediction.

Implements original network propagation and iterative error-bounded power iteration from:

* Law, J. N., Kale, S. D. & Murali, T. M. (2021, online 2020).
  Accurate and efficient gene function prediction using a multi-bacterial network.
  Bioinformatics, 37(6), 800-806. https://doi.org/10.1093/bioinformatics/btaa885
* Murali, T. M., Dyer, M. D., Badger, D., Tyler, B. M. & Katze, M. G. (2011).
  Network-based prediction and analysis of HIV dependency factors.
  PLoS Computational Biology, 7(9), e1002164. https://doi.org/10.1371/journal.pcbi.1002164
* Youngs, N., Penfold-Brown, D., Drew, K., Shasha, D. & Bonneau, R. (2013).
  Parametric Bayesian priors and better choice of negative examples improve protein function
  prediction. Bioinformatics, 29(9), 1190-1198. https://doi.org/10.1093/bioinformatics/btt110
  (non-ancestral sub-ontology negative example selection option for SinkSource with negatives).
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .genemania import (
    NEGATIVE_MODES,
    _check_no_train,
    _decode_str_array,
    combine_networks,
    evaluate_predictions,
    extract_term_sets,
    load_inputs,
    sanitize_network,
    validate_precomputed_weights,
)

SOLVERS = ("power", "direct")

DEFAULT_PARAMS: dict[str, Any] = {
    "alpha": 0.95,
    "lambda_sink": 1.0,
    "use_negatives": False,
    "negative_mode": "all_other_train",
    "normalize_networks": False,
    "normalize_composite": False,
    "top_k": 0,
    "solver": "power",
    "tol": 1e-6,
    "max_iters": 500,
    "evaluate_only": False,
}


@dataclass(frozen=True)
class TermPropagationResult:
    """Per-term FastSinkSource solution, upper bounds and convergence diagnostics."""

    scores: np.ndarray
    upper_bounds: np.ndarray
    iterations: int
    max_upper_error: float
    converged: bool
    history: list[tuple[np.ndarray, np.ndarray, float]] | None = None


def _validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    allowed = set(DEFAULT_PARAMS) | {"network_weights"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown FastSinkSource parameter(s): {', '.join(unknown)}")
    params = dict(DEFAULT_PARAMS)
    params.update(raw)

    if isinstance(params["alpha"], bool) or not isinstance(params["alpha"], (int, float)):
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    alpha = float(params["alpha"])
    if not np.isfinite(alpha) or not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    params["alpha"] = alpha

    if isinstance(params["lambda_sink"], bool) or not isinstance(params["lambda_sink"], (int, float)):
        raise ValueError("lambda_sink must be finite and >= 0")
    lambda_sink = float(params["lambda_sink"])
    if not np.isfinite(lambda_sink) or lambda_sink < 0.0:
        raise ValueError("lambda_sink must be finite and >= 0")
    params["lambda_sink"] = lambda_sink

    for bkey in ("use_negatives", "normalize_networks", "normalize_composite", "evaluate_only"):
        if not isinstance(params[bkey], bool):
            raise ValueError(f"{bkey} must be a boolean")

    top_k = params["top_k"]
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise ValueError("top_k must be None or a non-negative integer")

    if params["negative_mode"] not in NEGATIVE_MODES:
        raise ValueError(f"negative_mode must be one of {NEGATIVE_MODES}")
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

    if alpha == 1.0 and lambda_sink == 0.0 and not params["use_negatives"]:
        raise ValueError(
            "Positive-only SinkSource+ at alpha=1.0 requires lambda_sink > 0 "
            "(or alpha < 1.0 for FastSinkSource+)"
        )
    if (
        not params["use_negatives"]
        and "negative_mode" in raw
        and params["negative_mode"] != DEFAULT_PARAMS["negative_mode"]
    ):
        raise ValueError("negative_mode has no effect when use_negatives=False; set use_negatives=True")
    if params["solver"] == "direct":
        for skey in ("tol", "max_iters"):
            if skey in raw and params[skey] != DEFAULT_PARAMS[skey]:
                raise ValueError(f"{skey} has no effect when solver='direct'")
    if params["evaluate_only"]:
        ignored = sorted(
            k for k in raw if k != "evaluate_only" and params[k] != DEFAULT_PARAMS.get(k)
        )
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )
    return params


validate_params = _validate_params


def select_non_ancestral_negatives(
    binary_labels: np.ndarray,
    ancestors: Mapping[int, Collection[int]],
) -> np.ndarray:
    """Construct ternary ``{+1, 0, -1}`` labels using Youngs et al. (2013) negative selection.

    For each term column ``t``, training proteins with at least one positive annotation in the
    sub-ontology that are NOT annotated to ``t``, any ancestor of ``t``, or any descendant of ``t``
    are marked ``-1`` (negative); proteins connected to ``t`` via ancestor/descendant relations or
    carrying zero annotations across the matrix remain ``0`` (unlabeled) unless positive (``+1``).
    """
    mat = (np.asarray(binary_labels, dtype=np.float64) > 0).astype(np.int8)
    n_proteins, n_terms = mat.shape
    anc_sets = {t: set(ancestors.get(t, ())) - {t} for t in range(n_terms)}
    desc_sets: dict[int, set[int]] = {t: set() for t in range(n_terms)}
    for child, ancs in anc_sets.items():
        for anc in ancs:
            if 0 <= anc < n_terms:
                desc_sets[anc].add(child)

    any_annot = mat.any(axis=1)
    # Identify each protein's most-specific annotations (terms with no annotated descendant)
    # so true-path ancestor propagation up to the aspect root does not mask sibling branches.
    most_specific = mat.copy().astype(bool)
    for u in range(n_terms):
        descs = [d for d in desc_sets[u] if 0 <= d < n_terms]
        if descs:
            has_desc = mat[:, descs].any(axis=1)
            most_specific[:, u] &= ~has_desc

    out = np.zeros((n_proteins, n_terms), dtype=np.int8)
    for t in range(n_terms):
        pos_mask = (mat[:, t] > 0) | (
            mat[:, [d for d in desc_sets[t] if 0 <= d < n_terms]].any(axis=1)
            if desc_sets[t]
            else np.zeros(n_proteins, dtype=bool)
        )
        out[pos_mask, t] = 1
        anc_cols = [a for a in anc_sets[t] if 0 <= a < n_terms]
        shallow_ancestor = (
            most_specific[:, anc_cols].any(axis=1) if anc_cols else np.zeros(n_proteins, dtype=bool)
        )
        neg_mask = any_annot & ~pos_mask & ~shallow_ancestor
        out[neg_mask, t] = -1
    return out


def prepare_composite_graph(
    networks: Sequence[sp.spmatrix | np.ndarray],
    *,
    network_weights: Sequence[float] | np.ndarray | None = None,
    normalize_networks: bool = False,
    normalize_composite: bool = False,
    top_k: int | None = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Symmetrize and combine one or more input networks into a single FastSinkSource graph."""
    if len(networks) < 1:
        raise ValueError("At least one network is required")
    eff_top_k = top_k if top_k else None
    clean = [sanitize_network(net, top_k=eff_top_k, normalize=normalize_networks) for net in networks]
    if len(clean) == 1 and not normalize_composite:
        return clean[0], np.ones(1, dtype=np.float64)
    if network_weights is not None:
        w = validate_precomputed_weights(network_weights, len(clean))
    else:
        w = np.full(len(clean), 1.0 / len(clean), dtype=np.float64)
    return combine_networks(clean, w, normalize_composite=normalize_composite), w


def build_transition_matrix(weights: sp.spmatrix, *, lambda_sink: float = 1.0) -> sp.csr_matrix:
    """Row-normalize ``W`` by ``d(v) + lambda_sink`` across the whole graph ``V``."""
    w = sp.csr_matrix(weights, dtype=np.float64)
    deg = np.asarray(w.sum(axis=1)).ravel()
    denom = deg + float(lambda_sink)
    inv_denom = np.divide(1.0, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0.0)
    p_full = (sp.diags(inv_denom, dtype=np.float64) @ w).tocsr()
    p_full.eliminate_zeros()
    return p_full


def fastsinksource_single_term(
    weights: sp.spmatrix,
    pos_idx: Sequence[int] | np.ndarray,
    neg_idx: Sequence[int] | np.ndarray | None = None,
    *,
    alpha: float = 0.95,
    lambda_sink: float = 1.0,
    tol: float = 1e-6,
    max_iters: int = 500,
    solver: str = "power",
    transition: sp.csr_matrix | None = None,
    trace_history: bool = False,
) -> TermPropagationResult:
    """Solve FastSinkSource / SinkSource(+) for one term with formal lower/upper score bounds.

    For unknown nodes ``v in V^0 = V \\ (V^+ U V^-)``:

        r(v) = alpha * (sum_{u in V^0} W_{vu} r(u) + sum_{u in V^+} W_{vu}) / (sum_{u in V} W_{vu} + lambda)

    with fixed boundary values ``r(v) = 1`` for ``v in V^+`` and ``r(v) = 0`` for ``v in V^-``.
    Under monotone power iteration from ``r^{(0)}_{V^0} = 0``, Law, Kale & Murali (2021) prove that
    for ``0 < alpha < 1``:

        r^{(k)}(v) <= r^*(v) <= r^{(k)}(v) + (alpha / (1 - alpha)) * ||r^{(k)} - r^{(k-1)}||_inf.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if lambda_sink < 0.0:
        raise ValueError("lambda_sink must be >= 0")

    w = sp.csr_matrix(weights, dtype=np.float64)
    n = w.shape[0]
    pos = np.unique(np.asarray(pos_idx, dtype=np.int64))
    neg = (
        np.unique(np.asarray(neg_idx, dtype=np.int64))
        if neg_idx is not None and len(neg_idx) > 0
        else np.empty(0, dtype=np.int64)
    )
    if np.intersect1d(pos, neg).size:
        raise ValueError("Positive and negative node sets must be disjoint")

    scores = np.zeros(n, dtype=np.float64)
    if pos.size == 0:
        return TermPropagationResult(
            scores=scores,
            upper_bounds=scores.copy(),
            iterations=0,
            max_upper_error=0.0,
            converged=True,
            history=[] if trace_history else None,
        )

    scores[pos] = 1.0
    unknown_mask = np.ones(n, dtype=bool)
    unknown_mask[pos] = False
    if neg.size:
        unknown_mask[neg] = False
    unknown_idx = np.flatnonzero(unknown_mask)

    if unknown_idx.size == 0:
        return TermPropagationResult(
            scores=scores,
            upper_bounds=scores.copy(),
            iterations=0,
            max_upper_error=0.0,
            converged=True,
            history=[] if trace_history else None,
        )

    p_full = transition if transition is not None else build_transition_matrix(w, lambda_sink=lambda_sink)
    p_sub = p_full[unknown_idx][:, unknown_idx].tocsr()
    inflow = float(alpha) * np.asarray(p_full[unknown_idx][:, pos].sum(axis=1)).ravel()

    if not np.any(inflow > 0.0):
        return TermPropagationResult(
            scores=scores,
            upper_bounds=scores.copy(),
            iterations=0,
            max_upper_error=0.0,
            converged=True,
            history=[] if trace_history else None,
        )

    if alpha == 1 and lambda_sink == 0:
        # Components without a path to a positive boundary stay zero. Including them
        # in the harmonic solve can make I - P singular.
        _, component = sp.csgraph.connected_components(p_sub, directed=False)
        active = np.isin(component, component[inflow > 0])
        unknown_idx = unknown_idx[active]
        p_sub = p_sub[active][:, active]
        inflow = inflow[active]

    m = unknown_idx.size
    if solver == "direct":
        system = (sp.eye(m, format="csr", dtype=np.float64) - float(alpha) * p_sub).tocsr()
        r_unk = np.asarray(spla.spsolve(system, inflow), dtype=np.float64)
        r_unk = np.clip(r_unk, 0.0, 1.0)
        scores[unknown_idx] = r_unk
        return TermPropagationResult(
            scores=scores,
            upper_bounds=scores.copy(),
            iterations=1,
            max_upper_error=0.0,
            converged=True,
            history=[(r_unk.copy(), r_unk.copy(), 0.0)] if trace_history else None,
        )

    if solver != "power":
        raise ValueError(f"solver must be 'power' or 'direct', got {solver!r}")

    # Effective l_inf contraction rate: alpha for Law et al. (2021) when alpha < 1;
    # row-sum norm ||P||_inf when alpha == 1 and lambda_sink > 0 (SinkSource+).
    if alpha < 1.0:
        contraction: float | None = float(alpha)
    else:
        max_row_sum = float(np.asarray(p_sub.sum(axis=1)).max()) if m > 0 else 0.0
        contraction = max_row_sum if max_row_sum < 1.0 - 1e-15 else None

    # Without a strict contraction, a small change is not an error bound.
    # Iterate down from one as well as up from zero to enclose the solution.
    if contraction is None:
        ceiling = np.ones(m)
    r_prev = np.zeros(m, dtype=np.float64)
    history: list[tuple[np.ndarray, np.ndarray, float]] | None = [] if trace_history else None
    converged = False
    upper_err = float("inf")
    it = 0

    for it in range(1, max_iters + 1):
        r_curr = float(alpha) * (p_sub @ r_prev) + inflow
        # Monotone non-decreasing guarantee against tiny floating-point rounding jitter.
        r_curr = np.maximum(r_curr, r_prev)
        delta = float(np.max(r_curr - r_prev))
        if contraction is not None:
            upper_err = (contraction / (1.0 - contraction)) * delta
        else:
            ceiling = np.maximum(r_curr, np.minimum(ceiling, p_sub @ ceiling + inflow))
            upper_err = float(np.max(ceiling - r_curr))

        if history is not None:
            history.append((r_curr.copy(), r_curr + upper_err, upper_err))

        r_prev = r_curr
        if upper_err <= tol:
            converged = True
            break

    scores[unknown_idx] = np.clip(r_prev, 0.0, 1.0)
    upper = scores.copy()
    upper[unknown_idx] = np.minimum(1.0, r_prev + upper_err)
    return TermPropagationResult(
        scores=scores,
        upper_bounds=upper,
        iterations=it,
        max_upper_error=float(upper_err),
        converged=converged,
        history=history,
    )


class FastSinkSource:
    """Programmatic FastSinkSource / SinkSource(+) estimator."""

    def __init__(self, **params: Any) -> None:
        self.params = _validate_params(params)
        self.nodes_: np.ndarray | None = None
        self.node_index_: dict[str, int] = {}
        self.terms_: np.ndarray | None = None
        self.network_weights_: np.ndarray | None = None
        self.scores_all_: np.ndarray | None = None
        self.upper_bounds_all_: np.ndarray | None = None
        self.iterations_: np.ndarray | None = None
        self.max_upper_error_: np.ndarray | None = None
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
    ) -> FastSinkSource:
        _check_no_train()
        node_arr = _decode_str_array(np.asarray(nodes, dtype=str), "nodes")
        term_arr = _decode_str_array(np.asarray(terms, dtype=str), "terms")
        train_arr = _decode_str_array(np.asarray(train_ids, dtype=str), "train_ids")
        labels = np.asarray(train_labels, dtype=np.float64)
        if labels.shape != (train_arr.size, term_arr.size):
            raise ValueError("train_labels shape does not match (len(train_ids), len(terms))")

        supplied = self.params.get("network_weights")
        if supplied is None:
            supplied = network_weights
        composite, net_w = prepare_composite_graph(
            networks,
            network_weights=supplied,
            normalize_networks=self.params["normalize_networks"],
            normalize_composite=self.params["normalize_composite"],
            top_k=self.params["top_k"],
        )
        transition = build_transition_matrix(composite, lambda_sink=self.params["lambda_sink"])

        node_index = {p: i for i, p in enumerate(node_arr.tolist())}
        train_idx = np.array([node_index.get(p, -1) for p in train_arr.tolist()], dtype=np.int64)
        pos_sets, neg_sets, _ = extract_term_sets(
            node_arr.size,
            train_idx,
            labels,
            negative_mode=self.params["negative_mode"],
        )

        n_nodes = node_arr.size
        n_terms = term_arr.size
        scores_all = np.zeros((n_nodes, n_terms), dtype=np.float64)
        upper_all = np.zeros((n_nodes, n_terms), dtype=np.float64)
        iterations = np.zeros(n_terms, dtype=np.int32)
        upper_err = np.zeros(n_terms, dtype=np.float64)
        converged = np.ones(n_terms, dtype=bool)

        for t_i in range(n_terms):
            neg_arg = neg_sets[t_i] if self.params["use_negatives"] else None
            res = fastsinksource_single_term(
                composite,
                pos_sets[t_i],
                neg_arg,
                alpha=self.params["alpha"],
                lambda_sink=self.params["lambda_sink"],
                tol=self.params["tol"],
                max_iters=self.params["max_iters"],
                solver=self.params["solver"],
                transition=transition,
            )
            scores_all[:, t_i] = res.scores
            upper_all[:, t_i] = res.upper_bounds
            iterations[t_i] = res.iterations
            upper_err[t_i] = res.max_upper_error
            converged[t_i] = res.converged

        self.nodes_ = node_arr
        self.node_index_ = node_index
        self.terms_ = term_arr
        self.network_weights_ = net_w
        self.scores_all_ = scores_all
        self.upper_bounds_all_ = upper_all
        self.iterations_ = iterations
        self.max_upper_error_ = upper_err
        self.converged_ = converged
        return self

    def predict_with_bounds(self, query_ids: Sequence[str] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.scores_all_ is None or self.upper_bounds_all_ is None or self.terms_ is None:
            raise RuntimeError("Call fit() before predict()")
        queries = _decode_str_array(np.asarray(query_ids, dtype=str), "query_ids")
        scores = np.zeros((queries.size, self.terms_.size), dtype=np.float64)
        upper = np.zeros_like(scores)
        idx = np.array([self.node_index_.get(p, -1) for p in queries.tolist()], dtype=np.int64)
        in_net = idx >= 0
        scores[in_net] = self.scores_all_[idx[in_net]]
        upper[in_net] = self.upper_bounds_all_[idx[in_net]]
        return scores, upper

    def predict(self, query_ids: Sequence[str] | np.ndarray) -> np.ndarray:
        scores, _ = self.predict_with_bounds(query_ids)
        return scores


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run FastSinkSource / SinkSource(+) network propagation for ``aspect``.

    Parameters
    ----------
    root:
        Input directory holding ``allow_pickle=False`` NPZ (or TSV network + NPZ annotation) files.
    out:
        Already-created aspect output directory where ``predictions.npz``, ``convergence.npz``
        and ``summary.json`` are written.
    aspect:
        Ontology aspect identifier (e.g. ``"mf"``, ``"bp"``, ``"cc"``).
    config:
        Recipe ``params`` dictionary.

    Returns
    -------
    dict
        JSON-serializable summary dictionary with input counts, convergence statistics, timing,
        hardware metadata, optional evaluation diagnostics and explicit method limitations.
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
            scores_saved = np.asarray(pz["scores"], dtype=np.float64)
        dataset_rep = load_inputs(root_path, aspect)
        metrics_rep = (
            evaluate_predictions(dataset_rep.test_labels, scores_saved)
            if dataset_rep.test_labels is not None
            else None
        )
        serializable_rep = {
            k: (list(v) if isinstance(v, (np.ndarray, tuple)) else v) for k, v in params.items()
        }
        summary_rep: dict[str, Any] = {
            "method": "fastsinksource",
            "protocol": "reference",
            "aspect": aspect,
            "mode": "evaluate_only",
            "params": serializable_rep,
            "counts": {"test_proteins": len(q_ids), "terms": len(terms_saved)},
            "metrics": metrics_rep,
            "timing_seconds": float(time.perf_counter() - started),
            "outputs": ["summary.json"],
            "limitations": [
                "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without graph propagation."
            ],
        }
        (out_path / "summary.json").write_text(
            json.dumps(summary_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary_rep

    _check_no_train()
    dataset = load_inputs(root_path, aspect)

    supplied_weights = params.get("network_weights")
    if supplied_weights is None:
        supplied_weights = dataset.network_weights
    composite, used_net_weights = prepare_composite_graph(
        dataset.networks,
        network_weights=supplied_weights,
        normalize_networks=params["normalize_networks"],
        normalize_composite=params["normalize_composite"],
        top_k=params["top_k"],
    )

    node_index = {p: i for i, p in enumerate(dataset.nodes.tolist())}
    train_idx = np.array([node_index.get(p, -1) for p in dataset.train_ids.tolist()], dtype=np.int64)
    test_idx = np.array([node_index.get(p, -1) for p in dataset.test_ids.tolist()], dtype=np.int64)
    pos_sets, neg_sets, explicit_neg_pairs = extract_term_sets(
        dataset.nodes.size,
        train_idx,
        dataset.train_labels,
        negative_mode=params["negative_mode"],
    )

    model = FastSinkSource(**params)
    model.fit(
        dataset.nodes,
        dataset.networks,
        dataset.train_ids,
        dataset.train_labels,
        dataset.terms,
        network_weights=dataset.network_weights,
    )
    scores, upper_bounds = model.predict_with_bounds(dataset.test_ids)

    assert model.iterations_ is not None
    assert model.max_upper_error_ is not None
    assert model.converged_ is not None

    np.savez_compressed(
        out_path / "predictions.npz",
        ids=np.asarray(dataset.test_ids, dtype=str),
        terms=np.asarray(dataset.terms, dtype=str),
        scores=scores.astype(np.float32),
        upper_bounds=upper_bounds.astype(np.float32),
    )
    np.savez_compressed(
        out_path / "convergence.npz",
        terms=np.asarray(dataset.terms, dtype=str),
        iterations=model.iterations_.astype(np.int32),
        max_upper_error=model.max_upper_error_.astype(np.float64),
        converged=model.converged_.astype(bool),
    )

    metrics = (
        evaluate_predictions(dataset.test_labels, scores)
        if dataset.test_labels is not None
        else None
    )
    elapsed = time.perf_counter() - started
    terms_without_positives = int(sum(1 for p in pos_sets if p.size == 0))
    positive_pairs_in_graph = int(sum(int(p.size) for p in pos_sets))
    negative_pairs_clamped = (
        int(sum(int(n.size) for n in neg_sets)) if params["use_negatives"] else 0
    )

    variant = (
        ("SinkSource" if params["use_negatives"] else "SinkSource+")
        if params["alpha"] == 1.0
        else ("FastSinkSource" if params["use_negatives"] else "FastSinkSource+")
    )

    limitations = [
        "Transductive propagation over the supplied graph only: query proteins absent from 'nodes' "
        "or disconnected from all positive training nodes receive score 0.0.",
        "Independent per-term propagation without hierarchical GO DAG post-processing; training labels "
        "should already reflect true-path ancestor closure.",
        "Does not learn per-aspect supervised network weights: when multiple networks are supplied, "
        "uses pre-supplied 'network_weights' or uniform averaging (Law, Kale & Murali, 2021).",
    ]
    if not params["use_negatives"]:
        limitations.append(
            "Positive-unlabeled mode (use_negatives=False, artificial sink weight lambda_sink) ignores "
            "negative training labels; enable use_negatives=True for explicit negative clamping."
        )

    serializable_params = {
        k: (list(v) if isinstance(v, (np.ndarray, tuple)) else v) for k, v in params.items()
    }
    summary: dict[str, Any] = {
        "method": "fastsinksource",
        "protocol": "reference",
        "variant": variant,
        "aspect": aspect,
        "mode": "propagate",
        "params": serializable_params,
        "counts": {
            "nodes": int(dataset.nodes.size),
            "networks": len(dataset.networks),
            "composite_undirected_edges": int(composite.nnz // 2),
            "terms": int(dataset.terms.size),
            "terms_without_positives": terms_without_positives,
            "train_proteins": int(dataset.train_ids.size),
            "train_in_network": int(np.sum(train_idx >= 0)),
            "test_proteins": int(dataset.test_ids.size),
            "test_in_network": int(np.sum(test_idx >= 0)),
            "test_not_in_network": int(np.sum(test_idx < 0)),
            "positive_annotations_in_network": positive_pairs_in_graph,
            "explicit_negative_annotations_in_network": explicit_neg_pairs,
            "clamped_negative_pairs": negative_pairs_clamped,
        },
        "network_weights_used": {
            name: float(w)
            for name, w in zip(dataset.network_names, used_net_weights.tolist(), strict=True)
        },
        "convergence_summary": {
            "solver": params["solver"],
            "all_converged": bool(np.all(model.converged_)),
            "min_iterations": int(model.iterations_.min()) if model.iterations_.size else 0,
            "median_iterations": float(np.median(model.iterations_)) if model.iterations_.size else 0.0,
            "max_iterations": int(model.iterations_.max()) if model.iterations_.size else 0,
            "worst_upper_error": (
                float(model.max_upper_error_.max()) if model.max_upper_error_.size else 0.0
            ),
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
        "outputs": ["predictions.npz", "convergence.npz", "summary.json"],
        "limitations": limitations,
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
