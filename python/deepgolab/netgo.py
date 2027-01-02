"""NetGO (NetGO 1.0) protein function prediction integrating sequence and PPI networks via LTR.

Reference:
    Ronghui You, Shuwei Yao, Yi Xiong, Xiaodi Huang, Fengzhu Sun, Hiroshi Mamitsuka,
    and Shanfeng Zhu (2019).
    "NetGO: improving large-scale protein function prediction with massive network information."
    Nucleic Acids Research, 47(W1), W379-W387. https://doi.org/10.1093/nar/gkz388
    (bioRxiv preprint: https://doi.org/10.1101/439554)

Pipeline implemented from the primary paper:
    1. Disjoint four-way temporal partitioning (Section 4.1):
       ``train`` (D) for base components, ``ltr1`` (+ optional ``ltr2``) for fitting the
       learning-to-rank model on out-of-sample component predictions, and ``test`` for evaluation.
    2. Five sequence components inherited from GOLabeler (Section 3.3):
       ``naive``, ``blast_knn``, ``lr_3mer``, ``lr_interpro``, and ``lr_profet``.
    3. Multi-evidence STRING interaction component ``net_knn`` (Section 3.4 & Section 4.4.1):
       - Combines the six non-textmining STRING association channels (``neighborhood``, ``fusion``,
         ``cooccurence``, ``coexpression``, ``experimental``, ``database``; ``textmining`` excluded
         by default to prevent literature leakage, Section 4.4.1) via noisy-OR:
             w(u, v) = 1 - prod_{l=1..m} (1 - w^{(l)}(u, v)).
       - Resolves every query protein P_j through the three published branches (Figure 2, Eq. 1):
         * ``STRI``: P_j is present in the STRING network PV -> use P_j's direct neighbors.
         * ``HOMO``: P_j is absent from PV -> transfer from the highest-bitscore BLAST/DIAMOND
           homolog PV_j in PV with E-value <= 0.001, using PV_j's network neighbors.
         * ``NOHO``: neither in PV nor homologous to PV -> return 0 for all GO terms.
       - Computes weighted neighbor voting:
             S_{net_knn}(G_i, P_j) = sum_{v in PV} I(G_i, v) w(PV_j, v) / sum_{v in PV} w(PV_j, v).
    4. Learning-to-rank (pairwise MART, max_depth=4) over the union of top-k (default k = 30) candidate
       GO terms per component using 6-dimensional component score vectors (Section 3.5 & Section 4.3).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from .golabeler import (
    GOLABELER_COMPONENTS,
    AlignmentHits,
    PairwiseRanker,
    TermDAG,
    _align_score_matrix,
    _binarize_labels,
    build_sequence_components,
    check_training_allowed,
    csr_to_npz_dict,
    evaluate_if_labelled,
    extract_pair_labels,
    find_input_file,
    generate_candidates,
    load_alignment_hits_input,
    load_dataset_and_dag,
    load_matrix_from_npz,
    load_precomputed_components,
    normalize_aspect,
    resolve_config,
    run_ltr_evaluate_only,
    score_sequence_components_from_saved,
    top_k_predictions_per_protein,
    verify_pretrained_meta,
    write_pipeline_outputs,
)

STRING_EVIDENCE_CHANNELS: tuple[str, ...] = (
    "neighborhood",
    "fusion",
    "cooccurence",
    "coexpression",
    "experimental",
    "database",
)

CHANNEL_ALIASES: dict[str, str] = {
    "neighborhood": "neighborhood",
    "neighbourhood": "neighborhood",
    "neighborhood_transferred": "neighborhood",
    "fusion": "fusion",
    "cooccurence": "cooccurence",
    "cooccurrence": "cooccurence",
    "coexpression": "coexpression",
    "coexpression_transferred": "coexpression",
    "experimental": "experimental",
    "experiment": "experimental",
    "experiments": "experimental",
    "experiments_transferred": "experimental",
    "database": "database",
    "database_transferred": "database",
    "textmining": "textmining",
    "textmining_transferred": "textmining",
}

NETGO_COMPONENTS: tuple[str, ...] = (*GOLABELER_COMPONENTS, "net_knn")

DEFAULT_PARAMS: dict[str, Any] = {
    "components": list(NETGO_COMPONENTS),
    "use_ltr2": True,
    "blast_max_evalue": 0.001,
    "string_channels": list(STRING_EVIDENCE_CHANNELS),
    "exclude_textmining": True,
    "string_score_scale": "auto",
    "net_knn_homology_max_evalue": 0.001,
    "net_knn_only_training_neighbours": False,
    "kmer_size": 3,
    "logistic_c": 1.0,
    "logistic_max_iter": 1000,
    "logistic_min_positive": 2,
    "biophysical_fallback": True,
    "candidate_top_k": 30,
    "ltr_objective": "rank:pairwise",
    "ltr_max_depth": 4,
    "ltr_n_estimators": 100,
    "ltr_learning_rate": 0.1,
    "ltr_subsample": 1.0,
    "ltr_colsample_bytree": 1.0,
    "ltr_reg_lambda": 1.0,
    "score_transform": "sigmoid",
    "propagate_labels": True,
    "propagate_predictions": True,
    "top_k_predictions": 100,
    "min_term_count": 1,
    "seed": 42,
    "pretrained_dir": None,
    "evaluate_only": False,
}


def resolve_netgo_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate NetGO configuration parameters onto defaults."""
    raw = dict(config or {}) if isinstance(config, Mapping) else {}
    cfg = resolve_config(config, DEFAULT_PARAMS, NETGO_COMPONENTS)
    for bkey in ("exclude_textmining", "net_knn_only_training_neighbours"):
        if not isinstance(cfg[bkey], bool):
            raise ValueError(f"{bkey} must be a boolean, got {cfg[bkey]!r}")
    ev_hom = cfg["net_knn_homology_max_evalue"]
    if isinstance(ev_hom, bool) or not isinstance(ev_hom, (int, float)) or not np.isfinite(float(ev_hom)) or float(ev_hom) < 0:
        raise ValueError("net_knn_homology_max_evalue must be a finite float >= 0")
    cfg["net_knn_homology_max_evalue"] = float(ev_hom)

    scale = cfg["string_score_scale"]
    if scale != "auto":
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise ValueError("string_score_scale must be 'auto' or a positive float")
        scale_val = float(scale)
        if not np.isfinite(scale_val) or scale_val <= 0:
            raise ValueError("string_score_scale must be 'auto' or a positive float")
        cfg["string_score_scale"] = scale_val

    if isinstance(cfg["string_channels"], (str, bytes)) or not isinstance(cfg["string_channels"], Sequence):
        raise ValueError("string_channels must be a non-empty list of STRING evidence channels")
    canonical_channels: list[str] = []
    for raw_ch in cfg["string_channels"]:
        ch = CHANNEL_ALIASES.get(str(raw_ch).strip().lower(), str(raw_ch).strip().lower())
        if ch == "textmining" and bool(cfg["exclude_textmining"]):
            raise ValueError(
                "textmining channel cannot be requested in string_channels when exclude_textmining=True"
            )
        if ch not in canonical_channels:
            canonical_channels.append(ch)
    if not canonical_channels:
        raise ValueError("string_channels must contain at least one network evidence channel")
    cfg["string_channels"] = canonical_channels

    if "net_knn" not in cfg["components"]:
        for nkey in (
            "string_channels",
            "string_score_scale",
            "net_knn_homology_max_evalue",
            "net_knn_only_training_neighbours",
        ):
            if nkey in raw and cfg[nkey] != DEFAULT_PARAMS[nkey]:
                raise ValueError(f"{nkey} has no effect when 'net_knn' is not in components")
    return cfg


validate_params = resolve_netgo_config


# ---------------------------------------------------------------------------
# Multi-channel STRING network construction & Net-KNN (You 2019 Section 3.4)
# ---------------------------------------------------------------------------


def _resolve_scale(values: np.ndarray, score_scale: str | float) -> float:
    if score_scale != "auto":
        return float(score_scale)
    if values.size == 0:
        return 1.0
    max_val = float(values.max())
    return 1000.0 if max_val > 1.0 else 1.0


def combine_string_networks(
    sources: Sequence[str],
    targets: Sequence[str],
    channel_weights: Mapping[str, Sequence[float] | np.ndarray],
    *,
    allowed_channels: Sequence[str] = STRING_EVIDENCE_CHANNELS,
    exclude_textmining: bool = True,
    score_scale: str | float = "auto",
    nodes: Sequence[str] | None = None,
) -> tuple[np.ndarray, sp.csr_matrix, dict[str, Any]]:
    """Combine multiple STRING evidence networks using NetGO's noisy-OR formula.

    Implements You et al. (2019) Section 3.4:
        w(PV_i, PV_j) = 1 - prod_{l=1..m} (1 - w^{(l)}(PV_i, PV_j)),
    excluding ``textmining`` by default (Section 4.4.1), symmetrizing undirected edges with
    elementwise maximum, and removing self-loops.
    """
    src_arr = np.asarray(list(sources), dtype=str)
    dst_arr = np.asarray(list(targets), dtype=str)
    if len(src_arr) != len(dst_arr):
        raise ValueError("STRING edge source and target arrays must have identical length")
    n_edges = len(src_arr)

    allowed_canon = {
        CHANNEL_ALIASES.get(str(c).strip().lower(), str(c).strip().lower()) for c in allowed_channels
    }
    used_channels: list[str] = []
    excluded_channels: list[str] = []
    raw_arrays: list[tuple[str, np.ndarray]] = []

    for raw_name, col in channel_weights.items():
        canon = CHANNEL_ALIASES.get(str(raw_name).strip().lower(), str(raw_name).strip().lower())
        if exclude_textmining and canon == "textmining":
            excluded_channels.append(str(raw_name))
            continue
        if canon not in allowed_canon:
            excluded_channels.append(str(raw_name))
            continue
        arr = np.asarray(col, dtype=np.float64)
        if len(arr) != n_edges:
            raise ValueError(f"Channel {raw_name!r} length {len(arr)} != {n_edges} edges")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError(f"Channel {raw_name!r} contains negative or non-finite scores")
        raw_arrays.append((canon, arr))
        if canon not in used_channels:
            used_channels.append(canon)

    if not raw_arrays:
        raise ValueError("No usable STRING evidence channels remained after filtering")

    global_max = max((float(a.max()) for _, a in raw_arrays if a.size > 0), default=0.0)
    scale = _resolve_scale(np.asarray([global_max], dtype=np.float64), score_scale)

    complement = np.ones(n_edges, dtype=np.float64)
    for raw_name, arr in raw_arrays:
        scaled = arr / scale
        if scaled.size > 0 and float(scaled.max()) > 1.0 + 1e-6:
            raise ValueError(
                f"Channel {raw_name!r} exceeds 1.0 after dividing by scale={scale} "
                f"(max={float(scaled.max()):.4f})"
            )
        complement *= 1.0 - np.clip(scaled, 0.0, 1.0)
    combined = np.clip(1.0 - complement, 0.0, 1.0).astype(np.float32)

    if nodes is not None:
        node_list = [str(x) for x in nodes]
        if len(set(node_list)) != len(node_list):
            raise ValueError("Duplicate node identifiers in STRING node list")
        extra_nodes = sorted((set(src_arr.tolist()) | set(dst_arr.tolist())) - set(node_list))
        node_list.extend(extra_nodes)
    else:
        node_list = sorted(set(src_arr.tolist()) | set(dst_arr.tolist()))

    node_index = {pid: i for i, pid in enumerate(node_list)}
    n_nodes = len(node_list)
    if n_edges > 0 and n_nodes > 0:
        keep = (src_arr != dst_arr) & (combined > 0.0)
        r_idx = np.fromiter((node_index[p] for p in src_arr[keep].tolist()), dtype=np.int32)
        c_idx = np.fromiter((node_index[p] for p in dst_arr[keep].tolist()), dtype=np.int32)
        w_vals = combined[keep]
        # Deduplicate repeated edges by taking max confidence
        order = np.lexsort((-w_vals, c_idx, r_idx))
        rr, cc, ww = r_idx[order], c_idx[order], w_vals[order]
        unique_mask = np.ones(len(rr), dtype=bool)
        if len(rr) > 1:
            unique_mask[1:] = (rr[1:] != rr[:-1]) | (cc[1:] != cc[:-1])
        directed = sp.csr_matrix(
            (ww[unique_mask], (rr[unique_mask], cc[unique_mask])),
            shape=(n_nodes, n_nodes),
            dtype=np.float32,
        )
        sym = directed.maximum(directed.T).tocsr()
        sym.setdiag(0.0)
        sym.eliminate_zeros()
    else:
        sym = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)

    info = {
        "nodes": n_nodes,
        "undirected_edges": int(sym.nnz // 2),
        "channels_used": used_channels,
        "channels_excluded": sorted(set(excluded_channels)),
        "score_scale": float(scale),
    }
    return np.asarray(node_list, dtype=str), sym, info


def save_string_network_npz(
    path: str | Path,
    *,
    sources: Sequence[str],
    targets: Sequence[str],
    channels: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    weights: Sequence[float] | np.ndarray | None = None,
    nodes: Sequence[str] | None = None,
) -> Path:
    """Write a pickle-free multi-channel or pre-weighted STRING network archive."""
    dest = Path(path)
    payload: dict[str, np.ndarray] = {
        "source": np.asarray(list(sources), dtype=str),
        "target": np.asarray(list(targets), dtype=str),
    }
    if nodes is not None:
        payload["nodes"] = np.asarray(list(nodes), dtype=str)
    if channels is not None:
        for ch_name, values in channels.items():
            payload[f"channel_{ch_name}"] = np.asarray(values, dtype=np.float32)
    elif weights is not None:
        payload["weight"] = np.asarray(weights, dtype=np.float32)
    else:
        raise ValueError("Provide either channels mapping or pre-combined weights")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **payload)
    return dest


def load_string_network_input(
    root: Path,
    aspect: str,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, sp.csr_matrix, dict[str, Any]]:
    """Load STRING interaction network from ``string_network.npz`` or ``string_edges.tsv``."""
    npz_path = find_input_file(root, aspect, ("string_network.npz", "network.npz"))
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as z:
            nodes_explicit = z["nodes"].tolist() if "nodes" in z else None
            # Case 1: pre-built CSR adjacency matrix
            adj = load_matrix_from_npz(z, "weights")
            if adj is None:
                adj = load_matrix_from_npz(z, "adjacency")
            if adj is not None:
                if nodes_explicit is None:
                    raise ValueError(f"{npz_path} with adjacency matrix must also include 'nodes'")
                nodes_arr = np.asarray([str(x) for x in nodes_explicit], dtype=str)
                if adj.shape != (len(nodes_arr), len(nodes_arr)):
                    raise ValueError(f"Adjacency shape {adj.shape} != ({len(nodes_arr)}, {len(nodes_arr)})")
                if adj.nnz and (np.any(adj.data < 0) or np.any(~np.isfinite(adj.data))):
                    raise ValueError(f"Invalid edge weights in {npz_path}")
                scale = _resolve_scale(adj.data, cfg["string_score_scale"])
                scaled_adj = (adj / scale).astype(np.float32)
                if scaled_adj.nnz and float(scaled_adj.data.max()) > 1.0 + 1e-6:
                    raise ValueError(f"Edge weights in {npz_path} exceed 1.0 after scaling")
                sym = scaled_adj.maximum(scaled_adj.T).tocsr()
                sym.setdiag(0.0)
                sym.eliminate_zeros()
                return (
                    nodes_arr,
                    sym,
                    {
                        "source_file": npz_path.name,
                        "nodes": len(nodes_arr),
                        "undirected_edges": int(sym.nnz // 2),
                        "channels_used": ["precombined"],
                        "channels_excluded": [],
                        "score_scale": float(scale),
                    },
                )

            # Case 2: edge list with channel_* arrays, named channel arrays, or single weight array
            if "source" not in z or "target" not in z:
                raise ValueError(
                    f"{npz_path} must provide either ('nodes' + 'weights_*') or ('source' + 'target')"
                )
            sources = z["source"].tolist()
            targets = z["target"].tolist()
            ch_dict: dict[str, np.ndarray] = {}
            for key in z.files:
                if key.startswith("channel_"):
                    ch_dict[key.removeprefix("channel_")] = z[key]
                elif key.lower() in CHANNEL_ALIASES:
                    ch_dict[key] = z[key]
            if ch_dict:
                nodes_arr, sym, info = combine_string_networks(
                    sources,
                    targets,
                    ch_dict,
                    allowed_channels=cfg["string_channels"],
                    exclude_textmining=bool(cfg["exclude_textmining"]),
                    score_scale=cfg["string_score_scale"],
                    nodes=nodes_explicit,
                )
                info["source_file"] = npz_path.name
                return nodes_arr, sym, info
            if "weight" in z:
                nodes_arr, sym, info = combine_string_networks(
                    sources,
                    targets,
                    {"combined": z["weight"]},
                    allowed_channels=("combined",),
                    exclude_textmining=False,
                    score_scale=cfg["string_score_scale"],
                    nodes=nodes_explicit,
                )
                info["source_file"] = npz_path.name
                return nodes_arr, sym, info
            raise ValueError(f"No channel_* or weight arrays found in {npz_path}")

    tsv_path = find_input_file(
        root, aspect, ("string_edges.tsv", "string_links.tsv", "protein.links.detailed.txt")
    )
    if tsv_path is not None:
        lines = [
            ln.strip()
            for ln in tsv_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if not lines:
            raise ValueError(f"Empty STRING edge file {tsv_path}")
        first = lines[0].split()
        has_header = first[0].lower() in ("protein1", "source", "node1")
        if has_header:
            col_names = [c.lower() for c in first[2:]]
            data_lines = lines[1:]
        else:
            if len(first) != 3:
                raise ValueError(
                    f"Headerless STRING file {tsv_path} must have 3 columns (source, target, weight)"
                )
            col_names = ["combined"]
            data_lines = lines
        sources_l: list[str] = []
        targets_l: list[str] = []
        cols_data: list[list[float]] = [[] for _ in col_names]
        for ln in data_lines:
            parts = ln.split()
            if len(parts) < 2 + len(col_names):
                raise ValueError(f"Malformed line in {tsv_path}: {ln!r}")
            sources_l.append(parts[0])
            targets_l.append(parts[1])
            for c_i in range(len(col_names)):
                cols_data[c_i].append(float(parts[2 + c_i]))
        if col_names == ["combined"]:
            nodes_arr, sym, info = combine_string_networks(
                sources_l,
                targets_l,
                {"combined": cols_data[0]},
                allowed_channels=("combined",),
                exclude_textmining=False,
                score_scale=cfg["string_score_scale"],
            )
        else:
            ch_map = {name: vals for name, vals in zip(col_names, cols_data)}
            # Ignore pre-merged STRING 'combined_score' column when individual channels are present,
            # because STRING's combined_score includes textmining!
            ch_map.pop("combined_score", None)
            nodes_arr, sym, info = combine_string_networks(
                sources_l,
                targets_l,
                ch_map,
                allowed_channels=cfg["string_channels"],
                exclude_textmining=bool(cfg["exclude_textmining"]),
                score_scale=cfg["string_score_scale"],
            )
        info["source_file"] = tsv_path.name
        return nodes_arr, sym, info

    raise FileNotFoundError(f"net_knn requires string_network.npz or string_edges.tsv under {root}")


class NetKNNComponent:
    """NetGO 1.0 Net-KNN PPI interaction predictor with STRI / HOMO / NOHO resolution.

    Follows You et al. (2019) Section 3.4, Figure 2, and Equation (1).
    """

    def __init__(
        self,
        *,
        homology_max_evalue: float = 0.001,
        only_training_neighbours: bool = False,
    ):
        self.homology_max_evalue = float(homology_max_evalue)
        self.only_training_neighbours = bool(only_training_neighbours)
        self.nodes: np.ndarray | None = None
        self.node_index: dict[str, int] = {}
        self.weights: sp.csr_matrix | None = None
        self.node_to_train: sp.csr_matrix | None = None
        self.train_labels: sp.csr_matrix | None = None
        self.full_degrees: np.ndarray | None = None
        self.train_degrees: np.ndarray | None = None

    def fit(
        self,
        train_ids: Sequence[str],
        train_labels: sp.csr_matrix,
        network_nodes: Sequence[str] | np.ndarray,
        network_weights: sp.spmatrix,
    ) -> NetKNNComponent:
        nodes_arr = np.asarray(list(network_nodes), dtype=str)
        w = sp.csr_matrix(network_weights, dtype=np.float32)
        if w.shape != (len(nodes_arr), len(nodes_arr)):
            raise ValueError(f"Network matrix shape {w.shape} != ({len(nodes_arr)}, {len(nodes_arr)})")
        w = w.maximum(w.T).tocsr()
        w.setdiag(0.0)
        w.eliminate_zeros()

        self.nodes = nodes_arr
        self.node_index = {pid: idx for idx, pid in enumerate(nodes_arr.tolist())}
        self.weights = w
        self.train_labels = _binarize_labels(train_labels)

        tr_list = [str(x) for x in train_ids]
        mapped_nodes = np.asarray([self.node_index.get(pid, -1) for pid in tr_list], dtype=np.int64)
        in_net = mapped_nodes >= 0
        # Selector S of shape (|PV|, |D|) placing 1 at (node_idx(p), train_idx(p)) for p in D cap PV
        self.node_to_train = sp.csr_matrix(
            (
                np.ones(int(in_net.sum()), dtype=np.float32),
                (mapped_nodes[in_net], np.flatnonzero(in_net)),
            ),
            shape=(len(nodes_arr), len(tr_list)),
            dtype=np.float32,
        )
        self.full_degrees = np.asarray(w.sum(axis=1), dtype=np.float64).ravel()
        w_to_train = (w @ self.node_to_train).tocsr()
        self.train_degrees = np.asarray(w_to_train.sum(axis=1), dtype=np.float64).ravel()
        return self

    def resolve_queries(
        self,
        query_ids: Sequence[str],
        homology_hits: AlignmentHits | None = None,
    ) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Map queries to STRING node indices via STRI, HOMO, or NOHO (You 2019 Sec. 3.4).

        Returns ``(mapped_node_indices, categories, weighted_degrees)``.
        """
        if self.nodes is None or self.full_degrees is None:
            raise RuntimeError("NetKNNComponent is not fitted")
        q_list = [str(x) for x in query_ids]
        mapped = np.full(len(q_list), -1, dtype=np.int64)
        categories = ["NOHO"] * len(q_list)

        missing_lookup: dict[str, list[int]] = {}
        for i, q_id in enumerate(q_list):
            ni = self.node_index.get(q_id)
            if ni is not None:
                mapped[i] = ni
                categories[i] = "STRI"
            else:
                missing_lookup.setdefault(q_id, []).append(i)

        if missing_lookup and homology_hits is not None and len(homology_hits.query) > 0:
            # Find highest-bitscore homolog in PV with E-value <= homology_max_evalue;
            # break ties deterministically by lexicographically smallest target accession.
            best_homolog: dict[str, tuple[float, str, int]] = {}
            for idx in range(len(homology_hits.query)):
                q_id = str(homology_hits.query[idx])
                if q_id not in missing_lookup:
                    continue
                t_id = str(homology_hits.target[idx])
                if t_id == q_id:
                    continue
                ni = self.node_index.get(t_id)
                if ni is None:
                    continue
                if (
                    homology_hits.evalue is not None
                    and float(homology_hits.evalue[idx]) > self.homology_max_evalue
                ):
                    continue
                b_val = float(homology_hits.bitscore[idx])
                if b_val <= 0.0:
                    continue
                prev = best_homolog.get(q_id)
                if prev is None or b_val > prev[0] or (b_val == prev[0] and t_id < prev[1]):
                    best_homolog[q_id] = (b_val, t_id, ni)

            for q_id, (_, _, ni) in best_homolog.items():
                for q_pos in missing_lookup[q_id]:
                    mapped[q_pos] = ni
                    categories[q_pos] = "HOMO"

        degrees = np.where(mapped >= 0, self.full_degrees[np.maximum(mapped, 0)], 0.0).astype(np.float64)
        return mapped, categories, degrees

    def predict(
        self,
        query_ids: Sequence[str],
        homology_hits: AlignmentHits | None = None,
    ) -> tuple[sp.csr_matrix, dict[str, Any]]:
        """Compute Net-KNN GO term score matrix and STRI/HOMO/NOHO diagnostics."""
        if (
            self.weights is None
            or self.node_to_train is None
            or self.train_labels is None
            or self.full_degrees is None
            or self.train_degrees is None
        ):
            raise RuntimeError("NetKNNComponent is not fitted")

        mapped, categories, full_deg = self.resolve_queries(query_ids, homology_hits)
        n_q = len(mapped)
        n_terms = self.train_labels.shape[1]

        active_q = np.flatnonzero(mapped >= 0)
        if len(active_q) == 0:
            scores = sp.csr_matrix((n_q, n_terms), dtype=np.float32)
        else:
            active_nodes = mapped[active_q]
            adj_rows = self.weights[active_nodes]
            train_weights = (adj_rows @ self.node_to_train).tocsr()
            numerator = (train_weights.astype(np.float64) @ self.train_labels.astype(np.float64)).tocsr()
            denom = (
                self.train_degrees[active_nodes]
                if self.only_training_neighbours
                else self.full_degrees[active_nodes]
            )
            inv_denom = np.divide(1.0, denom, out=np.zeros_like(denom), where=denom > 0.0)
            active_scores = (sp.diags(inv_denom) @ numerator).tocsr().astype(np.float32)
            np.clip(active_scores.data, 0.0, 1.0, out=active_scores.data)
            active_scores.eliminate_zeros()

            if len(active_q) == n_q:
                scores = active_scores
            else:
                coo = active_scores.tocoo()
                scores = sp.csr_matrix(
                    (coo.data, (active_q[coo.row], coo.col)),
                    shape=(n_q, n_terms),
                    dtype=np.float32,
                )

        stri_count = sum(c == "STRI" for c in categories)
        homo_count = sum(c == "HOMO" for c in categories)
        noho_count = sum(c == "NOHO" for c in categories)
        nonzero_rows = int((np.diff(scores.indptr) > 0).sum())
        mapped_deg = full_deg[mapped >= 0]
        diagnostics: dict[str, Any] = {
            "stri_count": int(stri_count),
            "homo_count": int(homo_count),
            "noho_count": int(noho_count),
            "queries_with_nonzero_scores": nonzero_rows,
            "mean_weighted_degree": round(float(mapped_deg.mean()), 6) if len(mapped_deg) else 0.0,
        }
        return scores, diagnostics


def load_string_homology_hits(root: Path, aspect: str) -> AlignmentHits | None:
    """Load BLAST/DIAMOND hits against STRING nodes (or fall back to general blast_hits)."""
    specific = load_alignment_hits_input(
        root,
        aspect,
        names_npz=("string_hits.npz",),
        names_tsv=("string_hits.tsv",),
    )
    if specific is not None:
        return specific
    return load_alignment_hits_input(root, aspect)


# ---------------------------------------------------------------------------
# Entry point: run(root: Path, out: Path, aspect: str, config: dict) -> dict
# ---------------------------------------------------------------------------


def run(root: Path, out: Path, aspect: str, config: dict) -> dict[str, Any]:
    """Execute the NetGO 1.0 learning-to-rank pipeline for ``aspect`` and write outputs to ``out``."""
    started = time.time()
    root = Path(root)
    out = Path(out)
    asp = normalize_aspect(aspect)
    raw_cfg = dict(config or {})
    cfg = resolve_netgo_config(raw_cfg)

    if bool(cfg["evaluate_only"]):
        return run_ltr_evaluate_only(root, out, asp, cfg, method_name="netgo", started=started)

    pretrained_dir = Path(cfg["pretrained_dir"]) if cfg.get("pretrained_dir") else None
    if pretrained_dir is None:
        check_training_allowed()

    limitations: list[str] = []

    seq_components = [c for c in cfg["components"] if c != "net_knn"]
    uses_net_knn = "net_knn" in cfg["components"]

    if pretrained_dir is not None:
        meta = json.loads((pretrained_dir / "model_meta.json").read_text(encoding="utf-8"))
        verify_pretrained_meta(
            meta, cfg, raw_cfg, method_name="netgo", aspect=asp, pretrained_dir=pretrained_dir
        )
        terms = [str(t) for t in meta["terms"]]
        ontology_id = str(meta["ontology"])
        ds_path = find_input_file(root, asp, ("dataset.npz",))
        if ds_path is None:
            raise FileNotFoundError(f"dataset.npz required under {root} for test_ids")
        with np.load(ds_path, allow_pickle=False) as dz:
            test_ids = [str(x) for x in dz["test_ids"].tolist()]
            raw_test_labels = load_matrix_from_npz(dz, "test_labels")
            src_terms = [str(x) for x in dz["terms"].tolist()] if "terms" in dz else terms
        test_labels = (
            _align_score_matrix(raw_test_labels, test_ids, src_terms, test_ids, terms, ds_path)
            if raw_test_labels is not None
            else None
        )
        obo_path = find_input_file(root, asp, ("ontology.obo", "go.obo", "go-basic.obo"))
        edges_npz = find_input_file(root, asp, ("ontology_edges.npz",))
        dag: TermDAG | None = None
        if obo_path is not None:
            dag = TermDAG.from_obo(obo_path, terms, asp)
        elif edges_npz is not None:
            with np.load(edges_npz, allow_pickle=False) as ez:
                dag = TermDAG(terms, list(zip(ez["child_terms"].tolist(), ez["parent_terms"].tolist())))
        if dag is not None and test_labels is not None and cfg["propagate_labels"]:
            test_labels = dag.propagate_max(test_labels, binary=True)

        with np.load(pretrained_dir / "components_state.npz", allow_pickle=False) as state_z:
            test_comp_map, comp_diag = score_sequence_components_from_saved(
                root, asp, test_ids, terms, cfg, state_z, seq_components
            )
            net_summary_info: dict[str, Any] | None = None
            if uses_net_knn:
                comp_file = find_input_file(root, asp, ("component_net_knn.npz",))
                if comp_file is not None:
                    with np.load(comp_file, allow_pickle=False) as nz:
                        n_mat = load_matrix_from_npz(nz, "test")
                        if n_mat is None:
                            raise ValueError(f"Missing 'test' matrix in {comp_file}")
                        s_ids = [str(x) for x in nz["test_ids"].tolist()] if "test_ids" in nz else test_ids
                        s_terms = [str(x) for x in nz["terms"].tolist()] if "terms" in nz else terms
                        test_comp_map["net_knn"] = _align_score_matrix(
                            n_mat, s_ids, s_terms, test_ids, terms, comp_file
                        )
                        comp_diag["net_knn"] = {"source": "precomputed_scores"}
                else:
                    tr_ids_saved = [str(x) for x in state_z["train_ids"].tolist()]
                    tr_lbl_saved = load_matrix_from_npz(state_z, "train_labels")
                    net_nodes = state_z["net_nodes"]
                    net_weights = load_matrix_from_npz(state_z, "net_weights")
                    if tr_lbl_saved is None or net_weights is None:
                        raise ValueError("Saved state missing network weights or train_labels for net_knn")
                    net_knn = NetKNNComponent(
                        homology_max_evalue=cfg["net_knn_homology_max_evalue"],
                        only_training_neighbours=cfg["net_knn_only_training_neighbours"],
                    ).fit(tr_ids_saved, tr_lbl_saved, net_nodes, net_weights)
                    s_hits = load_string_homology_hits(root, asp)
                    net_mat, net_te_st = net_knn.predict(test_ids, s_hits)
                    test_comp_map["net_knn"] = net_mat
                    comp_diag["net_knn"] = {"source": "saved_net_knn_state", "test": net_te_st}
                    net_summary_info = {
                        "nodes": int(len(net_nodes)),
                        "undirected_edges": int(net_weights.nnz // 2),
                        "test_resolution": net_te_st,
                    }

        ranker = PairwiseRanker(
            max_depth=cfg["ltr_max_depth"],
            n_estimators=cfg["ltr_n_estimators"],
            learning_rate=cfg["ltr_learning_rate"],
            objective=cfg["ltr_objective"],
            subsample=cfg["ltr_subsample"],
            colsample_bytree=cfg["ltr_colsample_bytree"],
            reg_lambda=cfg["ltr_reg_lambda"],
            score_transform=meta["score_transform"],
            seed=cfg["seed"],
        )
        ranker.model_str = (pretrained_dir / "ranker_model.json").read_text(encoding="utf-8")
        ranker.transform_params = {k: float(v) for k, v in meta["transform_params"].items()}
        test_cands = generate_candidates(
            [test_comp_map[c] for c in cfg["components"]],
            cfg["components"],
            top_k=cfg["candidate_top_k"],
        )
        pred_mat, raw_scores, cal_scores = ranker.predict_matrix(test_cands, len(test_ids), len(terms))
        if dag is not None and cfg["propagate_predictions"]:
            pred_mat = dag.propagate_max(pred_mat, binary=False)
        pred_mat = top_k_predictions_per_protein(
            pred_mat, cfg["top_k_predictions"], dag.depth if dag is not None else None
        )
        eval_summary = evaluate_if_labelled(pred_mat, test_labels, test_ids, terms, ontology_id, root, asp)
        summary: dict[str, Any] = {
            "method": "netgo",
            "protocol": "reference",
            "mode": "inference_from_saved",
            "aspect": asp,
            "ontology": ontology_id,
            "counts": {
                "test_proteins": len(test_ids),
                "active_terms": len(terms),
                "test_candidate_pairs": int(len(test_cands.query_indices)),
                "predicted_nonzero_pairs": int(pred_mat.nnz),
            },
            "network": net_summary_info,
            "components": comp_diag,
            "evaluation": eval_summary,
            "limitations": limitations,
            "outputs": ["predictions.npz", "candidates.npz", "summary.json"],
            "elapsed_seconds": round(time.time() - started, 4),
        }
        write_pipeline_outputs(
            out,
            method_name="netgo",
            aspect=asp,
            ontology_id=ontology_id,
            test_ids=test_ids,
            terms=terms,
            pred_matrix=pred_mat,
            test_candidates=test_cands,
            raw_pair_scores=raw_scores,
            cal_pair_scores=cal_scores,
            ranker=ranker,
            state_arrays=None,
            cfg=cfg,
            summary=summary,
        )
        return summary

    # Full training + inference pipeline
    split, dag, ontology_id, dag_limits = load_dataset_and_dag(
        root,
        asp,
        use_ltr2=bool(cfg["use_ltr2"]),
        propagate_labels=bool(cfg["propagate_labels"]),
        min_term_count=int(cfg["min_term_count"]),
    )
    limitations.extend(dag_limits)

    precomputed = load_precomputed_components(
        root, asp, cfg["components"], split.ltr_ids, split.test_ids, split.terms
    )
    comp_scores, comp_diag, state_arrays, comp_limits = build_sequence_components(
        root, asp, split, cfg, precomputed, seq_components
    )
    limitations.extend(comp_limits)

    network_report: dict[str, Any] | None = None
    if uses_net_knn:
        if "net_knn" in precomputed:
            ltr_n, test_n = precomputed["net_knn"]
            comp_scores["net_knn"] = (ltr_n, test_n)
            comp_diag["net_knn"] = {
                "source": "precomputed_scores",
                "ltr_nnz": int(ltr_n.nnz),
                "test_nnz": int(test_n.nnz),
            }
            network_report = {"source": "precomputed_scores"}
        else:
            net_nodes, net_weights, net_info = load_string_network_input(root, asp, cfg)
            net_knn = NetKNNComponent(
                homology_max_evalue=cfg["net_knn_homology_max_evalue"],
                only_training_neighbours=cfg["net_knn_only_training_neighbours"],
            ).fit(split.train_ids, split.train_labels, net_nodes, net_weights)
            s_hits = load_string_homology_hits(root, asp)
            if s_hits is None:
                limitations.append(
                    "No string_hits/blast_hits supplied for Net-KNN HOMO homology fallback; "
                    "proteins absent from STRING default to NOHO"
                )
            ltr_net, ltr_net_diag = net_knn.predict(split.ltr_ids, s_hits)
            test_net, test_net_diag = net_knn.predict(split.test_ids, s_hits)
            comp_scores["net_knn"] = (ltr_net, test_net)
            state_arrays["train_ids"] = np.asarray(split.train_ids, dtype=str)
            state_arrays.update(csr_to_npz_dict(split.train_labels, "train_labels"))
            state_arrays["net_nodes"] = net_nodes
            state_arrays.update(csr_to_npz_dict(net_weights, "net_weights"))

            train_in_net = sum(pid in net_knn.node_index for pid in split.train_ids)
            comp_diag["net_knn"] = {
                "source": "fitted_from_string_network",
                "homology_max_evalue": float(cfg["net_knn_homology_max_evalue"]),
                "only_training_neighbours": bool(cfg["net_knn_only_training_neighbours"]),
                "train_proteins_in_network": int(train_in_net),
                "ltr": ltr_net_diag,
                "test": test_net_diag,
            }
            network_report = {
                **net_info,
                "train_proteins_in_network": int(train_in_net),
                "ltr_resolution": ltr_net_diag,
                "test_resolution": test_net_diag,
            }
    else:
        limitations.append("net_knn was omitted from configured NetGO components")

    missing_std = [c for c in NETGO_COMPONENTS if c not in cfg["components"]]
    if missing_std:
        limitations.append(f"Configured component subset omitted published NetGO component(s): {missing_std}")

    ltr_cands = generate_candidates(
        [comp_scores[c][0] for c in cfg["components"]],
        cfg["components"],
        top_k=cfg["candidate_top_k"],
    )
    ranker = PairwiseRanker(
        max_depth=cfg["ltr_max_depth"],
        n_estimators=cfg["ltr_n_estimators"],
        learning_rate=cfg["ltr_learning_rate"],
        objective=cfg["ltr_objective"],
        subsample=cfg["ltr_subsample"],
        colsample_bytree=cfg["ltr_colsample_bytree"],
        reg_lambda=cfg["ltr_reg_lambda"],
        score_transform=cfg["score_transform"],
        seed=cfg["seed"],
    ).fit(ltr_cands, split.ltr_labels)

    test_cands = generate_candidates(
        [comp_scores[c][1] for c in cfg["components"]],
        cfg["components"],
        top_k=cfg["candidate_top_k"],
    )
    pred_mat, raw_scores, cal_scores = ranker.predict_matrix(
        test_cands, len(split.test_ids), len(split.terms)
    )
    if dag is not None and cfg["propagate_predictions"]:
        pred_mat = dag.propagate_max(pred_mat, binary=False)
    pred_mat = top_k_predictions_per_protein(
        pred_mat, cfg["top_k_predictions"], dag.depth if dag is not None else None
    )

    ltr_y = extract_pair_labels(split.ltr_labels, ltr_cands.query_indices, ltr_cands.term_indices)
    eval_summary = evaluate_if_labelled(
        pred_mat,
        split.test_labels,
        split.test_ids,
        split.terms,
        ontology_id,
        root,
        asp,
        train_labels=split.train_labels,
    )

    summary = {
        "method": "netgo",
        "protocol": "reference",
        "mode": "train_and_predict",
        "aspect": asp,
        "ontology": ontology_id,
        "counts": {
            "train_proteins": len(split.train_ids),
            "ltr_proteins": len(split.ltr_ids),
            "ltr1_proteins": split.ltr1_count,
            "ltr2_proteins": split.ltr2_count,
            "test_proteins": len(split.test_ids),
            "active_terms": len(split.terms),
            "dag_edges": 0 if dag is None else int(dag.edge_count),
            "ltr_candidate_pairs": int(len(ltr_cands.query_indices)),
            "ltr_positive_pairs": int(ltr_y.sum()),
            "test_candidate_pairs": int(len(test_cands.query_indices)),
            "predicted_nonzero_pairs": int(pred_mat.nnz),
        },
        "split_checks": {
            "disjoint_partitions": True,
            "timestamps_verified": split.timestamps_checked,
            "use_ltr2": bool(cfg["use_ltr2"]),
        },
        "network": network_report,
        "ltr": {
            "objective": ranker.objective,
            "candidate_top_k": int(cfg["candidate_top_k"]),
            "max_depth": int(cfg["ltr_max_depth"]),
            "n_estimators": int(cfg["ltr_n_estimators"]),
            "learning_rate": float(cfg["ltr_learning_rate"]),
            "subsample": float(cfg["ltr_subsample"]),
            "colsample_bytree": float(cfg["ltr_colsample_bytree"]),
            "reg_lambda": float(cfg["ltr_reg_lambda"]),
            "score_transform": ranker.score_transform,
            "feature_importances": {
                comp: round(float(imp), 6) for comp, imp in zip(cfg["components"], ranker.feature_importances)
            },
        },
        "components": comp_diag,
        "evaluation": eval_summary,
        "limitations": limitations,
        "outputs": [
            "predictions.npz",
            "candidates.npz",
            "ranker_model.json",
            "components_state.npz",
            "model_meta.json",
            "summary.json",
        ],
        "elapsed_seconds": round(time.time() - started, 4),
    }

    write_pipeline_outputs(
        out,
        method_name="netgo",
        aspect=asp,
        ontology_id=ontology_id,
        test_ids=split.test_ids,
        terms=split.terms,
        pred_matrix=pred_mat,
        test_candidates=test_cands,
        raw_pair_scores=raw_scores,
        cal_pair_scores=cal_scores,
        ranker=ranker,
        state_arrays=state_arrays,
        cfg=cfg,
        summary=summary,
    )
    return summary
