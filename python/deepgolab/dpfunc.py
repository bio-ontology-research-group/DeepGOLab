"""DPFunc domain-guided protein structure function predictor (Wang et al., Nature Communications 2025).

Pure-PyTorch (DGL-free) implementation of DPFunc from precomputed residue embeddings,
C-alpha contact graphs, and InterPro domain annotations, with exact state-dict parity
against upstream ``CSUBioGroup/DPFunc`` checkpoints.

Primary references
------------------
- Wenkang Wang, Yunyan Shuai, Min Zeng, Wei Fan & Min Li (2025). "DPFunc: accurately predicting
  protein function via deep learning with domain-guided structure information." *Nature
  Communications*, 16, 70. DOI: 10.1038/s41467-024-54816-8
- Upstream repository: https://github.com/CSUBioGroup/DPFunc
- Zenodo archive: https://zenodo.org/records/13843028
"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import re
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ASPECT_NAMESPACES: dict[str, str] = {
    "mf": "molecular_function",
    "bp": "biological_process",
    "cc": "cellular_component",
}
ASPECT_ROOTS: dict[str, str] = {
    "mf": "GO:0003674",
    "bp": "GO:0008150",
    "cc": "GO:0005575",
}

DPFUNC_OPTIMIZERS: tuple[str, ...] = ("adamw", "adam", "sgd")
DPFUNC_SELECTIONS: tuple[str, ...] = ("last_k", "best_val")

DEFAULT_PARAMS: dict[str, Any] = {
    "inter_size": 22369,
    "inter_hid": 1280,
    "graph_size": 1280,
    "graph_hid": 1280,
    "heads": 4,
    "dropout": 0.3,
    "attention_scale": 1280.0,
    "contact_threshold": None,
    "graph_self_loops": False,
    "focal_gamma": 2.0,
    "optimizer": "adamw",
    "weight_decay": 0.01,
    "learning_rate": 0.0001,
    "batch_size": 64,
    "epochs": 15,
    "ensemble_last_k": 3,
    "checkpoint_selection": "last_k",
    "propagate_hierarchy": True,
    "hierarchy_relations": ["is_a", "part_of"],
    "exclude_aspect_root": False,
    "train": False,
    "evaluate_only": False,
    "device": "cpu",
    "seed": 0,
}

LIMITATIONS: tuple[str, ...] = (
    "Precomputed features required: residue-level embeddings (upstream uses ESM-2 esm2_t33_650M_UR50D "
    "layer 31 despite paper prose naming ESM-1b), C-alpha contact graphs (upstream code uses <= 12 A "
    "without self-loops despite paper prose stating < 10 A with A + I), and InterPro signature indices "
    "must be supplied in pickle-free NPZ archives.",
    "Upstream checkpoint deserialization policy: native upstream .pt checkpoints wrap model_state_dict "
    "and optimizer_state_dict with torch.save; DeepGO Lab loads .pt files strictly with "
    "torch.load(..., weights_only=True) (plus pickle-free .npz and .safetensors support) and rejects "
    "upstream pickled MultiLabelBinarizer (.mlb) and pickled DGLGraph inputs.",
    "Upstream fixed attention divisor and batch statistics: DPFunc/models.py divides per-head dot "
    "products by sqrt(1280.0) by default (configurable via attention_scale) and places BatchNorm1d "
    "before both GraphConv layers and the classifier MLP.",
    "Upstream checkpoint ensemble selection: DPFunc_main.py retains the last K (default 3) training "
    "epochs rather than the best validation Fmax epoch, averaging their sigmoid probabilities.",
)


def resolve_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and merge user configuration against ``DEFAULT_PARAMS``."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = set(raw) - DEFAULT_PARAMS.keys()
    if unknown:
        raise ValueError(f"Unknown DPFunc configuration parameters: {sorted(unknown)}")
    cfg = copy.deepcopy(DEFAULT_PARAMS)
    cfg.update(raw)

    for bool_key in ("graph_self_loops", "propagate_hierarchy", "exclude_aspect_root", "train", "evaluate_only"):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean, got {cfg[bool_key]!r}")

    for pos_int_key in (
        "inter_size",
        "inter_hid",
        "graph_size",
        "graph_hid",
        "heads",
        "batch_size",
        "epochs",
        "ensemble_last_k",
    ):
        val = cfg[pos_int_key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{pos_int_key} must be a positive integer, got {val!r}")

    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int):
        raise ValueError(f"seed must be an integer, got {cfg['seed']!r}")

    if isinstance(cfg["dropout"], bool) or not isinstance(cfg["dropout"], (int, float)):
        raise ValueError(f"dropout must lie in [0, 1), got {cfg['dropout']!r}")
    dropout = float(cfg["dropout"])
    if not np.isfinite(dropout) or not (0.0 <= dropout < 1.0):
        raise ValueError(f"dropout must lie in [0, 1), got {cfg['dropout']!r}")
    cfg["dropout"] = dropout

    att_scale = cfg["attention_scale"]
    if att_scale is not None:
        if isinstance(att_scale, bool) or not isinstance(att_scale, (int, float)):
            raise ValueError(f"attention_scale must be positive and finite, got {att_scale!r}")
        scale_f = float(att_scale)
        if not np.isfinite(scale_f) or scale_f <= 0.0:
            raise ValueError(f"attention_scale must be positive and finite, got {att_scale!r}")
        cfg["attention_scale"] = scale_f

    ct = cfg["contact_threshold"]
    if ct is not None:
        if isinstance(ct, bool) or not isinstance(ct, (int, float)) or not np.isfinite(float(ct)) or float(ct) <= 0.0:
            raise ValueError("contact_threshold must be None or a positive finite float (Angstroms)")
        cfg["contact_threshold"] = float(ct)

    if isinstance(cfg["focal_gamma"], bool) or not isinstance(cfg["focal_gamma"], (int, float)):
        raise ValueError(f"focal_gamma must be >= 0, got {cfg['focal_gamma']!r}")
    gamma = float(cfg["focal_gamma"])
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"focal_gamma must be >= 0, got {cfg['focal_gamma']!r}")
    cfg["focal_gamma"] = gamma

    if isinstance(cfg["weight_decay"], bool) or not isinstance(cfg["weight_decay"], (int, float)):
        raise ValueError(f"weight_decay must be >= 0, got {cfg['weight_decay']!r}")
    wd = float(cfg["weight_decay"])
    if not np.isfinite(wd) or wd < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {cfg['weight_decay']!r}")
    cfg["weight_decay"] = wd

    if isinstance(cfg["learning_rate"], bool) or not isinstance(cfg["learning_rate"], (int, float)):
        raise ValueError(f"learning_rate must be > 0, got {cfg['learning_rate']!r}")
    lr = float(cfg["learning_rate"])
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {cfg['learning_rate']!r}")
    cfg["learning_rate"] = lr

    opt_key = str(cfg["optimizer"]).lower()
    if opt_key not in DPFUNC_OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {DPFUNC_OPTIMIZERS}, got {cfg['optimizer']!r}")
    cfg["optimizer"] = opt_key

    if cfg["checkpoint_selection"] not in DPFUNC_SELECTIONS:
        raise ValueError(
            f"checkpoint_selection must be one of {DPFUNC_SELECTIONS}, got {cfg['checkpoint_selection']!r}"
        )

    rels = cfg["hierarchy_relations"]
    if not isinstance(rels, Sequence) or isinstance(rels, (str, bytes)) or not rels:
        raise ValueError("hierarchy_relations must be a non-empty list of GO relation names")
    allowed_rels = {
        "is_a",
        "part_of",
        "regulates",
        "positively_regulates",
        "negatively_regulates",
    }
    clean_rels = [str(r) for r in rels]
    bad_rels = set(clean_rels) - allowed_rels
    if bad_rels or "is_a" not in clean_rels:
        raise ValueError(
            f"hierarchy_relations must contain 'is_a' and subset {sorted(allowed_rels)}, got {clean_rels}"
        )
    cfg["hierarchy_relations"] = clean_rels
    if not isinstance(cfg["device"], str) or not cfg["device"].strip():
        raise ValueError("device must be a non-empty string")
    cfg["device"] = str(cfg["device"])

    if cfg["train"] and cfg["evaluate_only"]:
        raise ValueError("Cannot set both train=True and evaluate_only=True")
    if (
        not cfg["propagate_hierarchy"]
        and "hierarchy_relations" in raw
        and cfg["hierarchy_relations"] != DEFAULT_PARAMS["hierarchy_relations"]
    ):
        raise ValueError("hierarchy_relations has no effect when propagate_hierarchy=False")
    if cfg["evaluate_only"]:
        allowed_eval = {"evaluate_only", "propagate_hierarchy", "hierarchy_relations", "exclude_aspect_root", "device"}
        ignored = sorted(k for k in raw if k not in allowed_eval and cfg[k] != DEFAULT_PARAMS[k])
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )
    return cfg


validate_params = resolve_params


@dataclass(frozen=True)
class BatchedGraph:
    """Disjoint union of residue contact graphs for one mini-batch of proteins (replaces DGLGraph)."""

    num_graphs: int
    node_counts: torch.Tensor  # (B,) int64
    graph_ids: torch.Tensor  # (total_nodes,) int64 in 0..B-1
    edge_src: torch.Tensor  # (total_edges,) int64
    edge_dst: torch.Tensor  # (total_edges,) int64
    features: torch.Tensor  # (total_nodes, graph_size) float32

    @property
    def total_nodes(self) -> int:
        return int(self.features.shape[0])

    def to(self, device: torch.device | str) -> BatchedGraph:
        dev = torch.device(device)
        return BatchedGraph(
            num_graphs=self.num_graphs,
            node_counts=self.node_counts.to(dev),
            graph_ids=self.graph_ids.to(dev),
            edge_src=self.edge_src.to(dev),
            edge_dst=self.edge_dst.to(dev),
            features=self.features.to(dev),
        )


@dataclass(frozen=True)
class SplitDataset:
    """Validated pickle-free per-split DPFunc dataset."""

    ids: tuple[str, ...]
    node_ptr: np.ndarray  # (N + 1,) int64
    residue_features: np.ndarray  # (total_nodes, D_in) float32
    edge_ptr: np.ndarray  # (N + 1,) int64
    edge_src: np.ndarray  # (total_edges,) int64 (local 0..L_i-1 per protein)
    edge_dst: np.ndarray  # (total_edges,) int64 (local 0..L_i-1 per protein)
    domain_indptr: np.ndarray  # (N + 1,) int64
    domain_indices: np.ndarray  # (nnz,) int64
    domain_data: np.ndarray  # (nnz,) float32
    inter_size: int
    labels: np.ndarray | None = None  # (N, C) float32 or None
    terms: tuple[str, ...] | None = None
    plddt: np.ndarray | None = None  # (total_nodes,) float32 optional

    @property
    def num_proteins(self) -> int:
        return len(self.ids)

    @property
    def feature_dim(self) -> int:
        return int(self.residue_features.shape[1])

    def slice_batch(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        add_self_loops: bool = False,
        device: torch.device | str = "cpu",
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], BatchedGraph, torch.Tensor | None]:
        """Collate protein indices into ``(inter_bag_tuple, BatchedGraph, optional_labels)``."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.ndim != 1 or len(idx_arr) == 0:
            raise ValueError("Batch indices must be a non-empty 1D integer sequence")
        dev = torch.device(device)

        node_counts_list: list[int] = []
        feat_chunks: list[np.ndarray] = []
        src_chunks: list[np.ndarray] = []
        dst_chunks: list[np.ndarray] = []
        dom_idx_chunks: list[np.ndarray] = []
        dom_val_chunks: list[np.ndarray] = []
        dom_offsets = [0]

        node_offset = 0
        for row_i in idx_arr.tolist():
            n_start = int(self.node_ptr[row_i])
            n_end = int(self.node_ptr[row_i + 1])
            length = n_end - n_start
            node_counts_list.append(length)
            feat_chunks.append(self.residue_features[n_start:n_end])

            e_start = int(self.edge_ptr[row_i])
            e_end = int(self.edge_ptr[row_i + 1])
            u_local = self.edge_src[e_start:e_end]
            v_local = self.edge_dst[e_start:e_end]
            if add_self_loops:
                diag = np.arange(length, dtype=np.int64)
                if len(u_local) > 0:
                    non_loop = u_local != v_local
                    u_local = np.concatenate([u_local[non_loop], diag])
                    v_local = np.concatenate([v_local[non_loop], diag])
                else:
                    u_local = diag
                    v_local = diag
            if len(u_local) > 0:
                src_chunks.append(u_local + node_offset)
                dst_chunks.append(v_local + node_offset)
            node_offset += length

            d_start = int(self.domain_indptr[row_i])
            d_end = int(self.domain_indptr[row_i + 1])
            dom_idx_chunks.append(self.domain_indices[d_start:d_end])
            dom_val_chunks.append(self.domain_data[d_start:d_end])
            dom_offsets.append(dom_offsets[-1] + (d_end - d_start))

        counts_np = np.asarray(node_counts_list, dtype=np.int64)
        graph_ids_np = np.repeat(np.arange(len(idx_arr), dtype=np.int64), counts_np)
        feats_np = np.vstack(feat_chunks).astype(np.float32, copy=False)
        if src_chunks:
            src_np = np.concatenate(src_chunks).astype(np.int64, copy=False)
            dst_np = np.concatenate(dst_chunks).astype(np.int64, copy=False)
        else:
            src_np = np.empty(0, dtype=np.int64)
            dst_np = np.empty(0, dtype=np.int64)

        dom_indices_np = (
            np.concatenate(dom_idx_chunks).astype(np.int64, copy=False)
            if dom_offsets[-1] > 0
            else np.empty(0, dtype=np.int64)
        )
        dom_vals_np = (
            np.concatenate(dom_val_chunks).astype(np.float32, copy=False)
            if dom_offsets[-1] > 0
            else np.empty(0, dtype=np.float32)
        )
        dom_indptr_np = np.asarray(dom_offsets, dtype=np.int64)

        inter_tuple = (
            torch.as_tensor(dom_indices_np, dtype=torch.long, device=dev),
            torch.as_tensor(dom_indptr_np, dtype=torch.long, device=dev),
            torch.as_tensor(dom_vals_np, dtype=torch.float32, device=dev),
        )
        batched_graph = BatchedGraph(
            num_graphs=len(idx_arr),
            node_counts=torch.as_tensor(counts_np, dtype=torch.long, device=dev),
            graph_ids=torch.as_tensor(graph_ids_np, dtype=torch.long, device=dev),
            edge_src=torch.as_tensor(src_np, dtype=torch.long, device=dev),
            edge_dst=torch.as_tensor(dst_np, dtype=torch.long, device=dev),
            features=torch.as_tensor(feats_np, dtype=torch.float32, device=dev),
        )
        batch_labels = (
            torch.as_tensor(self.labels[idx_arr], dtype=torch.float32, device=dev)
            if self.labels is not None
            else None
        )
        return inter_tuple, batched_graph, batch_labels


def build_contact_edges_from_coords(
    coords: np.ndarray,
    *,
    distance_threshold: float = 12.0,
    include_self_loops: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build directed residue contact edges ``(edge_src, edge_dst)`` from 3D C-alpha coordinates.

    Matches upstream ``build_graph`` in ``DPFunc_demo_pipeline/scripts/build_data_demo.py``:
    connects residue pairs ``(u, v)`` with Euclidean distance ``<= distance_threshold``
    (excluding ``u == v`` unless ``include_self_loops=True``).
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError(f"Expected non-empty coordinate array of shape (L, 3), got {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("Non-finite C-alpha coordinates")
    if not np.isfinite(distance_threshold) or distance_threshold <= 0.0:
        raise ValueError(f"distance_threshold must be > 0, got {distance_threshold}")
    diff = pts[:, None, :] - pts[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    mask = dist_sq <= float(distance_threshold) ** 2
    if not include_self_loops:
        np.fill_diagonal(mask, False)
    else:
        np.fill_diagonal(mask, True)
    src, dst = np.nonzero(mask)
    return src.astype(np.int64), dst.astype(np.int64)


# ---------------------------------------------------------------------------
# Pure-PyTorch DPFunc neural modules (state_dict-compatible with CSUBioGroup/DPFunc)
# ---------------------------------------------------------------------------


def segment_softmax(scores: torch.Tensor, graph_ids: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Numerically stable per-graph node softmax matching ``dgl.softmax_nodes``.

    Parameters
    ----------
    scores:
        1D or ``(N, 1)`` tensor of unnormalized node attention logits.
    graph_ids:
        1D ``int64`` tensor of shape ``(N,)`` mapping each node to graph ``0 .. num_graphs-1``.
    num_graphs:
        Number of graphs ``B`` in the batch.
    """
    flat = scores.reshape(-1)
    if flat.numel() == 0:
        return scores.clone()
    max_per_graph = torch.full((num_graphs,), -torch.inf, dtype=flat.dtype, device=flat.device)
    max_per_graph.scatter_reduce_(0, graph_ids, flat, reduce="amax", include_self=True)
    shifted = torch.exp(flat - max_per_graph[graph_ids])
    denom = torch.zeros(num_graphs, dtype=flat.dtype, device=flat.device)
    denom.index_add_(0, graph_ids, shifted)
    probs = shifted / denom[graph_ids].clamp_min(torch.finfo(flat.dtype).tiny)
    return probs.reshape_as(scores)


class GraphConvLayer(nn.Module):
    """Pure-PyTorch equivalent of ``dgl.nn.pytorch.GraphConv(..., norm='both', weight=True, bias=True)``.

    State-dict parameter names ``weight`` of shape ``(in_feats, out_feats)`` and ``bias`` of shape
    ``(out_feats,)`` match ``dglnn.GraphConv`` bit-for-bit, so upstream DPFunc checkpoints load
    directly via ``load_state_dict`` without key renaming or weight transposition.

    Message passing matches DGL's default ``norm='both'``, ``allow_zero_in_degree=False`` semantics
    on nodes with positive degree (and gracefully zeroes isolated nodes' neighbor messages):
    ``h'_j = sum_{i -> j} (h_i / sqrt(out_deg(i))) @ W / sqrt(in_deg(j)) + bias``.
    """

    def __init__(self, in_feats: int, out_feats: int) -> None:
        super().__init__()
        if in_feats < 1 or out_feats < 1:
            raise ValueError("GraphConvLayer dimensions must be >= 1")
        self.in_feats = int(in_feats)
        self.out_feats = int(out_feats)
        self.weight = nn.Parameter(torch.empty(self.in_feats, self.out_feats))
        self.bias = nn.Parameter(torch.zeros(self.out_feats))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, graph: BatchedGraph, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim != 2 or feat.shape != (graph.total_nodes, self.in_feats):
            raise ValueError(
                f"Expected node features of shape ({graph.total_nodes}, {self.in_feats}), "
                f"got {tuple(feat.shape)}"
            )
        n_nodes = graph.total_nodes
        if graph.edge_src.numel() == 0:
            return self.bias.unsqueeze(0).expand(n_nodes, self.out_feats).clone()

        ones = torch.ones(graph.edge_src.numel(), dtype=feat.dtype, device=feat.device)
        out_deg = torch.zeros(n_nodes, dtype=feat.dtype, device=feat.device)
        in_deg = torch.zeros(n_nodes, dtype=feat.dtype, device=feat.device)
        out_deg.index_add_(0, graph.edge_src, ones)
        in_deg.index_add_(0, graph.edge_dst, ones)

        out_norm = torch.where(out_deg > 0, out_deg.clamp_min(1.0).rsqrt(), torch.zeros_like(out_deg))
        in_norm = torch.where(in_deg > 0, in_deg.clamp_min(1.0).rsqrt(), torch.zeros_like(in_deg))

        scaled_src = feat * out_norm.unsqueeze(1)
        if self.in_feats > self.out_feats:
            projected = scaled_src @ self.weight
            agg = torch.zeros((n_nodes, self.out_feats), dtype=feat.dtype, device=feat.device)
            agg.index_add_(0, graph.edge_dst, projected[graph.edge_src])
        else:
            agg_in = torch.zeros((n_nodes, self.in_feats), dtype=feat.dtype, device=feat.device)
            agg_in.index_add_(0, graph.edge_dst, scaled_src[graph.edge_src])
            agg = agg_in @ self.weight

        return agg * in_norm.unsqueeze(1) + self.bias


class DomainEmbeddingNet(nn.Module):
    """InterPro domain encoder matching ``inter_model`` in ``DPFunc/models.py``."""

    def __init__(self, input_size: int, hidden_size: int, *, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding_layer = nn.EmbeddingBag(
            int(input_size), int(hidden_size), mode="sum", include_last_offset=True
        )
        self.linearLayer = nn.Sequential(
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.Dropout(float(dropout)),
            nn.ReLU(),
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.Dropout(float(dropout)),
            nn.ReLU(),
        )

    def forward(self, inter_feature: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        indices, offsets, per_sample_weights = inter_feature
        h = F.relu(self.embedding_layer(indices, offsets, per_sample_weights))
        return self.linearLayer(h)


class DomainGuidedAttention(nn.Module):
    """Domain-guided residue attention block matching ``transformer_block`` in ``DPFunc/models.py``."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        head: int = 4,
        *,
        attention_scale: float | None = 1280.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.head = int(head)
        self.attention_scale = float(hidden_dim if attention_scale is None else attention_scale)

        self.trans_q_list = nn.ModuleList(
            [nn.Linear(self.in_dim, self.hidden_dim, bias=False) for _ in range(self.head)]
        )
        self.trans_k_list = nn.ModuleList(
            [nn.Linear(self.in_dim, self.hidden_dim, bias=False) for _ in range(self.head)]
        )
        self.trans_v_list = nn.ModuleList(
            [nn.Linear(self.in_dim, self.hidden_dim, bias=False) for _ in range(self.head)]
        )
        self.concat_trans = nn.Linear(self.hidden_dim * self.head, self.hidden_dim, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.layernorm = nn.LayerNorm(self.in_dim)

    def forward_with_weights(
        self,
        graph: BatchedGraph,
        residue_h: torch.Tensor,
        inter_h_per_node: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = math.sqrt(self.attention_scale)
        multi_output: list[torch.Tensor] = []
        head_alphas: list[torch.Tensor] = []
        for i in range(self.head):
            q = self.trans_q_list[i](residue_h)
            k = self.trans_k_list[i](inter_h_per_node)
            v = self.trans_v_list[i](residue_h)
            att = torch.sum((q * k) / scale, dim=1, keepdim=True)
            alpha = segment_softmax(att, graph.graph_ids, graph.num_graphs)
            head_alphas.append(alpha.squeeze(1))
            multi_output.append(v * alpha)

        merged = self.concat_trans(torch.cat(multi_output, dim=1))
        merged = self.layernorm(merged + residue_h)
        output = self.layernorm(self.ff(merged) + merged)
        return output, torch.stack(head_alphas, dim=1)  # (total_nodes, hidden_dim), (total_nodes, head)

    def forward(
        self,
        graph: BatchedGraph,
        residue_h: torch.Tensor,
        inter_h_per_node: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = self.forward_with_weights(graph, residue_h, inter_h_per_node)
        return out


class ResidueGCNBackbone(nn.Module):
    """Two-layer residual GCN + domain-guided attention readout matching ``GCN`` in ``DPFunc/models.py``."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        head: int = 4,
        *,
        dropout: float = 0.3,
        attention_scale: float | None = 1280.0,
    ) -> None:
        super().__init__()
        if in_dim != hidden_dim:
            raise ValueError(
                f"DPFunc residual GCN requires graph_size == graph_hid, got {in_dim} vs {hidden_dim}"
            )
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.bn1 = nn.BatchNorm1d(self.hidden_dim)
        self.bn2 = nn.BatchNorm1d(self.hidden_dim)
        self.conv1 = GraphConvLayer(self.in_dim, self.hidden_dim)
        self.conv2 = GraphConvLayer(self.hidden_dim, self.hidden_dim)
        self.transformer_block = DomainGuidedAttention(
            self.hidden_dim,
            self.hidden_dim,
            head=head,
            attention_scale=attention_scale,
        )

    def forward_with_attention(
        self,
        graph: BatchedGraph,
        h: torch.Tensor,
        inter_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        init_sum = torch.zeros((graph.num_graphs, self.in_dim), dtype=h.dtype, device=h.device)
        init_sum.index_add_(0, graph.graph_ids, h)
        init_avg_h = init_sum / graph.node_counts.to(h.dtype).clamp_min(1.0).unsqueeze(1)

        pre = h
        h = self.bn1(h)
        h = pre + self.dropout(F.relu(self.conv1(graph, h)))

        pre = h
        h = self.bn2(h)
        h = pre + self.dropout(F.relu(self.conv2(graph, h)))

        inter_per_node = inter_f[graph.graph_ids]
        hg, alphas = self.transformer_block.forward_with_weights(graph, h, inter_per_node)
        readout = torch.zeros((graph.num_graphs, self.hidden_dim), dtype=hg.dtype, device=hg.device)
        readout.index_add_(0, graph.graph_ids, hg)
        return readout, init_avg_h, alphas

    def forward(
        self,
        graph: BatchedGraph,
        h: torch.Tensor,
        inter_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        readout, init_avg_h, _ = self.forward_with_attention(graph, h, inter_f)
        return readout, init_avg_h


class DPFuncModel(nn.Module):
    """Complete DPFunc architecture matching ``combine_inter_model`` in ``DPFunc/models.py``.

    Submodule names (``inter_embedding``, ``GNN``, ``classify``) and all nested parameter keys
    match upstream ``combine_inter_model`` 1-to-1 for direct ``state_dict`` compatibility.
    """

    def __init__(
        self,
        inter_size: int,
        inter_hid: int,
        graph_size: int,
        graph_hid: int,
        label_num: int,
        head: int = 4,
        *,
        dropout: float = 0.3,
        attention_scale: float | None = 1280.0,
    ) -> None:
        super().__init__()
        if inter_hid != graph_hid:
            raise ValueError(
                f"DPFunc attention requires inter_hid == graph_hid, got {inter_hid} vs {graph_hid}"
            )
        if graph_size != graph_hid:
            raise ValueError(
                f"DPFunc residual GCN requires graph_size == graph_hid, got {graph_size} vs {graph_hid}"
            )
        if label_num < 1:
            raise ValueError("label_num must be >= 1")

        self.inter_size = int(inter_size)
        self.inter_hid = int(inter_hid)
        self.graph_size = int(graph_size)
        self.graph_hid = int(graph_hid)
        self.label_num = int(label_num)
        self.head = int(head)
        self.dropout_rate = float(dropout)
        self.attention_scale = float(graph_hid if attention_scale is None else attention_scale)

        self.inter_embedding = DomainEmbeddingNet(self.inter_size, self.inter_hid, dropout=dropout)
        self.GNN = ResidueGCNBackbone(
            self.graph_size,
            self.graph_hid,
            head=self.head,
            dropout=dropout,
            attention_scale=self.attention_scale,
        )
        joint_dim = self.graph_size + self.graph_hid
        self.classify = nn.Sequential(
            nn.BatchNorm1d(joint_dim),
            nn.Linear(joint_dim, joint_dim * 2),
            nn.Dropout(float(dropout)),
            nn.ReLU(),
            nn.Linear(joint_dim * 2, joint_dim * 2),
            nn.Dropout(float(dropout)),
            nn.ReLU(),
            nn.Linear(joint_dim * 2, self.label_num),
        )

    def forward_with_attention(
        self,
        inter_feature: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        graph: BatchedGraph,
        graph_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_h = graph.features if graph_h is None else graph_h
        inter_vec = self.inter_embedding(inter_feature)
        graph_feature, init_feature, alphas = self.GNN.forward_with_attention(graph, node_h, inter_vec)
        logits = self.classify(torch.cat((init_feature, graph_feature), dim=1))
        return logits, alphas

    def forward(
        self,
        inter_feature: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        graph: BatchedGraph,
        graph_h: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_attention(inter_feature, graph, graph_h)
        return logits


class FocalLoss(nn.Module):
    """Multi-label sigmoid focal loss matching ``FocalLoss`` in ``DPFunc/model_utils.py`` (Eq. 14)."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError("gamma must be >= 0")
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.exp(-ce_loss)
        return ((1.0 - pt) ** self.gamma * ce_loss).mean()


def detect_significant_residues(
    attention_weights: np.ndarray,
    *,
    plddt: np.ndarray | None = None,
    min_plddt: float = 50.0,
) -> list[list[int]]:
    """Detect candidate functional hotspot residue indices per attention head (Methods p. 10).

    For each head ``i``, residue attention weights ``W_att-i`` are sorted in descending order,
    consecutive gaps ``s_(k) - s_(k+1)`` are computed, the mean gap sets the cutoff, and residues
    are collected from highest attention downward until the first gap strictly exceeding the cutoff.
    If AlphaFold ``pLDDT`` scores are supplied, residues with ``pLDDT < min_plddt`` are filtered out.
    """
    att = np.asarray(attention_weights, dtype=np.float64)
    if att.ndim == 1:
        att = att[:, None]
    if att.ndim != 2 or att.shape[0] < 1:
        raise ValueError(f"Expected attention_weights of shape (L, H) with L >= 1, got {att.shape}")
    if not np.isfinite(att).all():
        raise ValueError("Non-finite values in attention_weights")

    length, n_heads = att.shape
    if plddt is not None:
        conf = np.asarray(plddt, dtype=np.float64)
        if conf.shape != (length,):
            raise ValueError(f"plddt shape {conf.shape} != ({length},)")
    else:
        conf = None

    selected_per_head: list[list[int]] = []
    for h_idx in range(n_heads):
        scores = att[:, h_idx]
        if length == 1:
            cands = [0]
        else:
            order = np.argsort(-scores, kind="stable")
            sorted_scores = scores[order]
            gaps = sorted_scores[:-1] - sorted_scores[1:]
            cutoff = float(np.mean(gaps))
            exceed = np.flatnonzero(gaps > cutoff + 1e-12)
            stop = int(exceed[0]) + 1 if len(exceed) > 0 else length
            cands = [int(idx) for idx in order[:stop].tolist()]
        if conf is not None:
            cands = [idx for idx in cands if conf[idx] >= float(min_plddt)]
        selected_per_head.append(cands)
    return selected_per_head


# ---------------------------------------------------------------------------
# GO DAG true-path hierarchy propagation & CAFA / DPFunc evaluation metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TermHierarchy:
    """Validated acyclic GO parent-child DAG over an aspect vocabulary."""

    terms: tuple[str, ...]
    parents: tuple[tuple[int, ...], ...]
    topo_order: tuple[int, ...]
    rev_topo_order: tuple[int, ...]

    @property
    def num_edges(self) -> int:
        return sum(len(p) for p in self.parents)

    def edges_array(self) -> np.ndarray:
        rows = [[c_idx, p_idx] for c_idx, ps in enumerate(self.parents) for p_idx in ps]
        return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def build_term_hierarchy(
    terms: Sequence[str],
    *,
    parent_edges: np.ndarray | Sequence[tuple[int, int]] | None = None,
    obo_path: Path | None = None,
    relations: Sequence[str] = ("is_a", "part_of"),
) -> TermHierarchy:
    """Build a validated topological GO hierarchy (``child -> parent``) over ``terms``."""
    term_tuple = tuple(str(t).strip() for t in terms)
    if not term_tuple:
        raise ValueError("GO term vocabulary cannot be empty")
    if any(not t for t in term_tuple):
        raise ValueError("GO term vocabulary contains empty strings")
    if len(set(term_tuple)) != len(term_tuple):
        raise ValueError("Duplicate GO terms in vocabulary")

    m = len(term_tuple)
    term_to_idx = {t: i for i, t in enumerate(term_tuple)}
    parent_sets: list[set[int]] = [set() for _ in range(m)]

    if parent_edges is not None:
        arr = np.asarray(parent_edges, dtype=np.int64)
        if arr.size > 0:
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("parent_edges must have shape (E, 2) of [child_idx, parent_idx]")
            for c_idx, p_idx in arr.tolist():
                if not (0 <= c_idx < m and 0 <= p_idx < m):
                    raise ValueError(f"Hierarchy edge ({c_idx}, {p_idx}) out of bounds for {m} terms")
                if c_idx == p_idx:
                    raise ValueError(f"Self-loop in GO hierarchy on {term_tuple[c_idx]}")
                parent_sets[c_idx].add(p_idx)

    if obo_path is not None and obo_path.is_file():
        from .ontology import Ontology

        ont = Ontology.load(obo_path, relations=tuple(relations))
        # Build transitive closure over full ontology so intermediate terms outside `terms`
        # still connect descendants to ancestors inside `terms` (matching upstream get_anchestors).
        for c_idx, term in enumerate(term_tuple):
            resolved = ont.resolve(term)
            if resolved is None:
                continue
            for anc in ont.ancestors([resolved]):
                if anc != resolved and anc in term_to_idx:
                    parent_sets[c_idx].add(term_to_idx[anc])

    parents = tuple(tuple(sorted(ps)) for ps in parent_sets)
    children: list[list[int]] = [[] for _ in range(m)]
    in_deg = [len(ps) for ps in parents]
    for c_idx, ps in enumerate(parents):
        for p_idx in ps:
            children[p_idx].append(c_idx)

    queue: deque[int] = deque(sorted(i for i, d in enumerate(in_deg) if d == 0))
    topo: list[int] = []
    while queue:
        node = queue.popleft()
        topo.append(node)
        ready: list[int] = []
        for ch in sorted(children[node]):
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                ready.append(ch)
        for ch in sorted(ready):
            queue.append(ch)

    if len(topo) != m:
        raise ValueError("Cycle detected in GO hierarchy edges")

    return TermHierarchy(
        terms=term_tuple,
        parents=parents,
        topo_order=tuple(topo),
        rev_topo_order=tuple(reversed(topo)),
    )


def propagate_hierarchy_max(scores: np.ndarray, hierarchy: TermHierarchy) -> np.ndarray:
    """Apply true-path post-processing ``y_post[i] = max(y[i], y[children(i)])`` (Eq. 12)."""
    out = np.asarray(scores, dtype=np.float32).copy()
    if out.ndim != 2 or out.shape[1] != len(hierarchy.terms):
        raise ValueError(f"Expected score matrix of shape (N, {len(hierarchy.terms)}), got {out.shape}")
    for c_idx in hierarchy.rev_topo_order:
        for p_idx in hierarchy.parents[c_idx]:
            out[:, p_idx] = np.maximum(out[:, p_idx], out[:, c_idx])
    return out


def compute_dpfunc_fmax_aupr(
    targets: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """Compute protein-centric ``Fmax`` and threshold-grid ``AUPR`` matching ``DPFunc/evaluation.py``.

    Evaluates thresholds ``t = 0.00, 0.01, ..., 1.00`` (101 points) using ``scores >= t``,
    averaging precision over proteins with >=1 predicted term at ``t`` and recall over evaluated
    proteins with >=1 positive annotation.
    """
    y_true = np.asarray(targets, dtype=np.float32) > 0.5
    y_score = np.asarray(scores, dtype=np.float32)
    if y_true.shape != y_score.shape or y_true.ndim != 2:
        raise ValueError(f"Mismatched target/score shapes: {y_true.shape} vs {y_score.shape}")

    pos_counts = y_true.sum(axis=1)
    valid_rows = pos_counts > 0
    if not np.any(valid_rows):
        return {"fmax": 0.0, "aupr": 0.0, "best_threshold": 0.0, "evaluated_proteins": 0}

    yt = y_true[valid_rows]
    ys = y_score[valid_rows]
    denom_true = pos_counts[valid_rows].astype(np.float64)

    best_f = 0.0
    best_t = 0.0
    precisions: list[float] = []
    recalls: list[float] = []

    for step in range(101):
        cut = step / 100.0
        pred_mask = ys >= cut
        pred_counts = pred_mask.sum(axis=1)
        correct = (pred_mask & yt).sum(axis=1).astype(np.float64)
        r = float(np.mean(correct / denom_true))
        called = pred_counts > 0
        if not np.any(called):
            precisions.append(0.0)
            recalls.append(r)
            continue
        p = float(np.mean(correct[called] / pred_counts[called]))
        precisions.append(p)
        recalls.append(r)
        f_val = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        if (f_val, cut) > (best_f, best_t):
            best_f, best_t = f_val, cut

    rec_arr = np.asarray(recalls, dtype=np.float64)
    prec_arr = np.asarray(precisions, dtype=np.float64)
    order = np.argsort(rec_arr, kind="stable")
    aupr = float(np.trapezoid(prec_arr[order], rec_arr[order]))
    return {
        "fmax": float(best_f),
        "aupr": float(aupr),
        "best_threshold": float(best_t),
        "evaluated_proteins": int(valid_rows.sum()),
    }


# ---------------------------------------------------------------------------
# Strict pickle-free input & checkpoint I/O
# ---------------------------------------------------------------------------


def _validate_ids(raw_ids: np.ndarray, context: str) -> tuple[str, ...]:
    if raw_ids.ndim != 1 or len(raw_ids) == 0:
        raise ValueError(f"{context}: 'ids' must be a non-empty 1D array")
    ids = tuple(str(x).strip() for x in raw_ids.tolist())
    if any(not pid for pid in ids):
        raise ValueError(f"{context}: 'ids' contains empty protein identifier")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{context}: duplicate protein identifiers are not allowed")
    return ids


def _parse_domain_csr(
    archive: Mapping[str, np.ndarray],
    n_proteins: int,
    expected_inter_size: int | None,
    context: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if "domain_indptr" in archive and "domain_indices" in archive:
        indptr = np.asarray(archive["domain_indptr"], dtype=np.int64)
        indices = np.asarray(archive["domain_indices"], dtype=np.int64)
        if indptr.ndim != 1 or len(indptr) != n_proteins + 1:
            raise ValueError(
                f"{context}: domain_indptr must have length {n_proteins + 1}, got {indptr.shape}"
            )
        if indptr[0] != 0 or np.any(np.diff(indptr) < 0) or indptr[-1] != len(indices):
            raise ValueError(f"{context}: malformed CSR domain_indptr / domain_indices")
        if "domain_data" in archive:
            data = np.asarray(archive["domain_data"], dtype=np.float32)
            if data.shape != indices.shape:
                raise ValueError(f"{context}: domain_data shape {data.shape} != {indices.shape}")
        else:
            data = np.ones(len(indices), dtype=np.float32)
        if not np.isfinite(data).all() or np.any(data < 0.0):
            raise ValueError(f"{context}: domain_data must be finite and non-negative")

        file_inter_size: int | None = None
        if "inter_size" in archive:
            raw_is = np.asarray(archive["inter_size"])
            if raw_is.ndim != 0 and raw_is.size != 1:
                raise ValueError(f"{context}: inter_size must be a scalar integer")
            file_inter_size = int(raw_is.reshape(-1)[0])
        inter_size = expected_inter_size if expected_inter_size is not None else file_inter_size
        if inter_size is None:
            raise ValueError(f"{context}: inter_size must be specified in config or NPZ")
        if file_inter_size is not None and file_inter_size != inter_size:
            raise ValueError(
                f"{context}: inter_size mismatch ({file_inter_size} in file vs {inter_size} expected)"
            )
        if len(indices) > 0 and (int(indices.min()) < 0 or int(indices.max()) >= inter_size):
            raise ValueError(f"{context}: domain_indices out of bounds [0, {inter_size})")
        return indptr, indices, data, inter_size

    if "domains" in archive:
        dense = np.asarray(archive["domains"], dtype=np.float32)
        if dense.ndim != 2 or dense.shape[0] != n_proteins or dense.shape[1] < 1:
            raise ValueError(
                f"{context}: dense 'domains' must have shape ({n_proteins}, M), got {dense.shape}"
            )
        if not np.isfinite(dense).all() or np.any(dense < 0.0):
            raise ValueError(f"{context}: dense 'domains' must be finite and non-negative")
        inter_size = dense.shape[1]
        if expected_inter_size is not None and inter_size != expected_inter_size:
            raise ValueError(
                f"{context}: dense domains width {inter_size} != expected inter_size={expected_inter_size}"
            )
        indptr_l = [0]
        idx_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        for r in range(n_proteins):
            nz = np.flatnonzero(dense[r] > 0.0)
            idx_chunks.append(nz.astype(np.int64))
            val_chunks.append(dense[r, nz].astype(np.float32))
            indptr_l.append(indptr_l[-1] + len(nz))
        indptr = np.asarray(indptr_l, dtype=np.int64)
        indices = np.concatenate(idx_chunks) if indptr[-1] > 0 else np.empty(0, dtype=np.int64)
        data = np.concatenate(val_chunks) if indptr[-1] > 0 else np.empty(0, dtype=np.float32)
        return indptr, indices, data, inter_size

    raise ValueError(
        f"{context}: missing domain annotations; provide "
        "('domain_indptr', 'domain_indices'[, 'domain_data']) or dense 'domains'"
    )


def _parse_labels(
    archive: Mapping[str, np.ndarray],
    n_proteins: int,
    expected_terms: tuple[str, ...] | None,
    context: str,
    *,
    require_labels: bool,
) -> tuple[np.ndarray | None, tuple[str, ...] | None]:
    file_terms: tuple[str, ...] | None = None
    if "terms" in archive:
        raw_t = np.asarray(archive["terms"])
        if raw_t.ndim != 1 or len(raw_t) == 0:
            raise ValueError(f"{context}: 'terms' must be a non-empty 1D string array")
        file_terms = tuple(str(t).strip() for t in raw_t.tolist())
        if len(set(file_terms)) != len(file_terms):
            raise ValueError(f"{context}: duplicate GO terms in 'terms'")
        if expected_terms is not None and file_terms != expected_terms:
            raise ValueError(f"{context}: GO term vocabulary order does not match expected terms")

    terms = expected_terms if expected_terms is not None else file_terms

    has_dense = "labels" in archive
    has_csr = "label_indptr" in archive and "label_indices" in archive
    if not has_dense and not has_csr:
        if require_labels:
            raise ValueError(
                f"{context}: training/validation split requires 'labels' or ('label_indptr', 'label_indices')"
            )
        return None, terms

    if has_dense:
        y = np.asarray(archive["labels"], dtype=np.float32)
        if y.ndim != 2 or y.shape[0] != n_proteins or y.shape[1] < 1:
            raise ValueError(f"{context}: 'labels' must have shape ({n_proteins}, C), got {y.shape}")
        if not np.isfinite(y).all() or np.any((y != 0.0) & (y != 1.0)):
            raise ValueError(f"{context}: 'labels' must contain strictly binary {0, 1} values")
        if terms is not None and y.shape[1] != len(terms):
            raise ValueError(f"{context}: labels width {y.shape[1]} != len(terms) ({len(terms)})")
        return y, terms

    if terms is None:
        raise ValueError(f"{context}: sparse label_indptr/label_indices require a GO 'terms' vocabulary")
    l_indptr = np.asarray(archive["label_indptr"], dtype=np.int64)
    l_indices = np.asarray(archive["label_indices"], dtype=np.int64)
    if l_indptr.ndim != 1 or len(l_indptr) != n_proteins + 1:
        raise ValueError(f"{context}: label_indptr length must be {n_proteins + 1}")
    if l_indptr[0] != 0 or np.any(np.diff(l_indptr) < 0) or l_indptr[-1] != len(l_indices):
        raise ValueError(f"{context}: malformed CSR label_indptr / label_indices")
    if len(l_indices) > 0 and (int(l_indices.min()) < 0 or int(l_indices.max()) >= len(terms)):
        raise ValueError(f"{context}: label_indices out of bounds [0, {len(terms)})")
    y = np.zeros((n_proteins, len(terms)), dtype=np.float32)
    for r in range(n_proteins):
        cols = l_indices[l_indptr[r] : l_indptr[r + 1]]
        y[r, cols] = 1.0
    return y, terms


def load_split_npz(
    path: Path,
    *,
    expected_graph_size: int | None = None,
    expected_inter_size: int | None = None,
    expected_terms: tuple[str, ...] | None = None,
    require_labels: bool = False,
    contact_threshold: float = 12.0,
    override_contact_threshold: float | None = None,
) -> SplitDataset:
    """Load and strictly validate a pickle-free DPFunc split NPZ archive."""
    context = str(path.name)
    try:
        with np.load(path, allow_pickle=False) as z:
            if "ids" not in z:
                raise ValueError(f"{context}: missing required 'ids' array")
            ids = _validate_ids(np.asarray(z["ids"]), context)
            n_proteins = len(ids)

            if "node_ptr" not in z or "residue_features" not in z:
                raise ValueError(f"{context}: missing required 'node_ptr' and/or 'residue_features'")
            node_ptr = np.asarray(z["node_ptr"], dtype=np.int64)
            if node_ptr.ndim != 1 or len(node_ptr) != n_proteins + 1:
                raise ValueError(f"{context}: 'node_ptr' must have shape ({n_proteins + 1},)")
            lengths = np.diff(node_ptr)
            if node_ptr[0] != 0 or np.any(lengths < 1):
                raise ValueError(
                    f"{context}: 'node_ptr' must start at 0 and every protein must have >= 1 residue"
                )
            total_nodes = int(node_ptr[-1])

            feats = np.asarray(z["residue_features"], dtype=np.float32)
            if feats.ndim != 2 or feats.shape[0] != total_nodes or feats.shape[1] < 1:
                raise ValueError(
                    f"{context}: 'residue_features' must have shape ({total_nodes}, D), got {feats.shape}"
                )
            if not np.isfinite(feats).all():
                raise ValueError(f"{context}: 'residue_features' contains NaN or Inf")
            if expected_graph_size is not None and feats.shape[1] != expected_graph_size:
                raise ValueError(
                    f"{context}: residue_features dim {feats.shape[1]} != graph_size={expected_graph_size}"
                )

            if override_contact_threshold is not None and "ca_coords" not in z:
                raise ValueError(
                    f"{context}: contact_threshold={override_contact_threshold} requires 'ca_coords' in NPZ; "
                    "archive contains only frozen contact edges"
                )
            if override_contact_threshold is None and "edge_ptr" in z and "edge_src" in z and "edge_dst" in z:
                edge_ptr = np.asarray(z["edge_ptr"], dtype=np.int64)
                edge_src = np.asarray(z["edge_src"], dtype=np.int64)
                edge_dst = np.asarray(z["edge_dst"], dtype=np.int64)
                if edge_ptr.ndim != 1 or len(edge_ptr) != n_proteins + 1:
                    raise ValueError(f"{context}: 'edge_ptr' must have shape ({n_proteins + 1},)")
                if edge_ptr[0] != 0 or np.any(np.diff(edge_ptr) < 0):
                    raise ValueError(f"{context}: 'edge_ptr' must be non-decreasing starting at 0")
                total_edges = int(edge_ptr[-1])
                if edge_src.shape != (total_edges,) or edge_dst.shape != (total_edges,):
                    raise ValueError(f"{context}: 'edge_src'/'edge_dst' must have shape ({total_edges},)")
                # Validate local (0 .. L_i - 1) or global (node_ptr[i] .. node_ptr[i+1] - 1) indexing
                edge_counts = np.diff(edge_ptr)
                if total_edges > 0:
                    prot_for_edge = np.repeat(np.arange(n_proteins, dtype=np.int64), edge_counts)
                    max_local = lengths[prot_for_edge]
                    local_ok = bool(
                        np.all((edge_src >= 0) & (edge_src < max_local))
                        and np.all((edge_dst >= 0) & (edge_dst < max_local))
                    )
                    if not local_ok:
                        starts = node_ptr[:-1][prot_for_edge]
                        ends = node_ptr[1:][prot_for_edge]
                        global_ok = bool(
                            np.all((edge_src >= starts) & (edge_src < ends))
                            and np.all((edge_dst >= starts) & (edge_dst < ends))
                        )
                        if not global_ok:
                            raise ValueError(f"{context}: contact graph edge endpoints out of residue bounds")
                        edge_src = edge_src - starts
                        edge_dst = edge_dst - starts
            elif "ca_coords" in z:
                coords = np.asarray(z["ca_coords"], dtype=np.float32)
                if coords.shape != (total_nodes, 3) or not np.isfinite(coords).all():
                    raise ValueError(f"{context}: 'ca_coords' must be finite with shape ({total_nodes}, 3)")
                thresh = (
                    float(override_contact_threshold)
                    if override_contact_threshold is not None
                    else (float(z["contact_threshold"]) if "contact_threshold" in z else contact_threshold)
                )
                e_ptr_list = [0]
                u_all: list[np.ndarray] = []
                v_all: list[np.ndarray] = []
                for i in range(n_proteins):
                    u_i, v_i = build_contact_edges_from_coords(
                        coords[node_ptr[i] : node_ptr[i + 1]],
                        distance_threshold=thresh,
                        include_self_loops=False,
                    )
                    u_all.append(u_i)
                    v_all.append(v_i)
                    e_ptr_list.append(e_ptr_list[-1] + len(u_i))
                edge_ptr = np.asarray(e_ptr_list, dtype=np.int64)
                edge_src = np.concatenate(u_all) if e_ptr_list[-1] > 0 else np.empty(0, dtype=np.int64)
                edge_dst = np.concatenate(v_all) if e_ptr_list[-1] > 0 else np.empty(0, dtype=np.int64)
            else:
                raise ValueError(
                    f"{context}: missing contact graph; provide ('edge_ptr', 'edge_src', 'edge_dst') "
                    "or 'ca_coords'"
                )

            dom_indptr, dom_indices, dom_data, inter_size = _parse_domain_csr(
                z, n_proteins, expected_inter_size, context
            )
            labels, terms = _parse_labels(
                z, n_proteins, expected_terms, context, require_labels=require_labels
            )

            plddt: np.ndarray | None = None
            if "plddt" in z:
                plddt = np.asarray(z["plddt"], dtype=np.float32)
                if plddt.shape != (total_nodes,) or not np.isfinite(plddt).all():
                    raise ValueError(f"{context}: 'plddt' must be finite with shape ({total_nodes},)")
    except ValueError as exc:
        if "allow_pickle" in str(exc) or "Object arrays" in str(exc):
            raise ValueError(f"{context}: pickled objects are forbidden ({exc})") from exc
        raise

    return SplitDataset(
        ids=ids,
        node_ptr=node_ptr,
        residue_features=feats,
        edge_ptr=edge_ptr,
        edge_src=edge_src,
        edge_dst=edge_dst,
        domain_indptr=dom_indptr,
        domain_indices=dom_indices,
        domain_data=dom_data,
        inter_size=inter_size,
        labels=labels,
        terms=terms,
        plddt=plddt,
    )


def save_checkpoint_npz(
    model: DPFuncModel,
    terms: Sequence[str],
    path: str | Path,
    *,
    epoch: int | None = None,
) -> None:
    """Save ``DPFuncModel`` parameters and metadata to an ``allow_pickle=False`` NPZ archive."""
    arrays: dict[str, np.ndarray] = {
        "terms": np.asarray(tuple(terms), dtype="U32"),
        "arch_ints": np.asarray(
            [
                model.inter_size,
                model.inter_hid,
                model.graph_size,
                model.graph_hid,
                model.label_num,
                model.head,
            ],
            dtype=np.int64,
        ),
        "arch_floats": np.asarray(
            [model.dropout_rate, model.attention_scale],
            dtype=np.float64,
        ),
    }
    if epoch is not None:
        arrays["epoch"] = np.asarray(int(epoch), dtype=np.int64)
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            arrays[f"state.{name}"] = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            arrays[f"state.{name}"] = tensor.detach().cpu().numpy()
    np.savez(Path(path), **arrays)


@torch.no_grad()
def load_checkpoint_into_model(
    model: DPFuncModel,
    path: str | Path,
    *,
    expected_terms: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load DPFunc weights from pickle-free ``.npz``, ``.safetensors``, or ``weights_only=True`` ``.pt``.

    Supports upstream ``CSUBioGroup/DPFunc`` checkpoint files (which store ``{'epoch': e,
    'model_state_dict': model.state_dict(), ...}`` or a bare ``state_dict``) when deserializable
    via ``torch.load(..., weights_only=True)``. Arbitrary Python pickle execution is never enabled.
    """
    ckpt_path = Path(path)
    suffix = ckpt_path.suffix.lower()
    expected = model.state_dict()
    loaded_state: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {"path": ckpt_path.name}

    if suffix == ".npz":
        with np.load(ckpt_path, allow_pickle=False) as data:
            if "terms" in data and expected_terms is not None:
                saved_terms = tuple(str(x) for x in data["terms"].tolist())
                if saved_terms != tuple(expected_terms):
                    raise ValueError(f"{ckpt_path.name}: saved GO terms do not match vocabulary")
            if "epoch" in data:
                meta["epoch"] = int(np.asarray(data["epoch"]).reshape(-1)[0])
            for key in expected:
                npz_key = f"state.{key}" if f"state.{key}" in data else key
                if npz_key not in data:
                    raise ValueError(f"{ckpt_path.name}: missing parameter {key!r}")
                arr = np.asarray(data[npz_key])
                if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                    raise ValueError(f"{ckpt_path.name}: non-finite values in parameter {key!r}")
                loaded_state[key] = torch.as_tensor(arr)
    elif suffix == ".safetensors":
        from safetensors.torch import load_file

        raw_st = load_file(str(ckpt_path))
        for key, tensor in raw_st.items():
            clean_k = key.removeprefix("state.")
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"{ckpt_path.name}: non-finite values in parameter {clean_k!r}")
            loaded_state[clean_k] = tensor
    elif suffix in (".pt", ".pth"):
        raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(raw_obj, Mapping):
            raise ValueError(f"{ckpt_path.name}: expected state_dict mapping, got {type(raw_obj)}")
        if "model_state_dict" in raw_obj and isinstance(raw_obj["model_state_dict"], Mapping):
            if "epoch" in raw_obj:
                meta["epoch"] = int(raw_obj["epoch"])
            state_map = raw_obj["model_state_dict"]
        else:
            state_map = raw_obj
        for key, val in state_map.items():
            clean_k = str(key).removeprefix("module.")
            tensor = torch.as_tensor(val)
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"{ckpt_path.name}: non-finite values in parameter {clean_k!r}")
            loaded_state[clean_k] = tensor
    else:
        raise ValueError(f"Unsupported DPFunc checkpoint extension {suffix!r} for {ckpt_path}")

    missing = set(expected) - set(loaded_state)
    unexpected = set(loaded_state) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"{ckpt_path.name}: state_dict key mismatch (missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)})"
        )
    for key, target in expected.items():
        src = loaded_state[key]
        if tuple(src.shape) != tuple(target.shape):
            raise ValueError(
                f"{ckpt_path.name}: shape mismatch for {key!r}: expected {tuple(target.shape)}, "
                f"got {tuple(src.shape)}"
            )
        target.copy_(src.to(dtype=target.dtype, device=target.device))
    model.eval()
    return meta


# ---------------------------------------------------------------------------
# Batched inference & training
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_dataset(
    model: DPFuncModel,
    dataset: SplitDataset,
    *,
    batch_size: int = 64,
    add_self_loops: bool = False,
    device: str = "cpu",
    return_attention: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run deterministic mini-batch sigmoid inference on a ``SplitDataset``."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    n = dataset.num_proteins
    probs = np.empty((n, model.label_num), dtype=np.float32)
    att_chunks: list[np.ndarray] = []

    for start in range(0, n, batch_size):
        rows = np.arange(start, min(n, start + batch_size), dtype=np.int64)
        inter_tuple, b_graph, _ = dataset.slice_batch(rows, add_self_loops=add_self_loops, device=dev)
        if return_attention:
            logits, alphas = model.forward_with_attention(inter_tuple, b_graph)
            att_chunks.append(alphas.cpu().numpy().astype(np.float32, copy=False))
        else:
            logits = model(inter_tuple, b_graph)
        probs[start : start + len(rows)] = torch.sigmoid(logits).cpu().numpy()

    if not np.isfinite(probs).all():
        raise ValueError("Non-finite prediction scores produced by DPFuncModel")
    if return_attention:
        all_att = np.vstack(att_chunks) if att_chunks else np.zeros((0, model.head), dtype=np.float32)
        return probs, all_att
    return probs


def fit_dpfunc(
    model: DPFuncModel,
    train_data: SplitDataset,
    *,
    valid_data: SplitDataset | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.01,
    focal_gamma: float = 2.0,
    ensemble_last_k: int = 3,
    checkpoint_selection: str = "last_k",
    add_self_loops: bool = False,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[list[tuple[int, dict[str, torch.Tensor]]], dict[str, Any]]:
    """Train ``DPFuncModel`` with configurable optimizer + FocalLoss and retain ``K`` epoch checkpoints."""
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    if train_data.labels is None:
        raise ValueError("train_data must carry binary GO labels")
    if epochs < 1 or batch_size < 1 or ensemble_last_k < 1:
        raise ValueError("epochs, batch_size, and ensemble_last_k must be >= 1")
    if checkpoint_selection not in DPFUNC_SELECTIONS:
        raise ValueError(f"Unsupported checkpoint_selection {checkpoint_selection!r}")

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    dev = torch.device(device)
    model = model.to(dev)

    opt_key = optimizer_name.lower()
    if opt_key == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
    elif opt_key == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
        )
    elif opt_key == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=float(learning_rate), momentum=0.9, weight_decay=float(weight_decay)
        )
    else:
        raise ValueError(f"Unsupported DPFunc optimizer {optimizer_name!r}; expected one of {DPFUNC_OPTIMIZERS}")
    loss_fn = FocalLoss(gamma=float(focal_gamma))

    n_train = train_data.num_proteins
    keep_k = min(int(ensemble_last_k), int(epochs))
    retained: deque[tuple[int, dict[str, torch.Tensor]]] = deque(maxlen=keep_k)
    best_candidates: list[tuple[float, int, dict[str, torch.Tensor]]] = []
    history: list[dict[str, float | int]] = []

    for epoch in range(int(epochs)):
        model.train()
        order = rng.permutation(n_train)
        train_loss_sum = 0.0
        seen = 0
        for start in range(0, n_train, int(batch_size)):
            batch_rows = order[start : start + int(batch_size)]
            if len(batch_rows) == 1 and n_train > 1:
                # BatchNorm1d requires >1 sample in train mode; fall back to running stats on singleton tail.
                model.eval()
            else:
                model.train()
            inter_tuple, b_graph, b_labels = train_data.slice_batch(
                batch_rows, add_self_loops=add_self_loops, device=dev
            )
            assert b_labels is not None
            optimizer.zero_grad(set_to_none=True)
            logits = model(inter_tuple, b_graph)
            loss = loss_fn(logits, b_labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_rows)
            seen += len(batch_rows)

        epoch_record: dict[str, float | int] = {
            "epoch": int(epoch),
            "train_loss": float(train_loss_sum / max(seen, 1)),
        }

        if valid_data is not None and valid_data.labels is not None:
            model.eval()
            val_loss_sum = 0.0
            val_seen = 0
            with torch.no_grad():
                for start in range(0, valid_data.num_proteins, int(batch_size)):
                    v_rows = np.arange(
                        start, min(valid_data.num_proteins, start + int(batch_size)), dtype=np.int64
                    )
                    v_inter, v_graph, v_labels = valid_data.slice_batch(
                        v_rows, add_self_loops=add_self_loops, device=dev
                    )
                    assert v_labels is not None
                    v_logits = model(v_inter, v_graph)
                    v_loss = loss_fn(v_logits, v_labels)
                    val_loss_sum += float(v_loss.item()) * len(v_rows)
                    val_seen += len(v_rows)
            epoch_record["valid_loss"] = float(val_loss_sum / max(val_seen, 1))

        history.append(epoch_record)
        if checkpoint_selection == "best_val":
            monitored = float(epoch_record.get("valid_loss", epoch_record["train_loss"]))
            snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_candidates.append((monitored, int(epoch), snap))
            best_candidates.sort(key=lambda item: (item[0], -item[1]))
            del best_candidates[keep_k:]
        elif epoch >= int(epochs) - keep_k:
            snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            retained.append((int(epoch), snap))

    if checkpoint_selection == "best_val":
        checkpoints = [(ep, st) for _, ep, st in sorted(best_candidates, key=lambda item: item[1])]
    else:
        checkpoints = list(retained)
    model.load_state_dict(checkpoints[-1][1])
    model.eval()
    stats: dict[str, Any] = {
        "epochs_ran": int(epochs),
        "retained_epochs": [ep for ep, _ in checkpoints],
        "initial_train_loss": float(history[0]["train_loss"]),
        "final_train_loss": float(history[-1]["train_loss"]),
        "train_proteins": int(n_train),
        "valid_proteins": int(valid_data.num_proteins) if valid_data is not None else 0,
        "device": str(dev),
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    if valid_data is not None and "valid_loss" in history[-1]:
        stats["final_valid_loss"] = float(history[-1]["valid_loss"])
    return checkpoints, stats


# ---------------------------------------------------------------------------
# File discovery & top-level ReferenceRecipe entry point
# ---------------------------------------------------------------------------


def _find_input(root: Path, aspect: str, candidates: Sequence[str]) -> Path | None:
    for base in (root / aspect, root):
        for name in candidates:
            p = base / name
            if p.is_file():
                return p
    return None


def _load_terms_and_hierarchy(
    root: Path,
    aspect: str,
    cfg: Mapping[str, Any],
    fallback_terms: tuple[str, ...] | None = None,
) -> tuple[TermHierarchy, Path | None]:
    terms: tuple[str, ...] | None = None
    parent_edges: np.ndarray | None = None

    terms_npz = _find_input(root, aspect, (f"{aspect}_terms.npz", "terms.npz"))
    if terms_npz is not None:
        with np.load(terms_npz, allow_pickle=False) as z:
            if "terms" in z:
                terms = tuple(str(t).strip() for t in z["terms"].tolist())
            if "parent_edges" in z:
                parent_edges = np.asarray(z["parent_edges"], dtype=np.int64)
            elif "is_a_edges" in z:
                parent_edges = np.asarray(z["is_a_edges"], dtype=np.int64)

    if terms is None:
        terms_txt = _find_input(root, aspect, (f"{aspect}_terms.txt", "terms.txt"))
        if terms_txt is not None:
            lines = [ln.strip() for ln in terms_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                raise ValueError(f"Empty GO terms file {terms_txt}")
            terms = tuple(lines)

    if terms is None:
        # Check NPZ checkpoint metadata if present
        ckpt_npz = _find_input(
            root,
            aspect,
            (
                f"{aspect}_weights.npz",
                "weights.npz",
                f"DPFunc_{aspect}_0of3model.npz",
                f"{aspect}_0of3model.npz",
            ),
        )
        if ckpt_npz is not None:
            with np.load(ckpt_npz, allow_pickle=False) as z:
                if "terms" in z:
                    terms = tuple(str(t).strip() for t in z["terms"].tolist())

    if terms is None:
        terms = fallback_terms

    if terms is None:
        raise FileNotFoundError(
            f"Missing GO term vocabulary for DPFunc/{aspect}; provide {aspect}_terms.npz, "
            f"{aspect}_terms.txt, or 'terms' inside the split/checkpoint NPZ"
        )

    obo_path = _find_input(root, aspect, ("go.obo", "go-basic.obo", "ontology.obo"))
    hierarchy = build_term_hierarchy(
        terms,
        parent_edges=parent_edges,
        obo_path=obo_path,
        relations=cfg["hierarchy_relations"],
    )
    return hierarchy, obo_path


def _discover_checkpoints(root: Path, aspect: str) -> list[Path]:
    """Discover 1..K saved DPFunc checkpoints (upstream ``*_{ont}_{i}of{K}model.*`` or single weight file)."""
    member_re = re.compile(
        rf"^(?:.+_)?{re.escape(aspect)}_(\d+)of(\d+)model\.(?:npz|safetensors|pt|pth)$"
        rf"|^(?:{re.escape(aspect)}_)?member_(\d+)\.(?:npz|safetensors|pt|pth)$"
    )
    for base in (root / aspect, root / "save_models", root):
        if not base.is_dir():
            continue
        indexed: list[tuple[int, Path]] = []
        for entry in sorted(base.iterdir()):
            if not entry.is_file():
                continue
            m = member_re.match(entry.name)
            if m is not None:
                idx = int(m.group(1) if m.group(1) is not None else m.group(3))
                indexed.append((idx, entry))
        if indexed:
            indexed.sort(key=lambda item: (item[0], item[1].name))
            return [p for _, p in indexed]

        for stem in (f"{aspect}_weights", f"DPFunc_{aspect}", "weights", "model"):
            for ext in (".npz", ".safetensors", ".pt", ".pth"):
                candidate = base / f"{stem}{ext}"
                if candidate.is_file():
                    return [candidate]
    return []


def _hardware_info(device: str) -> dict[str, Any]:
    return {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
    }


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute DPFunc training and/or inference on ``root`` and write ``predictions.npz`` to ``out``.

    Parameters
    ----------
    root:
        Input directory containing pickle-free feature NPZ files (and checkpoints or training split).
    out:
        Existing output directory for ``aspect`` (e.g. ``<run_out>/<aspect>``).
    aspect:
        GO sub-ontology: ``"mf"``, ``"bp"``, or ``"cc"``.
    config:
        Parameter overrides validated against ``DEFAULT_PARAMS``.
    """
    t0 = time.perf_counter()
    root_path = Path(root)
    out_path = Path(out)
    asp = str(aspect).strip().lower()
    if asp not in ASPECT_NAMESPACES:
        raise ValueError(f"DPFunc aspect must be one of ('mf', 'bp', 'cc'), got {aspect!r}")
    if not root_path.is_dir():
        raise FileNotFoundError(f"Input root directory {root_path} does not exist")
    if not out_path.is_dir():
        raise FileNotFoundError(f"Output directory {out_path} does not exist")

    cfg = resolve_params(config)
    if cfg["evaluate_only"]:
        pred_path = out_path / "predictions.npz"
        if not pred_path.is_file():
            alt = root_path / f"{asp}_predictions.npz"
            if alt.is_file():
                pred_path = alt
            else:
                raise FileNotFoundError(
                    f"evaluate_only=True requires {pred_path} or {alt}"
                )
        with np.load(pred_path, allow_pickle=False) as pz:
            ids_saved = [str(x) for x in pz["ids"].tolist()]
            terms_saved = [str(x) for x in pz["terms"].tolist()]
            scores_saved = np.asarray(pz["scores"], dtype=np.float32)
            truth_saved = np.asarray(pz["truth"], dtype=np.float32) if "truth" in pz else None
        metrics_rep = (
            compute_dpfunc_fmax_aupr(truth_saved, scores_saved) if truth_saved is not None else None
        )
        summary_rep: dict[str, Any] = {
            "method": "dpfunc",
            "protocol": "reference",
            "aspect": asp,
            "mode": "evaluate_only",
            "counts": {"test_proteins": len(ids_saved), "terms": len(terms_saved)},
            "params": cfg,
            "metrics": metrics_rep,
            "training": None,
            "hardware": _hardware_info(str(cfg["device"])),
            "elapsed_seconds": float(time.perf_counter() - t0),
            "limitations": [
                "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without running DPFuncModel."
            ],
        }
        (out_path / "summary.json").write_text(
            json.dumps(summary_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary_rep

    if cfg["train"] and os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")

    graph_size = int(cfg["graph_size"])
    graph_hid = int(cfg["graph_hid"])
    inter_size = int(cfg["inter_size"])
    inter_hid = int(cfg["inter_hid"])
    heads = int(cfg["heads"])
    batch_size = int(cfg["batch_size"])
    add_self_loops = bool(cfg["graph_self_loops"])
    ct_override = cfg["contact_threshold"]
    device = str(cfg["device"])

    test_file = _find_input(
        root_path,
        asp,
        (f"{asp}_test.npz", "test.npz", f"{asp}_inputs.npz", "inputs.npz"),
    )
    if test_file is None:
        raise FileNotFoundError(
            f"Missing DPFunc test/query archive under {root_path}; expected {asp}_test.npz, "
            f"test.npz, {asp}_inputs.npz, or inputs.npz"
        )

    train_data: SplitDataset | None = None
    valid_data: SplitDataset | None = None
    if cfg["train"]:
        train_file = _find_input(root_path, asp, (f"{asp}_train.npz", "train.npz"))
        if train_file is None:
            raise FileNotFoundError(f"train=True requires {asp}_train.npz or train.npz under {root_path}")
        train_data = load_split_npz(
            train_file,
            expected_graph_size=graph_size,
            expected_inter_size=inter_size,
            require_labels=True,
            override_contact_threshold=ct_override,
        )
        hierarchy, obo_path = _load_terms_and_hierarchy(root_path, asp, cfg, fallback_terms=train_data.terms)
        if train_data.labels is not None and train_data.labels.shape[1] != len(hierarchy.terms):
            raise ValueError(
                f"train labels width {train_data.labels.shape[1]} != {len(hierarchy.terms)} GO terms"
            )

        valid_file = _find_input(root_path, asp, (f"{asp}_valid.npz", "valid.npz"))
        if valid_file is not None:
            valid_data = load_split_npz(
                valid_file,
                expected_graph_size=graph_size,
                expected_inter_size=inter_size,
                expected_terms=hierarchy.terms,
                require_labels=True,
                override_contact_threshold=ct_override,
            )
            if set(train_data.ids) & set(valid_data.ids):
                raise ValueError("Data leakage: train and valid protein IDs overlap")
    else:
        probe_test = load_split_npz(
            test_file,
            expected_graph_size=graph_size,
            expected_inter_size=inter_size,
            require_labels=False,
            override_contact_threshold=ct_override,
        )
        hierarchy, obo_path = _load_terms_and_hierarchy(root_path, asp, cfg, fallback_terms=probe_test.terms)

    test_data = load_split_npz(
        test_file,
        expected_graph_size=graph_size,
        expected_inter_size=inter_size,
        expected_terms=hierarchy.terms,
        require_labels=False,
        override_contact_threshold=ct_override,
    )
    if test_data.labels is not None and test_data.labels.shape[1] != len(hierarchy.terms):
        raise ValueError(f"test labels width {test_data.labels.shape[1]} != {len(hierarchy.terms)} GO terms")
    if train_data is not None and (set(train_data.ids) & set(test_data.ids)):
        raise ValueError("Data leakage: train and test protein IDs overlap")
    if valid_data is not None and (set(valid_data.ids) & set(test_data.ids)):
        raise ValueError("Data leakage: valid and test protein IDs overlap")

    torch.manual_seed(int(cfg["seed"]))
    model = DPFuncModel(
        inter_size=inter_size,
        inter_hid=inter_hid,
        graph_size=graph_size,
        graph_hid=graph_hid,
        label_num=len(hierarchy.terms),
        head=heads,
        dropout=float(cfg["dropout"]),
        attention_scale=cfg["attention_scale"],
    )

    training_report: dict[str, Any] | None = None
    checkpoint_sources: list[str] = []
    member_scores: list[np.ndarray] = []

    if cfg["train"]:
        assert train_data is not None
        mode = "train_and_predict"
        checkpoints, training_report = fit_dpfunc(
            model,
            train_data,
            valid_data=valid_data,
            epochs=int(cfg["epochs"]),
            batch_size=batch_size,
            learning_rate=float(cfg["learning_rate"]),
            optimizer_name=str(cfg["optimizer"]),
            weight_decay=float(cfg["weight_decay"]),
            focal_gamma=float(cfg["focal_gamma"]),
            ensemble_last_k=int(cfg["ensemble_last_k"]),
            checkpoint_selection=str(cfg["checkpoint_selection"]),
            add_self_loops=add_self_loops,
            seed=int(cfg["seed"]),
            device=device,
        )
        for member_idx, (ep, state_dict) in enumerate(checkpoints):
            model.load_state_dict(state_dict)
            ckpt_name = f"DPFunc_{asp}_{member_idx}of{len(checkpoints)}model.npz"
            save_checkpoint_npz(model, hierarchy.terms, out_path / ckpt_name, epoch=ep)
            checkpoint_sources.append(ckpt_name)
            preds = predict_dataset(
                model,
                test_data,
                batch_size=batch_size,
                add_self_loops=add_self_loops,
                device=device,
            )
            assert isinstance(preds, np.ndarray)
            member_scores.append(preds)
    else:
        mode = "inference"
        ckpt_paths = _discover_checkpoints(root_path, asp)
        if not ckpt_paths:
            raise FileNotFoundError(
                f"No DPFunc checkpoints found under {root_path} for aspect {asp!r} "
                "and config['train'] is False"
            )
        ckpt_paths = ckpt_paths[-int(cfg["ensemble_last_k"]) :]
        for ckpt_p in ckpt_paths:
            load_checkpoint_into_model(model, ckpt_p, expected_terms=hierarchy.terms)
            checkpoint_sources.append(ckpt_p.name)
            preds = predict_dataset(
                model,
                test_data,
                batch_size=batch_size,
                add_self_loops=add_self_loops,
                device=device,
            )
            assert isinstance(preds, np.ndarray)
            member_scores.append(preds)

    raw_scores = np.mean(np.stack(member_scores, axis=0), axis=0).astype(np.float32)
    scores = propagate_hierarchy_max(raw_scores, hierarchy) if cfg["propagate_hierarchy"] else raw_scores

    out_terms = list(hierarchy.terms)
    truth_matrix: np.ndarray | None = None
    if test_data.labels is not None:
        truth_matrix = (
            propagate_hierarchy_max(test_data.labels, hierarchy)
            if cfg["propagate_hierarchy"]
            else test_data.labels.copy()
        )

    if cfg["exclude_aspect_root"] and ASPECT_ROOTS[asp] in out_terms:
        root_idx = out_terms.index(ASPECT_ROOTS[asp])
        keep_cols = [i for i in range(len(out_terms)) if i != root_idx]
        if not keep_cols:
            raise ValueError(f"exclude_aspect_root removed the sole GO term {ASPECT_ROOTS[asp]}")
        out_terms = [out_terms[i] for i in keep_cols]
        scores = scores[:, keep_cols]
        if truth_matrix is not None:
            truth_matrix = truth_matrix[:, keep_cols]

    npz_payload: dict[str, np.ndarray] = {
        "ids": np.asarray(test_data.ids, dtype="U128"),
        "terms": np.asarray(out_terms, dtype="U32"),
        "scores": scores.astype(np.float32, copy=False),
    }
    if truth_matrix is not None:
        npz_payload["truth"] = (truth_matrix > 0.5).astype(np.uint8)
    np.savez(out_path / "predictions.npz", **npz_payload)

    metrics = compute_dpfunc_fmax_aupr(truth_matrix, scores) if truth_matrix is not None else None

    run_limitations = list(LIMITATIONS)
    if cfg["propagate_hierarchy"] and hierarchy.num_edges == 0:
        run_limitations.append(
            "propagate_hierarchy=True was requested, but no go.obo or parent_edges were provided; "
            "scores remain unpropagated over the flat term list."
        )

    elapsed = float(time.perf_counter() - t0)
    summary: dict[str, Any] = {
        "method": "dpfunc",
        "protocol": "reference",
        "aspect": asp,
        "mode": mode,
        "counts": {
            "train_proteins": int(train_data.num_proteins) if train_data is not None else 0,
            "valid_proteins": int(valid_data.num_proteins) if valid_data is not None else 0,
            "test_proteins": int(test_data.num_proteins),
            "test_residues": int(test_data.node_ptr[-1]),
            "test_edges": int(test_data.edge_ptr[-1]),
            "test_domain_annotations": int(len(test_data.domain_indices)),
            "terms": int(len(out_terms)),
            "hierarchy_edges": int(hierarchy.num_edges),
            "ensemble_members": int(len(member_scores)),
        },
        "checkpoints": checkpoint_sources,
        "ontology_source": obo_path.name if obo_path is not None else None,
        "params": cfg,
        "metrics": metrics,
        "training": training_report,
        "hardware": _hardware_info(device),
        "elapsed_seconds": elapsed,
        "limitations": run_limitations,
    }
    return summary
