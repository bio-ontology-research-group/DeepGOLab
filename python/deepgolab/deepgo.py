"""Original DeepGO (Kulmanov, Khan & Hoehndorf, Bioinformatics 2018) implementation.

Distinct from DeepGOPlus (2020):
1. Amino-acid trigram tokenization (8,000 sorted 3-mers over 20 canonical residues, 1-based
   indices, 0 = padding) into a learned 128-d embedding table over sequences up to 1,002 residues
   (1,000 trigrams), followed by a single 1D convolution (32 filters, kernel 128) and 1D max
   pooling (pool length 64, stride 32) yielding an 832-d sequence vector.
2. Concatenation with a 256-d cross-species STRING/eggNOG PPI knowledge-graph embedding looked up
   by protein identifier (zero-filled when absent; omitted in the DeepGOSeq ablation).
3. A shared 1,024-unit layer and one sigmoid per class (journal section 2.6), or
   parent-conditioned hidden layers (preprint), with bottom-up max propagation.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import platform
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

AA20 = "ARNDCQEGHILKMFPSTWYV"
AA20_SET = frozenset(AA20)
AMBIGUOUS_AA = frozenset("UOBZJX*")
ASPECT_ROOTS = {
    "mf": "GO:0003674",
    "bp": "GO:0008150",
    "cc": "GO:0005575",
}

ACTIVATIONS: tuple[str, ...] = ("relu", "elu", "tanh", "gelu", "leaky_relu")
WEIGHT_INITS: tuple[str, ...] = ("auto", "xavier_uniform", "kaiming_normal", "pytorch_default")
OPTIMIZERS: tuple[str, ...] = ("rmsprop", "adam", "adamw", "sgd")

DEFAULT_PARAMS: dict[str, Any] = {
    "max_seq_len": 1002,
    "ngram_len": 3,
    "max_ngrams": 1000,
    "pad_mode": "pre",
    "strict_sequences": True,
    "embedding_dim": 128,
    "embedding_dropout": 0.2,
    "conv_filters": 32,
    "conv_kernel": 128,
    "pool_length": 64,
    "pool_stride": 32,
    "conv_activation": "relu",
    "dense_activation": "relu",
    "use_ppi": True,
    "ppi_dim": 256,
    "hierarchical": True,
    "node_dim": 256,
    "architecture": "journal",
    "shared_dim": 1024,
    "weight_init": "auto",
    "threshold": 0.3,
    "round_scores": True,
    "propagate_train_labels": True,
    "propagate_eval_labels": True,
    "optimizer": "rmsprop",
    "rmsprop_alpha": 0.9,
    "weight_decay": 0.0,
    "patience": 0,
    "batch_size": 128,
    "learning_rate": 0.001,
    "epochs": 20,
    "val_fraction": 0.2,
    "seed": 0,
    "train": False,
    "evaluate_only": False,
    "device": "cpu",
}

_EVAL_ONLY_EDITABLE_KEYS: frozenset[str] = frozenset(
    {"evaluate_only", "threshold", "round_scores", "propagate_eval_labels", "device"}
)


def _apply_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "relu":
        return F.relu(x)
    if name == "elu":
        return F.elu(x)
    if name == "tanh":
        return torch.tanh(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "leaky_relu":
        return F.leaky_relu(x, negative_slope=0.01)
    raise ValueError(f"Unsupported activation {name!r}; expected one of {ACTIVATIONS}")


def validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strictly validate DeepGO configuration keys, types, domains, and no-op combinations."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = set(raw) - DEFAULT_PARAMS.keys()
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {sorted(unknown)}")
    cfg = dict(DEFAULT_PARAMS)
    cfg.update(raw)

    for bool_key in (
        "strict_sequences",
        "use_ppi",
        "hierarchical",
        "round_scores",
        "propagate_train_labels",
        "propagate_eval_labels",
        "train",
        "evaluate_only",
    ):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean")

    for pos_int_key in (
        "max_seq_len",
        "ngram_len",
        "max_ngrams",
        "embedding_dim",
        "conv_filters",
        "conv_kernel",
        "pool_length",
        "pool_stride",
        "ppi_dim",
        "node_dim",
        "shared_dim",
        "batch_size",
        "epochs",
    ):
        val = cfg[pos_int_key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{pos_int_key} must be a positive integer, got {val!r}")

    for nonneg_int_key in ("patience",):
        val = cfg[nonneg_int_key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{nonneg_int_key} must be a non-negative integer, got {val!r}")

    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int):
        raise ValueError(f"seed must be an integer, got {cfg['seed']!r}")

    for float_key in (
        "embedding_dropout",
        "threshold",
        "rmsprop_alpha",
        "weight_decay",
        "learning_rate",
        "val_fraction",
    ):
        val = cfg[float_key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(float(val)):
            raise ValueError(f"{float_key} must be a finite number, got {val!r}")
        cfg[float_key] = float(val)

    if not (0.0 <= cfg["embedding_dropout"] < 1.0):
        raise ValueError("embedding_dropout must lie in [0, 1)")
    if not (0.0 <= cfg["threshold"] <= 1.0):
        raise ValueError("threshold must lie in [0, 1]")
    if cfg["learning_rate"] <= 0.0:
        raise ValueError("learning_rate must be > 0")
    if not (0.0 < cfg["rmsprop_alpha"] < 1.0):
        raise ValueError("rmsprop_alpha must lie in (0, 1)")
    if cfg["weight_decay"] < 0.0:
        raise ValueError("weight_decay must be >= 0")
    if not (0.0 <= cfg["val_fraction"] < 1.0):
        raise ValueError("val_fraction must lie in [0, 1)")

    if cfg["pad_mode"] not in ("pre", "post"):
        raise ValueError(f"pad_mode must be 'pre' or 'post', got {cfg['pad_mode']!r}")
    if cfg["architecture"] not in ("journal", "preprint"):
        raise ValueError(f"architecture must be 'journal' or 'preprint', got {cfg['architecture']!r}")
    for act_key in ("conv_activation", "dense_activation"):
        if cfg[act_key] not in ACTIVATIONS:
            raise ValueError(f"{act_key} must be one of {ACTIVATIONS}, got {cfg[act_key]!r}")
    if cfg["weight_init"] not in WEIGHT_INITS:
        raise ValueError(f"weight_init must be one of {WEIGHT_INITS}, got {cfg['weight_init']!r}")
    if cfg["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {cfg['optimizer']!r}")
    if not isinstance(cfg["device"], str) or not cfg["device"].strip():
        raise ValueError("device must be a non-empty string")

    if cfg["max_seq_len"] < cfg["ngram_len"]:
        raise ValueError("max_seq_len must be >= ngram_len")
    if cfg["max_ngrams"] < cfg["conv_kernel"]:
        raise ValueError(f"max_ngrams ({cfg['max_ngrams']}) must be >= conv_kernel ({cfg['conv_kernel']})")
    conv_len = cfg["max_ngrams"] - cfg["conv_kernel"] + 1
    if conv_len < cfg["pool_length"]:
        raise ValueError(f"Convolved length ({conv_len}) must be >= pool_length ({cfg['pool_length']})")

    if cfg["train"] and cfg["evaluate_only"]:
        raise ValueError("Cannot set both train=True and evaluate_only=True")
    if not cfg["use_ppi"] and "ppi_dim" in raw and cfg["ppi_dim"] != DEFAULT_PARAMS["ppi_dim"]:
        raise ValueError("ppi_dim has no effect when use_ppi=False")
    if (
        cfg["architecture"] == "journal"
        and "architecture" in raw
        and cfg["shared_dim"] == DEFAULT_PARAMS["shared_dim"]
        and "node_dim" in raw
        and cfg["node_dim"] != DEFAULT_PARAMS["node_dim"]
    ):
        raise ValueError(
            "node_dim has no effect when architecture='journal' (edit shared_dim or set architecture='preprint')"
        )
    if (
        cfg["architecture"] == "preprint"
        and cfg["node_dim"] == DEFAULT_PARAMS["node_dim"]
        and "shared_dim" in raw
        and cfg["shared_dim"] != DEFAULT_PARAMS["shared_dim"]
    ):
        raise ValueError(
            "shared_dim has no effect when architecture='preprint' (edit node_dim or set architecture='journal')"
        )
    if (
        cfg["optimizer"] != "rmsprop"
        and "rmsprop_alpha" in raw
        and cfg["rmsprop_alpha"] != DEFAULT_PARAMS["rmsprop_alpha"]
    ):
        raise ValueError("rmsprop_alpha only applies when optimizer='rmsprop'")
    if cfg["evaluate_only"]:
        ignored = sorted(
            k for k in raw if k not in _EVAL_ONLY_EDITABLE_KEYS and cfg[k] != DEFAULT_PARAMS[k]
        )
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}; "
                "set evaluate_only=False for live inference or train=True to fit a new model"
            )
    return cfg


def validate_table3_replay_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Ensure Table 3 ``score --released`` archival replay is not invoked with overridden params."""
    cfg = validate_params(config)
    changed = sorted(k for k, v in cfg.items() if v != DEFAULT_PARAMS[k])
    if changed:
        raise ValueError(
            f"DeepGO Table 3 'score --released' replays frozen archival predictions from eval_data.tar.gz "
            f"and cannot apply modified parameters {changed}; use action 'run' for live inference or training"
        )
    return cfg


def build_trigram_vocab(ngram_len: int = 3, alphabet: str = AA20) -> dict[str, int]:
    """Return 1-based lexicographically sorted n-gram vocabulary (0 is reserved for padding)."""
    if ngram_len < 1:
        raise ValueError("ngram_len must be >= 1")
    letters = sorted(set(alphabet))
    if len(letters) != len(alphabet):
        raise ValueError("alphabet contains duplicate residue codes")
    return {"".join(chars): idx + 1 for idx, chars in enumerate(itertools.product(letters, repeat=ngram_len))}


def vocab_from_list(ngrams: Sequence[str]) -> dict[str, int]:
    """Build 1-based n-gram lookup dictionary from an explicit ordered list of n-grams."""
    items = [str(g) for g in ngrams]
    if not items:
        raise ValueError("ngrams vocabulary cannot be empty")
    lengths = {len(g) for g in items}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("all ngrams must be non-empty and share the same length")
    if len(set(items)) != len(items):
        raise ValueError("duplicate entries in ngrams vocabulary")
    return {gram: idx + 1 for idx, gram in enumerate(items)}


def validate_sequence(
    seq: str,
    *,
    max_seq_len: int = 1002,
    strict: bool = True,
    alphabet_set: frozenset[str] = AA20_SET,
) -> tuple[bool, str | None]:
    """Check DeepGO sequence admissibility rules (canonical residues and length <= 1002)."""
    cleaned = seq.strip().upper()
    if not cleaned:
        return False, "empty"
    if any(ch in AMBIGUOUS_AA or ch not in alphabet_set for ch in cleaned):
        return False, "ambiguous"
    if strict and len(cleaned) > max_seq_len:
        return False, "overlength"
    return True, None


def filter_sequences(
    ids: Sequence[str],
    sequences: Sequence[str],
    *,
    max_seq_len: int = 1002,
    strict: bool = True,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Filter protein sequences, returning valid ``(ids, sequences)`` and skip counts by reason."""
    if len(ids) != len(sequences):
        raise ValueError("ids and sequences must have the same length")
    kept_ids: list[str] = []
    kept_seqs: list[str] = []
    counts = {"empty": 0, "ambiguous": 0, "overlength": 0}
    for pid, seq in zip(ids, sequences, strict=True):
        ok, reason = validate_sequence(seq, max_seq_len=max_seq_len, strict=strict)
        if ok:
            cleaned = seq.strip().upper()
            kept_ids.append(str(pid))
            kept_seqs.append(cleaned[:max_seq_len] if not strict else cleaned)
        else:
            assert reason is not None
            counts[reason] += 1
    return kept_ids, kept_seqs, counts


def encode_trigrams(
    sequences: Sequence[str],
    vocab: Mapping[str, int] | None = None,
    *,
    ngram_len: int = 3,
    max_seq_len: int = 1002,
    max_ngrams: int | None = None,
    pad_mode: str = "post",
    strict: bool = True,
) -> np.ndarray:
    """Encode amino-acid sequences as padded 1-based n-gram index vectors of shape ``(N, L)``.

    ``pad_mode="post"`` right-pads with zeros (matching ``predict_all.py`` and Section 2.3).
    ``pad_mode="pre"`` left-pads with zeros (matching ``keras.preprocessing.sequence.pad_sequences``
    in ``nn_hierarchical_network.py``).
    """
    if pad_mode not in ("post", "pre"):
        raise ValueError(f"Unsupported pad_mode {pad_mode!r}; expected 'post' or 'pre'")
    if max_seq_len < ngram_len:
        raise ValueError("max_seq_len must be >= ngram_len")
    target_len = max_ngrams if max_ngrams is not None else (max_seq_len - ngram_len + 1)
    if target_len < 1:
        raise ValueError("max_ngrams must be >= 1")
    table = build_trigram_vocab(ngram_len=ngram_len) if vocab is None else vocab
    out = np.zeros((len(sequences), target_len), dtype=np.int64)
    for row, raw_seq in enumerate(sequences):
        ok, reason = validate_sequence(raw_seq, max_seq_len=max_seq_len, strict=strict)
        if not ok:
            raise ValueError(f"Invalid sequence at index {row}: {reason}")
        seq = raw_seq.strip().upper()[:max_seq_len]
        n_tokens = min(target_len, max(0, len(seq) - ngram_len + 1))
        if n_tokens == 0:
            continue
        tokens = [table.get(seq[j : j + ngram_len], 0) for j in range(n_tokens)]
        if pad_mode == "post":
            out[row, :n_tokens] = tokens
        else:
            out[row, target_len - n_tokens :] = tokens
    return out


def align_ppi_embeddings(
    protein_ids: Sequence[str],
    ppi_ids: Sequence[str] | None = None,
    ppi_vectors: np.ndarray | None = None,
    *,
    mapping: Mapping[str, str] | None = None,
    ppi_dim: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Look up PPI network embeddings by protein id, zero-filling unmapped proteins."""
    n = len(protein_ids)
    aligned = np.zeros((n, ppi_dim), dtype=np.float32)
    mapped = np.zeros(n, dtype=bool)
    if ppi_ids is None or ppi_vectors is None:
        return aligned, mapped
    vectors = np.asarray(ppi_vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(ppi_ids) or vectors.shape[1] != ppi_dim:
        raise ValueError(f"Expected ppi_vectors of shape ({len(ppi_ids)}, {ppi_dim}), got {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite values in PPI embedding matrix")
    index = {str(pid): idx for idx, pid in enumerate(ppi_ids)}
    for row, qid in enumerate(protein_ids):
        key = str(qid)
        target = mapping.get(key, key) if mapping is not None else key
        hit = index.get(target)
        if hit is not None:
            aligned[row] = vectors[hit]
            mapped[row] = True
    return aligned, mapped


@dataclass(frozen=True)
class HierarchySpec:
    """Directed acyclic GO ``is_a`` hierarchy over an ordered term list."""

    terms: tuple[str, ...]
    parents: tuple[tuple[int, ...], ...]
    children: tuple[tuple[int, ...], ...]
    topo_order: tuple[int, ...]
    rev_topo_order: tuple[int, ...]
    ancestors: tuple[tuple[int, ...], ...]

    @property
    def num_edges(self) -> int:
        return sum(len(p) for p in self.parents)

    def edges_array(self) -> np.ndarray:
        rows = [[child, parent] for child, ps in enumerate(self.parents) for parent in ps]
        return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def build_hierarchy(
    terms: Sequence[str],
    *,
    is_a_edges: np.ndarray | Sequence[tuple[int, int]] | None = None,
    parents_map: Mapping[str, Sequence[str]] | None = None,
    ontology: Any | None = None,
) -> HierarchySpec:
    """Construct validated topological GO ``is_a`` DAG over ``terms``.

    Edges point ``child is_a parent``. Parent lists are ordered deterministically by index in
    ``terms``. Cycles or self-loops raise ``ValueError``.
    """
    term_tuple = tuple(str(t) for t in terms)
    if not term_tuple:
        raise ValueError("terms cannot be empty")
    if len(set(term_tuple)) != len(term_tuple):
        raise ValueError("duplicate GO terms in vocabulary")
    term_to_idx = {t: i for i, t in enumerate(term_tuple)}
    m = len(term_tuple)
    parent_sets: list[set[int]] = [set() for _ in range(m)]

    if is_a_edges is not None:
        arr = np.asarray(is_a_edges, dtype=np.int64)
        if arr.size > 0:
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("is_a_edges must have shape (E, 2) of [child_idx, parent_idx]")
            for child_idx, parent_idx in arr.tolist():
                if not (0 <= child_idx < m and 0 <= parent_idx < m):
                    raise ValueError(f"Edge index out of range: ({child_idx}, {parent_idx})")
                if child_idx == parent_idx:
                    raise ValueError(f"Self-loop on term {term_tuple[child_idx]}")
                parent_sets[child_idx].add(parent_idx)

    if parents_map is not None:
        for child_term, p_terms in parents_map.items():
            if child_term not in term_to_idx:
                continue
            c_idx = term_to_idx[child_term]
            for p_term in p_terms:
                if p_term in term_to_idx:
                    p_idx = term_to_idx[p_term]
                    if c_idx == p_idx:
                        raise ValueError(f"Self-loop on term {child_term}")
                    parent_sets[c_idx].add(p_idx)

    if ontology is not None:
        for c_idx, term in enumerate(term_tuple):
            if ontology.has(term) and not ontology.is_obsolete(term):
                for rel, p_term in ontology.parents(term):
                    if rel == "is_a" and p_term in term_to_idx:
                        p_idx = term_to_idx[p_term]
                        if p_idx != c_idx:
                            parent_sets[c_idx].add(p_idx)

    parents = tuple(tuple(sorted(ps)) for ps in parent_sets)
    child_sets: list[list[int]] = [[] for _ in range(m)]
    in_degree = [len(ps) for ps in parents]
    for c_idx, ps in enumerate(parents):
        for p_idx in ps:
            child_sets[p_idx].append(c_idx)
    children = tuple(tuple(sorted(cs)) for cs in child_sets)

    ready = sorted(i for i, deg in enumerate(in_degree) if deg == 0)
    queue: deque[int] = deque(ready)
    topo: list[int] = []
    while queue:
        node = queue.popleft()
        topo.append(node)
        newly_ready: list[int] = []
        for ch in children[node]:
            in_degree[ch] -= 1
            if in_degree[ch] == 0:
                newly_ready.append(ch)
        for ch in sorted(newly_ready):
            queue.append(ch)

    if len(topo) != m:
        raise ValueError("Cycle detected in GO is_a hierarchy")

    anc_sets: list[set[int]] = [set() for _ in range(m)]
    for node in topo:
        for p in parents[node]:
            anc_sets[node].add(p)
            anc_sets[node].update(anc_sets[p])
    ancestors = tuple(tuple(sorted(a)) for a in anc_sets)

    return HierarchySpec(
        terms=term_tuple,
        parents=parents,
        children=children,
        topo_order=tuple(topo),
        rev_topo_order=tuple(reversed(topo)),
        ancestors=ancestors,
    )


def propagate_labels(labels: np.ndarray, hierarchy: HierarchySpec) -> np.ndarray:
    """Propagate binary or probabilistic annotations upward along ``is_a`` ancestors via max."""
    arr = np.asarray(labels, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[1] != len(hierarchy.terms):
        raise ValueError(f"Expected labels of shape (N, {len(hierarchy.terms)}), got {arr.shape}")
    for node in hierarchy.rev_topo_order:
        for p in hierarchy.parents[node]:
            arr[:, p] = np.maximum(arr[:, p], arr[:, node])
    return arr


class DeepGONetwork(nn.Module):
    """Original DeepGO (2018) trigram-CNN + PPI fusion + GO ``is_a`` DAG neural classifier."""

    def __init__(
        self,
        hierarchy: HierarchySpec,
        *,
        vocab_size: int = 8000,
        max_ngrams: int = 1000,
        embedding_dim: int = 128,
        embedding_dropout: float = 0.2,
        conv_filters: int = 32,
        conv_kernel: int = 128,
        pool_length: int = 64,
        pool_stride: int = 32,
        conv_activation: str = "relu",
        dense_activation: str = "relu",
        use_ppi: bool = True,
        ppi_dim: int = 256,
        hierarchical: bool = True,
        node_dim: int = 256,
        architecture: str = "journal",
        shared_dim: int = 1024,
        weight_init: str = "auto",
    ):
        super().__init__()
        if max_ngrams < conv_kernel:
            raise ValueError(f"max_ngrams ({max_ngrams}) must be >= conv_kernel ({conv_kernel})")
        conv_len = max_ngrams - conv_kernel + 1
        if conv_len < pool_length:
            raise ValueError(f"Convolved length ({conv_len}) must be >= pool_length ({pool_length})")
        if conv_activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported conv_activation {conv_activation!r}")
        if dense_activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported dense_activation {dense_activation!r}")
        if weight_init not in WEIGHT_INITS:
            raise ValueError(f"Unsupported weight_init {weight_init!r}")
        pool_steps = (conv_len - pool_length) // pool_stride + 1

        self.hierarchy = hierarchy
        self.vocab_size = int(vocab_size)
        self.max_ngrams = int(max_ngrams)
        self.embedding_dim = int(embedding_dim)
        self.embedding_dropout = float(embedding_dropout)
        self.conv_filters = int(conv_filters)
        self.conv_kernel = int(conv_kernel)
        self.pool_length = int(pool_length)
        self.pool_stride = int(pool_stride)
        self.conv_activation = str(conv_activation)
        self.dense_activation = str(dense_activation)
        self.weight_init = str(weight_init)
        self.use_ppi = bool(use_ppi)
        self.ppi_dim = int(ppi_dim)
        self.hierarchical = bool(hierarchical)
        self.node_dim = int(node_dim)
        self.seq_feature_dim = pool_steps * self.conv_filters
        self.merged_dim = self.seq_feature_dim + (self.ppi_dim if self.use_ppi else 0)

        self.embedding = nn.Embedding(self.vocab_size + 1, self.embedding_dim)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.dropout = nn.Dropout(self.embedding_dropout)
        self.conv = nn.Conv1d(self.embedding_dim, self.conv_filters, kernel_size=self.conv_kernel, stride=1)
        self.pool = nn.MaxPool1d(kernel_size=self.pool_length, stride=self.pool_stride)

        num_terms = len(self.hierarchy.terms)
        if architecture not in {"journal", "preprint"}:
            raise ValueError("DeepGO architecture must be journal or preprint")
        self.architecture = architecture
        self.shared_dim = int(shared_dim)
        if self.hierarchical and architecture == "preprint":
            self.node_hidden = nn.ModuleList(
                [
                    nn.Linear(self.merged_dim + self.node_dim * len(self.hierarchy.parents[i]), self.node_dim)
                    for i in range(num_terms)
                ]
            )
            self.node_out = nn.ModuleList([nn.Linear(self.node_dim, 1) for _ in range(num_terms)])
            self.flat_hidden: nn.Linear | None = None
            self.flat_out: nn.Linear | None = None
        else:
            self.node_hidden = nn.ModuleList()
            self.node_out = nn.ModuleList()
            width = self.shared_dim if architecture == "journal" else self.node_dim
            self.flat_hidden = nn.Linear(self.merged_dim, width)
            self.flat_out = nn.Linear(width, num_terms)

        effective_init = (
            ("xavier_uniform" if architecture == "journal" else "pytorch_default")
            if self.weight_init == "auto"
            else self.weight_init
        )
        if effective_init == "xavier_uniform":
            nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
            with torch.no_grad():
                self.embedding.weight[0].zero_()
            for layer in self.modules():
                if isinstance(layer, (nn.Conv1d, nn.Linear)):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        elif effective_init == "kaiming_normal":
            nn.init.normal_(self.embedding.weight, 0.0, 0.05)
            with torch.no_grad():
                self.embedding.weight[0].zero_()
            for layer in self.modules():
                if isinstance(layer, (nn.Conv1d, nn.Linear)):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)

    def encode_sequence(self, ngrams: torch.Tensor) -> torch.Tensor:
        if ngrams.ndim != 2 or ngrams.shape[1] != self.max_ngrams:
            raise ValueError(f"Expected ngrams of shape (B, {self.max_ngrams}), got {tuple(ngrams.shape)}")
        emb = self.dropout(self.embedding(ngrams))
        conv_out = _apply_activation(self.conv(emb.transpose(1, 2)), self.conv_activation)
        pooled = self.pool(conv_out)
        # Time-major flatten matches Keras channels-last Flatten() layout (26 x 32 -> 832).
        return pooled.transpose(1, 2).reshape(ngrams.shape[0], -1)

    def forward(
        self,
        ngrams: torch.Tensor,
        ppi: torch.Tensor | None = None,
        *,
        return_raw: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        seq_feat = self.encode_sequence(ngrams)
        if self.use_ppi:
            if ppi is None:
                ppi = torch.zeros(
                    (ngrams.shape[0], self.ppi_dim),
                    dtype=seq_feat.dtype,
                    device=seq_feat.device,
                )
            elif ppi.ndim != 2 or ppi.shape != (ngrams.shape[0], self.ppi_dim):
                raise ValueError(
                    f"Expected ppi of shape ({ngrams.shape[0]}, {self.ppi_dim}), got {tuple(ppi.shape)}"
                )
            merged = torch.cat([seq_feat, ppi], dim=1)
        else:
            merged = seq_feat

        if self.flat_hidden is not None:
            assert self.flat_hidden is not None and self.flat_out is not None
            h = _apply_activation(self.flat_hidden(merged), self.dense_activation)
            probs = torch.sigmoid(self.flat_out(h))
            if not self.hierarchical:
                return (probs, probs) if return_raw else probs
            return self._hierarchical_max(list(probs.split(1, dim=1)), return_raw)

        num_terms = len(self.hierarchy.terms)
        hidden: list[torch.Tensor | None] = [None] * num_terms
        raw: list[torch.Tensor | None] = [None] * num_terms

        for idx in self.hierarchy.topo_order:
            p_indices = self.hierarchy.parents[idx]
            if p_indices:
                p_tensors = [hidden[p] for p in p_indices]
                assert all(t is not None for t in p_tensors)
                node_in = torch.cat([merged, *[t for t in p_tensors if t is not None]], dim=1)
            else:
                node_in = merged
            h_idx = _apply_activation(self.node_hidden[idx](node_in), self.dense_activation)
            hidden[idx] = h_idx
            raw[idx] = torch.sigmoid(self.node_out[idx](h_idx))

        return self._hierarchical_max(raw, return_raw)

    def _hierarchical_max(self, raw, return_raw):
        merged_out: list[torch.Tensor | None] = [None] * len(raw)
        for idx in self.hierarchy.rev_topo_order:
            r_idx = raw[idx]
            assert r_idx is not None
            ch_indices = self.hierarchy.children[idx]
            if ch_indices:
                ch_tensors = [merged_out[c] for c in ch_indices]
                assert all(t is not None for t in ch_tensors)
                merged_out[idx] = torch.stack([r_idx, *[t for t in ch_tensors if t is not None]], dim=0).amax(
                    dim=0
                )
            else:
                merged_out[idx] = r_idx

        probs = torch.cat([t for t in merged_out if t is not None], dim=1)
        if return_raw:
            raw_probs = torch.cat([t for t in raw if t is not None], dim=1)
            return probs, raw_probs
        return probs


def save_weights_npz(model: DeepGONetwork, path: str | Path) -> None:
    """Save DeepGONetwork weights and hierarchy metadata to an ``allow_pickle=False`` NPZ file."""
    arrays: dict[str, np.ndarray] = {
        "terms": np.asarray(model.hierarchy.terms, dtype="U32"),
        "is_a_edges": model.hierarchy.edges_array(),
        "architecture": np.asarray(model.architecture),
        "conv_activation": np.asarray(model.conv_activation),
        "dense_activation": np.asarray(model.dense_activation),
        "meta_ints": np.asarray(
            [
                model.vocab_size,
                model.max_ngrams,
                model.embedding_dim,
                model.conv_filters,
                model.conv_kernel,
                model.pool_length,
                model.pool_stride,
                int(model.use_ppi),
                model.ppi_dim,
                int(model.hierarchical),
                model.node_dim,
                model.shared_dim,
            ],
            dtype=np.int64,
        ),
    }
    for name, tensor in model.state_dict().items():
        arrays[f"param.{name}"] = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    np.savez(Path(path), **arrays)


@torch.no_grad()
def load_weights_npz(model: DeepGONetwork, path: str | Path) -> None:
    """Load DeepGONetwork weights from an ``allow_pickle=False`` NPZ file with strict validation."""
    with np.load(Path(path), allow_pickle=False) as data:
        if "architecture" in data and str(data["architecture"].item()) != model.architecture:
            raise ValueError("DeepGO checkpoint architecture mismatch")
        if "conv_activation" in data and str(data["conv_activation"].item()) != model.conv_activation:
            raise ValueError(
                f"DeepGO checkpoint conv_activation mismatch: saved {data['conv_activation'].item()!r} "
                f"vs configured {model.conv_activation!r}"
            )
        if "dense_activation" in data and str(data["dense_activation"].item()) != model.dense_activation:
            raise ValueError(
                f"DeepGO checkpoint dense_activation mismatch: saved {data['dense_activation'].item()!r} "
                f"vs configured {model.dense_activation!r}"
            )
        if "meta_ints" in data:
            meta = [int(v) for v in data["meta_ints"].tolist()]
            if bool(meta[9]) != model.hierarchical:
                raise ValueError("DeepGO checkpoint hierarchy mode mismatch")
            if bool(meta[7]) != model.use_ppi:
                raise ValueError(
                    f"DeepGO checkpoint use_ppi mismatch: saved use_ppi={bool(meta[7])} "
                    f"vs configured use_ppi={model.use_ppi}"
                )
            checks = (
                ("vocab_size", meta[0], model.vocab_size),
                ("max_ngrams", meta[1], model.max_ngrams),
                ("embedding_dim", meta[2], model.embedding_dim),
                ("conv_filters", meta[3], model.conv_filters),
                ("conv_kernel", meta[4], model.conv_kernel),
                ("pool_length", meta[5], model.pool_length),
                ("pool_stride", meta[6], model.pool_stride),
            )
            for label, saved_val, cur_val in checks:
                if saved_val != cur_val:
                    raise ValueError(
                        f"DeepGO checkpoint {label} mismatch: saved {saved_val} vs configured {cur_val}"
                    )
            if model.use_ppi and meta[8] != model.ppi_dim:
                raise ValueError(
                    f"DeepGO checkpoint ppi_dim mismatch: saved {meta[8]} vs configured {model.ppi_dim}"
                )
        if "terms" in data:
            saved_terms = tuple(str(t) for t in data["terms"].tolist())
            if saved_terms != model.hierarchy.terms:
                raise ValueError("Saved NPZ GO term order does not match model hierarchy")
        state = model.state_dict()
        for name, target in state.items():
            key = f"param.{name}"
            if key not in data:
                raise ValueError(f"Missing parameter {key!r} in DeepGO weight archive")
            arr = np.asarray(data[key], dtype=np.float32)
            if arr.shape != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: expected {tuple(target.shape)}, got {arr.shape}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite weights in {name}")
            target.copy_(torch.as_tensor(arr, dtype=target.dtype, device=target.device))


def _extract_h5_layers(source: str | Path | Mapping[str, Any]) -> dict[str, list[np.ndarray]]:
    if isinstance(source, Mapping):
        return {k: [np.asarray(v, dtype=np.float32) for v in vals] for k, vals in source.items()}
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Install h5py to load legacy Keras .h5 checkpoints, or use NPZ weights") from exc
    out: dict[str, list[np.ndarray]] = {}
    with h5py.File(Path(source), "r") as handle:
        root = handle["model_weights"] if "model_weights" in handle else handle
        for name in root.keys():
            grp = root[name]
            if "weight_names" in grp.attrs:
                w_names = [
                    wn.decode("utf-8") if isinstance(wn, bytes) else str(wn)
                    for wn in grp.attrs["weight_names"]
                ]
                out[name] = [np.asarray(grp[wn][()], dtype=np.float32) for wn in w_names]
                # Keras 1 groups all layers of a nested Sequential under one name.
                if name.startswith("sequential"):
                    for key, value in zip(w_names, out[name], strict=True):
                        if key.endswith(("_W:0", "_b:0")):
                            out.setdefault(key.rsplit("_", 1)[0], []).append(value)
                for sub_key in grp.keys():
                    sub = grp[sub_key]
                    if hasattr(sub, "attrs") and "weight_names" in sub.attrs and sub_key not in out:
                        s_names = [
                            wn.decode("utf-8") if isinstance(wn, bytes) else str(wn)
                            for wn in sub.attrs["weight_names"]
                        ]
                        out[sub_key] = [np.asarray(sub[wn][()], dtype=np.float32) for wn in s_names]
    return out


@torch.no_grad()
def load_keras_weights(model: DeepGONetwork, source: str | Path | Mapping[str, Any]) -> None:
    """Import legacy Keras DeepGO weights (from ``.h5`` path or ``{layer_name: [weights]}`` dict).

    Handles Keras 1/2 ``Embedding(V, D)``, ``Convolution1D`` kernels ``(K, D, F)`` or
    ``(K, 1, D, F)``, and per-GO-term ``<digits>`` / ``<digits>_out`` Dense layers.
    """
    if not model.hierarchical:
        raise ValueError("Keras hierarchical loader requires hierarchical=True")
    layers = _extract_h5_layers(source)

    emb_key = next((k for k in layers if k.startswith("embedding")), None)
    if emb_key is None or len(layers[emb_key]) != 1:
        raise ValueError("Missing embedding layer weights in Keras checkpoint")
    emb_w = layers[emb_key][0]
    if emb_w.shape != tuple(model.embedding.weight.shape):
        raise ValueError(f"Embedding shape mismatch: {emb_w.shape} vs {tuple(model.embedding.weight.shape)}")
    model.embedding.weight.copy_(torch.as_tensor(emb_w))

    conv_key = next((k for k in layers if "conv" in k.lower()), None)
    if conv_key is None or len(layers[conv_key]) != 2:
        raise ValueError("Missing Conv1D layer weights in Keras checkpoint")
    conv_k, conv_b = layers[conv_key]
    if conv_k.ndim == 4 and conv_k.shape[1] == 1:
        conv_k = conv_k[:, 0, :, :]
    if conv_k.ndim != 3:
        raise ValueError(f"Unexpected Keras Conv1D kernel rank: {conv_k.shape}")
    # Keras Conv1D kernel (K, C_in, C_out) -> PyTorch (C_out, C_in, K)
    conv_pt = np.transpose(conv_k, (2, 1, 0))
    if conv_pt.shape != tuple(model.conv.weight.shape) or conv_b.shape != tuple(model.conv.bias.shape):
        raise ValueError(f"Conv1D shape mismatch: {conv_pt.shape} vs {tuple(model.conv.weight.shape)}")
    model.conv.weight.copy_(torch.as_tensor(conv_pt))
    model.conv.bias.copy_(torch.as_tensor(conv_b))

    if model.architecture == "journal":
        # Keras stored the individual sigmoid outputs as separate named layers.
        shared, output = model.flat_hidden, model.flat_out
        candidates = [
            v for v in layers.values() if len(v) == 2 and v[0].shape == (model.merged_dim, model.shared_dim)
        ]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one shared DeepGO dense layer")
        kernel, bias = candidates[0]
        shared.weight.copy_(torch.as_tensor(kernel.T))
        shared.bias.copy_(torch.as_tensor(bias))
        for i, term in enumerate(model.hierarchy.terms):
            name = term.split(":")[-1] + "_out"
            if name not in layers or len(layers[name]) != 2:
                raise ValueError(f"Missing Keras GO output {name}")
            kernel, bias = layers[name]
            if kernel.shape != (model.shared_dim, 1) or bias.shape != (1,):
                raise ValueError(f"Invalid Keras GO output {name}")
            output.weight[i].copy_(torch.as_tensor(kernel[:, 0]))
            output.bias[i].copy_(torch.as_tensor(bias[0]))
        return

    for idx, term in enumerate(model.hierarchy.terms):
        short = term.split(":", 1)[1] if ":" in term else term
        out_name = f"{short}_out"
        if short not in layers or out_name not in layers:
            raise ValueError(f"Missing Keras GO layers {short!r} / {out_name!r} for {term}")
        h_k, h_b = layers[short]
        o_k, o_b = layers[out_name]
        h_pt = h_k.T
        o_pt = o_k.T
        if h_pt.shape != tuple(model.node_hidden[idx].weight.shape):
            raise ValueError(
                f"Hidden shape mismatch for {term}: {h_pt.shape} vs "
                f"{tuple(model.node_hidden[idx].weight.shape)}"
            )
        if o_pt.shape != tuple(model.node_out[idx].weight.shape):
            raise ValueError(
                f"Output shape mismatch for {term}: {o_pt.shape} vs {tuple(model.node_out[idx].weight.shape)}"
            )
        model.node_hidden[idx].weight.copy_(torch.as_tensor(h_pt))
        model.node_hidden[idx].bias.copy_(torch.as_tensor(h_b))
        model.node_out[idx].weight.copy_(torch.as_tensor(o_pt))
        model.node_out[idx].bias.copy_(torch.as_tensor(o_b))


def predict_batches(
    model: DeepGONetwork,
    ngrams: np.ndarray,
    ppi: np.ndarray | None = None,
    *,
    batch_size: int = 128,
    device: str = "cpu",
) -> np.ndarray:
    """Run batched inference in eval mode, returning float32 probabilities of shape ``(N, M)``."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    n = len(ngrams)
    num_terms = len(model.hierarchy.terms)
    scores = np.empty((n, num_terms), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x_seq = torch.as_tensor(ngrams[start:end], dtype=torch.long, device=dev)
            x_ppi = (
                torch.as_tensor(ppi[start:end], dtype=torch.float32, device=dev)
                if (model.use_ppi and ppi is not None)
                else None
            )
            batch_probs = model(x_seq, x_ppi)
            scores[start:end] = batch_probs.cpu().numpy()
    return scores


def fit_deepgo(
    model: DeepGONetwork,
    train_ngrams: np.ndarray,
    train_labels: np.ndarray,
    *,
    train_ppi: np.ndarray | None = None,
    val_ngrams: np.ndarray | None = None,
    val_labels: np.ndarray | None = None,
    val_ppi: np.ndarray | None = None,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    optimizer_name: str = "rmsprop",
    rmsprop_alpha: float = 0.9,
    weight_decay: float = 0.0,
    patience: int = 0,
    propagate_train_labels: bool = True,
    val_fraction: float = 0.2,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train DeepGONetwork with configurable optimizer and multi-output BCE (Section 2.7).

    Respects ``PROTFUNC_NO_TRAIN=1``. Restores the epoch with lowest validation loss.
    """
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if patience < 0:
        raise ValueError("patience must be >= 0")

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_seq = np.asarray(train_ngrams, dtype=np.int64)
    raw_y = np.asarray(train_labels, dtype=np.float32)
    y = propagate_labels(raw_y, model.hierarchy) if propagate_train_labels else raw_y.copy()
    if len(x_seq) != len(y) or len(x_seq) == 0:
        raise ValueError("train_ngrams and train_labels must be non-empty and match in row count")
    x_ppi = (
        np.zeros((len(x_seq), model.ppi_dim), dtype=np.float32)
        if (model.use_ppi and train_ppi is None)
        else (np.asarray(train_ppi, dtype=np.float32) if train_ppi is not None else None)
    )

    if val_ngrams is None or val_labels is None:
        if len(x_seq) >= 2 and 0.0 < val_fraction < 1.0:
            n_val = max(1, int(round(len(x_seq) * val_fraction)))
            n_val = min(n_val, len(x_seq) - 1)
            perm = rng.permutation(len(x_seq))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            v_seq, v_y = x_seq[val_idx], y[val_idx]
            v_ppi = x_ppi[val_idx] if x_ppi is not None else None
            x_seq, y = x_seq[tr_idx], y[tr_idx]
            x_ppi = x_ppi[tr_idx] if x_ppi is not None else None
        else:
            v_seq, v_y, v_ppi = x_seq, y, x_ppi
    else:
        v_seq = np.asarray(val_ngrams, dtype=np.int64)
        raw_vy = np.asarray(val_labels, dtype=np.float32)
        v_y = propagate_labels(raw_vy, model.hierarchy) if propagate_train_labels else raw_vy.copy()
        v_ppi = (
            np.zeros((len(v_seq), model.ppi_dim), dtype=np.float32)
            if (model.use_ppi and val_ppi is None)
            else (np.asarray(val_ppi, dtype=np.float32) if val_ppi is not None else None)
        )

    dev = torch.device(device)
    model = model.to(dev)
    opt_key = optimizer_name.lower()
    if opt_key == "rmsprop":
        optimizer: torch.optim.Optimizer = torch.optim.RMSprop(
            model.parameters(), lr=learning_rate, alpha=rmsprop_alpha, weight_decay=weight_decay
        )
    elif opt_key == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_key == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_key == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported DeepGO optimizer {optimizer_name!r}; expected one of {OPTIMIZERS}")

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_seq))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            b_seq = torch.as_tensor(x_seq[idx], dtype=torch.long, device=dev)
            b_y = torch.as_tensor(y[idx], dtype=torch.float32, device=dev)
            b_ppi = (
                torch.as_tensor(x_ppi[idx], dtype=torch.float32, device=dev)
                if (model.use_ppi and x_ppi is not None)
                else None
            )
            optimizer.zero_grad()
            probs = model(b_seq, b_ppi).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(probs, b_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        train_losses.append(total_loss / len(x_seq))

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for start in range(0, len(v_seq), batch_size):
                end = min(len(v_seq), start + batch_size)
                b_seq = torch.as_tensor(v_seq[start:end], dtype=torch.long, device=dev)
                b_y = torch.as_tensor(v_y[start:end], dtype=torch.float32, device=dev)
                b_ppi = (
                    torch.as_tensor(v_ppi[start:end], dtype=torch.float32, device=dev)
                    if (model.use_ppi and v_ppi is not None)
                    else None
                )
                probs = model(b_seq, b_ppi).clamp(1e-6, 1.0 - 1e-6)
                v_loss = F.binary_cross_entropy(probs, b_y)
                val_total += float(v_loss.item()) * (end - start)
        val_loss = val_total / len(v_seq)
        val_losses.append(val_loss)
        if val_loss <= best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "epochs_ran": int(len(train_losses)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "final_train_loss": float(train_losses[-1]),
        "optimizer": opt_key,
        "train_examples": int(len(x_seq)),
        "val_examples": int(len(v_seq)),
        "device": str(dev),
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def protein_centric_fmax(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    round_scores: bool = True,
) -> dict[str, float]:
    """Protein-centric CAFA Fmax over thresholds ``0.01..0.99`` (Kulmanov 2018 Eq. 2-6)."""
    preds_arr = np.round(scores, 2) if round_scores else np.asarray(scores, dtype=np.float32)
    truth = np.asarray(labels, dtype=np.float32) > 0.5
    pos_per_prot = truth.sum(axis=1)
    valid = pos_per_prot > 0
    if not np.any(valid):
        return {"fmax": 0.0, "precision": 0.0, "recall": 0.0, "best_threshold": 0.0}
    preds_v = preds_arr[valid]
    truth_v = truth[valid]
    pos_v = pos_per_prot[valid].astype(np.float64)
    n_total = float(len(truth_v))

    f_best, p_best, r_best, t_best = 0.0, 0.0, 0.0, 0.01
    for step in range(1, 100):
        thresh = step / 100.0
        calls = preds_v > thresh
        n_pred = calls.sum(axis=1)
        tp = (calls & truth_v).sum(axis=1).astype(np.float64)
        called = n_pred > 0
        m_t = int(called.sum())
        if m_t == 0:
            continue
        avg_pr = float((tp[called] / n_pred[called]).sum() / m_t)
        avg_rc = float((tp / pos_v).sum() / n_total)
        if avg_pr + avg_rc > 0.0:
            f_val = 2.0 * avg_pr * avg_rc / (avg_pr + avg_rc)
            if f_val > f_best:
                f_best, p_best, r_best, t_best = f_val, avg_pr, avg_rc, thresh
    return {
        "fmax": float(f_best),
        "precision": float(p_best),
        "recall": float(r_best),
        "best_threshold": float(t_best),
    }


def read_fasta(path: Path) -> tuple[list[str], list[str]]:
    """Parse protein identifiers and raw sequences from a FASTA file."""
    ids: list[str] = []
    seqs: list[str] = []
    cur_id: str | None = None
    chunks: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append("".join(chunks))
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                if cur_id is None:
                    raise ValueError(f"FASTA sequence data before header in {path}")
                chunks.append(line)
    if cur_id is not None:
        ids.append(cur_id)
        seqs.append("".join(chunks))
    return ids, seqs


def _read_mapping_tsv(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            parts = raw_line.strip().split()
            if len(parts) >= 2:
                mapping[parts[0]] = parts[1]
    return mapping


def _hardware_info(device: str) -> dict[str, Any]:
    return {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
    }


def _load_hierarchy_and_vocab(
    root: Path,
    aspect: str,
    cfg: Mapping[str, Any],
) -> tuple[HierarchySpec, dict[str, int]]:
    weights_npz = root / f"{aspect}_weights.npz"
    terms_npz = root / f"{aspect}_terms.npz"
    terms_txt = root / f"{aspect}_terms.txt"
    obo_path = root / "go.obo"

    terms: list[str] | None = None
    edges: np.ndarray | None = None
    ngrams_list: list[str] | None = None

    for candidate in (terms_npz, weights_npz):
        if candidate.is_file():
            with np.load(candidate, allow_pickle=False) as data:
                if terms is None and "terms" in data:
                    terms = [str(x) for x in data["terms"].tolist()]
                if edges is None and "is_a_edges" in data:
                    edges = np.asarray(data["is_a_edges"], dtype=np.int64)
                if ngrams_list is None and "ngrams" in data:
                    ngrams_list = [str(x) for x in data["ngrams"].tolist()]

    if terms is None and terms_txt.is_file():
        terms = [ln.strip() for ln in terms_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if terms is None:
        raise FileNotFoundError(
            f"Missing GO vocabulary for aspect {aspect!r}; expected {terms_npz.name}, "
            f"{weights_npz.name} (with 'terms'), or {terms_txt.name} in {root}"
        )

    ontology = None
    if edges is None and obo_path.is_file():
        from deepgolab.ontology import Ontology

        ontology = Ontology.load(obo_path, relations=("is_a",))

    hierarchy = build_hierarchy(terms, is_a_edges=edges, ontology=ontology)
    vocab = (
        vocab_from_list(ngrams_list)
        if ngrams_list is not None
        else build_trigram_vocab(ngram_len=int(cfg["ngram_len"]))
    )
    return hierarchy, vocab


def run(root: Path, out: Path, aspect: str, config: dict) -> dict[str, Any]:
    """Execute Original DeepGO on inputs under ``root``, writing predictions and summary to ``out``.

    Supported inputs in ``root`` (all NPZ archives read with ``allow_pickle=False``):
    - Queries: ``<aspect>_inputs.npz`` or ``inputs.npz`` (``ids``, ``sequences`` or ``ngrams``,
      optional ``ppi``, optional ``labels``) or ``<aspect>.fasta`` / ``sequences.fasta``.
    - PPI table (optional): ``ppi.npz`` (``ids``, ``vectors``) and optional ``ppi_mapping.tsv``.
    - Hierarchy & terms: ``<aspect>_terms.npz`` or ``<aspect>_weights.npz`` (``terms``,
      ``is_a_edges``, optional ``ngrams``) or ``<aspect>_terms.txt`` + ``go.obo``.
    - Weights: ``<aspect>_weights.npz``, ``<aspect>_weights.pt``, or ``model_<aspect>.h5``; or
      set ``train: true`` in ``config`` alongside ``<aspect>_train.npz`` to fit then predict.
    """
    t0 = time.perf_counter()
    root, out = Path(root), Path(out)
    if aspect not in ASPECT_ROOTS:
        raise ValueError(f"DeepGO aspect must be one of {tuple(ASPECT_ROOTS)}, got {aspect!r}")
    if not out.is_dir():
        raise FileNotFoundError(f"Output directory {out} does not exist")

    cfg = validate_params(config)
    device = str(cfg["device"])
    ngram_len = int(cfg["ngram_len"])
    max_seq_len = int(cfg["max_seq_len"])
    max_ngrams = int(cfg["max_ngrams"])
    pad_mode = str(cfg["pad_mode"])
    strict_seq = bool(cfg["strict_sequences"])
    use_ppi = bool(cfg["use_ppi"])
    ppi_dim = int(cfg["ppi_dim"])
    threshold = float(cfg["threshold"])
    round_scores = bool(cfg["round_scores"])
    prop_eval = bool(cfg["propagate_eval_labels"])

    if bool(cfg["evaluate_only"]):
        pred_path = out / "predictions.npz"
        if not pred_path.is_file():
            for alt_name in (f"{aspect}_predictions.npz", "predictions.npz"):
                alt = root / alt_name
                if alt.is_file():
                    pred_path = alt
                    break
            else:
                raise FileNotFoundError(
                    f"evaluate_only=True requires {out / 'predictions.npz'} or "
                    f"{root / (aspect + '_predictions.npz')}"
                )
        with np.load(pred_path, allow_pickle=False) as pz:
            valid_ids = [str(x) for x in pz["ids"].tolist()]
            terms_saved = [str(x) for x in pz["terms"].tolist()]
            scores = np.asarray(pz["scores"], dtype=np.float32)
            ppi_mapped_mask = (
                np.asarray(pz["ppi_mapped"], dtype=bool)
                if "ppi_mapped" in pz
                else np.zeros(len(valid_ids), dtype=bool)
            )
            saved_truth = np.asarray(pz["truth"], dtype=np.float32) if "truth" in pz else None

        eval_labels_replay = saved_truth
        labels_npz = root / f"{aspect}_labels.npz"
        if eval_labels_replay is None and labels_npz.is_file():
            with np.load(labels_npz, allow_pickle=False) as ldata:
                l_ids = [str(x) for x in ldata["ids"].tolist()]
                if l_ids == valid_ids:
                    eval_labels_replay = np.asarray(ldata["labels"], dtype=np.float32)

        replay_metrics: dict[str, float] | None = None
        if eval_labels_replay is not None and len(valid_ids) > 0:
            if prop_eval and (
                (root / f"{aspect}_terms.npz").is_file()
                or (root / f"{aspect}_weights.npz").is_file()
                or (root / "go.obo").is_file()
            ):
                try:
                    h_rep, _ = _load_hierarchy_and_vocab(root, aspect, cfg)
                    if list(h_rep.terms) == terms_saved:
                        eval_labels_replay = propagate_labels(eval_labels_replay, h_rep)
                except FileNotFoundError:
                    pass
            replay_metrics = protein_centric_fmax(scores, eval_labels_replay, round_scores=round_scores)

        binary_calls = (scores >= threshold).astype(np.uint8)
        summary_replay: dict[str, Any] = {
            "method": "deepgo",
            "protocol": "reference",
            "aspect": aspect,
            "mode": "evaluate_only",
            "valid_sequences": int(len(valid_ids)),
            "num_terms": int(len(terms_saved)),
            "threshold": threshold,
            "round_scores": round_scores,
            "positive_calls_at_threshold": int(binary_calls.sum()),
            "proteins_with_calls": int(np.any(binary_calls > 0, axis=1).sum()) if len(valid_ids) > 0 else 0,
            "metrics": replay_metrics,
            "training": None,
            "hardware": _hardware_info(device),
            "elapsed_seconds": float(time.perf_counter() - t0),
            "limitations": [
                "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without running the neural network."
            ],
        }
        (out / "summary.json").write_text(
            json.dumps(summary_replay, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary_replay

    hierarchy, vocab = _load_hierarchy_and_vocab(root, aspect, cfg)
    torch.manual_seed(int(cfg["seed"]))
    model = DeepGONetwork(
        hierarchy,
        architecture=str(cfg["architecture"]),
        shared_dim=int(cfg["shared_dim"]),
        vocab_size=len(vocab),
        max_ngrams=max_ngrams,
        embedding_dim=int(cfg["embedding_dim"]),
        embedding_dropout=float(cfg["embedding_dropout"]),
        conv_filters=int(cfg["conv_filters"]),
        conv_kernel=int(cfg["conv_kernel"]),
        pool_length=int(cfg["pool_length"]),
        pool_stride=int(cfg["pool_stride"]),
        conv_activation=str(cfg["conv_activation"]),
        dense_activation=str(cfg["dense_activation"]),
        use_ppi=use_ppi,
        ppi_dim=ppi_dim,
        hierarchical=bool(cfg["hierarchical"]),
        node_dim=int(cfg["node_dim"]),
        weight_init=str(cfg["weight_init"]),
    )

    train_summary: dict[str, Any] | None = None
    mode = "inference"
    checkpoint_source = "trained"
    weights_npz = root / f"{aspect}_weights.npz"
    weights_pt = root / f"{aspect}_weights.pt"
    weights_h5 = root / f"model_{aspect}.h5"
    train_npz = root / f"{aspect}_train.npz"

    if bool(cfg["train"]):
        mode = "train_and_predict"
        if os.environ.get("PROTFUNC_NO_TRAIN"):
            raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
        if not train_npz.is_file():
            raise FileNotFoundError(f"train=True requires {train_npz}")
        with np.load(train_npz, allow_pickle=False) as tr:
            if "ngrams" in tr:
                tr_ngrams = np.asarray(tr["ngrams"], dtype=np.int64)
            else:
                tr_seqs = [str(s) for s in tr["sequences"].tolist()]
                tr_ngrams = encode_trigrams(
                    tr_seqs,
                    vocab,
                    ngram_len=ngram_len,
                    max_seq_len=max_seq_len,
                    max_ngrams=max_ngrams,
                    pad_mode=pad_mode,
                    strict=strict_seq,
                )
            tr_labels = np.asarray(tr["labels"], dtype=np.float32)
            tr_ppi = np.asarray(tr["ppi"], dtype=np.float32) if ("ppi" in tr and use_ppi) else None
        train_summary = fit_deepgo(
            model,
            tr_ngrams,
            tr_labels,
            train_ppi=tr_ppi,
            epochs=int(cfg["epochs"]),
            batch_size=int(cfg["batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            optimizer_name=str(cfg["optimizer"]),
            rmsprop_alpha=float(cfg["rmsprop_alpha"]),
            weight_decay=float(cfg["weight_decay"]),
            patience=int(cfg["patience"]),
            propagate_train_labels=bool(cfg["propagate_train_labels"]),
            val_fraction=float(cfg["val_fraction"]),
            seed=int(cfg["seed"]),
            device=device,
        )
        save_weights_npz(model, out / f"{aspect}_weights.npz")
    elif weights_npz.is_file():
        checkpoint_source = "npz"
        load_weights_npz(model, weights_npz)
    elif weights_pt.is_file():
        checkpoint_source = "pt"
        state = torch.load(weights_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    elif weights_h5.is_file():
        checkpoint_source = "keras_h5"
        load_keras_weights(model, weights_h5)
    else:
        raise FileNotFoundError(
            f"No DeepGO weights found in {root} (checked {weights_npz.name}, "
            f"{weights_pt.name}, {weights_h5.name}) and config['train'] is False"
        )

    # Load query inputs
    inputs_npz = root / f"{aspect}_inputs.npz"
    if not inputs_npz.is_file():
        inputs_npz = root / "inputs.npz"
    fasta_path = root / f"{aspect}.fasta"
    if not fasta_path.is_file():
        fasta_path = root / "sequences.fasta"

    inline_ppi: np.ndarray | None = None
    eval_labels: np.ndarray | None = None
    skip_counts = {"empty": 0, "ambiguous": 0, "overlength": 0}

    if inputs_npz.is_file():
        with np.load(inputs_npz, allow_pickle=False) as inp:
            raw_ids = [str(x) for x in inp["ids"].tolist()]
            total_inputs = len(raw_ids)
            raw_labels = np.asarray(inp["labels"], dtype=np.float32) if "labels" in inp else None
            raw_ppi = np.asarray(inp["ppi"], dtype=np.float32) if "ppi" in inp else None
            if "ngrams" in inp:
                valid_ids = raw_ids
                query_ngrams = np.asarray(inp["ngrams"], dtype=np.int64)
                inline_ppi = raw_ppi
                eval_labels = raw_labels
            else:
                raw_seqs = [str(s) for s in inp["sequences"].tolist()]
                keep_mask: list[int] = []
                valid_ids = []
                valid_seqs: list[str] = []
                for idx, (pid, seq) in enumerate(zip(raw_ids, raw_seqs, strict=True)):
                    ok, reason = validate_sequence(seq, max_seq_len=max_seq_len, strict=strict_seq)
                    if ok:
                        keep_mask.append(idx)
                        valid_ids.append(pid)
                        cleaned = seq.strip().upper()
                        valid_seqs.append(cleaned[:max_seq_len] if not strict_seq else cleaned)
                    else:
                        assert reason is not None
                        skip_counts[reason] += 1
                query_ngrams = encode_trigrams(
                    valid_seqs,
                    vocab,
                    ngram_len=ngram_len,
                    max_seq_len=max_seq_len,
                    max_ngrams=max_ngrams,
                    pad_mode=pad_mode,
                    strict=strict_seq,
                )
                if raw_ppi is not None:
                    inline_ppi = raw_ppi[keep_mask]
                if raw_labels is not None:
                    eval_labels = raw_labels[keep_mask]
    elif fasta_path.is_file():
        raw_ids, raw_seqs = read_fasta(fasta_path)
        total_inputs = len(raw_ids)
        valid_ids, valid_seqs, skip_counts = filter_sequences(
            raw_ids, raw_seqs, max_seq_len=max_seq_len, strict=strict_seq
        )
        query_ngrams = encode_trigrams(
            valid_seqs,
            vocab,
            ngram_len=ngram_len,
            max_seq_len=max_seq_len,
            max_ngrams=max_ngrams,
            pad_mode=pad_mode,
            strict=strict_seq,
        )
    else:
        raise FileNotFoundError(
            f"Missing query inputs in {root}; expected {aspect}_inputs.npz, inputs.npz, "
            f"{aspect}.fasta, or sequences.fasta"
        )

    # Resolve PPI vectors
    ppi_npz = root / "ppi.npz"
    mapping_tsv = root / "ppi_mapping.tsv"
    if use_ppi:
        if inline_ppi is not None:
            if inline_ppi.shape != (len(valid_ids), ppi_dim):
                raise ValueError(
                    f"Inline PPI matrix shape {inline_ppi.shape} != ({len(valid_ids)}, {ppi_dim})"
                )
            query_ppi = inline_ppi.astype(np.float32, copy=False)
            ppi_mapped_mask = np.any(query_ppi != 0.0, axis=1)
        elif ppi_npz.is_file():
            mapping = _read_mapping_tsv(mapping_tsv) if mapping_tsv.is_file() else None
            with np.load(ppi_npz, allow_pickle=False) as pdata:
                p_ids = [str(x) for x in pdata["ids"].tolist()]
                p_vecs = np.asarray(pdata["vectors"], dtype=np.float32)
            query_ppi, ppi_mapped_mask = align_ppi_embeddings(
                valid_ids, p_ids, p_vecs, mapping=mapping, ppi_dim=ppi_dim
            )
        else:
            query_ppi = np.zeros((len(valid_ids), ppi_dim), dtype=np.float32)
            ppi_mapped_mask = np.zeros(len(valid_ids), dtype=bool)
    else:
        query_ppi = None
        ppi_mapped_mask = np.zeros(len(valid_ids), dtype=bool)

    if len(valid_ids) > 0:
        scores = predict_batches(
            model,
            query_ngrams,
            query_ppi,
            batch_size=int(cfg["batch_size"]),
            device=device,
        )
    else:
        scores = np.zeros((0, len(hierarchy.terms)), dtype=np.float32)

    binary_calls = (scores >= threshold).astype(np.uint8)
    np.savez(
        out / "predictions.npz",
        ids=np.asarray(valid_ids, dtype="U128"),
        terms=np.asarray(hierarchy.terms, dtype="U32"),
        scores=scores,
        binary_calls=binary_calls,
        ppi_mapped=ppi_mapped_mask,
    )

    with (out / "predictions.tsv").open("w", encoding="utf-8") as handle:
        handle.write("protein_id\tgo_id\tscore\n")
        for r_idx, pid in enumerate(valid_ids):
            pos_cols = np.flatnonzero(binary_calls[r_idx])
            for c_idx in pos_cols.tolist():
                handle.write(f"{pid}\t{hierarchy.terms[c_idx]}\t{scores[r_idx, c_idx]:.6f}\n")

    limitations = [
        "Predictions are restricted to the fixed frequency-filtered sub-ontology GO vocabulary.",
        "Only GO is_a edges within the selected term set participate in hierarchical layers.",
    ]
    if strict_seq:
        limitations.append(
            f"Sequences longer than {max_seq_len} aa or containing ambiguous residues are skipped."
        )
    else:
        limitations.append(f"Sequences longer than {max_seq_len} aa are truncated to {max_seq_len} aa.")
    if use_ppi and int((~ppi_mapped_mask).sum()) > 0:
        limitations.append("Proteins without a STRING/eggNOG PPI embedding receive a 256-d zero vector.")

    metrics: dict[str, float] | None = None
    labels_npz = root / f"{aspect}_labels.npz"
    if eval_labels is None and labels_npz.is_file():
        with np.load(labels_npz, allow_pickle=False) as ldata:
            l_ids = [str(x) for x in ldata["ids"].tolist()]
            if l_ids == valid_ids:
                eval_labels = np.asarray(ldata["labels"], dtype=np.float32)
    if eval_labels is not None and len(valid_ids) > 0:
        truth_for_eval = propagate_labels(eval_labels, hierarchy) if prop_eval else eval_labels
        metrics = protein_centric_fmax(scores, truth_for_eval, round_scores=round_scores)

    elapsed = float(time.perf_counter() - t0)
    summary: dict[str, Any] = {
        "method": "deepgo",
        "protocol": "reference",
        "aspect": aspect,
        "mode": mode,
        "checkpoint_source": checkpoint_source,
        "total_input_sequences": int(total_inputs),
        "valid_sequences": int(len(valid_ids)),
        "skipped_empty": int(skip_counts["empty"]),
        "skipped_ambiguous": int(skip_counts["ambiguous"]),
        "skipped_overlength": int(skip_counts["overlength"]),
        "num_terms": int(len(hierarchy.terms)),
        "num_is_a_edges": int(hierarchy.num_edges),
        "vocab_size": int(len(vocab)),
        "use_ppi": use_ppi,
        "architecture": model.architecture,
        "hierarchical": bool(cfg["hierarchical"]),
        "pad_mode": pad_mode,
        "ppi_mapped_count": int(ppi_mapped_mask.sum()),
        "ppi_zero_filled_count": int(len(valid_ids) - int(ppi_mapped_mask.sum())) if use_ppi else 0,
        "threshold": threshold,
        "round_scores": round_scores,
        "conv_activation": model.conv_activation,
        "dense_activation": model.dense_activation,
        "positive_calls_at_threshold": int(binary_calls.sum()),
        "proteins_with_calls": int(np.any(binary_calls > 0, axis=1).sum()) if len(valid_ids) > 0 else 0,
        "metrics": metrics,
        "training": train_summary,
        "hardware": _hardware_info(device),
        "elapsed_seconds": elapsed,
        "limitations": limitations,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
