"""HiFi-NN (Hierarchically-Finetuned Nearest Neighbor search; Ayres et al., 2025) EC annotation.

Reference
---------
Ayres et al. (2025), Annotating the microbial dark matter with HiFi-NN.
https://doi.org/10.1016/j.isci.2025.112480
https://github.com/Basecamp-Research/HiFi-NN
https://doi.org/10.5281/zenodo.15013616

Pipeline implemented from the paper and public codebase:
1. Input representations: precomputed ESM-2 650M per-residue vectors of shape ``(L, D)`` (default
   layer 32, ``D = 1280``), mean-pooled PLM vectors of shape ``(D,)``, or pre-projected HiFi-NN
   metric vectors of shape ``(output_dim,)`` (default ``512``), loaded strictly from pickle-free
   ``.npz`` (``allow_pickle=False``) or ``.safetensors`` archives.
2. Projection architecture (``HiFiNNProjector``):
   - Per-residue mode: pre-norm self-attention Transformer block with Rotary Position Embeddings
     (RoPE, ``D = 1280``, ``20`` attention heads, FFN width ``5120 = 4 * D``, exact erf-GELU,
     attention mask fill ``-1e4`` on padded positions), post-transformer ``LayerNorm(D)``, and
     masked mean pooling over non-padded residue positions.
   - 2-layer MLP head: ``Linear(D, hidden_dim=1024) -> LayerNorm(1024) -> erf-GELU -> Linear(1024, 512)``
     with L2 unit-norm output normalization (``normalize=True``).
3. Hierarchical EC overlap contrastive objective (``hierarchical_overlap_loss``):
   - Each 4-level EC identifier ``a.b.c.d`` expands to its 4-prefix set
     ``{'a.', 'a.b.', 'a.b.c.', 'a.b.c.d.'}``; multi-functional enzymes take the set union.
   - Pairwise target similarity is the Szymkiewicz-Simpson overlap coefficient
     ``|S_i cap S_j| / min(|S_i|, |S_j|)``.
   - Loss is MSE over strict off-diagonal pairs between ``clip(cos(z_i, z_j), 0, 1)`` (upstream
     ``OverlapLoss``) or unclipped ``cos(z_i, z_j)`` (paper Eq. 1) and the pairwise overlap matrix.
4. Exact k-nearest-neighbor retrieval & local-density softmax confidence (Paper Eq. 6 &
   ``annotators/nearest_neighbours.py``):
   - Exact cosine inner-product (or L2) top-``k`` search over the lookup index (default ``k = 20``).
   - Per-EC minimum distance ``d_min(t, l) = min_{x in N_k(t), l in Y(x)} d(t, x)`` where
     ``d(t, x) = 1 - cos(t, x)`` for cosine retrieval.
   - Per-EC local-neighborhood softmax probability estimate with temperature ``T`` (default ``0.001``):
     ``p_{t, l} = sum_{x in N_k(t), l in Y(x)} exp(-d(t, x) / T) / sum_{x in N_k(t)} exp(-d(t, x) / T)``,
     evaluated with numerically shift-invariant log-sum-exp stabilization.
   - Optional refusal / distance cutoff ``d_min(t, l) < distance_cutoff`` (upstream
     ``filter_by_distance``; paper 75th-percentile dark-matter cutoff ``0.38``, upstream config
     default ``1.0``) and optional ``confidence_threshold`` for binary EC calls.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import platform
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "DEFAULT_PARAMS",
    "HiFiNNLookupResult",
    "HiFiNNProjector",
    "RotaryPositionEmbedding",
    "ec_hierarchy_prefixes",
    "evaluate_ec_predictions",
    "exact_knn_search",
    "fit_hifinn",
    "hierarchical_overlap_loss",
    "knn_annotate",
    "load_projector_weights",
    "normalize_ec_number",
    "overlap_coefficient",
    "pairwise_overlap_matrix",
    "run",
    "save_projector_npz",
]

HIFINN_OPTIMIZERS: tuple[str, ...] = ("adamw", "adam", "sgd")
HIFINN_SCHEDULERS: tuple[str, ...] = ("cosine", "none")

DEFAULT_PARAMS: dict[str, Any] = {
    "embed_dim": 1280,
    "attention_heads": 20,
    "ffn_embed_dim": 5120,
    "hidden_dim": 1024,
    "output_dim": 512,
    "per_residue": True,
    "normalize": True,
    "k": 20,
    "metric": "cosine",
    "temperature": 0.001,
    "distance_cutoff": 0.38,
    "confidence_threshold": 0.5,
    "exclude_self": False,
    "clip_cosine_in_loss": True,
    "optimizer": "adamw",
    "lr_scheduler": "cosine",
    "batch_size": 16,
    "eval_batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.001,
    "min_learning_rate": 0.00005,
    "weight_decay": 0.01,
    "warmup_epochs": 1,
    "gradient_clip_val": 0.1,
    "val_fraction": 0.1,
    "seed": 42,
    "train": False,
    "evaluate_only": False,
    "device": "cpu",
}

LIMITATIONS: tuple[str, ...] = (
    "Precomputed PLM vector interface: raw FASTA ESM-2 650M token embedding extraction is not run "
    "inside hifinn.run; supply pickle-free per-residue (L, D) or pooled (D,) vectors in NPZ/safetensors.",
    "Pickle-free policy: upstream PyTorch Lightning .ckpt files and torch.save .pt embedding folders "
    "rely on Python pickle and are rejected; convert checkpoints to .safetensors or projector_weights.npz "
    "and lookup/query vectors to allow_pickle=False .npz or .safetensors.",
    "Exact flat search replaces optional FAISS binary indices: cosine/L2 retrieval is computed exactly "
    "via matrix inner products / norms in NumPy (equivalent to FAISS IndexFlatIP / IndexFlatL2, "
    "with deterministic index-order tie breaking and O(N_lookup * N_query * d) compute).",
    "Proprietary lookup data unavailable: Basecamp Research's ~2.09M Nagoya-compliant metagenomic "
    "knowledge-graph sequences used to supplement Swiss-Prot in Figures 5-7 are closed-source.",
    "Paper vs. upstream config discrepancies: Ayres et al. (2025) STAR Methods report batch_size=16, "
    "lr=1e-3, AdamW defaults, and dark-matter distance_cutoff=0.38, whereas overlap_loss_config.yaml "
    "and annotate.yaml set batch_size=8, lr=1e-4, weight_decay=0.1, and distance_cutoff=1.0; all are "
    "configurable in params.",
    "Single-neighbor (k=1) confidence degeneracy: for k=1, Eq. (6) assigns confidence 1.0 to every EC "
    "label carried by the nearest neighbor regardless of distance, so distance_cutoff must govern refusal.",
)


# ---------------------------------------------------------------------------
# EC identifier normalization & hierarchical overlap coefficient
# ---------------------------------------------------------------------------


def normalize_ec_number(raw: str) -> str:
    """Normalize an EC label (e.g. ``'EC:2.3.2.27'`` or ``'2.3.2.27'``) and validate format."""
    if not isinstance(raw, str):
        raise ValueError(f"EC label must be a string, got {type(raw).__name__}")
    s = raw.strip()
    if not s:
        raise ValueError("Empty EC label")
    if s.upper().startswith("EC:"):
        s = s[3:].strip()
    elif s.upper().startswith("EC "):
        s = s[3:].strip()
    parts = s.split(".")
    if len(parts) < 1 or len(parts) > 4:
        raise ValueError(f"Invalid EC number {raw!r}: expected 1 to 4 dot-separated levels")
    cleaned: list[str] = []
    for p in parts:
        tok = p.strip()
        if not tok:
            raise ValueError(f"Invalid empty level in EC number {raw!r}")
        if tok != "-":
            # Allow standard digits and preliminary BRENDA/UniProt 'n1', 'B1' serial numbers
            body = tok[1:] if (len(tok) > 1 and tok[0].isalpha()) else tok
            if not body.isdigit():
                raise ValueError(f"Invalid EC level {tok!r} in {raw!r}")
        cleaned.append(tok)
    return ".".join(cleaned)


def ec_hierarchy_prefixes(ec_labels: Sequence[str] | str) -> frozenset[str]:
    """Expand one or more EC strings into their hierarchical prefix set (Ayres 2025 Fig. 2).

    Trailing wildcard dashes ``'-'`` are omitted from deeper levels so ``'2.3.2.-'`` yields
    ``{'2.', '2.3.', '2.3.2.'}`` while ``'2.3.2.27'`` yields
    ``{'2.', '2.3.', '2.3.2.', '2.3.2.27.'}``, matching upstream ``convert_ec_string_to_list``.
    """
    items = [ec_labels] if isinstance(ec_labels, str) else list(ec_labels)
    if not items:
        raise ValueError("Each training/lookup protein must carry at least one EC annotation")
    prefixes: set[str] = set()
    for raw in items:
        norm = normalize_ec_number(raw)
        parts = [p for p in norm.split(".") if p != "-"]
        if not parts:
            raise ValueError(f"EC annotation {raw!r} contains no concrete hierarchy level")
        for depth in range(len(parts)):
            prefixes.add(".".join(parts[: depth + 1]) + ".")
    return frozenset(prefixes)


def overlap_coefficient(
    labels_a: Sequence[str] | frozenset[str],
    labels_b: Sequence[str] | frozenset[str],
    *,
    already_expanded: bool = False,
) -> float:
    """Szymkiewicz-Simpson overlap coefficient ``|A cap B| / min(|A|, |B|)`` (Paper Eq. 2)."""
    set_a = set(labels_a) if already_expanded else set(ec_hierarchy_prefixes(list(labels_a)))
    set_b = set(labels_b) if already_expanded else set(ec_hierarchy_prefixes(list(labels_b)))
    if not set_a or not set_b:
        raise ValueError("Overlap coefficient requires non-empty label sets")
    denom = min(len(set_a), len(set_b))
    return float(len(set_a.intersection(set_b)) / denom)


def pairwise_overlap_matrix(label_sets: Sequence[Sequence[str]]) -> np.ndarray:
    """Compute symmetric ``(B, B)`` float32 matrix of hierarchical EC overlap coefficients."""
    n = len(label_sets)
    if n == 0:
        raise ValueError("label_sets must be non-empty")
    expanded = [ec_hierarchy_prefixes(lbls) for lbls in label_sets]
    mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        si = expanded[i]
        len_i = len(si)
        for j in range(i + 1, n):
            sj = expanded[j]
            val = float(len(si.intersection(sj)) / min(len_i, len(sj)))
            mat[i, j] = val
            mat[j, i] = val
    return mat


def hierarchical_overlap_loss(
    embeddings: torch.Tensor,
    label_sets: Sequence[Sequence[str]] | torch.Tensor,
    *,
    clip_cosine: bool = True,
) -> torch.Tensor:
    """Pairwise hierarchical overlap MSE loss (Paper Eq. 1-2 & upstream ``OverlapLoss``).

    Parameters
    ----------
    embeddings:
        Float tensor of shape ``(B, D)`` with ``B >= 2``.
    label_sets:
        Either a sequence of ``B`` EC string lists or a precomputed ``(B, B)`` overlap tensor.
    clip_cosine:
        When ``True`` (upstream ``losses/losses.py:OverlapLoss``), clips pairwise cosine
        similarities to ``[0, 1]`` before taking MSE against the non-negative overlap coefficient.
        When ``False``, uses unclipped cosine similarities as written in Paper Eq. (1).
    """
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError(f"Expected 2D embeddings with batch size >= 2, got shape {tuple(embeddings.shape)}")
    bsz = embeddings.shape[0]
    normed = F.normalize(embeddings, p=2, dim=-1, eps=1e-6)
    cosines = normed @ normed.T

    if isinstance(label_sets, torch.Tensor):
        if label_sets.shape != (bsz, bsz):
            raise ValueError(f"Overlap target tensor shape {tuple(label_sets.shape)} != ({bsz}, {bsz})")
        targets = label_sets.to(device=embeddings.device, dtype=embeddings.dtype)
    else:
        if len(label_sets) != bsz:
            raise ValueError(f"Expected {bsz} label sets, got {len(label_sets)}")
        targets = torch.as_tensor(
            pairwise_overlap_matrix(label_sets),
            device=embeddings.device,
            dtype=embeddings.dtype,
        )

    tril_r, tril_c = torch.tril_indices(bsz, bsz, offset=-1, device=embeddings.device)
    pair_cos = cosines[tril_r, tril_c]
    if clip_cosine:
        pair_cos = torch.clamp(pair_cos, 0.0, 1.0)
    pair_tgt = targets[tril_r, tril_c]
    return F.mse_loss(pair_cos, pair_tgt, reduction="mean")


# ---------------------------------------------------------------------------
# HiFi-NN neural projection architecture (RoPE Transformer + LayerNorm MLP)
# ---------------------------------------------------------------------------


def _erf_gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact Gaussian Error Linear Unit matching ESM-2 / HiFi-NN ``gelu``."""
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class RotaryPositionEmbedding(nn.Module):
    """RoFormer rotary position embeddings matching ESM-2 / HiFi-NN head rotation."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"RotaryPositionEmbedding requires an even head_dim >= 2, got {head_dim}")
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate ``q`` and ``k`` of shape ``(B * H, L, head_dim)``."""
        seq_len = k.shape[-2]
        positions = torch.arange(seq_len, device=k.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).to(dtype=q.dtype)
        sin = emb.sin().unsqueeze(0).to(dtype=q.dtype)
        q_rot = (q * cos[:, : q.shape[-2], :]) + (self._rotate_half(q) * sin[:, : q.shape[-2], :])
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and ``-1e4`` padding mask matching HiFi-NN."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if embed_dim < 1 or num_heads < 1 or embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be a positive multiple of attention_heads ({num_heads})"
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim = embed_dim // attention_heads, got {self.head_dim}"
            )
        self.scaling = self.head_dim**-0.5

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.rot_emb = RotaryPositionEmbedding(self.head_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        gain = 1.0 / math.sqrt(2.0)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=gain)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=gain)
        nn.init.xavier_uniform_(self.q_proj.weight, gain=gain)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_tbc: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply self-attention to ``x_tbc`` of shape ``(L, B, D)`` with bool mask ``(B, L)``."""
        seq_len, bsz, dim = x_tbc.shape
        q = self.q_proj(x_tbc) * self.scaling
        k = self.k_proj(x_tbc)
        v = self.v_proj(x_tbc)

        q = q.contiguous().view(seq_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.contiguous().view(seq_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.contiguous().view(seq_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)

        q, k = self.rot_emb(q, k)
        attn_scores = torch.bmm(q, k.transpose(1, 2))

        if key_padding_mask is not None:
            attn_scores = attn_scores.view(bsz, self.num_heads, seq_len, seq_len)
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.to(torch.bool).unsqueeze(1).unsqueeze(2),
                -1.0e4,
            )
            attn_scores = attn_scores.view(bsz * self.num_heads, seq_len, seq_len)

        attn_probs = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(dtype=x_tbc.dtype)
        context = torch.bmm(attn_probs, v)
        context = context.transpose(0, 1).contiguous().view(seq_len, bsz, dim)
        out = self.out_proj(context)
        mean_attn = attn_probs.view(bsz, self.num_heads, seq_len, seq_len).mean(dim=1)
        return out, mean_attn


class ResidueTransformerBlock(nn.Module):
    """Single pre-LayerNorm ESM-2 style Transformer block used by HiFi-NN."""

    def __init__(self, embed_dim: int = 1280, ffn_embed_dim: int = 5120, attention_heads: int = 20) -> None:
        super().__init__()
        if ffn_embed_dim < 1:
            raise ValueError(f"ffn_embed_dim must be >= 1, got {ffn_embed_dim}")
        self.self_attn = RoPESelfAttention(embed_dim, attention_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x_tbc: torch.Tensor,
        self_attn_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x_tbc
        h = self.self_attn_layer_norm(x_tbc)
        h, attn = self.self_attn(h, key_padding_mask=self_attn_padding_mask)
        x_tbc = residual + h

        residual = x_tbc
        h = self.final_layer_norm(x_tbc)
        h = self.fc2(_erf_gelu(self.fc1(h)))
        return residual + h, attn


class HiFiNNProjector(nn.Module):
    """HiFi-NN projection network mapping PLM residue or pooled embeddings to EC metric space.

    State-dict parameter names (``per_residue_attention.*``, ``emb_layer_norm.*``, ``fc1.*``,
    ``ln1.*``, ``fc2.*``) align 1-to-1 with upstream ``HifinnLayerNormResiduePL`` so released
    weights converted to ``.safetensors`` or ``.npz`` load without key renaming.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 1280,
        attention_heads: int = 20,
        ffn_embed_dim: int = 5120,
        hidden_dim: int = 1024,
        output_dim: int = 512,
        per_residue: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim < 1 or hidden_dim < 1 or output_dim < 1:
            raise ValueError("embed_dim, hidden_dim, and output_dim must all be >= 1")
        self.embed_dim = int(embed_dim)
        self.attention_heads = int(attention_heads)
        self.ffn_embed_dim = int(ffn_embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.per_residue = bool(per_residue)
        self.normalize = bool(normalize)

        if self.per_residue:
            self.per_residue_attention: ResidueTransformerBlock | None = ResidueTransformerBlock(
                embed_dim=self.embed_dim,
                ffn_embed_dim=self.ffn_embed_dim,
                attention_heads=self.attention_heads,
            )
            self.emb_layer_norm: nn.LayerNorm | None = nn.LayerNorm(self.embed_dim)
        else:
            self.per_residue_attention = None
            self.emb_layer_norm = None

        self.fc1 = nn.Linear(self.embed_dim, self.hidden_dim)
        self.ln1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        *,
        upstream_batch_transpose_bug: bool = False,
    ) -> torch.Tensor:
        """Project residue embeddings ``(B, L, D)`` or pooled embeddings ``(B, D)`` to ``(B, output_dim)``.

        Parameters
        ----------
        x:
            ``(B, L, D)`` when ``per_residue=True`` or ``(B, D)`` when ``per_residue=False`` (if a 3D
            tensor is passed when ``per_residue=False``, masked mean pooling is applied first).
        padding_mask:
            Boolean mask of shape ``(B, L)`` where ``True`` marks padded positions. When ``None`` on
            3D input, positions whose vector sum equals ``0.0`` (i.e. zero-padded rows) are masked.
        upstream_batch_transpose_bug:
            Upstream ``HifinnLayerNormResiduePL.forward`` uses ``X.reshape(seq_len, b_size, dim)``
            instead of ``X.transpose(0, 1)``, which scrambles batches whenever ``B > 1`` and ``L > 1``
            (upstream ``embed_sequence`` runs ``B = 1``, where ``reshape`` and ``transpose`` coincide).
            This flag defaults to ``False`` (mathematically sound ``transpose(0, 1)``).
        """
        if self.per_residue:
            if x.ndim != 3 or x.shape[2] != self.embed_dim:
                raise ValueError(
                    f"Expected 3D residue embeddings (B, L, {self.embed_dim}), got {tuple(x.shape)}"
                )
            bsz, seq_len, dim = x.shape
            if seq_len < 1:
                raise ValueError("Residue sequence length L must be >= 1")
            if padding_mask is None:
                pad_mask = x.abs().sum(dim=-1).eq(0.0)
            else:
                if padding_mask.shape != (bsz, seq_len):
                    raise ValueError(f"padding_mask shape {tuple(padding_mask.shape)} != ({bsz}, {seq_len})")
                pad_mask = padding_mask.to(device=x.device, dtype=torch.bool)

            valid_counts = (~pad_mask).sum(dim=1, keepdim=True)
            if bool((valid_counts == 0).any()):
                raise ValueError("At least one protein sequence consists entirely of padded positions")

            valid_f = (~pad_mask).unsqueeze(-1).to(dtype=x.dtype)
            x_masked = x * valid_f
            assert self.per_residue_attention is not None and self.emb_layer_norm is not None
            if upstream_batch_transpose_bug:
                x_tbc = x_masked.reshape(seq_len, bsz, dim)
                h_tbc, _ = self.per_residue_attention(x_tbc, self_attn_padding_mask=pad_mask)
                h_tbc = self.emb_layer_norm(h_tbc)
                h_bld = h_tbc.reshape(bsz, seq_len, dim)
            else:
                x_tbc = x_masked.transpose(0, 1).contiguous()
                h_tbc, _ = self.per_residue_attention(x_tbc, self_attn_padding_mask=pad_mask)
                h_tbc = self.emb_layer_norm(h_tbc)
                h_bld = h_tbc.transpose(0, 1).contiguous()

            pooled = (h_bld * valid_f).sum(dim=1) / valid_counts.to(dtype=x.dtype)
        else:
            if x.ndim == 3 and x.shape[2] == self.embed_dim:
                pad_mask = (
                    x.abs().sum(dim=-1).eq(0.0)
                    if padding_mask is None
                    else padding_mask.to(device=x.device, dtype=torch.bool)
                )
                valid_counts = (~pad_mask).sum(dim=1, keepdim=True)
                if bool((valid_counts == 0).any()):
                    raise ValueError("At least one protein sequence consists entirely of padded positions")
                valid_f = (~pad_mask).unsqueeze(-1).to(dtype=x.dtype)
                pooled = (x * valid_f).sum(dim=1) / valid_counts.to(dtype=x.dtype)
            elif x.ndim == 2 and x.shape[1] == self.embed_dim:
                pooled = x
            else:
                raise ValueError(f"Expected 2D pooled embeddings (B, {self.embed_dim}), got {tuple(x.shape)}")

        h = self.fc1(pooled)
        h = self.ln1(h)
        h = _erf_gelu(h)
        out = self.fc2(h)
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1, eps=1e-12)
        return out


# ---------------------------------------------------------------------------
# Pickle-free projector serialization (.npz & .safetensors)
# ---------------------------------------------------------------------------


def save_projector_npz(projector: HiFiNNProjector, path: str | Path) -> Path:
    """Save ``HiFiNNProjector`` architecture metadata and weights to an ``allow_pickle=False`` NPZ."""
    dest = Path(path)
    arrays: dict[str, np.ndarray] = {
        "arch_ints": np.asarray(
            [
                projector.embed_dim,
                projector.attention_heads,
                projector.ffn_embed_dim,
                projector.hidden_dim,
                projector.output_dim,
                int(projector.per_residue),
                int(projector.normalize),
            ],
            dtype=np.int64,
        )
    }
    for name, tensor in projector.state_dict().items():
        arrays[f"param.{name}"] = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, **arrays)
    return dest


def _clean_state_key(key: str) -> str:
    for prefix in ("param.", "state_dict.", "model.", "module."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


@torch.no_grad()
def load_projector_weights(
    path: str | Path,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> HiFiNNProjector:
    """Load a ``HiFiNNProjector`` from pickle-free ``.npz`` or ``.safetensors`` weights."""
    weight_path = Path(path)
    suffix = weight_path.suffix.lower()
    if suffix in (".ckpt", ".pt", ".pth", ".pkl", ".pickle"):
        raise ValueError(
            f"Refusing pickled checkpoint {weight_path.name}; convert weights to .safetensors or "
            "allow_pickle=False .npz"
        )

    raw_tensors: dict[str, np.ndarray] = {}
    arch_override: dict[str, Any] = {}

    if suffix == ".npz":
        with np.load(weight_path, allow_pickle=False) as z:
            if "arch_ints" in z:
                vals = [int(v) for v in z["arch_ints"].tolist()]
                if len(vals) != 7:
                    raise ValueError(f"Expected 7 values in arch_ints of {weight_path}, got {len(vals)}")
                arch_override = {
                    "embed_dim": vals[0],
                    "attention_heads": vals[1],
                    "ffn_embed_dim": vals[2],
                    "hidden_dim": vals[3],
                    "output_dim": vals[4],
                    "per_residue": bool(vals[5]),
                    "normalize": bool(vals[6]),
                }
            for k in z.files:
                if k == "arch_ints":
                    continue
                raw_tensors[_clean_state_key(k)] = np.asarray(z[k])
    elif suffix == ".safetensors":
        from safetensors.numpy import load_file

        loaded = load_file(str(weight_path))
        for k, arr in loaded.items():
            raw_tensors[_clean_state_key(k)] = np.asarray(arr)
    else:
        raise ValueError(
            f"Unsupported weight file extension {suffix!r} for {weight_path}; expected .npz or .safetensors"
        )

    if not raw_tensors:
        raise ValueError(f"No model parameters found in {weight_path}")

    has_attn = any(k.startswith("per_residue_attention.") for k in raw_tensors)
    params = dict(DEFAULT_PARAMS)
    if cfg:
        params.update(cfg)
    if not arch_override:
        # Infer dimensions directly from tensor shapes when loading a bare state_dict
        if "fc1.weight" in raw_tensors:
            fc1_w = raw_tensors["fc1.weight"]
            if fc1_w.ndim == 2:
                params["hidden_dim"], params["embed_dim"] = int(fc1_w.shape[0]), int(fc1_w.shape[1])
        if "fc2.weight" in raw_tensors:
            fc2_w = raw_tensors["fc2.weight"]
            if fc2_w.ndim == 2:
                params["output_dim"] = int(fc2_w.shape[0])
        if "per_residue_attention.fc1.weight" in raw_tensors:
            ffn_w = raw_tensors["per_residue_attention.fc1.weight"]
            if ffn_w.ndim == 2:
                params["ffn_embed_dim"] = int(ffn_w.shape[0])
        params["per_residue"] = has_attn
    else:
        params.update(arch_override)

    projector = HiFiNNProjector(
        embed_dim=int(params["embed_dim"]),
        attention_heads=int(params["attention_heads"]),
        ffn_embed_dim=int(params["ffn_embed_dim"]),
        hidden_dim=int(params["hidden_dim"]),
        output_dim=int(params["output_dim"]),
        per_residue=bool(params["per_residue"]),
        normalize=bool(params["normalize"]),
    )

    state = projector.state_dict()
    missing = sorted(set(state.keys()) - set(raw_tensors.keys()))
    unexpected = sorted(
        k for k in (set(raw_tensors.keys()) - set(state.keys())) if not k.endswith("inv_freq")
    )
    if missing or unexpected:
        raise ValueError(
            f"Parameter mismatch in {weight_path}: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    for key, target in state.items():
        arr = raw_tensors[key]
        if arr.shape != tuple(target.shape):
            raise ValueError(
                f"Shape mismatch for parameter {key!r}: {arr.shape} vs expected {tuple(target.shape)}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in parameter {key!r} of {weight_path}")
        target.copy_(torch.as_tensor(arr, dtype=target.dtype))

    projector.eval()
    return projector


# ---------------------------------------------------------------------------
# Vector representation containers & batched inference / training
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingCollection:
    """Validated protein sequence embeddings (either variable-length residue or fixed-width 2D)."""

    ids: tuple[str, ...]
    kind: str  # "residue" or "vector"
    dim: int
    vectors: np.ndarray | None = None  # (N, D) float32 when kind == "vector"
    residues: tuple[np.ndarray, ...] | None = (
        None  # N arrays of shape (L_i, D) float32 when kind == "residue"
    )

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, indices: Sequence[int] | np.ndarray) -> EmbeddingCollection:
        idx = [int(i) for i in indices]
        sub_ids = tuple(self.ids[i] for i in idx)
        if self.kind == "vector":
            assert self.vectors is not None
            return EmbeddingCollection(
                ids=sub_ids,
                kind="vector",
                dim=self.dim,
                vectors=self.vectors[idx],
            )
        assert self.residues is not None
        return EmbeddingCollection(
            ids=sub_ids,
            kind="residue",
            dim=self.dim,
            residues=tuple(self.residues[i] for i in idx),
        )


def _validate_ids(raw_ids: Sequence[Any], context: str) -> tuple[str, ...]:
    ids = tuple(str(x).strip() for x in raw_ids)
    if not ids:
        raise ValueError(f"{context}: protein ID list must be non-empty")
    if any(not pid for pid in ids):
        raise ValueError(f"{context}: empty protein ID encountered")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{context}: duplicate protein IDs are not allowed")
    return ids


def _collate_residue_batch(
    sequences: Sequence[np.ndarray],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad variable-length ``(L_i, D)`` arrays to ``(B, L_max, D)`` with explicit bool pad mask."""
    bsz = len(sequences)
    max_len = max(seq.shape[0] for seq in sequences)
    dim = sequences[0].shape[1]
    padded = np.zeros((bsz, max_len, dim), dtype=np.float32)
    mask = np.ones((bsz, max_len), dtype=bool)
    for row, seq in enumerate(sequences):
        length = seq.shape[0]
        padded[row, :length, :] = seq
        mask[row, :length] = False
    return (
        torch.as_tensor(padded, dtype=torch.float32, device=device),
        torch.as_tensor(mask, dtype=torch.bool, device=device),
    )


@torch.no_grad()
def project_embeddings(
    projector: HiFiNNProjector,
    collection: EmbeddingCollection,
    *,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """Project an ``EmbeddingCollection`` through ``HiFiNNProjector`` into ``(N, output_dim)`` float32."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if collection.dim != projector.embed_dim:
        raise ValueError(
            f"Input embedding dim {collection.dim} does not match projector embed_dim {projector.embed_dim}"
        )
    if projector.per_residue and collection.kind != "residue":
        raise ValueError(
            "Projector has per_residue=True (expects per-residue (L, D) embeddings), "
            "but 2D pooled vectors were supplied. Set per_residue=False for mean-pooled vectors."
        )

    dev = torch.device(device)
    projector = projector.to(dev)
    projector.eval()
    n = len(collection)
    out = np.empty((n, projector.output_dim), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        if collection.kind == "residue":
            assert collection.residues is not None
            xb, mask_b = _collate_residue_batch(collection.residues[start:end], dev)
            proj = projector(xb, padding_mask=mask_b)
        else:
            assert collection.vectors is not None
            xb = torch.as_tensor(collection.vectors[start:end], dtype=torch.float32, device=dev)
            proj = projector(xb)
        out[start:end] = proj.cpu().numpy().astype(np.float32, copy=False)
    return out


def fit_hifinn(
    projector: HiFiNNProjector,
    train_embeddings: EmbeddingCollection,
    train_ec_labels: Sequence[Sequence[str]],
    *,
    val_embeddings: EmbeddingCollection | None = None,
    val_ec_labels: Sequence[Sequence[str]] | None = None,
    epochs: int = 50,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 5e-5,
    weight_decay: float = 1e-2,
    warmup_epochs: int = 1,
    optimizer_name: str = "adamw",
    lr_scheduler: str = "cosine",
    gradient_clip_val: float = 0.1,
    clip_cosine: bool = True,
    val_fraction: float = 0.1,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train ``HiFiNNProjector`` with AdamW, linear warmup + cosine decay, and hierarchical overlap MSE."""
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 2:
        raise ValueError("Contrastive pairwise overlap loss requires batch_size >= 2")
    if learning_rate <= 0.0 or min_learning_rate < 0.0 or min_learning_rate > learning_rate:
        raise ValueError("Require 0 <= min_learning_rate <= learning_rate and learning_rate > 0")
    if len(train_embeddings) != len(train_ec_labels):
        raise ValueError("train_embeddings and train_ec_labels must have equal length")
    if len(train_embeddings) < 2:
        raise ValueError("Need at least 2 training proteins for pairwise overlap loss")

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    # Precompute full hierarchical EC prefix sets and validate every training annotation upfront
    tr_labels = [tuple(normalize_ec_number(ec) for ec in row) for row in train_ec_labels]
    for row in tr_labels:
        ec_hierarchy_prefixes(row)

    if val_embeddings is not None and val_ec_labels is not None:
        if len(val_embeddings) != len(val_ec_labels) or len(val_embeddings) < 2:
            raise ValueError("Validation set must contain at least 2 aligned proteins when supplied")
        v_emb = val_embeddings
        v_labels = [tuple(normalize_ec_number(ec) for ec in row) for row in val_ec_labels]
        for row in v_labels:
            ec_hierarchy_prefixes(row)
        tr_emb = train_embeddings
    elif len(train_embeddings) >= 6 and 0.0 < val_fraction < 1.0:
        n_total = len(train_embeddings)
        n_val = max(2, int(round(n_total * float(val_fraction))))
        n_val = min(n_val, n_total - 2)
        perm = rng.permutation(n_total)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        tr_emb = train_embeddings.subset(tr_idx)
        tr_labels = [tr_labels[int(i)] for i in tr_idx]
        v_emb = train_embeddings.subset(val_idx)
        v_labels = [train_ec_labels[int(i)] for i in val_idx]
    else:
        tr_emb = train_embeddings
        v_emb = train_embeddings
        v_labels = list(tr_labels)

    dev = torch.device(device)
    projector = projector.to(dev)
    opt_key = optimizer_name.lower()
    if opt_key == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            projector.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
    elif opt_key == "adam":
        optimizer = torch.optim.Adam(
            projector.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
    elif opt_key == "sgd":
        optimizer = torch.optim.SGD(
            projector.parameters(),
            lr=float(learning_rate),
            momentum=0.9,
            weight_decay=float(weight_decay),
        )
    else:
        raise ValueError(f"Unsupported HiFi-NN optimizer {optimizer_name!r}; expected one of {HIFINN_OPTIMIZERS}")

    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    if lr_scheduler == "cosine":
        warmup = max(0, min(int(warmup_epochs), int(epochs) - 1))
        if warmup > 0:
            sched_warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.5, total_iters=warmup)
            sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, int(epochs) - warmup),
                eta_min=float(min_learning_rate),
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[sched_warm, sched_cos],
                milestones=[warmup],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, int(epochs)),
                eta_min=float(min_learning_rate),
            )
    elif lr_scheduler != "none":
        raise ValueError(f"Unsupported lr_scheduler {lr_scheduler!r}; expected one of {HIFINN_SCHEDULERS}")

    def _batch_forward(coll: EmbeddingCollection, batch_indices: Sequence[int]) -> torch.Tensor:
        if coll.kind == "residue":
            assert coll.residues is not None
            xb, mask_b = _collate_residue_batch([coll.residues[i] for i in batch_indices], dev)
            return projector(xb, padding_mask=mask_b)
        assert coll.vectors is not None
        xb = torch.as_tensor(coll.vectors[list(batch_indices)], dtype=torch.float32, device=dev)
        return projector(xb)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(projector.state_dict())
    initial_train_loss: float | None = None
    final_train_loss = 0.0
    n_tr = len(tr_emb)
    eff_bs = min(int(batch_size), n_tr)

    for epoch in range(1, int(epochs) + 1):
        projector.train()
        order = rng.permutation(n_tr).tolist()
        epoch_loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_tr, eff_bs):
            b_idx = order[start : start + eff_bs]
            if len(b_idx) < 2:
                # Drop singleton trailing batch (matches upstream DataLoader drop_last=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            z = _batch_forward(tr_emb, b_idx)
            b_lbls = [tr_labels[i] for i in b_idx]
            loss = hierarchical_overlap_loss(z, b_lbls, clip_cosine=clip_cosine)
            loss.backward()
            if gradient_clip_val > 0.0:
                nn.utils.clip_grad_norm_(projector.parameters(), max_norm=float(gradient_clip_val))
            optimizer.step()
            epoch_loss_sum += float(loss.item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()
        final_train_loss = epoch_loss_sum / max(n_batches, 1)
        if initial_train_loss is None:
            initial_train_loss = final_train_loss

        projector.eval()
        val_loss_sum = 0.0
        val_batches = 0
        n_v = len(v_emb)
        v_bs = min(max(eff_bs, 2), n_v)
        with torch.no_grad():
            for start in range(0, n_v, v_bs):
                end = min(n_v, start + v_bs)
                if end - start < 2:
                    if n_v >= 2:
                        start = n_v - 2
                    else:
                        continue
                b_idx = list(range(start, end))
                zv = _batch_forward(v_emb, b_idx)
                v_loss = hierarchical_overlap_loss(zv, [v_labels[i] for i in b_idx], clip_cosine=clip_cosine)
                val_loss_sum += float(v_loss.item())
                val_batches += 1
        val_loss = val_loss_sum / max(val_batches, 1)
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(projector.state_dict())

    projector.load_state_dict(best_state)
    projector.eval()
    return {
        "epochs_ran": int(epochs),
        "best_epoch": int(best_epoch),
        "initial_train_loss": float(initial_train_loss if initial_train_loss is not None else 0.0),
        "final_train_loss": float(final_train_loss),
        "best_val_loss": float(best_val_loss),
        "train_proteins": int(n_tr),
        "val_proteins": int(len(v_emb)),
        "device": str(dev),
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Exact k-NN search & local-density softmax confidence scoring (Eq. 6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HiFiNNLookupResult:
    """Complete HiFi-NN k-NN retrieval, confidence, distance, and thresholded call output."""

    query_ids: tuple[str, ...]
    terms: tuple[str, ...]
    neighbor_indices: np.ndarray  # (Q, k_eff) int64
    neighbor_distances: np.ndarray  # (Q, k_eff) float32
    closest_hit_distances: np.ndarray  # (Q,) float32
    raw_confidences: sp.csr_matrix  # (Q, M) float32 unfiltered Eq. 6 probabilities
    min_distances: sp.csr_matrix  # (Q, M) float32 minimum distance per retrieved EC
    filtered_scores: sp.csr_matrix  # (Q, M) float32 confidences surviving distance_cutoff
    binary_calls: sp.csr_matrix  # (Q, M) uint8 calls surviving distance_cutoff & confidence_threshold
    refused_by_distance: np.ndarray  # (Q,) bool: query had neighbors, all >= distance_cutoff
    annotations: dict[str, dict[str, dict[str, float]]]


def exact_knn_search(
    queries: np.ndarray,
    lookup: np.ndarray,
    *,
    k: int = 20,
    metric: str = "cosine",
    query_ids: Sequence[str] | None = None,
    lookup_ids: Sequence[str] | None = None,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact flat top-``k`` nearest neighbor search matching FAISS ``IndexFlatIP`` / ``IndexFlatL2``.

    For ``metric="cosine"``, both ``queries`` and ``lookup`` are L2-normalized and cosine distance
    ``d(t, x) = 1 - cos(t, x)`` is returned (matching ``annotators/nearest_neighbours.py``).
    For ``metric="l2"``, squared Euclidean distance ``||t - x||_2^2`` is returned (matching FAISS
    ``IndexFlatL2.search``). Ties are broken deterministically by smaller lookup row index.
    """
    q_arr = np.asarray(queries, dtype=np.float32)
    l_arr = np.asarray(lookup, dtype=np.float32)
    if q_arr.ndim != 2 or l_arr.ndim != 2:
        raise ValueError(f"queries and lookup must be 2D arrays, got {q_arr.shape} and {l_arr.shape}")
    if q_arr.shape[0] == 0 or l_arr.shape[0] == 0:
        raise ValueError("queries and lookup must both contain at least 1 row")
    if q_arr.shape[1] != l_arr.shape[1]:
        raise ValueError(f"Vector dimension mismatch: queries={q_arr.shape[1]} vs lookup={l_arr.shape[1]}")
    if not np.isfinite(q_arr).all() or not np.isfinite(l_arr).all():
        raise ValueError("Non-finite values in query or lookup vectors")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    metric_key = metric.strip().lower()
    if metric_key not in ("cosine", "l2"):
        raise ValueError(f"Unsupported metric {metric!r}; expected 'cosine' or 'l2'")

    n_l = l_arr.shape[0]
    if exclude_self:
        if query_ids is None or lookup_ids is None:
            raise ValueError("exclude_self=True requires query_ids and lookup_ids")
        if n_l <= 1 and any(qid in set(lookup_ids) for qid in query_ids):
            raise ValueError("exclude_self=True leaves 0 available lookup neighbors")

    max_avail = (n_l - 1) if (exclude_self and query_ids is not None and lookup_ids is not None) else n_l
    k_eff = min(int(k), max(1, max_avail))

    if metric_key == "cosine":
        q_norms = np.linalg.norm(q_arr, axis=1, keepdims=True)
        l_norms = np.linalg.norm(l_arr, axis=1, keepdims=True)
        if np.any(q_norms <= 1e-12) or np.any(l_norms <= 1e-12):
            raise ValueError("Cosine retrieval cannot index zero-norm embedding vectors")
        q_unit = q_arr / q_norms
        l_unit = l_arr / l_norms
        # Compute 1 - cosine similarity in float64 to avoid negative -1e-7 rounding jitter
        sims = np.clip(q_unit.astype(np.float64) @ l_unit.astype(np.float64).T, -1.0, 1.0)
        dist_mat = 1.0 - sims
    else:
        q64 = q_arr.astype(np.float64)
        l64 = l_arr.astype(np.float64)
        q_sq = np.sum(q64 * q64, axis=1, keepdims=True)
        l_sq = np.sum(l64 * l64, axis=1, keepdims=True).T
        dist_mat = np.maximum(q_sq + l_sq - 2.0 * (q64 @ l64.T), 0.0)

    if exclude_self and query_ids is not None and lookup_ids is not None:
        lookup_pos = {str(lid): idx for idx, lid in enumerate(lookup_ids)}
        for q_row, qid in enumerate(query_ids):
            hit_col = lookup_pos.get(str(qid))
            if hit_col is not None:
                dist_mat[q_row, hit_col] = np.inf

    # Deterministic tie-breaking by ascending lookup index via stable mergesort
    col_grid = np.broadcast_to(np.arange(n_l, dtype=np.int64), dist_mat.shape)
    order = np.lexsort((col_grid, dist_mat), axis=1)[:, :k_eff]
    top_dists = np.take_along_axis(dist_mat, order, axis=1).astype(np.float32)
    return top_dists, order.astype(np.int64)


def knn_annotate(
    queries: np.ndarray,
    query_ids: Sequence[str],
    lookup: np.ndarray,
    lookup_ids: Sequence[str],
    lookup_ec_labels: Sequence[Sequence[str]],
    *,
    terms: Sequence[str] | None = None,
    k: int = 20,
    metric: str = "cosine",
    temperature: float = 0.001,
    distance_cutoff: float | None = 0.38,
    confidence_threshold: float = 0.5,
    exclude_self: bool = False,
) -> HiFiNNLookupResult:
    """Annotate query vectors via HiFi-NN k-NN lookup, softmax density confidence, and distance filtering.

    Implements Ayres et al. (2025) Equation (6):
        p_{t, l} = sum_{x in N_k(t), l in Y(x)} exp(-d(t, x) / T) / sum_{x in N_k(t)} exp(-d(t, x) / T)
    with shift-invariant exponentiation ``exp(-(d - d_min) / T)`` so extreme distances never
    underflow ``0 / 0 -> NaN`` even at ``T = 0.001``.

    Filtering follows upstream ``annotators/nearest_neighbours.py:filter_by_distance``: an EC
    candidate ``l`` for query ``t`` is retained when ``d_min(t, l) < distance_cutoff`` (strict
    inequality matching ``if scores[1] < dist_cutoff:``). When ``distance_cutoff is None``, no
    distance filter is applied.
    """
    q_ids = _validate_ids(query_ids, "query_ids")
    l_ids = _validate_ids(lookup_ids, "lookup_ids")
    if len(queries) != len(q_ids):
        raise ValueError(f"queries row count {len(queries)} != len(query_ids) {len(q_ids)}")
    if len(lookup) != len(l_ids):
        raise ValueError(f"lookup row count {len(lookup)} != len(lookup_ids) {len(l_ids)}")
    if len(lookup_ec_labels) != len(l_ids):
        raise ValueError(f"lookup_ec_labels length {len(lookup_ec_labels)} != len(lookup_ids) {len(l_ids)}")
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature T must be > 0, got {temperature}")
    if distance_cutoff is not None and (not np.isfinite(distance_cutoff) or distance_cutoff < 0.0):
        raise ValueError(f"distance_cutoff must be None or non-negative finite, got {distance_cutoff}")
    if not np.isfinite(confidence_threshold) or not (0.0 <= confidence_threshold <= 1.0):
        raise ValueError(f"confidence_threshold must lie in [0, 1], got {confidence_threshold}")

    norm_lookup_labels: list[tuple[str, ...]] = []
    vocab_set: set[str] = set()
    for row_idx, raw_ecs in enumerate(lookup_ec_labels):
        dedup = tuple(dict.fromkeys(normalize_ec_number(ec) for ec in raw_ecs))
        if not dedup:
            raise ValueError(f"Lookup protein {l_ids[row_idx]!r} has no EC annotations")
        norm_lookup_labels.append(dedup)
        vocab_set.update(dedup)

    if terms is not None:
        term_tuple = tuple(normalize_ec_number(t) for t in terms)
        if len(set(term_tuple)) != len(term_tuple):
            raise ValueError("Duplicate EC terms in explicit vocabulary")
        missing_vocab = vocab_set - set(term_tuple)
        if missing_vocab:
            term_tuple = tuple([*term_tuple, *sorted(missing_vocab)])
    else:
        term_tuple = tuple(sorted(vocab_set))

    if not term_tuple:
        raise ValueError("EC term vocabulary must be non-empty")
    term_to_col = {t: idx for idx, t in enumerate(term_tuple)}

    neighbor_dists, neighbor_idx = exact_knn_search(
        queries,
        lookup,
        k=k,
        metric=metric,
        query_ids=q_ids,
        lookup_ids=l_ids,
        exclude_self=exclude_self,
    )

    n_q = len(q_ids)
    n_t = len(term_tuple)
    raw_r, raw_c, raw_v = [], [], []
    dist_r, dist_c, dist_v = [], [], []
    filt_r, filt_c, filt_v = [], [], []
    call_r, call_c, call_v = [], [], []

    refused = np.zeros(n_q, dtype=bool)
    annotations: dict[str, dict[str, dict[str, float]]] = {}
    temp = float(temperature)

    for q_row, qid in enumerate(q_ids):
        d_vec = neighbor_dists[q_row].astype(np.float64)
        idx_vec = neighbor_idx[q_row]
        # Shift by minimum neighbor distance d_0 so max weight is exp(0) = 1.0 (exact, underflow-free)
        d_shift = d_vec - float(d_vec.min())
        weights = np.exp(-d_shift / temp)
        weights /= float(weights.sum())

        prob_by_ec: dict[str, float] = defaultdict(float)
        mindist_by_ec: dict[str, float] = {}

        for rank, l_row in enumerate(idx_vec.tolist()):
            w_j = float(weights[rank])
            d_j = float(d_vec[rank])
            for ec in norm_lookup_labels[l_row]:
                prob_by_ec[ec] += w_j
                prev_d = mindist_by_ec.get(ec)
                if prev_d is None or d_j < prev_d:
                    mindist_by_ec[ec] = d_j

        q_ann: dict[str, dict[str, float]] = {}
        kept_any = False
        for ec in sorted(prob_by_ec.keys(), key=lambda x: term_to_col[x]):
            col = term_to_col[ec]
            conf = float(min(max(prob_by_ec[ec], 0.0), 1.0))
            min_d = float(mindist_by_ec[ec])
            raw_r.append(q_row)
            raw_c.append(col)
            raw_v.append(conf)
            dist_r.append(q_row)
            dist_c.append(col)
            dist_v.append(min_d)

            passes_dist = True if distance_cutoff is None else (min_d < float(distance_cutoff))
            if passes_dist:
                kept_any = True
                q_ann[ec] = {"conf": conf, "dist": min_d}
                if conf > 0.0:
                    filt_r.append(q_row)
                    filt_c.append(col)
                    filt_v.append(conf)
                if conf >= float(confidence_threshold):
                    call_r.append(q_row)
                    call_c.append(col)
                    call_v.append(1)

        if prob_by_ec and not kept_any:
            refused[q_row] = True
        annotations[qid] = q_ann

    shape = (n_q, n_t)
    raw_csr = sp.csr_matrix(
        (np.asarray(raw_v, dtype=np.float32), (raw_r, raw_c)), shape=shape, dtype=np.float32
    )
    dist_csr = sp.csr_matrix(
        (np.asarray(dist_v, dtype=np.float32), (dist_r, dist_c)), shape=shape, dtype=np.float32
    )
    filt_csr = sp.csr_matrix(
        (np.asarray(filt_v, dtype=np.float32), (filt_r, filt_c)), shape=shape, dtype=np.float32
    )
    call_csr = sp.csr_matrix(
        (np.asarray(call_v, dtype=np.uint8), (call_r, call_c)), shape=shape, dtype=np.uint8
    )

    return HiFiNNLookupResult(
        query_ids=q_ids,
        terms=term_tuple,
        neighbor_indices=neighbor_idx,
        neighbor_distances=neighbor_dists,
        closest_hit_distances=neighbor_dists[:, 0].copy(),
        raw_confidences=raw_csr,
        min_distances=dist_csr,
        filtered_scores=filt_csr,
        binary_calls=call_csr,
        refused_by_distance=refused,
        annotations=annotations,
    )


# ---------------------------------------------------------------------------
# Evaluation metrics (4th-level EC weighted, sample-average, micro, Fmax)
# ---------------------------------------------------------------------------


def evaluate_ec_predictions(
    scores: sp.spmatrix | np.ndarray,
    calls: sp.spmatrix | np.ndarray,
    truth: sp.spmatrix | np.ndarray,
) -> dict[str, float]:
    """Compute HiFi-NN paper EC metrics at the thresholded operating point plus continuous Fmax/AUPR.

    Reports:
    - ``weighted_precision``, ``weighted_recall``, ``weighted_f1``: support-weighted class averages
      matching Table 2 (Price-149 / CLEAN protocol, ``average='weighted'``).
    - ``sample_precision``, ``sample_recall``, ``sample_f1``: per-protein sample averages matching
      Figures 4, 9D, and 11 (``average='samples'``).
    - ``micro_precision``, ``micro_recall``, ``micro_f1``, ``macro_f1``.
    - ``fmax`` and ``pair_aupr`` over continuous filtered confidence scores via ``deepgolab.metrics``.
    """
    from .metrics import flat_fmax, pair_aupr
    from .types import ProteinTermMatrix, TermSpace

    s_csr = sp.csr_matrix(scores, dtype=np.float32)
    c_csr = sp.csr_matrix(calls).astype(bool)
    t_csr = (sp.csr_matrix(truth, dtype=np.float32) > 0.5).astype(bool)

    if s_csr.shape != t_csr.shape or c_csr.shape != t_csr.shape:
        raise ValueError(
            f"Shape mismatch in evaluation: scores={s_csr.shape}, calls={c_csr.shape}, truth={t_csr.shape}"
        )
    n_q, n_t = t_csr.shape

    tp_mat = c_csr.multiply(t_csr)
    tp_total = float(tp_mat.nnz)
    pred_total = float(c_csr.nnz)
    true_total = float(t_csr.nnz)
    fp_total = pred_total - tp_total
    fn_total = true_total - tp_total

    micro_p = tp_total / pred_total if pred_total > 0.0 else 0.0
    micro_r = tp_total / true_total if true_total > 0.0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0.0 else 0.0

    # Per-class weighted & macro metrics
    support = np.asarray(t_csr.sum(axis=0)).ravel().astype(np.float64)
    pred_col = np.asarray(c_csr.sum(axis=0)).ravel().astype(np.float64)
    tp_col = np.asarray(tp_mat.sum(axis=0)).ravel().astype(np.float64)

    cls_p = np.divide(tp_col, pred_col, out=np.zeros_like(tp_col), where=pred_col > 0.0)
    cls_r = np.divide(tp_col, support, out=np.zeros_like(tp_col), where=support > 0.0)
    cls_f1 = np.divide(
        2.0 * tp_col,
        pred_col + support,
        out=np.zeros_like(tp_col),
        where=(pred_col + support) > 0.0,
    )

    if true_total > 0.0:
        weighted_p = float((support @ cls_p) / true_total)
        weighted_r = float((support @ cls_r) / true_total)
        weighted_f1_val = float((support @ cls_f1) / true_total)
    else:
        weighted_p = weighted_r = weighted_f1_val = 0.0

    active_cols = (support > 0.0) | (pred_col > 0.0)
    macro_f1 = float(cls_f1[active_cols].mean()) if np.any(active_cols) else 0.0

    # Per-protein sample-averaged precision, recall, F1 (Figures 4 & 9D)
    true_row = np.asarray(t_csr.sum(axis=1)).ravel().astype(np.float64)
    pred_row = np.asarray(c_csr.sum(axis=1)).ravel().astype(np.float64)
    tp_row = np.asarray(tp_mat.sum(axis=1)).ravel().astype(np.float64)

    samp_p = np.divide(tp_row, pred_row, out=np.zeros_like(tp_row), where=pred_row > 0.0)
    samp_r = np.divide(tp_row, true_row, out=np.zeros_like(tp_row), where=true_row > 0.0)
    samp_f1 = np.divide(
        2.0 * tp_row,
        pred_row + true_row,
        out=np.zeros_like(tp_row),
        where=(pred_row + true_row) > 0.0,
    )
    sample_p = float(samp_p.mean()) if n_q > 0 else 0.0
    sample_r = float(samp_r.mean()) if n_q > 0 else 0.0
    sample_f1 = float(samp_f1.mean()) if n_q > 0 else 0.0

    pids = [f"q{i}" for i in range(n_q)]
    space = TermSpace("ec:hifinn", [f"t{j}" for j in range(n_t)])
    pred_ptm = ProteinTermMatrix(pids, space, s_csr, kind="scores")
    truth_ptm = ProteinTermMatrix(pids, space, t_csr.astype(np.float32), kind="labels")
    fmax_val = float(flat_fmax(pred_ptm, truth_ptm, thresholds=None)) if true_total > 0.0 else 0.0
    aupr_val = float(pair_aupr(pred_ptm, truth_ptm)) if true_total > 0.0 else 0.0

    return {
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1_val,
        "sample_precision": sample_p,
        "sample_recall": sample_r,
        "sample_f1": sample_f1,
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_f1": macro_f1,
        "fmax": fmax_val,
        "pair_aupr": aupr_val,
        "true_positives": int(round(tp_total)),
        "false_positives": int(round(fp_total)),
        "false_negatives": int(round(fn_total)),
    }


# ---------------------------------------------------------------------------
# Strict pickle-free input readers & schema validation
# ---------------------------------------------------------------------------


def _reject_pickled_artifacts(root: Path) -> None:
    """Reject pickled files in ``root`` when standard pickle-free artifacts are absent."""
    forbidden = [
        p.name
        for p in sorted(root.iterdir())
        if p.is_file() and p.suffix.lower() in (".pkl", ".pickle", ".ckpt", ".pt", ".pth")
    ]
    if forbidden:
        raise ValueError(
            f"Refusing pickled input artifact(s) in {root}: {forbidden}. "
            "Supply allow_pickle=False .npz or .safetensors files."
        )


def _extract_collection_from_npz(
    z: Any,
    path: Path,
    *,
    id_keys: tuple[str, ...] = ("ids", "proteins", "query_ids", "lookup_ids"),
) -> tuple[EmbeddingCollection, bool]:
    """Parse an ``EmbeddingCollection`` from an open ``allow_pickle=False`` NPZ archive.

    Returns ``(collection, is_preprojected_hifinn_vectors)``.
    Supported layouts:
    1. Packed variable-length per-residue tokens: ``residue_embeddings`` of shape ``(total_tokens, D)``
       paired with ``lengths`` of shape ``(N,)`` (or ``offsets`` of shape ``(N + 1,)``).
    2. Padded 3D per-residue tensor: ``residue_embeddings`` (or ``embeddings`` with ``ndim == 3``)
       of shape ``(N, L_max, D)`` plus optional ``lengths`` ``(N,)`` or ``padding_mask`` ``(N, L_max)``.
    3. 2D pooled PLM embeddings: ``embeddings`` of shape ``(N, D)``.
    4. 2D pre-projected HiFi-NN vectors: ``hifinn_embeddings`` (or ``projected_embeddings``) of
       shape ``(N, output_dim)``.
    """
    ids_raw = None
    for k in id_keys:
        if k in z:
            arr = np.asarray(z[k])
            if arr.ndim != 1:
                raise ValueError(f"{path}: {k!r} must be a 1D string array, got shape {arr.shape}")
            ids_raw = arr.tolist()
            break
    if ids_raw is None:
        raise ValueError(f"{path}: missing 1D protein identifier array (expected one of {id_keys})")
    ids = _validate_ids(ids_raw, str(path))
    n = len(ids)

    for pre_key in ("hifinn_embeddings", "projected_embeddings"):
        if pre_key in z:
            vecs = np.asarray(z[pre_key], dtype=np.float32)
            if vecs.ndim != 2 or vecs.shape[0] != n or vecs.shape[1] < 1:
                raise ValueError(f"{path}: {pre_key!r} must have shape ({n}, D>=1), got {vecs.shape}")
            if not np.isfinite(vecs).all():
                raise ValueError(f"{path}: non-finite values in {pre_key!r}")
            return EmbeddingCollection(ids=ids, kind="vector", dim=int(vecs.shape[1]), vectors=vecs), True

    if "residue_embeddings" in z or ("embeddings" in z and np.asarray(z["embeddings"]).ndim == 3):
        key = "residue_embeddings" if "residue_embeddings" in z else "embeddings"
        arr = np.asarray(z[key], dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"{path}: non-finite values in {key!r}")

        if arr.ndim == 2:
            dim = int(arr.shape[1])
            if dim < 1:
                raise ValueError(f"{path}: residue embedding dimension must be >= 1")
            if "lengths" in z:
                lengths = np.asarray(z["lengths"], dtype=np.int64)
                if lengths.shape != (n,) or np.any(lengths < 1):
                    raise ValueError(
                        f"{path}: 'lengths' must be a positive 1D array of length {n}, got {lengths.shape}"
                    )
                if int(lengths.sum()) != arr.shape[0]:
                    raise ValueError(
                        f"{path}: sum(lengths)={int(lengths.sum())} != {key}.shape[0]={arr.shape[0]}"
                    )
                offsets = np.concatenate([[0], np.cumsum(lengths)])
            elif "offsets" in z:
                offsets = np.asarray(z["offsets"], dtype=np.int64)
                if offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != arr.shape[0]:
                    raise ValueError(f"{path}: invalid 'offsets' for packed {key!r}")
                if np.any(np.diff(offsets) < 1):
                    raise ValueError(f"{path}: every protein in 'offsets' must have length >= 1")
            else:
                raise ValueError(
                    f"{path}: 2D packed 'residue_embeddings' requires 'lengths' (N,) or 'offsets' (N+1,)"
                )
            seqs = tuple(arr[int(offsets[i]) : int(offsets[i + 1])] for i in range(n))
            return EmbeddingCollection(ids=ids, kind="residue", dim=dim, residues=seqs), False

        if arr.ndim == 3:
            if arr.shape[0] != n or arr.shape[1] < 1 or arr.shape[2] < 1:
                raise ValueError(f"{path}: 3D {key!r} must have shape ({n}, L>=1, D>=1), got {arr.shape}")
            dim = int(arr.shape[2])
            max_l = int(arr.shape[1])
            if "lengths" in z:
                lengths = np.asarray(z["lengths"], dtype=np.int64)
                if lengths.shape != (n,) or np.any(lengths < 1) or np.any(lengths > max_l):
                    raise ValueError(f"{path}: 'lengths' must lie in [1, {max_l}] with shape ({n},)")
                seqs = tuple(arr[i, : int(lengths[i]), :] for i in range(n))
            elif "padding_mask" in z:
                pmask = np.asarray(z["padding_mask"], dtype=bool)
                if pmask.shape != (n, max_l):
                    raise ValueError(f"{path}: 'padding_mask' shape {pmask.shape} != ({n}, {max_l})")
                seqs_list: list[np.ndarray] = []
                for i in range(n):
                    keep = ~pmask[i]
                    if not np.any(keep):
                        raise ValueError(f"{path}: protein {ids[i]!r} has all positions masked out")
                    seqs_list.append(arr[i, keep, :])
                seqs = tuple(seqs_list)
            else:
                seqs_list = []
                for i in range(n):
                    valid = np.abs(arr[i]).sum(axis=-1) > 0.0
                    if not np.any(valid):
                        raise ValueError(f"{path}: protein {ids[i]!r} is all zeros")
                    last_valid = int(np.flatnonzero(valid)[-1]) + 1
                    seqs_list.append(arr[i, :last_valid, :])
                seqs = tuple(seqs_list)
            return EmbeddingCollection(ids=ids, kind="residue", dim=dim, residues=seqs), False

        raise ValueError(f"{path}: {key!r} must be 2D packed or 3D padded, got ndim={arr.ndim}")

    if "embeddings" in z:
        vecs = np.asarray(z["embeddings"], dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != n or vecs.shape[1] < 1:
            raise ValueError(f"{path}: 2D 'embeddings' must have shape ({n}, D>=1), got {vecs.shape}")
        if not np.isfinite(vecs).all():
            raise ValueError(f"{path}: non-finite values in 'embeddings'")
        return EmbeddingCollection(ids=ids, kind="vector", dim=int(vecs.shape[1]), vectors=vecs), False

    raise ValueError(
        f"{path}: missing embedding array; expected 'residue_embeddings', 'embeddings', "
        "or 'hifinn_embeddings'"
    )


def _load_ec_annotations_from_npz_or_sidecar(
    z: Any,
    npz_path: Path,
    ids: tuple[str, ...],
    root: Path,
    *,
    required: bool,
    sidecar_names: tuple[str, ...] = (),
) -> tuple[list[tuple[str, ...]] | None, tuple[str, ...] | None]:
    """Load per-protein EC label sets from dense/CSR NPZ fields or JSON/TSV sidecars."""
    n = len(ids)

    # 1. CSR sparse labels inside NPZ: labels_data, labels_indices, labels_indptr, terms
    if "labels_indptr" in z and "labels_indices" in z and "terms" in z:
        terms = tuple(normalize_ec_number(str(t)) for t in np.asarray(z["terms"]).tolist())
        if len(set(terms)) != len(terms):
            raise ValueError(f"{npz_path}: duplicate EC labels in 'terms'")
        indptr = np.asarray(z["labels_indptr"], dtype=np.int64)
        indices = np.asarray(z["labels_indices"], dtype=np.int64)
        data = (
            np.asarray(z["labels_data"], dtype=np.float32)
            if "labels_data" in z
            else np.ones(len(indices), dtype=np.float32)
        )
        shape = (n, len(terms))
        if len(indptr) != n + 1:
            raise ValueError(f"{npz_path}: labels_indptr length {len(indptr)} != {n + 1}")
        mat = sp.csr_matrix((data, indices, indptr), shape=shape)
        rows: list[tuple[str, ...]] = []
        for i in range(n):
            lo, hi = int(mat.indptr[i]), int(mat.indptr[i + 1])
            cols = [int(mat.indices[p]) for p in range(lo, hi) if float(mat.data[p]) > 0.5]
            rows.append(tuple(terms[c] for c in cols))
        return rows, terms

    # 2. Dense 2D binary matrix inside NPZ: labels (or truth) + terms
    for lbl_key in ("labels", "truth"):
        if lbl_key in z:
            if "terms" not in z:
                raise ValueError(f"{npz_path}: binary {lbl_key!r} matrix requires 'terms' array")
            terms = tuple(normalize_ec_number(str(t)) for t in np.asarray(z["terms"]).tolist())
            if len(set(terms)) != len(terms):
                raise ValueError(f"{npz_path}: duplicate EC labels in 'terms'")
            arr = np.asarray(z[lbl_key], dtype=np.float32)
            if arr.shape != (n, len(terms)):
                raise ValueError(f"{npz_path}: {lbl_key!r} shape {arr.shape} != ({n}, {len(terms)})")
            rows = []
            for i in range(n):
                cols = np.flatnonzero(arr[i] > 0.5).tolist()
                rows.append(tuple(terms[c] for c in cols))
            return rows, terms

    # 3. Semicolon-delimited 1D string array 'ec_numbers' inside NPZ
    if "ec_numbers" in z:
        raw_col = np.asarray(z["ec_numbers"])
        if raw_col.shape != (n,):
            raise ValueError(f"{npz_path}: 'ec_numbers' shape {raw_col.shape} != ({n},)")
        rows = []
        for entry in raw_col.tolist():
            s = str(entry).strip()
            if not s:
                rows.append(())
            else:
                parts = [normalize_ec_number(tok) for tok in s.replace(",", ";").split(";") if tok.strip()]
                rows.append(tuple(dict.fromkeys(parts)))
        explicit_terms = (
            tuple(normalize_ec_number(str(t)) for t in np.asarray(z["terms"]).tolist())
            if "terms" in z
            else None
        )
        return rows, explicit_terms

    # 4. JSON or TSV sidecar in root (e.g. id_to_annotation.json / swissprot_all_ec_nums.json / truth.tsv)
    for name in sidecar_names:
        candidate = root / name
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() == ".json":
            mapping = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(mapping, dict):
                raise ValueError(f"{candidate}: expected JSON object mapping protein_id -> list[ec]")
            rows = []
            for pid in ids:
                if pid not in mapping:
                    if required:
                        raise KeyError(f"{candidate}: missing EC annotation for protein {pid!r}")
                    rows.append(())
                    continue
                val = mapping[pid]
                items = [val] if isinstance(val, str) else list(val)
                rows.append(tuple(dict.fromkeys(normalize_ec_number(str(x)) for x in items)))
            return rows, None

        # TSV sidecar: protein <TAB> ec (either one pair per line or semicolon-separated ECs)
        by_id: dict[str, list[str]] = defaultdict(list)
        with candidate.open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle, delimiter="\t")
            for row in reader:
                if not row or row[0].strip().startswith("#"):
                    continue
                if row[0].strip().lower() in ("protein", "id", "query_id", "entry"):
                    continue
                if len(row) < 2:
                    raise ValueError(f"{candidate}: expected at least 2 tab-separated columns")
                pid = row[0].strip()
                for tok in row[1].replace(",", ";").split(";"):
                    if tok.strip():
                        ec = normalize_ec_number(tok)
                        if ec not in by_id[pid]:
                            by_id[pid].append(ec)
        rows = [tuple(by_id.get(pid, ())) for pid in ids]
        if required and any(len(r) == 0 for r in rows):
            missing_id = next(pid for pid, r in zip(ids, rows, strict=True) if len(r) == 0)
            raise KeyError(f"{candidate}: missing EC annotation for lookup protein {missing_id!r}")
        return rows, None

    if required:
        raise ValueError(
            f"Missing EC annotations for {npz_path.name}; include 'labels'+'terms', 'ec_numbers', "
            f"or sidecar {sidecar_names} in {root}"
        )
    return None, None


def _build_truth_matrix(
    truth_rows: Sequence[Sequence[str]],
    terms: tuple[str, ...],
) -> tuple[sp.csr_matrix, tuple[str, ...]]:
    """Align ground-truth EC sets onto ``terms``, expanding ``terms`` if truth introduces unseen ECs."""
    all_terms = list(terms)
    term_idx = {t: i for i, t in enumerate(all_terms)}
    for row in truth_rows:
        for ec in row:
            if ec not in term_idx:
                term_idx[ec] = len(all_terms)
                all_terms.append(ec)
    r_idx: list[int] = []
    c_idx: list[int] = []
    for q_i, row in enumerate(truth_rows):
        for ec in dict.fromkeys(row):
            r_idx.append(q_i)
            c_idx.append(term_idx[ec])
    mat = sp.csr_matrix(
        (np.ones(len(r_idx), dtype=np.uint8), (r_idx, c_idx)),
        shape=(len(truth_rows), len(all_terms)),
        dtype=np.uint8,
    )
    return mat, tuple(all_terms)


def _pad_csr_columns(mat: sp.csr_matrix, n_cols: int) -> sp.csr_matrix:
    if mat.shape[1] == n_cols:
        return mat
    coo = mat.tocoo()
    return sp.csr_matrix((coo.data, (coo.row, coo.col)), shape=(mat.shape[0], n_cols), dtype=mat.dtype)


def _resolve_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = set(raw.keys()) - set(DEFAULT_PARAMS.keys())
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {sorted(unknown)}")
    cfg = dict(DEFAULT_PARAMS)
    cfg.update(raw)

    for bool_key in ("per_residue", "normalize", "exclude_self", "clip_cosine_in_loss", "train", "evaluate_only"):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean, got {cfg[bool_key]!r}")
    for int_key in (
        "embed_dim",
        "attention_heads",
        "ffn_embed_dim",
        "hidden_dim",
        "output_dim",
        "k",
        "batch_size",
        "eval_batch_size",
        "epochs",
        "seed",
    ):
        val = cfg[int_key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{int_key} must be an integer, got {val!r}")
        if int_key != "seed" and val < 1:
            raise ValueError(f"{int_key} must be >= 1, got {val}")

    if (
        isinstance(cfg["warmup_epochs"], bool)
        or not isinstance(cfg["warmup_epochs"], int)
        or cfg["warmup_epochs"] < 0
    ):
        raise ValueError(f"warmup_epochs must be a non-negative integer, got {cfg['warmup_epochs']!r}")
    if cfg["embed_dim"] % cfg["attention_heads"] != 0:
        raise ValueError(
            f"embed_dim ({cfg['embed_dim']}) must be divisible by attention_heads ({cfg['attention_heads']})"
        )
    if cfg["per_residue"] and (cfg["embed_dim"] // cfg["attention_heads"]) % 2 != 0:
        raise ValueError("RoPE per_residue transformer requires an even head dimension")

    cfg["metric"] = str(cfg["metric"]).strip().lower()
    if cfg["metric"] not in ("cosine", "l2"):
        raise ValueError(f"metric must be 'cosine' or 'l2', got {cfg['metric']!r}")

    opt_key = str(cfg["optimizer"]).strip().lower()
    if opt_key not in HIFINN_OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {HIFINN_OPTIMIZERS}, got {cfg['optimizer']!r}")
    cfg["optimizer"] = opt_key

    sched_key = str(cfg["lr_scheduler"]).strip().lower()
    if sched_key not in HIFINN_SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {HIFINN_SCHEDULERS}, got {cfg['lr_scheduler']!r}")
    cfg["lr_scheduler"] = sched_key

    for fkey in ("temperature", "confidence_threshold", "learning_rate", "min_learning_rate", "weight_decay", "gradient_clip_val", "val_fraction"):
        v = cfg[fkey]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)):
            raise ValueError(f"{fkey} must be a finite number, got {v!r}")
        cfg[fkey] = float(v)

    if cfg["temperature"] <= 0.0:
        raise ValueError(f"temperature must be > 0, got {cfg['temperature']!r}")
    if cfg["learning_rate"] <= 0.0:
        raise ValueError("learning_rate must be > 0")
    if cfg["min_learning_rate"] < 0.0 or cfg["min_learning_rate"] > cfg["learning_rate"]:
        raise ValueError("min_learning_rate must satisfy 0 <= min_learning_rate <= learning_rate")
    if cfg["weight_decay"] < 0.0:
        raise ValueError("weight_decay must be >= 0")
    if cfg["gradient_clip_val"] < 0.0:
        raise ValueError("gradient_clip_val must be >= 0")

    if cfg["distance_cutoff"] is not None:
        if isinstance(cfg["distance_cutoff"], bool) or not isinstance(cfg["distance_cutoff"], (int, float)):
            raise ValueError(f"distance_cutoff must be None or >= 0, got {cfg['distance_cutoff']!r}")
        dc = float(cfg["distance_cutoff"])
        if not np.isfinite(dc) or dc < 0.0:
            raise ValueError(f"distance_cutoff must be None or >= 0, got {cfg['distance_cutoff']!r}")
        cfg["distance_cutoff"] = dc

    if not (0.0 <= cfg["confidence_threshold"] <= 1.0):
        raise ValueError(f"confidence_threshold must lie in [0, 1], got {cfg['confidence_threshold']!r}")
    if not (0.0 <= cfg["val_fraction"] < 1.0):
        raise ValueError(f"val_fraction must lie in [0, 1), got {cfg['val_fraction']!r}")
    if not isinstance(cfg["device"], str) or not cfg["device"].strip():
        raise ValueError("device must be a non-empty string")

    if cfg["train"] and cfg["evaluate_only"]:
        raise ValueError("Cannot set both train=True and evaluate_only=True")
    if cfg["lr_scheduler"] == "none":
        for skey in ("min_learning_rate", "warmup_epochs"):
            if skey in raw and cfg[skey] != DEFAULT_PARAMS[skey]:
                raise ValueError(f"{skey} has no effect when lr_scheduler='none'")
    if cfg["evaluate_only"]:
        allowed_eval = {"evaluate_only", "confidence_threshold", "device"}
        ignored = sorted(k for k in raw if k not in allowed_eval and cfg[k] != DEFAULT_PARAMS[k])
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )

    return cfg


validate_params = _resolve_params


def _hardware_info(device: str) -> dict[str, Any]:
    return {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
    }


def _find_projector_file(root: Path) -> Path | None:
    for name in (
        "projector_weights.safetensors",
        "projector_weights.npz",
        "model.safetensors",
        "hifinn_weights.safetensors",
        "hifinn_weights.npz",
    ):
        cand = root / name
        if cand.is_file():
            return cand
    return None


# ---------------------------------------------------------------------------
# Entry point: run(root: Path, out: Path, aspect: str, config: dict) -> dict
# ---------------------------------------------------------------------------


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute HiFi-NN EC projection, exact k-NN retrieval, confidence estimation, and optional fitting.

    Expected pickle-free inputs under ``root``:
    - ``queries.npz`` (or ``inputs.npz``): query protein ``ids`` plus ``residue_embeddings``
      ``(sum L_i, D)`` + ``lengths`` ``(N_q,)`` (or padded 3D ``(N_q, L_max, D)``), or 2D
      ``embeddings`` ``(N_q, D)``, or pre-projected ``hifinn_embeddings`` ``(N_q, output_dim)``;
      optional ground-truth ``labels`` + ``terms`` (or ``ec_numbers``, or ``truth.tsv`` / ``truth.json``).
    - ``lookup.npz`` (or ``train.npz`` when ``train=True`` and ``lookup.npz`` is absent): lookup
      reference protein ``ids``, embeddings (or pre-projected ``hifinn_embeddings``), and EC
      annotations (``labels`` + ``terms``, ``ec_numbers``, or ``id_to_annotation.json`` /
      ``swissprot_all_ec_nums.json`` / ``lookup_annotations.tsv``).
    - Projector weights (required whenever query or lookup embeddings are unprojected PLM vectors and
      ``train=False``): ``projector_weights.safetensors`` or ``projector_weights.npz``.
    - Training inputs (when ``train=True``): ``train.npz`` (or ``lookup.npz``) with PLM residue or
      pooled embeddings and EC annotations, plus optional ``val.npz``. Blocked immediately when
      ``PROTFUNC_NO_TRAIN`` is set.

    Outputs written to ``out`` (which must already exist):
    - ``predictions.npz`` (``allow_pickle=False``): ``ids``, ``terms``, ``scores`` (CSR or dense
      ``(N_q, M)`` float32 filtered confidence matrix; stored densely together with CSR fields when
      small, or dense ``scores`` array ``(N_q, M)`` float32 plus ``calls``, ``closest_hit_distances``,
      ``neighbor_indices``, ``neighbor_distances``, ``refused_by_distance``, and optional ``truth``).
    - ``annotations.json``: upstream-compatible per-query ``{ec: {"conf": float, "dist": float}}``.
    - ``summary.json``: counts, config, optional training/evaluation metrics, hardware, timing, and
      explicit limitations.
    """
    t0 = time.perf_counter()
    root_path = Path(root)
    out_path = Path(out)

    if str(aspect).strip().lower() != "ec":
        raise ValueError(f"HiFi-NN supports only aspect='ec', got {aspect!r}")
    if not root_path.is_dir():
        raise FileNotFoundError(f"Input root directory {root_path} does not exist")
    if not out_path.is_dir():
        raise FileNotFoundError(f"Output directory {out_path} must already exist")

    raw_cfg = dict(config or {})
    cfg = _resolve_params(raw_cfg)
    if cfg["evaluate_only"]:
        pred_path = out_path / "predictions.npz"
        if not pred_path.is_file():
            alt = root_path / "predictions.npz"
            if alt.is_file():
                pred_path = alt
            else:
                raise FileNotFoundError(
                    f"evaluate_only=True requires {pred_path} or {alt}"
                )
        with np.load(pred_path, allow_pickle=False) as pz:
            ids_saved = [str(x) for x in pz["ids"].tolist()]
            terms_saved = [str(x) for x in pz["terms"].tolist()]
            scores_saved = sp.csr_matrix(np.asarray(pz["scores"], dtype=np.float32))
            calls_saved = sp.csr_matrix(
                (scores_saved.toarray() >= float(cfg["confidence_threshold"])).astype(np.uint8)
            )
            truth_saved = (
                sp.csr_matrix(np.asarray(pz["truth"], dtype=np.uint8)) if "truth" in pz else None
            )
        metrics_rep = (
            evaluate_ec_predictions(scores_saved, calls_saved, truth_saved)
            if truth_saved is not None
            else None
        )
        summary_rep: dict[str, Any] = {
            "method": "hifinn",
            "protocol": "reference",
            "aspect": "ec",
            "mode": "evaluate_only",
            "counts": {
                "queries": len(ids_saved),
                "terms": len(terms_saved),
                "binary_ec_calls": int(calls_saved.nnz),
            },
            "params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in cfg.items()},
            "metrics": metrics_rep,
            "training": None,
            "hardware": _hardware_info(str(cfg["device"])),
            "artifacts": ["summary.json"],
            "elapsed_seconds": float(time.perf_counter() - t0),
            "limitations": [
                "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without running projector or k-NN search."
            ],
        }
        (out_path / "summary.json").write_text(
            json.dumps(summary_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary_rep

    if cfg["train"] and os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")

    device = str(cfg["device"])

    query_file = root_path / "queries.npz"
    if not query_file.is_file():
        query_file = root_path / "inputs.npz"

    lookup_file = root_path / "lookup.npz"
    train_file = root_path / "train.npz"
    if not lookup_file.is_file() and train_file.is_file():
        lookup_file = train_file

    if not query_file.is_file() or not lookup_file.is_file():
        _reject_pickled_artifacts(root_path)
        missing_name = "queries.npz (or inputs.npz)" if not query_file.is_file() else "lookup.npz"
        raise FileNotFoundError(f"Missing required pickle-free input {missing_name} in {root_path}")

    # Load queries
    with np.load(query_file, allow_pickle=False) as qz:
        q_coll, q_preprojected = _extract_collection_from_npz(qz, query_file)
        q_truth_rows, q_explicit_terms = _load_ec_annotations_from_npz_or_sidecar(
            qz,
            query_file,
            q_coll.ids,
            root_path,
            required=False,
            sidecar_names=("truth.json", "truth.tsv", "ec-truth.tsv"),
        )

    # Load lookup set
    with np.load(lookup_file, allow_pickle=False) as lz:
        l_coll, l_preprojected = _extract_collection_from_npz(lz, lookup_file)
        l_label_rows, l_explicit_terms = _load_ec_annotations_from_npz_or_sidecar(
            lz,
            lookup_file,
            l_coll.ids,
            root_path,
            required=True,
            sidecar_names=(
                "id_to_annotation.json",
                "swissprot_all_ec_nums.json",
                "lookup_annotations.json",
                "lookup_annotations.tsv",
            ),
        )
    assert l_label_rows is not None
    for idx, row in enumerate(l_label_rows):
        if not row:
            raise ValueError(f"Lookup protein {l_coll.ids[idx]!r} has empty EC annotation list")

    train_log: dict[str, Any] | None = None
    projector: HiFiNNProjector | None = None
    mode: str

    if cfg["train"]:
        tr_source = train_file if train_file.is_file() else lookup_file
        with np.load(tr_source, allow_pickle=False) as tz:
            tr_coll, tr_pre = _extract_collection_from_npz(tz, tr_source)
            if tr_pre:
                raise ValueError(
                    f"{tr_source}: train=True requires raw PLM embeddings ('residue_embeddings' or "
                    "'embeddings'), not pre-projected 'hifinn_embeddings'"
                )
            tr_labels, _ = _load_ec_annotations_from_npz_or_sidecar(
                tz,
                tr_source,
                tr_coll.ids,
                root_path,
                required=True,
                sidecar_names=(
                    "id_to_annotation.json",
                    "swissprot_all_ec_nums.json",
                    "train_annotations.json",
                    "train_annotations.tsv",
                ),
            )
        assert tr_labels is not None

        val_coll: EmbeddingCollection | None = None
        val_labels: list[tuple[str, ...]] | None = None
        val_file = root_path / "val.npz"
        if val_file.is_file():
            with np.load(val_file, allow_pickle=False) as vz:
                val_coll, val_pre = _extract_collection_from_npz(vz, val_file)
                if val_pre:
                    raise ValueError(
                        f"{val_file}: val.npz must contain PLM embeddings, not pre-projected vectors"
                    )
                val_labels, _ = _load_ec_annotations_from_npz_or_sidecar(
                    vz,
                    val_file,
                    val_coll.ids,
                    root_path,
                    required=True,
                    sidecar_names=("id_to_annotation.json", "swissprot_all_ec_nums.json"),
                )

        if cfg["per_residue"] and tr_coll.kind != "residue":
            raise ValueError(
                "train=True with per_residue=True requires per-residue embeddings; "
                "set per_residue=False to fit the MLP head on mean-pooled PLM vectors"
            )

        torch.manual_seed(int(cfg["seed"]))
        projector = HiFiNNProjector(
            embed_dim=int(cfg["embed_dim"]),
            attention_heads=int(cfg["attention_heads"]),
            ffn_embed_dim=int(cfg["ffn_embed_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            output_dim=int(cfg["output_dim"]),
            per_residue=bool(cfg["per_residue"]),
            normalize=bool(cfg["normalize"]),
        )
        train_log = fit_hifinn(
            projector,
            tr_coll,
            tr_labels,
            val_embeddings=val_coll,
            val_ec_labels=val_labels,
            epochs=int(cfg["epochs"]),
            batch_size=int(cfg["batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            min_learning_rate=float(cfg["min_learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
            warmup_epochs=int(cfg["warmup_epochs"]),
            optimizer_name=str(cfg["optimizer"]),
            lr_scheduler=str(cfg["lr_scheduler"]),
            gradient_clip_val=float(cfg["gradient_clip_val"]),
            clip_cosine=bool(cfg["clip_cosine_in_loss"]),
            val_fraction=float(cfg["val_fraction"]),
            seed=int(cfg["seed"]),
            device=device,
        )
        save_projector_npz(projector, out_path / "projector_weights.npz")
        mode = "train_and_predict"
    else:
        needs_projector = (not q_preprojected) or (not l_preprojected)
        weight_file = _find_projector_file(root_path)
        if needs_projector:
            if weight_file is None:
                _reject_pickled_artifacts(root_path)
                raise FileNotFoundError(
                    f"Unprojected PLM embeddings supplied in {root_path}, but no pickle-free "
                    "projector_weights.safetensors or projector_weights.npz found"
                )
            projector = load_projector_weights(weight_file, cfg=cfg)
            mode = "projected_knn_inference"
        else:
            proj_only = sorted(
                k
                for k in ("embed_dim", "hidden_dim", "per_residue", "normalize")
                if k in raw_cfg and cfg[k] != DEFAULT_PARAMS[k]
            )
            if proj_only:
                raise ValueError(
                    f"Pre-projected hifinn_embeddings are frozen and cannot apply projector overrides {proj_only}; "
                    "supply raw PLM embeddings or set train=True"
                )
            mode = "preprojected_knn_inference"

    # Project queries and lookup vectors (or validate pre-projected HiFi-NN vectors)
    if q_preprojected:
        assert q_coll.vectors is not None
        q_vecs = q_coll.vectors
    else:
        assert projector is not None
        q_vecs = project_embeddings(projector, q_coll, batch_size=int(cfg["eval_batch_size"]), device=device)

    if l_preprojected:
        assert l_coll.vectors is not None
        l_vecs = l_coll.vectors
    else:
        assert projector is not None
        l_vecs = project_embeddings(projector, l_coll, batch_size=int(cfg["eval_batch_size"]), device=device)

    if q_vecs.shape[1] != l_vecs.shape[1]:
        raise ValueError(f"Projected query dimension {q_vecs.shape[1]} != lookup dimension {l_vecs.shape[1]}")
    if "output_dim" in raw_cfg and q_vecs.shape[1] != int(cfg["output_dim"]):
        raise ValueError(
            f"Configured output_dim={cfg['output_dim']} does not match vector dimension {q_vecs.shape[1]}"
        )

    # Establish canonical EC vocabulary order
    seed_terms: list[str] = []
    seen_terms: set[str] = set()
    for vocab_src in (l_explicit_terms, q_explicit_terms):
        if vocab_src is not None:
            for t in vocab_src:
                if t not in seen_terms:
                    seen_terms.add(t)
                    seed_terms.append(t)

    knn_res = knn_annotate(
        q_vecs,
        q_coll.ids,
        l_vecs,
        l_coll.ids,
        l_label_rows,
        terms=seed_terms if seed_terms else None,
        k=int(cfg["k"]),
        metric=str(cfg["metric"]),
        temperature=float(cfg["temperature"]),
        distance_cutoff=cfg["distance_cutoff"],
        confidence_threshold=float(cfg["confidence_threshold"]),
        exclude_self=bool(cfg["exclude_self"]),
    )

    final_terms = knn_res.terms
    scores_csr = knn_res.filtered_scores
    calls_csr = knn_res.binary_calls
    raw_csr = knn_res.raw_confidences
    dist_csr = knn_res.min_distances

    truth_csr: sp.csr_matrix | None = None
    metrics: dict[str, float] | None = None
    if q_truth_rows is not None and any(len(r) > 0 for r in q_truth_rows):
        truth_csr, final_terms = _build_truth_matrix(q_truth_rows, final_terms)
        n_cols = len(final_terms)
        scores_csr = _pad_csr_columns(scores_csr, n_cols)
        calls_csr = _pad_csr_columns(calls_csr, n_cols)
        raw_csr = _pad_csr_columns(raw_csr, n_cols)
        dist_csr = _pad_csr_columns(dist_csr, n_cols)
        metrics = evaluate_ec_predictions(scores_csr, calls_csr, truth_csr)

    # Write predictions.npz with required keys: ids, terms, scores (+ optional truth and diagnostics)
    pred_payload: dict[str, np.ndarray] = {
        "ids": np.asarray(knn_res.query_ids, dtype=str),
        "terms": np.asarray(final_terms, dtype=str),
        "scores": scores_csr.toarray().astype(np.float32, copy=False),
        "calls": calls_csr.toarray().astype(np.uint8, copy=False),
        "raw_confidences": raw_csr.toarray().astype(np.float32, copy=False),
        "min_distances": dist_csr.toarray().astype(np.float32, copy=False),
        "closest_hit_distances": knn_res.closest_hit_distances,
        "neighbor_indices": knn_res.neighbor_indices,
        "neighbor_distances": knn_res.neighbor_distances,
        "refused_by_distance": knn_res.refused_by_distance,
    }
    if truth_csr is not None:
        pred_payload["truth"] = truth_csr.toarray().astype(np.uint8, copy=False)
    np.savez_compressed(out_path / "predictions.npz", **pred_payload)

    (out_path / "annotations.json").write_text(
        json.dumps(knn_res.annotations, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    run_limitations = list(LIMITATIONS)
    if int(knn_res.neighbor_indices.shape[1]) == 1:
        run_limitations.append(
            "Effective k=1 on this run: softmax confidence equals 1.0 for every EC label on the "
            "single nearest neighbor."
        )

    queries_with_scores = int((np.diff(scores_csr.indptr) > 0).sum())
    queries_with_calls = int((np.diff(calls_csr.indptr) > 0).sum())
    elapsed = float(time.perf_counter() - t0)

    summary: dict[str, Any] = {
        "method": "hifinn",
        "protocol": "reference",
        "aspect": "ec",
        "mode": mode,
        "counts": {
            "queries": int(len(knn_res.query_ids)),
            "lookup_proteins": int(len(l_coll)),
            "terms": int(len(final_terms)),
            "k_requested": int(cfg["k"]),
            "k_effective": int(knn_res.neighbor_indices.shape[1]),
            "vector_dim": int(q_vecs.shape[1]),
            "queries_with_filtered_candidates": queries_with_scores,
            "queries_refused_by_distance": int(knn_res.refused_by_distance.sum()),
            "queries_above_confidence_threshold": queries_with_calls,
            "nonzero_filtered_scores": int(scores_csr.nnz),
            "binary_ec_calls": int(calls_csr.nnz),
        },
        "params": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in cfg.items()},
        "metrics": metrics,
        "training": train_log,
        "hardware": _hardware_info(device),
        "artifacts": [
            "predictions.npz",
            "annotations.json",
            *(["projector_weights.npz"] if cfg["train"] else []),
            "summary.json",
        ],
        "elapsed_seconds": elapsed,
        "limitations": run_limitations,
    }
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    (out_path / "summary.json").write_text(serialized + "\n", encoding="utf-8")
    return summary
