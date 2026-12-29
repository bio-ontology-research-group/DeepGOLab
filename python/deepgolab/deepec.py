"""Original DeepEC (Ryu, Kim & Lee, PNAS 2019) 3-CNN cascade + homology fallback.

Architecture and decision pipeline (from PNAS 2019, doi:10.1073/pnas.1821905116, and the
released Keras checkpoints ``Binary_class.h5``, ``DeepEC_3d.h5``, ``DeepEC_4d.h5``):
1. Sequences shorter than 10 aa or containing residues outside the 21-letter alphabet
   ``ACDEFGHIKLMNPQRSTVWYX`` are skipped. Sequences longer than 1,000 aa are split into sliding
   windows of length 1,000 with stride 100; shorter sequences are right-padded with zeros to 1,000.
2. Each of the three CNNs applies three parallel multi-scale 1D convolutions across the 21-channel
   sequence matrix with filter widths 4, 8, and 16 (128 filters each, ReLU), global max-pooling
   over valid positions, per-branch BatchNorm, concatenation (384-d), two 512-unit Dense +
   BatchNorm + ReLU layers, and a sigmoid classification layer:
   - CNN-1 (binary enzyme vs non-enzyme, 2 outputs; ``score[:, 1] > enzyme_threshold``),
   - CNN-2 (3-digit EC classes, e.g. 216 outputs; ``score >= ec_threshold``),
   - CNN-3 (4-digit EC classes, e.g. 2,429 outputs; ``score >= ec_threshold``).
3. Window calls are aggregated by union per query protein. A 4-digit CNN-3 call is retained iff
   CNN-1 classifies the query as an enzyme AND CNN-2 calls the matching 3-digit EC parent.
4. Queries classified as enzymes by CNN-1 that obtain zero accepted 4-digit CNN calls are routed
   to homology analysis fallback (sequence identity >= 50%, query coverage >= 75%, highest
   alignment score wins).
"""

from __future__ import annotations

import copy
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
import torch
import torch.nn.functional as F
from torch import nn

from deepgolab.deepgo import _extract_h5_layers, read_fasta

DEEPEC_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
DEEPEC_AA_SET = frozenset(DEEPEC_ALPHABET)
_AA_LUT = np.full(256, -1, dtype=np.int64)
for _idx, _ch in enumerate(DEEPEC_ALPHABET):
    _AA_LUT[ord(_ch)] = _idx
    _AA_LUT[ord(_ch.lower())] = _idx

DEFAULT_PARAMS: dict[str, Any] = {
    "min_seq_len": 10,
    "window_len": 1000,
    "window_stride": 100,
    "conv_filters": 128,
    "kernel_sizes": [4, 8, 16],
    "hidden_dim": 512,
    "hidden_layers": 2,
    "bn_eps": 0.001,
    "bn_momentum": 0.01,
    "enzyme_threshold": 0.5,
    "ec_threshold": 0.5,
    "parent_match": "exact",
    "homology_min_identity": 50.0,
    "homology_min_coverage": 75.0,
    "batch_size": 128,
    "learning_rate": 0.001,
    "epochs": 30,
    "val_fraction": 0.1,
    "seed": 0,
}


@dataclass(frozen=True)
class WindowedQueries:
    """Sliding-window decomposition of input protein queries."""

    valid_ids: tuple[str, ...]
    window_sequences: tuple[str, ...]
    window_to_query: np.ndarray  # int64 of shape (W,)
    skipped_short: int
    skipped_invalid_aa: int
    windowed_long_queries: int
    c_terminal_remainder_queries: int


def preprocess_windows(
    ids: Sequence[str],
    sequences: Sequence[str],
    *,
    min_seq_len: int = 10,
    window_len: int = 1000,
    window_stride: int = 100,
) -> WindowedQueries:
    """Filter queries and slice sequences longer than ``window_len`` into overlapping windows."""
    if len(ids) != len(sequences):
        raise ValueError("ids and sequences must have the same length")
    if min_seq_len < 1 or window_len < min_seq_len or window_stride < 1:
        raise ValueError("Require 1 <= min_seq_len <= window_len and window_stride >= 1")

    valid_ids: list[str] = []
    windows: list[str] = []
    owners: list[int] = []
    skipped_short = 0
    skipped_invalid = 0
    long_count = 0
    remainder_count = 0

    for pid, raw_seq in zip(ids, sequences, strict=True):
        seq = raw_seq.strip().upper()
        if len(seq) < min_seq_len:
            skipped_short += 1
            continue
        if any(ch not in DEEPEC_AA_SET for ch in seq):
            skipped_invalid += 1
            continue
        q_idx = len(valid_ids)
        valid_ids.append(str(pid))
        if len(seq) <= window_len:
            windows.append(seq)
            owners.append(q_idx)
        else:
            long_count += 1
            if (len(seq) - window_len) % window_stride != 0:
                remainder_count += 1
            for start in range(0, len(seq) - window_len + 1, window_stride):
                windows.append(seq[start : start + window_len])
                owners.append(q_idx)

    return WindowedQueries(
        valid_ids=tuple(valid_ids),
        window_sequences=tuple(windows),
        window_to_query=np.asarray(owners, dtype=np.int64),
        skipped_short=skipped_short,
        skipped_invalid_aa=skipped_invalid,
        windowed_long_queries=long_count,
        c_terminal_remainder_queries=remainder_count,
    )


def encode_deepec_onehot(sequences: Sequence[str], *, window_len: int = 1000) -> np.ndarray:
    """One-hot encode sequences into ``(N, 21, window_len)`` float32 with zero right-padding."""
    if window_len < 1:
        raise ValueError("window_len must be >= 1")
    out = np.zeros((len(sequences), len(DEEPEC_ALPHABET), window_len), dtype=np.float32)
    for row, raw_seq in enumerate(sequences):
        seq = raw_seq.strip().upper()
        if len(seq) > window_len:
            raise ValueError(
                f"Sequence length {len(seq)} exceeds window_len {window_len}; run preprocess_windows first"
            )
        if not seq:
            continue
        codes = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
        channels = _AA_LUT[codes]
        if np.any(channels < 0):
            raise ValueError(f"Unsupported residue in sequence at row {row}")
        out[row, channels, np.arange(len(codes))] = 1.0
    return out


def to_keras_nhwc(encoded_ncl: np.ndarray) -> np.ndarray:
    """Convert ``(N, 21, L)`` channels-first encoding to DeepEC Keras ``(N, L, 21, 1)`` layout."""
    arr = np.asarray(encoded_ncl, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != len(DEEPEC_ALPHABET):
        raise ValueError(f"Expected shape (N, 21, L), got {arr.shape}")
    return np.transpose(arr, (0, 2, 1))[:, :, :, np.newaxis]


def _ec_parts(term: str) -> tuple[str, ...]:
    cleaned = term.strip()
    if cleaned.upper().startswith("EC:"):
        cleaned = cleaned[3:].strip()
    return tuple(p for p in cleaned.split(".") if p and p != "-")


def ec3_parent(ec4_term: str) -> str:
    """Derive the 3-digit parent EC identifier preserving any ``EC:`` prefix."""
    raw = ec4_term.strip()
    prefix = "EC:" if raw.upper().startswith("EC:") else ""
    parts = _ec_parts(raw)
    if len(parts) < 3:
        raise ValueError(f"Cannot extract 3-digit EC parent from {ec4_term!r}")
    return f"{prefix}{parts[0]}.{parts[1]}.{parts[2]}"


def match_ec3_to_ec4(
    terms_3d: Sequence[str],
    terms_4d: Sequence[str],
    *,
    mode: str = "exact",
) -> tuple[tuple[int, ...], ...]:
    """For each 4-digit EC class, return indices of matching 3-digit parent classes in ``terms_3d``.

    ``mode="exact"`` compares parsed 3-number EC prefixes so ``EC:1.1.1`` does not match
    ``EC:1.1.10.1``. ``mode="substring"`` reproduces verbatim upstream ``ec3 in ec4``.
    """
    if mode not in ("exact", "substring"):
        raise ValueError(f"Unsupported parent_match mode {mode!r}; expected 'exact' or 'substring'")
    t3_list = [str(t).strip() for t in terms_3d]
    t4_list = [str(t).strip() for t in terms_4d]
    if mode == "substring":
        return tuple(
            tuple(i for i, t3 in enumerate(t3_list) if t3 in t4)
            for t4 in t4_list
        )
    t3_parts = [_ec_parts(t3) for t3 in t3_list]
    mapping: list[tuple[int, ...]] = []
    for t4 in t4_list:
        p4 = _ec_parts(t4)
        prefix3 = p4[:3]
        matches = tuple(i for i, p3 in enumerate(t3_parts) if len(p3) == 3 and p3 == prefix3)
        mapping.append(matches)
    return tuple(mapping)


class DeepECCNN(nn.Module):
    """Multi-scale parallel 1D CNN shared by DeepEC CNN-1 (binary), CNN-2 (3d), and CNN-3 (4d)."""

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 21,
        window_len: int = 1000,
        conv_filters: int = 128,
        kernel_sizes: Sequence[int] = (4, 8, 16),
        hidden_dim: int = 512,
        hidden_layers: int = 2,
        bn_eps: float = 1e-3,
        bn_momentum: float = 0.01,
    ):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be >= 1")
        kernels = tuple(int(k) for k in kernel_sizes)
        if not kernels or any(k < 1 or k > window_len for k in kernels):
            raise ValueError(f"Invalid kernel_sizes {kernels} for window_len={window_len}")

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.window_len = int(window_len)
        self.conv_filters = int(conv_filters)
        self.kernel_sizes = kernels
        self.hidden_dim = int(hidden_dim)
        self.hidden_layers = int(hidden_layers)
        self.bn_eps = float(bn_eps)
        self.bn_momentum = float(bn_momentum)

        self.convs = nn.ModuleList(
            [nn.Conv1d(self.in_channels, self.conv_filters, kernel_size=k, stride=1) for k in kernels]
        )
        self.conv_bns = nn.ModuleList(
            [
                nn.BatchNorm1d(self.conv_filters, eps=self.bn_eps, momentum=self.bn_momentum)
                for _ in kernels
            ]
        )

        in_dim = len(kernels) * self.conv_filters
        fcs: list[nn.Linear] = []
        fc_bns: list[nn.BatchNorm1d] = []
        for _ in range(self.hidden_layers):
            fcs.append(nn.Linear(in_dim, self.hidden_dim))
            fc_bns.append(nn.BatchNorm1d(self.hidden_dim, eps=self.bn_eps, momentum=self.bn_momentum))
            in_dim = self.hidden_dim
        self.fcs = nn.ModuleList(fcs)
        self.fc_bns = nn.ModuleList(fc_bns)
        self.head = nn.Linear(in_dim, self.num_classes)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.in_channels or x.shape[2] != self.window_len:
            raise ValueError(
                f"Expected input of shape (B, {self.in_channels}, {self.window_len}), got {tuple(x.shape)}"
            )
        branches = []
        for conv, bn in zip(self.convs, self.conv_bns, strict=True):
            # Valid Conv1d + ReLU + global max-pool matches Keras Conv2D(k, 21) + MaxPool2D(L-k+1, 1)
            pooled = F.relu(conv(x)).amax(dim=-1)
            branches.append(bn(pooled))
        h = torch.cat(branches, dim=1)
        for fc, bn in zip(self.fcs, self.fc_bns, strict=True):
            h = F.relu(bn(fc(h)))
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


@dataclass
class DeepECCascade:
    """Three-stage DeepEC CNN ensemble (binary enzyme gate, 3-digit EC, and 4-digit EC)."""

    binary_cnn: DeepECCNN
    ec3_cnn: DeepECCNN
    ec4_cnn: DeepECCNN
    terms_3d: tuple[str, ...]
    terms_4d: tuple[str, ...]

    def __post_init__(self) -> None:
        self.terms_3d = tuple(str(t) for t in self.terms_3d)
        self.terms_4d = tuple(str(t) for t in self.terms_4d)
        if self.binary_cnn.num_classes != 2:
            raise ValueError("binary_cnn must have exactly 2 output units [non-enzyme, enzyme]")
        if self.ec3_cnn.num_classes != len(self.terms_3d):
            raise ValueError("ec3_cnn output dimension must match len(terms_3d)")
        if self.ec4_cnn.num_classes != len(self.terms_4d):
            raise ValueError("ec4_cnn output dimension must match len(terms_4d)")
        if len(set(self.terms_3d)) != len(self.terms_3d):
            raise ValueError("Duplicate 3-digit EC labels")
        if len(set(self.terms_4d)) != len(self.terms_4d):
            raise ValueError("Duplicate 4-digit EC labels")


@dataclass(frozen=True)
class HomologyHit:
    """One sequence alignment hit against the reference enzyme database."""

    query_id: str
    ec_number: str
    score: float
    pident: float
    qlen: int
    aln_len: int

    @property
    def coverage(self) -> float:
        return (float(self.aln_len) / float(self.qlen) * 100.0) if self.qlen > 0 else 0.0


@dataclass(frozen=True)
class CascadeResult:
    """Aggregated per-query DeepEC predictions before and after homology fallback."""

    query_ids: tuple[str, ...]
    enzyme_scores: np.ndarray  # (Q,) float32
    is_enzyme: np.ndarray  # (Q,) bool
    scores_3d: np.ndarray  # (Q, M3) float32
    calls_3d: np.ndarray  # (Q, M3) bool
    scores_4d: np.ndarray  # (Q, M4) float32
    dl_calls_4d: np.ndarray  # (Q, M4) bool
    final_calls_4d: np.ndarray  # (Q, M4) bool (for homology ECs inside terms_4d)
    used_homology: np.ndarray  # (Q,) bool
    records: tuple[tuple[str, str, float, str], ...]  # (query_id, ec_number, score, source)


def _predict_cnn_windows(
    model: DeepECCNN,
    x_windows: np.ndarray,
    *,
    batch_size: int = 128,
    device: str = "cpu",
) -> np.ndarray:
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    n = len(x_windows)
    out = np.empty((n, model.num_classes), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            xb = torch.as_tensor(x_windows[start:end], dtype=torch.float32, device=dev)
            out[start:end] = model(xb).cpu().numpy()
    return out


def parse_homology_tsv(path: Path) -> list[HomologyHit]:
    """Read DIAMOND/BLASTP outfmt-6 hits (``qseqid sseqid evalue score qlen slen length pident``)."""
    hits: list[HomologyHit] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if row[0].lower() in ("qseqid", "query_id", "query"):
                continue
            if len(row) >= 8:
                qid = row[0].strip()
                sseqid = row[1].strip()
                ec_num = sseqid.split("|")[1].strip() if "|" in sseqid else sseqid
                score = float(row[3])
                qlen = int(float(row[4]))
                aln_len = int(float(row[6]))
                pident = float(row[7])
                hits.append(
                    HomologyHit(
                        query_id=qid,
                        ec_number=ec_num,
                        score=score,
                        pident=pident,
                        qlen=qlen,
                        aln_len=aln_len,
                    )
                )
            elif len(row) == 6:
                qid, ec_num, score_s, pident_s, qlen_s, aln_s = [c.strip() for c in row]
                if "|" in ec_num:
                    ec_num = ec_num.split("|")[1].strip()
                hits.append(
                    HomologyHit(
                        query_id=qid,
                        ec_number=ec_num,
                        score=float(score_s),
                        pident=float(pident_s),
                        qlen=int(float(qlen_s)),
                        aln_len=int(float(aln_s)),
                    )
                )
            else:
                raise ValueError(f"Expected 8 (DIAMOND outfmt 6) or 6 columns in {path}, got {len(row)}")
    return hits


def select_best_homology_hits(
    candidate_ids: Sequence[str],
    hits: Sequence[HomologyHit],
    *,
    min_identity: float = 50.0,
    min_coverage: float = 75.0,
) -> dict[str, tuple[str, float]]:
    """Select the single highest-scoring alignment hit per candidate query meeting thresholds."""
    wanted = set(candidate_ids)
    best: dict[str, tuple[str, float]] = {}
    for hit in hits:
        if hit.query_id not in wanted:
            continue
        if hit.pident < min_identity or hit.coverage < min_coverage:
            continue
        prev = best.get(hit.query_id)
        if prev is None or hit.score > prev[1]:
            best[hit.query_id] = (hit.ec_number, float(hit.score))
    return best


def predict_cascade(
    cascade: DeepECCascade,
    windowed: WindowedQueries,
    *,
    enzyme_threshold: float = 0.5,
    ec_threshold: float = 0.5,
    parent_match: str = "exact",
    homology_hits: Sequence[HomologyHit] | None = None,
    homology_min_identity: float = 50.0,
    homology_min_coverage: float = 75.0,
    batch_size: int = 128,
    device: str = "cpu",
) -> CascadeResult:
    """Run all three DeepEC CNNs across windows, apply 3d-4d hierarchy gating and homology fallback."""
    q_count = len(windowed.valid_ids)
    m3 = len(cascade.terms_3d)
    m4 = len(cascade.terms_4d)

    enzyme_scores = np.zeros(q_count, dtype=np.float32)
    is_enzyme = np.zeros(q_count, dtype=bool)
    scores_3d = np.zeros((q_count, m3), dtype=np.float32)
    calls_3d = np.zeros((q_count, m3), dtype=bool)
    scores_4d = np.zeros((q_count, m4), dtype=np.float32)
    raw_calls_4d = np.zeros((q_count, m4), dtype=bool)

    if len(windowed.window_sequences) > 0:
        x_win = encode_deepec_onehot(
            windowed.window_sequences, window_len=cascade.binary_cnn.window_len
        )
        p_bin = _predict_cnn_windows(cascade.binary_cnn, x_win, batch_size=batch_size, device=device)
        p_3d = _predict_cnn_windows(cascade.ec3_cnn, x_win, batch_size=batch_size, device=device)
        p_4d = _predict_cnn_windows(cascade.ec4_cnn, x_win, batch_size=batch_size, device=device)

        win_enz = p_bin[:, 1] > enzyme_threshold
        win_3d = p_3d >= ec_threshold
        win_4d = p_4d >= ec_threshold

        for w_idx, q_idx in enumerate(windowed.window_to_query.tolist()):
            if p_bin[w_idx, 1] > enzyme_scores[q_idx]:
                enzyme_scores[q_idx] = p_bin[w_idx, 1]
            if win_enz[w_idx]:
                is_enzyme[q_idx] = True
            scores_3d[q_idx] = np.maximum(scores_3d[q_idx], p_3d[w_idx])
            calls_3d[q_idx] |= win_3d[w_idx]
            scores_4d[q_idx] = np.maximum(scores_4d[q_idx], p_4d[w_idx])
            raw_calls_4d[q_idx] |= win_4d[w_idx]

    parent_indices = match_ec3_to_ec4(cascade.terms_3d, cascade.terms_4d, mode=parent_match)
    dl_calls_4d = np.zeros((q_count, m4), dtype=bool)
    for q_idx in range(q_count):
        if not is_enzyme[q_idx]:
            continue
        cand_cols = np.flatnonzero(raw_calls_4d[q_idx])
        for c4 in cand_cols.tolist():
            p3_tuple = parent_indices[c4]
            if p3_tuple and any(calls_3d[q_idx, p3] for p3 in p3_tuple):
                dl_calls_4d[q_idx, c4] = True

    final_calls_4d = dl_calls_4d.copy()
    used_homology = np.zeros(q_count, dtype=bool)
    term4_to_idx = {t: i for i, t in enumerate(cascade.terms_4d)}
    records: list[tuple[str, str, float, str]] = []

    fallback_candidates = [
        windowed.valid_ids[q_idx]
        for q_idx in range(q_count)
        if is_enzyme[q_idx] and not np.any(dl_calls_4d[q_idx])
    ]
    best_hits = (
        select_best_homology_hits(
            fallback_candidates,
            homology_hits,
            min_identity=homology_min_identity,
            min_coverage=homology_min_coverage,
        )
        if (homology_hits and fallback_candidates)
        else {}
    )

    for q_idx, qid in enumerate(windowed.valid_ids):
        called_cols = np.flatnonzero(dl_calls_4d[q_idx])
        if len(called_cols) > 0:
            for c4 in called_cols.tolist():
                records.append((qid, cascade.terms_4d[c4], float(scores_4d[q_idx, c4]), "cnn"))
        elif qid in best_hits:
            ec_hit, hit_score = best_hits[qid]
            used_homology[q_idx] = True
            if ec_hit in term4_to_idx:
                final_calls_4d[q_idx, term4_to_idx[ec_hit]] = True
            records.append((qid, ec_hit, float(hit_score), "homology"))

    return CascadeResult(
        query_ids=windowed.valid_ids,
        enzyme_scores=enzyme_scores,
        is_enzyme=is_enzyme,
        scores_3d=scores_3d,
        calls_3d=calls_3d,
        scores_4d=scores_4d,
        dl_calls_4d=dl_calls_4d,
        final_calls_4d=final_calls_4d,
        used_homology=used_homology,
        records=tuple(records),
    )


@torch.no_grad()
def load_keras_deepec(model: DeepECCNN, source: str | Path | Mapping[str, Any]) -> None:
    """Load original DeepEC Keras ``.h5`` weights into a PyTorch ``DeepECCNN`` instance."""
    layers = _extract_h5_layers(source)
    n_branches = len(model.kernel_sizes)

    for b_idx in range(n_branches):
        conv_name = f"conv2d_{b_idx + 1}"
        bn_name = f"batch_normalization_{b_idx + 1}"
        if conv_name not in layers or bn_name not in layers:
            raise ValueError(f"Missing {conv_name!r} or {bn_name!r} in DeepEC Keras checkpoint")
        k_arr, b_arr = layers[conv_name]
        # Keras Conv2D kernel (k, 21, 1, F) -> PyTorch Conv1d (F, 21, k)
        if k_arr.ndim == 4 and k_arr.shape[2] == 1:
            k_pt = np.transpose(k_arr[:, :, 0, :], (2, 1, 0))
        elif k_arr.ndim == 3:
            k_pt = np.transpose(k_arr, (2, 1, 0))
        else:
            raise ValueError(f"Unexpected Conv2D kernel shape {k_arr.shape} in {conv_name}")
        target_conv = model.convs[b_idx]
        if k_pt.shape != tuple(target_conv.weight.shape):
            raise ValueError(
                f"Kernel shape mismatch in {conv_name}: {k_pt.shape} vs {tuple(target_conv.weight.shape)}"
            )
        target_conv.weight.copy_(torch.as_tensor(k_pt))
        target_conv.bias.copy_(torch.as_tensor(b_arr))

        gamma, beta, mean, var = layers[bn_name]
        target_bn = model.conv_bns[b_idx]
        target_bn.weight.copy_(torch.as_tensor(gamma))
        target_bn.bias.copy_(torch.as_tensor(beta))
        target_bn.running_mean.copy_(torch.as_tensor(mean))
        target_bn.running_var.copy_(torch.as_tensor(var))

    for h_idx in range(model.hidden_layers):
        dense_name = f"dense_{h_idx + 1}"
        bn_name = f"batch_normalization_{n_branches + h_idx + 1}"
        if dense_name not in layers or bn_name not in layers:
            raise ValueError(f"Missing {dense_name!r} or {bn_name!r} in DeepEC Keras checkpoint")
        w_arr, b_arr = layers[dense_name]
        w_pt = w_arr.T
        if w_pt.shape != tuple(model.fcs[h_idx].weight.shape):
            raise ValueError(
                f"Dense shape mismatch in {dense_name}: {w_pt.shape} vs "
                f"{tuple(model.fcs[h_idx].weight.shape)}"
            )
        model.fcs[h_idx].weight.copy_(torch.as_tensor(w_pt))
        model.fcs[h_idx].bias.copy_(torch.as_tensor(b_arr))

        gamma, beta, mean, var = layers[bn_name]
        target_bn = model.fc_bns[h_idx]
        target_bn.weight.copy_(torch.as_tensor(gamma))
        target_bn.bias.copy_(torch.as_tensor(beta))
        target_bn.running_mean.copy_(torch.as_tensor(mean))
        target_bn.running_var.copy_(torch.as_tensor(var))

    head_name = f"dense_{model.hidden_layers + 1}"
    if head_name not in layers:
        raise ValueError(f"Missing output layer {head_name!r} in DeepEC Keras checkpoint")
    hw_arr, hb_arr = layers[head_name]
    hw_pt = hw_arr.T
    if hw_pt.shape != tuple(model.head.weight.shape):
        raise ValueError(
            f"Output head shape mismatch: {hw_pt.shape} vs {tuple(model.head.weight.shape)}"
        )
    model.head.weight.copy_(torch.as_tensor(hw_pt))
    model.head.bias.copy_(torch.as_tensor(hb_arr))


def save_cascade_npz(cascade: DeepECCascade, path: str | Path) -> None:
    """Save all three DeepEC CNNs and EC vocabularies to an ``allow_pickle=False`` NPZ file."""
    ref = cascade.binary_cnn
    arrays: dict[str, np.ndarray] = {
        "terms_3d": np.asarray(cascade.terms_3d, dtype="U32"),
        "terms_4d": np.asarray(cascade.terms_4d, dtype="U32"),
        "kernel_sizes": np.asarray(ref.kernel_sizes, dtype=np.int64),
        "arch_ints": np.asarray(
            [ref.in_channels, ref.window_len, ref.conv_filters, ref.hidden_dim, ref.hidden_layers],
            dtype=np.int64,
        ),
        "arch_floats": np.asarray([ref.bn_eps, ref.bn_momentum], dtype=np.float64),
    }
    for prefix, net in (
        ("binary", cascade.binary_cnn),
        ("ec3", cascade.ec3_cnn),
        ("ec4", cascade.ec4_cnn),
    ):
        for name, tensor in net.state_dict().items():
            if tensor.dtype in (torch.float16, torch.float32, torch.float64):
                arrays[f"{prefix}.{name}"] = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
            else:
                arrays[f"{prefix}.{name}"] = tensor.detach().cpu().numpy()
    np.savez(Path(path), **arrays)


@torch.no_grad()
def load_cascade_npz(path: str | Path) -> DeepECCascade:
    """Reconstruct a ``DeepECCascade`` and its weights from an ``allow_pickle=False`` NPZ file."""
    with np.load(Path(path), allow_pickle=False) as data:
        terms_3d = tuple(str(x) for x in data["terms_3d"].tolist())
        terms_4d = tuple(str(x) for x in data["terms_4d"].tolist())
        kernels = tuple(int(k) for k in data["kernel_sizes"].tolist())
        in_ch, win_len, filters, hid_dim, hid_layers = [int(v) for v in data["arch_ints"].tolist()]
        bn_eps, bn_mom = [float(v) for v in data["arch_floats"].tolist()]

        common = dict(
            in_channels=in_ch,
            window_len=win_len,
            conv_filters=filters,
            kernel_sizes=kernels,
            hidden_dim=hid_dim,
            hidden_layers=hid_layers,
            bn_eps=bn_eps,
            bn_momentum=bn_mom,
        )
        binary_cnn = DeepECCNN(2, **common)
        ec3_cnn = DeepECCNN(len(terms_3d), **common)
        ec4_cnn = DeepECCNN(len(terms_4d), **common)

        for prefix, net in (("binary", binary_cnn), ("ec3", ec3_cnn), ("ec4", ec4_cnn)):
            state = net.state_dict()
            for name, target in state.items():
                key = f"{prefix}.{name}"
                if key not in data:
                    raise ValueError(f"Missing parameter {key!r} in DeepEC NPZ archive")
                arr = np.asarray(data[key])
                if arr.shape != tuple(target.shape):
                    raise ValueError(f"Shape mismatch for {key}: {arr.shape} vs {tuple(target.shape)}")
                if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite values in {key}")
                target.copy_(torch.as_tensor(arr, dtype=target.dtype, device=target.device))

    binary_cnn.eval()
    ec3_cnn.eval()
    ec4_cnn.eval()
    return DeepECCascade(
        binary_cnn=binary_cnn,
        ec3_cnn=ec3_cnn,
        ec4_cnn=ec4_cnn,
        terms_3d=terms_3d,
        terms_4d=terms_4d,
    )


def fit_deepec_cnn(
    model: DeepECCNN,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    val_fraction: float = 0.1,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a single DeepEC CNN with Adam and binary cross-entropy, restoring best validation loss."""
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32)
    if len(x_arr) == 0 or len(x_arr) != len(y_arr):
        raise ValueError("x_train and y_train must be non-empty with equal sample counts")
    if y_arr.shape != (len(x_arr), model.num_classes):
        raise ValueError(f"Expected y_train shape ({len(x_arr)}, {model.num_classes}), got {y_arr.shape}")

    if x_val is None or y_val is None:
        if len(x_arr) >= 2 and 0.0 < val_fraction < 1.0:
            n_val = max(1, int(round(len(x_arr) * val_fraction)))
            n_val = min(n_val, len(x_arr) - 1)
            perm = rng.permutation(len(x_arr))
            v_idx, tr_idx = perm[:n_val], perm[n_val:]
            xv, yv = x_arr[v_idx], y_arr[v_idx]
            x_arr, y_arr = x_arr[tr_idx], y_arr[tr_idx]
        else:
            xv, yv = x_arr, y_arr
    else:
        xv = np.asarray(x_val, dtype=np.float32)
        yv = np.asarray(y_val, dtype=np.float32)

    dev = torch.device(device)
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    final_train = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_arr))
        tr_total = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            if len(idx) == 1 and len(x_arr) > 1:
                # Avoid single-sample BatchNorm1d error on trailing batch of size 1.
                model.eval()
            else:
                model.train()
            xb = torch.as_tensor(x_arr[idx], dtype=torch.float32, device=dev)
            yb = torch.as_tensor(y_arr[idx], dtype=torch.float32, device=dev)
            optimizer.zero_grad()
            logits = model.forward_logits(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            optimizer.step()
            tr_total += float(loss.item()) * len(idx)
        final_train = tr_total / len(x_arr)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for start in range(0, len(xv), batch_size):
                end = min(len(xv), start + batch_size)
                xb = torch.as_tensor(xv[start:end], dtype=torch.float32, device=dev)
                yb = torch.as_tensor(yv[start:end], dtype=torch.float32, device=dev)
                v_loss = F.binary_cross_entropy_with_logits(model.forward_logits(xb), yb)
                val_total += float(v_loss.item()) * (end - start)
        val_loss = val_total / len(xv)
        if val_loss <= best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return {
        "epochs_ran": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "final_train_loss": float(final_train),
        "train_examples": int(len(x_arr)),
        "val_examples": int(len(xv)),
        "device": str(dev),
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def derive_ec3_targets(
    labels_4d: np.ndarray,
    terms_3d: Sequence[str],
    terms_4d: Sequence[str],
) -> np.ndarray:
    """Project multi-label 4-digit EC annotations ``(N, M4)`` onto 3-digit parent classes ``(N, M3)``."""
    y4 = np.asarray(labels_4d, dtype=np.float32) > 0.5
    y3 = np.zeros((len(y4), len(terms_3d)), dtype=np.float32)
    mapping = match_ec3_to_ec4(terms_3d, terms_4d, mode="exact")
    for c4, p3_indices in enumerate(mapping):
        if p3_indices:
            pos = y4[:, c4]
            for p3 in p3_indices:
                y3[pos, p3] = 1.0
    return y3


def fit_deepec_cascade(
    cascade: DeepECCascade,
    sequences: Sequence[str],
    labels_4d: np.ndarray,
    *,
    is_enzyme: np.ndarray | None = None,
    labels_3d: np.ndarray | None = None,
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    val_fraction: float = 0.1,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train all three CNNs of a ``DeepECCascade`` from sequences and 4-digit EC label matrices."""
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    x = encode_deepec_onehot(sequences, window_len=cascade.binary_cnn.window_len)
    y4 = (np.asarray(labels_4d, dtype=np.float32) > 0.5).astype(np.float32)
    enz_flag = (
        (np.asarray(is_enzyme, dtype=np.float32) > 0.5).astype(np.float32)
        if is_enzyme is not None
        else np.any(y4 > 0.5, axis=1).astype(np.float32)
    )
    y_bin = np.stack([1.0 - enz_flag, enz_flag], axis=1)
    y3 = (
        (np.asarray(labels_3d, dtype=np.float32) > 0.5).astype(np.float32)
        if labels_3d is not None
        else derive_ec3_targets(y4, cascade.terms_3d, cascade.terms_4d)
    )

    common = dict(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        val_fraction=val_fraction,
        device=device,
    )
    bin_log = fit_deepec_cnn(cascade.binary_cnn, x, y_bin, seed=seed, **common)
    enz_rows = enz_flag > 0.5
    x_enz = x[enz_rows] if np.any(enz_rows) else x
    y3_enz = y3[enz_rows] if np.any(enz_rows) else y3
    y4_enz = y4[enz_rows] if np.any(enz_rows) else y4
    ec3_log = fit_deepec_cnn(cascade.ec3_cnn, x_enz, y3_enz, seed=seed + 1, **common)
    ec4_log = fit_deepec_cnn(cascade.ec4_cnn, x_enz, y4_enz, seed=seed + 2, **common)
    return {"binary_cnn": bin_log, "ec3_cnn": ec3_log, "ec4_cnn": ec4_log}


def evaluate_ec_calls(calls: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compute micro precision, recall, F1, and macro F1 over active EC classes."""
    pred_b = np.asarray(calls, dtype=bool)
    true_b = np.asarray(truth, dtype=np.float32) > 0.5
    if pred_b.shape != true_b.shape:
        raise ValueError(f"Prediction shape {pred_b.shape} != truth shape {true_b.shape}")
    tp = float((pred_b & true_b).sum())
    fp = float((pred_b & ~true_b).sum())
    fn = float((~pred_b & true_b).sum())
    micro_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    micro_f1 = 2.0 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    per_class_f1: list[float] = []
    for col in range(true_b.shape[1]):
        if not np.any(true_b[:, col]) and not np.any(pred_b[:, col]):
            continue
        ctp = float((pred_b[:, col] & true_b[:, col]).sum())
        cfp = float((pred_b[:, col] & ~true_b[:, col]).sum())
        cfn = float((~pred_b[:, col] & true_b[:, col]).sum())
        denom = 2.0 * ctp + cfp + cfn
        per_class_f1.append((2.0 * ctp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(per_class_f1)) if per_class_f1 else 0.0
    return {
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
    }


def _hardware_info(device: str) -> dict[str, Any]:
    return {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
    }


def _build_or_load_cascade(
    root: Path,
    out: Path,
    cfg: Mapping[str, Any],
) -> tuple[DeepECCascade, str, dict[str, Any] | None]:
    cascade_npz = root / "cascade_weights.npz"
    bin_h5 = root / "Binary_class.h5"
    ec3_h5 = root / "DeepEC_3d.h5"
    ec4_h5 = root / "DeepEC_4d.h5"
    t3_txt = root / "terms_3d.txt"
    t4_txt = root / "terms_4d.txt"
    train_npz = root / "train.npz"

    if bool(cfg.get("train", False)):
        if os.environ.get("PROTFUNC_NO_TRAIN"):
            raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
        if not train_npz.is_file():
            raise FileNotFoundError(f"train=True requires {train_npz}")
        with np.load(train_npz, allow_pickle=False) as tr:
            tr_seqs = [str(s) for s in tr["sequences"].tolist()]
            terms_3d = tuple(str(x) for x in tr["terms_3d"].tolist())
            terms_4d = tuple(str(x) for x in tr["terms_4d"].tolist())
            labels_4d = np.asarray(tr["labels_4d"], dtype=np.float32)
            is_enz = np.asarray(tr["is_enzyme"], dtype=np.float32) if "is_enzyme" in tr else None
            labels_3d = np.asarray(tr["labels_3d"], dtype=np.float32) if "labels_3d" in tr else None
        common = dict(
            window_len=int(cfg["window_len"]),
            conv_filters=int(cfg["conv_filters"]),
            kernel_sizes=tuple(int(k) for k in cfg["kernel_sizes"]),
            hidden_dim=int(cfg["hidden_dim"]),
            hidden_layers=int(cfg["hidden_layers"]),
            bn_eps=float(cfg["bn_eps"]),
            bn_momentum=float(cfg["bn_momentum"]),
        )
        torch.manual_seed(int(cfg["seed"]))
        cascade = DeepECCascade(
            binary_cnn=DeepECCNN(2, **common),
            ec3_cnn=DeepECCNN(len(terms_3d), **common),
            ec4_cnn=DeepECCNN(len(terms_4d), **common),
            terms_3d=terms_3d,
            terms_4d=terms_4d,
        )
        train_log = fit_deepec_cascade(
            cascade,
            tr_seqs,
            labels_4d,
            is_enzyme=is_enz,
            labels_3d=labels_3d,
            epochs=int(cfg["epochs"]),
            batch_size=int(cfg["batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            val_fraction=float(cfg["val_fraction"]),
            seed=int(cfg["seed"]),
            device=str(cfg.get("device", "cpu")),
        )
        save_cascade_npz(cascade, out / "cascade_weights.npz")
        return cascade, "train_and_predict", train_log

    if cascade_npz.is_file():
        return load_cascade_npz(cascade_npz), "inference", None

    if bin_h5.is_file() and ec3_h5.is_file() and ec4_h5.is_file():
        if not (t3_txt.is_file() and t4_txt.is_file()):
            raise FileNotFoundError(
                "Loading Keras .h5 checkpoints requires plain-text terms_3d.txt and terms_4d.txt "
                "in root (avoiding pickled MultiLabelBinarizer files)"
            )
        terms_3d = tuple(ln.strip() for ln in t3_txt.read_text(encoding="utf-8").splitlines() if ln.strip())
        terms_4d = tuple(ln.strip() for ln in t4_txt.read_text(encoding="utf-8").splitlines() if ln.strip())
        common = dict(
            window_len=int(cfg["window_len"]),
            conv_filters=int(cfg["conv_filters"]),
            kernel_sizes=tuple(int(k) for k in cfg["kernel_sizes"]),
            hidden_dim=int(cfg["hidden_dim"]),
            hidden_layers=int(cfg["hidden_layers"]),
            bn_eps=float(cfg["bn_eps"]),
            bn_momentum=float(cfg["bn_momentum"]),
        )
        binary_cnn = DeepECCNN(2, **common)
        ec3_cnn = DeepECCNN(len(terms_3d), **common)
        ec4_cnn = DeepECCNN(len(terms_4d), **common)
        load_keras_deepec(binary_cnn, bin_h5)
        load_keras_deepec(ec3_cnn, ec3_h5)
        load_keras_deepec(ec4_cnn, ec4_h5)
        return (
            DeepECCascade(
                binary_cnn=binary_cnn.eval(),
                ec3_cnn=ec3_cnn.eval(),
                ec4_cnn=ec4_cnn.eval(),
                terms_3d=terms_3d,
                terms_4d=terms_4d,
            ),
            "inference",
            None,
        )

    raise FileNotFoundError(
        f"No DeepEC weights found in {root}; expected cascade_weights.npz or "
        "Binary_class.h5 + DeepEC_3d.h5 + DeepEC_4d.h5 + terms_3d.txt + terms_4d.txt"
    )


def run(root: Path, out: Path, aspect: str, config: dict) -> dict[str, Any]:
    """Execute DeepEC 3-CNN cascade + homology fallback on ``root`` and write outputs to ``out``.

    Supported inputs in ``root`` (all NPZ files read with ``allow_pickle=False``):
    - Queries: ``inputs.npz`` (``ids``, ``sequences``, optional ``labels_4d``) or
      ``sequences.fasta`` / ``queries.fasta``.
    - Weights: ``cascade_weights.npz`` (all three CNNs + ``terms_3d`` + ``terms_4d``), or original
      Keras ``Binary_class.h5``, ``DeepEC_3d.h5``, ``DeepEC_4d.h5`` with ``terms_3d.txt`` and
      ``terms_4d.txt``, or ``train: true`` in ``config`` with ``train.npz``.
    - Homology fallback (optional): ``hits.tsv`` (DIAMOND outfmt 6) or ``hits.npz``
      (``query_ids``, ``ec_numbers``, ``scores``, ``pident``, ``qlen``, ``aln_len``).
    """
    t0 = time.perf_counter()
    root, out = Path(root), Path(out)
    if aspect != "ec":
        raise ValueError(f"DeepEC supports only aspect='ec', got {aspect!r}")
    if not out.is_dir():
        raise FileNotFoundError(f"Output directory {out} does not exist")

    unknown = set(config or {}) - DEFAULT_PARAMS.keys() - {"train", "device"}
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {sorted(unknown)}")
    cfg = dict(DEFAULT_PARAMS)
    cfg.update(config or {})
    if not isinstance(cfg.get("train", False), bool):
        raise ValueError("train must be a boolean")
    device = str(cfg.get("device", "cpu"))

    cascade, mode, train_log = _build_or_load_cascade(root, out, cfg)

    inputs_npz = root / "inputs.npz"
    fasta_path = root / "sequences.fasta"
    if not fasta_path.is_file():
        fasta_path = root / "queries.fasta"

    raw_labels_4d: np.ndarray | None = None
    if inputs_npz.is_file():
        with np.load(inputs_npz, allow_pickle=False) as inp:
            raw_ids = [str(x) for x in inp["ids"].tolist()]
            raw_seqs = [str(s) for s in inp["sequences"].tolist()]
            if "labels_4d" in inp:
                raw_labels_4d = np.asarray(inp["labels_4d"], dtype=np.float32)
    elif fasta_path.is_file():
        raw_ids, raw_seqs = read_fasta(fasta_path)
    else:
        raise FileNotFoundError(
            f"Missing query inputs in {root}; expected inputs.npz, sequences.fasta, or queries.fasta"
        )

    windowed = preprocess_windows(
        raw_ids,
        raw_seqs,
        min_seq_len=int(cfg["min_seq_len"]),
        window_len=cascade.binary_cnn.window_len,
        window_stride=int(cfg["window_stride"]),
    )

    hits: list[HomologyHit] = []
    hits_tsv = root / "hits.tsv"
    hits_npz = root / "hits.npz"
    if hits_npz.is_file():
        with np.load(hits_npz, allow_pickle=False) as hdata:
            for qid, ec_num, sc, pid, ql, al in zip(
                hdata["query_ids"].tolist(),
                hdata["ec_numbers"].tolist(),
                hdata["scores"].tolist(),
                hdata["pident"].tolist(),
                hdata["qlen"].tolist(),
                hdata["aln_len"].tolist(),
                strict=True,
            ):
                hits.append(
                    HomologyHit(
                        query_id=str(qid),
                        ec_number=str(ec_num),
                        score=float(sc),
                        pident=float(pid),
                        qlen=int(ql),
                        aln_len=int(al),
                    )
                )
    elif hits_tsv.is_file():
        hits = parse_homology_tsv(hits_tsv)

    result = predict_cascade(
        cascade,
        windowed,
        enzyme_threshold=float(cfg["enzyme_threshold"]),
        ec_threshold=float(cfg["ec_threshold"]),
        parent_match=str(cfg["parent_match"]),
        homology_hits=hits,
        homology_min_identity=float(cfg["homology_min_identity"]),
        homology_min_coverage=float(cfg["homology_min_coverage"]),
        batch_size=int(cfg["batch_size"]),
        device=device,
    )

    np.savez(
        out / "predictions.npz",
        ids=np.asarray(result.query_ids, dtype="U128"),
        enzyme_scores=result.enzyme_scores,
        is_enzyme=result.is_enzyme,
        terms_3d=np.asarray(cascade.terms_3d, dtype="U32"),
        scores_3d=result.scores_3d,
        calls_3d=result.calls_3d.astype(np.uint8),
        terms_4d=np.asarray(cascade.terms_4d, dtype="U32"),
        scores_4d=result.scores_4d,
        dl_calls_4d=result.dl_calls_4d.astype(np.uint8),
        final_calls_4d=result.final_calls_4d.astype(np.uint8),
        used_homology=result.used_homology,
    )

    with (out / "DeepEC_Result.tsv").open("w", encoding="utf-8") as handle:
        handle.write("Query ID\tPredicted EC number\tScore\tSource\n")
        for qid, ec_num, sc, src in result.records:
            handle.write(f"{qid}\t{ec_num}\t{sc:.6f}\t{src}\n")

    metrics: dict[str, float] | None = None
    if raw_labels_4d is not None and len(result.query_ids) > 0:
        valid_id_set = set(result.query_ids)
        keep_rows = [i for i, pid in enumerate(raw_ids) if pid in valid_id_set]
        if len(keep_rows) == len(result.query_ids):
            metrics = evaluate_ec_calls(result.final_calls_4d, raw_labels_4d[keep_rows])

    cnn_assigned = int(np.any(result.dl_calls_4d, axis=1).sum()) if len(result.query_ids) > 0 else 0
    pred_enzymes = int(result.is_enzyme.sum())
    homology_candidates = pred_enzymes - cnn_assigned
    homology_assigned = int(result.used_homology.sum())

    limitations = [
        f"Sequences shorter than {int(cfg['min_seq_len'])} aa or with residues outside "
        "ACDEFGHIKLMNPQRSTVWYX are excluded.",
        "Original DeepEC pre-dates EC class 7 (translocases) unless retrained with an expanded vocabulary.",
        "Homology fallback runs only on CNN-1 predicted enzymes without an accepted 3d+4d CNN call.",
    ]
    if windowed.c_terminal_remainder_queries > 0:
        limitations.append(
            f"Sliding windows (length {cascade.binary_cnn.window_len}, stride {int(cfg['window_stride'])}) "
            f"drop trailing C-terminal remainders (< stride) on {windowed.c_terminal_remainder_queries} "
            "long queries, matching upstream preprocessing."
        )
    if not hits:
        limitations.append("No precomputed homology hits supplied; predictions come from the 3-CNN cascade.")

    elapsed = float(time.perf_counter() - t0)
    summary: dict[str, Any] = {
        "method": "deepec",
        "protocol": "reference",
        "aspect": aspect,
        "mode": mode,
        "total_queries": int(len(raw_ids)),
        "valid_queries": int(len(result.query_ids)),
        "skipped_short": int(windowed.skipped_short),
        "skipped_invalid_aa": int(windowed.skipped_invalid_aa),
        "windowed_long_queries": int(windowed.windowed_long_queries),
        "c_terminal_remainder_queries": int(windowed.c_terminal_remainder_queries),
        "total_windows": int(len(windowed.window_sequences)),
        "num_terms_3d": int(len(cascade.terms_3d)),
        "num_terms_4d": int(len(cascade.terms_4d)),
        "enzyme_threshold": float(cfg["enzyme_threshold"]),
        "ec_threshold": float(cfg["ec_threshold"]),
        "parent_match": str(cfg["parent_match"]),
        "predicted_enzymes": pred_enzymes,
        "cnn_assigned_queries": cnn_assigned,
        "cnn_total_ec_calls": int(result.dl_calls_4d.sum()),
        "homology_hits_supplied": int(len(hits)),
        "homology_candidates": int(homology_candidates),
        "homology_assigned_queries": homology_assigned,
        "unassigned_enzymes": int(homology_candidates - homology_assigned),
        "total_final_ec_calls": int(len(result.records)),
        "metrics": metrics,
        "training": train_log,
        "hardware": _hardware_info(device),
        "elapsed_seconds": elapsed,
        "limitations": limitations,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
