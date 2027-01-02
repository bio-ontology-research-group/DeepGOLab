"""DeepGraphGO's weighted incoming messages, implemented without legacy DGL NodeFlow."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def incoming(graph, top, *, normalization="asymmetric", self_loop=1.0):
    """Keep the strongest row edges, then normalize with the requested degree order."""
    if (
        graph.shape[0] != graph.shape[1]
        or top <= 0
        or not np.isfinite(self_loop)
        or self_loop <= 0
        or not np.isfinite(graph.data).all()
        or (graph.data < 0).any()
    ):
        raise ValueError("Expected square nonnegative interaction matrix, positive self-loop and positive fan-in")
    if normalization not in ("asymmetric", "symmetric", "row", "none"):
        raise ValueError(f"Unsupported graph normalization {normalization!r}")
    graph = (graph + sp.eye(graph.shape[0], format="csr") * float(self_loop)).tocsr()
    graph.sort_indices()
    # Stable descending order by (weight, index). Preserve ties at the cutoff exactly.
    col = np.empty(min(graph.nnz, graph.shape[0] * top), dtype=np.int32)
    values = np.empty_like(col, dtype=np.float64)
    ends = [0]
    for start, stop in zip(graph.indptr[:-1], graph.indptr[1:], strict=True):
        order = np.argsort(graph.data[start:stop], kind="stable")[::-1][:top] + start
        end = ends[-1] + len(order)
        col[ends[-1] : end] = graph.indices[order]
        values[ends[-1] : end] = graph.data[order]
        ends.append(end)
    trimmed = sp.csr_matrix((values[: ends[-1]], col[: ends[-1]], ends), shape=graph.shape)
    if (trimmed.diagonal() <= 0).any():
        raise ValueError("Missing residual edge after trimming")
    if normalization == "asymmetric":
        left = np.asarray(trimmed.sum(axis=0)).ravel() ** -0.5
        right = np.asarray(trimmed.sum(axis=1)).ravel() ** -0.5
        return (sp.diags(left) @ trimmed @ sp.diags(right)).astype("f4").tocsr()
    if normalization == "symmetric":
        deg = np.asarray(trimmed.sum(axis=1)).ravel() ** -0.5
        return (sp.diags(deg) @ trimmed @ sp.diags(deg)).astype("f4").tocsr()
    if normalization == "row":
        inv = np.asarray(trimmed.sum(axis=1)).ravel() ** -1.0
        return (sp.diags(inv) @ trimmed).astype("f4").tocsr()
    return trimmed.astype("f4").tocsr()


def neighbourhood(graph, features, nodes, depth):
    """Construct only the blocks needed for the requested outputs, keeping repeat queries."""
    blocks = []
    nodes = np.asarray(nodes, dtype=np.int64)
    if nodes.ndim != 1 or not len(nodes) or nodes.min() < 0 or nodes.max() >= graph.shape[0]:
        raise ValueError("Expected nonempty graph node indices")
    for _ in range(depth):
        rows = graph[nodes]
        sources, edges = np.unique(rows.indices, return_inverse=True)
        self_pos = np.searchsorted(sources, nodes)
        if np.any(self_pos == len(sources)) or not np.array_equal(sources[self_pos], nodes):
            raise ValueError("Missing self loop")
        blocks.append((edges.astype("i8"), rows.indptr.astype("i8"), rows.data.astype("f4"), self_pos))
        nodes = sources
    x = features[nodes]
    return [(x.indices.astype("i8"), x.indptr.astype("i8"), x.data.astype("f4")), *reversed(blocks)]


ACTIVATIONS = {
    "relu": torch.relu,
    "elu": nn.functional.elu,
    "gelu": nn.functional.gelu,
    "silu": nn.functional.silu,
    "tanh": torch.tanh,
}


class InteractionNetwork(nn.Module):
    """Domain embeddings followed by optional graph convolutions and independent term logits."""

    def __init__(
        self,
        domains,
        terms,
        hidden=512,
        depth=2,
        dropout=0.5,
        *,
        residual=True,
        activation="relu",
        input_pooling="sum",
    ):
        super().__init__()
        if depth < 0:
            raise ValueError("depth must be nonnegative")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation {activation!r}")
        if input_pooling not in ("sum", "mean", "max"):
            raise ValueError(f"Unsupported input pooling {input_pooling!r}")
        self.domains = nn.EmbeddingBag(domains, hidden, mode=input_pooling, include_last_offset=True)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(depth))
        self.head = nn.Linear(hidden, terms)
        self.dropout = nn.Dropout(dropout)
        self.residual = bool(residual)
        self.act = ACTIVATIONS[activation]
        self.input_pooling = input_pooling
        for layer in [self.domains, *self.layers, self.head]:
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, blocks):
        if len(blocks) != len(self.layers) + 1:
            raise ValueError("Expected one message block per graph layer")
        device = self.bias.device

        def move(block):
            return list(torch.as_tensor(array, device=device) for array in block)

        first = move(blocks[0])
        if self.input_pooling != "sum":
            if len(first) == 3 and not torch.all(first[2] == 1):
                raise ValueError(f"input_pooling={self.input_pooling!r} requires binary/unit feature weights")
            raw = self.domains(first[0], first[1])
        else:
            raw = self.domains(*first)
        h = self.dropout(self.act(raw + self.bias))
        for layer, block in zip(self.layers, blocks[1:], strict=True):
            edges, offsets, weights, own = move(block)
            aggregated = nn.functional.embedding_bag(
                edges, h, offsets, mode="sum", per_sample_weights=weights, include_last_offset=True
            )
            updated = self.dropout(self.act(layer(aggregated)))
            h = h[own] + updated if self.residual else updated
        return self.head(h)
