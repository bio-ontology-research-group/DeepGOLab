"""DeepGraphGO's weighted incoming messages, implemented without legacy DGL NodeFlow."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def incoming(graph, top):
    """Keep the strongest row edges, then follow the release's asymmetric degree order."""
    if (
        graph.shape[0] != graph.shape[1]
        or top <= 0
        or not np.isfinite(graph.data).all()
        or (graph.data < 0).any()
    ):
        raise ValueError("Expected square nonnegative interaction matrix and positive fan-in")
    graph = (graph + sp.eye(graph.shape[0], format="csr")).tocsr()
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
    left = np.asarray(trimmed.sum(axis=0)).ravel() ** -0.5
    right = np.asarray(trimmed.sum(axis=1)).ravel() ** -0.5
    return (sp.diags(left) @ trimmed @ sp.diags(right)).astype("f4").tocsr()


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


class InteractionNetwork(nn.Module):
    """Domain embeddings followed by residual graph convolutions and independent term logits."""

    def __init__(self, domains, terms, hidden=512, depth=2, dropout=0.5):
        super().__init__()
        self.domains = nn.EmbeddingBag(domains, hidden, mode="sum", include_last_offset=True)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(depth))
        self.head = nn.Linear(hidden, terms)
        self.dropout = nn.Dropout(dropout)
        for layer in [self.domains, *self.layers, self.head]:
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, blocks):
        if len(blocks) != len(self.layers) + 1:
            raise ValueError("Expected one message block per graph layer")
        device = self.bias.device

        def move(block):
            return (torch.as_tensor(array, device=device) for array in block)

        h = self.dropout(torch.relu(self.domains(*move(blocks[0])) + self.bias))
        for layer, block in zip(self.layers, blocks[1:], strict=True):
            edges, offsets, weights, own = move(block)
            aggregated = nn.functional.embedding_bag(
                edges, h, offsets, mode="sum", per_sample_weights=weights, include_last_offset=True
            )
            h = h[own] + self.dropout(torch.relu(layer(aggregated)))
        return self.head(h)
