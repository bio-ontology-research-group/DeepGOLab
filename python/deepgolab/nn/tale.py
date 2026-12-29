"""TALE joint sequence and label model for the published data/ours protocol."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, width, heads, inner, dropout):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.out = [nn.Linear(width, width, bias=False) for _ in range(4)]
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.Linear(width, inner), nn.ReLU(), self.drop, nn.Linear(inner, width))

    def forward(self, x, mask):
        batch, length, width = x.shape
        h = self.norm1(x)

        def heads(layer):
            return layer(h).view(batch, length, self.heads, -1).transpose(1, 2)

        attn = F.scaled_dot_product_attention(
            heads(self.query),
            heads(self.key),
            heads(self.value),
            attn_mask=mask[:, None, None, :],
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.out(attn.transpose(1, 2).reshape(batch, length, width)))
        # Only the feed-forward update and key positions are masked in the original.
        return x + self.drop(self.ff(self.norm2(x))) * mask.unsqueeze(-1)


class TALE(nn.Module):
    def __init__(self, cfg, ancestors, edges):
        super().__init__()
        self.bce_epsilon = cfg.get("bce_epsilon")
        if self.bce_epsilon is not None and not 0 < self.bce_epsilon < 0.5:
            raise ValueError("bce_epsilon must be between 0 and 0.5")
        width = cfg["hidden_size"]
        terms = len(ancestors)
        self.scale = math.sqrt(width)
        self.register_buffer("ancestors", torch.as_tensor(ancestors, dtype=torch.long))
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.long).T.contiguous())
        self.tokens = nn.Embedding(26, width, padding_idx=0)
        self.labels = nn.Embedding(terms + 1, width, padding_idx=terms)
        times = torch.arange(cfg["length"])[:, None] * torch.exp(
            torch.arange(width // 2) * (-math.log(10000) / (width // 2 - 1))
        )
        self.register_buffer("pos", torch.cat([times.sin(), times.cos()], dim=-1))
        self.dropout = nn.Dropout(cfg["dropout"])
        self.layers = nn.ModuleList(
            [
                _Block(width, cfg["num_heads"], cfg["filter_size"], cfg["dropout"])
                for _ in range(cfg["num_hidden_layers"])
            ]
        )
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.conv = nn.Conv1d(terms, cfg["joint_similarity_filter_size"], cfg["joint_similarity_kernel_size"])
        self.classifier = nn.Linear(width, terms)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            if isinstance(layer, nn.Embedding):
                nn.init.normal_(layer.weight, std=1 / self.scale)
                nn.init.zeros_(layer.weight[layer.padding_idx])

    def forward(self, tokens):
        mask = tokens.ne(0)
        x = self.dropout(self.tokens(tokens) * self.scale + self.pos[: tokens.shape[1]])
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        # Keep the ancestor rows in the upstream file order, as in sate.py.
        y = self.labels(self.ancestors).sum(1) * self.scale
        similarity = (x @ y.T).softmax(-1)
        # TF SAME, even kernel. Unfold only the position axis, then use one linear map per offset.
        k = self.conv.kernel_size[0]
        left = (k - 1) // 2
        projections = F.linear(similarity, self.conv.weight.permute(2, 0, 1).flatten(0, 1))
        chunks = projections.chunk(k, dim=-1)
        pooled = sum(F.pad(chunk, (0, 0, left - i, i - left)) for i, chunk in enumerate(chunks))
        weights = (pooled + self.conv.bias).relu().amax(-1).softmax(-1)
        return self.classifier((x * weights.unsqueeze(-1)).sum(1))

    def loss(self, logits, targets, lam):
        probs = logits.sigmoid()
        parent, child = self.edges
        violation = (probs[:, child] - probs[:, parent]).relu().mean()
        if self.bce_epsilon is not None:
            # TF 1.13 converts the clipped sigmoid output back to logits for BCE.
            # The hierarchy loss still uses the original probabilities.
            clipped = probs.clamp(self.bce_epsilon, 1 - self.bce_epsilon)
            logits = torch.log(clipped / (1 - clipped))
        return F.binary_cross_entropy_with_logits(logits, targets) + lam * violation
