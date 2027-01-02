"""TALE joint sequence and label model for the published data/ours protocol."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, width, heads, inner, attention_dropout, postprocess_dropout, relu_dropout, allow_ffn_pad=True):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"hidden_size ({width}) must be divisible by num_heads ({heads})")
        self.heads = heads
        self.allow_ffn_pad = allow_ffn_pad
        self.query, self.key, self.value, self.out = [nn.Linear(width, width, bias=False) for _ in range(4)]
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.attn_drop_p = float(attention_dropout)
        self.post_drop = nn.Dropout(postprocess_dropout)
        self.relu_drop = nn.Dropout(relu_dropout)
        self.ff = nn.Sequential(nn.Linear(width, inner), nn.ReLU(), self.relu_drop, nn.Linear(inner, width))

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
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        x = x + self.post_drop(self.out(attn.transpose(1, 2).reshape(batch, length, width)))
        # Only the feed-forward update and key positions are masked in the original when allow_ffn_pad is True.
        ff_out = self.post_drop(self.ff(self.norm2(x)))
        if self.allow_ffn_pad:
            ff_out = ff_out * mask.unsqueeze(-1)
        return x + ff_out


class TALE(nn.Module):
    def __init__(self, cfg, ancestors, edges):
        super().__init__()
        self.bce_epsilon = cfg.get("bce_epsilon")
        if self.bce_epsilon is not None and not 0 < self.bce_epsilon < 0.5:
            raise ValueError("bce_epsilon must be between 0 and 0.5")
        width = cfg["hidden_size"]
        if width < 2 or width % 2 != 0:
            raise ValueError(f"hidden_size ({width}) must be an even integer >= 2")
        if cfg["length"] < 1:
            raise ValueError("length must be >= 1")
        self.label_embed = bool(cfg.get("label_embed", True))
        if not self.label_embed and cfg["length"] % 8 != 0:
            raise ValueError("label_embed=False requires length divisible by 8 for MaxPool1d(8)")
        terms = len(ancestors)
        self.scale = math.sqrt(width)
        self.register_buffer("ancestors", torch.as_tensor(ancestors, dtype=torch.long))
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.long).T.contiguous())
        vocab_size = int(cfg.get("vocab_size", 26))
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        self.tokens = nn.Embedding(vocab_size, width, padding_idx=0)
        base_drop = float(cfg.get("dropout", 0.1))
        attn_drop = float(cfg.get("attention_dropout", base_drop))
        post_drop = float(cfg.get("layer_postprocess_dropout", base_drop))
        relu_drop = float(cfg.get("relu_dropout", base_drop))
        for name, p in (
            ("attention_dropout", attn_drop),
            ("layer_postprocess_dropout", post_drop),
            ("relu_dropout", relu_drop),
        ):
            if not 0.0 <= p < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        times = torch.arange(cfg["length"])[:, None] * torch.exp(
            torch.arange(width // 2) * (-math.log(10000) / max(width // 2 - 1, 1))
        )
        self.register_buffer("pos", torch.cat([times.sin(), times.cos()], dim=-1))
        self.dropout = nn.Dropout(post_drop)
        self.layers = nn.ModuleList(
            [
                _Block(
                    width,
                    cfg["num_heads"],
                    cfg["filter_size"],
                    attn_drop,
                    post_drop,
                    relu_drop,
                    allow_ffn_pad=bool(cfg.get("allow_ffn_pad", True)),
                )
                for _ in range(cfg["num_hidden_layers"])
            ]
        )
        self.norm = nn.LayerNorm(width, eps=1e-6)
        if self.label_embed:
            if cfg["joint_similarity_kernel_size"] < 1 or cfg["joint_similarity_filter_size"] < 1:
                raise ValueError("joint_similarity_kernel_size and joint_similarity_filter_size must be >= 1")
            self.labels = nn.Embedding(terms + 1, width, padding_idx=terms)
            self.conv = nn.Conv1d(
                terms, cfg["joint_similarity_filter_size"], cfg["joint_similarity_kernel_size"]
            )
            self.classifier = nn.Linear(width, terms)
        else:
            # SALT sequence-only ablation in upstream train.py (label_embed=False):
            # MaxPool1D(8, data_format='channels_first') pools across the hidden dimension (width // 8)
            # per sequence position, flattens [B, length * (width // 8)] into dense_out.
            if width % 8 != 0:
                raise ValueError("label_embed=False requires hidden_size divisible by 8")
            self.labels = None
            self.conv = None
            self.pool = nn.MaxPool1d(8)
            self.classifier = nn.Linear(cfg["length"] * (width // 8), terms)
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
        if not self.label_embed:
            if x.shape[1] != self.pos.shape[0]:
                x = F.pad(x, (0, 0, 0, self.pos.shape[0] - x.shape[1]))
            return self.classifier(self.pool(x).flatten(1))
        # Keep the ancestor rows in the upstream file order, as in sate.py.
        y = self.labels(self.ancestors).sum(1) * self.scale
        similarity = (x @ y.T).softmax(-1)
        # TF SAME, even or odd kernel. Unfold only the position axis, then use one linear map per offset.
        k = self.conv.kernel_size[0]
        left = (k - 1) // 2
        projections = F.linear(similarity, self.conv.weight.permute(2, 0, 1).flatten(0, 1))
        chunks = projections.chunk(k, dim=-1)
        pooled = sum(F.pad(chunk, (0, 0, left - i, i - left)) for i, chunk in enumerate(chunks))
        weights = (pooled + self.conv.bias).relu().amax(-1).softmax(-1)
        return self.classifier((x * weights.unsqueeze(-1)).sum(1))

    def loss(self, logits, targets, lam):
        probs = logits.sigmoid()
        violation = logits.new_zeros(())
        if self.label_embed and lam and self.edges.numel() > 0:
            parent, child = self.edges
            violation = (probs[:, child] - probs[:, parent]).relu().mean()
        if self.bce_epsilon is not None:
            # TF 1.13 converts the clipped sigmoid output back to logits for BCE.
            # The hierarchy loss still uses the original probabilities.
            clipped = probs.clamp(self.bce_epsilon, 1 - self.bce_epsilon)
            logits = torch.log(clipped / (1 - clipped))
        return F.binary_cross_entropy_with_logits(logits, targets) + (lam * violation if self.label_embed else 0.0)
