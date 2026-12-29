"""Neural encoders operating on residue sequences with explicit validity masks."""

import math

import torch
from torch import nn

from ..registry import register


class _ResidualBlock(nn.Module):
    def __init__(self, width, inner, kernel, dilation):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(width, eps=1e-3, momentum=0.01)
        self.conv = nn.Conv1d(width, inner, kernel, padding="same", dilation=dilation)
        self.bn2 = nn.BatchNorm1d(inner, eps=1e-3, momentum=0.01)
        self.local = nn.Conv1d(inner, width, 1)

    def forward(self, x, mask):
        h = self.conv(self.bn1(x).relu() * mask) * mask
        return x + self.local(self.bn2(h).relu() * mask) * mask


@register("encoder", "proteinfer")
class ProteInfer(nn.Module):
    """ProteInfer dilated residual encoder. The final channel marks valid positions."""

    limit_prediction_batch = True

    def __init__(
        self,
        input_shape,
        filters=411,
        kernel_size=7,
        num_layers=5,
        dilation_rate=5,
        first_dilated_layer=1,
        bottleneck=0.88152,
        denominator_power=0.88,
    ):
        super().__init__()
        if len(input_shape) != 2 or input_shape[0] != 21:
            raise ValueError("Use the proteinfer featurizer with 20 residues and a length mask")
        inner = math.floor(filters * bottleneck)
        if min(filters, inner, num_layers, kernel_size, dilation_rate) < 1:
            raise ValueError("Invalid convolution dimensions")
        self.out_dim = filters
        self.power = denominator_power
        self.stem = nn.Conv1d(20, filters, kernel_size, padding="same")
        self.layers = nn.ModuleList(
            _ResidualBlock(filters, inner, kernel_size, dilation_rate ** max(0, i - first_dilated_layer + 1))
            for i in range(num_layers)
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv1d):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        mask = x[:, -1:, :]
        h = self.stem(x[:, :-1, :] * mask) * mask
        for block in self.layers:
            h = block(h, mask)
        return h.sum(-1) / mask.sum(-1).clamp_min(1).pow(self.power)


@register("encoder", "residue_transformer")
class ResidueTransformer(nn.Module):
    """Masked Transformer with sinusoidal positions and mean pooling."""

    limit_prediction_batch = True

    def __init__(self, input_shape, width=128, heads=4, layers=2, inner=512, dropout=0.1):
        super().__init__()
        if len(input_shape) != 2 or input_shape[0] < 2 or width % 2 or width % heads or layers < 1:
            raise ValueError(
                "Expected channel-first features with mask and compatible width, heads and layers"
            )
        self.out_dim = width
        self.embed = nn.Linear(input_shape[0] - 1, width)
        phases = torch.arange(input_shape[1])[:, None] * torch.exp(
            -math.log(10000.0) * torch.arange(0, width, 2) / width
        )
        self.register_buffer("positions", torch.stack((phases.sin(), phases.cos()), -1).flatten(1))
        layer = nn.TransformerEncoderLayer(width, heads, inner, dropout, activation="gelu", batch_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        for block in self.layers.layers:
            for param in block.parameters():
                if param.ndim > 1:
                    nn.init.xavier_uniform_(param)

    def forward(self, x):
        mask = x[:, -1].bool()
        h = self.embed(x[:, :-1].transpose(1, 2)) + self.positions[: x.size(2)]
        h = self.layers(h, src_key_padding_mask=~mask)
        return h.masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
