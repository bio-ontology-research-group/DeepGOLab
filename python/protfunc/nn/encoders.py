"""Encoders: ``nn.Module`` mapping a batch of features to [B, out_dim]. Constructors take the example shape
(``input_shape``, without batch axis) as first argument; the NeuralPredictor passes it from the featurizer.

``mlp``        configurable MLP; the defaults are the baseline of DeepGOZero/DeepGO-SE (deepgo2 repository,
               ``deepgo/base.py`` and ``deepgo/models.py::MLPModel``):
                   MLPBlock(in, h) -> Residual(MLPBlock(h, h))
               with ``MLPBlock(x) = Dropout(0.1)(LayerNorm(ReLU(Linear(x))))`` and ``Residual(f)(x) = x + f(x)``.
               (The DeepGOZero paper, Eq. 2, writes BatchNorm; the released code uses LayerNorm: ``norm``
               selects either, default = code.)
``deepgocnn``  DeepGOPlus CNN: one Conv1d per kernel size 8, 16, ..., max_kernel-1 (8..128 for 129),
               ``n_filters`` filters each, 'valid' padding, no activation, global max over positions
               (== MaxPool1d(L - k + 1)), concatenation -> 16 x 512 = 8192 features. Presets:
               ``deepgoplus`` (paper + deepgoplus.py: the 8192-vector feeds the output layer directly,
               glorot_normal init) and ``deepgo2`` (deepgo2 ``train_cnn.py::DGCNNModel``: one hidden
               Linear(8192, 1024) + ReLU before the output layer, PyTorch default init).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from ..registry import register

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU}


class Residual(nn.Module):
    """x + fn(x)  (deepgo2 ``Residual``)."""

    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class MLPBlock(nn.Module):
    """Linear -> activation -> LayerNorm (or BatchNorm1d) -> Dropout, the deepgo2 ``MLPBlock``."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, norm: str | None = "layer",
                 dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias)
        self.activation = ACTIVATIONS[activation]()
        self.norm = {"layer": nn.LayerNorm, "batch": nn.BatchNorm1d, None: None}[norm]
        self.norm = self.norm(out_features) if self.norm else None
        self.dropout = nn.Dropout(dropout) if dropout else None

    def forward(self, x):
        x = self.activation(self.linear(x))
        if self.norm is not None:
            x = self.norm(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


@register("encoder", "mlp")
class MLPEncoder(nn.Module):
    """``hidden`` sizes, one MLPBlock each; with ``residual`` every block is followed by Residual(MLPBlock(h, h))."""

    def __init__(self, input_shape: Sequence[int], hidden: int | Sequence[int] = (1024,), residual: bool = True,
                 norm: str | None = "layer", dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        if len(input_shape) != 1:
            raise ValueError(f"mlp needs a flat feature vector, got shape {tuple(input_shape)}")
        hidden = [hidden] if isinstance(hidden, int) else list(hidden)
        layers: list[nn.Module] = []
        d = int(input_shape[0])
        for h in hidden:
            layers.append(MLPBlock(d, h, norm=norm, dropout=dropout, activation=activation))
            if residual:
                layers.append(Residual(MLPBlock(h, h, norm=norm, dropout=dropout, activation=activation)))
            d = h
        self.net = nn.Sequential(*layers)
        self.out_dim = d

    def forward(self, x):
        return self.net(x)


@register("encoder", "deepgocnn")
class DeepGOCNN(nn.Module):
    def __init__(self, input_shape: Sequence[int], preset: str = "deepgoplus", max_kernel: int = 129,
                 kernel_step: int = 8, n_filters: int = 512, hidden_dim: int | None = None, init: str | None = None):
        super().__init__()
        if len(input_shape) != 2:
            raise ValueError(f"deepgocnn needs [channels, length] input, got {tuple(input_shape)}")
        presets = {"deepgoplus": {"hidden_dim": None, "init": "glorot_normal"},
                   "deepgo2": {"hidden_dim": 1024, "init": "torch"}}
        p = presets[preset]
        hidden_dim = p["hidden_dim"] if hidden_dim is None else (hidden_dim or None)
        init = init or p["init"]
        c, length = int(input_shape[0]), int(input_shape[1])
        self.kernels = list(range(kernel_step, max_kernel, kernel_step))
        if not self.kernels or max(self.kernels) > length:
            raise ValueError(f"kernels {self.kernels} do not fit length {length}")
        self.convs = nn.ModuleList(nn.Conv1d(c, n_filters, k) for k in self.kernels)
        self.fc = nn.Sequential(nn.Linear(len(self.kernels) * n_filters, hidden_dim), nn.ReLU()) if hidden_dim else None
        self.out_dim = hidden_dim or len(self.kernels) * n_filters
        if init == "glorot_normal":  # Keras: glorot_normal kernels, zero biases
            for conv in self.convs:
                nn.init.xavier_normal_(conv.weight)
                nn.init.zeros_(conv.bias)
        elif init == "keras_glorot_normal":
            # TF 1.12 GlorotNormal scales its two-sigma truncated normal to
            # the requested variance after truncation (tensorflow init_ops.py).
            for conv in self.convs:
                fan_sum = (conv.in_channels + conv.out_channels) * conv.kernel_size[0]
                std = math.sqrt(2.0 / fan_sum) / 0.8796256610342398
                nn.init.trunc_normal_(conv.weight, std=std, a=-2 * std, b=2 * std)
                nn.init.zeros_(conv.bias)
        elif init != "torch":
            raise ValueError("init must be glorot_normal, keras_glorot_normal or torch")

    def forward(self, x):
        h = torch.cat([conv(x).amax(dim=-1) for conv in self.convs], dim=1)
        return self.fc(h) if self.fc is not None else h
