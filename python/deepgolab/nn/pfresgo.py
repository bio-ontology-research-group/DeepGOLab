"""Cross-attention from ontology vectors to residues, with PFresGO's per-term readout."""

from __future__ import annotations

import torch
from torch import nn


def _make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported PFresGO activation: {name!r}")


class ResidueAutoencoder(nn.Module):
    """PFresGO residue feature autoencoder used to pretrain the encoder projection."""

    def __init__(
        self,
        residue_dim: int = 1024,
        encoder_dims: tuple[int, ...] | list[int] = (1024, 256),
        hidden_size: int = 128,
        activation: str = "relu",
    ):
        super().__init__()
        dims = [residue_dim, *encoder_dims, hidden_size]
        enc_layers: list[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:], strict=True):
            enc_layers.extend([nn.Linear(d_in, d_out), _make_activation(activation)])
        self.encoder = nn.Sequential(*enc_layers)

        rev_dims = list(reversed(dims))
        dec_layers: list[nn.Module] = []
        for d_in, d_out in zip(rev_dims[:-1], rev_dims[1:], strict=True):
            dec_layers.extend([nn.Linear(d_in, d_out), _make_activation(activation)])
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, residues: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(residues))


class FunctionDecoder(nn.Module):
    def __init__(
        self,
        vectors,
        layers: int = 2,
        *,
        n_channels: int = 26,
        residue_dim: int = 1024,
        encoder_dims: tuple[int, ...] | list[int] = (1024, 256),
        num_heads: int = 8,
        dff: int = 1024,
        embed_dropout: float = 0.0,
        decoder_dropout: float = 0.1,
        activation: str = "relu",
        learn_queries: bool = False,
        use_dense_output: bool = True,
        use_residue_encoder: bool = True,
    ):
        super().__init__()
        q = torch.as_tensor(vectors, dtype=torch.float32).clone()
        if q.ndim != 2 or q.shape[0] < 1 or q.shape[1] < 1:
            raise ValueError("PFresGO query vectors must be a non-empty 2D matrix")
        terms, width = q.shape
        if width % num_heads != 0:
            raise ValueError(f"hidden_size ({width}) must be divisible by num_heads ({num_heads})")
        if layers < 1:
            raise ValueError("PFresGO requires at least one decoder layer")

        if learn_queries:
            self.queries = nn.Parameter(q)
        else:
            self.register_buffer("queries", q)

        self.aa = nn.Linear(n_channels, width, bias=False)
        self.aa_act = _make_activation(activation)
        self.use_residue_encoder = use_residue_encoder
        if use_residue_encoder:
            dims = [residue_dim, *encoder_dims, width]
            enc_layers: list[nn.Module] = []
            for d_in, d_out in zip(dims[:-1], dims[1:], strict=True):
                enc_layers.extend([nn.Linear(d_in, d_out), _make_activation(activation)])
            self.encode = nn.Sequential(*enc_layers)
        else:
            self.encode = nn.Identity()
        self.embed_dropout = nn.Dropout(embed_dropout)

        dec_act = activation if activation in ("relu", "gelu") else _make_activation(activation)
        self.decoder = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    width,
                    num_heads,
                    dff,
                    dropout=decoder_dropout,
                    activation=dec_act,
                    batch_first=True,
                    layer_norm_eps=1e-6,
                )
                for _ in range(layers)
            ]
        )
        self.weights = nn.Parameter(torch.randn(1, terms, width) * 0.2)
        self.bias = nn.Parameter(torch.zeros(1, terms))
        self.use_dense_output = use_dense_output
        self.output = nn.Linear(terms, terms) if use_dense_output else nn.Identity()

    def forward(self, aa, residues, padding):
        aa_feat = self.aa_act(self.aa(aa))
        if self.use_residue_encoder:
            x = self.embed_dropout(self.encode(residues)) + aa_feat
        else:
            x = aa_feat
        y = self.queries.expand(len(aa), -1, -1)
        for block in self.decoder:
            y = block(y, x, memory_key_padding_mask=padding)
        logits = (y * self.weights).sum(-1) + self.bias
        return self.output(logits)

    @torch.no_grad()
    def load_keras(self, weights):
        """Map Keras query, key and value projections into packed PyTorch attention."""
        if not self.use_residue_encoder or not self.use_dense_output:
            raise ValueError("Keras PFresGO weights require residue encoder and dense output readout")

        def tensors(name):
            group = weights[name]
            return [torch.as_tensor(group[k][()]) for k in group.attrs["weight_names"]]

        def dense(layer, k, b):
            layer.weight.copy_(k.T)
            layer.bias.copy_(b)

        self.aa.weight.copy_(tensors("AA_embedding")[0].T)
        enc = tensors("model")
        linear_layers = [m for m in self.encode if isinstance(m, nn.Linear)]
        if len(enc) != 2 * len(linear_layers):
            raise ValueError("Unexpected residue encoder depth for Keras weights")
        for idx, layer in enumerate(linear_layers):
            dense(layer, *enc[2 * idx : 2 * idx + 2])
        params = tensors("decoder_1")
        if len(params) != 26 * len(self.decoder):
            raise ValueError("Unexpected decoder depth")
        for i, block in enumerate(self.decoder):
            values = params[i * 26 : (i + 1) * 26]
            for att, j in [(block.self_attn, 0), (block.multihead_attn, 8)]:
                att.in_proj_weight.copy_(torch.cat([v.T for v in values[j : j + 6 : 2]]))
                att.in_proj_bias.copy_(torch.cat(values[j + 1 : j + 6 : 2]))
                dense(att.out_proj, *values[j + 6 : j + 8])
            dense(block.linear1, *values[16:18])
            dense(block.linear2, *values[18:20])
            for norm, j in [(block.norm1, 20), (block.norm2, 22), (block.norm3, 24)]:
                norm.weight.copy_(values[j])
                norm.bias.copy_(values[j + 1])
        w, b, k, c = tensors("group_wise_linear")
        self.weights.copy_(w)
        self.bias.copy_(b)
        dense(self.output, k, c)
