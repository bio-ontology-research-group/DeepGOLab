"""Cross-attention from ontology vectors to residues, with PFresGO's per-term readout."""

import torch
from torch import nn


class FunctionDecoder(nn.Module):
    def __init__(self, vectors, layers):
        super().__init__()
        self.register_buffer("queries", torch.as_tensor(vectors, dtype=torch.float32))
        terms, width = self.queries.shape
        self.aa = nn.Linear(26, width, bias=False)
        self.encode = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, width),
            nn.ReLU(),
        )
        self.decoder = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(width, 8, 1024, batch_first=True, layer_norm_eps=1e-6)
                for _ in range(layers)
            ]
        )
        self.weights = nn.Parameter(torch.randn(1, terms, width) * 0.2)
        self.bias = nn.Parameter(torch.zeros(1, terms))
        self.output = nn.Linear(terms, terms)

    def forward(self, aa, residues, padding):
        x = self.encode(residues) + self.aa(aa).relu()
        y = self.queries.expand(len(x), -1, -1)
        for block in self.decoder:
            y = block(y, x, memory_key_padding_mask=padding)
        return self.output((y * self.weights).sum(-1) + self.bias)

    @torch.no_grad()
    def load_keras(self, weights):
        """Map Keras query, key and value projections into packed PyTorch attention."""

        def tensors(name):
            group = weights[name]
            return [torch.as_tensor(group[k][()]) for k in group.attrs["weight_names"]]

        def dense(layer, k, b):
            layer.weight.copy_(k.T)
            layer.bias.copy_(b)

        self.aa.weight.copy_(tensors("AA_embedding")[0].T)
        enc = tensors("model")
        for i in (0, 2, 4):
            dense(self.encode[i], *enc[i : i + 2])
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
