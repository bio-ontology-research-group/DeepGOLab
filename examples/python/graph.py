"""A custom residue graph classifier in PyTorch Geometric. See docs/pfp.md."""

from functools import partial

import torch
from deepgolab import pfp
from deepgolab.nn.functional import torch_fit
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GCNConv, global_mean_pool


def contacts(tokens, xyz, cutoff):
    # One node per residue. Edges in both directions within the cutoff.
    # GCNConv adds self-loops. The edge weight decays with distance.
    x = torch.as_tensor(tokens, dtype=torch.long)
    xyz = torch.as_tensor(xyz, dtype=torch.float32)
    if xyz.shape != (len(x), 3) or not torch.isfinite(xyz).all() or not len(x):
        raise ValueError("Need one finite coordinate triple per residue")
    distances = torch.cdist(xyz, xyz)
    src, dst = torch.where((distances <= cutoff).fill_diagonal_(False))
    weights = torch.exp(-distances[src, dst] / cutoff)
    return Data(x=x, edge_index=torch.stack([src, dst]), edge_weight=weights)


def graphs(batch, *, cutoff):
    rows = zip(batch.view("residues"), batch.view("xyz"), strict=True)
    return Batch.from_data_list([contacts(tokens, xyz, cutoff) for tokens, xyz in rows])


class ContactNet(nn.Module):
    def __init__(self, n_terms, widths=(16, 32, 16), pool=global_mean_pool):
        super().__init__()
        self.embed = nn.Embedding(20, widths[0])
        self.layers = nn.ModuleList(GCNConv(a, b) for a, b in zip(widths, widths[1:]))
        self.pool = pool
        self.output = nn.Linear(widths[-1], n_terms)

    def forward(self, graph):
        x = self.embed(graph.x)
        for layer in self.layers:
            x = layer(x, graph.edge_index, graph.edge_weight).relu()
        return self.output(self.pool(x, graph.batch))


def graph_fit(cutoff=8.0):
    return torch_fit(
        model=lambda train: ContactNet(len(train.terms)),
        inputs=partial(graphs, cutoff=cutoff),
        optimizer=partial(torch.optim.AdamW, lr=0.003),
        loss=nn.BCEWithLogitsLoss(),
        epochs=2,
        batch_size=4,
        seed=42,
        device="cpu",
    )


if __name__ == "__main__":
    from predict import by_family, data

    proteins, labels = data()
    result = pfp.run(proteins, labels, split=by_family, fit=graph_fit())
    print(result.fitted.model)
    print(result.report)
