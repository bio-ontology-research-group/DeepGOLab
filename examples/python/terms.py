"""Score a term without training annotations via independent term descriptors."""

import torch
from deepgolab import pfp
from deepgolab.nn.functional import torch_fit
from deepgolab.types import ProteinTermMatrix, TermSpace
from torch import nn

# Supplied before splitting. These illustrative descriptors could instead come
# from the text of a label description or a training-release ontology.
DESCRIPTORS = {"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [0.5, 0.5]}


class TwoTowers(nn.Module):
    def __init__(self, terms, width=8):
        super().__init__()
        vectors = [DESCRIPTORS[t] for t in terms.terms]
        self.register_buffer("terms", torch.tensor(vectors))
        self.protein = nn.Linear(20, width)
        self.label = nn.Linear(2, width)

    def forward(self, x):
        return self.protein(x) @ self.label(self.terms).T


def inputs(batch):
    tokens = [torch.as_tensor(x) for x in batch.view("residues")]
    return torch.stack([x.bincount(minlength=20) / len(x) for x in tokens])


def targets(ids, terms, y):
    # No supervision for C, including negative examples.
    visible = y.new_tensor([t != "C" for t in terms.terms])
    return torch.stack((y, visible.expand_as(y)), dim=-1)


def loss(logits, target):
    y, visible = target.unbind(-1)
    return (
        nn.functional.binary_cross_entropy_with_logits(logits, y, weight=visible, reduction="sum")
        / visible.sum()
    )


def experiment(proteins, labels, split):
    # Remove C from both the fitting and validation annotations. Keep all
    # held-out labels for the independent protein test, including C.
    held = set(split.ids("test"))
    rows = ((p, t, y) for p, t, y in labels.triples() if t != "C" or p in held)
    observed = ProteinTermMatrix.from_triples(proteins.ids, labels.terms, rows, kind="labels")
    vocabulary = TermSpace("example-v1", list(DESCRIPTORS))
    learn = torch_fit(
        model=lambda train: TwoTowers(train.terms),
        inputs=inputs,
        targets=targets,
        loss=loss,
        epochs=2,
        batch_size=4,
        device="cpu",
    )
    return pfp.run(proteins, observed, split=split, terms=vocabulary, fit=learn)


if __name__ == "__main__":
    from predict import by_family, data

    proteins, labels = data()
    result = experiment(proteins, labels, by_family(proteins))
    print(result.scores.terms.terms)
    print(result.scores.matrix.toarray())
