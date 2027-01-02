from functools import partial

import numpy as np
import pytest
import torch
from deepgolab import pfp
from deepgolab.nn.functional import torch_fit
from torch import nn

from examples.python.predict import by_family, data


def tokens(batch):
    values = batch.view("residues")
    return {"residue": torch.tensor([x[0] for x in values]), "length": torch.tensor([len(x) for x in values])}


class Classifier(nn.Module):
    def __init__(self, n_terms):
        super().__init__()
        self.net = nn.Embedding(20, n_terms)

    def forward(self, x):
        assert x["residue"].dtype == torch.long
        return self.net(x["residue"])


def test_train_my_module_and_masked_loss():
    proteins, labels = data()
    used = set()

    def targets(ids, terms, y):
        used.update(ids)
        assert terms == labels.terms
        # The first column is unobserved for this artificial experiment.
        return torch.stack([y, torch.tensor([0, 1, 1]).expand_as(y)], -1)

    def masked(logits, target):
        y, observed = target.unbind(-1)
        return (
            nn.functional.binary_cross_entropy_with_logits(logits, y, weight=observed, reduction="sum")
            / observed.sum()
        )

    fit = torch_fit(
        lambda train: Classifier(len(train.terms)),
        tokens,
        loss=masked,
        targets=targets,
        optimizer=partial(torch.optim.SGD, lr=0.5),
        epochs=2,
        batch_size=5,
        device="cpu",
    )
    first = pfp.run(proteins, labels, split=by_family, fit=fit)
    assert not used.intersection(first.scores.proteins)
    assert len(used) == 15
    assert len(first.fitted.history["history"]) == 2
    assert first.scores.shape == (3, 3)
    second = pfp.run(proteins, labels, split=by_family, fit=fit)
    assert first.fitted.model is not second.fitted.model
    np.testing.assert_equal(first.scores.matrix.toarray(), second.scores.matrix.toarray())


def test_reject_unintended_parameter_sharing():
    with pytest.raises(TypeError, match="factory"):
        torch_fit(Classifier(2), tokens)
    with pytest.raises(ValueError, match="optimizer"):
        torch_fit(Classifier, tokens, optimizer=torch.optim.AdamW, lr=1)


def test_pyg_residue_graph():
    pytest.importorskip("torch_geometric")
    from examples.python.graph import contacts, graph_fit

    points = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
    sparse = contacts([0, 1, 2], points, 1.0)
    assert sparse.edge_index.tolist() == [[0, 1], [1, 0]]
    assert sparse.edge_weight.tolist() == pytest.approx([np.exp(-1)] * 2)
    assert contacts([0, 1, 2], points, 3.0).num_edges == 6
    result = pfp.run(*data(), split=by_family, fit=graph_fit())
    assert result.scores.shape == (3, 3)
    assert len(result.fitted.model.layers) == 2


def test_shared_label_encoder_without_training_annotations():
    from examples.python.terms import experiment, loss, targets

    proteins, labels = data()
    split = by_family(proteins)
    result = experiment(proteins, labels, split)
    assert result.scores.terms.terms.tolist() == ["A", "B", "C"]
    assert result.report["coverage"]["covered_positives"] == 3
    # The synthetic C descriptor is the midpoint of A and B. The linear
    # encoder therefore gives C the midpoint logit even without supervision.
    logits = torch.logit(torch.from_numpy(result.scores.matrix.toarray()))
    torch.testing.assert_close(logits[:, 2], logits[:, :2].mean(1))
    x = torch.zeros(1, 3, requires_grad=True)
    loss(x, targets(["p"], labels.terms, torch.zeros_like(x))).backward()
    assert x.grad[0, 2] == 0
    assert x.grad[0, 1] > 0
