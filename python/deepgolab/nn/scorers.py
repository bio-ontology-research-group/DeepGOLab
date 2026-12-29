"""Scorers: ``nn.Module`` mapping encoder output [B, D] to term logits [B, n_terms].

The abstract base receives the TermSpace (and optionally the Ontology, for scorers that use its axioms);
``regularizer()`` returns an extra loss term added to the training loss (default 0).
"""
from __future__ import annotations

import torch
from torch import nn

from ..registry import register
from ..types import TermSpace


class Scorer(nn.Module):
    def __init__(self, in_dim: int, terms: TermSpace, ontology=None):
        super().__init__()
        self.in_dim, self.terms, self.ontology = int(in_dim), terms, ontology
        self.n_terms = len(terms)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def regularizer(self) -> torch.Tensor:
        return torch.zeros(())


@register("scorer", "flat")
class FlatScorer(Scorer):
    """One linear layer, one independent logit per term (DeepGOPlus output layer; sigmoid is in the loss).

    ``init`` is the weight initialisation: ``torch`` (the default: `nn.Linear`'s own
    Kaiming-uniform weights and uniform bias) or ``glorot_uniform``, which is what a Keras
    ``Dense`` layer uses by default -- `deepgoplus.py` leaves `kernel_initializer` unset on
    `dense_out`, so a faithful port of that model needs it.  For the 8192 -> 5220 output layer of
    DeepGOCNN the two differ by a factor of about two in scale.
    """

    def __init__(self, in_dim: int, terms: TermSpace, ontology=None, bias: bool = True,
                 init: str = "torch"):
        super().__init__(in_dim, terms, ontology)
        self.linear = nn.Linear(in_dim, self.n_terms, bias=bias)
        if init == "glorot_uniform":        # Keras Dense: glorot_uniform weights, zero bias
            nn.init.xavier_uniform_(self.linear.weight)
            if bias:
                nn.init.zeros_(self.linear.bias)
        elif init != "torch":
            raise ValueError("init must be torch or glorot_uniform")

    def forward(self, h):
        return self.linear(h)
