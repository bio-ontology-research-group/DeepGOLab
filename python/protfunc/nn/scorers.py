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
    """One linear layer, one independent logit per term (DeepGOPlus output layer; sigmoid is in the loss)."""

    def __init__(self, in_dim: int, terms: TermSpace, ontology=None, bias: bool = True):
        super().__init__(in_dim, terms, ontology)
        self.linear = nn.Linear(in_dim, self.n_terms, bias=bias)

    def forward(self, h):
        return self.linear(h)
