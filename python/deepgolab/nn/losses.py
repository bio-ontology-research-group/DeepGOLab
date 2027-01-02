"""Multi-label losses on logits with dense float targets in {0, 1}. All return the mean over the
[B, n_terms] elements unless ``reduction="sum"``/``"none"`` is given.

* ``bce``            binary cross-entropy (what DeepGOPlus/DeepGOZero/DeepGO-SE train with).
* ``weighted_bce``   ``pos_weight`` multiplies the positive term; a number, a per-term list, or ``"auto"``
                     = (n_train - n_pos_t) / n_pos_t per term, at least 1 (computed from the training labels, capped at
                     ``max_pos_weight``).
* ``focal``          Lin et al. 2017: -alpha_t (1 - p_t)^gamma log p_t, alpha_t = alpha for positives and
                     1 - alpha for negatives (alpha=None: no class weighting).
* ``asl``            asymmetric loss, Ridnik et al. 2021 (txt/ridnik2021_asl.txt) Eqs. 4-6:
                     L+ = (1 - p)^g+ log p ;  L- = (p_m)^g- log(1 - p_m),  p_m = max(p - m, 0);
                     defaults g+ = 0, g- = 4, m = 0.05 (the values the paper reports as best for multi-label
                     COCO). The authors' code returns the sum over the batch; use reduction="sum" for that.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..registry import register


def _reduce(x: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return x.mean()
    if reduction == "sum":
        return x.sum()
    if reduction == "none":
        return x
    raise ValueError("reduction must be mean, sum or none")


class Loss(nn.Module):
    """Base: ``forward(logits, targets)``; optional ``prepare(label_matrix)`` sees the training labels."""

    def prepare(self, labels) -> None:
        pass


@register("loss", "bce")
class BCE(Loss):
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        return _reduce(F.binary_cross_entropy_with_logits(logits, targets, reduction="none"), self.reduction)


@register("loss", "probability_bce")
class ProbabilityBCE(Loss):
    """Match upstream sigmoid followed by BCE, including its saturation behavior."""

    def forward(self, logits, targets):
        return F.binary_cross_entropy(logits.sigmoid(), targets)


@register("loss", "weighted_bce")
class WeightedBCE(Loss):
    def __init__(self, pos_weight: float | list[float] | str = "auto", max_pos_weight: float = 1000.0,
                 reduction: str = "mean"):
        super().__init__()
        self.reduction, self.max_pos_weight, self.auto = reduction, max_pos_weight, pos_weight == "auto"
        w = torch.ones(1) if self.auto else torch.as_tensor(pos_weight, dtype=torch.float32).reshape(-1)
        self.register_buffer("pos_weight", w)

    def prepare(self, labels) -> None:
        if self.auto:
            n = labels.shape[0]
            pos = torch.as_tensor(labels.getnnz(axis=0), dtype=torch.float32)
            self.pos_weight = ((n - pos) / pos.clamp(min=1)).clamp(min=1.0, max=self.max_pos_weight)

    def forward(self, logits, targets):
        w = self.pos_weight.to(logits.device)
        return _reduce(F.binary_cross_entropy_with_logits(logits, targets, pos_weight=w, reduction="none"),
                       self.reduction)


@register("loss", "focal")
class Focal(Loss):
    def __init__(self, gamma: float = 2.0, alpha: float | None = None, reduction: str = "mean"):
        super().__init__()
        self.gamma, self.alpha, self.reduction = gamma, alpha, reduction

    def forward(self, logits, targets):
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce * (1 - p_t) ** self.gamma
        if self.alpha is not None:
            loss = loss * (self.alpha * targets + (1 - self.alpha) * (1 - targets))
        return _reduce(loss, self.reduction)


@register("loss", "asl")
class ASL(Loss):
    def __init__(self, gamma_pos: float = 0.0, gamma_neg: float = 4.0, margin: float = 0.05, eps: float = 1e-8,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma_pos, self.gamma_neg, self.margin, self.eps, self.reduction = gamma_pos, gamma_neg, margin, eps, reduction

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        p_m = (p - self.margin).clamp(min=0)
        pos = targets * (1 - p) ** self.gamma_pos * torch.log(p.clamp(min=self.eps))
        neg = (1 - targets) * p_m ** self.gamma_neg * torch.log((1 - p_m).clamp(min=self.eps))
        return _reduce(-(pos + neg), self.reduction)


@register("loss", "pu")
class PULoss(Loss):
    """PU-GO's global positive prior loss (PUModel.pu_loss)."""

    def __init__(self, prior: float, margin_factor: float = 0.0):
        super().__init__()
        if not 0 < prior <= 1 or margin_factor < 0:
            raise ValueError("Expected a positive probability and nonnegative margin factor")
        self.prior = prior
        self.margin = prior * margin_factor

    def forward(self, logits, targets):
        pos = targets.eq(1).float()
        n = pos.sum()
        unl = pos.numel() - n
        above = -(F.logsigmoid(logits) * pos).sum() / n.clamp_min(1)
        below = -(F.logsigmoid(-logits) * pos).sum() / n.clamp_min(1)
        u_below = -(F.logsigmoid(-logits) * (1.0 - pos)).sum() / unl.clamp_min(1)
        return self.prior * above + F.relu(u_below * (unl > 0) - self.prior * below + self.margin)


@register("loss", "pu_ranking")
class PURanking(Loss):
    """PU-GO's global positive prior ranking loss (PUModel.pu_ranking_loss)."""

    def __init__(self, prior: float, margin_factor: float = 0.0):
        super().__init__()
        if not 0 < prior <= 1 or margin_factor < 0:
            raise ValueError("Expected a positive probability and nonnegative margin factor")
        self.prior = prior
        self.margin = prior * margin_factor

    def forward(self, logits, targets):
        pos = targets.eq(1).float()
        n = pos.sum()
        unl = pos.numel() - n
        above = -(F.logsigmoid(logits) * pos).sum() / n.clamp_min(1)
        below = -(F.logsigmoid(-logits) * pos).sum() / n.clamp_min(1)
        signed = torch.where(pos.bool(), logits, -logits)
        ranking = -F.logsigmoid(signed).sum() / unl.clamp_min(1)
        return self.prior * above + F.relu(ranking * (unl > 0) - self.prior * below + self.margin)


@register("loss", "pu_ranking_multi")
class PURankingMulti(Loss):
    """PU-GO's column-specific positive priors, with batch-wide denominators.

    The ranking term includes the signed logits for *both* groups and divides by
    the unlabelled count, as in PUModel.pu_ranking_loss_multi.
    """

    def __init__(self, prior: float, margin_factor: float = 0.0):
        super().__init__()
        if not 0 < prior <= 1 or margin_factor < 0:
            raise ValueError("Expected a positive probability and nonnegative margin factor")
        self.prior = prior
        self.margin = prior * margin_factor
        self.register_buffer("priors", None)

    def prepare(self, labels):
        counts = torch.as_tensor(labels.sum(axis=0), dtype=torch.float64).reshape(-1)
        if not counts.numel() or counts.max() <= 0:
            raise ValueError("Cannot estimate priors without labelled examples")
        self.priors = (self.prior * counts / counts.max()).float()

    def forward(self, logits, targets):
        if self.priors is None or self.priors.numel() != logits.shape[1]:
            raise ValueError("Call prepare with training labels in output order")
        pos = targets.eq(1).float()
        n = pos.sum()
        # Degenerate batches contribute zero from the missing group.
        above = -(F.logsigmoid(logits) * pos).sum(0) / n.clamp_min(1)
        below = -(F.logsigmoid(-logits) * pos).sum(0) / n.clamp_min(1)
        unl = pos.numel() - n
        signed = torch.where(pos.bool(), logits, -logits)
        ranking = -F.logsigmoid(signed).sum(0) / unl.clamp_min(1)
        return (self.priors * above + F.relu(ranking * (unl > 0) - self.priors * below + self.margin)).sum()
