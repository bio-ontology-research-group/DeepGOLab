"""``el_embedding``: the DeepGOZero label scorer (Kulmanov & Hoehndorf 2022), ELEmbeddings n-ball geometry.

Every GO class ``c`` is an n-ball: a centre ``f(c)`` in R^n and a radius ``r(c) = |rad(c)|``; every relation ``R``
is a vector ``f(R)``; the relation ``hasFunction`` is one more relation vector ``f(hF)``.  The protein ``p`` is
embedded by the encoder (MLP block + residual block, n = 1024) and scored for class ``c`` as (Eq. 6 of the paper,
``DGELModel.forward`` of the authors' ``deepgozero.py``)

    logit(p, c) = f(p) . (f(hF) + f(c)) + r(c)            score = sigmoid(logit)

(centres are used raw here; the batch normalisation of the class embeddings is only applied inside the axiom
losses).  ``regularizer()`` returns the sum of the four normal-form losses over ALL axioms, which the trainer
adds to the BCE loss at every step (``el_loss`` of the authors' code).  With ``gamma`` the margin (0.1) and
``|.|`` the L2 norm, on batch-normalised centres ``c`` (``go_norm``) and radii ``r = |rad|``:

    NF1  C <= D         mean max(0, |c - d| + r_c - r_d - gamma)
    NF2  C & D <= E     mean [ max(0, |c - d| - r_c - r_d - gamma) + max(0, |c - e| - r_c - gamma)
                               + max(0, |d - e| - r_d - gamma) ]
    NF3  R.C <= D       mean max(0, |c + f(R) - d| + r_c - r_d - gamma)        (authors' ``nf3_loss``)
    NF4  C <= R.D       mean max(0, |c - (d + f(R))| - r_c - r_d - gamma)      (authors' ``nf4_loss``)

NF3/NF4 are numbered as in the authors' code (see ``deepgolab.axioms``); the paper's Eqs. 10-11 swap the names.
Three places where the code is not what the paper's equations say, all reproduced because the published numbers
come from the code:

* NF2: the code has ``-r_d`` in the third term (Eq. 9 of the paper prints ``-r_c`` there, a typo) and has no
  ``min(r_c, r_d) - r_e`` term (the fourth line of Eq. 9).  Disjointness has no loss of its own: ``go.norm`` writes
  it as the NF2 axiom ``C and D SubClassOf Nothing`` and the authors' reader makes ``Nothing`` a class like any other.
* NF4: the code takes the radius of ``C`` from the radius table at index ``R`` (the *relation* index): ``rc =
  |rad[data[:, 1]]|``.  ``nf4_radius="authors"`` (default) does that, ``"class"`` uses the radius of ``C``.
* NF3 and NF4 use the relation vector un-normalised.

Zero-shot: ``score_classes(h, class_ids)`` scores classes that are in the axioms but not in the TermSpace
(ids ``>= n_terms``; the authors' ``predict_zero``).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..axioms import NormalizedAxioms, read_axioms
from ..registry import register
from ..types import OntologyMismatch, TermSpace
from .scorers import Scorer


@register("scorer", "el_embedding")
class ELEmbeddingScorer(Scorer):
    """See the module docstring.  ``axioms``: path of a ``go.norm`` file or a ``NormalizedAxioms``; None = no axioms
    (then only the hasFunction geometry is learned, loss = BCE alone).  ``axiom_release``: release id the file belongs
    to (default: the TermSpace's).  ``axiom_batch``: if set, each step uses that many randomly drawn axioms per normal
    form instead of all of them (the authors use all).  ``axioms`` may contain environment variables; ``axioms_sha256``
    pins the file."""

    def __init__(self, in_dim: int, terms: TermSpace, ontology=None, axioms: str | Path | NormalizedAxioms | None = None,
                 axiom_release: str | None = None, margin: float = 0.1, nf4_radius: str = "authors",
                 axiom_batch: int | None = None, max_unknown_fraction: float = 0.0, axioms_sha256: str | None = None, axiom_syntax: str = "standard"):
        super().__init__(in_dim, terms, ontology)
        if nf4_radius not in ("authors", "class"):
            raise ValueError("nf4_radius must be 'authors' or 'class'")
        if isinstance(axioms, NormalizedAxioms):
            if axioms.release != terms.ontology:
                raise OntologyMismatch(f"axioms are for {axioms.release!r}, term space is {terms.ontology!r}")
            ax = axioms
        elif axioms is not None:
            ax = read_axioms(axioms, terms, axiom_release, ontology, max_unknown_fraction, axioms_sha256, syntax=axiom_syntax)
        else:
            ax = None
        self.axioms = ax
        n_extra = ax.n_extra if ax is not None else 0
        n_rels = ax.n_relations if ax is not None else 0
        self.margin, self.nf4_radius, self.axiom_batch = float(margin), nf4_radius, axiom_batch
        self.embed_dim = int(in_dim)
        d = self.embed_dim
        self.n_classes = self.n_terms + n_extra
        self.go_embed = nn.Embedding(self.n_classes, d)
        self.go_rad = nn.Embedding(self.n_classes, 1)
        self.rel_embed = nn.Embedding(n_rels + 1, d)  # the last row is hasFunction
        self.go_norm = nn.BatchNorm1d(d)
        k = math.sqrt(1.0 / d)
        for e in (self.go_embed, self.go_rad, self.rel_embed):
            nn.init.uniform_(e.weight, -k, k)
        self.has_function = n_rels
        self.register_buffer("all_terms", torch.arange(self.n_terms), persistent=False)
        self.register_buffer("hf_index", torch.tensor([n_rels]), persistent=False)
        for name, arr in (("nf1", ax.nf1), ("nf2", ax.nf2), ("nf3", ax.nf3), ("nf4", ax.nf4)) if ax is not None else ():
            self.register_buffer(name, torch.as_tensor(arr, dtype=torch.long), persistent=False)
        self._gen = torch.Generator().manual_seed(0)

    # ---- prediction -------------------------------------------------------------------------------------
    def score_classes(self, h: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        """Logits [B, len(class_ids)] of ``protein hasFunction C`` for the given class ids (zero-shot allowed)."""
        centre = self.go_embed(class_ids) + self.rel_embed(self.hf_index)
        radius = torch.abs(self.go_rad(class_ids).view(1, -1))
        return h @ centre.T + radius

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.score_classes(h, self.all_terms)

    # ---- axiom losses -----------------------------------------------------------------------------------
    def _centre(self, idx: torch.Tensor) -> torch.Tensor:
        return self.go_norm(self.go_embed(idx))

    def _rad(self, idx: torch.Tensor) -> torch.Tensor:
        return torch.abs(self.go_rad(idx))

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean() if x.numel() else x.sum()

    def _sub(self, data: torch.Tensor) -> torch.Tensor:
        if self.axiom_batch is None or len(data) <= self.axiom_batch:
            return data
        sel = torch.randint(len(data), (self.axiom_batch,), generator=self._gen).to(data.device)
        return data[sel]

    def nf1_loss(self, data: torch.Tensor) -> torch.Tensor:
        c, d = self._centre(data[:, 0]), self._centre(data[:, 1])
        dist = torch.linalg.norm(c - d, dim=1, keepdim=True) + self._rad(data[:, 0]) - self._rad(data[:, 1])
        return self._mean(torch.relu(dist - self.margin))

    def nf2_loss(self, data: torch.Tensor) -> torch.Tensor:
        c, d, e = (self._centre(data[:, i]) for i in range(3))
        rc, rd = self._rad(data[:, 0]), self._rad(data[:, 1])
        dst = torch.linalg.norm(c - d, dim=1, keepdim=True)
        dst2 = torch.linalg.norm(e - c, dim=1, keepdim=True)
        dst3 = torch.linalg.norm(e - d, dim=1, keepdim=True)
        return self._mean(torch.relu(dst - rc - rd - self.margin) + torch.relu(dst2 - rc - self.margin)
                          + torch.relu(dst3 - rd - self.margin))

    def nf3_loss(self, data: torch.Tensor) -> torch.Tensor:
        """R some C <= D (authors' ``nf3``): rows (r, c, d)."""
        rel = self.rel_embed(data[:, 0])
        c, d = self._centre(data[:, 1]), self._centre(data[:, 2])
        euc = torch.linalg.norm(c + rel - d, dim=1, keepdim=True)
        return self._mean(torch.relu(euc + self._rad(data[:, 1]) - self._rad(data[:, 2]) - self.margin))

    def nf4_loss(self, data: torch.Tensor) -> torch.Tensor:
        """C <= R some D (authors' ``nf4``): rows (c, r, d)."""
        c, d = self._centre(data[:, 0]), self._centre(data[:, 2])
        rel = self.rel_embed(data[:, 1])
        rc = self._rad(data[:, 1] if self.nf4_radius == "authors" else data[:, 0])
        dst = torch.linalg.norm(c - (d + rel), dim=1, keepdim=True)
        return self._mean(torch.relu(dst - rc - self._rad(data[:, 2]) - self.margin))

    def el_loss(self) -> torch.Tensor:
        if self.axioms is None:
            return torch.zeros((), device=self.go_embed.weight.device)
        return (self.nf1_loss(self._sub(self.nf1)) + self.nf2_loss(self._sub(self.nf2))
                + self.nf3_loss(self._sub(self.nf3)) + self.nf4_loss(self._sub(self.nf4)))

    def regularizer(self) -> torch.Tensor:
        return self.el_loss()

    def config(self) -> dict[str, Any]:  # pragma: no cover - used by describe() of instances
        return {"margin": self.margin, "nf4_radius": self.nf4_radius, "axiom_batch": self.axiom_batch}


def extra_class_ids(axioms: NormalizedAxioms, classes: list[str]) -> np.ndarray:
    """Class ids (>= n_terms) of the given class names; names the axioms do not contain raise KeyError."""
    idx = axioms.class_index()
    return np.asarray([idx[c] for c in classes], dtype=np.int64)
