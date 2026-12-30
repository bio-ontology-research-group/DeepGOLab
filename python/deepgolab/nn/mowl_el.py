"""DeepGOZero's protein readout over mOWL's ELEm class and relation embeddings."""

from __future__ import annotations

from pathlib import Path

import torch

from ..axioms import NOTHING, read_axioms
from ..registry import register
from ..types import TermSpace
from .scorers import Scorer


def _elem_module():
    # Importing the optional backend loads OWLAPI classes. Ordinary DGL runs need no JVM.
    try:
        import mowl
    except ImportError as exc:
        raise ImportError("Install DeepGO Lab with the models and owl extras for mowl_elem") from exc
    mowl.init_jvm("512m")
    from mowl.nn import ELEmModule

    return ELEmModule


@register("scorer", "mowl_elem")
class MOWLELEmScorer(Scorer):
    """Train one shared mOWL geometry from the normalized GO axioms and protein labels."""

    def __init__(
        self,
        in_dim: int,
        terms: TermSpace,
        axioms: str | Path,
        ontology=None,
        axiom_release: str | None = None,
        axioms_sha256: str | None = None,
        margin: float = 0.1,
    ):
        super().__init__(in_dim, terms, ontology)
        ax = self.axioms = read_axioms(axioms, terms, axiom_release, ontology, sha256=axioms_sha256)
        if not any(map(len, (ax.nf1, ax.nf2, ax.nf3, ax.nf4))):
            raise ValueError("mowl_elem requires at least one supported GO axiom")

        # Reserve the final relation for protein prediction. Only ontology relations
        # appear in the axiom tensors, so hasFunction learns from the protein labels.
        self.elem = _elem_module()(
            nb_ont_classes=ax.n_classes,
            nb_rels=ax.n_relations + 1,
            nb_inds=0,
            embed_dim=in_dim,
            margin=margin,
        )
        self.register_buffer("has_function", torch.tensor([ax.n_relations]), persistent=False)
        self.register_buffer("all_terms", torch.arange(self.n_terms), persistent=False)

        # The authors' NF3 is existential on the left, NF4 on the right.
        # In mOWL these are gci3 and gci2 respectively. Preserve the tuple order.
        bottom = ax.class_index().get(NOTHING, -1)
        disjoint = ax.nf2[:, 2] == bottom
        rows = {
            "gci0": ax.nf1,
            "gci1": ax.nf2[~disjoint],
            "gci1_bot": ax.nf2[disjoint, :2],
            "gci3": ax.nf3,
            "gci2": ax.nf4,
        }
        self.forms = tuple(name for name, data in rows.items() if len(data))
        for name in self.forms:
            self.register_buffer(name, torch.as_tensor(rows[name], dtype=torch.long), persistent=False)

    def score_classes(self, h: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        """Logits for any indexed classes, including ones absent from supervised labels."""
        centres = self.elem.class_embed(class_ids) + self.elem.rel_embed(self.has_function)
        radii = self.elem.class_rad(class_ids).abs().flatten()
        return h @ centres.T + radii

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.score_classes(h, self.all_terms)

    def regularizer(self) -> torch.Tensor:
        loss = self.elem.regularization_loss()
        for name in self.forms:
            loss = loss + self.elem(getattr(self, name), name).mean()
        return loss
