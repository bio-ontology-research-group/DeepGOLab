"""``neural_zero_shot``: a ``neural`` predictor that is trained without some classes and still scores them.

DeepGOZero's zero-shot experiment (Table 8 of the paper): the annotations of a few classes are removed from the
training labels, the model is trained on the rest *with all the GO axioms*, and the removed classes are then scored
from their class embeddings alone (``predict_zero`` of the authors' ``deepgozero.py``): ``sigmoid(f(p) . (f(hF) +
f(c)) + r(c))``, where ``f(c)`` and ``r(c)`` of a class without training annotation are shaped only by the axioms.

``hold_out`` lists the classes (those that are not in the term space of the aspect are ignored, so one list
serves a recipe over all three aspects).  ``fit`` receives the labels of the whole term space, drops the held-out columns,
and the scorer's axiom reader turns every term that is not in the reduced term space into an extra ("zero") class.
``predict`` returns a matrix over the *whole* term space: trained terms as usual (scores below ``floor`` dropped),
held-out terms with every score that is above 0, so that their AUROC sees the whole ranking.  Use it without
propagation: a propagated score of a held-out class would no longer be the zero-shot score.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
import torch

from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix, TermSpace
from .data import make_loader
from .predictor import NeuralPredictor
from .trainer import resolve_device


@register("predictor", "neural_zero_shot")
class ZeroShotNeural(NeuralPredictor):
    def __init__(self, *args, hold_out: Sequence[str] = (), **kw):
        super().__init__(*args, **kw)
        self.hold_out = tuple(hold_out)
        if not self.hold_out:
            raise ValueError("neural_zero_shot needs `hold_out`, the classes to leave out of training")
        if self.scorer_spec.get("name") not in ("el_embedding", "mowl_elem"):
            raise ValueError("neural_zero_shot needs the el_embedding or mowl_elem scorer")
        self.full_space: TermSpace | None = None
        self.held: tuple[str, ...] = ()

    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None):
        full = labels.terms
        # one list serves all aspects of a recipe: classes of another aspect are not in this term space
        self.held = tuple(t for t in self.hold_out if t in full.index())
        if not self.held:
            raise ValueError(f"none of the hold_out classes {list(self.hold_out)[:3]}... is in the term space")
        held = set(self.held)
        reduced = TermSpace(full.ontology, np.asarray([t for t in full.terms.tolist() if t not in held], dtype=object))
        super().fit(train, labels.select_terms(reduced), valid,
                    None if valid_labels is None else valid_labels.select_terms(reduced))
        self.full_space = full
        return self

    @torch.no_grad()
    def _predict_ids(self, view, ids, floor: float) -> ProteinTermMatrix:
        full, kept = self.full_space, self.term_space
        if full is None or kept is None:
            return super()._predict_ids(view, ids, floor)
        dev = resolve_device(self.trainer_cfg.device)
        net = self.net.to(dev).eval()
        scorer = net.scorer
        fidx = full.index()
        kept_cols = np.asarray([fidx[t] for t in kept.terms.tolist()])
        held_cols = np.asarray([fidx[t] for t in self.held])
        cidx = scorer.axioms.class_index()
        held_ids = torch.as_tensor([cidx[t] for t in self.held], dtype=torch.long, device=dev)
        dl, _ = make_loader(view, ids, None, max(self.trainer_cfg.batch_size, 256), False, 0,
                            self.trainer_cfg.num_workers)
        blocks = []
        for x in dl:
            h = net.encoder(x.to(dev).float())
            p = np.zeros((len(h), len(full)), dtype=np.float32)
            p[:, kept_cols] = torch.sigmoid(scorer(h).float()).cpu().numpy()
            p[:, kept_cols] *= p[:, kept_cols] >= floor
            p[:, held_cols] = torch.sigmoid(scorer.score_classes(h, held_ids).float()).cpu().numpy()
            blocks.append(sp.csr_matrix(p))
        net.cpu()
        m = sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((0, len(full)), dtype=np.float32)
        return ProteinTermMatrix(np.asarray(ids, dtype=object), full, m, kind="scores",
                                 meta={"predictor": "neural_zero_shot", "floor": floor, "hold_out": list(self.held)})

    def describe(self):
        return {**super().describe(), "name": "neural_zero_shot", "hold_out": list(self.hold_out),
                "full_terms": self.full_space.terms.tolist() if self.full_space is not None else None}
