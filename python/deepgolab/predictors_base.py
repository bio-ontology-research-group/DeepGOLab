"""The one interface for everything that produces scores."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .types import ProteinSet, ProteinTermMatrix, TermSpace


class Predictor(ABC):
    """fit on labelled proteins, predict a sparse protein x term score matrix.

    Rules every predictor follows:
    * `fit` may only read `train` (and `valid` for early stopping / weight tuning). It never sees test ids.
    * `predict` returns scores in [0, 1], kind="scores", rows in the order of `proteins.ids`,
      columns = `self.term_space` (the TermSpace of the training labels unless documented otherwise).
    * No ontology propagation inside `predict` unless the method itself defines it; propagation is a
      separate post-processing step (deepgolab.postprocess) so it can be switched per recipe.
    * `required_views` lists the ProteinSet views it reads, e.g. ("sequence",) or ("hits:diamond",).
    """

    required_views: tuple[str, ...] = ()
    term_space: TermSpace | None = None

    @abstractmethod
    def fit(
        self,
        train: ProteinSet,
        labels: ProteinTermMatrix,
        valid: ProteinSet | None = None,
        valid_labels: ProteinTermMatrix | None = None,
    ) -> "Predictor": ...

    @abstractmethod
    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix: ...

    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """Parameters for the run manifest."""
        return {"name": getattr(self, "registry_name", type(self).__name__)}
