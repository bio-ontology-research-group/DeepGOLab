"""Transfer predictors and baselines: naive, alignment transfer, embedding k-NN."""
from . import alignment, knn, naive  # noqa: F401  (imports run the @register calls)
from .alignment import AlignmentTransfer, BlastBaseline, DiamondBlast, DiamondScore, GOLabelerKNN
from .knn import EmbeddingKNN
from .naive import NaivePredictor

__all__ = [
    "AlignmentTransfer", "BlastBaseline", "DiamondBlast", "DiamondScore", "EmbeddingKNN", "GOLabelerKNN",
    "NaivePredictor",
]
