"""Transfer predictors and baselines.

* ``naive`` -- the CAFA term-frequency baseline (``naive.py``).
* ``alignment.py`` -- the four published alignment scores used by the DeepGO/CAFA reproductions.
* ``hit_transfer.py`` -- the general alignment transfer (pluggable weight, filters, aggregation,
  fallback) and the named parameterisations of ``docs/baselines.md``.
* ``mapping.py`` -- signature/domain to term transfer (InterPro2GO files, FunFams-style frequencies).
* ``network.py`` -- neighbour voting and label propagation on a graph view.
* ``linear.py`` -- logistic regression and k-NN on any fixed feature view.
* ``knn.py`` -- goPredSim embedding k-NN.
"""
from . import alignment, hit_transfer, knn, linear, mapping, naive, network  # noqa: F401  (@register)
from .alignment import AlignmentTransfer, BlastBaseline, DiamondBlast, DiamondScore, GOLabelerKNN
from .hit_transfer import (
    ArgotWeight,
    GOtchaIScore,
    HitTransfer,
    IdentityThresholdTransfer,
    IdentityWeightedKnn,
    MaxBitscore,
    TopBlast,
    TopHitBitscore,
    TopHitTransfer,
    UniformKnnVote,
)
from .knn import EmbeddingKNN
from .linear import KmerCounts, LinearProbe, VectorKNN
from .mapping import MappingTransfer, read_mapping
from .naive import NaivePredictor
from .network import Graph, LabelPropagation, NeighbourVoting

__all__ = [
    "AlignmentTransfer", "ArgotWeight", "BlastBaseline", "DiamondBlast", "DiamondScore",
    "EmbeddingKNN", "GOLabelerKNN", "GOtchaIScore", "Graph", "HitTransfer",
    "IdentityThresholdTransfer", "IdentityWeightedKnn", "KmerCounts", "LabelPropagation",
    "LinearProbe", "MappingTransfer", "MaxBitscore", "NaivePredictor", "NeighbourVoting",
    "TopBlast", "TopHitBitscore", "TopHitTransfer", "UniformKnnVote", "VectorKNN", "read_mapping",
]
