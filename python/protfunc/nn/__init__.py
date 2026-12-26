"""Neural predictors (requires torch: extra ``nn``)."""
from . import el, encoders, losses, scorers  # noqa: F401  (registration)
from .predictor import NeuralPredictor
from .trainer import EarlyStopping, TrainerConfig

__all__ = ["EarlyStopping", "NeuralPredictor", "TrainerConfig"]
