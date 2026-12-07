"""MOLI: optimize classification measures from probability estimates."""

from .batch import Bisection, BlockCoordinate, FrankWolfe
from .decisions import predict
from .metrics import (ConfusionMatrix, LinearFractional, Metric, available_metrics,
                      confusion_matrix, fbeta, get_metric, linear_fractional, score)
from .online import OMMA, SOLO

__version__ = "0.1.0"
__all__ = ["predict", "BlockCoordinate", "FrankWolfe", "Bisection", "OMMA", "SOLO",
           "Metric", "LinearFractional", "get_metric", "available_metrics", "fbeta",
           "linear_fractional", "score", "confusion_matrix", "ConfusionMatrix"]
