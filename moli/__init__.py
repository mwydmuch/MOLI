"""Metric Optimization LIbrary for classification."""

__version__ = "0.1.0"

from . import metrics
from .block_coordinate import predict_using_bc_with_0approx
from .confusion_matrix import ConfusionMatrix, calculate_confusion_matrix
from .frank_wolfe import RandomizedWeightedClassifier, find_classifier_using_fw
from .online import OFO, OMMA, SOLO, Greedy, OnlineClassifier
from .weighted_prediction import predict_top_k, predict_weighted_per_instance

__all__ = [
    "metrics",
    "ConfusionMatrix",
    "calculate_confusion_matrix",
    "predict_top_k",
    "predict_weighted_per_instance",
    "predict_using_bc_with_0approx",
    "RandomizedWeightedClassifier",
    "find_classifier_using_fw",
    "OnlineClassifier",
    "OMMA",
    "SOLO",
    "Greedy",
    "OFO",
]
