"""Metric Optimization LIbrary for classification."""

__version__ = "0.0.1"

from . import batch, metrics
from .batch import (
    RandomizedWeightedClassifier,
    find_classifier_using_fw,
    find_thresholds,
    predict_using_bc_with_0approx,
    predict_with_thresholds,
)
from .confusion_matrix import ConfusionMatrix, calculate_confusion_matrix
from .online import OFO, OMMA, SOLO, Greedy, OnlineClassifier
from .weighted_prediction import predict_top_k, predict_weighted_per_instance

__all__ = [
    "batch",
    "metrics",
    "ConfusionMatrix",
    "calculate_confusion_matrix",
    "predict_top_k",
    "predict_weighted_per_instance",
    "predict_using_bc_with_0approx",
    "RandomizedWeightedClassifier",
    "find_classifier_using_fw",
    "find_thresholds",
    "predict_with_thresholds",
    "OnlineClassifier",
    "OMMA",
    "SOLO",
    "Greedy",
    "OFO",
]
