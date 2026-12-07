"""Explicit objectives shared by batch optimizers, OMMA and SOLO.

Confusion entries always appear in the order TP, FP, FN, TN. Metric
callables operate on confusion entries; ``score`` evaluates predictions.
"""

from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import numpy as np

from ._core import metrics as _metrics
from ._core.confusion_matrix import ConfusionMatrix, calculate_confusion_matrix
from .validation import check_binary, check_pair, is_torch


@dataclass(frozen=True)
class LinearFractional:
    """Coefficients of a ratio of linear confusion utilities.

    Each tuple contains four scalars or label vectors in TP, FP, FN, TN
    order. Offsets are added once per ratio (once per label for macro).
    The denominator must be positive on the objective's feasible domain.
    """

    numerator: tuple
    denominator: tuple
    numerator_offset: float = 0.0
    denominator_offset: float = 0.0

    def __post_init__(self):
        for name in ("numerator", "denominator"):
            values = getattr(self, name)
            if len(values) != 4:
                raise ValueError(f"{name} must contain four TP, FP, FN, TN coefficients")
            frozen = []
            for value in values:
                arr = np.asarray(value, dtype=float)
                if arr.ndim > 1 or not np.isfinite(arr).all():
                    raise ValueError("ratio coefficients must be finite scalars or label vectors")
                if arr.ndim == 0:
                    frozen.append(float(arr))
                else:
                    arr = arr.copy()
                    arr.flags.writeable = False
                    frozen.append(arr)
            object.__setattr__(self, name, tuple(frozen))
        if not np.isfinite([self.numerator_offset, self.denominator_offset]).all():
            raise ValueError("ratio offsets must be finite")


@dataclass(frozen=True)
class Metric:
    """A scalar objective with explicit algorithm capabilities.

    ``function(tp, fp, fn, tn)`` returns a scalar. Supply a vector-valued
    ``binary`` function and ``average='macro'`` for BlockCoordinate.
    Supply ``ratio`` for SOLO. Custom differentiable functions for OMMA
    and FrankWolfe should use autograd.numpy operations.
    """

    name: str
    function: Callable
    binary: Optional[Callable] = None
    average: str = "macro"
    ratio: Optional[LinearFractional] = None
    differentiable: bool = True

    def __post_init__(self):
        if self.average not in ("macro", "micro"):
            raise ValueError("average must be 'macro' or 'micro'")
        if not callable(self.function) or (self.binary is not None and not callable(self.binary)):
            raise TypeError("metric functions must be callable")

    def __call__(self, tp, fp, fn, tn):
        return self.function(tp, fp, fn, tn)

    def score(self, y_true, y_pred):
        return score(y_true, y_pred, self)


def _ratio_value(tp, fp, fn, tn, *, ratio, average=None):
    def weighted(coef, entry):
        if isinstance(coef, np.ndarray) and is_torch(entry):
            import torch
            coef = torch.tensor(coef, dtype=entry.dtype, device=entry.device)
        return coef * entry

    numerator = sum(weighted(coef, entry) for coef, entry in zip(ratio.numerator, (tp, fp, fn, tn)))
    denominator = sum(weighted(coef, entry) for coef, entry in zip(ratio.denominator, (tp, fp, fn, tn)))
    if average == "micro":
        numerator, denominator = numerator.sum(), denominator.sum()
    result = (numerator + ratio.numerator_offset) / (denominator + ratio.denominator_offset + 1e-9)
    return result.mean() if average == "macro" else result


def linear_fractional(numerator, denominator, *, average="micro", name="linear_fractional",
                      numerator_offset=0.0, denominator_offset=0.0):
    """Build a metric usable by SOLO, OMMA and batch optimizers."""
    ratio = LinearFractional(numerator, denominator, numerator_offset, denominator_offset)
    return Metric(name, partial(_ratio_value, ratio=ratio, average=average),
                  binary=partial(_ratio_value, ratio=ratio), average=average, ratio=ratio)


def fbeta(beta=1.0, *, average="macro"):
    """Standard F-beta: (1+beta²) TP / ((1+beta²) TP + FP + beta² FN).

    Unlike an old xcolumns helper, beta > 1 emphasizes recall.
    """
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    b2 = float(beta) ** 2
    return linear_fractional((1 + b2, 0, 0, 0), (1 + b2, 1, b2, 0),
                             average=average, name=f"{average}_f{beta:g}")


def _aggregate(tp, fp, fn, tn, *, binary, average):
    if average == "micro":
        return binary(tp.sum(), fp.sum(), fn.sum(), tn.sum())
    return binary(tp, fp, fn, tn).mean()


_RATIOS = {
    "f1": ((2, 0, 0, 0), (2, 1, 1, 0)),
    "jaccard": ((1, 0, 0, 0), (1, 1, 1, 0)),
    "precision": ((1, 0, 0, 0), (1, 1, 0, 0)),
    "recall": ((1, 0, 0, 0), (1, 0, 1, 0)),
    "accuracy": ((1, 0, 0, 1), (1, 1, 1, 1)),
}
_BINARY = {
    "balanced_accuracy": _metrics.binary_balanced_accuracy_on_conf_matrix,
    "gmean": _metrics.binary_gmean_on_conf_matrix,
    "hmean": _metrics.binary_hmean_on_conf_matrix,
}


def available_metrics():
    """Registered objectives; each optimizer checks its required capabilities."""
    return tuple(f"{average}_{name}" for average in ("macro", "micro")
                 for name in (*_RATIOS, *_BINARY)) + ("coverage",)


def _coverage(tp, fp, fn, tn):
    return (tp > 0).sum() / tp.shape[0]


def get_metric(metric):
    """Resolve a registered name or return an explicit Metric unchanged."""
    if isinstance(metric, Metric):
        return metric
    if not isinstance(metric, str):
        raise TypeError("metric must be a registered name or a Metric object")
    if metric == "coverage":
        return Metric("coverage", _coverage, differentiable=False)
    for average in ("macro", "micro"):
        prefix = average + "_"
        if metric.startswith(prefix):
            name = metric[len(prefix):]
            if name in _RATIOS:
                return linear_fractional(*_RATIOS[name], average=average, name=metric)
            if name in _BINARY:
                binary = _BINARY[name]
                return Metric(metric, partial(_aggregate, binary=binary, average=average),
                              binary=binary, average=average)
    raise ValueError(f"Unknown metric {metric!r}; choose one of {', '.join(available_metrics())}")


def confusion_matrix(y_true, y_pred, *, normalize=False):
    """Return per-label TP, FP, FN, TN counts (or rates over instances)."""
    y_pred, y_true = check_pair(y_pred, y_true)
    y_pred = check_binary(y_pred, name="y_pred")
    return calculate_confusion_matrix(y_true, y_pred, normalize=normalize)


def score(y_true, y_pred, metric="macro_f1"):
    """Evaluate an objective on per-instance confusion rates.

    Normalization matches the optimizers and makes ratio offsets independent
    of evaluation-set size. ``confusion_matrix`` exposes raw counts separately.
    """
    value = get_metric(metric)(*confusion_matrix(y_true, y_pred, normalize=True))
    return float(value)
