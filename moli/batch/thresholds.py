"""Tune decision thresholds on labeled validation data."""

from time import perf_counter
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix

from ..metrics import MetricInfo, get_metric_info
from ..types import TORCH_AVAILABLE, DenseMatrix, Matrix
from ..utils import _canonical_csr
from ..weighted_prediction import predict_weighted_per_instance

if TORCH_AVAILABLE:
    import torch


def _best_threshold(scores, targets, positives, total, n, metric, maximize):
    """Sweep tied scores together, starting with no positive predictions."""
    order = np.argsort(scores)[::-1]
    scores = scores[order]
    # Each cut is the number of predictions at a distinct inclusive threshold.
    cuts = np.flatnonzero(np.diff(scores)) + 1
    cuts = np.r_[0, cuts, scores.size] if scores.size else np.array([0])
    tp = np.r_[0.0, np.cumsum(targets[order], dtype=float)][cuts]
    fp = cuts - tp
    fn = np.maximum(positives - tp, 0)
    tn = np.maximum(total - positives - fp, 0)

    # MOLI metrics use rates per example, including when pooling over labels.
    values = np.asarray(metric(tp / n, fp / n, fn / n, tn / n))
    if values.shape != cuts.shape:
        raise ValueError("A binary metric must return one value per threshold")
    best = values.argmax() if maximize else values.argmin()
    count = cuts[best]
    if count == 0:
        threshold = np.inf
    else:
        threshold = scores[count - 1]
        if count < scores.size:
            # Use the midpoint unless rounding would include the next group.
            midpoint = (float(threshold) + float(scores[count])) / 2
            if scores.dtype.kind == "f":
                midpoint = scores.dtype.type(midpoint)
            if midpoint > scores[count]:
                threshold = midpoint
    return float(threshold), float(values[best])


def _validation_matrix(matrix, name):
    if TORCH_AVAILABLE and isinstance(matrix, torch.Tensor):
        matrix = matrix.detach().cpu().numpy()
    if isinstance(matrix, csr_matrix):
        matrix = _canonical_csr(matrix)
        values = matrix.data
    elif isinstance(matrix, np.ndarray):
        values = matrix
    else:
        raise TypeError(f"{name} must be a NumPy array, CSR matrix or PyTorch tensor")
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if (
        values.dtype.kind not in "biuf"
        or not np.isfinite(values).all()
        or ((values < 0).any() or (values > 1).any())
    ):
        raise ValueError(f"{name} must have finite values in [0, 1]")
    return matrix


def find_thresholds(
    y_true: Matrix,
    y_proba: Matrix,
    metric: Callable | MetricInfo,
    *,
    metric_kwargs: dict | None = None,
    maximize: bool | None = None,
    return_meta: bool = False,
) -> float | DenseMatrix | tuple[float | DenseMatrix, dict]:
    """Find validation thresholds for a binary, macro or micro metric.

    The search considers every distinct set of predictions obtained with
    inclusive thresholds. Ties in utility favor fewer positive predictions.
    An infinite threshold selects no positives.

    Args:
        y_true: Validation labels or fractional targets of shape (n, m).
        y_proba: Label probabilities of the same shape and backend. For CSR
            input only stored entries can be selected. Missing positives
            still count as false negatives.
        metric: A MOLI score or a vectorized binary confusion-matrix metric.
            Micro scores pool all labels. Binary and macro scores optimize
            each label separately.
        metric_kwargs: Optional metric arguments such as beta for F-beta.
        maximize: Override the optimization direction inferred from the metric.
        return_meta: Include validation utilities and elapsed time.

    Returns:
        One float for a micro score, otherwise a length-m NumPy array or
        tensor on the input device. If return_meta is true, returns the
        thresholds and a dictionary with utilities, iters and time.
    """
    start = perf_counter()
    info = get_metric_info(metric, metric_kwargs, k=0)
    if info.average in ("micro", "macro") and info.binary is None:
        raise ValueError("Threshold tuning requires a binary component for this metric")
    binary = info.binary or info.on_conf_matrix
    if maximize is None:
        maximize = info.maximize

    truth = _validation_matrix(y_true, "y_true")
    proba = _validation_matrix(y_proba, "y_proba")
    if truth.shape != proba.shape:
        raise ValueError("y_true and y_proba must have the same shape")
    if isinstance(truth, csr_matrix) != isinstance(proba, csr_matrix):
        raise ValueError("y_true and y_proba must both be dense or both be CSR")
    n, m = proba.shape
    positives = np.asarray(truth.sum(axis=0, dtype=float)).ravel()

    if isinstance(proba, csr_matrix):
        # Gather targets at stored candidates in column order. Avoid forming
        # a dense (n, m) target matrix or dropping explicit zero scores.
        columns = proba.tocsc()
        offsets = columns.indptr
        scores = columns.data
        labels = np.repeat(np.arange(m), np.diff(offsets))
        targets = (
            np.asarray(truth[columns.indices, labels]).ravel()
            if scores.size
            else np.empty(0)
        )
    else:
        scores, targets = proba, truth
        offsets = None

    if info.average == "micro":
        thresholds, utilities = _best_threshold(
            scores.ravel(), targets.ravel(), positives.sum(), n * m, n, binary, maximize
        )
    else:
        thresholds, utilities = np.empty(m), np.empty(m)
        for j in range(m):
            column = (
                (slice(None), j)
                if offsets is None
                else slice(offsets[j], offsets[j + 1])
            )
            thresholds[j], utilities[j] = _best_threshold(
                scores[column], targets[column], positives[j], n, n, binary, maximize
            )
        if TORCH_AVAILABLE and isinstance(y_proba, torch.Tensor):
            thresholds = torch.as_tensor(thresholds, device=y_proba.device)
            utilities = torch.as_tensor(utilities, device=y_proba.device)

    if return_meta:
        return thresholds, {
            "utilities": utilities,
            "iters": 1,
            "time": perf_counter() - start,
        }
    return thresholds


def predict_with_thresholds(y_proba: Matrix, thresholds: float | DenseMatrix) -> Matrix:
    """Apply inclusive decision thresholds to label probabilities.

    Args:
        y_proba: Label probabilities of shape (n, m).
        thresholds: A shared cutoff or a vector of m label cutoffs.

    Returns:
        Binary predictions in the input backend. Each stored candidate
        is positive when its probability is at least its threshold.
    """
    return predict_weighted_per_instance(y_proba, k=0, th=thresholds)
