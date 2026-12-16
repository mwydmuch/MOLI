"""State and row-wise prediction shared by online optimizers."""

from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import csr_matrix

from ..confusion_matrix import ConfusionMatrix
from ..metrics import get_metric_info
from ..types import TORCH_AVAILABLE, Matrix
from ..utils import _canonical_csr

if TORCH_AVAILABLE:
    import torch


def _rows(matrix, name):
    """Validate a stream before learning from any of its rows."""
    if TORCH_AVAILABLE and isinstance(matrix, torch.Tensor):
        matrix = matrix.detach().cpu().numpy()
    if isinstance(matrix, csr_matrix):
        matrix = _canonical_csr(matrix)
        values = matrix.data
    else:
        matrix = np.asarray(matrix)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        values = matrix
    if matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError(f"{name} must be a vector or matrix with at least one label")
    if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numbers")
    if (values < 0).any() or (values > 1).any():
        raise ValueError(f"{name} must contain values between 0 and 1")
    if name == "y_pred" and ((values != 0) & (values != 1)).any():
        raise ValueError("y_pred must contain binary predictions")
    return matrix


def _row(matrix, i):
    if isinstance(matrix, csr_matrix):
        start, end = matrix.indptr[i : i + 2]
        return (
            matrix.data[start:end].astype(float, copy=False),
            matrix.indices[start:end],
        )
    return matrix[i].astype(float, copy=False), slice(None)


def _align(row, indices, width):
    values, labels = row
    if isinstance(labels, slice):
        return values
    if isinstance(indices, slice):
        aligned = np.zeros(width)
        aligned[labels] = values
    else:
        aligned = np.zeros(indices.size)
        aligned[np.searchsorted(indices, labels)] = values
    return aligned


class OnlineClassifier(ABC):
    """Learn a decision rule from a stream of probability estimates.

    Use ``predict_update`` for immediate feedback or ``predict`` and ``update``
    separately when labels arrive later. The first call sets the number of
    labels. Running statistics are stored in NumPy, including for tensor inputs.

    Args:
        metric: A MOLI score, a callable on confusion counts, or a
            ``MetricInfo`` object supported by the chosen algorithm.
        k: Number of labels to select per example. Zero selects every
            candidate with nonnegative gain.
        initial_confusion_matrix: Nonnegative initial counts per label.
            Supply one scalar for all entries or a tuple (TP, FP, FN, TN).
        etu_variant: Use probabilities as fractional feedback in
            ``predict_update``.
        metric_kwargs: Additional keyword arguments for the metric.
        skip_tn: Skip tracking true negatives. By default the metric
            determines whether they are needed.
        maximize: Maximize the score if true or minimize it if false.
            The metric supplies the default.

    Returns:
        An instance of the chosen online classifier with no feedback observed.
    """

    def __init__(
        self,
        metric,
        k=0,
        *,
        initial_confusion_matrix=1.0,
        etu_variant=False,
        metric_kwargs=None,
        skip_tn=None,
        maximize=None,
    ):
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError("k must be a non-negative integer")
        self.k = int(k)
        self.metric_info = get_metric_info(metric, metric_kwargs, k=k)
        self.skip_tn = self.metric_info.skip_tn if skip_tn is None else skip_tn
        self.maximize = self.metric_info.maximize if maximize is None else maximize
        self.etu_variant = etu_variant
        prior = np.asarray(initial_confusion_matrix, dtype=float)
        if prior.ndim == 0:
            prior = np.full(4, prior)
        if prior.shape != (4,) or not np.isfinite(prior).all() or (prior < 0).any():
            raise ValueError(
                "initial_confusion_matrix must be one or four nonnegative counts"
            )
        self.initial_confusion_matrix = tuple(prior)
        self.n_labels = None
        self.n_seen = 0

    def _ensure_width(self, width):
        if self.k > width:
            raise ValueError("k cannot exceed the number of labels")
        if self.n_labels is None:
            self.n_labels = width
            try:
                self.reset()
            except Exception:
                self.n_labels = None
                raise
        elif self.n_labels != width:
            raise ValueError(f"Expected {self.n_labels} labels, got {width}")

    def reset(self):
        """Clear feedback and restore the initial decision rule.

        Returns:
            The classifier itself, retaining the label count and configuration.
        """
        self.n_seen = 0
        self.n = sum(self.initial_confusion_matrix)
        if self.n_labels is not None:
            self.C = ConfusionMatrix(
                *(np.full(self.n_labels, v) for v in self.initial_confusion_matrix)
            )
            self._initialize()
        return self

    def _initialize(self):
        """Initialize any additional label-dependent state."""

    @abstractmethod
    def _gains(self, proba, indices):
        """Compute the utility of changing each candidate from 0 to 1."""

    def _update(self, y_true, y_pred, indices):
        """Update algorithm-specific state after observing one prediction."""

    def _observe(self, truth, prediction):
        # Sparse updates only touch the union of feedback and predictions
        # unless absent labels also affect the objective.
        indices = slice(None)
        if (
            self.skip_tn
            and isinstance(truth[1], np.ndarray)
            and isinstance(prediction[1], np.ndarray)
        ):
            indices = np.union1d(truth[1], prediction[1])
        y = _align(truth, indices, self.n_labels)
        p = _align(prediction, indices, self.n_labels)
        self.C.tp[indices] += y * p
        self.C.fp[indices] += (1 - y) * p
        self.C.fn[indices] += y * (1 - p)
        if not self.skip_tn:
            self.C.tn[indices] += (1 - y) * (1 - p)
        self.n += 1
        self.n_seen += 1
        self._update(y, p, indices)

    def update(self, y_true: Matrix, y_pred: Matrix):
        """Learn from previously issued predictions and the feedback for them.

        The classifier consumes rows in order and uses the predictions as
        supplied, even if its decision rule has changed since prediction.

        Args:
            y_true: Observed labels or fractional feedback in [0, 1], as a
                vector of length m or a matrix of shape (n, m). Supply the
                probabilities here for fractional updates even when
                ``etu_variant=True``.
            y_pred: Binary decisions for the same examples and labels, in
                the same order as ``y_true``.

        Returns:
            The classifier itself after processing all feedback.
        """
        truth = _rows(y_true, "y_true")
        pred = _rows(y_pred, "y_pred")
        if truth.shape != pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        self._ensure_width(pred.shape[1])
        for i in range(pred.shape[0]):
            self._observe(_row(truth, i), _row(pred, i))
        return self

    def predict(self, y_proba: Matrix) -> Matrix:
        """Predict all rows using the current rule without learning from them.

        Args:
            y_proba: Label probabilities in [0, 1], as a vector of length m
                or a matrix of shape (n, m). For a CSR matrix only stored
                entries are candidates, so a row may yield fewer than k labels.

        Returns:
            Binary predictions with the same shape, dtype and backend as
            ``y_proba``. Tensor predictions stay on the input device.
        """
        return self._predict(y_proba, None)

    def predict_update(self, y_proba: Matrix, y_true: Matrix | None = None) -> Matrix:
        """Predict each row before learning from it. State carries across calls.

        Args:
            y_proba: Label probabilities in [0, 1], as a vector of length m
                or a matrix of shape (n, m). For CSR inputs only stored
                entries are candidates.
            y_true: Feedback for the corresponding examples and labels.
                Required unless ``etu_variant=True``, in which case the
                classifier ignores this argument and learns from ``y_proba``.

        Returns:
            Binary predictions with the same shape, dtype and backend as
            ``y_proba``. Each row reflects only feedback from earlier rows
            and previous calls.
        """
        if self.etu_variant:
            y_true = y_proba
        if y_true is None:
            raise ValueError(
                "Supply y_true or use etu_variant=True for fractional feedback"
            )
        return self._predict(y_proba, y_true)

    def _predict(self, y_proba, y_true):
        proba = _rows(y_proba, "y_proba")
        truth = proba if y_true is y_proba else None
        if y_true is not None and truth is None:
            truth = _rows(y_true, "y_true")
            if proba.shape != truth.shape:
                raise ValueError("y_true and y_proba must have the same shape")
        n, m = proba.shape
        self._ensure_width(m)
        sparse = isinstance(proba, csr_matrix)
        if sparse:
            # Only stored candidates can be selected. Append to a single
            # output buffer instead of inserting into a CSR matrix per row.
            capacity = min(proba.nnz, n * self.k) if self.k else proba.nnz
            columns = np.empty(capacity, dtype=proba.indices.dtype)
            indptr = np.zeros(n + 1, dtype=proba.indptr.dtype)
        else:
            result = np.zeros_like(proba)

        for i in range(n):
            values, indices = _row(proba, i)
            gains = self._gains(values, indices) if values.size else values
            if not self.maximize:
                gains = -gains
            if self.k:
                k = min(self.k, values.size)
                selected = np.argpartition(-gains, k - 1)[:k] if k else np.empty(0, int)
            else:
                selected = np.flatnonzero(gains >= 0)
            if sparse:
                labels = np.sort(indices[selected])
                indptr[i + 1] = indptr[i] + labels.size
                columns[indptr[i] : indptr[i + 1]] = labels
                prediction = np.ones(labels.size), labels
            else:
                result[i, selected] = 1
                prediction = _row(result, i)
            if truth is not None:
                self._observe(_row(truth, i), prediction)

        if sparse:
            data = np.ones(indptr[-1], dtype=proba.dtype)
            return csr_matrix((data, columns[: data.size], indptr), shape=proba.shape)
        result = result.reshape(np.shape(y_proba))
        if TORCH_AVAILABLE and isinstance(y_proba, torch.Tensor):
            return torch.as_tensor(result, dtype=y_proba.dtype, device=y_proba.device)
        return result
