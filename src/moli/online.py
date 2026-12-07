"""Stateful online decision rules adapted from the OMMA/SOLO experiments.

Prediction accepts probabilities, not features. CSR entries are decision
candidates: implicit zeros are excluded, while explicitly stored zeros count.
Feedback and prediction are separate; ``predict_update`` implements a
prequential stream (predict each row before incorporating its feedback).
"""

from __future__ import annotations

import autograd
import numpy as np
from scipy.sparse import csr_matrix, issparse, vstack

from ._core.confusion_matrix import ConfusionMatrix
from .metrics import get_metric
from .validation import check_candidates, check_k, check_matrix, check_pair


def _positive(value, name, *, zero=False):
    if (
        not np.isscalar(value)
        or not np.isfinite(value)
        or value < 0
        or (not zero and value == 0)
    ):
        restriction = "non-negative" if zero else "positive"
        raise ValueError(f"{name} must be finite and {restriction}.")
    return float(value)


def _matrix(value, name, *, probabilities=False):
    value = check_matrix(value, name=name, probabilities=probabilities)
    if not isinstance(value, (np.ndarray, csr_matrix)):
        raise TypeError("Online methods support NumPy arrays and SciPy CSR matrices.")
    return value


def _events(y, p):
    """Nonzero union for one row, without materializing a sparse label vector."""
    if issparse(y):
        yi, pi = y.indices[y.data != 0], p.indices[p.data != 0]
        yv, pv = y.data[y.data != 0], p.data[p.data != 0]
    else:
        y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
        yi, pi = np.flatnonzero(y), np.flatnonzero(p)
        yv, pv = y[yi], p[pi]
    indices = np.union1d(yi, pi)
    truth = np.zeros(indices.size, dtype=np.float64)
    pred = np.zeros(indices.size, dtype=np.float64)
    truth[np.searchsorted(indices, yi)] = yv
    pred[np.searchsorted(indices, pi)] = pv
    return indices, truth, pred


class _OnlineDecisionRule:
    def __init__(self, metric, *, k, regularization, feedback):
        self.metric = get_metric(metric)
        self.k = k
        # Label-independent validation; the upper bound is checked on input.
        if k is not None and (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k <= 0
        ):
            raise ValueError("k must be None or a positive integer.")
        self.regularization = _positive(regularization, "regularization", zero=True)
        if feedback not in ("labels", "probabilities"):
            raise ValueError("feedback must be 'labels' or 'probabilities'.")
        self.feedback = feedback
        self.reset()

    def reset(self):
        """Discard all learned state, retaining constructor parameters."""
        for name in (
            "n_labels_", "_counts", "_k", "lambda_", "label_steps_",
            "_a", "_b", "_a0", "_b0", "_a_tn_sum", "_b_tn_sum", "_tn_free",
        ):
            self.__dict__.pop(name, None)
        self.n_samples_seen_ = 0
        self._weights_cache = None
        return self

    def _initialize(self, n_labels):
        self._k = check_k(self.k, n_labels)
        self.n_labels_ = n_labels
        self._counts = np.full((3, n_labels), self.regularization, dtype=np.float64)

    def _ensure_shape(self, matrix):
        if not hasattr(self, "n_labels_"):
            self._initialize(matrix.shape[1])
        elif matrix.shape[1] != self.n_labels_:
            raise ValueError(
                f"Expected {self.n_labels_} labels, got {matrix.shape[1]}."
            )

    def _confusion(self, indices=None):
        values = self._counts if indices is None else self._counts[:, indices]
        # Deriving TN lazily avoids an O(labels) increment on every sparse row.
        tn = self.n_samples_seen_ + 4 * self.regularization - values.sum(axis=0)
        return values[0], values[1], values[2], tn

    @property
    def confusion_(self):
        """Snapshot of accumulated confusion counts, including pseudocounts."""
        if not hasattr(self, "n_labels_"):
            raise ValueError("No input has initialized the label dimension yet.")
        return ConfusionMatrix(*(part.copy() for part in self._confusion()))

    def _proba(self, proba):
        proba = _matrix(proba, "proba", probabilities=True)
        check_candidates(proba, check_k(self.k, proba.shape[1]))
        self._ensure_shape(proba)
        return proba

    def _predict_row(self, row):
        if issparse(row):
            indices, probabilities = row.indices, row.data
        else:
            probabilities = np.asarray(row).ravel()
            indices = np.arange(self.n_labels_)
        a, b = self._weights(indices)
        gains = probabilities * a + b
        if not np.all(np.isfinite(gains)):
            raise ValueError(
                "Prediction gains are non-finite; check the metric and regularization."
            )
        if self._k:
            # Partition is linear in the candidate count. Only the selected
            # labels are sorted; equal gains prefer smaller label indices.
            cutoff_position = gains.size - self._k
            cutoff = np.partition(gains, cutoff_position)[cutoff_position]
            higher = indices[gains > cutoff]
            tied = indices[gains == cutoff]
            selected = np.concatenate((higher, tied[:self._k - higher.size]))
        else:
            selected = indices[gains >= 0.0]
        selected = np.sort(selected)
        if issparse(row):
            return csr_matrix(
                (np.ones(selected.size), selected, [0, selected.size]),
                shape=(1, self.n_labels_),
            )
        result = np.zeros((1, self.n_labels_), dtype=np.float64)
        result[0, selected] = 1.0
        return result

    def _stack(self, rows, template):
        if not rows:
            if issparse(template):
                return csr_matrix(template.shape, dtype=np.float64)
            return np.zeros(template.shape)
        if issparse(template):
            return vstack(rows, format="csr")
        return np.concatenate(rows, axis=0)

    def predict(self, proba):
        """Predict at the current state without incorporating feedback.

        The first input initializes the label dimension. Later predictions do
        not change learned counts, update counters, or SOLO's ratio estimates.
        """
        proba = self._proba(proba)
        rows = [self._predict_row(proba[i:i + 1]) for i in range(proba.shape[0])]
        return self._stack(rows, proba)

    def update(self, y_true, y_pred, proba=None):
        """Incorporate supplied predictions and feedback, in row order.

        With ``feedback='probabilities'``, ``proba`` is required and supplies
        fractional feedback instead of the observed labels.
        """
        y_true = _matrix(y_true, "y_true")
        y_pred = _matrix(y_pred, "y_pred")
        check_pair(y_pred, y_true)
        if issparse(y_pred):
            binary = np.all((y_pred.data == 0) | (y_pred.data == 1))
        else:
            binary = np.all((y_pred == 0) | (y_pred == 1))
        if not binary:
            raise ValueError("y_pred must contain binary predictions.")
        if proba is not None:
            proba = _matrix(proba, "proba", probabilities=True)
            check_pair(proba, y_true)
        if self.feedback == "probabilities" and proba is None:
            raise ValueError("proba is required when feedback='probabilities'.")
        self._ensure_shape(y_true)
        source = proba if self.feedback == "probabilities" else y_true
        for i in range(y_true.shape[0]):
            self._update_row(source[i:i + 1], y_pred[i:i + 1])
        return self

    def predict_update(self, proba, y_true):
        """Predict each row, update from its feedback, then proceed to the next."""
        proba = _matrix(proba, "proba", probabilities=True)
        y_true = _matrix(y_true, "y_true")
        check_pair(proba, y_true)
        proba = self._proba(proba)
        source = proba if self.feedback == "probabilities" else y_true
        predictions = []
        for i in range(proba.shape[0]):
            prediction = self._predict_row(proba[i:i + 1])
            predictions.append(prediction)
            self._update_row(source[i:i + 1], prediction)
        return self._stack(predictions, proba)

    def partial_fit(self, proba, y_true):
        """Consume a stream, retaining only the current row's prediction."""
        proba = _matrix(proba, "proba", probabilities=True)
        y_true = _matrix(y_true, "y_true")
        check_pair(proba, y_true)
        proba = self._proba(proba)
        source = proba if self.feedback == "probabilities" else y_true
        for i in range(proba.shape[0]):
            prediction = self._predict_row(proba[i:i + 1])
            self._update_row(source[i:i + 1], prediction)
        return self

    def _accumulate(self, indices, truth, pred):
        tp = truth * pred
        self._counts[0, indices] += tp
        self._counts[1, indices] += pred - tp
        self._counts[2, indices] += truth - tp
        self.n_samples_seen_ += 1
        self._weights_cache = None


class OMMA(_OnlineDecisionRule):
    """Online metric maximization through gradients of running confusion rates.

    ``metric`` is a registered metric name or a ``Metric`` with an
    autograd-compatible scalar callable. Gradients use the complete confusion
    state, including for sparse inputs and pooled objectives. The state and
    gradient cost O(labels); sparse input matrices are never densified.
    ``regularization`` initializes each confusion entry with a pseudocount.
    ``k=None`` uses nonnegative gains; a positive ``k`` selects exactly k
    candidates per row.
    """

    def __init__(
        self, metric="macro_f1", *, k=None, regularization=1.0, feedback="labels"
    ):
        super().__init__(metric, k=k, regularization=regularization, feedback=feedback)
        if not self.metric.differentiable:
            raise ValueError("OMMA requires a differentiable metric; coverage is supported by BlockCoordinate.")
        self._gradient = autograd.grad(self.metric, argnum=[0, 1, 2, 3])

    def _weights(self, indices):
        if self._weights_cache is None:
            scale = max(self.n_samples_seen_ + 4 * self.regularization, 1.0)
            rates = tuple(value / scale for value in self._confusion())
            tp, fp, fn, tn = self._gradient(*rates)
            self._weights_cache = (
                np.broadcast_to(tp - fp - fn + tn, (self.n_labels_,)),
                np.broadcast_to(fp - tn, (self.n_labels_,)),
            )
        a, b = self._weights_cache
        return a[indices], b[indices]

    def _update_row(self, y_true, y_pred):
        self._accumulate(*_events(y_true, y_pred))


class SOLO(_OnlineDecisionRule):
    """Stochastic online optimization of linear-fractional metrics.

    Adapted from the experiments' OMMALF, OMMALFMacro, and OMMALFMacroAtK.
    A micro metric tracks one ratio; a macro metric tracks one per label.
    After each feedback row, the ratio is projected to ``bounds`` after adding
    ``learning_rate / (step + offset)**decay`` times its LF residual. For
    TN-free macro metrics without offsets, step counts label events (nonzero
    truth or prediction), consistently for dense and sparse inputs. Other
    macro metrics update all labels on each row. ``clock='auto'`` uses this
    label clock for unconstrained macro objectives and the global row count
    for micro or macro top-k objectives. ``clock='global'`` and
    ``clock='label'`` can override the choice for macro objectives.

    Macro top-k uses the original denominator-normalized gain heuristic;
    it does not guarantee an optimum for the coupled sum of ratios.
    ``regularization`` initializes confusion counts used by this heuristic.
    It does not alter the per-example LF residual or ``lambda0``.
    """

    def __init__(
        self,
        metric="macro_f1",
        *,
        k=None,
        learning_rate=0.5,
        decay=1.0,
        offset=1.0,
        regularization=1.0,
        lambda0=0.5,
        bounds=(0.0, 1.0),
        clip=None,
        clock="auto",
        feedback="labels",
    ):
        self.learning_rate = _positive(learning_rate, "learning_rate")
        self.decay = _positive(decay, "decay", zero=True)
        self.offset = _positive(offset, "offset", zero=True)
        bounds = np.asarray(bounds, dtype=np.float64)
        if (
            bounds.shape != (2,)
            or not np.all(np.isfinite(bounds))
            or bounds[0] >= bounds[1]
        ):
            raise ValueError("bounds must be two finite increasing numbers.")
        self.bounds = tuple(bounds)
        if (
            not np.isscalar(lambda0)
            or not np.isfinite(lambda0)
            or not bounds[0] <= lambda0 <= bounds[1]
        ):
            raise ValueError("lambda0 must be finite and within bounds.")
        self.lambda0 = float(lambda0)
        self.clip = None if clip is None else _positive(clip, "clip")
        if clock not in ("auto", "global", "label"):
            raise ValueError("clock must be 'auto', 'global', or 'label'.")
        self.clock = clock
        super().__init__(metric, k=k, regularization=regularization, feedback=feedback)
        if self.metric.ratio is None:
            raise ValueError("SOLO requires a metric with linear-fractional coefficients.")
        if self.metric.average not in ("micro", "macro"):
            raise ValueError("SOLO requires a micro or macro metric.")
        if self.metric.average == "micro" and clock == "label":
            raise ValueError("Micro objectives require a global clock.")

    def _initialize(self, n_labels):
        ratio = self.metric.ratio

        def expand(coefficients):
            result = []
            if len(coefficients) != 4:
                raise ValueError("LF coefficients must contain tp, fp, fn, tn.")
            for value in coefficients:
                array = np.asarray(value, dtype=np.float64)
                if array.ndim == 0:
                    array = np.full(n_labels, array.item())
                if array.shape != (n_labels,) or not np.all(np.isfinite(array)):
                    raise ValueError(
                        "LF coefficients must be finite scalars or label-length vectors."
                    )
                result.append(array.copy())
            return np.asarray(result)

        numerator, denominator = expand(ratio.numerator), expand(ratio.denominator)
        a0, b0 = float(ratio.numerator_offset), float(ratio.denominator_offset)
        if not np.isfinite(a0) or not np.isfinite(b0):
            raise ValueError("LF offsets must be finite.")
        super()._initialize(n_labels)
        self._a, self._b = numerator, denominator
        self._a0, self._b0 = a0, b0
        self._a_tn_sum = float(numerator[3].sum())
        self._b_tn_sum = float(denominator[3].sum())
        self._tn_free = (
            a0 == b0 == 0
            and not np.any(numerator[3])
            and not np.any(denominator[3])
        )
        self.lambda_ = (
            np.full(n_labels, self.lambda0)
            if self.metric.average == "macro" else self.lambda0
        )
        self.label_steps_ = np.zeros(n_labels, dtype=np.int64)

    def _weights(self, indices):
        lam = self.lambda_[indices] if self.metric.average == "macro" else self.lambda_
        gradient = self._a[:, indices] - self._b[:, indices] * lam
        a = gradient[0] - gradient[1] - gradient[2] + gradient[3]
        b = gradient[1] - gradient[3]
        if self.metric.average == "macro" and self._k:
            scale = max(self.n_samples_seen_ + 4 * self.regularization, 1.0)
            rates = np.asarray(self._confusion(indices)) / scale
            denominator = np.maximum(
                np.sum(self._b[:, indices] * rates, axis=0) + self._b0, 1e-8
            )
            a, b = a / denominator, b / denominator
        return a, b

    def _update_row(self, y_true, y_pred):
        indices, truth, pred = _events(y_true, y_pred)
        tp = truth * pred
        contributions = np.asarray((tp, pred - tp, truth - tp, tp - truth - pred))
        # TN consists of an all-ones baseline plus the sparse correction above.
        if self.metric.average == "micro":
            numerator = (
                np.sum(self._a[:, indices] * contributions)
                + self._a_tn_sum + self._a0
            )
            denominator = (
                np.sum(self._b[:, indices] * contributions)
                + self._b_tn_sum + self._b0
            )
            residual = numerator - self.lambda_ * denominator
            if self.clip is not None:
                residual = np.clip(residual, -self.clip, self.clip)
            step = self.n_samples_seen_ + 1
            alpha = self.learning_rate / (step + self.offset)**self.decay
            self.lambda_ = float(np.clip(self.lambda_ + alpha * residual, *self.bounds))
        else:
            if self._tn_free:
                affected = indices
                numerator = np.sum(self._a[:, indices] * contributions, axis=0)
                denominator = np.sum(self._b[:, indices] * contributions, axis=0)
            else:
                affected = np.arange(self.n_labels_)
                numerator = self._a[3].copy() + self._a0
                denominator = self._b[3].copy() + self._b0
                numerator[indices] += np.sum(
                    self._a[:, indices] * contributions, axis=0
                )
                denominator[indices] += np.sum(
                    self._b[:, indices] * contributions, axis=0
                )
            residual = numerator - self.lambda_[affected] * denominator
            if self.clip is not None:
                residual = np.clip(residual, -self.clip, self.clip)
            self.label_steps_[affected] += 1
            global_clock = (
                self.clock == "global" or (self.clock == "auto" and self._k)
            )
            step = (
                self.n_samples_seen_ + 1
                if global_clock else self.label_steps_[affected]
            )
            alpha = self.learning_rate / (step + self.offset)**self.decay
            self.lambda_[affected] = np.clip(
                self.lambda_[affected] + alpha * residual, *self.bounds
            )
        self._accumulate(indices, truth, pred)


__all__ = ["OMMA", "SOLO"]
