"""Batch inference and calibration over conditional probability estimates.

NumPy arrays and SciPy CSR matrices are supported by all optimizers. CSR
entries define candidate labels for BlockCoordinate and FrankWolfe; implicit
zeros do not participate in label selection. Bisection also supports Torch.
"""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix

from ._core.bisection import find_classifier_using_bisection
from ._core.block_coordinate import (
    predict_using_bc_with_0approx, predict_optimizing_coverage_using_bc,
)
from ._core.frank_wolfe import find_classifier_using_fw
from .metrics import get_metric
from .validation import check_candidates, check_k, check_matrix, check_pair


def _check_optimizer_options(max_iter, tol):
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not np.isscalar(tol) or not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative.")


def _check_batch_backend(proba):
    if not isinstance(proba, (np.ndarray, csr_matrix)):
        raise TypeError(
            "BlockCoordinate and FrankWolfe currently support NumPy and SciPy CSR "
            "inputs. Convert Torch tensors explicitly with .detach().cpu().numpy()."
        )


def _check_fitted(estimator):
    if not hasattr(estimator, "classifier_"):
        raise RuntimeError("Call fit(proba, y_true) before predict(proba).")


class BlockCoordinate:
    """Optimize predictions jointly for one batch using block coordinate ascent.

    ``metric`` is a registered name or a :class:`moli.metrics.Metric` with a
    macro average and a binary utility. ``metric="coverage"`` selects the
    specialized expected label-coverage optimizer and requires positive ``k``.
    ``k=None`` leaves the number of
    positive predictions unconstrained. Each call starts a new optimization;
    this method does not fit a classifier for future batches.
    """

    def __init__(
        self, metric="macro_f1", *, k=None, max_iter=100, tol=1e-6,
        random_state=None,
    ):
        _check_optimizer_options(max_iter, tol)
        self.metric = metric
        self.k = k
        self.max_iter = int(max_iter)
        self.tol = tol
        self.random_state = random_state

    def predict(self, proba):
        """Return binary predictions and store optimization history in diagnostics_."""
        proba = check_matrix(proba, probabilities=True)
        _check_batch_backend(proba)
        k = check_k(self.k, proba.shape[1])
        check_candidates(proba, k)
        if isinstance(self.metric, str) and self.metric == "coverage":
            if not k:
                raise ValueError("Coverage optimization requires a positive k.")
            prediction, diagnostics = predict_optimizing_coverage_using_bc(
                proba, k, max_iters=self.max_iter, tolerance=self.tol,
                seed=self.random_state, return_meta=True,
            )
            self.n_labels_ = proba.shape[1]
            self.metric_ = get_metric("coverage")
            self.diagnostics_ = diagnostics
            return prediction
        metric = get_metric(self.metric)
        if isinstance(proba, csr_matrix) and metric.ratio is not None:
            coefficients = (*metric.ratio.numerator, *metric.ratio.denominator)
            if any(np.ndim(coef) for coef in coefficients):
                raise TypeError(
                    "Sparse BlockCoordinate does not support label-vector ratio "
                    "coefficients; use scalar coefficients or dense probabilities."
                )
        if metric.average != "macro" or metric.binary is None:
            raise ValueError("BlockCoordinate requires a decomposable macro metric.")
        prediction, diagnostics = predict_using_bc_with_0approx(
            proba, metric.binary, k,
            max_iters=self.max_iter, tolerance=self.tol,
            seed=self.random_state, return_meta=True,
        )
        self.n_labels_ = proba.shape[1]
        self.metric_ = metric
        self.diagnostics_ = diagnostics
        return prediction


class FrankWolfe:
    """Fit a randomized weighted decision rule on a labeled calibration sample.

    The first argument to ``fit`` is a probability matrix, rather than feature
    data. Call ``predict`` on fresh probabilities to apply the fitted rule.
    ``random_state`` makes classifier sampling reproducible across calls.
    """

    def __init__(
        self, metric="macro_f1", *, k=None, max_iter=100, tol=1e-6,
        random_state=None,
    ):
        _check_optimizer_options(max_iter, tol)
        self.metric = metric
        self.k = k
        self.max_iter = int(max_iter)
        self.tol = tol
        self.random_state = random_state

    def fit(self, proba, y_true):
        """Calibrate the decision rule; return self."""
        proba, y_true = check_pair(proba, y_true)
        _check_batch_backend(proba)
        k = check_k(self.k, proba.shape[1])
        check_candidates(proba, k)
        metric = get_metric(self.metric)
        if not metric.differentiable:
            raise ValueError("FrankWolfe requires a differentiable metric; coverage is available through BlockCoordinate.")
        classifier, diagnostics = find_classifier_using_fw(
            y_true, proba, metric, k,
            max_iters=self.max_iter, tolerance=self.tol,
            seed=self.random_state, return_meta=True,
        )
        self.classifier_ = classifier
        self.metric_ = metric
        self.n_labels_ = proba.shape[1]
        self.diagnostics_ = diagnostics
        return self

    def predict(self, proba):
        """Apply the fitted rule, preserving the input matrix's format and dtype."""
        _check_fitted(self)
        proba = check_matrix(proba, probabilities=True)
        _check_batch_backend(proba)
        if proba.shape[1] != self.n_labels_:
            raise ValueError(f"Expected {self.n_labels_} labels, got {proba.shape[1]}.")
        check_candidates(proba, self.classifier_.k)
        return self.classifier_.predict(proba, seed=self.random_state)


class Bisection:
    """Calibrate a multiclass ratio-of-linear utility by bisection.

    ``numerator`` and ``denominator`` are square coefficient matrices whose
    rows represent true classes and columns represent predicted classes.
    Inputs must contain class probabilities summing to one per row, and
    labels must be one-hot indicators. Bounds must bracket the utility.
    """

    def __init__(
        self, numerator, denominator, *, max_iter=100, tol=1e-6,
        lower_bound=0.0, upper_bound=1.0,
    ):
        _check_optimizer_options(max_iter, tol)
        self.numerator = np.array(numerator, dtype=np.float64, copy=True)
        self.denominator = np.array(denominator, dtype=np.float64, copy=True)
        self.max_iter = int(max_iter)
        self.tol = tol
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def fit(self, proba, y_true):
        """Calibrate the decision rule; return self."""
        proba, y_true = check_pair(proba, y_true)
        classifier, diagnostics = find_classifier_using_bisection(
            y_true, proba, self.numerator, self.denominator,
            max_iters=self.max_iter, tolerance=self.tol,
            lower_bound=self.lower_bound, upper_bound=self.upper_bound,
            return_meta=True,
        )
        self.classifier_ = classifier
        self.n_labels_ = proba.shape[1]
        self.diagnostics_ = diagnostics
        return self

    def predict(self, proba):
        """Apply the fitted decision rule to a probability matrix."""
        _check_fitted(self)
        proba = check_matrix(proba, probabilities=True)
        if proba.shape[1] != self.n_labels_:
            raise ValueError(f"Expected {self.n_labels_} labels, got {proba.shape[1]}.")
        return self.classifier_.predict(proba)
