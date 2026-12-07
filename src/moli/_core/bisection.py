# Adapted from xcolumns; original MIT license and authors are in LICENSE.
"""Batch bisection for multiclass ratio-of-linear utilities.

This module implements Algorithm 2 from Narasimhan et al. (ICML 2015),
"Consistent Multiclass Algorithms for Complex Performance Measures".
"""

from time import time
from typing import Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix

from .types import TORCH_AVAILABLE, DType, Matrix


if TORCH_AVAILABLE:
    import torch


def _validate_coefficient_matrix(
    matrix: np.ndarray,
    name: str,
    n_classes: int,
) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (n_classes, n_classes):
        raise ValueError(
            f"{name} must have shape ({n_classes}, {n_classes}), "
            f"got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    return matrix


def _true_class_indices(y_true: Matrix) -> np.ndarray:
    """Extract one class index per row from a multiclass indicator matrix."""
    if isinstance(y_true, np.ndarray):
        if y_true.ndim != 2:
            raise ValueError("y_true must be a two-dimensional matrix.")
        if not np.all(np.isfinite(y_true)):
            raise ValueError("y_true must contain only finite values.")
        if not np.allclose(y_true.sum(axis=1), 1.0):
            raise ValueError("y_true must contain exactly one label per row.")
        if np.any(y_true < 0):
            raise ValueError("y_true must be non-negative.")
        if not np.allclose(y_true, np.rint(y_true)):
            raise ValueError("y_true must be a binary indicator matrix.")
        return np.argmax(y_true, axis=1)

    if isinstance(y_true, csr_matrix):
        if np.any(y_true.getnnz(axis=1) != 1):
            raise ValueError("y_true must contain exactly one label per row.")
        if not np.allclose(y_true.data, 1.0):
            raise ValueError("y_true must be a binary indicator matrix.")
        return y_true.indices[y_true.indptr[:-1]].astype(np.int64, copy=False)

    if TORCH_AVAILABLE and isinstance(y_true, torch.Tensor):
        if y_true.ndim != 2:
            raise ValueError("y_true must be a two-dimensional matrix.")
        if not bool(torch.isfinite(y_true).all()):
            raise ValueError("y_true must contain only finite values.")
        if not bool(torch.allclose(y_true.sum(dim=1), torch.ones_like(y_true[:, 0]))):
            raise ValueError("y_true must contain exactly one label per row.")
        if bool((y_true < 0).any()):
            raise ValueError("y_true must be non-negative.")
        if not bool(torch.allclose(y_true, torch.round(y_true))):
            raise ValueError("y_true must be a binary indicator matrix.")
        return torch.argmax(y_true, dim=1).detach().cpu().numpy()

    raise ValueError(
        "y_true must be a numpy array, scipy CSR matrix, or torch tensor."
    )


def _validate_probabilities(y_proba: Matrix) -> None:
    """Validate that rows are finite probability-simplex vectors."""
    if isinstance(y_proba, np.ndarray):
        finite = np.all(np.isfinite(y_proba))
        non_negative = np.all(y_proba >= 0)
        row_sums = y_proba.sum(axis=1)
    elif isinstance(y_proba, csr_matrix):
        finite = np.all(np.isfinite(y_proba.data))
        non_negative = np.all(y_proba.data >= 0)
        row_sums = np.asarray(y_proba.sum(axis=1)).ravel()
    elif TORCH_AVAILABLE and isinstance(y_proba, torch.Tensor):
        finite = bool(torch.isfinite(y_proba).all())
        non_negative = not bool((y_proba < 0).any())
        row_sums = y_proba.sum(dim=1)
        if not finite or not non_negative or not bool(
            torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
        ):
            raise ValueError(
                "y_proba rows must be finite non-negative probabilities "
                "summing to one."
            )
        return
    else:
        raise ValueError(
            "y_proba must be a numpy array, scipy CSR matrix, or torch tensor."
        )

    if not finite or not non_negative or not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(
            "y_proba rows must be finite non-negative probabilities summing to one."
        )


def _expected_coefficients(
    y_proba: Matrix,
    coefficients: np.ndarray,
):
    """Calculate conditional expected coefficients for every prediction."""
    if isinstance(y_proba, np.ndarray):
        return np.asarray(y_proba @ coefficients)
    if isinstance(y_proba, csr_matrix):
        return np.asarray(y_proba @ coefficients)
    if TORCH_AVAILABLE and isinstance(y_proba, torch.Tensor):
        tensor = torch.as_tensor(
            coefficients,
            dtype=y_proba.dtype,
            device=y_proba.device,
        )
        return y_proba @ tensor
    raise ValueError(
        "y_proba must be a numpy array, scipy CSR matrix, or torch tensor."
    )


def _last_argmax(scores) -> np.ndarray:
    """Argmax with ties resolved in favor of the larger class index."""
    n_classes = scores.shape[1]
    if isinstance(scores, np.ndarray):
        return n_classes - 1 - np.argmax(scores[:, ::-1], axis=1)
    if TORCH_AVAILABLE and isinstance(scores, torch.Tensor):
        indices = n_classes - 1 - torch.argmax(torch.flip(scores, dims=(1,)), dim=1)
        return indices.detach().cpu().numpy()
    raise ValueError(f"Unsupported score type: {type(scores)}")


def _prediction_from_indices(
    class_indices: np.ndarray,
    reference: Matrix,
    dtype: Optional[DType] = None,
) -> Matrix:
    n_samples, n_classes = reference.shape
    output_dtype = reference.dtype if dtype is None else dtype

    if isinstance(reference, np.ndarray):
        prediction = np.zeros(reference.shape, dtype=output_dtype)
        prediction[np.arange(n_samples), class_indices] = 1
        return prediction

    if isinstance(reference, csr_matrix):
        data = np.ones(n_samples, dtype=output_dtype)
        indptr = np.arange(n_samples + 1, dtype=np.int64)
        return csr_matrix(
            (data, class_indices, indptr),
            shape=(n_samples, n_classes),
            dtype=output_dtype,
        )

    if TORCH_AVAILABLE and isinstance(reference, torch.Tensor):
        prediction = torch.zeros(
            reference.shape,
            dtype=reference.dtype if dtype is None else dtype,
            device=reference.device,
        )
        prediction[
            torch.arange(n_samples, device=reference.device),
            torch.as_tensor(class_indices, device=reference.device),
        ] = 1
        return prediction

    raise ValueError(f"Unsupported reference type: {type(reference)}")


class BisectionClassifier:
    """Deterministic plug-in classifier returned by batch bisection."""

    def __init__(self, gain_matrix: np.ndarray, gamma: float):
        gain_matrix = np.asarray(gain_matrix, dtype=np.float64)
        if gain_matrix.ndim != 2 or gain_matrix.shape[0] != gain_matrix.shape[1]:
            raise ValueError("gain_matrix must be a square matrix.")
        self.gain_matrix = gain_matrix
        self.gamma = float(gamma)

    def predict(
        self,
        y_proba: Matrix,
        dtype: Optional[DType] = None,
        return_meta: bool = False,
    ) -> Union[Matrix, Tuple[Matrix, dict]]:
        """Predict the class maximizing conditional expected gain."""
        if len(y_proba.shape) != 2:
            raise ValueError("y_proba must be a two-dimensional matrix.")
        if y_proba.shape[1] != self.gain_matrix.shape[0]:
            raise ValueError(
                "y_proba and gain_matrix must have the same number of classes."
            )
        _validate_probabilities(y_proba)

        start = time()
        scores = _expected_coefficients(y_proba, self.gain_matrix)
        class_indices = _last_argmax(scores)
        prediction = _prediction_from_indices(class_indices, y_proba, dtype=dtype)
        if return_meta:
            return prediction, {"time": time() - start, "gamma": self.gamma}
        return prediction


def find_classifier_using_bisection(
    y_true: Matrix,
    y_proba: Matrix,
    numerator_matrix: np.ndarray,
    denominator_matrix: np.ndarray,
    kappa: int = 1,
    max_iters: Optional[int] = None,
    tolerance: float = 0.0,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    return_meta: bool = False,
) -> Union[BisectionClassifier, Tuple[BisectionClassifier, dict]]:
    r"""Fit Algorithm 2 for a ratio-of-linear multiclass utility.

    The utility is ``<A, C> / <B, C>``, where rows of the full confusion
    matrix ``C`` are true classes and columns are predicted classes. The
    supplied probabilities are the class-probability estimate from the
    paper, while ``y_true`` and ``y_proba`` together form its independent
    confusion-matrix calibration sample ``S2``.

    Scaling and shifting the paper's loss ``-(A - gamma B)`` does not change
    its plug-in argmin, so the implementation directly maximizes conditional
    expected gain under ``A - gamma B``.

    By default the iteration budget is ``kappa * n_samples``, as in the
    paper. The loop ends earlier only when the requested tolerance is met or
    floating-point bisection can no longer tighten the interval.
    """
    start = time()
    if len(y_true.shape) != 2 or len(y_proba.shape) != 2:
        raise ValueError("y_true and y_proba must be two-dimensional matrices.")
    if y_true.shape != y_proba.shape:
        raise ValueError("y_true and y_proba must have the same shape.")
    _validate_probabilities(y_proba)
    if not isinstance(kappa, int) or kappa <= 0:
        raise ValueError("kappa must be a positive integer.")
    if max_iters is not None and (not isinstance(max_iters, int) or max_iters <= 0):
        raise ValueError("max_iters must be a positive integer or None.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative.")
    if not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
        raise ValueError("Bisection bounds must be finite.")
    if lower_bound >= upper_bound:
        raise ValueError("lower_bound must be smaller than upper_bound.")

    n_samples, n_classes = y_true.shape
    numerator_matrix = _validate_coefficient_matrix(
        numerator_matrix, "numerator_matrix", n_classes
    )
    denominator_matrix = _validate_coefficient_matrix(
        denominator_matrix, "denominator_matrix", n_classes
    )
    true_indices = _true_class_indices(y_true)

    expected_numerator = _expected_coefficients(y_proba, numerator_matrix)
    expected_denominator = _expected_coefficients(y_proba, denominator_matrix)
    if TORCH_AVAILABLE and isinstance(expected_numerator, torch.Tensor):
        if not bool(torch.isfinite(expected_numerator).all()) or not bool(
            torch.isfinite(expected_denominator).all()
        ):
            raise ValueError("Conditional expected coefficients must be finite.")
    elif not np.all(np.isfinite(expected_numerator)) or not np.all(
        np.isfinite(expected_denominator)
    ):
        raise ValueError("Conditional expected coefficients must be finite.")

    planned_iters = kappa * n_samples if max_iters is None else max_iters
    alpha = float(lower_bound)
    beta = float(upper_bound)

    # A valid deterministic h0 for the paper's initialization. It is replaced
    # whenever a midpoint is certified feasible.
    initial_scores = expected_numerator - alpha * expected_denominator
    best_indices = _last_argmax(initial_scores)
    best_gamma = alpha
    best_numerator = float(numerator_matrix[true_indices, best_indices].sum())
    best_denominator = float(denominator_matrix[true_indices, best_indices].sum())
    if not np.isfinite(best_denominator) or best_denominator <= 0:
        raise ValueError(
            "denominator_matrix must yield a positive empirical denominator."
        )
    best_utility = best_numerator / best_denominator

    iterations = 0
    for iteration in range(1, planned_iters + 1):
        gamma = (alpha + beta) / 2.0
        if gamma == alpha or gamma == beta:
            break

        scores = expected_numerator - gamma * expected_denominator
        predicted_indices = _last_argmax(scores)
        numerator = float(
            numerator_matrix[true_indices, predicted_indices].sum()
        )
        denominator = float(
            denominator_matrix[true_indices, predicted_indices].sum()
        )
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(
                "denominator_matrix must yield a positive empirical denominator."
            )
        utility = numerator / denominator
        iterations = iteration

        if utility >= gamma:
            alpha = gamma
            best_gamma = gamma
            best_utility = utility
        else:
            beta = gamma

        if tolerance > 0 and beta - alpha <= tolerance:
            break

    # The classifier depends on the certified midpoint, not on the particular
    # calibration predictions retained above.
    classifier = BisectionClassifier(
        numerator_matrix - best_gamma * denominator_matrix,
        gamma=best_gamma,
    )
    if not return_meta:
        return classifier

    meta = {
        "time": time() - start,
        "iters": iterations,
        "planned_iters": planned_iters,
        "kappa": kappa,
        "tolerance": tolerance,
        "lower_bound": alpha,
        "upper_bound": beta,
        "gamma": best_gamma,
        "validation_utility": best_utility,
    }
    return classifier, meta
