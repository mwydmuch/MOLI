"""Stateless weighted and top-k decisions."""

import numpy as np

from ._core.weighted_prediction import predict_weighted_per_instance
from .validation import check_candidates, check_k, check_matrix, is_torch


def _parameter(value, proba, name, *, scalar=False):
    if value is None:
        return None
    if is_torch(proba):
        import torch
        value = torch.as_tensor(value, dtype=proba.dtype, device=proba.device)
        finite = bool(torch.isfinite(value).all())
    else:
        value = np.asarray(value, dtype=proba.dtype)
        finite = bool(np.isfinite(value).all())
    if not finite or (value.shape != (proba.shape[1],) and not (scalar and value.ndim == 0)):
        raise ValueError(f"{name} must be finite and have one value per label" + (" or be a scalar" if scalar else ""))
    return value.item() if value.ndim == 0 else value


def predict(proba, *, k=None, threshold=0.5, weights=None, intercept=None):
    """Select top-k labels or labels with weighted probability >= threshold.

    The score is ``weights * proba + intercept`` (defaults 1 and 0).
    ``k=None`` means thresholding. A positive k ignores the threshold.
    CSR prediction considers stored entries only, including explicit zeros;
    each row must contain at least k stored candidates for top-k prediction.
    The return value has the same shape and matrix backend as proba.
    """
    proba = check_matrix(proba, probabilities=True)
    budget = check_k(k, proba.shape[1])
    check_candidates(proba, budget)
    weights = _parameter(weights, proba, "weights")
    intercept = _parameter(intercept, proba, "intercept")
    threshold = _parameter(threshold, proba, "threshold", scalar=True)
    if threshold is None:
        raise ValueError("threshold must be a finite scalar or label vector")
    # The sparse kernel takes a scalar threshold, so move label thresholds
    # into the intercept before dispatch. This also retains candidate indices.
    if not budget and not np.isscalar(threshold):
        intercept = -threshold if intercept is None else intercept - threshold
        threshold = 0.0
    return predict_weighted_per_instance(proba, budget, th=threshold, a=weights, b=intercept)
