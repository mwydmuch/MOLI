"""Input contracts shared by MOLI's public interfaces."""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix

from ._core.types import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch


def is_torch(value):
    return TORCH_AVAILABLE and isinstance(value, torch.Tensor)


def check_matrix(value, name="proba", probabilities=False):
    """Validate a nonempty 2D matrix; canonicalize CSR without dropping zeros.

    Integer/bool input is promoted to floating point. CSR inputs are copied,
    duplicate entries summed and indices sorted; callers' matrices are untouched.
    """
    if not isinstance(value, (np.ndarray, csr_matrix)) and not is_torch(value):
        raise TypeError(f"{name} must be a NumPy array, SciPy csr_matrix, or Torch tensor")
    if value.ndim != 2 or min(value.shape) == 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if is_torch(value):
        if value.is_complex() or value.layout != torch.strided:
            raise TypeError(f"{name} must be a real dense Torch tensor")
        value = value.detach()
        if value.dtype not in (torch.float32, torch.float64):
            value = value.to(dtype=torch.float32)
        finite = bool(torch.isfinite(value).all())
        in_range = bool(((value >= 0) & (value <= 1)).all()) if probabilities else True
    else:
        if value.dtype.kind not in "biuf":
            raise TypeError(f"{name} must contain real numeric values")
        if isinstance(value, csr_matrix):
            value = value.copy()
            if value.dtype not in (np.dtype("float32"), np.dtype("float64")):
                value = value.astype(np.float64)
            value.sum_duplicates()
            value.sort_indices()
            data = value.data
        else:
            if value.dtype not in (np.dtype("float32"), np.dtype("float64")):
                value = value.astype(np.float64)
            data = value
        finite = bool(np.isfinite(data).all())
        in_range = bool(((data >= 0) & (data <= 1)).all()) if probabilities else True
    if not finite:
        raise ValueError(f"{name} must contain only finite values")
    if not in_range:
        raise ValueError(f"{name} must contain probabilities in [0, 1]")
    return value


def check_binary(value, name="y_true"):
    value = check_matrix(value, name=name)
    data = value.data if isinstance(value, csr_matrix) else value
    if not bool(((data == 0) | (data == 1)).all()):
        raise ValueError(f"{name} must contain only binary values (0 or 1)")
    return value


def check_pair(proba, y_true):
    proba = check_matrix(proba, probabilities=True)
    y_true = check_binary(y_true)
    if proba.shape != y_true.shape:
        raise ValueError("proba and y_true must have the same shape")
    if (isinstance(proba, csr_matrix) != isinstance(y_true, csr_matrix)
            or is_torch(proba) != is_torch(y_true)):
        raise TypeError("proba and y_true must use the same matrix backend")
    if is_torch(proba) and proba.device != y_true.device:
        raise ValueError("proba and y_true must be on the same device")
    return proba, y_true


def check_k(k, n_labels):
    """Translate the public None/no-budget contract to the kernel's zero."""
    if k is None:
        return 0
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= n_labels:
        raise ValueError("k must be None or an integer between 1 and the number of labels")
    return int(k)


def check_candidates(proba, k):
    if k and isinstance(proba, csr_matrix) and np.any(np.diff(proba.indptr) < k):
        raise ValueError("every CSR row must store at least k candidate labels; implicit zeros are not candidates")

