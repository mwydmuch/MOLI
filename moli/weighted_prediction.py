from time import time
from typing import Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix

from .numba_csr_functions import numba_predict_weighted_per_instance_csr
from .types import TORCH_AVAILABLE, DenseMatrix, DType, Matrix
from .utils import unpack_csr_matrix, zeros_like

if TORCH_AVAILABLE:
    import torch


########################################################################################
# General functions for weighted prediction
########################################################################################


def _predict_weighted_per_instance_dense(
    y_proba: DenseMatrix,
    k: int,
    th: Union[float, DenseMatrix] = 0.0,
    a: Optional[DenseMatrix] = None,
    b: Optional[DenseMatrix] = None,
    keep_scores: bool = False,
    dtype: Optional[DType] = None,
) -> DenseMatrix:
    n = y_proba.shape[0]
    y_pred = zeros_like(y_proba, dtype=dtype)

    gains = y_proba
    if a is not None:
        gains = gains * a
    if b is not None:
        gains = gains + b

    if k > 0:
        # Numpy implementation
        if isinstance(y_proba, np.ndarray):
            top_k = np.argpartition(-gains, k - 1, axis=1)[:, :k]
            y_pred[np.arange(n)[:, None], top_k] = (
                gains[np.arange(n)[:, None], top_k] if keep_scores else 1
            )

        # Torch implementation
        elif TORCH_AVAILABLE and isinstance(y_proba, torch.Tensor):
            scores, top_k = torch.topk(gains, k, dim=1)
            y_pred.scatter_(1, top_k, scores.to(y_pred.dtype) if keep_scores else 1)
    else:
        mask = gains >= th
        if keep_scores and TORCH_AVAILABLE and isinstance(gains, torch.Tensor):
            y_pred[mask] = gains[mask].to(y_pred.dtype)
        else:
            y_pred[mask] = gains[mask] if keep_scores else 1

    return y_pred


def _predict_weighted_per_instance_csr(
    y_proba: csr_matrix,
    k: int,
    th: Union[float, np.ndarray] = 0.0,
    a: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    keep_scores: bool = False,
    dtype: Optional[np.dtype] = None,
) -> csr_matrix:
    n, m = y_proba.shape
    (
        y_pred_data,
        y_pred_indices,
        y_pred_indptr,
    ) = numba_predict_weighted_per_instance_csr(
        *unpack_csr_matrix(y_proba), k, th, a, b, keep_scores
    )

    return csr_matrix(
        (y_pred_data, y_pred_indices, y_pred_indptr), shape=(n, m), dtype=dtype
    )


def predict_weighted_per_instance(
    y_proba: Matrix,
    k: int,
    th: Union[float, DenseMatrix] = 0.0,
    a: Optional[DenseMatrix] = None,
    b: Optional[DenseMatrix] = None,
    dtype: Optional[DType] = None,
    keep_scores: bool = False,
    return_meta: bool = False,
    return_weights: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Returns the weighted prediction for each instance (row) in a provided
    matrix of conditional probabilities estimates of labels :math:`\boldsymbol{H}`, (**y_proba**),
    where each element :math:`\eta_{ij} = P(y_j|x_i)`
    is the probability of the label :math:`j` for the instance :math:`i`,
    The gains vector :math:`\boldsymbol{g}` is calculated for each instance :math:`i` as follows:

    .. math::
        \boldsymbol{g} = \boldsymbol{a} \odot \boldsymbol{\eta}_i + \boldsymbol{b}

    If **k** is larger than 0, the top **k** labels with the highest gains are selected for the instance.
    If **k** is 0, labels with gains greater than or equal to **th** are selected.
    For CSR input only stored entries are candidates, so a row may have fewer than **k** predictions.

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label of shape (n, m).
        k: The number of labels to predict for each instance.
        th: The single number threshold or a vector of thresholds for the gains. Only used if **k** is 0.
            If a vector, it needs to be a size of number of columns of **y_proba** (m).
        a: The vector of slopes (coefficients) :math:`\boldsymbol{a}` used for calculating gains.
           It needs to be a size of number of columns of **y_proba** (m).
           If equal to None, then :math:`\boldsymbol{a} = \boldsymbol{1}`.
        b: The vector of intercepts (constants) :math:`\boldsymbol{b}` used for calculating gains.
           It needs to be a size of number of columns of **y_proba** (m).
           If equal to None, then :math:`\boldsymbol{b} = \boldsymbol{0}`.
        keep_scores: Whether to keep the scores in the output prediction matrix instead of 1.
        dtype: The data type for the output matrix. If equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return meta data.
        return_weights: Include the weights **a** and **b** in the metadata.

    Returns:
        The binary prediction matrix: the shape and type of the matrix is the same as **y_proba**. If **return_meta** is True, additionally, a dictionary is returned, that contains the time taken to calculate the prediction.
    """

    # Arguments validation

    # Check y_proba
    if not isinstance(y_proba, Matrix):
        raise ValueError(
            "y_proba must be either np.ndarray, torch.Tensor, or csr_matrix"
        )

    if len(y_proba.shape) == 1:
        y_proba = y_proba.reshape(1, -1)
    elif len(y_proba.shape) != 2:
        raise ValueError("y_proba must be 1d or 2d")

    m = y_proba.shape[1]
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= m:
        raise ValueError("k must be an integer between 0 and the number of labels")

    # Keep fractional gains even when the model emits hard 0/1 probabilities.
    if isinstance(y_proba, (np.ndarray, csr_matrix)) and y_proba.dtype.kind in "bui":
        if dtype is None:
            dtype = y_proba.dtype
        y_proba = y_proba.astype(float)

    def vector(value, name):
        if not isinstance(value, DenseMatrix) or value.shape != (m,):
            raise ValueError(f"{name} must be a label vector of shape ({m},)")
        if TORCH_AVAILABLE and isinstance(y_proba, torch.Tensor):
            return torch.as_tensor(value, device=y_proba.device)
        if TORCH_AVAILABLE and isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    if a is not None:
        a = vector(a, "a")
    if b is not None:
        b = vector(b, "b")
    if k > 0:
        th = 0.0
    elif np.ndim(th) == 0:
        th = float(th)
    else:
        if isinstance(th, (list, tuple)):
            th = np.asarray(th)
        th = vector(th, "th")

    # Initialize the meta data dictionary
    if return_meta:
        meta = {"iters": 1, "time": time()}

    # Invoke the specialized implementation
    if isinstance(y_proba, DenseMatrix):
        y_pred = _predict_weighted_per_instance_dense(
            y_proba, k, th=th, a=a, b=b, dtype=dtype, keep_scores=keep_scores
        )
    elif isinstance(y_proba, csr_matrix):
        y_pred = _predict_weighted_per_instance_csr(
            y_proba, k, th=th, a=a, b=b, dtype=dtype, keep_scores=keep_scores
        )

    if return_meta:
        meta["time"] = time() - meta["time"]
        if return_weights:
            meta["a"] = a
            meta["b"] = b
        return y_pred, meta
    else:
        return y_pred


########################################################################################
# Specialized functions for specific metrics
########################################################################################


def predict_top_k(
    y_proba: Matrix,
    k: int,
    dtype: Optional[DType] = None,
    keep_scores: bool = False,
    return_meta: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the top **k** labels for each instance (row) in a provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**).
    This is optimal inference strategy for precision at k and nDCG at k.
    It is equivalent to calling ``predict_weighted_per_instance(y_proba, k=k, a=None, b=None, return_meta=return_meta)``.

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label.
        k: The number of labels to predict for each instance.
        keep_scores: Whether to keep the scores in the output prediction matrix instead of 1.
        dtype: The data type for the output matrix, if equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return metadata. Defaults to False.

    Returns:
        A matrix of the same shape and type as **y_proba** with **k** labels
        per row, or fewer if a CSR row contains fewer candidates.
        If **return_meta** is True, also returns a dictionary with elapsed time.
    """
    return predict_weighted_per_instance(
        y_proba, k=k, dtype=dtype, keep_scores=keep_scores, return_meta=return_meta
    )


def predict_optimizing_macro_recall(
    y_proba: Matrix,
    k: int,
    priors: DenseMatrix,
    epsilon: float = 1e-6,
    keep_scores: bool = False,
    dtype: Optional[DType] = None,
    return_meta: bool = False,
    return_weights: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the **k** labels for each instance (row)
    in a provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**),
    such that the prediction optimizes macro-averaged recall
    for the population with the given prior probabilities of labels (**priors**).
    It is equivalent to calling ``predict_weighted_per_instance(y_proba, k=k, a=1.0 / (priors + epsilon), return_meta=return_meta)``.

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label.
        k: The number of labels to predict for each instance.
        priors: The prior probabilities for each label.
        epsilon: A small value to avoid division by zero when calculating inverse of priors.
        keep_scores: Whether to keep the scores in the output prediction matrix instead of 1.
        dtype: The data type for the output matrix, if equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return metadata.

    Returns:
        The binary prediction matrix: with up to **k** labels in each row, the shape and type of the matrix is the same as **y_proba**. If **return_meta** is True, additionally, a dictionary is returned, that contains the time taken to calculate the prediction.
    """
    if priors.shape != y_proba.shape[-1:]:
        raise ValueError("priors must have one entry per label")

    weights = 1.0 / (priors + epsilon)
    return predict_weighted_per_instance(
        y_proba,
        k=k,
        a=weights,
        dtype=dtype,
        keep_scores=keep_scores,
        return_meta=return_meta,
        return_weights=return_weights,
    )


def predict_optimizing_macro_balanced_accuracy(
    y_proba: Matrix,
    k: int,
    priors: DenseMatrix,
    epsilon: float = 1e-6,
    dtype: Optional[DType] = None,
    return_meta: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the **k** labels for each instance (row)
    in a provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**),
    such that the prediction at **k** optimizes macro-averaged balanced accuracy
    for the population with the given prior probabilities of labels (**priors**).

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label.
        k: The number of labels to predict for each instance.
        priors: The prior probabilities for each label.
        epsilon: A small value to avoid division by zero when calculating inverse of priors.
        dtype: The data type for the output matrix, if equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return meta data.

    Returns:
        The binary prediction matrix: the shape and type of the matrix is the same as **y_proba**. If **return_meta** is True, additionally, a dictionary is returned, that contains the time taken to calculate the prediction.
    """
    if priors.shape != y_proba.shape[-1:]:
        raise ValueError("priors must have one entry per label")

    # p / prior - (1 - p) / (1 - prior) is affine in p.
    priors = (priors + epsilon).clip(epsilon, 1.0 - epsilon)
    b = -1.0 / (1.0 - priors)
    return predict_weighted_per_instance(
        y_proba, k=k, a=1.0 / priors - b, b=b, dtype=dtype, return_meta=return_meta
    )


def predict_log_weighted_per_instance(
    y_proba: Matrix,
    k: int,
    priors: DenseMatrix,
    epsilon: float = 1e-9,
    keep_scores: bool = False,
    dtype: Optional[DType] = None,
    return_meta: bool = False,
    return_weights: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the top **k** labels for each instance (row) in provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**) according to the log law weighting scheme:

    .. math::
        a = -\log (\pi + \epsilon)

    where :math:`\pi` (**priors**) is the prior probability of each label, :math:`\beta` (beta) is power parameter and :math:`\epsilon` (**epsilon**) is a small value to avoid domain error.

    It is equivalent to calling ``predict_weighted_per_instance(y_proba, k=k, a=-log(priors + epsilon), return_meta=return_meta)``.

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label.
        k: The number of labels to predict for each instance.
        priors: The prior probabilities for each label.
        epsilon: A small value to avoid domain error.
        keep_scores: Whether to keep the scores in the output prediction matrix instead of 1.
        dtype: The data type for the output matrix, if equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return meta data.

    Result
        The binary prediction matrix: with up to **k** labels in each row, the shape and type of the matrix is the same as **y_proba**. If **return_meta** is True, additionally, a dictionary is returned, that contains the time taken to calculate the prediction.
    """

    if priors.shape != y_proba.shape[-1:]:
        raise ValueError("priors must have one entry per label")

    if TORCH_AVAILABLE and isinstance(priors, torch.Tensor):
        weights = -torch.log(priors + epsilon)
    else:
        weights = -np.log(priors + epsilon)
    return predict_weighted_per_instance(
        y_proba,
        k=k,
        a=weights,
        keep_scores=keep_scores,
        dtype=dtype,
        return_meta=return_meta,
        return_weights=return_weights,
    )


def predict_power_law_weighted_per_instance(
    y_proba: Matrix,
    k: int,
    priors: DenseMatrix,
    beta: float,
    epsilon: float = 1e-9,
    keep_scores: bool = False,
    dtype: Optional[DType] = None,
    return_meta: bool = False,
    return_weights: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the top **k** labels for each instance (row) in provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**) according to the power law weighting scheme:

    .. math::
        a = (\pi + \epsilon)^{-\beta}

    where :math:`\pi` (**priors**) is the prior probability of each label, :math:`\beta` (beta) is power parameter and :math:`\epsilon` (**epsilon**) is a small value to avoid division by zero.

    It is equivalent to calling ``predict_weighted_per_instance(y_proba, k=k, a=(priors + epsilon) ** -beta, return_meta=return_meta)``.

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label.
        k: The number of labels to predict for each instance.
        priors: The prior probabilities for each label.
        beta: The power parameter.
        epsilon: A small value to avoid division by zero when calculating inverse of priors.
        keep_scores: Whether to keep the scores in the output prediction matrix instead of 1.
        dtype: The data type for the output matrix, if equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return meta data.

    Result
        The binary prediction matrix: with up to **k** labels in each row, the shape and type of the matrix is the same as **y_proba**. If **return_meta** is True, additionally, a dictionary is returned, that contains the time taken to calculate the prediction.
    """
    if priors.shape != y_proba.shape[-1:]:
        raise ValueError("priors must have one entry per label")

    weights = (priors + epsilon) ** -beta
    return predict_weighted_per_instance(
        y_proba,
        k=k,
        a=weights,
        keep_scores=keep_scores,
        dtype=dtype,
        return_meta=return_meta,
        return_weights=return_weights,
    )


def predict_optimizing_instance_precision(
    y_proba: Matrix,
    k: int,
    keep_scores: bool = False,
    dtype: Optional[DType] = None,
    return_meta: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the top **k** labels for each instance (row) in a provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**).
    This is optimal inference strategy for precision at k and nDCG at k.

    Args:
        y_proba: A 2D matrix of conditional probabilities for each label.
        k: The number of labels to predict for each instance.
        priors: The prior probabilities for each label.
        beta: The power parameter.
        epsilon: A small value to avoid division by zero when calculating inverse of priors.
        keep_scores: Whether to keep the scores in the output prediction matrix instead of 1.
        dtype: The data type for the output matrix, if equal to None, the data type of **y_proba** will be used.
        return_meta: Whether to return meta data.

    Result
        The binary prediction matrix: with up to **k** labels in each row, the shape and type of the matrix is the same as **y_proba**. If **return_meta** is True, additionally, a dictionary is returned, that contains the time taken to calculate the prediction.
    """
    if k <= 0:
        raise ValueError("k must be > 0")

    return predict_top_k(
        y_proba, k=k, keep_scores=keep_scores, dtype=dtype, return_meta=return_meta
    )


def predict_optimizing_instance_propensity_scored_precision(
    y_proba: Matrix,
    k: int,
    inverse_propensities: Optional[DenseMatrix] = None,
    propensities: Optional[DenseMatrix] = None,
    keep_scores: bool = False,
    dtype: Optional[DType] = None,
    return_meta: bool = False,
    return_weights: bool = False,
) -> Union[Matrix, Tuple[Matrix, dict]]:
    r"""
    Predicts the top **k** labels for each instance (row) in provided matrix of conditional probabilities estimates of labels :math:`\eta` (**y_proba**) weighted by provided inverse propensity scores (**inverse_propensities**).
    """

    if inverse_propensities is not None:
        if inverse_propensities.shape != y_proba.shape[-1:]:
            raise ValueError("inverse_propensities must have one entry per label")
    elif propensities is not None:
        if propensities.shape != y_proba.shape[-1:]:
            raise ValueError("propensities must have one entry per label")
        inverse_propensities = 1.0 / (propensities + (propensities == 0))
    else:
        raise ValueError("either inverse_propensities or propensities must be provided")

    return predict_weighted_per_instance(
        y_proba,
        k=k,
        a=inverse_propensities,
        keep_scores=keep_scores,
        dtype=dtype,
        return_meta=return_meta,
        return_weights=return_weights,
    )
