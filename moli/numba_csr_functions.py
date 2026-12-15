import os
import random
from typing import Optional, Tuple

import numpy as np
from numba import njit, prange

from .types import CSRMatrixAsTuple, DefaultDataDType, DefaultIndDType


def str_bool_true(value: str) -> bool:
    """
    Checks if string represents a boolean true value.
    """
    return value.lower() in ("true", "1")


NUMBA_CACHE = str_bool_true(
    os.environ.get("MOLI_NUMBA_CACHE", os.environ.get("XCOLUMNS_NUMBA_CACHE", "0"))
)
NUMBA_PARALLEL = str_bool_true(
    os.environ.get(
        "MOLI_NUMBA_PARALLEL", os.environ.get("XCOLUMNS_NUMBA_PARALLEL", "0")
    )
)
NUMBA_THREADS = os.environ.get("NUMBA_NUM_THREADS", 1)


@njit(cache=NUMBA_CACHE)
def numba_first_k(
    n: int, k: int, dtype: np.dtype = DefaultDataDType
) -> CSRMatrixAsTuple:
    """
    Selects the first k labels indexes ([0, 1, ..., k]) for each instance.
    """
    y_pred_data = np.ones(n * k, dtype=dtype)
    y_pred_indices = np.zeros(n * k, dtype=DefaultIndDType)
    y_pred_indptr = np.zeros(n + 1, dtype=DefaultIndDType)
    first_k = np.arange(k, dtype=DefaultIndDType)
    for i in range(n):
        y_pred_indices[i * k : (i + 1) * k] = first_k
        y_pred_indptr[i + 1] = y_pred_indptr[i] + k
    return y_pred_data, y_pred_indices, y_pred_indptr


@njit(cache=NUMBA_CACHE)
def numba_random_at_k_from(
    y_proba_indices: np.ndarray,
    y_proba_indptr: np.ndarray,
    n: int,
    m: int,
    k: int,
    seed: Optional[int] = None,
) -> CSRMatrixAsTuple:
    """
    Selects k random labels for each instance.
    """
    if k < 0 or k > m:
        raise ValueError("k must be between 0 and the number of labels")
    if seed is not None:
        random.seed(seed)

    y_pred_data = np.ones(n * k, dtype=DefaultDataDType)
    y_pred_indices = np.zeros(n * k, dtype=y_proba_indices.dtype)
    y_pred_indptr = np.zeros(n + 1, dtype=y_proba_indptr.dtype)
    labels_range = np.arange(m, dtype=y_proba_indices.dtype)
    for i in range(n):
        row_indices = y_proba_indices[y_proba_indptr[i] : y_proba_indptr[i + 1]]
        if row_indices.size >= k:
            y_pred_indices[i * k : (i + 1) * k] = numba_fast_random_choice(
                row_indices, k
            )
        else:
            y_pred_indices[i * k : (i + 1) * k] = numba_fast_random_choice(
                labels_range, k
            )
        y_pred_indptr[i + 1] = y_pred_indptr[i] + k

    return y_pred_data, y_pred_indices, y_pred_indptr


@njit(cache=NUMBA_CACHE)
def numba_fast_random_choice(array, k=-1) -> np.ndarray:
    """
    Selects k random elements from array.
    """
    n = array.size
    if k < 0:
        k = array.size
    if k > n:
        raise ValueError("Cannot sample more labels than available")
    index = np.arange(n, dtype=DefaultIndDType)
    for i in range(k):
        j = random.randint(i, n - 1)
        index[i], index[j] = index[j], index[i]
    return array[index[:k]]


@njit(cache=NUMBA_CACHE)
def numba_random_at_k(
    n: int,
    m: int,
    k: int,
    seed: Optional[int] = None,
    dtype: np.dtype = DefaultDataDType,
) -> CSRMatrixAsTuple:
    """
    Selects k random labels for each instance.
    """
    if k < 0 or k > m:
        raise ValueError("k must be between 0 and the number of labels")
    if seed is not None:
        random.seed(seed)

    y_pred_data = np.ones(n * k, dtype=dtype)
    y_pred_indices = np.zeros(n * k, dtype=DefaultIndDType)
    y_pred_indptr = np.zeros(n + 1, dtype=DefaultIndDType)
    labels_range = np.arange(m, dtype=DefaultIndDType)
    for i in range(n):
        y_pred_indices[i * k : (i + 1) * k] = numba_fast_random_choice(labels_range, k)
        y_pred_indptr[i + 1] = y_pred_indptr[i] + k

    return y_pred_data, y_pred_indices, y_pred_indptr


@njit(cache=NUMBA_CACHE)
def numba_csr_vec_mul_vec(
    a_data: np.ndarray, a_indices: np.ndarray, b_data: np.ndarray, b_indices: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Performs a fast multiplication of sparse vectors a and b.
    Gives the same result as a.multiply(b) where a and b are sparse vectors.
    Requires a and b to have sorted y_proba_indices (in ascending order).
    """
    i = j = k = 0
    new_data_size = min(a_data.size, b_data.size)
    # Infer the product dtype without materializing either sparse input.
    new_data = np.zeros(new_data_size, dtype=(a_data[:0] * b_data[:0]).dtype)
    new_indices = np.zeros(new_data_size, dtype=a_indices.dtype)
    while i < a_indices.size and j < b_indices.size:
        if a_indices[i] < b_indices[j]:
            i += 1
        elif a_indices[i] == b_indices[j]:
            new_data[k] = a_data[i] * b_data[j]
            new_indices[k] = a_indices[i]
            k += 1
            i += 1
            j += 1
        else:
            j += 1
    return new_data[:k], new_indices[:k]


# Row updates to a shared result can overlap when reducing over axis 0.
@njit(cache=NUMBA_CACHE)
def numba_calculate_sum_csr_mat_mul_mat(
    a_data: np.ndarray,
    a_indices: np.ndarray,
    a_indptr: np.ndarray,
    b_data: np.ndarray,
    b_indices: np.ndarray,
    b_indptr: np.ndarray,
    n: int,
    m: int,
    dtype: np.dtype,
    axis: int = 0,
) -> np.ndarray:
    """
    Performs a fast multiplication of sparse matrices a and b.
    Gives the same result as a.multiply(b).sum(axis=axis) where a and b are sparse vectors.
    Requires a and b to have sorted y_proba_indices (in ascending order).
    """
    if axis == 0:
        result = np.zeros(m, dtype=dtype)
    elif axis == 1:
        result = np.zeros(n, dtype=dtype)
    else:
        raise ValueError("axis must be 0 or 1")

    for i in range(n):
        a_start, a_end = a_indptr[i], a_indptr[i + 1]
        b_start, b_end = b_indptr[i], b_indptr[i + 1]

        y_proba_data, y_proba_indices = numba_csr_vec_mul_vec(
            a_data[a_start:a_end],
            a_indices[a_start:a_end],
            b_data[b_start:b_end],
            b_indices[b_start:b_end],
        )

        if axis == 0:
            result[y_proba_indices] += y_proba_data
        else:
            result[i] = np.sum(y_proba_data)

    return result


@njit(cache=NUMBA_CACHE)
def numba_csr_vec_mul_ones_minus_vec(
    a_data: np.ndarray, a_indices: np.ndarray, b_data: np.ndarray, b_indices: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Performs a fast multiplication of a sparse vector a
    with a dense vector of ones minus other sparse vector b.
    Gives the same result as a.multiply(ones - b) where a and b are sparse vectors but makes it more efficient.
    Requires a and b to have sorted y_proba_indices (in ascending order).
    """
    i = j = k = 0
    new_data_size = a_data.size
    new_data = np.zeros(new_data_size, dtype=(a_data[:0] * b_data[:0]).dtype)
    new_indices = np.zeros(new_data_size, dtype=a_indices.dtype)
    while i < a_indices.size:
        if j >= b_indices.size or a_indices[i] < b_indices[j]:
            new_data[k] = a_data[i]
            new_indices[k] = a_indices[i]
            k += 1
            i += 1
        elif a_indices[i] == b_indices[j]:
            new_data[k] = a_data[i] * (1.0 - b_data[j])
            new_indices[k] = a_indices[i]
            k += 1
            i += 1
            j += 1
        else:
            j += 1
    return new_data[:k], new_indices[:k]


@njit(cache=NUMBA_CACHE)
def numba_calculate_sum_csr_mat_mul_ones_minus_mat(
    a_data: np.ndarray,
    a_indices: np.ndarray,
    a_indptr: np.ndarray,
    b_data: np.ndarray,
    b_indices: np.ndarray,
    b_indptr: np.ndarray,
    n: int,
    m: int,
    dtype: np.dtype,
    axis: int = 0,
) -> np.ndarray:
    """
    Performs a fast multiplication of a sparse matrix a
    with a dense matrix of ones minus other sparse matrix b and then sums the rows (axis=0) or columns (axis=1).
    Gives the same result as a.multiply(ones - b).sum(axis=axis) where a and b are sparse matrices but makes it more efficient.
    Requires a and b to have sorted y_proba_indices (in ascending order).
    """
    if axis == 0:
        result = np.zeros(m, dtype=dtype)
    elif axis == 1:
        result = np.zeros(n, dtype=dtype)
    else:
        raise ValueError("axis must be 0 or 1")

    for i in range(n):
        a_start, a_end = a_indptr[i], a_indptr[i + 1]
        b_start, b_end = b_indptr[i], b_indptr[i + 1]

        data, indices = numba_csr_vec_mul_ones_minus_vec(
            a_data[a_start:a_end],
            a_indices[a_start:a_end],
            b_data[b_start:b_end],
            b_indices[b_start:b_end],
        )

        if axis == 0:
            result[indices] += data
        else:
            result[i] = np.sum(data)

    return result


@njit(cache=NUMBA_CACHE)
def numba_calculate_prod_ones_minus_csr_mat_mul_mat(
    a_data: np.ndarray,
    a_indices: np.ndarray,
    a_indptr: np.ndarray,
    b_data: np.ndarray,
    b_indices: np.ndarray,
    b_indptr: np.ndarray,
    n: int,
    m: int,
    dtype: np.dtype,
    axis: int = 0,
    use_log: bool = False,
) -> np.ndarray:
    """
    Performs a fast substraction from dense matrix ones a sparse matrix a mutiply with other sparse matrix b
    and then multiply the rows (axis=0) or columns (axis=1).
    Gives the same result as (ones - a.multiply(b)).prod(axis=axis) where a and b are sparse matrices but makes it more efficient.
    Requires a and b to have sorted y_proba_indices (in ascending order).
    """
    size = 0
    if axis == 0:
        size = m
    elif axis == 1:
        size = n
    else:
        raise ValueError("axis must be 0 or 1")

    if use_log:
        result = np.zeros(size, dtype=dtype)
    else:
        result = np.ones(size, dtype=dtype)

    for i in range(n):
        a_start, a_end = a_indptr[i], a_indptr[i + 1]
        b_start, b_end = b_indptr[i], b_indptr[i + 1]

        data, indices = numba_csr_vec_mul_vec(
            a_data[a_start:a_end],
            a_indices[a_start:a_end],
            b_data[b_start:b_end],
            b_indices[b_start:b_end],
        )

        if use_log:
            data = np.log(1.0 - data)
            if axis == 0:
                result[indices] += data
            else:
                result[i] = np.sum(data)
        else:
            data = 1.0 - data
            if axis == 0:
                result[indices] *= data
            else:
                result[i] = np.prod(data)

    if use_log:
        result = np.exp(result)

    return result


@njit(cache=NUMBA_CACHE)
def numba_calculate_prod_csr_mat_mul_ones_minus_mat(
    a_data: np.ndarray,
    a_indices: np.ndarray,
    a_indptr: np.ndarray,
    b_data: np.ndarray,
    b_indices: np.ndarray,
    b_indptr: np.ndarray,
    n: int,
    m: int,
    dtype: np.dtype,
    axis: int = 0,
    use_log: bool = False,
) -> np.ndarray:
    """
    Performs a fast multiplication of a sparse matrix a
    with a dense matrix of ones minus other sparse matrix b and then multiply the rows (axis=0) or columns (axis=1).
    Gives the same result as a.multiply(ones - b).prod(axis=axis) where a and b are sparse matrices but makes it more efficient.
    Requires a and b to have sorted y_proba_indices (in ascending order).
    """
    size = 0
    if axis == 0:
        size = m
    elif axis == 1:
        size = n
    else:
        raise ValueError("axis must be 0 or 1")

    if use_log:
        result = np.zeros(size, dtype=dtype)
    else:
        result = np.ones(size, dtype=dtype)

    for i in range(n):
        a_start, a_end = a_indptr[i], a_indptr[i + 1]
        b_start, b_end = b_indptr[i], b_indptr[i + 1]

        data, indices = numba_csr_vec_mul_ones_minus_vec(
            a_data[a_start:a_end],
            a_indices[a_start:a_end],
            b_data[b_start:b_end],
            b_indices[b_start:b_end],
        )
        if use_log:
            data = np.log(data)
            if axis == 0:
                result[indices] += data
            else:
                result[i] = np.sum(data)
        else:
            if axis == 0:
                result[indices] *= data
            else:
                result[i] = np.prod(data)

    if use_log:
        result = np.exp(result)

    return result


@njit(cache=NUMBA_CACHE)
def numba_sub_from_unnormalized_confusion_matrix_csr(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
    true_data: np.ndarray,
    true_indices: np.ndarray,
    pred_data: np.ndarray,
    pred_indices: np.ndarray,
    skip_tn=False,
) -> None:
    """
    Updates the confusion matrix by substracting the values based on the true and predicted labels.
    """
    tp_data, tp_indices = numba_csr_vec_mul_vec(
        pred_data, pred_indices, true_data, true_indices
    )
    tp[tp_indices] -= tp_data
    ft_data, ft_indices = numba_csr_vec_mul_ones_minus_vec(
        pred_data, pred_indices, true_data, true_indices
    )
    fp[ft_indices] -= ft_data
    fn_data, fn_indices = numba_csr_vec_mul_ones_minus_vec(
        true_data, true_indices, pred_data, pred_indices
    )
    fn[fn_indices] -= fn_data

    if not skip_tn:
        tn -= 1
        tn[tp_indices] += tp_data
        tn[ft_indices] += ft_data
        tn[fn_indices] += fn_data


@njit(cache=NUMBA_CACHE)
def numba_add_to_unnormalized_confusion_matrix_csr(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
    true_data: np.ndarray,
    true_indices: np.ndarray,
    pred_data: np.ndarray,
    pred_indices: np.ndarray,
    skip_tn=False,
) -> None:
    """
    Updates the confusion matrix by adding the values based on the true and predicted labels.
    """
    tp_data, tp_indices = numba_csr_vec_mul_vec(
        pred_data, pred_indices, true_data, true_indices
    )
    tp[tp_indices] += tp_data
    ft_data, ft_indices = numba_csr_vec_mul_ones_minus_vec(
        pred_data, pred_indices, true_data, true_indices
    )
    fp[ft_indices] += ft_data
    fn_data, fn_indices = numba_csr_vec_mul_ones_minus_vec(
        true_data, true_indices, pred_data, pred_indices
    )
    fn[fn_indices] += fn_data

    if not skip_tn:
        tn += 1
        tn[tp_indices] -= tp_data
        tn[ft_indices] -= ft_data
        tn[fn_indices] -= fn_data


@njit(cache=NUMBA_CACHE)
def numba_argtopk_csr(y_proba_data, y_proba_indices, k, sort=True) -> np.ndarray:
    """
    Returns the y_proba_indices of the top k elements.
    """
    if y_proba_data.size > k:
        topk_arg = y_proba_indices[np.argpartition(-y_proba_data, k)[:k]]
        if sort:
            topk_arg.sort()
        return topk_arg
    else:
        return y_proba_indices


@njit(cache=NUMBA_CACHE)
def numba_topk_csr(y_proba_data, y_proba_indices, k, sort=True) -> np.ndarray:
    """
    Returns the y_proba_indices of the top k elements.
    """
    if y_proba_data.size > k:
        data_topk_arg = np.argpartition(-y_proba_data, k)[:k]
        topk_val = y_proba_data[data_topk_arg]
        topk_arg = y_proba_indices[data_topk_arg]
        if sort:
            sorted_order = topk_arg.argsort()
            topk_arg = topk_arg[sorted_order]
            topk_val = topk_val[sorted_order]
        return topk_arg, topk_val
    else:
        return y_proba_indices, y_proba_data


@njit(cache=NUMBA_CACHE)
def numba_resize(arr, new_size, fill=0) -> np.ndarray:
    """
    Resizes the array to new_size and fills the rest with fill.
    """
    new_arr = np.zeros(new_size, dtype=arr.dtype)
    copied = min(arr.size, new_size)
    new_arr[:copied] = arr[:copied]
    if fill != 0:
        new_arr[arr.size :] = fill
    return new_arr


@njit(cache=NUMBA_CACHE)
def numba_set_gains_csr(
    y_pred_data: np.ndarray,
    y_pred_indices: np.ndarray,
    y_pred_indptr: np.ndarray,
    gains_data: np.ndarray,
    gains_indices: np.ndarray,
    i: int,
    k: int,
    th: float,
    is_insert: bool = True,
) -> CSRMatrixAsTuple:
    """
    Sets top k gains or gains > th for the i-th instance in the y_pred csr matrix.
    """
    if k > 0:
        new_y_pred_i_indices = numba_argtopk_csr(gains_data, gains_indices, k)
    else:
        new_y_pred_i_indices = gains_indices[gains_data >= th]

    start, end = y_pred_indptr[i], y_pred_indptr[i + 1]
    new_end = start + new_y_pred_i_indices.size
    delta = new_end - end
    last = y_pred_indptr[-1] + delta if is_insert else new_end

    if last > y_pred_indices.size:
        capacity = max(y_pred_indices.size * 2, last)
        y_pred_indices = numba_resize(y_pred_indices, capacity, 0)
        y_pred_data = numba_resize(y_pred_data, capacity, 1.0)

    if is_insert and delta != 0:
        # Keep subsequent rows intact when replacing a row of a different size.
        y_pred_indices[new_end:last] = y_pred_indices[end : y_pred_indptr[-1]]
        y_pred_data[new_end:last] = y_pred_data[end : y_pred_indptr[-1]]
        y_pred_indptr[i + 2 :] += delta

    y_pred_indices[start:new_end] = new_y_pred_i_indices
    y_pred_data[start:new_end] = 1
    y_pred_indptr[i + 1] = new_end
    return y_pred_data, y_pred_indices, y_pred_indptr


@njit(cache=NUMBA_CACHE)
def _weighted_gains_csr(data, indices, a, b):
    if a is None and b is None:
        return data
    gains = data.copy()
    if a is not None:
        gains *= a[indices]
    if b is not None:
        gains += b[indices]
    return gains


@njit(cache=NUMBA_CACHE)
def numba_predict_weighted_per_instance_csr_step(
    y_pred_data: np.ndarray,
    y_pred_indices: np.ndarray,
    y_pred_indptr: np.ndarray,
    y_proba_data: np.ndarray,
    y_proba_indices: np.ndarray,
    y_proba_indptr: np.ndarray,
    i: int,
    k: int,
    th: float,
    a: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    is_insert=True,
) -> CSRMatrixAsTuple:
    gains_data = y_proba_data[y_proba_indptr[i] : y_proba_indptr[i + 1]]
    gains_indices = y_proba_indices[y_proba_indptr[i] : y_proba_indptr[i + 1]]

    gains_data = _weighted_gains_csr(gains_data, gains_indices, a, b)
    thresholds = np.asarray(th).ravel()
    if k == 0 and thresholds.size > 1:
        thresholds = thresholds[gains_indices]

    return numba_set_gains_csr(
        y_pred_data,
        y_pred_indices,
        y_pred_indptr,
        gains_data,
        gains_indices,
        i,
        k,
        thresholds,
        is_insert=is_insert,
    )


@njit(cache=NUMBA_CACHE, parallel=NUMBA_PARALLEL)
def numba_predict_weighted_per_instance_csr(
    y_proba_data: np.ndarray,
    y_proba_indices: np.ndarray,
    y_proba_indptr: np.ndarray,
    k: int = 0,
    th: float = 0,
    a: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    keep_scores: bool = False,
) -> CSRMatrixAsTuple:
    n = y_proba_indptr.size - 1
    y_pred_indptr = np.zeros(n + 1, dtype=y_proba_indptr.dtype)
    if k > 0:
        # Only stored labels are candidates. A short row must not be padded
        # with duplicates of label zero.
        for i in range(n):
            size = y_proba_indptr[i + 1] - y_proba_indptr[i]
            y_pred_indptr[i + 1] = y_pred_indptr[i] + min(k, size)
        y_pred_data = np.ones(y_pred_indptr[-1], dtype=y_proba_data.dtype)
        y_pred_indices = np.empty(y_pred_indptr[-1], dtype=y_proba_indices.dtype)

        for i in prange(n):
            start, end = y_proba_indptr[i], y_proba_indptr[i + 1]
            indices = y_proba_indices[start:end]
            gains = _weighted_gains_csr(y_proba_data[start:end], indices, a, b)
            lo, hi = y_pred_indptr[i], y_pred_indptr[i + 1]
            if keep_scores:
                selected, scores = numba_topk_csr(gains, indices, k)
                y_pred_indices[lo:hi] = selected
                y_pred_data[lo:hi] = scores
            else:
                y_pred_indices[lo:hi] = numba_argtopk_csr(gains, indices, k)
    else:
        thresholds = np.asarray(th).ravel()
        capacity = min(n * 10, y_proba_data.size)
        y_pred_data = np.empty(capacity, dtype=y_proba_data.dtype)
        y_pred_indices = np.empty(capacity, dtype=y_proba_indices.dtype)
        count = 0
        for i in range(n):
            for j in range(y_proba_indptr[i], y_proba_indptr[i + 1]):
                label = y_proba_indices[j]
                gain = y_proba_data[j]
                if a is not None:
                    gain = gain * a[label]
                if b is not None:
                    gain = gain + b[label]
                if gain >= thresholds[0 if thresholds.size == 1 else label]:
                    if count == capacity:
                        capacity = min(2 * capacity, y_proba_data.size)
                        y_pred_indices = numba_resize(y_pred_indices, capacity)
                        y_pred_data = numba_resize(y_pred_data, capacity)
                    y_pred_indices[count] = label
                    y_pred_data[count] = gain if keep_scores else 1.0
                    count += 1
            y_pred_indptr[i + 1] = count
        y_pred_indices = y_pred_indices[:count]
        y_pred_data = y_pred_data[:count]

    return y_pred_data, y_pred_indices, y_pred_indptr


@njit(cache=NUMBA_CACHE)
def numba_predict_macro_balanced_accuracy_csr(
    y_proba_data: np.ndarray,
    y_proba_indices: np.ndarray,
    y_proba_indptr: np.ndarray,
    n: int,
    m: int,
    k: int,
    marginals: np.ndarray,
) -> CSRMatrixAsTuple:
    """
    Predicts k labels for each instance according to the optimal strategy for macro-balanced accuracy.
    """
    b = -1.0 / (1.0 - marginals)
    a = 1.0 / marginals - b
    return numba_predict_weighted_per_instance_csr(
        y_proba_data, y_proba_indices, y_proba_indptr, k, 0.0, a, b
    )
