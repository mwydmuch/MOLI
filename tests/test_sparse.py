"""Sparse candidate sets and interoperability with dense predictions."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli.numba_csr_functions import numba_set_gains_csr
from moli.utils import random_at_k_like, unpack_csr_matrix
from moli.weighted_prediction import (
    predict_optimizing_macro_balanced_accuracy,
    predict_top_k,
    predict_weighted_per_instance,
)

from . import BACKENDS, as_backend, as_numpy


def test_short_and_empty_rows_never_introduce_candidates():
    # Row 0 has unsorted, repeated indices and row 1 is empty.
    x = csr_matrix(([0.3, 0.6, 0.4, 0.9], [3, 1, 3, 2], [0, 3, 3, 4]), (3, 4))
    y = predict_top_k(x, k=3)
    assert y.has_canonical_format
    np.testing.assert_array_equal(y.toarray(), [[0, 1, 0, 1], [0] * 4, [0, 0, 1, 0]])
    scores = predict_top_k(x, k=1, keep_scores=True)
    np.testing.assert_allclose(
        scores.toarray(), [[0, 0, 0, 0.7], [0] * 4, [0, 0, 0.9, 0]]
    )
    np.testing.assert_array_equal(x.indices, [3, 1, 3, 2])


@pytest.mark.parametrize("backend", BACKENDS)
def test_threshold_vector_and_k_equal_to_width(backend):
    p = np.array([[0.5, 0.25, 0.125], [0.25, 0.75, 0.5]])
    x = as_backend(p, backend)
    a = np.array([0.5, 2.0, 1.0])
    b = np.array([0.25, 0.0, 0.25])
    th = np.array([0.5, 1.0, 0.375])
    scores = predict_weighted_per_instance(
        x, k=0, th=th, a=a, b=b, keep_scores=True, dtype=np.float64
    )
    gains = p * a + b
    assert as_numpy(scores).dtype == np.float64
    np.testing.assert_allclose(as_numpy(scores), np.where(gains >= th, gains, 0))
    np.testing.assert_array_equal(as_numpy(predict_top_k(x, k=3)), np.ones_like(p))
    pred = predict_optimizing_macro_balanced_accuracy(x, 0, th)
    np.testing.assert_array_equal(as_numpy(pred), p > th)


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_initialization_preserves_input_type_and_seed(backend):
    x = as_backend(np.ones((4, 8)), backend)
    y = random_at_k_like(x, x.shape, k=3, seed=3)
    assert type(y) is type(x)
    assert y.dtype == x.dtype
    np.testing.assert_array_equal(as_numpy(y).sum(axis=1), 3)
    repeat = random_at_k_like(x, x.shape, k=3, seed=3)
    np.testing.assert_array_equal(as_numpy(y), as_numpy(repeat))


def test_replace_sparse_row_keeps_other_rows_intact():
    x = csr_matrix([[0.0, 0, 0], [1.0, 1, 0], [0, 1, 0]])
    state = unpack_csr_matrix(x)
    labels = np.arange(3, dtype=np.int32)
    for i, size in [(0, 3), (1, 1), (2, 0), (0, 0), (2, 2)]:
        state = numba_set_gains_csr(*state, np.ones(size), labels[:size], i, 0, 0.5)
    pred = csr_matrix(state, shape=x.shape)
    pred.check_format(full_check=True)
    np.testing.assert_array_equal(pred.toarray(), [[0, 0, 0], [1, 0, 0], [1, 1, 0]])


def test_many_threshold_matches_and_strided_thresholds():
    p = np.linspace(0.1, 1.0, 160).reshape(2, 80)
    th = np.linspace(0.01, 0.5, 160)[::2]
    pred = predict_weighted_per_instance(csr_matrix(p), k=0, th=th, keep_scores=True)
    np.testing.assert_allclose(pred.toarray(), np.where(p >= th, p, 0))


def test_invalid_budget_or_threshold_vector():
    x = csr_matrix([[0.1, 0.2]])
    for k in (-1, 3, 1.5):
        with pytest.raises(ValueError, match="k must"):
            predict_top_k(x, k)
    with pytest.raises(ValueError, match="th must"):
        predict_weighted_per_instance(x, k=0, th=np.array([0.1]))
