"""Threshold tuning against all distinct validation-set decisions."""

from functools import partial

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli import metrics
from moli.batch import find_thresholds, predict_with_thresholds

from . import BACKENDS, as_backend, as_numpy


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("metric", [metrics.macro_f1_score, metrics.micro_f1_score])
def test_thresholds_match_exhaustive_search(backend, metric):
    # The tied 0.75 scores have different labels and must move together.
    p = np.array([[0.875, 0.75], [0.75, 0.625], [0.75, 0.5], [0.25, 0.25]])
    y = np.array([[1, 0], [1, 1], [0, 1], [0, 1]])
    x = as_backend(p, backend)
    thresholds, meta = find_thresholds(
        as_backend(y, backend), x, metric, return_meta=True
    )
    pred = predict_with_thresholds(x, thresholds)
    assert type(pred) is type(x)
    assert pred.dtype == x.dtype
    decisions = [p >= t for t in np.append(np.unique(p), np.inf)]
    if metric is metrics.micro_f1_score:
        assert np.ndim(thresholds) == 0
        expected = max(metric(y, d) for d in decisions)
        assert float(meta["utilities"]) == pytest.approx(expected)
    else:
        assert thresholds.shape == (p.shape[1],)
        best = np.max([metrics.binary_f1_score(y, d) for d in decisions], axis=0)
        np.testing.assert_allclose(as_numpy(meta["utilities"]), best)
        expected = best.mean()
    assert metric(y, as_numpy(pred)) == pytest.approx(expected)


def test_loss_minimization_can_select_none_or_all():
    p = np.array([[1.0, 0.0], [0.8, 0.5]])
    y = np.array([[0, 1], [0, 1]])
    thresholds = find_thresholds(y, p, metrics.hamming_loss)
    np.testing.assert_array_equal(predict_with_thresholds(p, thresholds), y)
    reversed_loss = find_thresholds(y, p, metrics.hamming_loss, maximize=True)
    np.testing.assert_array_equal(predict_with_thresholds(p, reversed_loss), 1 - y)


def test_adjacent_scores_remain_separable():
    # A midpoint rounded down to the lower score would also select the negative.
    p = np.array([[0.5], [np.nextafter(0.5, 1.0)]])
    y = np.array([[0], [1]])
    thresholds = find_thresholds(y, p, metrics.micro_f1_score)
    np.testing.assert_array_equal(predict_with_thresholds(p, thresholds), y)


def test_bound_metric_parameters():
    p = np.array([[0.9], [0.8], [0.7], [0.6], [0.5]])
    y = np.array([[1], [0], [0], [0], [1]])
    f2 = partial(metrics.macro_fbeta_score, beta=2)
    a = find_thresholds(y, p, f2)
    b = find_thresholds(y, p, metrics.macro_fbeta_score, metric_kwargs={"beta": 2})
    for thresholds in (a, b):
        # F2 favors recovering both positives. F1 would only select the first.
        np.testing.assert_array_equal(predict_with_thresholds(p, thresholds), 1)


@pytest.mark.parametrize("metric", [metrics.macro_f1_score, metrics.micro_f1_score])
def test_sparse_missing_positives_count_as_false_negatives(metric):
    # Ignoring the last two positives would favor predicting just the first row.
    # The second label has no candidates at all.
    p = csr_matrix(([1.0, 0.9, 0.8, 0.7, 0.6], (range(5), [0] * 5)), shape=(7, 2))
    y = csr_matrix((np.ones(4), ([0, 4, 5, 6], [0] * 4)), shape=p.shape)
    thresholds = find_thresholds(y, p, metric)
    pred = predict_with_thresholds(p, thresholds)
    np.testing.assert_array_equal(pred.toarray(), p.toarray() > 0)


def test_inclusive_thresholds():
    p = np.array([[0.5, 0.25], [0.25, 0.5]])
    np.testing.assert_array_equal(predict_with_thresholds(p, 0.5), np.eye(2))
    np.testing.assert_array_equal(
        predict_with_thresholds(p, np.array([0.25, 0.5])), [[1, 0], [1, 1]]
    )


@pytest.mark.parametrize("metric", [metrics.macro_f1_score, metrics.micro_f1_score])
def test_sparse_zero_scores_are_candidates_only_when_stored(metric):
    y = csr_matrix([[0.0, 1.0], [0.0, 0.0]])
    empty = csr_matrix(y.shape)
    thresholds = find_thresholds(y, empty, metric)
    assert predict_with_thresholds(empty, thresholds).nnz == 0

    p = csr_matrix(([0.0], ([0], [1])), shape=y.shape)
    thresholds = find_thresholds(y, p, metric)
    np.testing.assert_array_equal(
        predict_with_thresholds(p, thresholds).toarray(), y.toarray()
    )


def test_invalid_validation_data_and_metrics():
    p = np.eye(2)
    with pytest.raises(ValueError, match="same shape"):
        find_thresholds(p, p[:1], metrics.macro_f1_score)
    with pytest.raises(ValueError, match="finite"):
        find_thresholds(p, p * np.nan, metrics.macro_f1_score)
    with pytest.raises(ValueError, match="positive k"):
        find_thresholds(p, p, metrics.precision_at_k)
