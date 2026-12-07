"""Analytical algorithm checks and stream/backend contract regressions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix, vstack

from moli.online import OMMA, SOLO
from moli.metrics import linear_fractional


def dense(value):
    return value.toarray() if isinstance(value, csr_matrix) else value


def test_omma_updates_dense_coefficients_from_observed_confusion():
    method = OMMA("macro_f1")
    p = np.array([[0.3, 0.1]])
    assert_array_equal(method.predict(p), [[1, 0]])
    method.update(np.array([[1, 1]]), np.array([[1, 0]]))
    assert_allclose(np.array(tuple(method.confusion_)), [[2, 1], [1, 1], [1, 2], [1, 1]])
    # F1 threshold TP / (2TP + FP + FN): now 1/3 and 1/5.
    assert_array_equal(method.predict(np.array([[0.3, 0.3]])), [[0, 1]])


def test_omma_micro_gradient_uses_inactive_labels():
    method = OMMA("micro_f1")
    method.update(csr_matrix([[0, 1]]), csr_matrix([[0, 1]]))
    # Full-state threshold = (1 + 2) / (4 + 6) = .3; the active-only
    # threshold for label zero would be .25 and make the wrong decision.
    assert_array_equal(method.predict(csr_matrix([[0.28, 0]])).toarray(), [[0, 0]])


@pytest.mark.parametrize("backend", [np.asarray, csr_matrix])
def test_solo_macro_single_update_matches_lf_recursion(backend):
    method = SOLO("macro_f1", learning_rate=0.5, offset=1.0, decay=1.0)
    method.update(backend([[1, 0, 1, 0]]), backend([[1, 1, 0, 0]]))
    # alpha = .5 / (1 + 1) = .25; residuals = (1, -.5, -.5).
    assert_allclose(method.lambda_, [0.75, 0.375, 0.375, 0.5])
    assert_array_equal(method.label_steps_, [1, 1, 1, 0])
    assert method.n_samples_seen_ == 1


@pytest.mark.parametrize("backend", [np.asarray, csr_matrix])
def test_solo_micro_single_update_matches_lf_recursion(backend):
    method = SOLO("micro_f1", learning_rate=0.5)
    method.update(backend([[1, 0]]), backend([[1, 0]]))
    assert method.lambda_ == pytest.approx(0.75)


@pytest.mark.parametrize("backend", [np.asarray, csr_matrix])
def test_macro_event_clock_does_not_tick_on_absent_labels(backend):
    method = SOLO("macro_f1")
    method.update(backend([[0, 0], [1, 0]]), backend([[0, 0], [1, 0]]))
    assert_allclose(method.lambda_, [0.75, 0.5])
    assert_array_equal(method.label_steps_, [1, 0])


@pytest.mark.parametrize("k,clock,expected", [(None, "auto", 0.75), (1, "auto", 2 / 3), (None, "global", 2 / 3), (1, "label", 0.75)])
def test_solo_auto_clock_preserves_global_macro_topk_schedule(k, clock, expected):
    method = SOLO("macro_f1", k=k, clock=clock)
    method.update(np.array([[0, 0], [1, 0]]), np.array([[0, 0], [1, 0]]))
    assert method.lambda_[0] == pytest.approx(expected)


@pytest.mark.parametrize("algorithm", [OMMA, SOLO])
def test_partial_fit_does_not_retain_stream_predictions(algorithm):
    probabilities = np.array([[0.9, 0.2], [0.4, 0.8]])
    labels = np.array([[1, 0], [0, 1]])
    expected = algorithm()
    expected.predict_update(probabilities, labels)
    method = algorithm()
    # partial_fit must not implement its loop through output-collecting methods.
    method.predict_update = lambda *_: pytest.fail("partial_fit retained predictions")
    method._stack = lambda *_: pytest.fail("partial_fit stacked predictions")
    assert method.partial_fit(probabilities, labels) is method
    assert_allclose(np.array(tuple(method.confusion_)), np.array(tuple(expected.confusion_)))
    if algorithm is SOLO:
        assert_allclose(method.lambda_, expected.lambda_)


@pytest.mark.parametrize("metric", ["micro_f1", "macro_f1", "micro_jaccard", "macro_jaccard", "macro_accuracy"])
@pytest.mark.parametrize("algorithm", [OMMA, SOLO])
@pytest.mark.parametrize("k", [None, 1, 3])
def test_dense_csr_and_chunked_streams_agree(metric, algorithm, k):
    probabilities = np.array([[0.8, 0.3, 0.2], [0.4, 0.9, 0.1], [0.2, 0.4, 0.7], [0.9, 0.6, 0.3]])
    truth = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1], [1, 1, 0]])
    full = algorithm(metric, k=k)
    expected = full.predict_update(probabilities, truth)
    for proba, labels in [(probabilities, truth), (csr_matrix(probabilities), csr_matrix(truth))]:
        chunked = algorithm(metric, k=k)
        pieces = [chunked.predict_update(proba[:2], labels[:2]), chunked.predict_update(proba[2:], labels[2:])]
        actual = vstack(pieces).toarray() if isinstance(proba, csr_matrix) else np.concatenate(pieces)
        assert_array_equal(actual, expected)
        assert_allclose(np.array(tuple(chunked.confusion_)), np.array(tuple(full.confusion_)))
        if algorithm is SOLO:
            assert_allclose(chunked.lambda_, full.lambda_)
            assert_array_equal(chunked.label_steps_, full.label_steps_)


@pytest.mark.parametrize("algorithm", [OMMA, SOLO])
def test_predict_does_not_train_and_reset_reproduces_initial_stream(algorithm):
    proba = np.array([[0.2, 0.8], [0.8, 0.4]])
    truth = np.array([[0, 1], [1, 0]])
    method = algorithm()
    initial = method.predict_update(proba, truth)
    counts = np.array(tuple(method.confusion_))
    samples = method.n_samples_seen_
    ratio = method.lambda_.copy() if algorithm is SOLO else None
    prediction = method.predict(proba)
    assert_array_equal(method.predict(proba), prediction)
    assert_array_equal(np.array(tuple(method.confusion_)), counts)
    assert method.n_samples_seen_ == samples
    if algorithm is SOLO:
        assert_array_equal(method.lambda_, ratio)
    assert method.reset() is method
    assert not hasattr(method, "n_labels_")
    assert_array_equal(method.predict_update(proba, truth), initial)


def test_fractional_feedback_uses_probabilities_not_labels():
    method = SOLO("micro_f1", feedback="probabilities")
    method.update(np.array([[0]]), np.array([[1]]), proba=np.array([[0.8]]))
    # N=1.6, D=1.8, residual=.7, alpha=.25.
    assert method.lambda_ == pytest.approx(0.675)
    assert_allclose(np.array(tuple(method.confusion_)), [[1.8], [1.2], [1], [1]])
    with pytest.raises(ValueError, match="proba is required"):
        method.update(np.array([[1]]), np.array([[1]]))


@pytest.mark.parametrize("average", ["macro", "micro"])
@pytest.mark.parametrize("backend", [np.asarray, csr_matrix])
def test_solo_tn_coefficients_and_offsets_have_full_label_updates(average, backend):
    metric = linear_fractional((0, 0, 0, 1), (1, 1, 1, 1), average=average, numerator_offset=0.1, denominator_offset=0.2)
    method = SOLO(metric)
    method.update(backend([[0, 1]]), backend([[0, 0]]))
    if average == "macro":
        # Residuals: 1.1 - .5*1.2 = .5; .1 - .5*1.2 = -.5.
        assert_allclose(method.lambda_, [0.625, 0.375])
        assert_array_equal(method.label_steps_, [1, 1])
    else:
        assert method.lambda_ == pytest.approx(0.5)


def test_custom_weighted_ratio_is_supported():
    weights = np.array([1.0, 2.0])
    metric = linear_fractional((2 * weights, 0, 0, 0), (2 * weights, weights, weights, 0))
    method = SOLO(metric)
    method.update(np.array([[0, 1]]), np.array([[0, 1]]))
    assert method.lambda_ == 1.0


@pytest.mark.parametrize("algorithm", [OMMA, SOLO])
def test_sparse_candidates_and_ties_are_explicit(algorithm):
    method = algorithm(k=2)
    with pytest.raises(ValueError, match="candidate"):
        method.predict(csr_matrix([[0.9, 0, 0]]))
    assert not hasattr(method, "n_labels_")
    # Explicit zeros are candidates; equal gains select lower label indices.
    proba = csr_matrix(([0.0, 0.0, 0.0], [0, 1, 2], [0, 3]), shape=(1, 3))
    assert_array_equal(method.predict(proba).toarray(), [[1, 1, 0]])


def test_solo_rejects_nonfractional_metrics():
    with pytest.raises(ValueError, match="linear-fractional"):
        SOLO("macro_gmean")


@pytest.mark.parametrize("algorithm", [OMMA, SOLO])
def test_invalid_feedback_does_not_change_state(algorithm):
    method = algorithm()
    with pytest.raises(ValueError):
        method.predict_update(np.array([[0.5, 0.5]]), np.array([[0.5, 0]]))
    assert method.n_samples_seen_ == 0
    assert not hasattr(method, "n_labels_")
    with pytest.raises(ValueError):
        method.update(np.array([[1, 0]]), np.array([[0.5, 0]]))
    with pytest.raises(ValueError, match="Expected 2 labels"):
        method.partial_fit(np.array([[0.8, 0.2]]), np.array([[1, 0]])).predict(np.ones((1, 3)))


@pytest.mark.parametrize("kwargs", [{"learning_rate": 0}, {"decay": -1}, {"offset": -1}, {"bounds": (1, 0)}, {"lambda0": 2}, {"clip": 0}, {"regularization": -1}, {"k": 0}, {"clock": "invalid"}, {"metric": "micro_f1", "clock": "label"}])
def test_invalid_solo_parameters(kwargs):
    with pytest.raises(ValueError):
        SOLO(**kwargs)
