import numpy as np
import pytest

from moli.metrics import jpv_inverse_propensities, jpv_propensities, label_priors
from moli.weighted_prediction import (
    predict_log_weighted_per_instance,
    predict_optimizing_instance_precision,
    predict_optimizing_instance_propensity_scored_precision,
    predict_optimizing_macro_balanced_accuracy,
    predict_optimizing_macro_recall,
    predict_power_law_weighted_per_instance,
    predict_top_k,
    predict_weighted_per_instance,
)

from . import BACKENDS, as_backend, as_numpy


def _top_k(gains, k):
    selected = np.argsort(-gains, axis=1)[:, :k]
    expected = np.zeros_like(gains)
    np.put_along_axis(expected, selected, 1, axis=1)
    return expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_weighted_prediction(generated_test_data, backend):
    proba = generated_test_data["y_proba_test"]
    a, b = np.random.default_rng(2024).uniform(size=(2, proba.shape[1]))
    x = as_backend(proba, backend)
    pred, meta = predict_weighted_per_instance(
        x,
        k=3,
        a=as_backend(a, backend),
        b=as_backend(b, backend),
        return_meta=True,
        return_weights=True,
    )
    assert type(pred) is type(x)
    assert pred.dtype == x.dtype
    assert meta["time"] >= 0
    np.testing.assert_allclose(as_numpy(meta["a"]), a)
    np.testing.assert_allclose(as_numpy(meta["b"]), b)
    np.testing.assert_array_equal(as_numpy(pred), _top_k(proba * a + b, 3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_macro_balanced_accuracy(generated_test_data, backend):
    proba = generated_test_data["y_proba_test"]
    priors = generated_test_data["y_val"].mean(axis=0)
    x = as_backend(proba, backend)
    pred, meta = predict_optimizing_macro_balanced_accuracy(
        x, 3, as_backend(priors, backend), return_meta=True
    )
    assert type(pred) is type(x)
    assert pred.dtype == x.dtype
    assert meta["time"] >= 0
    p = priors + 1e-6
    gains = proba / p - (1 - proba) / (1 - p)
    np.testing.assert_array_equal(as_numpy(pred), _top_k(gains, 3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_threshold_and_scores(backend):
    proba = np.array([[0.7, 0, 0.2, 0.5], [0, 0.9, 0.1, 0.4]])
    x = as_backend(proba, backend)
    selected = predict_weighted_per_instance(x, k=0, th=0.5)
    np.testing.assert_array_equal(as_numpy(selected), proba >= 0.5)
    scores = predict_top_k(x, k=2, keep_scores=True)
    np.testing.assert_allclose(as_numpy(scores), proba * _top_k(proba, 2))


def test_wrapper_methods(generated_test_data):
    proba = generated_test_data["y_proba_test"]
    y = generated_test_data["y_val"]
    priors = label_priors(y)
    weights = jpv_inverse_propensities(y)
    np.testing.assert_array_equal(
        predict_optimizing_instance_precision(proba, k=3), _top_k(proba, 3)
    )
    np.testing.assert_array_equal(
        predict_log_weighted_per_instance(proba, k=3, priors=priors),
        _top_k(proba * -np.log(priors + 1e-9), 3),
    )
    np.testing.assert_array_equal(
        predict_power_law_weighted_per_instance(proba, k=3, priors=priors, beta=0.5),
        _top_k(proba / np.sqrt(priors + 1e-9), 3),
    )
    np.testing.assert_array_equal(
        predict_optimizing_macro_recall(proba, k=3, priors=priors),
        _top_k(proba / (priors + 1e-6), 3),
    )
    for kwargs in (
        {"propensities": jpv_propensities(y)},
        {"inverse_propensities": weights},
    ):
        pred = predict_optimizing_instance_propensity_scored_precision(
            proba, 3, **kwargs
        )
        np.testing.assert_array_equal(pred, _top_k(proba * weights, 3))
