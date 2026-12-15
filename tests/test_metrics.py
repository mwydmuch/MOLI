import numpy as np
import pytest

from moli import metrics
from moli.confusion_matrix import calculate_confusion_matrix
from moli.types import Number
from moli.weighted_prediction import predict_top_k

from . import BACKENDS, as_backend, as_numpy


def test_class_weighted_pooled_metrics():
    counts = np.array([[3, 1], [1, 2], [2, 1], [0, 0]], dtype=float)
    weights = np.array([1.0, 3.0])
    # Weighted TP=6, FP=7, FN=5.
    f1 = metrics.class_weighted_pooled_fbeta_score_on_conf_matrix(
        *counts, class_weights=weights, beta=1.0, epsilon=0.0
    )
    jaccard = metrics.class_weighted_pooled_jaccard_score_on_conf_matrix(
        *counts, class_weights=weights, epsilon=0.0
    )
    assert f1 == pytest.approx(0.5)
    assert jaccard == pytest.approx(1 / 3)


@pytest.mark.parametrize("beta", [0.5, 1, 2])
def test_uniform_weights_match_micro_fbeta(generated_test_data, beta):
    y = generated_test_data["y_test"]
    pred = predict_top_k(generated_test_data["y_proba_test"], 3)
    weighted = metrics.class_weighted_pooled_fbeta_score(
        y, pred, class_weights=np.ones(y.shape[1]), beta=beta
    )
    assert weighted == pytest.approx(metrics.micro_fbeta_score(y, pred, beta=beta))


def test_uniform_weights_match_micro_jaccard(generated_test_data):
    y = generated_test_data["y_test"]
    pred = predict_top_k(generated_test_data["y_proba_test"], 3)
    weighted = metrics.class_weighted_pooled_jaccard_score(
        y, pred, class_weights=np.ones(y.shape[1])
    )
    assert weighted == pytest.approx(metrics.micro_jaccard_score(y, pred))


@pytest.mark.parametrize(
    "name",
    [
        "precision",
        "recall",
        "f1_score",
        "fbeta_score",
        "jaccard_score",
        "balanced_accuracy",
        "gmean",
        "hmean",
    ],
)
def test_binary_macro_and_micro_metrics(generated_test_data, name):
    y = generated_test_data["y_test"]
    pred = predict_top_k(generated_test_data["y_proba_test"], 3)
    counts = calculate_confusion_matrix(y, pred)
    binary = getattr(metrics, f"binary_{name}_on_conf_matrix")
    macro = getattr(metrics, f"macro_{name}_on_conf_matrix")
    micro = getattr(metrics, f"micro_{name}_on_conf_matrix")
    per_label = binary(*counts)
    assert isinstance(per_label, np.ndarray)
    assert per_label.shape == (y.shape[1],)
    assert ((0 <= per_label) & (per_label <= 1)).all()
    assert isinstance(macro(*counts), Number)
    assert macro(*counts) == pytest.approx(per_label.mean())
    pooled = binary(*(entry.sum() for entry in counts))
    assert isinstance(micro(*counts), Number)
    assert micro(*counts) == pytest.approx(pooled)


def test_hamming_and_coverage():
    y = np.array([[1, 1, 0], [1, 0, 0]])
    pred = np.array([[0, 1, 0], [1, 1, 0]])
    counts = calculate_confusion_matrix(y, pred)
    np.testing.assert_allclose(
        metrics.binary_accuracy_on_conf_matrix(*counts), (y == pred).mean(axis=0)
    )
    np.testing.assert_allclose(
        metrics.binary_0_1_loss_on_conf_matrix(*counts), (y != pred).mean(axis=0)
    )
    assert metrics.hamming_score_on_conf_matrix(*counts) == pytest.approx(2 / 3)
    assert metrics.hamming_loss_on_conf_matrix(*counts) == pytest.approx(1 / 3)
    assert metrics.coverage_on_conf_matrix(*counts) == pytest.approx(2 / 3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("axis", [0, 1])
def test_confusion_counts_and_rates(backend, axis):
    y = np.array([[1, 1, 0], [1, 0, 0]], dtype=float)
    p = np.array([[0, 1, 0], [1, 1, 0]], dtype=float)
    args = as_backend(y, backend), as_backend(p, backend)
    counts = calculate_confusion_matrix(*args, axis=axis)
    rates = calculate_confusion_matrix(*args, axis=axis, normalize=True)
    skipped = calculate_confusion_matrix(*args, axis=axis, skip_tn=True)
    expected = [y * p, (1 - y) * p, y * (1 - p), (1 - y) * (1 - p)]
    for count, rate, entry in zip(counts, rates, expected):
        np.testing.assert_array_equal(as_numpy(count), entry.sum(axis=axis))
        np.testing.assert_allclose(as_numpy(rate), entry.mean(axis=axis), atol=1e-7)
    np.testing.assert_array_equal(as_numpy(skipped.tn), -1)
    np.testing.assert_allclose(as_numpy(rates.tp), as_numpy(counts.normalize().tp))


@pytest.mark.parametrize("backend", ["float64", "csr"])
def test_label_statistics_and_tail_metrics(backend):
    y = as_backend(np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]]), backend)
    p = as_backend(np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0]]), backend)
    priors = metrics.label_priors(y)
    np.testing.assert_allclose(priors, [1 / 3, 1, 1 / 3])
    np.testing.assert_allclose(metrics.inverse_label_priors(y), [3, 1, 3])
    propensities = metrics.jpv_propensities(y)
    assert propensities.shape == (3,)
    np.testing.assert_allclose(propensities * metrics.jpv_inverse_propensities(y), 1)
    assert metrics.check_if_y_pred_at_k(p, 1)
    assert not metrics.check_if_y_pred_at_k(p * 0.5, 1)
    assert metrics.precision_at_k(y, p, k=1) == pytest.approx(1.0)
    assert metrics.instance_recall(y, p) == pytest.approx(2 / 3)
    # Only the first instance has a correct prediction on either rare label.
    assert metrics.tail_recall(y, p, priors) == pytest.approx(1 / 3)
    score = metrics.instance_tail_recall_at_k(y, p, k=1, w=1 / priors)
    assert score == pytest.approx(1 / 3)
