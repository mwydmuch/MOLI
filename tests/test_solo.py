import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli import metrics
from moli.online import SOLO


@pytest.mark.parametrize(
    "metric, kwargs, threshold",
    [
        (metrics.macro_f1_score, {}, 0.25),
        (metrics.micro_fbeta_score, {"beta": 2}, 0.1),
        (metrics.micro_jaccard_score_on_conf_matrix, {}, 1 / 3),
        (metrics.macro_precision, {}, 0.5),
        (metrics.micro_recall, {}, 0.0),
    ],
)
def test_initial_surrogate(metric, kwargs, threshold):
    model = SOLO(metric, metric_kwargs=kwargs)
    probabilities = np.array([[0.05, 0.23, 0.3, 0.4, 0.9]])
    np.testing.assert_array_equal(
        model.predict(probabilities), probabilities >= threshold
    )
    np.testing.assert_allclose(model.thresholds, threshold)


@pytest.mark.parametrize("as_matrix", [np.array, csr_matrix])
def test_macro_counts_active_labels(as_matrix):
    model = SOLO(alpha0=0.2, alpha_exp=1)
    model.predict_update(as_matrix([[0.8, 0.1]]), as_matrix([[1, 0]]))
    np.testing.assert_allclose(model.lambda_, [0.6, 0.5])
    model.predict_update(as_matrix([[0.8, 0.8]]), as_matrix([[1, 1]]))
    # First label has two updates, second label has only one.
    np.testing.assert_allclose(model.lambda_, [0.6 + 0.2 / 3 * 0.8, 0.6])


def test_macro_top_k_normalizes_by_running_denominator():
    model = SOLO(k=1, alpha0=0.01, alpha_exp=0)
    probabilities = np.array([[0.9, 0.8]])
    prediction = model.predict_update(probabilities, np.array([[1, 0]]))
    np.testing.assert_array_equal(prediction, [[1, 0]])
    # F1 gains are 2*p - lambda. The first denominator grew from 4 to 6,
    # so the second label now wins (1.1 / 4 > 1.29 / 6).
    np.testing.assert_allclose(model.lambda_, [0.51, 0.5])
    np.testing.assert_array_equal(model.predict(probabilities), [[0, 1]])


def test_micro_residual_is_pooled_before_projection():
    model = SOLO(metrics.micro_f1_score, alpha0=0.2, alpha_exp=0)
    model.update(np.array([[1, 1, 1]]), np.array([[1, 1, 0]]))
    # N = 4, D = 5, so lambda = 0.5 + 0.2 * (4 - 0.5 * 5).
    assert model.lambda_ == pytest.approx(0.8)
    model.update(np.ones((1, 3)), np.ones((1, 3)))
    assert model.lambda_ == 1


def test_weighted_pooled_fbeta_top_one():
    model = SOLO(
        metrics.class_weighted_pooled_fbeta_score,
        k=1,
        metric_kwargs={"beta": 2, "class_weights": np.array([1, 3, 2])},
        alpha0=0.05,
        alpha_exp=0,
    )
    # The second class wins with 3 * (5 * 0.45 - 0.5) > 5 * 0.55 - 0.5.
    pred = model.predict_update(csr_matrix([[0.55, 0.45, 0]]), csr_matrix([[0, 0, 1]]))
    np.testing.assert_array_equal(pred.toarray(), [[0, 1, 0]])
    assert model.lambda_ == pytest.approx(0.5 - 0.05 * 0.5 * (3 + 4 * 2))


def test_delayed_fractional_update_with_residual_clipping():
    model = SOLO(
        metrics.micro_jaccard_score,
        etu_variant=True,
        first_update_n=2,
        alpha0=1,
        alpha_exp=1,
        alpha_offset=0,
        phi_clip=0.2,
    )
    model.predict_update(np.array([[0.8, 0.2]]))
    assert model.lambda_ == 0.5
    # N = 0.7 and D = 1.2. The residual is 0.1 for fractional feedback.
    model.predict_update(np.array([[0.7, 0.2]]))
    assert model.lambda_ == pytest.approx(0.55)
    model.predict_update(np.array([[1.0, 1.0]]))
    assert model.lambda_ == pytest.approx(0.55 + 0.2 / 3)


def test_affine_ratio_includes_absent_labels():
    metric = metrics.MetricInfo(
        lambda tp, fp, fn, tn: (tn / (tn + fp + 0.5)).mean(),
        average="macro",
        fractional=metrics.LinearFractional((0, 0, 0, 1), (0, 1, 0, 1), b0=0.5),
    )
    model = SOLO(metric, alpha0=0.2, alpha_exp=0)
    model.update(csr_matrix([[1, 0, 0]]), csr_matrix([[0, 1, 0]]))
    np.testing.assert_allclose(model.lambda_, [0.45, 0.35, 0.55])


def test_non_fractional_metric_rejected():
    with pytest.raises(ValueError, match="linear-fractional"):
        SOLO(metrics.macro_gmean)


def test_weight_vector_must_match_stream_width():
    model = SOLO(
        metrics.class_weighted_pooled_jaccard_score,
        metric_kwargs={"class_weights": np.array([3])},
    )
    with pytest.raises(ValueError, match="coefficients"):
        model.predict([[0.5, 0.8]])
