"""One metric can be evaluated and used across optimizers."""

from functools import partial

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli import (
    OMMA,
    SOLO,
    Greedy,
    block_coordinate,
    find_classifier_using_fw,
    metrics,
    predict_using_bc_with_0approx,
)

P = np.array([[0.7, 0.25, 0.05], [0.2, 0.5, 0.3], [0.35, 0.4, 0.25]])
Y = np.eye(3)


def test_same_description_from_label_and_count_metrics():
    info = metrics.get_metric_info(metrics.macro_f1_score)
    assert info == metrics.get_metric_info(metrics.macro_f1_score_on_conf_matrix)
    assert info.average == "macro" and info.skip_tn and info.maximize
    assert info.binary is metrics.binary_f1_score_on_conf_matrix
    assert info.fractional.denominator == (2, 1, 1, 0)
    assert not metrics.get_metric_info(metrics.hamming_loss).maximize
    assert not metrics.get_metric_info(metrics.macro_balanced_accuracy).skip_tn


def test_partial_and_metric_kwargs_across_optimizers():
    f2 = partial(metrics.macro_fbeta_score, beta=2)
    info = metrics.get_metric_info(f2)
    assert info.fractional.denominator == (5, 1, 4, 0)
    counts = np.array([[1, 3], [2, 1], [1, 4], [4, 1]])
    assert info.on_conf_matrix(*counts) == pytest.approx((5 / 11 + 15 / 32) / 2)
    for method in (OMMA, Greedy, SOLO):
        a = method(f2, k=1)
        b = method(
            metrics.macro_fbeta_score_on_conf_matrix, k=1, metric_kwargs={"beta": 2}
        )
        np.testing.assert_array_equal(a.predict_update(P, Y), b.predict_update(P, Y))
    pred, meta = predict_using_bc_with_0approx(P, f2, k=1, seed=2, return_meta=True)
    assert meta["utilities"][-1] == pytest.approx(f2(P, pred))
    classifier = find_classifier_using_fw(
        Y, P, f2, k=1, max_iters=2, alpha_uniform_search_step=0.1
    )
    assert classifier.predict(P).shape == Y.shape


def test_loss_and_metric_factory():
    def error(tp, fp, fn, tn):
        return fp + fn

    loss = metrics.MetricInfo(error, average="binary", maximize=False, skip_tn=True)
    expected = P >= 0.5
    np.testing.assert_array_equal(Greedy(loss).predict(P), expected)
    np.testing.assert_array_equal(OMMA(loss).predict(P), expected)
    np.testing.assert_array_equal(predict_using_bc_with_0approx(P, loss, 0), expected)
    macro = metrics.make_macro_metric_on_conf_matrix(error, "error")
    apparent = metrics.make_metric_on_y_true_and_y_pred(macro, "error", skip_tn=True)
    assert metrics.get_metric_info(apparent).binary is error
    assert metrics.get_metric_info(apparent).skip_tn
    assert apparent(Y, expected) == pytest.approx((Y != expected).mean())


def test_binary_list_csr_dispatch():
    # Different label costs must still line up when a CSR row omits a label.
    classes = [lambda tp, fp, fn, tn, w=w: w * tp for w in [1, 1, 5]]
    proba = csr_matrix([[0.9, 0, 0.25], [0, 0.8, 0.1]])
    prediction = predict_using_bc_with_0approx(proba, classes, k=1, seed=1)
    np.testing.assert_array_equal(prediction.toarray(), [[0, 0, 1], [0, 1, 0]])


def test_precision_at_k_and_macro_inference():
    pred, meta = predict_using_bc_with_0approx(
        P, metrics.precision_at_k, 1, return_meta=True
    )
    assert meta["utilities"][-1] == pytest.approx(metrics.precision_at_k(P, pred, k=1))
    direct = predict_using_bc_with_0approx(P, metrics.macro_f1_score, 1, seed=1)
    wrapper = block_coordinate.predict_optimizing_macro_f1_score_using_bc(P, 1, seed=1)
    np.testing.assert_array_equal(direct, wrapper)
    with pytest.raises(ValueError, match="label-wise"):
        predict_using_bc_with_0approx(P, metrics.micro_recall, 1)
    with pytest.raises(ValueError, match="k"):
        OMMA(partial(metrics.precision_at_k, k=2), k=1)


@pytest.mark.parametrize(
    "score",
    [
        metrics.multiclass_gmean,
        metrics.multiclass_hmean,
        metrics.multiclass_qmean,
        metrics.macro_min_tp_tn,
    ],
)
def test_experimental_scores(score):
    model = OMMA(score, k=1)
    pred = model.predict_update(P, Y)
    np.testing.assert_array_equal(pred.sum(axis=1), 1)
    assert np.isfinite(score(Y, pred))
    assert np.isfinite(model.thresholds).all()


def test_required_parameters_are_visible_in_factory_signatures():
    from inspect import signature

    params = signature(metrics.weighted_precision_at_k).parameters
    assert list(params) == ["y_true", "y_pred", "k", "w"]
    assert params["k"].kind == params["k"].KEYWORD_ONLY
    assert (
        "class_weights"
        in signature(metrics.class_weighted_pooled_fbeta_score).parameters
    )
