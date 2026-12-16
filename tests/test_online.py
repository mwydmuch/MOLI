"""Public streaming API and hand-computed decisions for the online methods."""

from functools import partial

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli import OFO, OMMA, SOLO, Greedy, metrics

from . import BACKENDS, as_backend, as_numpy

P = np.array([[0.7, 0.1, 0.2], [0.28, 0.6, 0.38], [0.4, 0.91, 0.12]])
Y = np.array([[1, 0, 0], [1, 0, 1], [0, 1, 0]])
METHODS = [OMMA, SOLO, Greedy, OFO]


@pytest.mark.parametrize("method", METHODS)
def test_metric_is_required(method):
    with pytest.raises(TypeError, match="metric"):
        method()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_stream_equals_delayed_feedback_and_reset(method, backend):
    p, y = as_backend(P, backend), as_backend(Y, backend)
    model = method(metrics.macro_f1_score)
    frozen = model.predict(p)
    assert model.n_seen == 0
    assert type(frozen) is type(p)
    assert frozen.dtype == p.dtype
    result = model.predict_update(p, y)
    assert model.n_seen == 3
    assert type(result) is type(p)
    assert result.dtype == p.dtype

    delayed = method(metrics.macro_f1_score)
    for i in range(len(P)):
        x = p[i]
        pred = delayed.predict(x)
        assert pred.shape == x.shape
        np.testing.assert_array_equal(as_numpy(pred), as_numpy(result[i]))
        assert delayed.update(y[i], pred) is delayed
    for a, b in zip(model.C, delayed.C):
        np.testing.assert_allclose(a, b)
    np.testing.assert_array_equal(
        as_numpy(model.predict(p)), as_numpy(delayed.predict(p))
    )
    assert model.n_seen == 3
    assert model.reset() is model
    assert model.n_seen == 0
    np.testing.assert_array_equal(as_numpy(model.predict(p)), as_numpy(frozen))
    np.testing.assert_array_equal(
        as_numpy(model.predict_update(p, y)), as_numpy(result)
    )


@pytest.mark.parametrize("method", METHODS)
def test_fractional_feedback_and_chunks(method):
    learner = method(metrics.macro_f1_score, etu_variant=True)
    split = np.vstack([learner.predict_update(P[:1]), learner.predict_update(P[1:])])
    full = method(metrics.macro_f1_score)
    expected = full.predict_update(P, P.copy())
    np.testing.assert_array_equal(split, expected)
    for a, b in zip(learner.C, full.C):
        np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("method", METHODS)
def test_invalid_stream_does_not_change_state(method):
    model = method(metrics.macro_f1_score)
    with pytest.raises(ValueError, match="y_true"):
        model.predict_update(P)
    with pytest.raises(ValueError, match="same shape"):
        model.predict_update(P, Y[:2])
    with pytest.raises(ValueError, match="finite"):
        model.predict_update(P, Y * np.nan)
    with pytest.raises(ValueError, match="binary"):
        model.update(Y, P)
    assert model.n_seen == 0
    model.predict_update(P, Y)
    with pytest.raises(ValueError, match="labels"):
        model.predict(np.ones(2))
    assert model.n_seen == 3


@pytest.mark.parametrize("method", [OMMA, Greedy])
def test_csr_candidates_empty_rows_and_out_of_support_feedback(method):
    p = csr_matrix([[0.0, 0.0, 0.9], [0, 0, 0], [0.3, 0.5, 0.8]])
    model = method(metrics.macro_f1_score, k=2)
    result = model.predict_update(p, csr_matrix(Y))
    assert result.has_canonical_format
    np.testing.assert_array_equal(result.getnnz(axis=1), [1, 0, 2])
    expected_fn = (Y * (1 - result.toarray())).sum(axis=0)
    np.testing.assert_allclose(model.C.fn, expected_fn + 1)
    assert model.n_seen == 3


@pytest.mark.parametrize("metric", [metrics.macro_f1_score, metrics.micro_f1_score])
def test_omma_uses_full_gradient_for_pooled_scores(metric):
    model = OMMA(metric)
    model.update([1, 1, 0], [1, 0, 1])
    tp, fp, fn, _ = model.C
    # F1 has slope proportional to 2 and intercept proportional to -F1.
    if metric is metrics.micro_f1_score:
        tp, fp, fn = tp.sum(), fp.sum(), fn.sum()
    expected = tp / (2 * tp + fp + fn)
    np.testing.assert_allclose(model.thresholds, expected)
    sparse = csr_matrix([[0.26, 0, 0.21]])
    expected_prediction = (sparse.toarray() >= expected).astype(float)
    np.testing.assert_array_equal(model.predict(sparse).toarray(), expected_prediction)


@pytest.mark.parametrize(
    "metric",
    [
        metrics.macro_f1_score,
        metrics.macro_balanced_accuracy,
        partial(
            metrics.class_weighted_pooled_fbeta_score, beta=2, class_weights=[1, 3, 2]
        ),
    ],
)
def test_omma_lazy_and_eager(metric):
    eager, lazy = OMMA(metric, k=1, lazy_update=False), OMMA(metric, k=1)
    expected = eager.predict_update(P, Y)
    actual = lazy.predict_update(csr_matrix(P), csr_matrix(Y))
    np.testing.assert_array_equal(expected, actual.toarray())
    np.testing.assert_allclose(eager.thresholds, lazy.thresholds)


@pytest.mark.parametrize("method", [OMMA, Greedy])
def test_loss_is_minimized_by_default(method):
    model = method(metrics.hamming_loss)
    assert not model.maximize
    assert not model.skip_tn
    np.testing.assert_array_equal(model.predict_update(P, Y), P >= 0.5)
    np.testing.assert_allclose(model.C.tn, 1 + ((1 - Y) * (P < 0.5)).sum(axis=0))


def test_omma_warmup_and_zero_prior():
    np.testing.assert_array_equal(
        OMMA(metrics.macro_f1_score, initial_confusion_matrix=0).predict(P), P >= 0.5
    )
    np.testing.assert_array_equal(
        OMMA(metrics.hamming_loss, first_update_n=1).predict(P), P >= 0.5
    )
    model = OMMA(metrics.macro_f1_score, first_update_n=1)
    p = np.array([0.3, 0.3])
    np.testing.assert_array_equal(model.predict_update(p, [1, 0]), [0, 0])
    np.testing.assert_array_equal(model.predict(p), [1, 1])


def test_greedy_f1_matches_exhaustive_search():
    model = Greedy(metrics.macro_f1_score, initial_confusion_matrix=(2, 1, 3, 1))
    candidates = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    model.predict(P[0])  # Infer label count without consuming feedback.
    for p, y in zip(P, Y):
        tp, fp, fn, tn = model.C
        scores = metrics.binary_f1_score_on_conf_matrix(
            tp + p * candidates,
            fp + (1 - p) * candidates,
            fn + p * (1 - candidates),
            tn,
        ).mean(axis=1)
        np.testing.assert_array_equal(
            model.predict_update(p, y), candidates[scores.argmax()]
        )


def test_greedy_weighted_pooled_top_one():
    model = Greedy(
        metrics.class_weighted_pooled_fbeta_score,
        k=1,
        metric_kwargs={"beta": 2, "class_weights": np.array([1, 3, 2])},
    )
    model.predict(P[0])  # Infer label count without consuming feedback.
    for p, y in zip(P, Y):
        tp, fp, fn, tn = model.C
        candidates = np.eye(3)
        scores = [
            model.metric_info.on_conf_matrix(
                tp + p * pred, fp + (1 - p) * pred, fn + p * (1 - pred), tn
            )
            for pred in candidates
        ]
        np.testing.assert_array_equal(
            model.predict_update(p, y), candidates[np.argmax(scores)]
        )


@pytest.mark.parametrize("micro", [True, False])
def test_ofo_thresholds(micro):
    metric = metrics.micro_f1_score if micro else metrics.macro_f1_score
    model = OFO(metric, initial_a=1, initial_b=2)
    np.testing.assert_array_equal(model.predict_update([0.5, 0.1], [1, 1]), [1, 0])
    np.testing.assert_allclose(
        model.thresholds, [3 / 7, 3 / 7] if micro else [2 / 4, 1 / 3]
    )
    np.testing.assert_array_equal(
        model.predict([0.45, 0.4]), [1, 0] if micro else [0, 1]
    )


def test_unsupported_objectives():
    with pytest.raises(ValueError, match="F1"):
        OFO(metrics.macro_jaccard_score)
    with pytest.raises(ValueError, match="k=0"):
        OFO(metrics.macro_f1_score, k=1)
    with pytest.raises(ValueError, match="label-wise"):
        Greedy(metrics.micro_f1_score)
    with pytest.raises(ValueError, match="Instance"):
        OMMA(metrics.instance_f1_score)
    with pytest.raises(ValueError, match="class_weights"):
        SOLO(metrics.class_weighted_pooled_fbeta_score)
    with pytest.raises(ValueError, match="beta"):
        SOLO(metrics.macro_jaccard_score, metric_kwargs={"beta": 2})


@pytest.mark.parametrize("method", [Greedy, OMMA])
@pytest.mark.parametrize(
    "metric",
    [
        metrics.binary_weighted_precision_at_k_on_conf_matrix,
        metrics.weighted_precision_at_k,
    ],
)
def test_weighted_candidates(method, metric):
    model = method(metric, k=1, metric_kwargs={"w": np.array([0.1, 1, 1])})
    pred = model.predict(csr_matrix([[0.9, 0.2, 0]]))
    np.testing.assert_array_equal(pred.toarray(), [[0, 1, 0]])


@pytest.mark.parametrize("method", [Greedy, OMMA])
def test_pooled_weights_require_one_value_per_label(method):
    model = method(
        metrics.class_weighted_pooled_fbeta_score,
        k=1,
        metric_kwargs={"class_weights": [1.0]},
    )
    with pytest.raises(ValueError, match="shape"):
        model.predict(P)
