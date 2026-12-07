"""Small numerical migration fixtures, independent of the old repository.

These expected results were recorded by running the original xcolumns sources
at commit 02c8442160258cb0c60257d7759f80494ae3c497 (2026-11-05), using float64
inputs, NumPy and SciPy CSR. Online references use the working-tree experiment
module (SHA256 706356d75d23f625771ab19b6b65298e615116d56df8be45d2e2908e0f8661de);
its sole local change was in an unrelated greedy Jaccard wrapper. Tests require
no second xcolumns installation. The Frank-Wolfe kernel fixture uses its analytic
step schedule so fixes to the line search do not change the reference.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

from moli import Bisection, BlockCoordinate, FrankWolfe, OMMA, SOLO, linear_fractional, predict
from moli._core.block_coordinate import predict_using_bc_with_0approx
from moli._core.frank_wolfe import find_classifier_using_fw
from moli._core.metrics import (
    binary_f1_score_on_conf_matrix,
    macro_recall_on_conf_matrix,
)


PROBABILITIES = np.array(
    [
        [.83, .51, .11, .07],
        [.62, .35, .27, .18],
        [.73, .61, .15, .09],
        [.42, .56, .34, .21],
        [.64, .12, .47, .28],
        [.33, .38, .59, .16],
        [.58, .43, .19, .46],
        [.51, .26, .31, .67],
    ],
    dtype=np.float64,
)
LABELS = np.array(
    [
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [1, 0, 1, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 1],
        [0, 0, 0, 1],
    ],
    dtype=np.float64,
)


@pytest.fixture(params=[np.array, csr_matrix], ids=["dense", "csr"])
def matrix(request):
    return request.param


def assert_prediction(actual, expected, reference):
    assert isinstance(actual, type(reference))
    assert actual.dtype == reference.dtype
    np.testing.assert_array_equal(
        actual.toarray() if issparse(actual) else actual, expected
    )


@pytest.mark.parametrize(
    "k, expected",
    [
        (
            0,
            [
                [1, 1, 0, 0],
                [0, 1, 0, 0],
                [1, 1, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 1, 0, 1],
            ],
        ),
        (
            2,
            [
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 1, 0, 1],
            ],
        ),
    ],
)
def test_weighted_decisions_match_xcolumns(matrix, k, expected):
    probabilities = matrix(PROBABILITIES)
    prediction = predict(
        probabilities,
        k=k or None,
        weights=np.array([.7, 1.4, 1.1, 1.6]),
        intercept=np.array([-.2, .05, -.15, -.1]),
        threshold=.3,
    )
    assert_prediction(prediction, expected, probabilities)


def test_block_coordinate_matches_xcolumns(matrix):
    probabilities = matrix(PROBABILITIES)
    prediction, diagnostics = predict_using_bc_with_0approx(
        probabilities,
        binary_f1_score_on_conf_matrix,
        1,
        max_iters=20,
        init_y_pred="top",
        shuffle_order=False,
        seed=42,
        return_meta=True,
    )
    assert_prediction(prediction, np.eye(4)[[0, 0, 1, 1, 2, 2, 3, 3]], probabilities)
    np.testing.assert_allclose(
        diagnostics["utilities"],
        [.45214894188496446, .47770257210644895, .47770257210644895],
        rtol=1e-10,
    )
    assert diagnostics["iters"] == 3


def test_frank_wolfe_matches_xcolumns(matrix):
    probabilities = matrix(PROBABILITIES)
    classifier, diagnostics = find_classifier_using_fw(
        matrix(LABELS),
        probabilities,
        macro_recall_on_conf_matrix,
        1,
        max_iters=8,
        init_classifier="top",
        search_for_best_alpha=False,
        seed=42,
        return_meta=True,
    )
    assert_prediction(
        classifier.predict(probabilities, seed=42),
        np.eye(4)[[1, 0, 1, 1, 2, 2, 3, 3]],
        probabilities,
    )
    np.testing.assert_allclose(classifier.a, [[1, 1, 1, 1], [.4, 2 / 3, 2 / 3, 1]])
    np.testing.assert_allclose(classifier.b, [[-.5, -.5, -.5, -.5], [0, 0, 0, 0]])
    np.testing.assert_array_equal(classifier.p, [0, 1])
    np.testing.assert_allclose(
        diagnostics["utilities"], [.5416666653222222, .7166666644755555], rtol=1e-10
    )
    assert diagnostics["iters"] == 2


def test_public_batch_optimizers_retain_reference_solution(matrix):
    # Shuffling BC rows and including alpha=1 in the repaired FW line search
    # change the optimization path, but preserve these reference solutions.
    probabilities = matrix(PROBABILITIES)
    block_coordinate = BlockCoordinate("macro_f1", k=1, max_iter=20, random_state=42)
    assert_prediction(
        block_coordinate.predict(probabilities),
        np.eye(4)[[0, 0, 1, 1, 2, 2, 3, 3]],
        probabilities,
    )
    assert block_coordinate.diagnostics_["utilities"][-1] == pytest.approx(
        .47770257210644895
    )
    frank_wolfe = FrankWolfe("macro_recall", k=1, max_iter=8, random_state=42)
    assert frank_wolfe.fit(probabilities, matrix(LABELS)) is frank_wolfe
    assert_prediction(
        frank_wolfe.predict(probabilities),
        np.eye(4)[[1, 0, 1, 1, 2, 2, 3, 3]],
        probabilities,
    )
    np.testing.assert_allclose(frank_wolfe.classifier_.a[-1], [.4, 2 / 3, 2 / 3, 1])
    np.testing.assert_array_equal(frank_wolfe.classifier_.p, [0, 1])


def test_bisection_matches_xcolumns(matrix):
    probabilities = matrix(PROBABILITIES / PROBABILITIES.sum(axis=1, keepdims=True))
    labels = matrix(np.eye(4)[[0, 0, 1, 1, 2, 2, 3, 3]])
    weights = np.array([1., 2., 3., 4.])
    beta_squared = .25**2
    numerator = np.diag((1 + beta_squared) * weights)
    denominator = beta_squared * weights[:, None] + weights[None, :]
    estimator = Bisection(numerator, denominator, max_iter=32, tol=1e-9)
    assert estimator.fit(probabilities, labels) is estimator
    classifier, diagnostics = estimator.classifier_, estimator.diagnostics_
    assert_prediction(
        estimator.predict(probabilities),
        np.eye(4)[[0, 0, 0, 1, 0, 2, 0, 0]],
        probabilities,
    )
    assert diagnostics["iters"] == 30
    assert diagnostics["validation_utility"] == pytest.approx(.6071428571428571)
    assert classifier.gamma == pytest.approx(.4861111110076308, abs=1e-12)
    np.testing.assert_allclose(
        classifier.gain_matrix, numerator - .4861111110076308 * denominator
    )


def test_omma_matches_original_sparse_macro_stream(matrix):
    # Recorded from experiments/omma_wrappers_online_methods.py:OMMA with
    # lazy_update=True, initial_confusion_matrix=1 and k=0. Every probability
    # is stored, so its lazy macro gradient agrees with the full gradient.
    # MOLI deliberately extends that valid reference behavior to dense input.
    probabilities, labels = matrix(PROBABILITIES), matrix(LABELS)
    model = OMMA("macro_f1", k=None, regularization=1)
    assert_prediction(
        model.predict_update(probabilities, labels),
        [
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
            [1, 0, 0, 1],
        ],
        probabilities,
    )
    np.testing.assert_array_equal(
        np.array(tuple(model.confusion_)),
        [[6, 4, 4, 3], [3, 4, 2, 2], [1, 1, 1, 1], [2, 3, 5, 6]],
    )
    assert model.n_samples_seen_ == 8


def test_solo_matches_original_micro_stream(matrix):
    # Recorded from the monolith's OMMALF with ommalf_coeffs_fbeta(beta=1,
    # tau=0), alpha0=.5, alpha_exp=alpha_offset=alpha_t_multiplier=1,
    # lambda0=.5, and initial_confusion_matrix=(1, 1, 1, 1).
    probabilities, labels = matrix(PROBABILITIES), matrix(LABELS)
    model = SOLO("micro_f1")
    expected_prediction = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 1],
        ]
    )
    expected_lambda = [
        1., 1., 1., .9, .9333333333333333, .9428571428571428,
        .8910714285714285, .8536706349206349,
    ]
    for i, expected in enumerate(expected_lambda):
        row = probabilities[i:i + 1]
        assert_prediction(
            model.predict_update(row, labels[i:i + 1]),
            expected_prediction[i:i + 1],
            row,
        )
        assert model.lambda_ == pytest.approx(expected, rel=1e-12)
    assert model.n_samples_seen_ == 8


def test_metric_offsets_use_rates_independent_of_sample_size(matrix):
    metric = linear_fractional(
        (1, 0, 0, 0), (1, 1, 1, 0), average="micro",
        numerator_offset=1, denominator_offset=2,
    )
    truth = np.array([[1., 0.], [0., 1.]])
    prediction = np.array([[1., 1.], [0., 1.]])
    # Mean TP=1 and FP=.5 over instances: (1+1)/(1+.5+2).
    expected = 2 / 3.5
    assert metric.score(matrix(truth), matrix(prediction)) == pytest.approx(expected)
    assert metric.score(
        matrix(np.tile(truth, (3, 1))), matrix(np.tile(prediction, (3, 1)))
    ) == pytest.approx(expected)


def test_torch_linear_fractional_label_coefficients():
    torch = pytest.importorskip("torch")
    metric = linear_fractional(
        (np.array([1., 2., 3., 4.]), 0, 0, 0),
        (np.array([1., 2., 3., 4.]), 1, 1, 0),
        average="micro",
    )
    prediction = np.eye(4)[[1, 0, 1, 1, 2, 2, 3, 3]]
    expected = metric.score(LABELS, prediction)
    assert metric.score(torch.tensor(LABELS), torch.tensor(prediction)) == pytest.approx(expected)
