"""Small algorithm tests covering inference contracts and migrated regressions."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli import Bisection, BlockCoordinate, FrankWolfe
from moli._core.block_coordinate import predict_using_bc_with_0approx
from moli._core.confusion_matrix import calculate_confusion_matrix
from moli._core.metrics import check_if_y_pred_at_k
from moli._core.utils import ternary_search, uniform_search
from moli.metrics import get_metric


PROBA = np.array([
    [0.9, 0.4, 0.2], [0.6, 0.8, 0.2],
    [0.4, 0.6, 0.7], [0.8, 0.1, 0.4],
])
TRUE = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])


def dense(value):
    return value.toarray() if isinstance(value, csr_matrix) else value


@pytest.mark.parametrize("sparse", [False, True])
def test_block_coordinate_matches_closed_form_macro_recall(sparse):
    proba = csr_matrix(PROBA) if sparse else PROBA.copy()
    before = proba.copy()
    model = BlockCoordinate("macro_recall", k=1, max_iter=10, random_state=3)
    result = model.predict(proba)
    # For expected macro recall, each label receives inverse marginal weight.
    gains = PROBA / PROBA.sum(axis=0)
    expected = np.eye(PROBA.shape[1])[gains.argmax(axis=1)]
    np.testing.assert_array_equal(dense(result), expected)
    np.testing.assert_array_equal(dense(proba), dense(before))
    assert isinstance(result, type(proba))
    assert model.diagnostics_["iters"] > 0


@pytest.mark.parametrize("sparse", [False, True])
def test_block_coordinate_selects_all_labels(sparse):
    proba = csr_matrix(PROBA) if sparse else PROBA
    result = BlockCoordinate(k=PROBA.shape[1], max_iter=2).predict(proba)
    np.testing.assert_array_equal(dense(result), np.ones(PROBA.shape))


def test_block_coordinate_rejects_nondecomposable_objective():
    with pytest.raises(ValueError, match="macro metric"):
        BlockCoordinate("micro_f1", k=1).predict(PROBA)


@pytest.mark.parametrize("sparse", [False, True])
def test_frank_wolfe_reusable_calibrated_rule(sparse):
    proba = csr_matrix(PROBA) if sparse else PROBA.copy()
    truth = csr_matrix(TRUE) if sparse else TRUE.copy()
    model = FrankWolfe("macro_recall", k=1, max_iter=5, random_state=3)
    assert model.fit(proba, truth) is model
    first, second = model.predict(proba), model.predict(proba)
    np.testing.assert_array_equal(dense(first), dense(second))
    np.testing.assert_array_equal(dense(first).sum(axis=1), np.ones(PROBA.shape[0]))
    assert isinstance(first, type(proba))
    assert np.isclose(model.classifier_.p.sum(), 1)
    assert (model.classifier_.p >= 0).all()
    utilities = model.diagnostics_["utilities"]
    assert np.all(np.diff(utilities) >= -1e-8)
    with pytest.raises(ValueError, match="Expected 3 labels"):
        model.predict(np.ones((2, 2)) * .5)


def test_unfitted_frank_wolfe_has_actionable_error():
    with pytest.raises(RuntimeError, match="Call fit"):
        FrankWolfe().predict(PROBA)


@pytest.mark.parametrize("algorithm", [BlockCoordinate, FrankWolfe])
def test_batch_rejects_sparse_rows_with_insufficient_candidates(algorithm):
    proba = csr_matrix(np.eye(3))
    model = algorithm(k=2)
    with pytest.raises(ValueError, match="candidate"):
        if isinstance(model, FrankWolfe):
            model.fit(proba, proba)
        else:
            model.predict(proba)


@pytest.mark.parametrize("algorithm", [BlockCoordinate, FrankWolfe])
def test_batch_rejects_unverified_torch_optimization(algorithm):
    torch = pytest.importorskip("torch")
    model = algorithm(k=1)
    with pytest.raises(TypeError, match="NumPy and SciPy CSR"):
        if isinstance(model, FrankWolfe):
            model.fit(torch.tensor(PROBA), torch.tensor(TRUE))
        else:
            model.predict(torch.tensor(PROBA))


@pytest.mark.parametrize("max_iter", [0, -1, True, 1.5])
def test_iteration_count_validation(max_iter):
    with pytest.raises(ValueError, match="positive integer"):
        FrankWolfe(max_iter=max_iter)


@pytest.mark.parametrize("sparse", [False, True])
def test_bisection_perfect_multiclass_calibration(sparse):
    proba = np.array([[.9, .08, .02], [.1, .8, .1], [.1, .1, .8]])
    truth = np.eye(3)
    if sparse:
        proba, truth = csr_matrix(proba), csr_matrix(truth)
    model = Bisection(np.eye(3), np.ones((3, 3)), max_iter=60, tol=1e-12)
    assert model.fit(proba, truth) is model
    np.testing.assert_array_equal(dense(model.predict(proba)), np.eye(3))
    assert model.diagnostics_["validation_utility"] == pytest.approx(1)


def test_bisection_torch_preserves_device_and_dtype():
    torch = pytest.importorskip("torch")
    proba = torch.tensor([[.9, .1], [.1, .9]], dtype=torch.float64)
    truth = torch.eye(2, dtype=torch.float64)
    model = Bisection(np.eye(2), np.ones((2, 2))).fit(proba, truth)
    result = model.predict(proba)
    assert torch.equal(result, truth)
    assert result.dtype == proba.dtype and result.device == proba.device


def test_confusion_normalization_uses_reduced_axis():
    result = calculate_confusion_matrix(TRUE, TRUE, axis=1, normalize=True)
    np.testing.assert_allclose(result.tp, TRUE.sum(axis=1) / TRUE.shape[1])
    np.testing.assert_allclose(result.tp + result.fp + result.fn + result.tn, 1)


def test_confusion_torch_reductions_and_skip_tn():
    torch = pytest.importorskip("torch")
    truth = torch.tensor(TRUE)
    result = calculate_confusion_matrix(truth, truth, skip_tn=True)
    assert torch.equal(result.tp, truth.sum(dim=0))
    assert torch.equal(result.tn, torch.full_like(result.tp, -1))


def test_binary_prediction_check_rejects_fractional_values():
    with pytest.raises(ValueError, match="binary"):
        check_if_y_pred_at_k(np.full((1, 2), .5), 1)


def test_line_search_maximizes_and_includes_endpoint():
    assert uniform_search(0, 1, .1, lambda value: value)[0] == 1
    optimum, _ = ternary_search(0, 1, 1e-7, lambda value: -(value - .7) ** 2)
    assert optimum == pytest.approx(.7, abs=1e-6)


@pytest.mark.parametrize("sparse", [False, True])
def test_unnormalized_bc_updates_every_row_and_passes_metric_kwargs(sparse):
    proba = np.array([[.1, .9], [.2, .8], [.3, .7]])
    initial = np.array([[1., 0.], [1., 0.], [1., 0.]])
    if sparse:
        proba, initial = csr_matrix(proba), csr_matrix(initial)

    def weighted_tp(tp, fp, fn, tn, *, scale):
        return scale * tp

    result = predict_using_bc_with_0approx(
        proba, weighted_tp, k=1, init_y_pred=initial,
        normalize_conf_matrix=False, metric_kwargs={"scale": 2.},
        max_iters=2, shuffle_order=False,
    )
    np.testing.assert_array_equal(dense(result), [[0., 1.], [0., 1.], [0., 1.]])


def test_frank_wolfe_improves_calibration_and_accepts_full_step():
    proba = PROBA.copy()
    proba[1] = [.8, .7, .2]
    proba[3] = [.9, .1, .3]
    model = FrankWolfe("macro_recall", k=1, max_iter=4, random_state=7).fit(proba, TRUE)
    np.testing.assert_array_equal(model.predict(proba), TRUE)
    assert model.diagnostics_["utilities"][-1] > model.diagnostics_["utilities"][0]
    assert model.diagnostics_["alphas"][0] == 1


def test_hmean_is_finite_when_both_rates_are_zero():
    values = (np.zeros(2), np.ones(2), np.ones(2), np.zeros(2))
    assert get_metric("macro_hmean")(*values) == 0


def test_sparse_bc_rejects_label_vector_ratio_coefficients():
    from moli.metrics import linear_fractional

    metric = linear_fractional((np.array([1., 2., 3.]), 0, 0, 0),
                               (1, 1, 1, 0), average="macro")
    with pytest.raises(TypeError, match="label-vector ratio"):
        BlockCoordinate(metric, k=1).predict(csr_matrix(PROBA))
    assert BlockCoordinate(metric, k=1, max_iter=2).predict(PROBA).shape == PROBA.shape


@pytest.mark.parametrize("sparse", [False, True])
def test_coverage_coordinate_rule_matches_small_exhaustive_optimum(sparse):
    from itertools import product

    proba = np.tile([.9, .8, .1], (3, 1))
    expected = max(1 - np.prod(1 - np.eye(3)[list(indices)] * proba, axis=0).mean()
                   for indices in product(range(3), repeat=3))
    model = BlockCoordinate("coverage", k=1, random_state=4, max_iter=10)
    result = dense(model.predict(csr_matrix(proba) if sparse else proba))
    actual = 1 - np.prod(1 - result * proba, axis=0).mean()
    assert actual == pytest.approx(expected)
    assert model.diagnostics_["utilities"][-1] == pytest.approx(actual)
    np.testing.assert_array_equal(result.sum(axis=1), 1)


@pytest.mark.parametrize("sparse", [False, True])
def test_coverage_handles_probability_one_without_nan(sparse):
    proba = np.array([[1., .9], [1., .9]])
    model = BlockCoordinate("coverage", k=1, random_state=4)
    result = dense(model.predict(csr_matrix(proba) if sparse else proba))
    assert np.isfinite(model.diagnostics_["utilities"]).all()
    assert model.diagnostics_["utilities"][-1] == pytest.approx(.95)
    np.testing.assert_array_equal(result.sum(axis=0), 1)


def test_coverage_requires_label_budget():
    with pytest.raises(ValueError, match="positive k"):
        BlockCoordinate("coverage").predict(PROBA)


def test_frank_wolfe_rejects_nonfinite_gradient():
    proba = np.array([[.9, .1], [.8, .2]])
    truth = np.array([[0., 1.], [0., 1.]])
    with pytest.raises(ValueError, match="finite gradients"):
        FrankWolfe("macro_gmean", k=1, max_iter=2).fit(proba, truth)


def test_frank_wolfe_rejects_coverage_objective():
    with pytest.raises(ValueError, match="differentiable metric"):
        FrankWolfe("coverage", k=1).fit(PROBA, TRUE)
