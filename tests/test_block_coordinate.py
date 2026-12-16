import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli import metrics
from moli.batch import block_coordinate
from moli.batch.block_coordinate import (
    predict_optimizing_coverage_using_bc,
    predict_using_bc_with_0approx,
)
from moli.confusion_matrix import calculate_confusion_matrix
from moli.metrics import binary_recall_on_conf_matrix, macro_recall
from moli.weighted_prediction import predict_optimizing_macro_recall, predict_top_k

from . import BACKENDS, as_backend, as_numpy


@pytest.mark.parametrize("init", ["random", "greedy", "top"])
@pytest.mark.parametrize("k", [0, 3])
def test_block_coordinate_arguments(generated_test_data, init, k):
    proba = generated_test_data["y_proba_test"]
    pred, meta = predict_using_bc_with_0approx(
        proba,
        binary_recall_on_conf_matrix,
        k,
        init_y_pred=init,
        seed=2024,
        return_meta=True,
    )
    assert meta["time"] >= 0
    assert len(meta["utilities"]) == meta["iters"]
    assert meta["utilities"][-1] == pytest.approx(macro_recall(proba, pred))
    # With no budget constraint assigning every nonzero label maximizes recall.
    assert (pred.sum(axis=1) == (k or proba.shape[1])).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_block_coordinate_recall(generated_test_data, backend):
    proba = generated_test_data["y_proba_test"]
    top = predict_top_k(proba, 3)
    x = as_backend(proba, backend)
    pred = predict_using_bc_with_0approx(
        x,
        binary_recall_on_conf_matrix,
        3,
        init_y_pred=as_backend(top, backend),
        seed=2024,
    )
    assert type(pred) is type(x)
    assert pred.dtype == x.dtype
    # Expected recall has a closed form using the expected label frequencies.
    optimum = predict_optimizing_macro_recall(proba, 3, priors=proba.mean(axis=0))
    np.testing.assert_array_equal(as_numpy(pred), optimum)
    y = generated_test_data["y_test"]
    assert macro_recall(y, as_numpy(pred)) >= macro_recall(y, top)


@pytest.mark.parametrize("backend", BACKENDS)
def test_block_coordinate_for_coverage(generated_test_data, backend):
    # A small batch leaves some labels uncovered by top-k.
    proba = generated_test_data["y_proba_test"][:10].copy()
    proba[0, 0] = 1  # Removing a certain label must avoid division by zero.
    top = predict_top_k(proba, 3)
    x = as_backend(proba, backend)
    pred, meta = predict_optimizing_coverage_using_bc(
        x, 3, init_y_pred=as_backend(top, backend), seed=2024, return_meta=True
    )
    assert type(pred) is type(x)
    assert pred.dtype == x.dtype
    assert (as_numpy(pred).sum(axis=1) == 3).all()

    def expected_coverage(y_pred):
        return 1 - np.prod(1 - proba * y_pred, axis=0).mean()

    score = expected_coverage(as_numpy(pred))
    assert score > expected_coverage(top)
    assert meta["utilities"][-1] == pytest.approx(score)
    assert (np.diff(meta["utilities"]) >= -1e-6).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_unnormalized_counts_and_metric_kwargs(generated_test_data, backend):
    proba = generated_test_data["y_proba_test"][:12]
    pred, meta = predict_using_bc_with_0approx(
        as_backend(proba, backend),
        binary_recall_on_conf_matrix,
        k=2,
        normalize_conf_matrix=False,
        metric_kwargs={"epsilon": 1.0},
        seed=2024,
        return_meta=True,
    )
    expected = predict_top_k(proba / (proba.sum(axis=0) + 1), 2)
    np.testing.assert_array_equal(as_numpy(pred), expected)
    counts = calculate_confusion_matrix(proba, expected)
    score = binary_recall_on_conf_matrix(*counts, epsilon=1.0).mean()
    assert meta["utilities"][-1] == pytest.approx(score)


@pytest.mark.parametrize(
    "name",
    [
        "precision",
        "recall",
        "f1_score",
        "jaccard_score",
        "balanced_accuracy",
        "hmean",
        "gmean",
    ],
)
def test_mixed_utility(generated_test_data, name):
    optimize = getattr(
        block_coordinate,
        f"predict_optimizing_mixed_instance_precision_and_macro_{name}_using_bc",
    )
    macro_score = getattr(metrics, f"macro_{name}")
    proba = generated_test_data["y_proba_test"][:24]
    pred, meta = optimize(proba, k=3, alpha=0.4, seed=2024, return_meta=True)
    precision = metrics.precision_at_k(proba, pred, k=3)
    assert meta["utilities"][-1] == pytest.approx(
        0.6 * precision + 0.4 * macro_score(proba, pred)
    )


@pytest.mark.parametrize("init", ["top", "random", "greedy"])
@pytest.mark.parametrize(
    "optimize",
    [
        block_coordinate.predict_optimizing_coverage_using_bc,
        block_coordinate.predict_optimizing_macro_f1_score_using_bc,
    ],
)
def test_sparse_short_rows(init, optimize):
    proba = csr_matrix([[1, 0, 0], [0, 0, 0], [0.75, 0.4, 0.7], [0.3, 0.33, 0.2]])
    pred, meta = optimize(proba, k=2, init_y_pred=init, seed=2024, return_meta=True)
    assert pred.has_canonical_format
    np.testing.assert_array_equal(np.diff(pred.indptr), [1, 0, 2, 2])
    np.testing.assert_array_equal(pred.toarray()[0], [1, 0, 0])
    assert np.isfinite(meta["utilities"]).all()


def test_sparse_weighted_precision_uses_candidate_weights():
    proba = csr_matrix([[0.9, 0, 0], [0.4, 0, 0.7], [0.3, 0.33, 0.2]])
    weights = np.array([0.5, 0.4, 0.3])
    pred, meta = predict_using_bc_with_0approx(
        proba,
        metrics.weighted_precision_at_k,
        k=1,
        metric_kwargs={"w": weights},
        seed=2024,
        return_meta=True,
    )
    np.testing.assert_array_equal(pred.toarray(), [[1, 0, 0], [0, 0, 1], [1, 0, 0]])
    assert meta["utilities"][-1] == pytest.approx((0.45 + 0.21 + 0.15) / 3)
