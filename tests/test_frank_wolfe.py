import numpy as np
import pytest
from scipy.sparse import csr_matrix

from moli.batch.frank_wolfe import (
    RandomizedWeightedClassifier,
    find_classifier_using_fw,
)
from moli.metrics import hamming_loss, macro_recall, macro_recall_on_conf_matrix
from moli.weighted_prediction import predict_optimizing_macro_recall, predict_top_k

from . import BACKENDS, as_backend, as_numpy


@pytest.mark.parametrize("init", ["random", "top", "prior"])
@pytest.mark.parametrize("k", [0, 3])
def test_frank_wolfe_arguments(generated_test_data, init, k):
    proba = generated_test_data["y_proba_val"]
    classifier, meta = find_classifier_using_fw(
        generated_test_data["y_val"],
        proba,
        macro_recall_on_conf_matrix,
        k,
        init_classifier=init,
        seed=2024,
        search_for_best_alpha=False,
        max_iters=4,
        return_meta=True,
    )
    assert as_numpy(classifier.p).sum() == pytest.approx(1)
    assert meta["time"] >= 0
    assert 1 <= meta["iters"] <= 4
    pred = classifier.predict(proba, seed=2024)
    assert (pred.sum(axis=1) == (k or proba.shape[1])).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_frank_wolfe_recall(generated_test_data, backend):
    y_val = generated_test_data["y_val"]
    proba_val = generated_test_data["y_proba_val"]
    y_test = generated_test_data["y_test"]
    proba = generated_test_data["y_proba_test"]
    initial_weights = np.random.default_rng(2024).uniform(size=(2, proba.shape[1]))
    classifier, meta = find_classifier_using_fw(
        as_backend(y_val, backend),
        as_backend(proba_val, backend),
        macro_recall_on_conf_matrix,
        k=3,
        init_classifier=tuple(as_backend(w, backend) for w in initial_weights),
        alpha_uniform_search_step=0.01,
        max_iters=6,
        seed=2024,
        return_meta=True,
    )
    assert as_numpy(classifier.p).sum() == pytest.approx(1)
    assert (np.diff([float(u) for u in meta["utilities"]]) >= 0).all()
    x = as_backend(proba, backend)
    pred = classifier.predict(x, seed=2024)
    assert type(pred) is type(x)
    assert pred.dtype == x.dtype
    assert (as_numpy(pred).sum(axis=1) == 3).all()
    np.testing.assert_array_equal(
        as_numpy(pred), as_numpy(classifier.predict(x, seed=2024))
    )

    top = predict_top_k(proba, 3)
    optimum = predict_optimizing_macro_recall(proba, 3, priors=y_val.mean(axis=0))
    score = macro_recall(y_test, as_numpy(pred))
    assert score >= macro_recall(y_test, top)
    assert score == pytest.approx(macro_recall(y_test, optimum), abs=0.02)


@pytest.mark.parametrize("k", [0, 2])
def test_randomized_classifier_sparse_short_rows(k):
    proba = csr_matrix([[1, 0, 0], [0, 0, 0], [0.75, 0.4, 0.7], [0.3, 0.33, 0.2]])
    classifier = RandomizedWeightedClassifier(
        k, np.ones((1, 3)), np.full((1, 3), -0.5), np.ones(1)
    )
    pred = classifier.predict(proba, seed=2024)
    expected = [[1, 0, 0], [0, 0, 0], [1, 0, 1], [1, 1, 0] if k else [0, 0, 0]]
    assert pred.has_canonical_format
    np.testing.assert_array_equal(pred.toarray(), expected)


@pytest.mark.parametrize("search", ["uniform", "ternary"])
def test_minimizing_hamming_loss(search):
    proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    y = (proba > 0.5).astype(float)
    # Start with exactly the wrong prediction for each label.
    classifier, meta = find_classifier_using_fw(
        y,
        proba,
        hamming_loss,
        k=0,
        init_classifier=(-np.ones(2), np.full(2, 0.5)),
        alpha_search_algo=search,
        alpha_uniform_search_step=0.1,
        return_meta=True,
        seed=2024,
    )
    assert meta["utilities"][0] == pytest.approx(1.0)
    assert meta["utilities"][-1] < 0.001
    np.testing.assert_array_equal(classifier.predict(proba, seed=2024), y)
