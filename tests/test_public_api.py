import numpy as np
import pytest
from scipy.sparse import csr_matrix

import moli


@pytest.mark.parametrize("sparse", [False, True])
def test_decision_threshold_topk_and_all_labels(sparse):
    p = np.array([[.8, .2, .6], [.1, .9, .4]])
    x = csr_matrix(p) if sparse else p
    as_dense = lambda value: value.toarray() if sparse else value
    np.testing.assert_array_equal(as_dense(moli.predict(x)), [[1, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(as_dense(moli.predict(x, k=1)), [[1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(as_dense(moli.predict(x, k=3)), np.ones((2, 3)))
    np.testing.assert_array_equal(as_dense(moli.predict(x, weights=np.array([1., 0., 2.]),
                                                       threshold=.7)), [[1, 0, 1], [0, 0, 1]])


def test_sparse_candidates_and_canonicalization_do_not_mutate_input():
    p = csr_matrix((np.array([.2, .3, .7]), np.array([1, 1, 0]), np.array([0, 3])), shape=(1, 3))
    indices = p.indices.copy()
    data = p.data.copy()
    np.testing.assert_array_equal(moli.predict(p, k=2).toarray(), [[1, 1, 0]])
    np.testing.assert_array_equal(p.indices, indices)
    np.testing.assert_array_equal(p.data, data)
    with pytest.raises(ValueError, match="candidate"):
        moli.predict(p, k=3)
    explicit_zero = csr_matrix((np.array([0., .7]), np.array([0, 1]), np.array([0, 2])), shape=(1, 3))
    np.testing.assert_array_equal(moli.predict(explicit_zero, k=2).toarray(), [[1, 1, 0]])


def test_sparse_label_thresholds_are_indexed_by_label():
    p = csr_matrix([[.9, 0, .2], [0, .9, .4]])
    np.testing.assert_array_equal(moli.predict(p, threshold=np.array([.7, .7, .3])).toarray(),
                                  [[1, 0, 0], [0, 1, 1]])


@pytest.mark.parametrize("k", [0, -1, 4, 1.5, True])
def test_invalid_budget(k):
    with pytest.raises(ValueError, match="k must"):
        moli.predict(np.ones((1, 3)), k=k)


@pytest.mark.parametrize("p", [np.array([[np.nan]]), np.array([[1.1]]), np.ones(3), np.ones((0, 3))])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        moli.predict(p)


@pytest.mark.parametrize("sparse", [False, True])
def test_metrics_confusion_and_standard_fbeta(sparse):
    y = np.array([[1, 0], [1, 1], [1, 0], [0, 1.]])
    pred = np.array([[1, 0], [0, 1], [0, 0], [1, 1.]])
    if sparse:
        y, pred = csr_matrix(y), csr_matrix(pred)
    cm = moli.confusion_matrix(y, pred)
    for actual, expected in zip(cm, ([1, 2], [1, 0], [2, 0], [0, 2])):
        np.testing.assert_array_equal(actual, expected)
    assert moli.score(y, pred, "macro_f1") == pytest.approx(.7)
    assert moli.score(y, pred, "micro_f1") == pytest.approx(2 / 3)
    assert moli.fbeta(2).score(y, pred) == pytest.approx((5 / 14 + 1) / 2)
    np.testing.assert_allclose(moli.confusion_matrix(y, pred, normalize=True).tp, [1 / 4, 2 / 4])


def test_metrics_reject_invalid_labels():
    with pytest.raises(ValueError, match="binary"):
        moli.score(np.array([[.5, 1.]]), np.array([[0., 1.]]))
    with pytest.raises(ValueError, match="binary"):
        moli.score(np.array([[1., 1.]]), np.array([[.5, 1.]]))
    with pytest.raises(ValueError, match="Unknown metric"):
        moli.get_metric("f1")


def test_ratio_metric_custom_coefficients_and_gradient():
    import autograd
    import autograd.numpy as anp
    metric = moli.linear_fractional((np.array([2., 4.]), 0, 0, 0),
                                   (np.array([2., 4.]), np.array([1., 2.]), np.array([1., 2.]), 0))
    tp, fp, fn, tn = [anp.array(v) for v in ([1., 2.], [2., 1.], [0., 1.], [2., 3.])]
    assert metric(tp, fp, fn, tn) == pytest.approx(10 / 16)
    grad = autograd.grad(lambda t: metric(t, fp, fn, tn))(tp)
    np.testing.assert_allclose(grad, np.array([2., 4.]) * 6 / 256)
    with pytest.raises(ValueError):
        moli.LinearFractional((1, 2), (1, 2))


def test_torch_decisions_and_metrics():
    torch = pytest.importorskip("torch")
    p = torch.tensor([[.8, .2, .6], [.1, .9, .4]])
    pred = moli.predict(p, k=3)
    assert isinstance(pred, torch.Tensor)
    assert pred.device == p.device
    assert torch.all(pred == 1)
    pred = moli.predict(p)
    assert moli.score(pred, pred, "micro_f1") == pytest.approx(1)
