"""Online metric maximization by linearizing the current utility."""

import numpy as np

from ..batch.frank_wolfe import _metric_func_with_gradient_autograd
from ..metrics import coverage_on_conf_matrix
from .base import OnlineClassifier


class OMMA(OnlineClassifier):
    """Use the gradient of a differentiable metric as a weighted classifier.

    Args:
        metric: A differentiable MOLI score, a ``MetricInfo`` object, or an
            Autograd-compatible callable returning a scalar from TP, FP,
            FN and TN vectors.
        k: Number of labels with the highest gains to predict per example.
            Zero selects all candidates with nonnegative gain.
        initial_confusion_matrix: Initial counts per label, given as one
            nonnegative scalar or a tuple (TP, FP, FN, TN). Defaults to one
            count per entry.
        first_update_n: Number of examples to observe before using the
            gradient. During warm-up, select the k highest probabilities or
            use a threshold of 0.5 when k is zero.
        lazy_update: Compute weights on demand, using just the candidates
            of a sparse row for label-wise metrics. If false, recompute and
            cache all weights after each update.
        etu_variant: Use probabilities as fractional feedback in
            ``predict_update``.
        metric_kwargs: Additional keyword arguments for the metric.
        maximize: Maximize the score if true or minimize it if false.
            The metric supplies the default.
        skip_tn: Skip tracking true negatives. By default the metric
            determines whether they are needed.

    Returns:
        An OMMA classifier that infers the label count on first use.
    """

    def __init__(
        self,
        metric,
        k=0,
        *,
        initial_confusion_matrix=1.0,
        first_update_n=0,
        lazy_update=True,
        etu_variant=False,
        metric_kwargs=None,
        maximize=None,
        skip_tn=None,
    ):
        super().__init__(
            metric,
            k,
            initial_confusion_matrix=initial_confusion_matrix,
            etu_variant=etu_variant,
            metric_kwargs=metric_kwargs,
            maximize=maximize,
            skip_tn=skip_tn,
        )
        if not isinstance(first_update_n, (int, np.integer)) or first_update_n < 0:
            raise ValueError("first_update_n must be a nonnegative integer")
        self.first_update_n = first_update_n
        self.lazy_update = lazy_update
        if self.metric_info.on_conf_matrix is coverage_on_conf_matrix:
            raise ValueError("OMMA requires a differentiable metric")

    def _initialize(self):
        self._cached_weights = None if self.lazy_update else self._weights(slice(None))

    def _weights(self, indices):
        # The base class reverses gains for losses. Keep the warm-up
        # decision at p >= 0.5 in either optimization direction.
        sign = 1.0 if self.maximize else -1.0
        if self.n_seen < self.first_update_n or self.n == 0:
            return np.full_like(self.C.tp[indices], sign), np.full_like(
                self.C.tp[indices], -0.5 * sign
            )
        counts = (entry[indices] / self.n for entry in self.C)
        metric = self.metric_info.scalar_metric(indices, self.n_labels)
        _, tp, fp, fn, tn = _metric_func_with_gradient_autograd(metric, *counts)
        a, b = tp - fp - fn + tn, fp - tn
        # A singular gradient can occur for a label with no observations.
        valid = np.isfinite(a) & np.isfinite(b)
        return np.where(valid, a, sign), np.where(valid, b, -0.5 * sign)

    def _full_weights(self):
        if self._cached_weights is None:
            self._cached_weights = self._weights(slice(None))
        return self._cached_weights

    def _gains(self, proba, indices):
        if (
            self._cached_weights is None
            and not isinstance(indices, slice)
            and self.metric_info.average in ("macro", "binary", "sum")
        ):
            a, b = self._weights(indices)
        else:
            a, b = self._full_weights()
            a, b = a[indices], b[indices]
        return a * proba + b

    def _update(self, y_true, y_pred, indices):
        self._initialize()

    @property
    def thresholds(self):
        """Inspect the current thresholds after the first prediction or update.

        Returns:
            A NumPy vector of probabilities at which each label's gain is
            zero, with infinity for labels whose gain has zero slope.
        """
        a, b = self._full_weights()
        return np.divide(-b, a, out=np.full_like(a, np.inf), where=a != 0)
