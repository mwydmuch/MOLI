"""Online greedy maximization of the next expected utility."""

import numpy as np

from .._metric_info import _for_labels
from ..batch.block_coordinate import _calculate_binary_gains
from .base import OnlineClassifier


class Greedy(OnlineClassifier):
    """Choose labels by comparing positive and negative one-step utilities.

    Args:
        metric: A MOLI macro score, a binary confusion-matrix callable
            returning one value per label, or a corresponding ``MetricInfo``.
            With ``k=1``, a pooled linear-fractional score is also supported.
        k: Number of labels with the highest gains to predict per example.
            Zero selects all candidates with nonnegative gain.
        initial_confusion_matrix: Initial counts per label, given as one
            nonnegative scalar or a tuple (TP, FP, FN, TN). Defaults to one
            count per entry.
        etu_variant: Use probabilities as fractional feedback in
            ``predict_update``.
        metric_kwargs: Additional keyword arguments for the metric.
        maximize: Maximize the score if true or minimize it if false.
            The metric supplies the default.
        skip_tn: Skip tracking true negatives. By default the metric
            determines whether they are needed.

    Returns:
        A Greedy classifier that infers the label count on first use.
    """

    def __init__(
        self,
        metric,
        k=0,
        *,
        initial_confusion_matrix=1.0,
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
        if (
            self.metric_info.average == "multiclass"
            or self.metric_info.average == "micro"
            and (self.metric_info.fractional is None or k != 1)
        ):
            raise ValueError(
                "Greedy requires a label-wise metric or a pooled ratio with k=1"
            )

    def _initialize(self):
        if self.metric_info.average == "micro":
            self._A, self._B = self.metric_info.fractional.coefficients(self.n_labels)

    def _gains(self, proba, indices):
        if self.metric_info.average == "micro":
            return self._pooled_gains(proba, indices)

        tp, fp, fn, tn = (entry[indices] for entry in self.C)
        n = self.n + 1
        gains = _calculate_binary_gains(
            _for_labels(
                self.metric_info.binary or self.metric_info.on_conf_matrix,
                indices,
                self.n_labels,
            ),
            (tp + proba) / n,
            (fp + 1 - proba) / n,
            fn / n,
            tn / n,
            tp / n,
            fp / n,
            (fn + proba) / n,
            (tn + 1 - proba) / n,
        )
        if np.shape(gains) != proba.shape:
            raise ValueError("A Greedy binary metric must return one value per label")
        return gains

    def _pooled_gains(self, proba, indices):
        def candidates(coefficients, offset):
            # Start from predicting no positives, then flip each candidate.
            tp, fp, fn, tn = coefficients
            base = sum(np.dot(c, v) for c, v in zip((tp, fp, fn, tn), self.C))
            base += tn.sum() + np.dot(fn[indices] - tn[indices], proba)
            delta = (tp[indices] - fn[indices]) * proba
            delta += (fp[indices] - tn[indices]) * (1 - proba)
            return base + delta + (self.n + 1) * offset

        ratio = self.metric_info.fractional
        numerator = candidates(self._A, ratio.a0)
        denominator = candidates(self._B, ratio.b0)
        return np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0
        )
