"""Online F-measure optimization."""

import numpy as np

from .._metric_info import _fbeta_ratio
from .base import OnlineClassifier


class OFO(OnlineClassifier):
    """Learn a threshold per label (macro F1) or one shared threshold (micro F1).

    The threshold is (initial_a + TP) / (initial_b + 2 TP + FP + FN).
    Micro F1 pools the numerators and denominators across labels. The
    initial counts apply per label in both cases.

    Args:
        metric: The F1 score to optimize. Macro and binary F1 use
            per-label thresholds. Micro F1 uses one shared threshold.
        k: Must be zero. OFO selects labels by threshold.
        initial_a: Nonnegative initial numerator count per label.
        initial_b: Positive initial denominator count per label.
        etu_variant: Use probabilities as fractional feedback in
            ``predict_update``.

    Returns:
        An OFO classifier that infers the label count on first use.
    """

    def __init__(
        self,
        metric,
        k=0,
        *,
        initial_a=1.0,
        initial_b=1.0,
        etu_variant=False,
    ):
        super().__init__(metric, k, initial_confusion_matrix=0, etu_variant=etu_variant)
        info = self.metric_info
        if k != 0:
            raise ValueError("OFO only supports k=0")
        if (
            info.average not in ("macro", "micro", "binary")
            or info.binary is None
            or info.fractional != _fbeta_ratio()
        ):
            raise ValueError("OFO requires macro or micro F1")
        if (
            not np.isfinite(initial_a)
            or initial_a < 0
            or not np.isfinite(initial_b)
            or initial_b <= 0
        ):
            raise ValueError("Expected finite initial_a >= 0 and initial_b > 0")
        self.initial_a = float(initial_a)
        self.initial_b = float(initial_b)
        self.micro = info.average == "micro"

    def _initialize(self):
        if self.micro:
            self.a = self.n_labels * self.initial_a
            self.b = self.n_labels * self.initial_b
        else:
            self.a = np.full(self.n_labels, self.initial_a)
            self.b = np.full(self.n_labels, self.initial_b)

    @property
    def thresholds(self):
        """Inspect the current thresholds after the first prediction or update.

        Returns:
            A NumPy vector with one threshold per label. For micro F1,
            every entry contains the same pooled threshold.
        """
        return np.broadcast_to(self.a / self.b, (self.n_labels,))

    def _gains(self, proba, indices):
        if self.micro:
            return proba - self.a / self.b
        return proba - self.a[indices] / self.b[indices]

    def _update(self, y_true, y_pred, indices):
        if self.micro:
            self.a += np.dot(y_true, y_pred)
            self.b += y_true.sum() + y_pred.sum()
        else:
            self.a[indices] += y_true * y_pred
            self.b[indices] += y_true + y_pred
