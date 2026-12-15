"""Stochastic Online Linear-fractional Optimization (SOLO)."""

import numpy as np

from ..metrics import macro_f1_score
from .base import OnlineClassifier


class SOLO(OnlineClassifier):
    """Track a linear-fractional metric's optimal value online.

    The metric supplies the coefficients of N / D, for example F1,
    F-beta, Jaccard, precision or recall. A custom objective can supply
    these through ``MetricInfo(fractional=LinearFractional(...), ...)``.
    After observing a prediction's confusion matrix Δ, SOLO adds
    ``alpha * (N(Δ) - lambda_ * D(Δ))`` to ``lambda_`` and projects it
    onto the requested interval.

    Micro and pooled metrics use one scalar estimate. Macro metrics use
    one estimate per label. For macro top-k, a heuristic divides each
    gain by the estimated denominator raised to ``denom_power`` (set to
    zero to disable it). The denominator uses rates by default, with
    ``denom_smooth`` added before flooring at ``denom_eps``.

    The step size is ``alpha0 / (alpha_t_multiplier * (t + alpha_offset))**alpha_exp``.
    By default t counts examples (``stepsize_mode="global"``), except for
    unconstrained macro metrics, where it counts updates per label
    (``"per_label"``). For objectives with no true-negative term or constants,
    those counts advance only when the label or its prediction is nonzero,
    for dense and CSR input alike.

    Set ``first_update_n`` to delay learning until a given example (starting
    at 1). Set ``phi_clip`` to cap the residual's magnitude before scaling.
    """

    def __init__(
        self,
        metric=macro_f1_score,
        k=0,
        *,
        lambda0=0.5,
        lambda_min=0.0,
        lambda_max=1.0,
        alpha0=0.5,
        alpha_exp=0.5,
        alpha_offset=1.0,
        alpha_t_multiplier=1.0,
        stepsize_mode=None,
        phi_clip=None,
        first_update_n=0,
        denom_use_rates=True,
        denom_eps=1e-8,
        denom_power=1.0,
        denom_smooth=0.0,
        initial_confusion_matrix=1.0,
        etu_variant=False,
        metric_kwargs=None,
    ):
        super().__init__(
            metric,
            k,
            initial_confusion_matrix=initial_confusion_matrix,
            etu_variant=etu_variant,
            metric_kwargs=metric_kwargs,
        )
        self._fraction = self.metric_info.fractional
        if self._fraction is None:
            raise ValueError("SOLO requires a linear-fractional metric")
        self._macro = self.metric_info.average in ("macro", "binary")
        if stepsize_mode is None:
            stepsize_mode = "per_label" if self._macro and k == 0 else "global"
        if stepsize_mode not in ("global", "per_label"):
            raise ValueError("stepsize_mode must be 'global' or 'per_label'")
        if stepsize_mode == "per_label" and not self._macro:
            raise ValueError("A pooled objective requires a global step size")
        if not lambda_min <= lambda_max or not np.isfinite(lambda0):
            raise ValueError("Provide ordered lambda bounds and a finite lambda0")
        schedule = (alpha0, alpha_exp, alpha_offset, alpha_t_multiplier)
        if (
            not np.isfinite(schedule).all()
            or min(schedule) < 0
            or alpha_t_multiplier == 0
        ):
            raise ValueError("Invalid SOLO step size schedule")
        if not isinstance(first_update_n, (int, np.integer)) or first_update_n < 0:
            raise ValueError("first_update_n must be a non-negative integer")
        if phi_clip is not None and (not np.isfinite(phi_clip) or phi_clip <= 0):
            raise ValueError("phi_clip must be positive")
        normalization = (denom_eps, denom_power, denom_smooth)
        if not np.isfinite(normalization).all() or denom_eps <= 0:
            raise ValueError("Denominator settings must be finite with denom_eps > 0")

        self.lambda0 = float(np.clip(lambda0, lambda_min, lambda_max))
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.alpha0 = alpha0
        self.alpha_exp = alpha_exp
        self.alpha_offset = alpha_offset
        self.alpha_t_multiplier = alpha_t_multiplier
        self.stepsize_mode = stepsize_mode
        self.phi_clip = phi_clip
        self.first_update_n = first_update_n
        self.denom_use_rates = denom_use_rates
        self.denom_eps = denom_eps
        self.denom_power = denom_power
        self.denom_smooth = denom_smooth

        # A true negative may contribute even for labels absent from a CSR row.
        f = self._fraction
        self._active_only = not (
            np.any(f.numerator[3])
            or np.any(f.denominator[3])
            or (self._macro and (f.a0 or f.b0))
        )
        if not self._active_only:
            self.skip_tn = False

    def _initialize(self):
        self._A, self._B = self._fraction.coefficients(self.n_labels)
        self.lambda_ = (
            np.full(self.n_labels, self.lambda0) if self._macro else self.lambda0
        )
        if self.stepsize_mode == "per_label":
            self._counts = np.zeros(self.n_labels, dtype=np.int64)

    def _weights(self, indices):
        lam = self.lambda_[indices] if self._macro else self.lambda_
        tp, fp, fn, tn = (
            a[indices] - lam * b[indices] for a, b in zip(self._A, self._B)
        )
        return tp - fp - fn + tn, fp - tn

    @property
    def thresholds(self):
        """Return the probability where each label's current gain is zero."""
        a, b = self._weights(slice(None))
        return np.divide(-b, a, out=np.full_like(a, np.inf), where=a != 0)

    @staticmethod
    def _dot(coefficients, confusion, indices):
        return sum(c[indices] * value for c, value in zip(coefficients, confusion))

    def _gains(self, proba, indices):
        a, b = self._weights(indices)
        gains = a * proba + b
        if self._macro and self.k > 0 and self.denom_power != 0:
            counts = (c[indices] for c in self.C)
            denom = self._dot(self._B, counts, indices)
            if self.denom_use_rates:
                denom /= max(self.n, 1.0)
            denom += self._fraction.b0 + self.denom_smooth
            gains /= np.maximum(denom, self.denom_eps) ** self.denom_power
        return gains

    def _update(self, y_true, y_pred, indices):
        if self.n_seen < self.first_update_n:
            return

        tp = y_true * y_pred
        delta = (tp, y_pred - tp, y_true - tp, (1 - y_true) * (1 - y_pred))
        numerator = self._dot(self._A, delta, indices)
        denominator = self._dot(self._B, delta, indices)
        if not self._macro:
            numerator = numerator.sum()
            denominator = denominator.sum()
        lam = self.lambda_[indices] if self._macro else self.lambda_
        phi = (numerator + self._fraction.a0) - lam * (denominator + self._fraction.b0)
        if self.phi_clip is not None:
            phi = np.clip(phi, -self.phi_clip, self.phi_clip)

        t = self.n_seen
        if self.stepsize_mode == "per_label":
            self._counts[indices] += (
                (y_true != 0) | (y_pred != 0) if self._active_only else 1
            )
            # An untouched label has zero residual and no step to take.
            t = np.maximum(self._counts[indices], 1)
        scale = self.alpha_t_multiplier * (t + self.alpha_offset)
        step = self.alpha0 / scale**self.alpha_exp
        value = np.clip(lam + step * phi, self.lambda_min, self.lambda_max)
        if self._macro:
            self.lambda_[indices] = value
        else:
            self.lambda_ = float(value)
