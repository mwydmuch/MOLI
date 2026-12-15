"""How optimizers interpret a metric without changing its call signature."""

from dataclasses import dataclass, replace
from functools import partial
from inspect import signature
from typing import Callable

import numpy as np

from .types import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch


@dataclass(frozen=True)
class LinearFractional:
    """Coefficients of (numerator · C + a0) / (denominator · C + b0).

    Both tuples are in TP, FP, FN, TN order. Each coefficient can be a
    scalar or a vector of class weights. Numerical epsilons used only to
    prevent zero division during evaluation are omitted by default.
    """

    numerator: tuple
    denominator: tuple
    a0: float = 0.0
    b0: float = 0.0

    def __post_init__(self):
        if len(self.numerator) != 4 or len(self.denominator) != 4:
            raise ValueError("Both coefficient tuples must contain TP, FP, FN, TN")

    def coefficients(self, n_labels):
        """Expand scalars to views and check the shape of class-specific terms."""

        def vector(value):
            array = np.asarray(value, dtype=float)
            if array.shape not in ((), (n_labels,)):
                raise ValueError(
                    f"Expected scalar coefficients or shape ({n_labels},), got {array.shape}"
                )
            return np.broadcast_to(array, (n_labels,))

        return tuple(vector(c) for c in self.numerator), tuple(
            vector(c) for c in self.denominator
        )


@dataclass(frozen=True)
class MetricInfo:
    """Information shared by batch and streaming optimizers.

    A plain custom callable operates on four confusion entries and is
    maximized by default. Supply this object to describe a loss, a separable
    objective with a binary component, or a ratio for SOLO.
    """

    on_conf_matrix: Callable
    average: str | None = None
    binary: Callable | None = None
    skip_tn: bool = False
    maximize: bool = True
    fractional: LinearFractional | None = None

    def scalar_metric(self, indices=slice(None), width=None):
        """Use the macro average when a per-label score needs a scalar objective."""
        metric = _for_labels(self.on_conf_matrix, indices, width)
        if self.average == "binary":
            return lambda tp, fp, fn, tn: metric(tp, fp, fn, tn).mean()
        return metric


def _describe(*, average=None, binary=None, **options):
    """Attach metadata to a confusion-matrix function at definition time."""

    def decorate(func):
        component = func if average == "binary" else binary
        func.metric_info = MetricInfo(func, average, component, **options)
        return func

    return decorate


def _average_metric(func, binary, average):
    info = get_metric_info(binary)
    func.metric_info = replace(
        info, on_conf_matrix=func, average=average, binary=binary
    )


def get_metric_info(metric, metric_kwargs=None, *, k=None) -> MetricInfo:
    """Resolve a MOLI score, confusion metric, keyword partial or MetricInfo.

    Bind optional parameters once, including the corresponding coefficients
    for linear-fractional objectives. Custom callables retain their original
    four-argument confusion-matrix convention.
    """
    if isinstance(metric, partial):
        if metric.args:
            raise ValueError("Bind metric parameters by keyword")
        return get_metric_info(
            metric.func, {**metric.keywords, **(metric_kwargs or {})}, k=k
        )

    if isinstance(metric, MetricInfo):
        info = metric
    elif callable(metric):
        info = getattr(metric, "metric_info", MetricInfo(metric))
    else:
        raise TypeError("metric must be a callable or MetricInfo")

    if info.average == "multiclass" and k is not None and k != 1:
        raise ValueError("Multiclass metrics require k=1")
    if info.average == "instance":
        raise ValueError("Instance metrics cannot be optimized from label counts")

    kwargs = dict(metric_kwargs or {})
    if k is not None or kwargs:
        sig = signature(info.on_conf_matrix)
        if "k" in sig.parameters and k is not None:
            if k <= 0 or kwargs.setdefault("k", k) != k:
                raise ValueError("A metric at k requires a matching positive k")
        try:
            sig.bind(None, None, None, None, **kwargs)
        except TypeError as error:
            raise ValueError(f"Invalid metric arguments: {error}") from error
    ratio = info.fractional
    if ratio is not None and kwargs:
        if "beta" in kwargs:
            beta = kwargs["beta"]
            if not np.isfinite(beta) or beta <= 0:
                raise ValueError("beta must be positive and finite")
            ratio = _fbeta_ratio(beta)
        if "class_weights" in kwargs:
            weights = _validate_weights(kwargs["class_weights"])
            ratio = replace(
                ratio,
                numerator=tuple(w * weights for w in ratio.numerator),
                denominator=tuple(w * weights for w in ratio.denominator),
            )
        if "epsilon" in kwargs:
            ratio = replace(ratio, b0=kwargs["epsilon"])

    if not kwargs:
        return info
    return replace(
        info,
        on_conf_matrix=partial(info.on_conf_matrix, **kwargs),
        binary=partial(info.binary, **kwargs) if info.binary is not None else None,
        fractional=ratio,
    )


def _for_labels(metric, indices, width):
    """Align a bound label vector with a sparse row's candidate indices."""
    if not isinstance(metric, partial) or isinstance(indices, slice):
        return metric
    kwargs = {
        name: value[indices]
        for name, value in metric.keywords.items()
        if getattr(value, "shape", None) == (width,)
    }
    return partial(metric, **kwargs) if kwargs else metric


def _fbeta_ratio(beta=1.0):
    c = 1.0 + beta**2
    return LinearFractional((c, 0, 0, 0), (c, 1, beta**2, 0))


def _validate_weights(weights):
    if TORCH_AVAILABLE and isinstance(weights, torch.Tensor):
        weights = weights.detach().cpu().numpy()
    weights = np.asarray(weights)
    if weights.ndim != 1:
        raise ValueError("class_weights must be a one-dimensional array")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("class_weights must be finite and non-negative")
    return weights
