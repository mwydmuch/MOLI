from dataclasses import replace
from math import log
from typing import Callable, Union

import autograd.numpy as anp
import numpy as np
from scipy.sparse import issparse

from ._metric_info import (
    LinearFractional,
    MetricInfo,
    _average_metric,
    _describe,
    _fbeta_ratio,
    _validate_weights,
    get_metric_info,
)
from .confusion_matrix import calculate_confusion_matrix
from .types import TORCH_AVAILABLE, DenseMatrix, Matrix, Number
from .utils import add_kwargs_to_signature

if TORCH_AVAILABLE:
    import torch


########################################################################################
# Helper functions
########################################################################################


def check_if_y_pred_at_k(y_pred: Matrix, k: int) -> bool:
    """
    Checks if y_pred is a binary matrix with exactly k positive labels per instance.

    Args:
        y_pred: The binary labels matrix.
        k: Number of positive labels required per instance.

    Returns:
        True if y_pred is a binary matrix with exactly k positive labels per instance.
    """

    values = y_pred.data if issparse(y_pred) else y_pred
    if ((values != 0) & (values != 1)).any():
        return False
    return bool(k > 0 and (y_pred.sum(axis=1) == k).all())


def make_macro_metric_on_conf_matrix(binary_metric: Callable, name: str) -> Callable:
    """
    This is a factory function to create a macro-averaged metric
    from a binary metric defined on confusion matrix: binary_metric(tp, fp, fn, tn, **kwargs).

    Args:
        binary_metric: binary metric defined on confusion matrix
        name: name of the metric to be used in the docstring

    Returns:
        The function calculating the macro-averaged metric defined on a confusion matrix.
    """

    def macro_metric_on_conf_matrix(
        tp: DenseMatrix,
        fp: DenseMatrix,
        fn: DenseMatrix,
        tn: DenseMatrix,
        **kwargs,
    ) -> Number:
        return binary_metric(tp, fp, fn, tn, **kwargs).mean()

    macro_metric_on_conf_matrix.__doc__ = f"""
    Calculates macro-averaged {name} from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    See :func:`{binary_metric.__name__}` for definition.
    """

    _average_metric(macro_metric_on_conf_matrix, binary_metric, "macro")
    return add_kwargs_to_signature(
        macro_metric_on_conf_matrix, binary_metric, skip_positional=4
    )


def make_micro_metric_on_conf_matrix(
    binary_metric: Callable, metric_name: str
) -> Callable:
    """
    This is a factory function to create a micro-averaged metric
    from a binary metric defined on confusion matrix: binary_metric(tp, fp, fn, tn, **kwargs).

    Args:
        binary_metric: binary metric defined on confusion matrix
        name: name of the metric to be used in the docstring

    Returns:
        The function calculating the micro-averaged metric defined on a confusion matrix.
    """

    def micro_metric_on_conf_matrix(
        tp: DenseMatrix,
        fp: DenseMatrix,
        fn: DenseMatrix,
        tn: DenseMatrix,
        **kwargs,
    ) -> Number:
        return binary_metric(tp.sum(), fp.sum(), fn.sum(), tn.sum(), **kwargs)

    micro_metric_on_conf_matrix.__doc__ = f"""
    Calculates micro-averaged {metric_name} from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    See :func:`{binary_metric.__name__}` for definition.
    """

    _average_metric(micro_metric_on_conf_matrix, binary_metric, "micro")
    return add_kwargs_to_signature(
        micro_metric_on_conf_matrix, binary_metric, skip_positional=4
    )


def make_metric_on_y_true_and_y_pred(
    metric_on_conf_matrix: Callable, metric_name: str, skip_tn: bool | None = None
) -> Callable:
    """
    This is a factory function to create
    a metric calculated on true and predicted labels: metric(y_true, y_pred, **kwargs)
    from metric calculated on confusion matrix: metric(tp, fp, fn, tn, **kwargs).

    Args:
        metric_on_conf_matrix: metric calculated on confusion matrix
        metric_name: name of the metric to be used in the docstring
        skip_tn: whether to skip true negatives

    Returns:
        Function calculating the metric calculated on true and predicted labels
    """

    info = get_metric_info(metric_on_conf_matrix)
    if skip_tn is None:
        skip_tn = info.skip_tn

    def metric_on_y_true_and_y_pred(
        y_true: Matrix,
        y_pred: Matrix,
        **kwargs,
    ) -> Number:
        C = calculate_confusion_matrix(
            y_true, y_pred, normalize=True, skip_tn=skip_tn, axis=0
        )
        return metric_on_conf_matrix(*C, **kwargs)

    metric_on_y_true_and_y_pred.__doc__ = f"""
    Calculates {metric_name} metric from the given true and predicted labels.

    See :func:`{metric_on_conf_matrix.__name__}` for definition.
    """

    metric_on_y_true_and_y_pred.metric_info = replace(info, skip_tn=skip_tn)
    return add_kwargs_to_signature(
        metric_on_y_true_and_y_pred, metric_on_conf_matrix, skip_positional=4
    )


def make_instance_metric_on_y_true_and_y_pred(
    binary_metric: Callable, metric_name: str, skip_tn: bool = False
) -> Callable:
    """
    This is a factory function to create
    an instance-wise metric calculated on true and predicted labels: metric(y_true, y_pred, **kwargs)
    from a binary metric defined on confusion matrix: binary_metric(tp, fp, fn, tn, **kwargs).

    Args:
        binary_metric: binary metric defined on confusion matrix
        metric_name: name of the metric to be used in the docstring

    Returns:
        Function calculating the metric on true and predicted labels
    """

    def instance_metric_on_y_true_and_y_pred(
        y_true: Matrix,
        y_pred: Matrix,
        **kwargs,
    ) -> DenseMatrix:
        instance_C = calculate_confusion_matrix(
            y_true, y_pred, normalize=False, skip_tn=skip_tn, axis=1
        )
        return binary_metric(*instance_C, **kwargs).mean()

    _average_metric(instance_metric_on_y_true_and_y_pred, binary_metric, "instance")
    instance_metric_on_y_true_and_y_pred.__doc__ = f"""
    Calculates instance-averaged {metric_name} metric from the given true and predicted labels.

    See :func:`{binary_metric.__name__}` for definition.
    """

    return add_kwargs_to_signature(
        instance_metric_on_y_true_and_y_pred, binary_metric, skip_positional=4
    )


def make_tail_instance_metric_on_y_true_and_y_pred(
    binary_metric: Callable, metric_name: str, skip_tn: bool = False
) -> Callable:
    """
    This is a factory function to create
    a tail instance-wise metric calculated on true and predicted labels: metric(y_true, y_pred, **kwargs)
    from a binary metric defined on confusion matrix: binary_metric(tp, fp, fn, tn, **kwargs).

    Args:
        binary_metric: binary metric defined on confusion matrix
        metric_name: name of the metric to be used in the docstring
        skip_tn: whether to skip true negatives

    Returns:
        Function calculating the tail instance-wise metric on true and predicted labels
    """

    def tail_instance_metric_on_y_true_and_y_pred(
        y_true: Matrix,
        y_pred: Matrix,
        priors: DenseMatrix,
        percentile: float = 0.5,
        **kwargs,
    ) -> DenseMatrix:
        y_true = _tail_labels(y_true, priors, percentile, smallest=True)
        instance_C = calculate_confusion_matrix(
            y_true, y_pred, normalize=False, skip_tn=skip_tn, axis=1
        )
        return binary_metric(*instance_C, **kwargs).mean()

    _average_metric(
        tail_instance_metric_on_y_true_and_y_pred, binary_metric, "instance"
    )
    tail_instance_metric_on_y_true_and_y_pred.__doc__ = f"""
    Calculates tail instance-averaged {metric_name} metric from the given true and predicted labels.
    Labels above provided frequency percentile are ignored when calculating the metric.

    See :func:`{binary_metric.__name__}` for definition.
    """

    return add_kwargs_to_signature(
        tail_instance_metric_on_y_true_and_y_pred, binary_metric, skip_positional=4
    )


########################################################################################
# Tail instance-wise metrics
########################################################################################


def _tail_labels(y_true, weights, percentile, smallest=False):
    if TORCH_AVAILABLE and isinstance(weights, torch.Tensor):
        weights = weights.detach().cpu().numpy()
    weights = np.asarray(weights)
    cutoff = np.percentile(weights, percentile * 100)
    mask = weights <= cutoff if smallest else weights >= cutoff
    if issparse(y_true):
        return y_true.multiply(mask).tocsr()
    if TORCH_AVAILABLE and isinstance(y_true, torch.Tensor):
        mask = torch.as_tensor(mask, device=y_true.device)
    return y_true * mask


def instance_tail_metric(
    y_true: Matrix,
    y_pred: Matrix,
    metric_on_conf_matrix_func: Callable,
    k: int,
    w: DenseMatrix,
    percentile: float = 0.5,
    epsilon: float = 1e-9,
):
    y_true = _tail_labels(y_true, w, percentile)
    instance_C = calculate_confusion_matrix(
        y_true, y_pred, normalize=False, skip_tn=True, axis=1
    )

    return metric_on_conf_matrix_func(*instance_C, epsilon=epsilon).mean()


def instance_tail_recall_at_k(
    y_true: Matrix,
    y_pred: Matrix,
    k: int,
    w: DenseMatrix,
    percentile: float = 0.5,
    epsilon: float = 1e-9,
):
    return instance_tail_metric(
        y_true, y_pred, binary_recall_on_conf_matrix, k, w, percentile, epsilon
    )


########################################################################################
# Label counts / priors / propensities
########################################################################################


def label_counts(y: Matrix) -> DenseMatrix:
    """
    Counts number of occurrences of each label.

    Args:
        y: The binary labels matrix.

    Returns:
        An vector the count of label occurrences.
    """
    if len(y.shape) > 2:
        raise ValueError("y must be a binary matrix")

    counts = y.sum(axis=0)

    return np.asarray(counts).ravel() if issparse(y) else counts


def label_priors(y: Matrix) -> DenseMatrix:
    """
    Calculates prior probablity of each label.

    Args:
        y: The binary labels matrix.

    Returns:
        An vector the label priors.
    """
    counts = label_counts(y)
    priors = counts / y.shape[0]

    return priors


def inverse_label_priors(y: Matrix) -> DenseMatrix:
    """
    Calculates inverse of prior probablity of each label.

    Args:
        y: The binary labels matrix.

    Returns:
        An vector the inverse label priors.
    """
    return 1.0 / label_priors(y)


def jpv_propensities(y: Matrix, a: float = 0.55, b: float = 1.5) -> DenseMatrix:
    """
    Calculates propensity of labels using an empirical model proposed in Jain et al. 2016.
    Propensity :math:`p_j` of label :math:`j` is calculated as:

    .. math::

        c = (\\log n - 1)(b + 1)^a \\,, \\
        p_j = \\frac{1}{1 + c(n_l + b)^{-a}} \\,,

    where :math:`n` is total number of data points, :math:`n_j` is total number of data points for
    and :math:`a` and :math:`b` are dataset specific parameters.

    Args:
        y: The binary labels matrix.
        a: A dataset specific parameter, typical values:
            - 0.5: ``WikiLSHTC-325K`` and ``WikipediaLarge-500K``
            - 0.6: ``Amazon-670K`` and ``Amazon-3M``
            - 0.55: otherwise
        b: Dataset specific parameter, typical values:
            - 0.4: ``WikiLSHTC-325K`` and ``WikipediaLarge-500K``
            - 2.6: ``Amazon-670K`` and ``Amazon-3M``
            - 1.5: otherwise

    Returns:
        An vector the label propensities.
    """
    return 1.0 / jpv_inverse_propensities(y, a, b)


def jpv_inverse_propensities(y: Matrix, a: float = 0.55, b: float = 1.5) -> DenseMatrix:
    """
    Calculate inverse propensities of labels an empirical model proposed in Jain et al. 2016.
    Inverse propensity :math:`q_j` of label :math:`j` is calculated as:

    .. math::

        c = (\\log n - 1)(b + 1)^a \\,, \\
        q_j = 1 + c(n_j + b)^{-A} \\,,

    where :math:`n` is total number of data points, :math:`n_j` is total number of data points for
    and :math:`a` and :math:`b` are dataset specific parameters.

    Args:
        y: The binary labels matrix.
        a: A dataset specific parameter, typical values:
            - 0.5: ``WikiLSHTC-325K`` and ``WikipediaLarge-500K``
            - 0.6: ``Amazon-670K`` and ``Amazon-3M``
            - 0.55: otherwise
        b: Dataset specific parameter, typical values:
            - 0.4: ``WikiLSHTC-325K`` and ``WikipediaLarge-500K``
            - 2.6: ``Amazon-670K`` and ``Amazon-3M``
            - 1.5: otherwise

    Returns:
        An vector the inverse label propensities.
    """
    n = y.shape[0]
    counts = label_counts(y)
    C = (log(n) - 1) * (b + 1) ** a
    inv_ps = 1 + C * (counts + b) ** -a
    return inv_ps


########################################################################################
# Accuracy / 0-1 loss / Hamming score / loss
########################################################################################


@_describe(average="binary")
def binary_accuracy_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix],
    normalize: bool = True,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates binary accuracy from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    .. math::
        \text{accuracy} = \frac{TP + TN}{TP + FP + FN + TN}

    If normalize is False, returns the sum of true positives and true negatives.
    """
    acc = tp + tn
    if normalize:
        acc = acc / (tp + fp + fn + tn)
    return acc


@_describe(average="binary", maximize=False)
def binary_0_1_loss_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix],
    normalize: bool = True,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates binary 0/1 from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    .. math::
        \text{accuracy} = \frac{FP + FN}{TP + FP + FN + TN}

    If normalize is False, returns the sum of false positives and false negatives.
    """
    loss = fp + fn
    if normalize:
        loss = loss / (tp + fp + fn + tn)
    return loss


@_describe(average="macro", binary=binary_accuracy_on_conf_matrix)
def hamming_score_on_conf_matrix(
    tp: DenseMatrix,
    fp: DenseMatrix,
    fn: DenseMatrix,
    tn: DenseMatrix,
    normalize: bool = True,
) -> Number:
    """
    Calculates Hamming score from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Hamming score is the fraction of correctly predicted labels.
    If normalize is False, returns the mean of true positives and true negatives across all labels.
    """
    return binary_accuracy_on_conf_matrix(tp, fp, fn, tn, normalize=normalize).mean()


@_describe(average="macro", binary=binary_0_1_loss_on_conf_matrix, maximize=False)
def hamming_loss_on_conf_matrix(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
    normalize: bool = True,
) -> Number:
    """
    Calculates Hamming loss from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Hamming loss is the fraction of labels that are incorrectly predicted.
    If normalize is False, returns the mean of false positives and false negatives across all labels.
    """
    return binary_0_1_loss_on_conf_matrix(tp, fp, fn, tn, normalize=normalize).mean()


binary_accuracy = make_metric_on_y_true_and_y_pred(
    binary_accuracy_on_conf_matrix, "accuracy"
)
binary_0_1_loss = make_metric_on_y_true_and_y_pred(
    binary_0_1_loss_on_conf_matrix, "0/1 loss"
)
hamming_score = make_metric_on_y_true_and_y_pred(
    hamming_score_on_conf_matrix, "Hamming score"
)
hamming_loss = make_metric_on_y_true_and_y_pred(
    hamming_loss_on_conf_matrix, "Hamming loss"
)


########################################################################################
# Precision at k
########################################################################################


@_describe(average="binary", skip_tn=True)
def binary_precision_at_k_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix, None],
    fn: Union[Number, DenseMatrix, None],
    tn: Union[Number, DenseMatrix, None],
    k: int,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates binary precision at k based on the given entries of normalized confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    .. math::
        \text{precision@k} = \frac{TP}{k}

    where :math:`k` is the number of positive labels per instance.
    """
    return tp / k


@_describe(skip_tn=True, binary=binary_precision_at_k_on_conf_matrix, average="sum")
def precision_at_k_on_conf_matrix(
    tp: DenseMatrix,
    fp: Union[DenseMatrix, None],
    fn: Union[DenseMatrix, None],
    tn: Union[DenseMatrix, None],
    k: int,
) -> Number:
    """
    Calculates precision at k from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.
    """
    return binary_precision_at_k_on_conf_matrix(tp, fp, fn, tn, k).sum()


precision_at_k = make_metric_on_y_true_and_y_pred(
    precision_at_k_on_conf_matrix, "precision at k"
)


########################################################################################
# Weighted precision at k
########################################################################################


@_describe(average="binary", skip_tn=True)
def binary_weighted_precision_at_k_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix, None],
    fn: Union[Number, DenseMatrix, None],
    tn: Union[Number, DenseMatrix, None],
    k: int,
    w: Union[Number, DenseMatrix],
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates binary weighted precision at k based on the given entries of normalized confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    .. math::
        \text{weighted-precision@k} = \frac{w \odot TP}{k}

    where :math:`k` is the number of positive labels per instance.
    """
    if TORCH_AVAILABLE and isinstance(tp, torch.Tensor):
        w = torch.as_tensor(w, device=tp.device)
    return tp * w / k


@_describe(
    skip_tn=True, binary=binary_weighted_precision_at_k_on_conf_matrix, average="sum"
)
def weighted_precision_at_k_on_conf_matrix(
    tp: DenseMatrix,
    fp: Union[DenseMatrix, None],
    fn: Union[DenseMatrix, None],
    tn: Union[DenseMatrix, None],
    k: int,
    w: DenseMatrix,
) -> Number:
    """
    Calculates weighted precision at k from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.
    """
    return binary_weighted_precision_at_k_on_conf_matrix(tp, fp, fn, tn, k, w).sum()


weighted_precision_at_k = make_metric_on_y_true_and_y_pred(
    weighted_precision_at_k_on_conf_matrix, "weighted precision at k"
)


########################################################################################
# Precision
########################################################################################


@_describe(
    average="binary",
    skip_tn=True,
    fractional=LinearFractional((1, 0, 0, 0), (1, 1, 0, 0)),
)
def binary_precision_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix, None],
    tn: Union[Number, DenseMatrix, None],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates binary precision
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Precision is the fraction of predicted positives that are actually positive.

    .. math::
        \text{precision} = \frac{TP}{TP + FP + \epsilon}

    where :math:`\epsilon` is a very small number to avoid division by zero.
    """
    # return (tp + epsilon) / (tp + fp + epsilon)
    return tp / (tp + fp + epsilon)


macro_precision_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_precision_on_conf_matrix, "precision"
)
micro_precision_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_precision_on_conf_matrix, "precision"
)
binary_precision = make_metric_on_y_true_and_y_pred(
    binary_precision_on_conf_matrix, "binary precision"
)
macro_precision = make_metric_on_y_true_and_y_pred(
    macro_precision_on_conf_matrix, "macro-averaged precision"
)
micro_precision = make_metric_on_y_true_and_y_pred(
    micro_precision_on_conf_matrix, "micro-averaged precision"
)
instance_precision = make_instance_metric_on_y_true_and_y_pred(
    binary_precision_on_conf_matrix, "precision", skip_tn=True
)


########################################################################################
# Recall
########################################################################################


@_describe(
    average="binary",
    skip_tn=True,
    fractional=LinearFractional((1, 0, 0, 0), (1, 0, 1, 0)),
)
def binary_recall_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix, None],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix, None],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates binary recall
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Recall is the fraction of positives that were correctly predicted.

    .. math::
        \text{recall} = \frac{TP}{TP + FN + \epsilon}

    where :math:`\epsilon` is a very small number to avoid division by zero.
    """
    return tp / (tp + fn + epsilon)


macro_recall_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_recall_on_conf_matrix, "recall"
)
micro_recall_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_recall_on_conf_matrix, "recall"
)
binary_recall = make_metric_on_y_true_and_y_pred(
    binary_recall_on_conf_matrix, "binary recall"
)
macro_recall = make_metric_on_y_true_and_y_pred(
    macro_recall_on_conf_matrix, "macro-averaged recall"
)
micro_recall = make_metric_on_y_true_and_y_pred(
    micro_recall_on_conf_matrix, "micro-averaged recall"
)
instance_recall = make_instance_metric_on_y_true_and_y_pred(
    binary_recall_on_conf_matrix, "recall", skip_tn=True
)
tail_recall = make_tail_instance_metric_on_y_true_and_y_pred(
    binary_recall_on_conf_matrix, "tail recall", skip_tn=True
)


########################################################################################
# F-score
########################################################################################


@_describe(average="binary", skip_tn=True, fractional=_fbeta_ratio())
def binary_fbeta_score_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix, None],
    beta: float = 1.0,
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Compute the binary F-beta score.
    from the given true positives, false positives, false negatives and true negatives.

    The F-beta score is the weighted harmonic mean of precision and recall.

    .. math::
        F_\beta = (1 + \beta^2) \cdot \frac{TP}{\beta^2 \cdot (TP + FN) + TP + FP + \epsilon}

    where :math:`\epsilon` is a very small number to avoid division by zero.
    """
    return (1 + beta**2) * tp / (beta**2 * (tp + fn) + tp + fp + epsilon)


@_describe(average="binary", skip_tn=True, fractional=_fbeta_ratio())
def binary_f1_score_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix, None],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    """
    Calculates binary F1 score, also known as balanced F-score or F-measure
    from the given true positives, false positives, false negatives and true negatives.
    This is an alias for :func:`binary_fbeta_score_on_conf_matrix` with beta=1.0.
    """
    return binary_fbeta_score_on_conf_matrix(tp, fp, fn, tn, beta=1.0, epsilon=epsilon)


def _class_weights(class_weights, tp):
    if TORCH_AVAILABLE and isinstance(tp, torch.Tensor):
        weights = torch.as_tensor(class_weights, device=tp.device, dtype=tp.dtype)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("class_weights must be finite and non-negative")
    else:
        weights = _validate_weights(class_weights)
    if weights.shape != tp.shape:
        raise ValueError(
            f"class_weights must have shape {tp.shape}, got {weights.shape}"
        )
    return weights


@_describe(average="micro", skip_tn=True, fractional=_fbeta_ratio())
def class_weighted_pooled_fbeta_score_on_conf_matrix(
    tp: DenseMatrix,
    fp: DenseMatrix,
    fn: DenseMatrix,
    tn: Union[DenseMatrix, None],
    class_weights: DenseMatrix,
    beta: float = 1.0,
    epsilon: float = 1e-9,
) -> Number:
    r"""
    Compute an F-beta score after pooling class-weighted confusion counts.

    .. math::
        F_{\beta,w} =
        \frac{(1+\beta^2)\sum_j w_j TP_j}
        {(1+\beta^2)\sum_j w_j TP_j
         + \sum_j w_j FP_j
         + \beta^2\sum_j w_j FN_j + \epsilon}.

    Uniform class weights reduce this metric to micro-averaged F-beta. Unequal
    weights make errors on selected classes more or less important while
    retaining a single linear-fractional objective.
    """
    class_weights = _class_weights(class_weights, tp)
    if beta <= 0:
        raise ValueError("beta must be positive")

    beta_squared = beta**2
    weighted_tp = (tp * class_weights).sum()
    numerator = (1.0 + beta_squared) * weighted_tp
    denominator = (
        numerator
        + (fp * class_weights).sum()
        + beta_squared * (fn * class_weights).sum()
        + epsilon
    )
    return numerator / denominator


@_describe(
    average="micro",
    skip_tn=True,
    fractional=LinearFractional((1, 0, 0, 0), (1, 1, 1, 0)),
)
def class_weighted_pooled_jaccard_score_on_conf_matrix(
    tp: DenseMatrix,
    fp: DenseMatrix,
    fn: DenseMatrix,
    tn: Union[DenseMatrix, None],
    class_weights: DenseMatrix,
    epsilon: float = 1e-9,
) -> Number:
    r"""
    Compute a Jaccard score after pooling class-weighted confusion counts.

    .. math::
        J_w =
        \frac{\sum_j w_j TP_j}
        {\sum_j w_j TP_j + \sum_j w_j FP_j
         + \sum_j w_j FN_j + \epsilon}.

    Uniform class weights reduce this metric to micro-averaged Jaccard.
    """
    class_weights = _class_weights(class_weights, tp)
    weighted_tp = (tp * class_weights).sum()
    denominator = (
        weighted_tp + (fp * class_weights).sum() + (fn * class_weights).sum() + epsilon
    )
    return weighted_tp / denominator


macro_fbeta_score_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_fbeta_score_on_conf_matrix, "F-beta score"
)
micro_fbeta_score_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_fbeta_score_on_conf_matrix, "F-beta score"
)
binary_fbeta_score = make_metric_on_y_true_and_y_pred(
    binary_fbeta_score_on_conf_matrix, "binary F-beta score"
)
macro_fbeta_score = make_metric_on_y_true_and_y_pred(
    macro_fbeta_score_on_conf_matrix, "macro-averaged F-beta score"
)
micro_fbeta_score = make_metric_on_y_true_and_y_pred(
    micro_fbeta_score_on_conf_matrix, "micro-averaged F-beta score"
)
instance_fbeta_score = make_instance_metric_on_y_true_and_y_pred(
    binary_fbeta_score_on_conf_matrix, "F-beta score", skip_tn=True
)
class_weighted_pooled_fbeta_score = make_metric_on_y_true_and_y_pred(
    class_weighted_pooled_fbeta_score_on_conf_matrix,
    "class-weighted pooled F-beta score",
    skip_tn=True,
)
class_weighted_pooled_jaccard_score = make_metric_on_y_true_and_y_pred(
    class_weighted_pooled_jaccard_score_on_conf_matrix,
    "class-weighted pooled Jaccard score",
    skip_tn=True,
)


macro_f1_score_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_f1_score_on_conf_matrix, "F1 score"
)
micro_f1_score_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_f1_score_on_conf_matrix, "F1 score"
)
binary_f1_score = make_metric_on_y_true_and_y_pred(
    binary_f1_score_on_conf_matrix, "binary F1 score"
)
macro_f1_score = make_metric_on_y_true_and_y_pred(
    macro_f1_score_on_conf_matrix, "macro-averaged F1 score"
)
micro_f1_score = make_metric_on_y_true_and_y_pred(
    micro_f1_score_on_conf_matrix, "micro-averaged F1 score"
)
instance_f1_score = make_instance_metric_on_y_true_and_y_pred(
    binary_f1_score_on_conf_matrix, "F1 score", skip_tn=True
)


########################################################################################
# Jaccard score
########################################################################################


@_describe(
    average="binary",
    skip_tn=True,
    fractional=LinearFractional((1, 0, 0, 0), (1, 1, 1, 0)),
)
def binary_jaccard_score_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix, None],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates Jaccard score
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Jaccard score is the intersection over union of predicted and true labels.

    .. math::
        J = \frac{TP}{TP + FP + FN + \epsilon}

    where :math:`\epsilon` is a very small number to avoid division by zero.
    """
    return tp / (tp + fp + fn + epsilon)


macro_jaccard_score_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_jaccard_score_on_conf_matrix, "Jaccard score"
)
micro_jaccard_score_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_jaccard_score_on_conf_matrix, "Jaccard score"
)
binary_jaccard_score = make_metric_on_y_true_and_y_pred(
    binary_jaccard_score_on_conf_matrix, "binary Jaccard score"
)
macro_jaccard_score = make_metric_on_y_true_and_y_pred(
    macro_jaccard_score_on_conf_matrix, "macro-averaged Jaccard score"
)
micro_jaccard_score = make_metric_on_y_true_and_y_pred(
    micro_jaccard_score_on_conf_matrix, "micro-averaged Jaccard score"
)
instance_jaccard_score = make_instance_metric_on_y_true_and_y_pred(
    binary_jaccard_score_on_conf_matrix, "Jaccard score", skip_tn=True
)

########################################################################################
# Balanced accuracy
########################################################################################


@_describe(average="binary")
def binary_balanced_accuracy_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates balanced accuracy
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Balanced accuracy is the average of true positive rate and true negative rate.

    .. math::
        \text{balanced accuracy} = \frac{TP}{TP + FN + \epsilon} + \frac{TN}{TN + FP + \epsilon}

    where :math:`\epsilon` is a very small number to avoid division by zero.
    """
    tpr = tp / (tp + fn + epsilon)
    tnr = tn / (tn + fp + epsilon)
    return (tpr + tnr) / 2


macro_balanced_accuracy_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_balanced_accuracy_on_conf_matrix, "balanced accuracy"
)
micro_balanced_accuracy_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_balanced_accuracy_on_conf_matrix, "balanced accuracy"
)
binary_balanced_accuracy = make_metric_on_y_true_and_y_pred(
    binary_balanced_accuracy_on_conf_matrix, "binary balanced accuracy"
)
macro_balanced_accuracy = make_metric_on_y_true_and_y_pred(
    macro_balanced_accuracy_on_conf_matrix, "macro-averaged balanced accuracy"
)
micro_balanced_accuracy = make_metric_on_y_true_and_y_pred(
    micro_balanced_accuracy_on_conf_matrix, "micro-averaged balanced accuracy"
)
instance_balanced_accuracy = make_instance_metric_on_y_true_and_y_pred(
    binary_balanced_accuracy_on_conf_matrix, "balanced accuracy"
)


########################################################################################
# G-mean
########################################################################################


@_describe(average="binary")
def binary_gmean_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates G-mean (geometric mean)
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    G-mean is the square root of the product of true positive rate and true negative rate.

    .. math::
        \text{G-mean} = \sqrt{\frac{TP}{TP + FN + \epsilon} \times \text{TNR} = \frac{TN}{TN + FP + \epsilon}}

    where :math:`\epsilon` is a very small number to avoid division by zero.
    """
    tpr = tp / (tp + fn + epsilon)
    tnr = tn / (tn + fp + epsilon)
    return (tpr * tnr) ** 0.5


macro_gmean_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_gmean_on_conf_matrix, "G-mean"
)
micro_gmean_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_gmean_on_conf_matrix, "G-mean"
)
binary_gmean = make_metric_on_y_true_and_y_pred(
    binary_gmean_on_conf_matrix, "binary G-mean"
)
macro_gmean = make_metric_on_y_true_and_y_pred(
    macro_gmean_on_conf_matrix, "macro-averaged G-mean"
)
micro_gmean = make_metric_on_y_true_and_y_pred(
    micro_gmean_on_conf_matrix, "micro-averaged G-mean"
)
instance_gmean = make_instance_metric_on_y_true_and_y_pred(
    binary_gmean_on_conf_matrix, "G-mean"
)


########################################################################################
# H-mean
########################################################################################


@_describe(average="binary")
def binary_hmean_on_conf_matrix(
    tp: Union[Number, DenseMatrix],
    fp: Union[Number, DenseMatrix],
    fn: Union[Number, DenseMatrix],
    tn: Union[Number, DenseMatrix],
    epsilon: float = 1e-9,
) -> Union[Number, DenseMatrix]:
    r"""
    Calculates H-mean (harmonic mean)
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    H-mean is the harmonic mean of true positive rate and true negative rate.

    .. math::
        \text{H-mean} = \frac{2 \times \text{TPR} \times \text{TNR}}{\text{TPR} + \text{TNR}}

    where :math:`\text{TPR} = \frac{TP}{TP + FN + \epsilon}` and :math:`\text{TNR} = \frac{TN}{TN + FP + \epsilon}`
    and :math:`\epsilon` is a very small number to avoid division by zero.
    """
    tpr = tp / (tp + fn + epsilon)
    tnr = tn / (tn + fp + epsilon)
    return (2 * tpr * tnr) / (tpr + tnr)


macro_hmean_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_hmean_on_conf_matrix, "H-mean"
)
micro_hmean_on_conf_matrix = make_micro_metric_on_conf_matrix(
    binary_hmean_on_conf_matrix, "H-mean"
)
binary_hmean = make_metric_on_y_true_and_y_pred(
    binary_hmean_on_conf_matrix, "binary H-mean"
)
macro_hmean = make_metric_on_y_true_and_y_pred(
    macro_hmean_on_conf_matrix, "macro-averaged H-mean"
)
micro_hmean = make_metric_on_y_true_and_y_pred(
    micro_hmean_on_conf_matrix, "micro-averaged H-mean"
)
instance_hmean = make_instance_metric_on_y_true_and_y_pred(
    binary_hmean_on_conf_matrix, "H-mean"
)


########################################################################################
# Coverage
########################################################################################


@_describe(skip_tn=True)
def coverage_on_conf_matrix(
    tp: np.ndarray,
    fp: Union[np.ndarray, None],
    fn: Union[np.ndarray, None],
    tn: Union[np.ndarray, None],
) -> Number:
    r"""
    Calculates coverage
    from the given entries of confusion matrix:
    true positives, false positives, false negatives, and true negatives.

    Coverage is the fraction of labels with at least one true positive.

    .. math::
        \text{coverage} = \sum_{i=1}^m \frac{TP_i > 0}{m}

    where :math:`m` is the number of labels.
    """
    if TORCH_AVAILABLE and isinstance(tp, torch.Tensor):
        return (tp > 0).float().mean()
    return (tp > 0).mean()


coverage = make_metric_on_y_true_and_y_pred(coverage_on_conf_matrix, "coverage")

abandonment = make_instance_metric_on_y_true_and_y_pred(
    coverage_on_conf_matrix, "abandonment", skip_tn=True
)

tail_abandonment = make_tail_instance_metric_on_y_true_and_y_pred(
    coverage_on_conf_matrix, "tail abandonment", skip_tn=True
)


########################################################################################
# Additional objectives used by the online experiments
########################################################################################


@_describe(average="binary")
def binary_min_tp_tn_on_conf_matrix(tp, fp, fn, tn):
    """Minimum of the true positive and true negative rates per label."""
    if TORCH_AVAILABLE and isinstance(tp, torch.Tensor):
        return torch.minimum(tp, tn)
    return anp.minimum(tp, tn)


macro_min_tp_tn_on_conf_matrix = make_macro_metric_on_conf_matrix(
    binary_min_tp_tn_on_conf_matrix, "minimum of TP and TN"
)
macro_min_tp_tn = make_metric_on_y_true_and_y_pred(
    macro_min_tp_tn_on_conf_matrix, "macro minimum of TP and TN"
)


@_describe(average="multiclass", skip_tn=True)
def multiclass_hmean_on_conf_matrix(tp, fp, fn, tn, epsilon=1e-9):
    """Harmonic mean of class recalls."""
    if (tp == 0).any():
        return tp.sum() * 0.0
    return 1 / ((tp + fn + epsilon) / tp).mean()


@_describe(average="multiclass", skip_tn=True)
def multiclass_qmean_on_conf_matrix(tp, fp, fn, tn, epsilon=1e-9):
    """One minus the root mean square of class false negative rates."""
    return 1 - ((fn / (tp + fn + epsilon)) ** 2).mean() ** 0.5


@_describe(average="multiclass", skip_tn=True)
def multiclass_gmean_on_conf_matrix(tp, fp, fn, tn, epsilon=1e-9):
    """Geometric mean of class recalls, computed in log space."""
    if (tp == 0).any():
        return tp.sum() * 0.0
    recalls = binary_recall_on_conf_matrix(tp, fp, fn, tn, epsilon)
    if TORCH_AVAILABLE and isinstance(recalls, torch.Tensor):
        return torch.exp(torch.log(recalls).mean())
    return anp.exp(anp.log(recalls).mean())


multiclass_hmean = make_metric_on_y_true_and_y_pred(
    multiclass_hmean_on_conf_matrix, "harmonic mean of class recalls"
)
multiclass_qmean = make_metric_on_y_true_and_y_pred(
    multiclass_qmean_on_conf_matrix, "quadratic mean based score"
)
multiclass_gmean = make_metric_on_y_true_and_y_pred(
    multiclass_gmean_on_conf_matrix, "geometric mean of class recalls"
)
