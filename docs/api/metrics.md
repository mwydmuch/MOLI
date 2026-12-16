# Metrics

Use `moli.metrics` to evaluate predictions or to choose the objective for
an optimizer. A score such as {func}`~moli.metrics.macro_f1_score` takes
true and predicted label matrices. Its
{func}`~moli.metrics.macro_f1_score_on_conf_matrix` counterpart accepts
the four entries of a [confusion matrix](confusion_matrix.md).

## Choosing an average

| Prefix | Calculation | Result |
| --- | --- | --- |
| `binary_` | Calculate a score for each label | A vector |
| `macro_` | Average the label scores with equal weight | A scalar |
| `micro_` | Sum the confusion entries over labels, then calculate the score | A scalar |
| `instance_` | Calculate a score for each example, then average over examples | A scalar |

Use instance scores for evaluation. Optimizers that track confusion
counts per label cannot infer the score of each example from those counts.

## Metric information

A built-in score carries the information an optimizer needs to choose
its direction, handle true negatives and find the corresponding binary
metric. Use {func}`~moli.metrics.get_metric_info` to inspect these settings.
Bind extra parameters by keyword with `functools.partial` or supply
`metric_kwargs` to optimizers that accept it.

```python
from functools import partial
from moli import metrics
from moli.online import SOLO

f2 = partial(metrics.macro_fbeta_score, beta=2)
info = metrics.get_metric_info(f2)
assert info.average == "macro" and info.skip_tn
model = SOLO(f2)
```

Custom confusion metrics take `(tp, fp, fn, tn)`. For block coordinate
optimization or Greedy, return a vector of label scores. Frank–Wolfe and
OMMA require a differentiable scalar objective. For a loss, set
`maximize=False` in `MetricInfo`. For a custom ratio in SOLO, also provide
its numerator and denominator coefficients in `LinearFractional`.

```python
from moli import metrics
from moli.online import Greedy

def cost(tp, fp, fn, tn):
    return fp + 2 * fn

loss = metrics.MetricInfo(cost, average="binary", maximize=False, skip_tn=True)
model = Greedy(loss)
```

```{eval-rst}
.. autofunction:: moli.metrics.get_metric_info

.. autoclass:: moli.metrics.MetricInfo
   :members: scalar_metric

.. autoclass:: moli.metrics.LinearFractional
   :members: coefficients
```

## Defining metrics

Start with a binary metric on confusion entries. Use a factory to
aggregate it over labels or examples. To evaluate a label-wise metric
directly on two matrices, wrap it with
{func}`~moli.metrics.make_metric_on_y_true_and_y_pred`.

```{eval-rst}
.. autofunction:: moli.metrics.make_macro_metric_on_conf_matrix

.. autofunction:: moli.metrics.make_micro_metric_on_conf_matrix

.. autofunction:: moli.metrics.make_metric_on_y_true_and_y_pred

.. autofunction:: moli.metrics.make_instance_metric_on_y_true_and_y_pred

.. autofunction:: moli.metrics.make_tail_instance_metric_on_y_true_and_y_pred
```

## Label frequencies and propensities

These helpers estimate label statistics for [weighted prediction](weighted_prediction.md).

```{eval-rst}
.. autofunction:: moli.metrics.label_counts

.. autofunction:: moli.metrics.label_priors

.. autofunction:: moli.metrics.inverse_label_priors

.. autofunction:: moli.metrics.jpv_propensities

.. autofunction:: moli.metrics.jpv_inverse_propensities
```

## Built-in scores and losses

```{eval-rst}
.. automodule:: moli.metrics
   :members:
   :exclude-members: make_macro_metric_on_conf_matrix, make_micro_metric_on_conf_matrix, make_metric_on_y_true_and_y_pred, make_instance_metric_on_y_true_and_y_pred, make_tail_instance_metric_on_y_true_and_y_pred, label_counts, label_priors, inverse_label_priors, jpv_propensities, jpv_inverse_propensities
   :undoc-members:
   :member-order: bysource
```
