# Block coordinate optimization

Use `moli.batch.block_coordinate` when you have probabilities for the entire
test set. The optimizer revisits one row at a time, keeping the other rows
fixed. It estimates the confusion matrix from the probabilities, so it
can optimize a batch without its true labels.

The objective must decompose into a sum or mean of label-wise scores, such
as macro F1. For a metric that pools labels, such as micro F1, see
[Frank–Wolfe](frank_wolfe.md) or [threshold tuning](thresholds.md).

```python
import numpy as np
from moli import metrics
from moli.batch import predict_using_bc_with_0approx

proba = np.array([[0.9, 0.1], [0.6, 0.5], [0.7, 0.2]])
pred, meta = predict_using_bc_with_0approx(
    proba, metrics.macro_f1_score, k=1, seed=7, return_meta=True
)
print(pred)
print(meta["utilities"])
```

`meta["utilities"]` tracks the objective estimated from the probabilities.
Evaluate the actual predictions with `metrics.macro_f1_score(y_true, pred)`
when labels become available.

This implementation uses the zeroth-order approximation from
[Generalized test utilities for long-tail performance in extreme multi-label classification](https://arxiv.org/abs/2311.05081)
(Schultheis et al., NeurIPS 2023). MOLI expresses the objective in terms
of true positives, false positives, false negatives and true negatives.

```{eval-rst}
.. autofunction:: moli.batch.block_coordinate.predict_using_bc_with_0approx
```

## Coverage

Coverage measures the fraction of labels with at least one true positive.
Use this dedicated optimizer with a positive `k`. It estimates the probability
that each label receives at least one correct prediction across the batch.

```{eval-rst}
.. autofunction:: moli.batch.block_coordinate.predict_optimizing_coverage_using_bc
```

## Metric-specific functions

The shortcuts below bind the metric for common objectives. Use
{func}`~moli.batch.block_coordinate.make_bc_wrapper` to create a shortcut
for a custom binary metric.

```{eval-rst}
.. automodule:: moli.batch.block_coordinate
   :members:
   :exclude-members: predict_using_bc_with_0approx, predict_optimizing_coverage_using_bc
   :member-order: bysource
   :undoc-members:
```
