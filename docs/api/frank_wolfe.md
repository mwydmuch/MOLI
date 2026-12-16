# Frank–Wolfe

`moli.batch.frank_wolfe` fits a reusable classifier from validation labels
and the corresponding probabilities. Choose a differentiable scalar
objective, such as micro F1. At each step, the gradient of the metric
defines a new [weighted prediction rule](weighted_prediction.md). The
algorithm combines these rules into a randomized classifier.

```python
import numpy as np
from moli import metrics
from moli.batch import find_classifier_using_fw

labels = np.array([[1, 0], [1, 1], [0, 1]])
validation = np.array([[0.9, 0.1], [0.6, 0.5], [0.2, 0.7]])
classifier = find_classifier_using_fw(
    labels, validation, metrics.micro_f1_score, k=0, alpha_search_algo="ternary"
)
new_proba = np.array([[0.3, 0.6], [0.7, 0.1]])
pred = classifier.predict(new_proba, seed=7)
```

Set a positive `k` at fitting time to impose a label budget. With `k=0`
each rule selects labels with nonnegative gain. Use `seed` on `predict`
to reproduce a draw for the same batch.

See [Consistent algorithms for multi-label classification with macro-at-k metrics](https://arxiv.org/abs/2401.16594)
(Schultheis et al., ICLR 2024) for the population objective and algorithm.

```{eval-rst}
.. autofunction:: moli.batch.frank_wolfe.find_classifier_using_fw
```

## Randomized prediction

The classifier chooses one rule per example using its probability vector
`p`. Each row of `a` and `b` stores the slopes and intercepts of one rule.
Use the standalone prediction function when you already have these arrays.

```{eval-rst}
.. autoclass:: moli.batch.frank_wolfe.RandomizedWeightedClassifier
   :members: predict

.. autofunction:: moli.batch.frank_wolfe.predict_using_randomized_weighted_classifier
```

## Metric-specific functions

The shortcuts below bind one metric or a mixture of metrics. Use
{func}`~moli.batch.frank_wolfe.make_frank_wolfe_wrapper` to define your own.

```{eval-rst}
.. automodule:: moli.batch.frank_wolfe
   :members:
   :exclude-members: find_classifier_using_fw, RandomizedWeightedClassifier, predict_using_randomized_weighted_classifier
   :member-order: bysource
   :undoc-members:
```
