# Weighted prediction

`moli.weighted_prediction` applies a fixed rule to each row of probabilities.
Start with {func}`~moli.weighted_prediction.predict_top_k` to select the most
probable labels. To change the ranking, assign a slope `a` and an intercept
`b` to each label. The gain for that label becomes `a * probability + b`.

```python
import numpy as np
from moli.weighted_prediction import predict_top_k, predict_weighted_per_instance

proba = np.array([[0.7, 0.4, 0.1]])
baseline = predict_top_k(proba, k=1)  # [[1, 0, 0]]
weights = np.array([1.0, 2.0, 1.0])
weighted = predict_weighted_per_instance(proba, k=1, a=weights)  # [[0, 1, 0]]
```

With `k=0`, the weighted rule selects every label whose gain reaches
`th`. The threshold can be a single number or a vector with one entry per
label. For a SciPy CSR matrix, only stored values are candidates, even when
the threshold is zero.

```{eval-rst}
.. autofunction:: moli.weighted_prediction.predict_top_k

.. autofunction:: moli.weighted_prediction.predict_weighted_per_instance
```

## Rules for specific metrics

Estimate label frequencies on the training data with
{func}`~moli.metrics.label_priors`. For propensity scoring, use
{func}`~moli.metrics.jpv_inverse_propensities` or supply your own estimates.
Keep the same label order as the probability matrix.

```{eval-rst}
.. automodule:: moli.weighted_prediction
   :members:
   :exclude-members: predict_top_k, predict_weighted_per_instance
   :member-order: bysource
```
