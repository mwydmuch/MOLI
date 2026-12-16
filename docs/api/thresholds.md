# Threshold tuning

`moli.batch.thresholds` searches for cutoffs on a labeled validation set.
Choose a binary or macro metric for one cutoff per label. Choose a micro
metric for a single cutoff shared by all labels. In both cases the metric
must have a vectorized binary component.

```python
import numpy as np
from moli import metrics
from moli.batch import find_thresholds, predict_with_thresholds

labels = np.array([[1, 0], [1, 1], [0, 1]])
validation = np.array([[0.9, 0.1], [0.6, 0.5], [0.2, 0.7]])
cutoffs = find_thresholds(labels, validation, metrics.macro_f1_score)
new_proba = np.array([[0.3, 0.6], [0.7, 0.1]])
pred = predict_with_thresholds(new_proba, cutoffs)
```

The search groups equal scores together, so tied probabilities always
receive the same decision under a given cutoff. A probability equal to its
cutoff is positive. For CSR input, only stored scores can be selected.
A positive label with no stored score still counts as a false negative.

Thresholds let each example receive any number of labels. To predict a
fixed number per row, use [weighted prediction](weighted_prediction.md)
or [Frank–Wolfe](frank_wolfe.md) with a positive `k`.

```{eval-rst}
.. automodule:: moli.batch.thresholds
   :members:
   :member-order: bysource
```
