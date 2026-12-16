# Confusion matrices

`moli.confusion_matrix` stores true positives (`tp`), false positives (`fp`),
false negatives (`fn`) and true negatives (`tn`) in that order for each
label. Unpack the result with `*matrix` to reuse it
across several [metrics](metrics.md).

```python
import numpy as np
from moli import calculate_confusion_matrix, metrics

labels = np.array([[1, 0], [1, 1], [0, 1]])
pred = np.array([[1, 0], [0, 1], [0, 1]])
matrix = calculate_confusion_matrix(labels, pred, normalize=True)
macro = metrics.macro_f1_score_on_conf_matrix(*matrix)
micro = metrics.micro_f1_score_on_conf_matrix(*matrix)
assert np.isclose(macro, metrics.macro_f1_score(labels, pred))
```

Use `axis=0` to aggregate over examples and get one value per label.
With `axis=1` the result has one value per example. The default entries
are counts. To combine several batches, add their counts first and call
{meth}`~moli.confusion_matrix.ConfusionMatrix.normalize` on the sum.

Use `skip_tn=True` only if all subsequent metrics ignore true negatives.
In this mode, `tn` contains a placeholder and cannot be used to normalize
the counts afterwards.

```{eval-rst}
.. automodule:: moli.confusion_matrix
   :members: calculate_confusion_matrix, ConfusionMatrix, calculate_tp, calculate_fp, calculate_fn
   :member-order: groupwise
```
