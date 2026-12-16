# Online classifiers

`moli.online` makes a decision for each example, then learns from feedback.
Choose a [metric](metrics.md) when constructing the classifier. Keep the
same label order in every call.

| Classifier | Objective | Decisions |
| --- | --- | --- |
| {class}`~moli.online.OMMA` | Differentiable scalar metric | Top k or thresholds |
| {class}`~moli.online.SOLO` | Ratio of linear functions, such as F1 or Jaccard | Thresholds |
| {class}`~moli.online.Greedy` | Binary or macro metric, or a pooled ratio for `k=1` | Top k or thresholds |
| {class}`~moli.online.OFO` | Binary, macro or micro F1 | Thresholds |

For OMMA and Greedy, set a positive `k` to limit the number of predictions
per example. The default `k=0` selects every label with nonnegative gain.
For a CSR row, only stored entries can be selected. A true label outside
the candidate set still contributes a false negative.

## Immediate and delayed feedback

When each label vector is available after its prediction,
{meth}`~moli.online.OnlineClassifier.predict_update` processes the rows
in order. Splitting the stream into chunks preserves the learned state.

```python
import numpy as np
from moli import metrics
from moli.online import SOLO

model = SOLO(metrics.macro_f1_score)
proba = np.array([[0.7, 0.1], [0.2, 0.6]])
labels = np.array([[1, 0], [1, 1]])
pred = model.predict_update(proba, labels)
print(model.thresholds)
```

For delayed feedback, keep the exact prediction sent to the user.
Pass that prediction to {meth}`~moli.online.OnlineClassifier.update` when
its labels arrive, even if the classifier has since changed.

```python
decision = model.predict(np.array([0.3, 0.8]))
# Later, after the true labels arrive
model.update(np.array([0, 1]), decision)
assert model.n_seen == 3
```

Without labels, set `etu_variant=True` when constructing the classifier.
Then `model.predict_update(proba)` uses the probabilities as fractional
targets. Explicit `update` calls always require feedback.
Call `model.reset()` before starting a new stream with the same label space.

## Shared methods

```{eval-rst}
.. autoclass:: moli.online.OnlineClassifier
   :members: predict, update, predict_update, reset
```

## OMMA

```{eval-rst}
.. autoclass:: moli.online.OMMA
   :members: thresholds
```

## SOLO

SOLO tracks one estimate for a micro score and one per label for a macro
score. Each macro estimate has its own step counter by default. For F1,
the counter advances when the target or prediction for that label is
nonzero. Set `stepsize_mode="global"` to count every example instead.

```{eval-rst}
.. autoclass:: moli.online.SOLO
   :members: thresholds
```

## Greedy

```{eval-rst}
.. autoclass:: moli.online.Greedy
```

## OFO

```{eval-rst}
.. autoclass:: moli.online.OFO
   :members: thresholds
```

See the [papers](../intro/overview.md#papers) for the derivations of OMMA
and SOLO.
