# <img src="docs/_static/moli.svg" alt="MOLI" width="360">

**MOLI (Metric Optimization LIbrary)** is the new version of [xCOLUMNs](https://github.com/mwydmuch/xCOLUMNs),
a Python library for optimizing classification metrics.

MOLI uses the label probabilities from a trained model to choose predictions
that optimize a metric such as macro F1 or precision at k. You can change
the metric without retraining the model.

## Installation

From a checkout with Python 3.10 or later, run `python -m pip install .`.
NumPy arrays and SciPy CSR matrices work out of the box. For PyTorch
tensors, install `python -m pip install ".[torch]"`.

## Online decisions

Choose a metric when you create an online classifier. Each row holds
the estimated probabilities for one example. Keep the same label order
across calls. OMMA and Greedy accept a positive `k` for a fixed prediction
budget or `k=0` for threshold decisions. SOLO and OFO learn thresholds.

```python
import numpy as np
from moli import OMMA, metrics

proba = np.array([[0.80, 0.10, 0.10],
                  [0.20, 0.35, 0.45],
                  [0.10, 0.75, 0.15]])
labels = np.array([[1, 0, 0],
                   [0, 0, 1],
                   [0, 1, 0]])

model = OMMA(metrics.macro_f1_score, k=1)
pred = model.predict_update(proba, labels)
print(metrics.macro_f1_score(labels, pred))
```

`predict_update` predicts the first row, learns from its feedback, and
then moves to the next row. It preserves state between calls, so splitting
a stream into chunks gives the same decisions. The label count is inferred
on first use. Call `model.reset()` to start over with the same label space.

When feedback arrives later, keep the prediction you issued and use it
in the update. Calling `predict` alone leaves the learned state unchanged.

```python
p = np.array([0.6, 0.1, 0.3])
decision = model.predict(p)
# Later, when the true labels arrive
model.update(np.array([1, 0, 0]), decision)
assert model.n_seen == 4
```

When labels are unavailable, `etu_variant=True` tells `predict_update` to
use the probabilities themselves as fractional feedback. With the separate
`update` method, pass the feedback explicitly as `model.update(p, decision)`.

| Method | Decision rule | Supported objectives |
| --- | --- | --- |
| `OMMA` | Linearize the metric at the current confusion matrix | Differentiable scalar metrics, including micro, macro and pooled scores |
| `SOLO` | Track the numerator-to-denominator ratio online | F1, F-beta, Jaccard, precision, recall and custom linear-fractional scores |
| `Greedy` | Compare the expected score after each possible decision | Binary and macro metrics, plus pooled linear-fractional metrics for `k=1` |
| `OFO` | Estimate F1 thresholds from accumulated positives | Macro or micro F1 with `k=0` |

```python
from functools import partial
from moli import Greedy, OFO, SOLO

f2 = partial(metrics.macro_fbeta_score, beta=2)
solo = SOLO(f2, etu_variant=True)
pred = solo.predict_update(proba)
print(solo.lambda_)  # One estimate per label

greedy = Greedy(metrics.macro_balanced_accuracy, k=1)
ofo = OFO(metrics.micro_f1_score)
ofo.predict_update(proba, labels)
print(ofo.thresholds)  # One shared threshold for micro F1
```

SOLO uses one pooled estimate for micro scores and one estimate per label
for macro scores. Its macro step counters advance independently. With F1
and similar scores, a counter advances when the label or its prediction is
nonzero. Set `stepsize_mode="global"` to count every row.

Online predictions preserve the input shape and backend. Tensor inputs
use CPU NumPy state and return predictions on the original device. In
both online and batch prediction, CSR rows restrict the candidate set to
stored entries. A row with fewer than `k` candidates returns all of them.
True labels outside the candidate set still contribute false negatives.

## Batch optimization

Use `moli.batch` to tune thresholds or learn a randomized classifier
on labeled validation data. For a fixed test set, block coordinate
optimization uses the probabilities of all rows to improve a label-wise
objective.

### Threshold tuning

`find_thresholds` searches the distinct validation scores, grouping ties
so equal probabilities always get the same decision. Macro scores give
one threshold per label. Micro scores give a single shared threshold.
A probability equal to its threshold is positive.

```python
from moli.batch import find_thresholds, predict_with_thresholds

# Use the earlier examples as validation data and predict on a new row.
thresholds = find_thresholds(labels, proba, metrics.macro_f1_score)
new_proba = np.array([[0.1, 0.2, 0.7]])
future = predict_with_thresholds(new_proba, thresholds)
```

### Block coordinate optimization and Frank–Wolfe

```python
from moli import predict_top_k
from moli.batch import find_classifier_using_fw, predict_using_bc_with_0approx

baseline = predict_top_k(proba, k=1)
batch = predict_using_bc_with_0approx(proba, metrics.macro_f1_score, k=1, seed=7)

classifier = find_classifier_using_fw(
    labels, proba, metrics.micro_f1_score, k=1, alpha_search_algo="ternary"
)
future = classifier.predict(new_proba, seed=7)
```

## Metrics and migration from xCOLUMNs

The [block coordinate](moli/batch/block_coordinate.py) and
[Frank–Wolfe](moli/batch/frank_wolfe.py) modules now live under
`moli.batch`. For example, import specialized functions from
`moli.batch.block_coordinate` or `moli.batch.frank_wolfe`.
For [metrics](moli/metrics.py), [confusion matrices](moli/confusion_matrix.py)
and [weighted prediction](moli/weighted_prediction.py), replace the
`xcolumns` prefix with `moli`.

Use a score such as `metrics.macro_f1_score` for evaluation and optimization.
Its `_on_conf_matrix` counterpart also works in optimizers. MOLI infers the
averaging rule, binary component, optimization direction, need for true
negatives and, where applicable, ratio coefficients. Inspect these with
`metrics.get_metric_info(score)`. Use a keyword partial or
`metric_kwargs={"beta": 2}` to bind parameters. F-beta consistently weights
false negatives by β², including for non-unit β where the old binary and
pooled implementations differed.

Custom functions take `(tp, fp, fn, tn)`. For block coordinate optimization
and Greedy, return one value per label. For OMMA and Frank–Wolfe, return a
differentiable scalar. Use `metrics.MetricInfo` to describe a loss or to
provide `metrics.LinearFractional` coefficients for SOLO.

```python
def error(tp, fp, fn, tn):
    return fp + fn

loss = metrics.MetricInfo(error, average="binary", maximize=False, skip_tn=True)
pred = Greedy(loss).predict(proba)
```

## Development

Run `python -m pip install -e ".[tests]"` and `python -m pytest`. The tests
generate their own data and exercise PyTorch when available. Set
`MOLI_NUMBA_CACHE=1` to cache compiled sparse kernels or
`MOLI_NUMBA_PARALLEL=1` to enable parallel sparse prediction.
