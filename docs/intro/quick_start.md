# Quick start

## Installation

Install MOLI from PyPI with Python 3.10 or later.

```sh
python -m pip install moli-ml
```

This installs the NumPy and SciPy CSR backends. For PyTorch tensors,
use `python -m pip install "moli-ml[torch]"`. Import the package as `moli`.
To install from a checkout of the [MOLI repository](https://github.com/mwydmuch/MOLI),
run `python -m pip install .` from its root.

## Predict a batch

Suppose a news site has one tag slot per article and three possible tags.
The first tag always has the highest probability. If we care about all
tags equally, how does a rule tailored to macro F1 compare with picking
the most likely tag?

```python
import numpy as np
from moli import batch, metrics, predict_top_k

proba = np.array([
    [0.90, 0.05, 0.05],
    [0.80, 0.12, 0.08],
    [0.65, 0.60, 0.05],
    [0.55, 0.45, 0.05],
    [0.62, 0.08, 0.54],
    [0.45, 0.05, 0.38],
])
metric = metrics.macro_f1_score
top = predict_top_k(proba, k=1)
bc = batch.predict_using_bc_with_0approx(proba, metric, k=1, seed=7)
print(top.argmax(axis=1))  # [0 0 0 0 0 0]
print(bc.argmax(axis=1))   # [0 0 1 1 2 2]
```

[Block coordinate optimization](../api/block_coordinate.md) uses the
probabilities for the whole batch. It can choose the second or third tag
even when the first is more probable for that article.

## Evaluate the decisions

Now reveal the true tags. Each article may have several correct tags,
even though we only display one.

```python
labels = np.array([
    [1, 0, 0], [1, 0, 0], [1, 1, 0],
    [0, 1, 0], [1, 0, 1], [0, 0, 1],
])
print(round(metric(labels, top), 3))  # 0.267
print(round(metric(labels, bc), 3))   # 0.889
```

The choice of objective changes the decisions. The size of the improvement
here depends on these six examples. Use a held-out test set to compare
methods on your own data.

## Fit a rule for future articles

Use the six labeled examples as a validation set and predict on two new
articles. [Frank–Wolfe](../api/frank_wolfe.md) learns a reusable
classifier with the same one-tag budget.

```python
new_proba = np.array([[0.55, 0.12, 0.48], [0.75, 0.10, 0.08]])
classifier = batch.find_classifier_using_fw(
    labels, proba, metric, k=1, alpha_search_algo="ternary"
)
one_tag = classifier.predict(new_proba, seed=7)
```

If the layout allows any number of tags, try
[threshold tuning](../api/thresholds.md). Changing the metric to
`metrics.micro_f1_score` gives a shared cutoff across all three tags.

```python
cutoffs = batch.find_thresholds(labels, proba, metric)
any_tags = batch.predict_with_thresholds(new_proba, cutoffs)
print(any_tags)
```

## Learn as feedback arrives

To simulate an online stream, replay the six examples in order.
`predict_update` makes each prediction before learning from its labels.
`predict` uses the current rule without consuming feedback.

```python
from moli.online import OMMA, SOLO

omma = OMMA(metric, k=1)
stream_pred = omma.predict_update(proba, labels)
assert omma.n_seen == 6
next_pred = omma.predict(new_proba)
```

For delayed feedback, keep the predictions you issued. Here SOLO learns
thresholds after the two new articles have been reviewed.

```python
solo = SOLO(metric)
solo.predict_update(proba, labels)
issued = solo.predict(new_proba)
reviewed = np.array([[1, 0, 1], [1, 0, 0]])
solo.update(reviewed, issued)
print(solo.thresholds)
```

See [online classifiers](../api/online.md) for all four algorithms and
their supported objectives. For a complete experiment comparing fixed and
variable tag counts, {download}`download the notebook <../../short_usage_guide.ipynb>`
or [view it on GitHub](https://github.com/mwydmuch/MOLI/blob/master/short_usage_guide.ipynb).
