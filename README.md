[![Tests and docs](https://github.com/mwydmuch/MOLI/actions/workflows/tests.yml/badge.svg)](https://github.com/mwydmuch/MOLI/actions/workflows/tests.yml)
[![Pre-commit checks](https://github.com/mwydmuch/MOLI/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/mwydmuch/MOLI/actions/workflows/pre-commit.yml)
[![Code style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
  <img src="https://raw.githubusercontent.com/mwydmuch/MOLI/master/docs/_static/moli.png" alt="MOLI" width="360">
</p>

# MOLI · Metric Optimization LIbrary

MOLI is the successor to [xCOLUMNs](https://github.com/mwydmuch/xCOLUMNs).
It turns a classifier's label probabilities into predictions that optimize a
chosen metric. You can change the decision rule without retraining the model.

For example, a news site might show the two most likely tags for each
article. That works well for precision at two, but a rare tag might never
make the list. With the same probabilities and the same two slots, you can
optimize macro F1 to give each tag equal weight.

MOLI supports NumPy arrays, SciPy CSR matrices for large label spaces and
optional PyTorch tensors. Each row represents one example and each column
one label. In a CSR row, only stored entries are candidates for prediction.

[Short usage notebook](https://github.com/mwydmuch/MOLI/blob/master/short_usage_guide.ipynb)
· [Documentation](https://github.com/mwydmuch/MOLI/tree/master/docs)
· [Papers](https://github.com/mwydmuch/MOLI/blob/master/docs/intro/overview.md#papers)

## Quick start

### Installation

Install MOLI from PyPI with Python 3.10 or later.

```sh
python -m pip install moli-ml
```

The PyPI name is `moli-ml` and the Python import is `moli`.
For PyTorch support, use `python -m pip install "moli-ml[torch]"`.

### Usage

Here the first tag has the highest probability for every article. Compare
top one with a decision rule that takes all three tags into account when
optimizing macro F1. Both methods have one slot per article.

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
baseline = predict_top_k(proba, k=1)
pred = batch.predict_using_bc_with_0approx(proba, metric, k=1, seed=7)

print(baseline.sum(axis=0))  # [6. 0. 0.]
print(pred.sum(axis=0))      # [2. 2. 2.]
```

The optimizer uses only the probabilities. Once you have the true labels,
evaluate the predictions with `metric(y_true, pred)`. The
[usage notebook](https://github.com/mwydmuch/MOLI/blob/master/short_usage_guide.ipynb)
compares all methods on held-out examples.

## Batch methods

### Instance-wise weighted prediction

`moli.weighted_prediction` scores each label independently using a slope and
an intercept applied to its probability. Select the `k` highest scores or use
a threshold. The module includes rules for precision at k, propensity-scored
precision, macro recall and macro balanced accuracy.

### Block coordinate ascent and descent

When the entire test set is available, `batch.predict_using_bc_with_0approx`
revisits one row at a time to improve the estimated objective for the whole
set. It supports label-wise metrics such as macro F1 and Hamming loss.
The quick start above uses this method.

> Erik Schultheis, Marek Wydmuch, Wojciech Kotłowski, Rohit Babbar and Krzysztof Dembczyński.
> [Generalized test utilities for long-tail performance in extreme multi-label classification](https://arxiv.org/abs/2311.05081). NeurIPS 2023.

### Frank–Wolfe

When future examples arrive separately, `batch.find_classifier_using_fw`
fits a randomized mixture of weighted classifiers on labeled validation
data. Reuse the classifier with `predict` on new probabilities.

> Erik Schultheis, Wojciech Kotłowski, Marek Wydmuch, Rohit Babbar, Strom Borman and Krzysztof Dembczyński.
> [Consistent algorithms for multi-label classification with macro-at-k metrics](https://arxiv.org/abs/2401.16594). ICLR 2024.

### Threshold tuning

`batch.find_thresholds` learns one cutoff per label for macro metrics or
a shared cutoff for micro metrics. A probability equal to its cutoff
selects the label. The number of predictions can vary from row to row.

```python
# Use the six articles as labeled validation data for both methods.
labels = np.array([
    [1, 0, 0], [1, 0, 0], [1, 1, 0],
    [0, 1, 0], [1, 0, 1], [0, 0, 1],
])
new_proba = np.array([[0.55, 0.12, 0.48]])

classifier = batch.find_classifier_using_fw(
    labels, proba, metric, k=1, alpha_search_algo="ternary"
)
one_tag = classifier.predict(new_proba, seed=7)

cutoffs = batch.find_thresholds(labels, proba, metric)
any_tags = batch.predict_with_thresholds(new_proba, cutoffs)
```

## Online methods

Choose a metric when you create an online classifier. Each call to
`predict_update` predicts a row before learning from its labels, then moves
to the next row. The classifier keeps its state across calls.

```python
from moli.online import OMMA, SOLO

omma = OMMA(metric, k=1)
stream_pred = omma.predict_update(proba, labels)

# When feedback arrives later, keep the exact prediction you issued.
solo = SOLO(metric)
issued = solo.predict(new_proba)
solo.update(np.array([[1, 0, 1]]), issued)
```

### Online Metric Maximization Algorithm (OMMA)

OMMA uses the gradient of a differentiable metric at the current confusion
matrix to update its decision rule. Use a positive `k` for a fixed number
of labels per example or `k=0` for threshold decisions.

> Wojciech Kotłowski, Marek Wydmuch, Erik Schultheis, Rohit Babbar and Krzysztof Dembczyński.
> [A General Online Algorithm for Optimizing Complex Performance Metrics](https://proceedings.mlr.press/v235/kotlowski24a.html). ICML 2024.

### Stochastic Online Linear-fractional Optimization (SOLO)

SOLO learns thresholds for ratios such as F1, F-beta and Jaccard. It tracks
one estimate per label for macro scores and one pooled estimate for micro
scores. It does not take a prediction budget.

> Wojciech Kotłowski, Marek Wydmuch and Krzysztof Dembczyński.
> [Online Maximization of Non-Decomposable Test and Population Utilities](https://openreview.net/forum?id=IT4rHivVsd). NeurIPS 2026.

### Greedy and OFO

- `Greedy` compares the expected utility of positive and negative decisions.
  It supports binary and macro metrics, plus pooled ratios with `k=1`.
- `OFO` learns F1 thresholds from accumulated counts. Use macro F1 for
  label-specific thresholds or micro F1 for one shared threshold.

See the [online guide](https://github.com/mwydmuch/MOLI/blob/master/docs/api/online.md)
for delayed feedback, fractional targets and resetting a stream.

## Metrics and migration from xCOLUMNs

Use the same score for optimization and evaluation. MOLI infers the
averaging rule, optimization direction and other settings from built-in
metrics. The [metrics guide](https://github.com/mwydmuch/MOLI/blob/master/docs/api/metrics.md)
explains how to bind parameters and define custom objectives.

Replace the `xcolumns` prefix with `moli` for metrics, confusion matrices
and weighted prediction. Block coordinate and Frank–Wolfe functions now live
in `moli.batch.block_coordinate` and `moli.batch.frank_wolfe`.

## Repository structure

- `moli/` contains metrics, prediction rules and the `batch` and `online` packages.
- `short_usage_guide.ipynb` walks through a complete multi-label example.
- `docs/` contains the Sphinx guides and API reference.
- `tests/` contains self-contained tests for the supported backends.

## Development and contributing

Install with `python -m pip install -e ".[tests]"` and run `python -m pytest`.
The tests also exercise PyTorch when installed. See the
[documentation build instructions](https://github.com/mwydmuch/MOLI/blob/master/docs/README.md)
to preview the guides. Contributions and [issue reports](https://github.com/mwydmuch/MOLI/issues)
are welcome. Maintainers can follow the
[release guide](https://github.com/mwydmuch/MOLI/blob/master/.github/RELEASING.md).
