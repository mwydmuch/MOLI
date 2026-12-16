# Overview

## From probabilities to decisions

In multi-label classification, an example can have several labels. A news
article might belong to both *technology* and *science*. A classifier
estimates a probability for each possible label. MOLI uses those
probabilities to decide which labels to show.

For $n$ examples and $m$ labels, `y_proba` is an $n \times m$ matrix with
entries $p_{ij} \approx P(y_j = 1 \mid x_i)$. A row can sum to more than
one. The true labels `y_true` and the predictions `y_pred` have the same
shape, with a one for each positive label. Keep the columns in the same
order during fitting, prediction and evaluation.

For a fixed budget of $k$ tags per article, choosing the $k$ most probable
tags maximizes expected precision at $k$. A tag with a small but consistent
audience might never appear. To give that tag as much weight as a common
one, consider a macro-averaged metric.

## How a metric weights labels

For each label $j$, let $C_j = (TP_j, FP_j, FN_j, TN_j)$ count true
positives, false positives, false negatives and true negatives. A
label-wise utility combines scores computed independently for each label.
For example, macro F1 averages the F1 scores of the $m$ labels.

$$
\mathrm{macro\ F}_1 =
\frac{1}{m}\sum_{j=1}^m
\frac{2 TP_j}{2 TP_j + FP_j + FN_j}.
$$

Micro F1 pools the counts before computing the ratio.

$$
\mathrm{micro\ F}_1 =
\frac{2\sum_j TP_j}{2\sum_j TP_j + \sum_j FP_j + \sum_j FN_j}.
$$

A false negative for a rare tag can have a large effect on its individual
F1. Under micro F1, that error contributes one false negative to the pooled
counts, just like a missed common tag. This difference affects how MOLI
allocates a limited number of predictions.

The [confusion matrix](../api/confusion_matrix.md) functions compute these
entries. The [metrics](../api/metrics.md) module evaluates scores and
describes their averaging rule, direction of optimization and dependence
on true negatives. Use `metrics.get_metric_info(metric)` to inspect these
properties.

## Batch methods

- **[Weighted prediction](../api/weighted_prediction.md)** scores each
  label $j$ using $a_j p_{ij} + b_j$. The same weights can be applied to
  each row independently. Setting all slopes to one and intercepts to zero
  gives the usual top-$k$ ranking.
- **[Block coordinate optimization](../api/block_coordinate.md)** uses the
  probabilities of a fixed batch to estimate its confusion entries. It
  changes one row at a time while holding the others fixed. Use it when
  decisions can wait until you have the full batch.
- **[Frank–Wolfe](../api/frank_wolfe.md)** uses validation labels and
  probabilities to fit a mixture of weighted classifiers. It samples a rule
  for each new example. Supply a seed for reproducible predictions.
- **[Threshold tuning](../api/thresholds.md)** searches validation scores
  for cutoffs. With macro F1, the search runs separately for each label.
  With micro F1, it runs once across all labels.

For the last two methods, reserve separate examples for evaluation. Reusing
the labels that determined a classifier or its cutoffs can give an
optimistic score.

## Online methods

In a stream, each decision becomes final before feedback arrives.
[Online classifiers](../api/online.md) update a small amount of state from
the predictions and feedback. They can learn from the labels as they
arrive or use the estimated probabilities as fractional targets.

**OMMA** uses the gradient of a differentiable metric to update label
weights. **Greedy** compares the expected utilities of predicting and
omitting a label. Both can enforce a fixed budget. **SOLO** tracks the
ratio underlying a linear-fractional metric such as Jaccard or F1.
**OFO** computes F1 thresholds from accumulated counts. Both threshold
methods can select any number of labels.

## Backends and sparse candidates

NumPy arrays and PyTorch tensors represent every label. For a SciPy
`csr_matrix`, only explicitly stored probabilities are candidates,
including stored zeros. Even a top-$k$ rule can return fewer than $k$
labels on a short row. A positive label missing from the candidate set
still contributes a false negative when evaluating the prediction.

Online methods keep state in NumPy on the CPU and return tensor
predictions on the input device. For sparse workloads, set
`MOLI_NUMBA_CACHE=1` to cache compiled kernels or `MOLI_NUMBA_PARALLEL=1`
to enable parallel sparse prediction before importing MOLI.

## Migrating from xCOLUMNs

The metrics, confusion matrix and weighted prediction modules keep their
names under `moli`. Import the block coordinate and Frank–Wolfe modules
from `moli.batch`. A built-in score or its `_on_conf_matrix` counterpart
can be passed directly to an optimizer. F-beta consistently weights false
negatives by $\beta^2$, including when $\beta \ne 1$.

## Papers

- **Block coordinate optimization.** Erik Schultheis, Marek Wydmuch,
  Wojciech Kotłowski, Rohit Babbar and Krzysztof Dembczyński.
  [Generalized test utilities for long-tail performance in extreme multi-label classification](https://arxiv.org/abs/2311.05081).
  NeurIPS 2023.
- **Frank–Wolfe.** Erik Schultheis, Wojciech Kotłowski, Marek Wydmuch,
  Rohit Babbar, Strom Borman and Krzysztof Dembczyński.
  [Consistent algorithms for multi-label classification with macro-at-k metrics](https://arxiv.org/abs/2401.16594).
  ICLR 2024.
- **OMMA.** Wojciech Kotłowski, Marek Wydmuch, Erik Schultheis,
  Rohit Babbar and Krzysztof Dembczyński.
  [A General Online Algorithm for Optimizing Complex Performance Metrics](https://proceedings.mlr.press/v235/kotlowski24a.html).
  ICML 2024.
- **SOLO.** Wojciech Kotłowski, Marek Wydmuch and Krzysztof Dembczyński.
  [Online Maximization of Non-Decomposable Test and Population Utilities](https://openreview.net/forum?id=IT4rHivVsd).
  NeurIPS 2026.
