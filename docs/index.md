# MOLI documentation

MOLI (Metric Optimization LIbrary) turns a model's label probabilities into
predictions for a chosen classification metric. For example, the same model
can return three tags per article for precision at three, or a variable
number of tags for macro F1.

Start with the [quick start](intro/quick_start.md), read the
[overview](intro/overview.md) for the objectives behind the algorithms, or
{download}`download the usage notebook <../short_usage_guide.ipynb>`.

## Choose a method

| What do you have? | What do you want to do? | Method |
| --- | --- | --- |
| Probabilities for one or more examples | Rank labels with fixed weights or a fixed budget | [Weighted prediction](api/weighted_prediction.md) |
| Probabilities for a complete test set | Optimize all decisions together without test labels | [Block coordinate optimization](api/block_coordinate.md) |
| Labeled validation examples | Fit a reusable mixture of weighted classifiers | [Frank–Wolfe](api/frank_wolfe.md) |
| Labeled validation examples | Learn a shared cutoff or one per label | [Threshold tuning](api/thresholds.md) |
| A stream of examples | Predict now and update after feedback | [Online algorithms](api/online.md) |

Use the same [metrics](api/metrics.md) to choose an objective and evaluate
the predictions. To inspect errors per label or example, compute the
[confusion matrix](api/confusion_matrix.md).

```{toctree}
:hidden:
:caption: Introduction

intro/overview
intro/quick_start
```

```{toctree}
:hidden:
:caption: Batch methods

api/weighted_prediction
api/block_coordinate
api/frank_wolfe
api/thresholds
```

```{toctree}
:hidden:
:caption: Online methods

api/online
```

```{toctree}
:hidden:
:caption: Evaluation

api/metrics
api/confusion_matrix
```
