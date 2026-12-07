# MOLI

**Measures Optimization LIbrary** turns conditional label probabilities into
decisions that optimize a chosen classification measure. It accepts probabilities
from an existing model; it does not train the probability estimator.

This initial API migrates xcolumns batch algorithms and the OMMA and SOLO online
algorithms into a standalone package. The numerical batch kernels are reused;
the online implementations are adapted from the experiment implementations.

## Install

```sh
python -m pip install -e '.[test]'
python -m pytest
```

Python 3.10 or newer is required. NumPy and SciPy CSR inputs are supported.
PyTorch is optional (`pip install -e '.[torch]'`) for stateless decisions,
metric evaluation, and multiclass bisection.

## One metric vocabulary

```python
import numpy as np
from moli import BlockCoordinate, FrankWolfe, OMMA, SOLO, predict, score

proba = np.array([[0.8, 0.2, 0.6], [0.1, 0.9, 0.4]])
y = np.array([[1, 0, 1], [0, 1, 0]])

pred = predict(proba, k=1)
pred = BlockCoordinate("macro_f1", k=1, random_state=0).predict(proba)

# Fit a decision rule using a labeled calibration split, then apply it to
# probabilities from a separate test split in real use.
rule = FrankWolfe("macro_f1", k=1, random_state=0).fit(proba, y)
pred = rule.predict(proba)
print(score(y, pred, "macro_f1"))

# Predict each row before learning from its feedback, in stream order.
omma = OMMA("macro_f1", k=1)
online_pred = omma.predict_update(proba, y)
solo = SOLO("micro_f1")
solo.partial_fit(proba, y)
future_pred = solo.predict(proba)
```

| Operation | API | Meaning |
|---|---|---|
| Weighted or top-k decisions | `predict(proba, k=..., weights=..., intercept=...)` | Independent decisions per row |
| Optimize one test batch | `BlockCoordinate(metric, k=...).predict(proba)` | Joint expected-utility optimization |
| Calibrate a reusable rule | `FrankWolfe(metric, k=...).fit(proba, y)` | Randomized classifier for later predictions |
| Multiclass ratio calibration | `Bisection(numerator, denominator).fit(proba, y)` | One-hot output with full class-confusion costs |
| Online gradient updates | `OMMA(metric, k=...)` | Gradient of the running confusion utility |
| Online ratio updates | `SOLO(metric, k=...)` | Projected linear-fractional root tracking |

`k=None` means unconstrained prediction; positive `k` means exactly that many
labels per row. `k=0` is rejected rather than overloaded. Inputs are nonempty 2D
matrices with shape `(n_samples, n_labels)`, finite probabilities in `[0, 1]`, and
binary feedback. Paired inputs must use the same matrix backend.

Named objectives include `macro_f1`, `micro_f1`, and macro/micro variants of
`jaccard`, `precision`, `recall`, `accuracy`, `balanced_accuracy`, `gmean`, and
`hmean`. `BlockCoordinate("coverage", k=...)` optimizes expected label coverage;
`score(y, pred, "coverage")` reports the fraction of labels with a true positive.
Use `available_metrics()` to list objectives, `fbeta(beta, average=...)` for
F-beta, and `Metric` or `linear_fractional` for custom objectives. SOLO requires
a linear-fractional objective; block coordinate optimization requires a
decomposable macro objective. All optimizers maximize their objective.

## Online state and sparse inputs

`predict` applies the current rule without feedback updates. `update(y_true,
y_pred, proba=...)` accepts explicit feedback for already-made predictions.
`partial_fit(proba, y_true)` processes rows sequentially and returns the estimator;
`predict_update(proba, y_true)` additionally returns the predictions made before
each update. `reset()` starts a new stream. Shape/state is initialized on the
first input; `n_samples_seen_` counts feedback rows.

For sparse weighted prediction, block coordinate, Frank-Wolfe, OMMA, and SOLO,
**stored CSR entries define the candidate labels**. Implicit zeros are excluded
from selection; explicit stored zeros remain candidates. Each row must store at
least `k` candidates for top-k selection. This retains the extreme-label
efficiency of xcolumns, but it is not generally equivalent to converting the
same matrix to dense. CSR inputs are copied and canonicalized without modifying
the caller's data. Bisection uses all classes instead of this candidate contract.

SOLO with a macro objective and a positive `k` retains the research code's
denominator-normalized gain heuristic. It is not the same guarantee as scalar
linear-fractional optimization. See [the API and migration notes](docs/migration.md)
for algorithm boundaries and deliberate corrections.

## Source and compatibility

The package has no runtime dependency on xcolumns, the old checkout, experiment
scripts, datasets, or result files. The original low-level modules are retained
under the private `moli._core` namespace for continued migration work. The public
API is the small surface exported from `moli`; `_core` is not a stable interface.

The migrated code retains its original MIT notice in
[`src/moli/_core/LICENSE`](src/moli/_core/LICENSE). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution.
