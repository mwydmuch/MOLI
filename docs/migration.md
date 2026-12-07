# API design and migration

## Design

MOLI separates three concepts that the research code mixed together:

1. **Objective:** a named `Metric` evaluates confusion entries; optional binary
   and linear-fractional definitions describe which optimizers can use it.
2. **Decision rule:** `predict` applies weighted scores, or a fitted/online
   estimator applies its current state to probabilities.
3. **Optimization:** a test-batch optimizer changes predictions jointly;
   a calibration optimizer fits a reusable classifier; an online optimizer
   learns from sequential feedback.

The public API never needs a preallocated output matrix, a stream row index,
experiment wrapper, or dataset runner. All feature-model training remains
outside this package. Probability matrices are always the first argument to
prediction and calibration methods, and tuning parameters are keyword-only.

`moli._core` contains the reusable xcolumns kernels and low-level metric helpers.
`batch.py` and `decisions.py` provide validated adapters. `online.py` consolidates
the working OMMA/OMMALF implementations into one streaming lifecycle.
`metrics.py` carries shared objective definitions; `validation.py` supplies
consistent shape, type, probability, binary-label, and sparse-candidate checks.
No old checkout or experiment module is imported at runtime.

## API mapping

| Old interface | MOLI interface |
|---|---|
| `predict_top_k(p, k)` | `predict(p, k=k)` |
| `predict_weighted_per_instance(p, k, th, a, b)` | `predict(p, k=k or None, threshold=th, weights=a, intercept=b)` |
| `predict_optimizing_macro_f1_score_using_bc(...)` | `BlockCoordinate("macro_f1", k=...).predict(p)` |
| `predict_optimizing_coverage_using_bc(...)` | `BlockCoordinate("coverage", k=...).predict(p)` |
| `find_classifier_using_fw(y, p, metric, k)` | `FrankWolfe(metric, k=...).fit(p, y)` |
| `find_classifier_using_bisection(y, p, A, B)` | `Bisection(A, B).fit(p, y)` |
| `OMMA(m, k, utility_func, ...)` | `OMMA(metric, k=...)` (label count inferred) |
| `OMMALF`, `OMMALFMacro`, `OMMALFMacroAtK` | `SOLO(metric, k=...)` (variant inferred from metric and budget) |
| `predict_online(p, output, i)` + `update_online(y, output, p, i)` | `predict_update(p, y)` or explicit `predict` then `update` |
| `return_meta=True` | `diagnostics_` on batch optimizers |
| old `k=0` | `k=None` |
| old `seed`, `max_iters`, `tolerance` | `random_state`, `max_iter`, `tol` |

Metrics are explicit rather than inferred from function names. For example:

```python
import autograd.numpy as np
from moli import Metric, OMMA, SOLO, fbeta, linear_fractional

custom = Metric("my_utility", lambda tp, fp, fn, tn: np.mean(tp / (tp + fp + fn + 1e-9)))
online = OMMA(custom)
f2 = SOLO(fbeta(2, average="macro"))
pooled = linear_fractional(
    numerator=(2, 0, 0, 0), denominator=(2, 1, 1, 0), average="micro"
)
```

`Metric.function(tp, fp, fn, tn)` must return a scalar. Differentiable objectives
must use autograd-compatible operations. A decomposable macro objective also
supplies a `binary` function returning one utility per label. SOLO additionally
requires `LinearFractional` coefficients in TP, FP, FN, TN order. Its bounds must
bracket the objective's attainable ratios; defaults `[0, 1]` suit the named
ratio metrics. User-defined denominators must be positive on their feasible
domain. Metric evaluation uses a `1e-9` denominator epsilon; SOLO follows the
explicit ratio coefficients without adding this numerical evaluation epsilon.
`score` evaluates normalized per-instance confusion rates, matching optimizer
objectives; ratio offsets therefore do not change meaning with sample size.
`confusion_matrix` returns raw counts by default for inspection. Coverage is a
nondifferentiable special objective supported by its block-coordinate kernel
and evaluation, and is explicitly rejected by gradient-based optimizers.

## Supported inputs

| Interface | NumPy | SciPy CSR | Torch |
|---|---|---|---|
| `predict`, built-in metric evaluation | Yes | Yes | Yes |
| `BlockCoordinate`, `FrankWolfe` | Yes | Yes | Explicitly rejected |
| `Bisection` | Yes | Yes | Yes |
| `OMMA`, `SOLO` | Yes | Yes | Explicitly rejected |

Matrices must be nonempty and two-dimensional, with finite real values.
Integer/bool inputs are promoted to floating point. Paired labels/probabilities
must have the same shape and backend; labels are binary indicator matrices.
Multiclass bisection requires one-hot truth and row-normalized probabilities.
The new interface does not advertise unverified Torch optimizer paths from the
legacy package. Custom Torch metrics must themselves use compatible operations.

For candidate-based CSR prediction, absent entries are excluded rather than
treated as eligible zero-probability labels. Preserve explicit zeros if those
labels must remain eligible. A top-k row with fewer than k candidates raises
`ValueError`. All confusion updates still account for labels absent from the
probability candidate list. CSR inputs are copied, duplicates summed, and
indices sorted; explicit zeros are retained.
Sparse block-coordinate optimization currently rejects custom ratio metrics
with label-vector coefficients because its kernel evaluates candidate subsets;
use dense input for these custom objectives. Scalar-coefficient named metrics
are supported on both backends.

## Online algorithms and parameters

OMMA uses the gradient of the complete running confusion rates, including
pseudocounts. A new stream starts from that gradient. `regularization` initializes
each of TP, FP, FN, TN with the same pseudocount (default 1). Full-state gradients
cost O(number of labels) per update even with sparse input; this is necessary for
arbitrary globally coupled objectives. The input matrix is never densified.

SOLO reuses the projected residual update of OMMALF:

```
residual = numerator(example_confusion) - lambda * denominator(example_confusion)
lambda = project(lambda + learning_rate / (step + offset)**decay * residual)
```

Micro objectives track one lambda. Macro objectives track one lambda per label.
`clock="auto"` uses the global row count for micro and macro top-k, and a per-label
event count for unconstrained macro. An event is nonzero truth or prediction;
TN-dependent metrics or nonzero offsets update every label. `clock="global"`
or `clock="label"` explicitly selects the macro schedule. Scalar micro objectives
always use the global clock. Dense and sparse feedback use the same schedule.
MOLI defaults to `learning_rate=0.5`, `decay=1`, `offset=1`, and `lambda0=0.5`;
set these explicitly to reproduce a particular experiment, since the old
class constructors and experiment drivers did not share the same defaults.

| Old SOLO parameter | MOLI parameter |
|---|---|
| `alpha0` | `learning_rate` |
| `alpha_exp` | `decay` |
| `alpha_offset` | `offset` |
| `alpha_t_multiplier` | Absorb into `learning_rate = alpha0 / alpha_t_multiplier**alpha_exp` |
| `lambda_min`, `lambda_max` | `bounds=(min, max)` |
| `lambda0`, `phi_clip` | `lambda0`, `clip` |
| uniform `initial_confusion_matrix` | `regularization` |
| `etu_variant=True` | `feedback="probabilities"` |

`regularization` affects running confusion statistics and macro top-k denominator
estimates. It does not alter the per-example SOLO residual or override `lambda0`.
Macro top-k uses the research implementation's denominator-normalized gain
heuristic for a coupled sum of ratios; this remains a heuristic. Bounds and
step size should be selected for the user's objective rather than treated as
universal convergence guarantees.

Use `update(y_true, y_pred, proba=...)` for delayed or externally managed feedback;
pass the predictions actually made. `predict_update` and `partial_fit` process
rows in order without seeing future feedback. `partial_fit` discards predictions
after each update. `confusion_` is a snapshot; `n_samples_seen_`, `n_labels_`, and
SOLO's `lambda_`/`label_steps_` expose learned state. Prediction may initialize
the label dimension, but does not consume feedback. `reset()` clears the stream.

## Provenance and deliberate corrections

The batch code was migrated from the xcolumns source in `macro-measures-in-xmlc`
(HEAD `02c8442160258cb0c60257d7759f80494ae3c497`). Online algorithms were adapted
from the working-tree `experiments/omma_wrappers_online_methods.py`, including
current local changes. The three incomplete `xcolumns/omma_*.py` prototypes,
experiment runners, duplicate scripts, saved outputs, and model-training code
were not copied. The source repository was left intact.

The new API intentionally corrects these behaviors:

- OMMA dense prediction uses updated gradients. The old dense lazy path never
  refreshed weights; the nonlazy path accessed nonexistent confusion attributes.
  Sparse pooled objectives now differentiate the full confusion state.
- SOLO uses the same macro event clocks for dense and sparse input. CSR-only
  perturbations to per-example feedback were removed; pseudocounts belong to
  accumulated confusion state. These changes can alter historical macro runs.
- Top-k accepts k equal to the number of labels. Insufficient sparse candidates
  fail clearly instead of creating duplicate label-zero entries.
- Confusion normalization uses the selected reduction axis, and the migrated
  Torch reductions and binary-prediction checks are corrected.
- Unnormalized block-coordinate updates visit every row; metric arguments,
  optimization direction, and updated sparse-row statistics propagate correctly.
- Frank-Wolfe line search includes endpoints and follows the optimization
  direction. Non-finite gradients must not be interpreted as a usable classifier.
- Coverage uses zero-aware failure products, including certain probabilities
  equal to one, and correctly removes the current row before recomputing gains.
- The public `fbeta` uses the standard recall-weighting convention, with
  denominator `(1+beta²)TP + FP + beta² FN`. The old helper swapped FP/FN weights
  for beta other than 1. Zero-rate H-mean now returns zero rather than NaN.

Numerical parity tests contain small fixtures recorded from the old code and
run without importing it. Analytical tests cover algorithm updates, full versus
chunked streams, dense/sparse equivalence with matching candidates, sparse edge
cases, validation, and the above corrections. The old tests' 100,000-example
logistic-regression fixture is not needed for these regression checks.

This is an initial public API, not a drop-in `xcolumns` import shim. Specialized
research helpers remain in the internal source for subsequent public adapters.
It does not promise bit-for-bit replay of experiments that depended on the
corrected bugs or undocumented parameters.

The initial validation suite contains 139 deterministic tests. It exercises
NumPy/CSR and available Torch paths on CPU; GPU execution has not been verified.
