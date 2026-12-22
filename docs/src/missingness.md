# Controlled missingness

`simulate_mcar` introduces a fixed count of missing cells sampled uniformly
without replacement from the originally observed cells in an explicit scope.
It returns separate ground-truth and masked tables plus aligned Boolean
masks; it does not change the input or impute any observations.

```julia
using SynthPred, Random

truth = generate_synthetic_data(150; rng=MersenneTwister(11))
result = simulate_mcar(truth; columns=[:x, :z], rate=0.3,
                       rng=MersenneTwister(21))
missingness_summary(result)
# Targets are protected because only :x and :z were selected.
# result.data is the only table to pass as experimental model input.
# result.truth and result.mask are reserved for evaluation.
```

For a complete time series with a 24-row warm-up, choose evaluation rows
explicitly without masking the time column:

```julia
series = generate_synthetic_series(153; rng=MersenneTwister(12))
result = simulate_mcar(series; columns=[:x], rows=25:153, rate=0.1,
                       rng=MersenneTwister(22))
```

This example uses row positions; it does not check timestamp order or
regularity. Sort and validate temporal data before choosing a scope.
For predictive experiments, split first and use separate RNGs for masking
the training and test partitions. Do not select eligibility by unobserved
outcomes or use `truth` during fitting.

## Observed-covariate MAR

`simulate_mar` masks eligible cells independently conditional on a protected,
observed numeric driver. For example, suppose a higher value of the observed
feature `:z` makes readings in `:x` more likely to be unavailable:

```julia
truth = generate_synthetic_data(400; rng=MersenneTwister(13))
result = simulate_mar(truth; columns=[:x], covariate=:z, threshold=0.0,
                      odds_ratio=4.0, rate=0.3, rng=MersenneTwister(23))
missingness_summary(result)
# :z remains observed and :target is not selected.
```

With a finite threshold, the high stratum is defined by driver values greater
than or equal to that threshold. For interior rates, its missingness odds are
`odds_ratio` times the low-stratum odds. The probabilities are logistic
functions of a common intercept and the log odds ratio; the intercept is
calibrated against the eligible **cell** counts in each stratum so the
expected eligible-cell fraction equals the requested rate. The realized
fraction is random. Ratios above one increase high-stratum risk; ratios below
one reverse it. A ratio of one gives equal independent Bernoulli probabilities.
At rates zero and one, all probabilities are zero and one, respectively.

The driver must be finite and observed in every selected row and must never
be among the masked columns. The induced mask does not depend on the values
being hidden, conditional on eligibility and the observed driver. This is a
specific controlled MAR experiment, not evidence that real data have a MAR
mechanism. The two-stratum model is intentionally simple; it does not model
arbitrary continuous or multivariate dependencies. Record the driver,
threshold, odds ratio, input identity, scope, RNG and realized masks.
Calibration uses the whole supplied scope, including its distribution and
pre-existing eligibility. This is not a prefix-causal generator; for
predictive experiments split first, and choose a driver and threshold using
only information available under the intended prediction protocol.

## Counting and assumptions

- `eligible_mask` marks cells selected by rows and columns that are not
  already missing. `mask` marks only induced missing values.
- The requested rate is relative to eligible cells. In MCAR, the number
  selected is rounded to the nearest integer (ties to even); in MAR, the
  rate is the expected fraction under independent Bernoulli draws.
  Achieved rates may differ.
- The summary records original, induced and total missing counts. The induced
  overall rate uses all table cells, including those outside the scope; the
  achieved eligible rate uses only eligible cells. A zero denominator yields
  `missing`.
- In MCAR, conditional on fixed eligibility, sampling is independent of observed
  values, but indicators are not independent because the count is fixed.
  This does not establish that pre-existing gaps are MCAR. Missing values
  are identified by Julia's `missing` sentinel; NaN/Inf are not silently
  converted into missing observations.
- Selection order is normalized to input table column order and ascending
  row positions. Record the input table identity and row order, selected
  scope, RNG type, seed, requested rate and actual mask for reproducibility.
  Exact RNG sequences across Julia versions are not promised.
- The output has separately copied column vectors; objects inside cells are
  not deep-copied. Treat its tables and masks as read-only snapshots.
  The implementation uses memory proportional to the table and eligible
  cell count; it is not a streaming implementation.

MNAR and contiguous gap mechanisms are subsequent development tasks.
