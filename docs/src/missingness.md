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

## Counting and assumptions

- `eligible_mask` marks cells selected by rows and columns that are not
  already missing. `mask` marks only induced missing values.
- The requested rate is relative to eligible cells. The number selected is
  rounded to the nearest integer (ties to even), so achieved rates may differ.
- The summary records original, induced and total missing counts. The induced
  overall rate uses all table cells, including those outside the scope; the
  achieved eligible rate uses only eligible cells. A zero denominator yields
  `missing`.
- Conditional on fixed eligibility, sampling is independent of observed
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

MAR, MNAR and contiguous gap mechanisms are subsequent development tasks.
