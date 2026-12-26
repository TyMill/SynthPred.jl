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
the training and test partitions. For ordinary predictive experiments, do not select scope using unobserved
outcomes. For explicit MNAR stress tests, use truth only to construct the
simulated mask and evaluate results, never during fitting or inference.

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

## Value-dependent MNAR

`simulate_mnar` assigns missingness risk from each eligible cell's own original
value. For example, a sensor might be less likely to report high readings:

```julia
truth = generate_synthetic_series(400; rng=MersenneTwister(14))
result = simulate_mnar(truth; columns=[:x], thresholds=Dict(:x=>1.0),
                       odds_ratio=5.0, rate=0.3, rng=MersenneTwister(24))
missingness_summary(result)
# :time is unchanged. Use result.data as model input; truth is for evaluation.
```

Supply one finite numeric threshold per selected column, using that column's
units. A value at or above its column threshold belongs to the high stratum.
All selected columns share a calibrated logistic intercept and odds ratio,
with calibration weighted by the number of eligible cells in each stratum.
The requested rate is an expected overall eligible-cell rate, not a fixed
count or a guarantee of matching rates within each column. An odds ratio
above one favors missing high values; below one favors missing low values.
At equal odds or with only one occupied stratum there is no value-dependent
contrast. Endpoint rates zero and one are deterministic.

Eligible cells must be finite real values; pre-existing `missing` cells are
excluded from calibration and remain missing. Values outside the selected
scope are left untouched. This is a self-masked sensitivity model, not an
identification procedure for real MNAR or a general model of all MNAR mechanisms.
Calibration uses the complete supplied eligible scope. Do not treat this as
an online sensor model or use hidden values, masks, or truth as predictive
features. Split first; record thresholds, odds ratio, input identity, scope,
RNG and masks, and report expected versus observed missingness.

## Contiguous time-series gaps

Use `simulate_gaps` for clustered sensor outages on a regularly sampled
single time series:

```julia
series = generate_synthetic_series(200; rng=MersenneTwister(15))
result = simulate_gaps(series; columns=[:x], time_col=:time,
                       rate=0.25, gap_lengths=3:8, warmup=24,
                       rng=MersenneTwister(25))
missingness_summary(result)
# No induced gaps in the first 24 rows; time is unchanged.
```

Set `gap_lengths=5:5` for fixed-length gaps or a positive integer range
for variable lengths. The timestamp column must contain homogeneous Date
or DateTime values in strictly increasing order without duplicates,
missing timestamps or irregular spacing; sort/regrid explicitly before
calling the simulator. The length unit is a row step on that grid, not a
duration in seconds. Warm-up protects the first table rows from induced
missingness but does not repair original gaps.

The algorithm chooses a feasible length uniformly, then a start uniformly
over available starts for that length in all selected columns. It masks
a contiguous observed block and reserves adjacent available cells as
separators. The resulting maximal **induced** runs cannot overlap, merge
with one another, cross an excluded row or use pre-existing missing cells.
Original gaps can adjoin induced runs in the resulting data. Columns are
masked separately; synchronized outages would require a different mechanism.

The target is the rounded requested fraction of originally observed selected
cells after warm-up exclusion. Greedy placement may stop below target, even
at rate one, due to fragmentation, separators and the minimum length.
It does not guarantee a globally optimal packing or a specified marginal
gap-length distribution. Report achieved rate and realized run lengths
from the returned mask; do not treat the requested fraction as achieved.
This is an offline generator: split the time series before masking for
predictive studies and never pass simulator truth or masks to model fitting.

## Counting and assumptions

- `eligible_mask` marks cells selected by rows and columns that are not
  already missing. `mask` marks only induced missing values.
- The requested rate is relative to eligible cells. In MCAR, the number
  selected is rounded to the nearest integer (ties to even); in MAR and MNAR, the
  rate is the expected fraction under independent Bernoulli draws. In gaps,
  the rounded count is a budget that may not be attainable. Achieved rates
  may differ.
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


## Worked example: chronological holdout

On a checkout of the development branch, run the complete executable example
from the repository root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/holdout_missingness.jl
```

The example generates 96 daily observations of a seasonal signal with Gaussian
noise (seed 101, period 12, amplitude 2, no trend, noise SD 0.5). A known
seasonal phase covariate `:z` is available at every timestamp. The first 48
observations are a complete warm-up prefix; the last 48 form the chronological
holdout. After splitting, it independently corrupts only holdout `:x` with
each of the four mechanisms, at requested rate 0.30:

| Mechanism | Fixed configuration | Mask seed |
|:--|:--|--:|
| MCAR | Fixed-count uniform sampling | 201 |
| MAR | Observed phase `:z`, threshold 0, odds ratio 4 | 202 |
| MNAR | Value of `:x`, threshold 0, odds ratio 4 | 203 |
| Gaps | Separated blocks of 2–5 daily samples | 204 |

The same mask is shared by forward fill (`ffill`) and ARIMA(1,0,0)
(`arima`, with `strict_causal=true` and `threshold=0.0`). Both consume
the concatenation of the observed prefix and the **masked** holdout, never
the held-out truth or simulator masks. Both exclude the timestamp and phase
covariate from imputation. ARIMA is univariate, fits to preceding available
history and uses previous fills when necessary; no test outcomes are used
to select models or tune settings.

The script returns one row per mechanism and method, reporting requested
and achieved eligible-cell rates, counts of induced, filled and unfilled
cells, coverage (finite successful fills divided by induced cells), and
MAE and RMSE in the units of `:x`. Only induced missing cells with finite
estimates enter the errors. With no induced cells, coverage and error scores
are undefined (`missing`); with induced cells but no successful estimates,
coverage is zero and errors are undefined. Observed cells and warm-up rows
are excluded from scoring. The test suite executes this example and checks
its repeatability, observed-value preservation, alignment and scoring.

### Interpretation

This is sequential, online-style **imputation evaluation**, not a frozen
training-only model or a future-horizon forecast. Previously observed
holdout values may inform later estimates. This is appropriate only when
those observations would really be available at the time of estimation.
The whole-holdout MAR/MNAR calibration and gap placement are offline
simulation operations: hidden truth is available to the simulator, not to
the imputer. The complete prefix, regular spacing and synthetic phase
driver are deliberate simplifying assumptions. RNN, retrospective methods,
multiple seeds, predictive model splits and real-data evaluation are not
covered here. Different mechanisms may mask different counts and difficulty
levels; compare methods within each shared mask, not raw error across
mechanisms as though the evaluated points were identical. A single
illustrative run does not support a superiority claim or characterize
performance variability.
