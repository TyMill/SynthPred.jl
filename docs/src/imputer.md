# Imputation

```julia
using DataFrames, Dates, Random, SynthPred.Imputer
df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,12)),
               x=[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,missing,12.])
filled, report = impute_advanced(df,"arima";threshold=0.0,strict_causal=true,rng=MersenneTwister(42))
save_imputation_report(report,"report.json")
```

- Simple methods: mean, median, mode, ffill, bfill. No data are changed in place.
- Distribution: Gaussian sampling using observed column statistics; retrospective only.
- ARIMA: conditional least squares ARIMA(1,0,0), fitted on available history.
- RNN: scalar-input Elman recurrent model with truncated backpropagation through time,
  explicit initialization RNG, and up to 256 recent history values.
- Temporal methods assume regular row spacing and unique timestamps; `time_col`
  can be set explicitly. Leading missing values remain missing, and short
  histories use the last observed or previously filled value.
- Legacy advanced methods promote numeric columns to Float64 when imputation
  occurs; strict causal mode retains original observed values in union-typed
  output columns and uses Float64 in model histories.
- Reports contain actual imputed and remaining missing values for each eligible column.
- Protect targets and identifiers using `exclude=[:target,:id]`.
- Do not use global retrospective imputation before validation.

## Strict causal temporal evaluation (v0.3 development)

The registered v0.2.0 API is preserved by the default `strict_causal=false`.
The legacy whole-column missing-rate threshold may use future observation
status, and a column-first shared RNG schedule may allow future gaps in one
column to affect another column's RNN prefix. Legacy temporal forecasting
therefore does not guarantee prefix invariance, even though its fits use
preceding history.

For ARIMA or RNN, set `strict_causal=true` when comparing predictions made
with information available at each timestamp. The new path:

- requires a complete, homogeneous Date/DateTime grid with distinct timestamps
  and uniform spacing; sorts chronologically while retaining input row order;
- evaluates the threshold against the original missing fraction in the
  chronological prefix of each column, including the current missing cell;
- forecasts from contiguous available history, including previous fills; if
  a missing cell is not filled, resets history to avoid compressing time;
- processes rows before columns with the supplied RNG, so perturbing or
  appending a valid future suffix cannot change earlier imputed values for
  fixed schema, row chronology, parameters and initial RNG state;
- preserves observed cells and reports all selected numeric columns with
  original missing values, even if the threshold prevented filling them.

For the usual prefix experiment set `threshold=0.0`, so every gap with prior
contiguous history is attempted. Nonzero thresholds are a different policy
and can leave gaps unfilled. Explicitly exclude targets and identifiers.
Strict mode rejects distribution sampling, and it does not make mean,
median, backward fill or legacy imputation causal. The audit report is an
aggregate after processing: do not use it as a predictive feature.

This is a batch, single-series implementation (not a streaming protocol).
It requires valid inputs; malformed suffix timestamps or observations may
cause the entire call to fail. The guarantee is conditional on a fixed
schema; it does not replace train/validation isolation or justify choosing
hyperparameters after seeing evaluation outcomes.
