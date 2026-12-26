# Changelog

## Unreleased — v0.3 development

- Add an executable chronological missingness holdout example comparing forward
  fill and strict causal ARIMA on shared masks for MCAR, MAR, MNAR and gaps;
  report achieved rates, finite-fill coverage and conditional MAE/RMSE.

- Add opt-in strict causal temporal imputation with prefix-local missing-rate
  gating, chronological row-first RNG scheduling, regular-grid validation,
  contiguous history after unfilled gaps, and original-value preservation.
  Keep legacy behavior for compatibility and document its leakage boundary.

- Add reproducible contiguous time-series gap simulation with a validated
  regular time grid, protected warm-up, fixed or variable gap lengths, and
  explicit eligible-cell budget and underfill semantics.

- Add self-masked MNAR simulation with per-column thresholds and a common
  calibrated two-stratum odds ratio, reusing the MAR probability calibration
  and mask provenance contract. Validate eligible numeric values and document
  expected-rate semantics and hidden-value restrictions.

- Add observed-covariate MAR simulation with protected driver, two-stratum
  odds-ratio control, calibrated expected missingness, independent Bernoulli
  masks and deterministic RNG support. Document non-causal calibration scope.

- Add fixed-count MCAR simulation with explicit observed-cell eligibility,
  separate ground truth and masked data, mask provenance and achieved rates.
  Preserve input, excluded columns and existing missing cells.

- Add complete seeded synthetic binary classification and regularly sampled
  AR(1)/seasonal-trend data generators, with local RNGs, input validation,
  regression tests and API documentation. Existing v0.2.0 benchmark code is unchanged.

## 0.2.0 — Unreleased

- Fixed incorrect Random and Statistics UUIDs; simplified dependencies.
- Training-fold-only transformations, shared stratified folds, seeded candidate
  search, expanded KNN grid, fitted-schema inference, and deterministic vote ties.
- Replaced fragile external temporal forecasting calls with explicit causal
  ARIMA(1,0,0) and Elman RNN implementations; no use of future rows.
- Corrected simple fill, numeric conversion, missingness reporting and time
  column handling. Added remaining-missing audit counts.
- Added regression tests, CI matrix and documentation build.
- Changed run_basic_tests to return a results table; selection requires at
  least two rows/classes, and prediction validates feature columns.
- This is not a validated release until CI and benchmark gates pass.
