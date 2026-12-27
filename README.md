# SynthPred.jl

[![CI](https://github.com/TyMill/SynthPred.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/TyMill/SynthPred.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-source-blue)](docs/src/index.md)
[![Zenodo archive](https://zenodo.org/badge/955290469.svg)](https://doi.org/10.5281/zenodo.15090892)

SynthPred is a Julia package for exploratory analysis, missing-data imputation and lightweight supervised classification. It supports explicit random seeds, training-only feature preprocessing, and auditable missingness reports.

**Status of this branch:** v0.3 development (unreleased; package metadata still reports v0.2.0). See the [development roadmap](ROADMAP_0.3-0.5.md). The Zenodo badge points to the existing archive, not a new v0.3 deposit.

## Installation (Julia ≥ 1.10)

To install from the repository (default branch):

```julia
using Pkg
Pkg.add(url="https://github.com/TyMill/SynthPred.jl.git")
```

For unreleased features documented on this branch, check out `develop/v0.3-v0.5` and work in its local project. For a local checkout, execute `julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'`.

## Validation

The v0.2.0 validation campaign passed the six OS/Julia test configurations, documentation build, a 36-run pilot and a 440-run extended benchmark. The v0.3 development tests are tracked separately in the [development roadmap](ROADMAP_0.3-0.5.md). See [extended validation results](benchmarks/EXTENDED_RESULTS.md) for individual scenario results, reproducibility links and limitations. These experiments do not establish universal superiority.

## Classification

```julia
using SynthPred, DataFrames, Random
using SynthPred.AutoML
train = DataFrame(x=[1.,2.,missing,4.,5.,6.],
                  group=["a","a","a","b","b","b"],
                  target=["low","low","low","high","high","high"])
specs, cv_scores = run_automl(train, :target; nfolds=3, rng=MersenneTwister(42))
model = blend_top_models(specs, select(train, Not(:target)), train.target)
predictions = predict_ensemble(model, DataFrame(x=[2.,5.], group=["a","new"]))
```

The candidate set is Gaussian Naive Bayes and KNN with k = 1, 3, 5, 7. All candidates share stratified folds; preprocessing is fitted inside each training fold. Final prediction uses the fitted schema, training means, scaling and categorical vocabulary. Scores are used for model selection, not unbiased performance reporting. Use a held-out test set or nested CV for evaluation. This is a lightweight search, not an unrestricted AutoML system.

## Imputation

```julia
using SynthPred.Imputer, DataFrames, Dates, Random
df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,12)),
               x=[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,missing,12.])
imputed, report = impute_advanced(df, "arima"; threshold=0.0,
                                  strict_causal=true, rng=MersenneTwister(42))
save_imputation_report(report, "reports/imputation.csv")
```

Simple methods: mean, median, mode, forward fill, backward fill. Advanced methods: Gaussian sampling, ARIMA(1,0,0) conditional least squares and scalar-input Elman RNN trained on past values. The v0.3 development branch adds opt-in `strict_causal=true` for prefix-invariant temporal estimates on a valid regular time grid. Temporal methods assume regular row spacing and unique timestamps; short histories use last observation and leading gaps remain missing. Legacy temporal forecasting uses preceding values, but its whole-column threshold and column-first RNG schedule do not guarantee prefix invariance. Use strict causal mode for time-ordered evaluation. Use `exclude=[:target]` to protect target or identifier columns. Temporal methods process a single series, not multiple interleaved trajectories. Distribution and backward fill are retrospective: never apply them to all data before a predictive validation split. The AutoML pipeline already fits its own missing numeric value replacement and categorical encoding.

See [documentation sources](docs/src/index.md), [changelog](CHANGELOG.md), [release plan](ROADMAP.md), [benchmark protocol](benchmarks/README.md) and [license](LICENSE). Cite the relevant release using [CITATION.cff](CITATION.cff).

## Support and contributions

Use the [support guide](SUPPORT.md) to report reproducible bugs or request help, and see [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, scientific validation and contribution/review requirements. The [v0.3 maintainer review checklist](development/V0.3_MAINTAINER_REVIEW.md) is awaiting human review.
