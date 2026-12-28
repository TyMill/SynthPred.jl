# SynthPred.jl — development sprint, v0.3–v0.5

**Window:** 2026-12-19 through 2027-01-18 (Europe/Warsaw).
**Baseline:** v0.2.0 registration commit 22ed94973a2acbdeadc8d665d424c23153919fe3.
**Working branch:** develop/v0.3-v0.5. Keep the registered baseline and its tags immutable.
All dates are targets, not release claims.

## Research direction

Develop a reproducible, leakage-aware framework for investigating how missingness affects predictive modelling, particularly environmental time series. Compare credible existing Julia tools and simple baselines instead of claiming universal superiority. Distinguish causal/prefix-only imputation from retrospective imputation. Preserve observed entries and report unfilled values and warm-up requirements.

## v0.3.0 — Data and missingness (Dec 19–28)

- [x] Audit current public API, package tests, and existing benchmark protocols; record compatibility requirements. See [baseline audit](development/BASELINE_AUDIT_2026-12-19.md).
- [x] Design and implement seeded synthetic data generation, including a documented `generate_synthetic_data` example; preserve RNG isolation. [PR #23](https://github.com/TyMill/SynthPred.jl/pull/23), [CI 50460981352](https://github.com/TyMill/SynthPred.jl/actions/runs/50460981352): all six test configurations and docs succeeded.
- [ ] Maintainer review of generator scientific assumptions, API and AI-assisted outputs (required before v0.3 release; not completed by CI). Review questions and evidence are organized in the [v0.3 maintainer review checklist](development/V0.3_MAINTAINER_REVIEW.md); all reviewer decisions remain pending.
- [x] Implement controlled MCAR, observed-covariate MAR, and value-dependent MNAR simulations with explicit assumptions, ground truth, mask provenance, and achieved missingness.
  - [x] Fixed-count MCAR and shared result/eligibility contract. [PR #24](https://github.com/TyMill/SynthPred.jl/pull/24), [CI 50597873953](https://github.com/TyMill/SynthPred.jl/actions/runs/50597873953): all six test configurations and docs succeeded (156 assertions confirmed in Julia 1.10/macOS logs; 64 new). Fixed-count sampling is conditional on observed-cell eligibility; scientific assumptions remain subject to maintainer review.
  - [x] Observed-covariate MAR simulation: two-stratum odds-ratio mechanism with expected-rate calibration and regression tests. [PR #26](https://github.com/TyMill/SynthPred.jl/pull/26), [CI 50997969410](https://github.com/TyMill/SynthPred.jl/actions/runs/50997969410): all six test configurations and docs succeeded (236 assertions in each test configuration, including 80 new MAR assertions). Whole-scope calibration is not prefix-causal; scientific review remains pending.
  - [x] Value-dependent MNAR simulation: self-masking with per-column thresholds, expected-rate calibration and regression tests. [PR #27](https://github.com/TyMill/SynthPred.jl/pull/27), [CI 51273937864](https://github.com/TyMill/SynthPred.jl/actions/runs/51273937864): all six configurations and docs succeeded (310 assertions per test configuration, including 74 new MNAR assertions). Whole-scope calibration is not prefix-causal; the two-stratum assumptions and use in scientific evaluation remain subject to maintainer review.
- [x] Implement contiguous and variable-length time-series gaps, explicit warm-up and timestamp ordering checks. [PR #28](https://github.com/TyMill/SynthPred.jl/pull/28), [CI 51533701060](https://github.com/TyMill/SynthPred.jl/actions/runs/51533701060): all six configurations and docs succeeded (402 assertions per test configuration, including 92 new gap assertions). Greedy placement may underfill the target; regular-grid and unsynchronized per-column outage assumptions remain subject to review.
- [x] Define input/schema validation and adversarial tests of no observed-value modification, mask consistency, no future information use in strict causal mode, and reproducibility. Simulator invariants validated in PRs #24, #26–28; strict causal temporal imputation validated in PR #29. This is scoped to the implemented mechanisms and valid fixed-schema time grids, not a proof of end-to-end fold isolation.
  - [x] Audit the whole-table missing-rate threshold and shared column-first RNG in `impute_advanced`: opt-in strict causal implementation with prefix-local gating, chronological RNG scheduling and observed-value preservation. [PR #29](https://github.com/TyMill/SynthPred.jl/pull/29), [CI 51746211712](https://github.com/TyMill/SynthPred.jl/actions/runs/51746211712): all six configurations and docs succeeded (461 assertions per test configuration, including 59 new strict-causal assertions). Legacy default is retained; strict mode must be selected for predictive evaluation. Scientific review of prefix-threshold and history-reset policies remains pending.
- [x] Document missingness mechanisms, limitations and a complete worked example with holdout evaluation. [PR #30](https://github.com/TyMill/SynthPred.jl/pull/30), [CI 51917819605](https://github.com/TyMill/SynthPred.jl/actions/runs/51917819605): all six test configurations and docs succeeded (571 assertions per test configuration, including 110 new example assertions). The executable `examples/holdout_missingness.jl` compares forward fill and strict causal ARIMA on four shared holdout masks and reports achieved rates, coverage and conditional MAE/RMSE. The example is sequential imputation with a complete warm-up prefix, not frozen-model prediction; scientific review remains pending. CI output confirmed repeatability within each environment but different realized masks and errors between the Julia 1.10 and current Julia 1 matrix entries. Pin environment versions for later research experiments.
- [x] Add contribution, support and AI-assisted development disclosure guidance; record actual AI contributions and human review status without implying review occurred. [PR #31](https://github.com/TyMill/SynthPred.jl/pull/31), [CI 52076810141](https://github.com/TyMill/SynthPred.jl/actions/runs/52076810141): all six test configurations and docs succeeded (571 assertions per test configuration, unchanged from PR #30). See [contribution guidance](CONTRIBUTING.md) and [support guidance](SUPPORT.md) for reproducible reports, validation, provenance and scientific review requirements. Detailed AI contribution records are maintained for the maintainer; existing disclosure is retained. No human review or release approval has been established.
- [ ] Release gate: the technical acceptance criteria below are satisfied as of Dec 28, 2026; human maintainer review and actual release approval remain pending. No new release or version bump. Keep the v0.3 snapshot and carry the unresolved approval into the v0.4 phase.
  - [x] Technical gate: baseline API/source comparison, preserved legacy behavior, existing and new tests, version-specific unreleased changelog and [readiness assessment](development/V0.3_READINESS_2026-12-28.md). [PR #32](https://github.com/TyMill/SynthPred.jl/pull/32), [CI 52247780738](https://github.com/TyMill/SynthPred.jl/actions/runs/52247780738): all six configurations and docs succeeded (628 assertions per configuration, 57 new compatibility assertions). No regression identified within the tested and statically compared scope. Validated test/source snapshot: [5387f48](https://github.com/TyMill/SynthPred.jl/commit/5387f48fdee7d30012ad8a6a1feb49ba0bed39e9).

## v0.4.0 — Prediction and evaluation (Dec 29–Jan 7)

- [ ] Audit model selection and preprocessing boundaries; explicitly separate fit, transform and predict stages and training-only parameters.
- [ ] Implement deterministic time-ordered splits/rolling-origin validation alongside existing stratified CV; add grouped splits only if justified.
- [ ] Integrate fold-local preprocessing/imputation; exercise future-perturbation, target exclusion, schema drift and train/test isolation tests.
- [ ] Add appropriate classification and imputation metrics (balanced accuracy, macro-F1, MAE, RMSE, coverage) with explicit undefined cases and per-fold provenance.
- [ ] Design fair baseline comparison against simple approaches and existing Julia ecosystem implementations (e.g. Impute.jl/MLJ where suitable); keep integrations optional when possible.
- [ ] Update holdout and time-series examples; distinguish tuning from final independent evaluation.
- [ ] Gate: seed repeatability, leakage regression tests, CI matrix and documented benchmark limitations.

## v0.5.0 — Research workflow (Jan 8–18)

- [ ] Specify a concrete research question and predefine evaluation protocol, splits, missingness levels, models and metrics before using final test results.
- [ ] Add a configuration-based experiment runner and machine-readable result export.
- [ ] Capture seed, parameters, package/Julia versions, data identity/checksum, split/mask provenance, failures and environment metadata in reproducibility manifests.
- [ ] Select an appropriately licensed public environmental dataset with documented source, missingness and limitations; no private data.
- [ ] Run a real-data research case study plus synthetic controls. Report coverage, variability, failure cases, comparative results and honest limits; do not cherry-pick or fabricate results.
- [ ] Include reproducible benchmark scripts, independent held-out evaluation and repeatability checks; runtime/memory results only when measured with a documented protocol.
- [ ] Prepare documentation, changelog, citation metadata and reproducibility checklist; identify opportunities for genuine researcher feedback.
- [ ] Gate: independently executable workflow, all applicable tests/CI green, verified artifact provenance and a candid readiness/limitations report.

## Daily workflow and acceptance rules

1. Read the current working branch, this checklist, changes since the last run, open PRs/issues and the latest available CI state. Pick the next incomplete high-priority item, not an arbitrary number of commits.
2. Make a coherent substantive change with tests and documentation. Prefer 1–3 logically separable commits per productive day; no empty, cosmetic-only, backdated, fabricated, misleading or artificially fragmented commits to inflate activity. Record the AI-assisted nature and verified testing status.
3. Keep changes on the working branch or a scoped feature branch with a PR targeting it. Never overwrite user changes, force push, alter registered tags, or push to main. Do not edit any other repository or submit new registry registrations without explicit approval.
4. Execute the available package tests and use CI to verify the result; distinguish pending, unexecuted and passing checks. If a change breaks CI, prioritize diagnosing and fixing it. If access or validation is unavailable, report the blocker instead of claiming success. Do not repeatedly submit identical work.
5. Update the checklist based on demonstrably completed work; report commit SHAs/PR links, test status, outstanding risks and the next step. Do not manufacture research evidence, users, reviews, credentials, citations or activity history. A day without an appropriate change may have zero commits.
6. Each version is a release candidate until its gate is satisfied and the maintainer reviews it. Maintain version boundaries with reviewed snapshots/PRs; no autonomous merging to main, publishing, tagging or registry submission. Do not bump version solely to meet the calendar.
7. At sprint end, deliver a factual research-readiness assessment, reproducible results, unresolved issues and a publication plan. JOSS readiness depends on its then-current official scope, development and research-use requirements; the sprint does not guarantee eligibility. Involve the maintainer in core research/design decisions and genuine review; explicitly disclose actual AI-assisted work as required.

## Publication direction

Provisional working title: "SynthPred.jl: A reproducible and leakage-aware framework for missing-data experimentation in environmental time series and predictive modelling."

The article should describe a real scientific use case and software contribution grounded in validated results, existing ecosystem comparisons and limitations. No submission is implied by this roadmap.
