# Contributing to SynthPred.jl

SynthPred.jl is an MIT-licensed Julia research-software project. Contributions
that improve correctness, reproducibility, documentation and scientific
validation are welcome. Read the [support guide](SUPPORT.md) before reporting
a defect or requesting help.

## Development setup

Use Julia 1.10 or later. This guide applies to the v0.3–v0.5 development
branch, not to an already registered package version.

From a local checkout of the repository, create your own feature branch from
`develop/v0.3-v0.5`. Run the following commands from the repository root:

```sh
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. --startup-file=no examples/holdout_missingness.jl
julia --project=docs --startup-file=no -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate(); include("docs/make.jl")'
```

The example is a synthetic demonstration, not a performance benchmark.
Use the documentation commands only to build locally; publication is a
separate maintainer decision. The CI workflow tests Julia 1.10 and the latest
stable Julia 1.x on Linux, macOS and Windows and builds the documentation.
A successful CI run is evidence of execution on those environments, not
of scientific validity or independent maintainer review.

The [development roadmap](ROADMAP_0.3-0.5.md) describes the work in progress.
Use an issue to discuss changes to public APIs, statistical assumptions,
new dependencies, data licensing or predictive evaluation protocols before
undertaking large changes. Do not modify the registered release, historical
tags or archived benchmark results.

## Pull request requirements

- Keep changes focused and use meaningful commit messages. Submit the pull
  request to the development branch unless the maintainer directs otherwise.
- Preserve the existing package UUID, supported Julia versions and public
  API, or explicitly discuss and document a proposed compatibility break.
  Update the unreleased changelog for user-facing changes.
- Add regression tests near the relevant existing tests in `test/`. Include
  boundary cases and a minimal reproduction of any bug fixed. Test with
  explicit local RNGs rather than relying on ambient random state.
- Update the guide in `docs/src/` and docstrings when behavior changes.
  Clearly distinguish new development features from released behavior.
- Describe commands actually executed, results and skipped or unexecuted
  tests. Link to the exact CI run and commit where available. Record failures
  and limitations rather than treating an incomplete run as a pass.
- Do not commit transient local environments, large generated outputs,
  secrets or private datasets. Deliberately maintained reproducibility locks
  and small fixtures should be reviewed separately. If an experiment needs data, provide the original source/version,
  license and acquisition instructions; use a small redistribution-safe
  fixture for tests. A contributor must have the right to submit all material
  under the project's [license](LICENSE).

### Scientific and leakage checks

For changes to generators, simulators, imputers or predictive models:

- State the data-generating assumptions, parameter domains, randomness and
  expected vs. realized quantities. Do not infer the missingness mechanism of
  real data from a synthetic mask.
- Define eligible cells, original missing cells, induced mask and evaluation
  denominator; protect observations, timestamps and targets outside scope.
- For time-ordered prediction, specify the information available at each
  timestamp. Split before fitting, imputation or tuning; never let held-out
  truth, simulator provenance masks or later observations affect a forecast
  where unavailable. The observed missingness status of available inputs is
  distinct from hidden simulator provenance.
  Distinguish sequential imputation with newly observed history from fixed
  model prediction and retrospective imputation.
- Report successful fills, failures and undefined scores alongside conditional
  errors. Compare methods on shared masks and evaluation sets; describe any
  difference in coverage. Do not claim general superiority from an example.
- For a research experiment, record exact Julia and dependency versions,
  source commit, data identity, split/mask provenance, RNG type, seeds and
  settings. Report all planned runs and their failures. A seed alone is not
  a cross-version reproducibility guarantee.

The [v0.3 maintainer review checklist](development/V0.3_MAINTAINER_REVIEW.md)
provides the release-specific scientific questions and evidence.

## AI-assisted contributions and review

AI-assisted implementation, test design, documentation and audit work have
been used during this development sprint; see the existing
[baseline audit](development/BASELINE_AUDIT_2026-12-19.md). The same
correctness, license, privacy and scientific requirements apply to assisted
and unassisted work.

For substantive AI-assisted contributions, maintain a truthful record of
the tool and model (exact identifier if known), scope of assistance,
source/commit or PR, validation actually performed and human review status.
Provide the record to the maintainer for the project's contribution and
publication disclosure records; use public disclosure when required by
the repository, license, venue or funding policy. Detailed model/tool
identifiers need not be repeated in every commit message. If the identifier
is unavailable, record that fact. Do not include private prompts or secrets.

Contributors must inspect the proposed changes, check provenance and
licensing, and describe unverified claims as such. Never present generated
tests, citations, reviews, data, execution logs or results as genuine
observations unless independently supported. Do not upload unpublished or
restricted data to unapproved AI services.

The maintainer is responsible for evaluating the scientific assumptions,
reviewing the actual outputs, and approving release decisions. Automated
tests, AI inspection and an automation-generated PR are not human review.
A missing review remains pending; do not identify a human as reviewer unless
that review actually occurred. Preserve prior disclosure records and give
an accurate consolidated disclosure in publication artifacts when required.
