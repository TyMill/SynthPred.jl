# Getting support

Start with the [documentation sources](docs/src/index.md) and the
[development roadmap](ROADMAP_0.3-0.5.md). For missingness experiments, see
the [mechanisms and worked example](docs/src/missingness.md); for causal
imputation, see the [imputation guide](docs/src/imputer.md).

Search [existing GitHub issues](https://github.com/TyMill/SynthPred.jl/issues)
before opening a new one. Use an issue for reproducible bugs, questions
not resolved by the documentation, or proposed features. For code changes,
see [CONTRIBUTING.md](CONTRIBUTING.md). Responses are best-effort; no
response time or dedicated helpdesk is promised.

## Reproduce the problem

If using a local source checkout, run commands from its root:

```sh
git rev-parse HEAD
git status --short
julia --project=. --startup-file=no -e 'using Pkg, InteractiveUtils; versioninfo(); Pkg.status(; mode=Pkg.PKGMODE_MANIFEST)'
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

If using an installed package, use its active Julia environment instead of
the repository project. Report the package version and, for development
checkouts, the exact commit and whether the working tree is modified. The
v0.3 development branch still carries the v0.2.0 project version until a
release is approved; a package version alone cannot identify its code.

For a minimal check of the development missingness API:

```julia
using SynthPred, Random

truth = generate_synthetic_series(24; rng=MersenneTwister(11))
result = simulate_mcar(truth; columns=[:x], rows=7:24, rate=0.25,
                       rng=MersenneTwister(21))
missingness_summary(result)
```

This example uses only synthetic input and the development API. Replace the
signal, method and parameters with the smallest safe reproduction of the
actual failure; do not attach real confidential data or substitute synthetic
results for the observed problem.

## Suggested issue content

Copy these fields into a new issue when applicable:

- **Summary:** what failed, or what behavior is requested?
- **Version and environment:** Julia version, platform, package version,
  source commit or installation method, relevant dependency versions.
- **Minimal reproduction:** runnable Julia code, exact command, input schema
  and a small permissible fixture; include RNG type/seed and parameters
  for stochastic behavior.
- **Expected vs. actual behavior:** observed output or error/stack trace,
  including exact reproduction steps. Indicate whether the result repeats.
- **For temporal/missingness cases:** time order, grid interval, feature and
  target/exclusion columns, original missing cells, chosen scope, induced
  mask and achieved count/rate. Specify causal vs. retrospective use;
  include enough train/test provenance to diagnose possible leakage.
- **Validation:** tests or diagnostics actually attempted, with their outcomes
  and a CI run link if available. State what could not be reproduced.

For suspected information leakage, a useful reproduction holds a past prefix
fixed while changing only the valid future suffix and compares earlier output.
For predictive models, also identify which data were used for preprocessing,
model selection and final evaluation. Do not post holdout truths from restricted
research datasets.

## Privacy and sensitive reports

Public issues are public records. Before posting commands, outputs, data or
environment details, remove credentials, tokens, private URLs, identifying
paths, personal information and any data you do not have permission to share.
For a suspected vulnerability or sensitive disclosure, do not post exploit
details or private data in a public issue; use an established private
communication channel with the maintainer if one is available, or ask for
a safe way to report without including sensitive details.
