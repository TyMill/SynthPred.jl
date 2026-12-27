# SynthPred.jl

Exploratory analysis, missingness handling, and lightweight classification in Julia.
Requires Julia 1.10 or later. Installation from the repository (default branch):

```julia
using Pkg
Pkg.add(url="https://github.com/TyMill/SynthPred.jl.git")
```

For the unreleased features documented on this development branch, check out
`develop/v0.3-v0.5` and activate its local project before running the examples.

For model selection use the AutoML module directly on unimputed features;
it fits preprocessing separately inside each fold. For prefix-only temporal evaluation, use
`impute_advanced(...; strict_causal=true)` in the v0.3 development branch;
the legacy whole-column threshold does not guarantee prefix invariance.
See the module guides for boundaries and examples. The v0.2.0 validation
campaign is historical; the development features on
this branch have not been released. Consult the repository README and
development roadmap for current scope, validation evidence and contribution
guidance.
