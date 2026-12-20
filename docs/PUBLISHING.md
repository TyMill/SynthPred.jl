# Repository publication setup

The documentation and coverage workflows can be tested on pull requests
without repository credentials. Publishing requires repository-owner setup.

## Documenter and GitHub Pages

1. On a trusted local Julia installation, generate a repository-specific
   SSH key pair with DocumenterTools:
   ```julia
   using Pkg
   Pkg.activate(temp=true)
   Pkg.add("DocumenterTools")
   using DocumenterTools
   DocumenterTools.genkeys(user="TyMill", repo="SynthPred.jl")
   ```
2. In [Settings → Deploy keys](https://github.com/TyMill/SynthPred.jl/settings/keys),
   add the public key and enable write access. In
   [Settings → Actions secrets](https://github.com/TyMill/SynthPred.jl/settings/secrets/actions),
   add its Base64 private key as `DOCUMENTER_KEY`. Never commit or share the
   private key.
3. After the maintenance pull request is merged, run CI on `main` if needed.
   The deployment job creates or updates `gh-pages`; ordinary PR jobs only
   build the docs and archive the generated HTML.
4. In [Settings → Pages](https://github.com/TyMill/SynthPred.jl/settings/pages),
   choose **Deploy from a branch**, `gh-pages`, `/ (root)`, and save.
   Verify the generated site at
   [development documentation](https://tymill.github.io/SynthPred.jl/dev/).
   Do not select the branch before it exists.

Documenter deploys future tagged releases to versioned paths. The original
v0.2.0 registration commit predates this deployment workflow: creating its
tag does not by itself deploy the historical version's docs. Until a
versioned site is verified, use the `dev` badge rather than advertising a
nonexistent `stable` page. Do not move the registered tag to the
maintenance commit to obtain a docs build.

## Coverage

Activate the repository at [Codecov](https://app.codecov.io/gh/TyMill/SynthPred.jl)
and store its upload token as the Actions repository secret
`CODECOV_TOKEN`. CI collects coverage from the Julia 1.10/Linux job,
processes only package source files into `lcov.info` and archives the report
even when Codecov credentials are unavailable, such as on fork PRs. When
the token is available, upload failures fail that CI job. The Codecov badge
and relative project coverage check require successful uploads and a
baseline; no coverage percentage is claimed before measuring it.

## TagBot

The standard TagBot workflow listens for JuliaTagBot issue comments and
allows manual dispatch. The same `DOCUMENTER_KEY` enables tag-triggered CI
for future releases. Check repository Actions permissions if TagBot cannot
create releases. After General merges v0.2.0, verify that the tag resolves to
`22ed94973a2acbdeadc8d665d424c23153919fe3`, the registration commit. If the
automatic notification arrived before the workflow was enabled, dispatch
TagBot manually and inspect the resulting tag before treating the release
as published. Never change the registered source tree or create a release
from the development sprint.

References: [Documenter hosting](https://documenter.juliadocs.org/stable/man/hosting/),
[Julia TagBot](https://github.com/JuliaRegistries/TagBot),
[julia-processcoverage](https://github.com/julia-actions/julia-processcoverage).
