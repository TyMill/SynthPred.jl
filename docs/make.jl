using Documenter, SynthPred
makedocs(
    sitename="SynthPred.jl",
    modules=[SynthPred.Exploration, SynthPred.Imputer, SynthPred.AutoML],
    pages=["Home"=>"index.md","Exploration"=>"exploration.md","Imputer"=>"imputer.md",
           "AutoML"=>"automl.md","API Reference"=>"api.md"],
    checkdocs=:none,
    remotes=nothing
)


# CI builds every PR, but deploys only trusted main/tag workflows.
if get(ENV, "SYNTHPRED_DEPLOY_DOCS", "false") == "true"
    isempty(get(ENV, "DOCUMENTER_KEY", "")) &&
        error("DOCUMENTER_KEY must be configured for GitHub Pages deployment")
    deploydocs(
        repo="github.com/TyMill/SynthPred.jl.git",
        devbranch="main",
        branch="gh-pages",
        push_preview=false,
    )
end
