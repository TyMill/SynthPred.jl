module SynthPred

include("Exploration.jl")
include("Imputer.jl")
include("AutoML.jl")
include("SyntheticData.jl")
include("Missingness.jl")

using .Exploration
using .Imputer
using .AutoML
using .SyntheticData
using .Missingness

export Exploration, Imputer, AutoML, SyntheticData, Missingness
export generate_synthetic_data, generate_synthetic_series
export MissingnessResult, simulate_mcar, simulate_mar, simulate_mnar, simulate_gaps, missingness_summary

end
