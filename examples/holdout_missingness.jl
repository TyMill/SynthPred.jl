# Run from the repository root:
# julia --project=. examples/holdout_missingness.jl
module HoldoutMissingnessExample

using SynthPred, DataFrames, Random, Statistics
using SynthPred.Imputer: impute_simple, impute_advanced

# All settings are fixed before evaluation. The known seasonal driver is
# observed even when x is unavailable; neither imputer uses it as a feature.
function holdout_cases()
    truth = generate_synthetic_series(96; process=:seasonal_trend, period=12,
                                      trend=0.0, noise_sd=0.5,
                                      rng=MersenneTwister(101))
    truth.z = sin.(2π .* (1:nrow(truth)) ./ 12)
    train = truth[1:48, :]
    test = truth[49:end, :]

    # Split before imposing missingness. Each mechanism has its own RNG.
    cases = (
        simulate_mcar(test; columns=[:x], rate=0.30,
                      rng=MersenneTwister(201)),
        simulate_mar(test; columns=[:x], covariate=:z, threshold=0.0,
                     odds_ratio=4.0, rate=0.30, rng=MersenneTwister(202)),
        simulate_mnar(test; columns=[:x], thresholds=Dict(:x=>0.0),
                      odds_ratio=4.0, rate=0.30, rng=MersenneTwister(203)),
        simulate_gaps(test; columns=[:x], time_col=:time, rate=0.30,
                      gap_lengths=2:5, rng=MersenneTwister(204)),
    )
    return train, cases
end

# The only inputs here are the observed history and masked holdout.
# Retain the train prefix for warm-up and keep the already sorted row order.
function impute_holdout(train, masked)
    input = vcat(train, masked)
    forward = impute_simple(input, "ffill"; exclude=[:time, :z])
    arima, _ = impute_advanced(input, "arima"; time_col=:time,
                              exclude=[:z], strict_causal=true, threshold=0.0,
                              rng=MersenneTwister(301))
    test_rows = (nrow(train) + 1):nrow(input)
    return (ffill=forward[test_rows, :], arima=arima[test_rows, :])
end

# Scores are conditional on a successful finite prediction of an induced
# missing cell. Report coverage separately, including undefined cases.
function score_hidden(truth, predicted, mask)
    length(truth) == length(predicted) == length(mask) ||
        throw(ArgumentError("truth, predictions and mask must be aligned"))
    hidden = count(mask)
    errors = Float64[]
    for i in eachindex(mask)
        if mask[i] && !ismissing(predicted[i]) && isfinite(predicted[i])
            push!(errors, Float64(predicted[i]) - Float64(truth[i]))
        end
    end
    filled = length(errors)
    return (filled=filled, unfilled=hidden-filled,
            coverage=hidden == 0 ? missing : filled/hidden,
            mae=filled == 0 ? missing : mean(abs, errors),
            rmse=filled == 0 ? missing : sqrt(mean(abs2, errors)))
end

function holdout_example()
    train, cases = holdout_cases()
    rows = NamedTuple[]
    for result in cases
        summary = missingness_summary(result)
        predictions = impute_holdout(train, result.data)
        xcol = findfirst(==(:x), propertynames(result.truth))
        mask = result.mask[:, xcol]
        for (method, prediction) in pairs(predictions)
            score = score_hidden(result.truth.x, prediction.x, mask)
            push!(rows, (; mechanism=summary.mechanism, method=method,
                         eligible=summary.eligible_cells,
                         induced=summary.induced_missing,
                         requested_rate=summary.requested_rate,
                         achieved_rate=summary.achieved_eligible_rate,
                         score...))
        end
    end
    return DataFrame(rows)
end

end # module

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    show(stdout, HoldoutMissingnessExample.holdout_example(); allrows=true, allcols=true)
    println()
end
