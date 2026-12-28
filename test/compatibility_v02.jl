# Compatibility contract for the registered v0.2.0 API. The original
# v0.2.0 tests remain in runtests.jl; these tests exercise the opt-in boundary
# added by the v0.3 strict causal implementation.
import SynthPred
using Statistics: mean, std

@testset "v0.2 public exports retained" begin
    @test all(n -> n in names(SynthPred), (:Exploration, :Imputer, :AutoML))
    @test all(n -> n in names(SynthPred.Exploration),
              (:describe_data, :infer_column_types, :missing_report, :run_basic_tests))
    @test all(n -> n in names(SynthPred.Imputer),
              (:impute_simple, :impute_advanced, :save_imputation_report))
    @test all(n -> n in names(SynthPred.AutoML),
              (:run_automl, :blend_top_models, :predict_ensemble, :EnsembleModel))
end

@testset "Legacy temporal imputation contract" begin
    # Deliberately unordered, irregular timestamps are accepted by the
    # legacy path (row steps, not elapsed times); strict mode rejects them.
    df = DataFrame(time=Date(2025,1,1) .+ Day.([8,0,3,1]),
                   x=Union{Missing,Int}[missing,missing,20,10],
                   z=Union{Missing,Float64}[5,missing,4,2],
                   target=Union{Missing,Int}[1,missing,0,1])
    before = copy(df)
    for method in ("arima","rnn")
        out, report = impute_advanced(df,method;exclude=[:target])
        # Chronological history for x: leading gap, 10, 20, final gap.
        # Both algorithms fall back to last value with this short history.
        @test isequal(out.x, Union{Missing,Float64}[20.,missing,20.,10.])
        @test eltype(out.x) == Union{Missing,Float64}
        @test isequal(out.z,df.z)
        @test isequal(out.target,df.target)
        @test out.time == df.time
        @test names(report) == ["Column","Method","ImputedCount","RemainingMissing"]
        @test report.Column == ["x","z"]
        @test report.Method == fill(method,2)
        @test report.ImputedCount == [1,0]
        @test report.RemainingMissing == [1,1]
        @test isequal(df,before)
        @test_throws ArgumentError impute_advanced(df,method;strict_causal=true,exclude=[:target])

        skipped, audit = impute_advanced(df,method;threshold=0.6,exclude=[:target])
        @test isequal(skipped,df)
        @test eltype(skipped.x) == eltype(df.x)
        @test nrow(audit) == 0
    end
end

@testset "Legacy stochastic imputation order and default opt-out" begin
    # Independent reference draws for the historical Gaussian sampler:
    # column x's two gaps consume the first two draws, then column z's gap.
    df = DataFrame(x=Union{Missing,Int}[missing,missing,20,10],
                   z=Union{Missing,Float64}[5,missing,4,2],
                   target=Union{Missing,Int}[1,missing,0,1])
    expected_rng = MersenneTwister(101)
    expected_x = [15.0 + sqrt(50.0)*randn(expected_rng) for _ in 1:2]
    observed_z = [5.0,4.0,2.0]
    expected_z = mean(observed_z) + std(observed_z)*randn(expected_rng)
    rng = MersenneTwister(101)
    result, report = impute_advanced(df,"distribution";rng,exclude=[:target])
    @test all(isapprox.(result.x[1:2],expected_x))
    @test result.z[2] ≈ expected_z
    @test result.x[3:4] == [20.,10.]
    @test result.z[[1,3,4]] == observed_z
    @test isequal(result.target,df.target)
    @test report.ImputedCount == [2,1]
    @test report.RemainingMissing == [0,0]
    @test rand(rng) == rand(expected_rng)

    # The default and explicit legacy flag must be equivalent even when
    # actual RNN training consumes RNG draws across multiple columns.
    series = DataFrame(time=Date(2025,1,1) .+ Day.(0:29),
                       x=Union{Missing,Float64}[sin(i/3) for i in 1:30],
                       z=Union{Missing,Float64}[cos(i/4) for i in 1:30])
    series.x[[14,20]] .= missing
    series.z[[16,24]] .= missing
    for method in ("distribution","arima","rnn")
        a_rng,b_rng = MersenneTwister(102),MersenneTwister(102)
        a,ar = impute_advanced(series,method;threshold=0.0,epochs=1,rng=a_rng)
        b,br = impute_advanced(series,method;threshold=0.0,epochs=1,rng=b_rng,
                               strict_causal=false)
        @test isequal(a,b)
        @test isequal(ar,br)
        @test ar.ImputedCount == [2,2]
        @test ar.RemainingMissing == [0,0]
        @test rand(a_rng) == rand(b_rng)
    end
end
