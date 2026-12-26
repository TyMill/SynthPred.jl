include(joinpath(@__DIR__, "..", "examples", "holdout_missingness.jl"))
using .HoldoutMissingnessExample: holdout_cases, impute_holdout, score_hidden, holdout_example

@testset "Chronological missingness holdout example" begin
    train, cases = holdout_cases()
    @test nrow(train) == 48
    @test !any(ismissing, train.x)
    @test tuple((r.mechanism for r in cases)...) == (:mcar, :mar, :mnar, :gaps)
    train_before = copy(train)
    for result in cases
        @test nrow(result.data) == 48
        @test last(train.time) + Day(1) == first(result.data.time)
        @test result.data.time == result.truth.time
        @test result.data.z == result.truth.z
        @test result.truth.x == cases[1].truth.x
        xcol = findfirst(==(:x), propertynames(result.truth))
        mask = result.mask[:, xcol]
        @test mask == ismissing.(result.data.x)
        @test count(mask) == missingness_summary(result).induced_missing
        before = copy(result.data)
        predictions = impute_holdout(train, result.data)
        for prediction in values(predictions)
            @test all(isequal(prediction.x[i], result.data.x[i]) for i in eachindex(mask) if !mask[i])
            @test prediction.time == result.data.time
            @test prediction.z == result.data.z
            @test all(isfinite, prediction.x)
            # Scores must agree with direct error calculations on induced cells.
            score = score_hidden(result.truth.x, prediction.x, mask)
            @test score.filled == count(mask) && score.unfilled == 0
            if any(mask)
                errors = prediction.x[mask] .- result.truth.x[mask]
                @test score.coverage == 1.0
                @test score.mae ≈ sum(abs, errors)/length(errors)
                @test score.rmse ≈ sqrt(sum(abs2, errors)/length(errors))
            else
                @test ismissing(score.coverage) && ismissing(score.mae) && ismissing(score.rmse)
            end
        end
        @test isequal(before, result.data)
    end
    @test isequal(train_before, train)
    results = holdout_example()
    @test nrow(results) == 8
    @test all(results.eligible .== 48)
    @test all(results.induced .== results.filled .+ results.unfilled)
    @test results.achieved_rate == results.induced ./ results.eligible
    @test all(results.requested_rate .== 0.30)
    @test isequal(results, holdout_example())

    # Missing/non-finite estimates reduce coverage, not the MAE denominator.
    score = score_hidden([10., 20., 30., 40.], [12., missing, Inf, 0.],
                         [true, true, true, false])
    @test score == (filled=1, unfilled=2, coverage=1/3, mae=2.0, rmse=2.0)
    no_fills = score_hidden([1.], [missing], [true])
    @test isequal(no_fills, (filled=0, unfilled=1, coverage=0.0, mae=missing, rmse=missing))
    no_gaps = score_hidden([1.], [1.], [false])
    @test isequal(no_gaps, (filled=0, unfilled=0, coverage=missing, mae=missing, rmse=missing))
    @test_throws ArgumentError score_hidden([1.], [1., 2.], [true])
    println("Chronological holdout example (illustrative synthetic results):")
    show(stdout, results; allrows=true, allcols=true)
    println()
end
