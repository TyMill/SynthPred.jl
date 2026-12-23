using SynthPred: MissingnessResult, simulate_mcar, simulate_mar, simulate_mnar, missingness_summary
using SynthPred.Missingness: stratum_probabilities

@testset "MCAR scope, truth and mask invariants" begin
    df = DataFrame(x=Union{Missing,Int}[1,missing,3,4,5,6],
                   group=["a","b","a","b","a","b"],
                   target=["A","A","B","B","A","B"],
                   time=collect(Date(2025,1,1):Day(1):Date(2025,1,6)))
    snapshot = copy(df)
    a = simulate_mcar(df; columns=[:x,:group], rows=2:5, rate=0.5,
                      rng=MersenneTwister(8))
    @test a isa MissingnessResult
    @test a.mechanism == :mcar
    @test a.columns == [:x,:group]
    @test a.rows == collect(2:5)
    @test size(a.mask) == size(df) == size(a.eligible_mask)
    @test count(a.eligible_mask) == 7
    @test count(a.mask) == 4
    @test all(.!a.mask .| a.eligible_mask)
    @test !any(a.mask[:,3:4])
    @test !any(a.mask[[1,6],:])
    @test !a.eligible_mask[2,1]
    @test !a.mask[2,1]
    @test isequal(a.truth, snapshot)
    @test isequal(df, snapshot)
    @test a.data.target == df.target
    @test a.data.time == df.time
    @test all(ismissing(a.data[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if a.mask[i,j])
    @test all(isequal(a.data[i,j],df[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if !a.mask[i,j])
    s = missingness_summary(a)
    @test s.mechanism == :mcar
    @test s.requested_rate == 0.5
    @test s.total_cells == 24
    @test s.eligible_cells == 7
    @test s.induced_missing == 4
    @test s.original_missing == 1
    @test s.total_missing == 5
    @test s.achieved_eligible_rate == 4/7
    @test s.induced_overall_rate == 4/24
    @test s.total_missing_rate == 5/24
    a.truth.x[1] = -1
    a.data.x[1] = -2
    @test df.x[1] == 1
    @test a.truth.x[1] == -1
end

@testset "MCAR reproducibility and value independence" begin
    df = generate_synthetic_data(60; rng=MersenneTwister(3))
    a = simulate_mcar(df; columns=[:x,:z], rows=2:60, rate=0.25, rng=MersenneTwister(11))
    b = simulate_mcar(df; columns=[:z,:x], rows=collect(60:-1:2), rate=0.25,
                      rng=MersenneTwister(11))
    c = simulate_mcar(df; columns=[:x,:z], rows=2:60, rate=0.25, rng=MersenneTwister(12))
    @test a.mask == b.mask
    @test isequal(a.data,b.data)
    @test a.mask != c.mask
    perturbed = copy(df)
    perturbed.x .= -1e4 .* perturbed.x
    perturbed.z .= 1000
    d = simulate_mcar(perturbed; columns=[:x,:z], rows=2:60, rate=0.25,
                      rng=MersenneTwister(11))
    @test a.mask == d.mask
    @test simulate_mcar(df; columns=[:x],rate=0.4).mask ==
          simulate_mcar(df; columns=[:x],rate=0.4).mask
    @test fetch(@async begin
        Random.seed!(321)
        expected = rand(5)
        Random.seed!(321)
        simulate_mcar(df; columns=[:x,:z],rate=0.3)
        rand(5) == expected
    end)
end

@testset "MCAR boundaries and invalid scope" begin
    df = DataFrame(x=Union{Missing,Int}[1,missing,3], z=["a","b","c"])
    zero = simulate_mcar(df; columns=[:x], rate=0)
    @test !any(zero.mask)
    @test isequal(zero.data,df)
    @test eltype(zero.data.x) == eltype(df.x)
    @test missingness_summary(zero).achieved_eligible_rate == 0.0
    full = simulate_mcar(df; columns=[:x], rate=1)
    @test full.mask == full.eligible_mask
    @test all(ismissing,full.data.x)
    @test full.data.z == df.z
    @test missingness_summary(full).total_missing == 3
    @test count(simulate_mcar(DataFrame(x=[1]),columns=[:x],rate=0.5).mask) == 0
    none = simulate_mcar(df; columns=[:x], rows=2:2, rate=1)
    @test !any(none.mask)
    @test ismissing(missingness_summary(none).achieved_eligible_rate)
    @test missingness_summary(none).total_missing == 1
    empty_result = simulate_mcar(DataFrame(x=Int[]); columns=[:x], rate=1)
    @test size(empty_result.mask) == (0,1)
    @test ismissing(missingness_summary(empty_result).total_missing_rate)
    @test ismissing(missingness_summary(empty_result).induced_overall_rate)
    @test ismissing(missingness_summary(empty_result).achieved_eligible_rate)
    @test all(ismissing,simulate_mcar(view(df,1:2,:); columns=[:z],rate=1).data.z)
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=-0.1)
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=1.1)
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=NaN)
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=Inf)
    @test_throws ArgumentError simulate_mcar(df; columns=Symbol[],rate=0.5)
    @test_throws ArgumentError simulate_mcar(df; columns=[:unknown],rate=0.5)
    @test_throws ArgumentError simulate_mcar(df; columns=[:x,:x],rate=0.5)
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=0.5,rows=[0])
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=0.5,rows=[4])
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=0.5,rows=[1,1])
    @test_throws ArgumentError simulate_mcar(df; columns=[:x],rate=0.5,rows=[true])
end

@testset "MAR probability calibration" begin
    p_low, p_high = stratum_probabilities(0.3, 5.0, 100, 300)
    @test 0 < p_low < p_high < 1
    @test (p_low + 3p_high) / 4 ≈ 0.3 atol=1e-12
    @test (p_high / (1-p_high)) / (p_low / (1-p_low)) ≈ 5.0
    q_low, q_high = stratum_probabilities(0.3, 0.2, 100, 300)
    @test 0 < q_high < q_low < 1
    @test (q_low + 3q_high) / 4 ≈ 0.3 atol=1e-12
    @test (q_high / (1-q_high)) / (q_low / (1-q_low)) ≈ 0.2
    @test stratum_probabilities(0.3, 1.0, 100, 300) == (0.3, 0.3)
    @test stratum_probabilities(0.0, 5.0, 100, 300) == (0.0, 0.0)
    @test stratum_probabilities(1.0, 5.0, 100, 300) == (1.0, 1.0)
    @test first(stratum_probabilities(0.3, 5.0, 100, 0)) ≈ 0.3
    @test last(stratum_probabilities(0.3, 5.0, 0, 100)) ≈ 0.3
    for odds in (1e-300, 1e300), rate in (1e-10, 0.3, 1-1e-10)
        a,b = stratum_probabilities(rate, odds, 100, 300)
        @test 0 <= a <= 1 && 0 <= b <= 1
        @test (a + 3b) / 4 ≈ rate atol=1e-12
    end
end

@testset "MAR covariate dependence and reproducibility" begin
    n = 4000
    df = DataFrame(driver=repeat([0.0,1.0],inner=n÷2),
                   x=collect(1:n), z=fill("observed",n), target=fill("A",n))
    snapshot = copy(df)
    a = simulate_mar(df; columns=[:x,:z], covariate=:driver, threshold=0.5,
                     odds_ratio=12.0, rate=0.4, rng=MersenneTwister(21))
    b = simulate_mar(df; columns=[:z,:x], covariate=:driver, threshold=0.5,
                     odds_ratio=12.0, rate=0.4, rows=collect(n:-1:1),
                     rng=MersenneTwister(21))
    @test a isa MissingnessResult
    @test a.mechanism == :mar
    @test a.requested_rate == 0.4
    @test a.mask == b.mask
    @test isequal(a.data,b.data)
    @test a.columns == [:x,:z]
    @test count(a.eligible_mask) == 2n
    @test all(.!a.mask .| a.eligible_mask)
    @test !any(a.mask[:,[1,4]])
    @test isequal(a.truth,snapshot) && isequal(df,snapshot)
    @test a.data.driver == df.driver
    @test a.data.target == df.target
    @test all(ismissing(a.data[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if a.mask[i,j])
    @test all(isequal(a.data[i,j],df[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if !a.mask[i,j])
    low = count(a.mask[1:n÷2,2:3]) / n
    high = count(a.mask[n÷2+1:end,2:3]) / n
    @test high - low > 0.35
    @test abs(missingness_summary(a).achieved_eligible_rate-0.4) < 0.04
    perturbed = copy(df)
    perturbed.x .= -100 .* perturbed.x
    perturbed.z .= "different"
    c = simulate_mar(perturbed; columns=[:x,:z], covariate=:driver, threshold=0.5,
                     odds_ratio=12.0, rate=0.4, rng=MersenneTwister(21))
    @test a.mask == c.mask
    reverse_risk = simulate_mar(df; columns=[:x,:z], covariate=:driver, threshold=0.5,
                                odds_ratio=1/12, rate=0.4, rng=MersenneTwister(21))
    @test count(reverse_risk.mask[1:n÷2,2:3]) > count(reverse_risk.mask[n÷2+1:end,2:3])
    @test a.mask != simulate_mar(df; columns=[:x,:z], covariate=:driver, threshold=0.5,
                                 odds_ratio=12.0, rate=0.4, rng=MersenneTwister(22)).mask
    @test fetch(@async begin
        Random.seed!(321)
        expected = rand(5)
        Random.seed!(321)
        simulate_mar(df; columns=[:x,:z], covariate=:driver, threshold=0.5,
                     odds_ratio=12.0, rate=0.4)
        rand(5) == expected
    end)
end

@testset "MAR scope and validation" begin
    df = DataFrame(driver=Union{Missing,Float64}[missing,0,1,1],
                   x=Union{Missing,Int}[1,missing,3,4], z=["a","b","c","d"])
    opts = (columns=[:x,:z], covariate=:driver, threshold=1.0, odds_ratio=3.0, rows=2:4)
    full = simulate_mar(df; opts..., rate=1)
    @test full.mask == full.eligible_mask
    @test count(full.mask) == 5
    @test !any(full.mask[1,:])
    @test !full.mask[2,2]
    @test isequal(full.data.driver,df.driver)
    @test missingness_summary(full).total_missing == 7
    @test missingness_summary(full).achieved_eligible_rate == 1.0
    # The low stratum has one eligible cell and the high stratum has four.
    # A row-weighted rather than cell-weighted calibration would be incorrect.
    rng = MersenneTwister(44)
    p_low,p_high = stratum_probabilities(0.35,3.0,1,4)
    expected = falses(size(df))
    for (i,j) in ((3,2),(4,2),(2,3),(3,3),(4,3))
        expected[i,j] = rand(rng) < (i == 2 ? p_low : p_high)
    end
    trial = simulate_mar(df; opts..., rate=0.35, rng=MersenneTwister(44))
    @test trial.mask == expected
    @test count(trial.eligible_mask) == 5
    @test simulate_mar(df; opts..., rate=0.35).mask ==
          simulate_mar(df; opts..., rate=0.35).mask
    zero = simulate_mar(df; opts..., rate=0)
    @test !any(zero.mask)
    @test isequal(zero.data,df)
    @test missingness_summary(zero).achieved_eligible_rate == 0.0
    none = simulate_mar(df; opts..., columns=[:x], rows=[2], rate=0.5)
    @test !any(none.mask)
    @test ismissing(missingness_summary(none).achieved_eligible_rate)
    empty_result = simulate_mar(df; opts..., rows=Int[], rate=0.5)
    @test !any(empty_result.mask)
    @test ismissing(missingness_summary(empty_result).achieved_eligible_rate)
    @test isequal(simulate_mar(view(df,2:4,:); opts..., rows=1:3, rate=1).data,
                  full.data[2:4,:])
    @test_throws ArgumentError simulate_mar(df; opts..., rows=1:4, rate=0.5)
    @test_throws ArgumentError simulate_mar(df; opts..., covariate=:unknown, rate=0.5)
    @test_throws ArgumentError simulate_mar(df; opts..., columns=[:driver], rate=0.5)
    @test_throws ArgumentError simulate_mar(df; opts..., covariate=:z, columns=[:x], rate=0.5)
    @test_throws ArgumentError simulate_mar(df; opts..., columns=[:unknown], rate=0.5)
    @test_throws ArgumentError simulate_mar(df; opts..., rows=[2,2], rate=0.5)
    @test_throws ArgumentError simulate_mar(df; opts..., rows=[5], rate=0.5)
    for bad in (-1.0,0.0,Inf,NaN)
        @test_throws ArgumentError simulate_mar(df; opts..., odds_ratio=bad,rate=0.5)
    end
    for bad in (Inf,NaN)
        @test_throws ArgumentError simulate_mar(df; opts..., threshold=bad,rate=0.5)
    end
    for bad in (-0.1,1.1,Inf,NaN)
        @test_throws ArgumentError simulate_mar(df; opts..., rate=bad)
    end
    for bad in (Inf,NaN)
        broken = copy(df)
        broken.driver[3] = bad
        @test_throws ArgumentError simulate_mar(broken; opts..., rate=0.5)
    end
end

@testset "MNAR value dependence and reproducibility" begin
    n = 4000
    half = n ÷ 2
    df = DataFrame(x=repeat([-1.0,1.0],inner=half),
                   y=repeat([200.0,100.0],inner=half),
                   target=fill("A",n), id=1:n)
    snapshot = copy(df)
    opts = (columns=[:x,:y], thresholds=Dict(:x=>0.0,:y=>150.0),
            odds_ratio=12.0, rate=0.4)
    a = simulate_mnar(df; opts..., rng=MersenneTwister(31))
    b = simulate_mnar(df; opts..., columns=[:y,:x],
                      thresholds=Dict(:y=>150.0,:x=>0.0), rows=collect(n:-1:1),
                      rng=MersenneTwister(31))
    @test a isa MissingnessResult
    @test a.mechanism == :mnar
    @test a.requested_rate == 0.4
    @test a.columns == [:x,:y]
    @test a.rows == collect(1:n)
    @test a.mask == b.mask
    @test isequal(a.data,b.data)
    @test count(a.eligible_mask) == 2n
    @test all(.!a.mask .| a.eligible_mask)
    @test !any(a.mask[:,3:4])
    @test isequal(a.truth,snapshot) && isequal(df,snapshot)
    @test a.data.target == df.target && a.data.id == df.id
    @test all(ismissing(a.data[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if a.mask[i,j])
    @test all(isequal(a.data[i,j],df[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if !a.mask[i,j])
    @test count(a.mask[half+1:end,1])/half - count(a.mask[1:half,1])/half > 0.35
    @test count(a.mask[1:half,2])/half - count(a.mask[half+1:end,2])/half > 0.35
    @test abs(missingness_summary(a).achieved_eligible_rate-0.4) < 0.04

    # Flip only x across its threshold; equal stratum counts keep both
    # calibrated probabilities unchanged, so y's mask must be identical.
    flipped = copy(df)
    flipped.x .= -flipped.x
    c = simulate_mnar(flipped; opts..., rng=MersenneTwister(31))
    @test a.mask[:,1] != c.mask[:,1]
    @test a.mask[:,2] == c.mask[:,2]
    @test count(c.mask[1:half,1]) > count(c.mask[half+1:end,1])
    # At equal odds, the same seeded draws must ignore value perturbations.
    @test simulate_mnar(df; opts..., odds_ratio=1.0, rng=MersenneTwister(31)).mask ==
          simulate_mnar(flipped; opts..., odds_ratio=1.0, rng=MersenneTwister(31)).mask
    reversed = simulate_mnar(df; opts..., odds_ratio=1/12, rng=MersenneTwister(31))
    @test count(reversed.mask[1:half,1]) > count(reversed.mask[half+1:end,1])
    @test count(reversed.mask[half+1:end,2]) > count(reversed.mask[1:half,2])
    @test a.mask != simulate_mnar(df; opts..., rng=MersenneTwister(32)).mask
    @test simulate_mnar(df; opts...).mask == simulate_mnar(df; opts...).mask
    @test fetch(@async begin
        Random.seed!(321)
        expected = rand(5)
        Random.seed!(321)
        simulate_mnar(df; opts...)
        rand(5) == expected
    end)
end

@testset "MNAR eligible-cell calibration and boundaries" begin
    df = DataFrame(x=Union{Missing,Float64}[Inf,missing,0,2],
                   y=Union{Missing,Float64}[NaN,10,missing,20],
                   keep=["a","b","c","d"])
    opts = (columns=[:x,:y], thresholds=Dict(:x=>0.0,:y=>15.0),
            odds_ratio=4.0, rows=2:4)
    # Candidates in column-major order: x3=0, x4=2, y2=10, y4=20.
    # Three high cells (including the threshold tie), one low cell.
    p_low,p_high = stratum_probabilities(0.35,4.0,1,3)
    rng = MersenneTwister(44)
    expected = falses(size(df))
    for (i,j,p) in ((3,1,p_high),(4,1,p_high),(2,2,p_low),(4,2,p_high))
        expected[i,j] = rand(rng) < p
    end
    trial = simulate_mnar(df; opts..., rate=0.35, rng=MersenneTwister(44))
    @test trial.mask == expected
    @test count(trial.eligible_mask) == 4
    @test !any(trial.mask[1,:])
    @test !trial.mask[2,1] && !trial.mask[3,2]
    @test isequal(trial.truth,df)
    @test trial.data.keep == df.keep
    full = simulate_mnar(df; opts..., rate=1)
    @test full.mask == full.eligible_mask
    @test count(full.mask) == 4
    @test missingness_summary(full).total_missing == 6
    @test missingness_summary(full).achieved_eligible_rate == 1.0
    @test isinf(full.data.x[1]) && isnan(full.data.y[1])
    @test isequal(simulate_mnar(view(df,2:4,:); opts..., rows=1:3, rate=1).data,
                  full.data[2:4,:])
    zero = simulate_mnar(df; opts..., rate=0)
    @test !any(zero.mask) && isequal(zero.data,df)
    @test missingness_summary(zero).achieved_eligible_rate == 0.0
    none = simulate_mnar(df; opts..., columns=[:x], thresholds=Dict(:x=>0.0),
                         rows=[2], rate=0.5)
    @test !any(none.mask)
    @test ismissing(missingness_summary(none).achieved_eligible_rate)
    empty_result = simulate_mnar(DataFrame(x=Float64[]); columns=[:x],
                                thresholds=Dict(:x=>0.0), odds_ratio=2.0, rate=0.5)
    @test size(empty_result.mask) == (0,1)
    @test ismissing(missingness_summary(empty_result).total_missing_rate)
    @test ismissing(missingness_summary(empty_result).achieved_eligible_rate)
    # With one occupied stratum, expected rate is still calibrated.
    same = DataFrame(x=fill(2.0,100))
    @test simulate_mnar(same; columns=[:x], thresholds=Dict(:x=>0.0),
                         odds_ratio=10.0, rate=0.5, rng=MersenneTwister(5)).mask ==
          simulate_mnar(same; columns=[:x], thresholds=Dict(:x=>0.0),
                         odds_ratio=1.0, rate=0.5, rng=MersenneTwister(5)).mask
end

@testset "MNAR invalid inputs" begin
    df = DataFrame(x=[1.0,2.0,3.0], y=[4.0,5.0,6.0], text=["a","b","c"])
    opts = (columns=[:x,:y], thresholds=Dict(:x=>2.0,:y=>5.0),
            odds_ratio=3.0, rate=0.3)
    @test_throws ArgumentError simulate_mnar(df; opts..., columns=Symbol[])
    @test_throws ArgumentError simulate_mnar(df; opts..., columns=[:x,:x])
    @test_throws ArgumentError simulate_mnar(df; opts..., columns=[:unknown])
    @test_throws ArgumentError simulate_mnar(df; opts..., rows=[0])
    @test_throws ArgumentError simulate_mnar(df; opts..., rows=[4])
    @test_throws ArgumentError simulate_mnar(df; opts..., rows=[1,1])
    @test_throws ArgumentError simulate_mnar(df; opts..., rows=[true])
    @test_throws ArgumentError simulate_mnar(df; opts..., thresholds=Dict(:x=>2.0))
    @test_throws ArgumentError simulate_mnar(df; opts..., thresholds=Dict(:x=>2.0,:y=>5.0,:text=>1))
    @test_throws ArgumentError simulate_mnar(df; opts..., thresholds=Dict("x"=>2.0,"y"=>5.0))
    @test_throws ArgumentError simulate_mnar(df; opts..., columns=[:text], thresholds=Dict(:text=>1))
    for bad in (Inf,NaN,missing,"2",2+1im)
        @test_throws ArgumentError simulate_mnar(df; opts..., thresholds=Dict(:x=>bad,:y=>5.0))
    end
    for bad in (-1.0,0.0,Inf,NaN)
        @test_throws ArgumentError simulate_mnar(df; opts..., odds_ratio=bad)
    end
    for bad in (-0.1,1.1,Inf,NaN)
        @test_throws ArgumentError simulate_mnar(df; opts..., rate=bad)
    end
    for bad in (Inf,NaN)
        broken = copy(df)
        broken.x[2] = bad
        @test_throws ArgumentError simulate_mnar(broken; opts...)
        @test_throws ArgumentError simulate_mnar(broken; opts..., rate=0)
    end
end
