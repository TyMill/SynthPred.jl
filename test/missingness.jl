using SynthPred: MissingnessResult, simulate_mcar, missingness_summary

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
