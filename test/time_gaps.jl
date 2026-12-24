using SynthPred: simulate_gaps, MissingnessResult, missingness_summary

# Inspect maximal induced runs, independently of the placement algorithm.
function induced_run_lengths(mask)
    lengths = Int[]
    n = 0
    for bit in mask
        if bit
            n += 1
        elseif n > 0
            push!(lengths,n)
            n = 0
        end
    end
    n > 0 && push!(lengths,n)
    return lengths
end

@testset "Fixed time-series gaps, provenance and warm-up" begin
    df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,20)),
                   x=collect(1:20), keep=fill("A",20))
    snapshot = copy(df)
    a = simulate_gaps(df; columns=[:x], rows=2:18, warmup=4,
                      gap_lengths=3:3, rate=0.25, rng=MersenneTwister(6))
    @test a isa MissingnessResult
    @test a.mechanism == :gaps
    @test a.columns == [:x]
    @test a.rows == collect(5:18)
    @test a.requested_rate == 0.25
    @test count(a.eligible_mask) == 14
    @test count(a.mask) == 3 # Rounded target 4; no one-cell remainder block.
    @test induced_run_lengths(a.mask[:,2]) == [3]
    @test all(.!a.mask .| a.eligible_mask)
    @test !any(a.mask[1:4,:]) && !any(a.mask[19:20,:])
    @test !any(a.eligible_mask[1:4,:])
    @test !any(a.mask[:,[1,3]])
    @test isequal(a.truth,snapshot) && isequal(df,snapshot)
    @test a.data.time == df.time && a.data.keep == df.keep
    @test all(ismissing(a.data[i,2]) for i in 1:nrow(df) if a.mask[i,2])
    @test all(isequal(a.data[i,j],df[i,j]) for i in 1:nrow(df), j in 1:ncol(df) if !a.mask[i,j])
    s = missingness_summary(a)
    @test s.mechanism == :gaps
    @test s.original_missing == 0
    @test s.induced_missing == 3
    @test s.total_missing == 3
    @test s.achieved_eligible_rate == 3/14
    @test s.induced_overall_rate == 3/60
    a.truth.x[1] = -1
    a.data.x[1] = -2
    @test df.x[1] == 1
    @test a.truth.x[1] == -1
end

@testset "Variable-length gaps and deterministic placement" begin
    n = 400
    df = DataFrame(time=collect(DateTime(2025,1,1):Hour(1):DateTime(2025,1,1)+Hour(n-1)),
                   x=collect(1:n), y=fill("ok",n))
    opts = (columns=[:x,:y], rate=0.3, gap_lengths=2:5, warmup=20)
    a = simulate_gaps(df; opts..., rng=MersenneTwister(8))
    b = simulate_gaps(df; opts..., rows=collect(n:-1:1), columns=[:y,:x],
                      rng=MersenneTwister(8))
    c = simulate_gaps(df; opts..., rng=MersenneTwister(9))
    @test a.mask == b.mask
    @test isequal(a.data,b.data)
    @test a.mask != c.mask
    runs = vcat(induced_run_lengths(a.mask[:,2]),induced_run_lengths(a.mask[:,3]))
    @test !isempty(runs)
    @test all(l -> 2 <= l <= 5, runs)
    @test length(unique(runs)) > 1
    @test sum(runs) == count(a.mask)
    @test count(a.mask) <= round(Int,0.3*count(a.eligible_mask))
    @test missingness_summary(a).achieved_eligible_rate > 0.25
    @test !any(a.mask[1:20,:])
    @test !any(a.mask[:,1])
    @test a.data.time == df.time
    perturbed = copy(df)
    perturbed.x .= -100 .* perturbed.x
    perturbed.y .= "changed"
    @test a.mask == simulate_gaps(perturbed; opts..., rng=MersenneTwister(8)).mask
    @test simulate_gaps(df; opts...).mask == simulate_gaps(df; opts...).mask
    @test fetch(@async begin
        Random.seed!(321)
        expected = rand(5)
        Random.seed!(321)
        simulate_gaps(df; opts...)
        rand(5) == expected
    end)
end

@testset "Gap fragmentation and feasible budget boundaries" begin
    df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,9)),
                   x=Union{Missing,Int}[missing,2,3,4,missing,6,7,8,9],
                   y=collect(1:9))
    # Rows 2:3 and 6:7 are the only length-two available segments of x.
    result = simulate_gaps(df; columns=[:x], rows=[1,2,3,5,6,7,9],
                           gap_lengths=2:2, rate=1)
    @test findall(result.mask[:,2]) == [2,3,6,7]
    @test count(result.mask) == 4
    @test count(result.eligible_mask) == 5
    @test !result.mask[1,2] && !result.mask[5,2]
    @test result.data.y == df.y
    @test missingness_summary(result).original_missing == 2
    @test missingness_summary(result).total_missing == 6
    @test missingness_summary(result).achieved_eligible_rate == 4/5
    @test induced_run_lengths(result.mask[:,2]) == [2,2]
    # The first warm-up value was already missing and remains so.
    warm = simulate_gaps(df; columns=[:x], warmup=1, rate=1, gap_lengths=2:3)
    @test ismissing(warm.data.x[1]) && !warm.mask[1,2]
    @test !warm.eligible_mask[1,2]
    zero = simulate_gaps(df; columns=[:x], rate=0)
    @test !any(zero.mask) && isequal(zero.data,df)
    @test missingness_summary(zero).achieved_eligible_rate == 0
    none = simulate_gaps(df; columns=[:x], rows=[1,5], rate=1)
    @test !any(none.mask)
    @test ismissing(missingness_summary(none).achieved_eligible_rate)
    protected = simulate_gaps(df; columns=[:x], warmup=nrow(df), rate=1)
    @test isempty(protected.rows) && !any(protected.eligible_mask)
    @test !any(protected.mask)
    @test ismissing(missingness_summary(protected).achieved_eligible_rate)
    empty_result = simulate_gaps(DataFrame(time=Date[],x=Int[]); columns=[:x],rate=1)
    @test size(empty_result.mask) == (0,2)
    @test ismissing(missingness_summary(empty_result).total_missing_rate)
    @test ismissing(missingness_summary(empty_result).achieved_eligible_rate)
    singleton = DataFrame(time=[Date(2025,1,1)],x=[1])
    @test count(simulate_gaps(singleton; columns=[:x], gap_lengths=1:1,rate=1).mask) == 1
    @test !any(simulate_gaps(singleton; columns=[:x],gap_lengths=2:2,rate=1).mask)
    @test isequal(simulate_gaps(view(df,2:7,:); columns=[:x],rate=0).data,df[2:7,:])
    adjacent = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,7)),x=ones(7))
    separated = simulate_gaps(adjacent; columns=[:x],rate=1,gap_lengths=1:1)
    @test all(==(1),induced_run_lengths(separated.mask[:,2]))
    @test count(separated.mask) <= 4
    @test count(separated.mask) > 0
end

@testset "Time grid and selector validation" begin
    df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,5)),x=1:5)
    opts = (columns=[:x], rate=0.5)
    @test_throws ArgumentError simulate_gaps(df; opts..., time_col=:unknown)
    @test_throws ArgumentError simulate_gaps(df; opts..., columns=[:time])
    @test_throws ArgumentError simulate_gaps(df; opts..., columns=[:unknown])
    @test_throws ArgumentError simulate_gaps(df; opts..., columns=Symbol[])
    @test_throws ArgumentError simulate_gaps(df; opts..., columns=[:x,:x])
    @test_throws ArgumentError simulate_gaps(df; opts..., rows=[0])
    @test_throws ArgumentError simulate_gaps(df; opts..., rows=[6])
    @test_throws ArgumentError simulate_gaps(df; opts..., rows=[1,1])
    @test_throws ArgumentError simulate_gaps(df; opts..., rows=[true])
    for bad in (-1,6,true)
        @test_throws ArgumentError simulate_gaps(df; opts..., warmup=bad)
    end
    for bad in (0:2,3:2,-2:-1)
        @test_throws ArgumentError simulate_gaps(df; opts..., gap_lengths=bad)
    end
    for bad in (-0.1,1.1,Inf,NaN)
        @test_throws ArgumentError simulate_gaps(df; opts...,rate=bad)
    end
    @test_throws ArgumentError simulate_gaps(df[[2,1,3,4,5],:]; opts...)
    @test_throws ArgumentError simulate_gaps(df[[1,2,2,4,5],:]; opts...)
    @test_throws ArgumentError simulate_gaps(df[[1,2,4,5],:]; opts...)
    invalid = copy(df)
    allowmissing!(invalid,:time)
    invalid.time[3] = missing
    @test_throws ArgumentError simulate_gaps(invalid; opts...)
    @test_throws ArgumentError simulate_gaps(DataFrame(time=1:5,x=1:5); opts...)
    @test_throws ArgumentError simulate_gaps(DataFrame(time=Any[df.time[1],DateTime(df.time[2])],x=[1,2]); opts...)
    renamed = rename(df,:time=>:timestamp)
    @test simulate_gaps(renamed; opts..., time_col=:timestamp).data.timestamp == df.time
end
