@testset "Strict causal threshold and future perturbations" begin
    n = 48
    cutoff = 18
    t = collect(Date(2025,1,1):Day(1):Date(2025,1,1)+Day(n-1))
    v = Union{Missing,Float64}[sin(i/3) for i in 1:n]
    v[1] = missing
    v[15] = missing
    df = DataFrame(time=t,x=v,target=fill("A",n))
    future = copy(df)
    future.x[cutoff+1:end] .= missing
    changed = copy(df)
    changed.x[cutoff+1:end] .+= 1000
    opts = (threshold=0.1, strict_causal=true, exclude=[:target], epochs=1)
    # Legacy whole-table threshold changes the decision at the same prefix.
    legacy_a,_ = impute_advanced(df,"arima"; threshold=0.1)
    legacy_b,_ = impute_advanced(future,"arima"; threshold=0.1)
    @test ismissing(legacy_a.x[15])
    @test !ismissing(legacy_b.x[15])
    for method in ("arima","rnn")
        a,r = impute_advanced(df,method; opts...,rng=MersenneTwister(7))
        b,_ = impute_advanced(future,method; opts...,rng=MersenneTwister(7))
        c,_ = impute_advanced(changed,method; opts...,rng=MersenneTwister(7))
        p,pr = impute_advanced(df[1:cutoff,:],method; opts...,rng=MersenneTwister(7))
        @test isequal(a.x[1:cutoff],b.x[1:cutoff])
        @test isequal(a.x[1:cutoff],c.x[1:cutoff])
        @test isequal(a.x[1:cutoff],p.x)
        @test ismissing(a.x[1]) && isfinite(a.x[15])
        @test all(isequal(a.x[i],df.x[i]) for i in 1:n if !ismissing(df.x[i]))
        @test a.time == df.time && a.target == df.target
        @test r.ImputedCount == [1] && r.RemainingMissing == [1]
        @test isequal(r,pr)
        @test isequal(df.x,v)
    end
end

@testset "Strict causal RNN RNG across columns and ordering" begin
    n = 35
    cutoff = 19
    df = DataFrame(time=collect(DateTime(2025,1,1):Hour(1):(DateTime(2025,1,1)+Hour(n-1))),
                   x=Union{Missing,Float64}[sin(i/4) for i in 1:n],
                   y=Union{Missing,Float64}[cos(i/5) for i in 1:n],
                   target=Union{Missing,Int}[i for i in 1:n])
    df.x[13] = missing
    df.y[16] = missing
    df.y[18] = missing
    df.target[16] = missing
    future = copy(df)
    future.x[[21,23,25]] .= missing
    future.y[21:end] .+= 100
    opts = (threshold=0.0, strict_causal=true, exclude=[:target],epochs=1)
    a,r = impute_advanced(df,"rnn"; opts...,rng=MersenneTwister(8))
    b,_ = impute_advanced(future,"rnn"; opts...,rng=MersenneTwister(8))
    p,_ = impute_advanced(df[1:cutoff,:],"rnn"; opts...,rng=MersenneTwister(8))
    order = reverse(1:n)
    c,_ = impute_advanced(df[order,:],"rnn"; opts...,rng=MersenneTwister(8))
    @test isequal(a.x[1:cutoff],b.x[1:cutoff]) && isequal(a.y[1:cutoff],b.y[1:cutoff])
    @test isequal(a.x[1:cutoff],p.x) && isequal(a.y[1:cutoff],p.y)
    @test isequal(a[order,:],c)
    @test isfinite(a.x[13]) && isfinite(a.y[16]) && isfinite(a.y[18])
    @test all(isequal(a.x[i],df.x[i]) for i in 1:n if !ismissing(df.x[i]))
    @test all(isequal(a.y[i],df.y[i]) for i in 1:n if !ismissing(df.y[i]))
    @test isequal(a.target,df.target)
    @test r.Column == ["x","y"]
    @test r.ImputedCount == [1,2] && r.RemainingMissing == [0,0]
    @test fetch(@async begin
        Random.seed!(321)
        expected = rand(5)
        Random.seed!(321)
        impute_advanced(df,"rnn";opts...)
        rand(5) == expected
    end)
end

@testset "Strict causal unfilled gaps and original value preservation" begin
    big = Int64(2)^53 + 1
    t = collect(Date(2025,1,1):Day(1):Date(2025,1,8))
    df = DataFrame(time=t,x=Union{Missing,Float64}[1,2,3,missing,missing,missing,7,missing],
                   large=Union{Missing,Int64}[big,big+2,missing,big+4,big+6,big+8,big+10,big+12],
                   empty=fill(missing,8),
                   complete=1:8,
                   label=fill("C",8))
    snapshot = copy(df)
    a,r = impute_advanced(df,"arima"; strict_causal=true,threshold=0.4)
    @test all(ismissing,a.x[4:6])
    @test a.x[8] == 7.0
    @test r.Column == ["x","large","empty"]
    @test r.ImputedCount == [1,0,0]
    @test r.RemainingMissing == [3,1,8]
    @test isequal(a.large,df.large)
    @test all(ismissing,a.empty)
    @test a.complete == df.complete && a.label == df.label
    b,s = impute_advanced(df,"arima"; strict_causal=true,threshold=0.0)
    @test all(isfinite,b.x)
    @test !ismissing(b.large[3])
    @test all(b.large[i] === df.large[i] for i in 1:8 if !ismissing(df.large[i]))
    @test eltype(b.complete) == eltype(df.complete)
    @test s.RemainingMissing == [0,0,8]
    @test isequal(df,snapshot)
    @test isequal(b.time,df.time)
end

@testset "Strict causal time-grid and input validation" begin
    df = DataFrame(time=collect(Date(2025,1,1):Day(1):Date(2025,1,5)),
                   x=Union{Missing,Float64}[1,missing,3,4,5])
    opts = (strict_causal=true,threshold=0.0)
    @test_throws ArgumentError impute_advanced(df,"distribution";opts...)
    @test_throws ArgumentError impute_advanced(df,"arima";opts...,time_col=:unknown)
    @test_throws ArgumentError impute_advanced(select(df,:x),"arima";opts...)
    @test_throws ArgumentError impute_advanced(df[[1,2,2,4,5],:],"arima";opts...)
    @test_throws ArgumentError impute_advanced(df[[1,2,4,5],:],"arima";opts...)
    invalid = copy(df)
    allowmissing!(invalid,:time)
    invalid.time[3] = missing
    @test_throws ArgumentError impute_advanced(invalid,"arima";opts...)
    @test_throws ArgumentError impute_advanced(DataFrame(t=1:5,x=df.x),"arima";opts...,time_col=:t)
    @test_throws ArgumentError impute_advanced(DataFrame(t=Any[df.time[1],DateTime(df.time[2])],x=[1,2]),"arima";opts...,time_col=:t)
    invalid2 = copy(df)
    invalid2.x[3] = Inf
    @test_throws ArgumentError impute_advanced(invalid2,"arima";opts...)
    @test_throws ArgumentError impute_advanced(df,"arima";opts...,threshold=NaN)
    @test_throws ArgumentError impute_advanced(df,"arima";opts...,threshold=-0.1)
    renamed = rename(df,:time=>:timestamp)
    a,_ = impute_advanced(renamed,"arima";opts...,time_col=:timestamp)
    @test a.timestamp == df.time && a.x[2] == 1
    b,r = impute_advanced(df[1:0,:],"arima";opts...)
    @test nrow(b) == 0 && nrow(r) == 0
    c,r2 = impute_advanced(df,"arima";opts...,exclude=[:x])
    @test isequal(c,df) && nrow(r2) == 0
end
