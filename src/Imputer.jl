module Imputer

using DataFrames, Statistics, StatsBase, Dates, JSON, CSV, Random, LinearAlgebra

export impute_simple, impute_advanced, save_imputation_report

"""Fill missing cells without changing the input. All-missing columns stay missing."""
function impute_simple(df::DataFrame, method::String; exclude=Symbol[])::DataFrame
    method in ("mean","median","mode","ffill","bfill") || throw(ArgumentError("unknown imputation method: $method"))
    out = copy(df)
    for name in names(df)
        Symbol(name) in Symbol.(exclude) && continue
        c = df[!,name]
        any(ismissing,c) || continue
        observed = collect(skipmissing(c))
        isempty(observed) && continue
        if method in ("ffill","bfill")
            v = copy(c)
            previous = missing
            for i in (method == "ffill" ? eachindex(v) : reverse(eachindex(v)))
                if ismissing(v[i])
                    v[i] = previous
                else
                    previous = v[i]
                end
            end
            out[!,name] = v
        elseif method == "mode"
            out[!,name] = coalesce.(c,mode(observed))
        elseif Base.nonmissingtype(eltype(c)) <: Real
            value = method == "mean" ? mean(observed) : median(observed)
            out[!,name] = coalesce.(c,value)
        end
    end
    return out
end

function detect_time_column(df::DataFrame)
    for name in names(df)
        Base.nonmissingtype(eltype(df[!,name])) <: Dates.TimeType && return Symbol(name)
    end
    return nothing
end

function time_permutation(df, time_col)
    time_col === nothing && throw(ArgumentError("temporal imputation requires a Date/DateTime column or explicit time_col"))
    t = df[!,time_col]
    any(ismissing,t) && throw(ArgumentError("time column contains missing values"))
    length(unique(t)) == length(t) || throw(ArgumentError("time column must contain unique timestamps"))
    return sortperm(t)
end

# ARIMA(1,0,0) conditional least squares; fit on the available prefix only.
function ar1_forecast(history::Vector{Float64})
    length(history) < 10 && return last(history)
    x = history[1:end-1]
    y = history[2:end]
    mx,my = mean(x),mean(y)
    denom = sum(abs2,x .- mx)
    denom <= eps(Float64) && return last(history)
    phi = sum((x .- mx).*(y .- my))/denom
    pred = my + phi*(last(history)-mx)
    return isfinite(pred) ? pred : last(history)
end

# Small scalar-input Elman RNN, trained with truncated BPTT and explicit RNG.
# No external deep-learning framework is required. Each sequence resets state.
function rnn_forecast(history::Vector{Float64}, rng::AbstractRNG; window::Int, epochs::Int, hidden::Int=8)
    length(history) < window+5 && return last(history)
    # Bound computational cost while retaining the latest past observations.
    history = history[max(1,length(history)-255):end]
    mu = mean(history)
    sigma = std(history; corrected=false)
    (!isfinite(sigma) || sigma <= eps(Float64)) && return last(history)
    z = (history .- mu)./sigma
    u = randn(rng,hidden).*0.1
    W = randn(rng,hidden,hidden).*(0.1/sqrt(hidden))
    b = zeros(hidden)
    v = randn(rng,hidden).*0.1
    c = 0.0
    lr = 0.01
    for _ in 1:epochs
        for i in 1:length(z)-window
            h = zeros(hidden,window+1)
            for t in 1:window
                h[:,t+1] = tanh.(u*z[i+t-1] + W*h[:,t] + b)
            end
            err = dot(v,h[:,end])+c-z[i+window]
            dv = err*h[:,end]
            du, dW, db = zeros(hidden), zeros(hidden,hidden), zeros(hidden)
            dh = err*v
            for t in window:-1:1
                da = dh .* (1 .- h[:,t+1].^2)
                du += da*z[i+t-1]
                dW += da*h[:,t]'
                db += da
                dh = W'*da
            end
            u .-= lr .* clamp.(du,-5,5)
            W .-= lr .* clamp.(dW,-5,5)
            b .-= lr .* clamp.(db,-5,5)
            v .-= lr .* clamp.(dv,-5,5)
            c -= lr*clamp(err,-5,5)
        end
    end
    h = zeros(hidden)
    for val in z[end-window+1:end]
        h = tanh.(u*val + W*h + b)
    end
    pred = mu + sigma*(dot(v,h)+c)
    return isfinite(pred) ? pred : last(history)
end

function temporal_fill(c, perm, method, rng; window, epochs)
    # Preserve the input row order; leading gaps cannot be forecast and stay missing.
    result = Union{Missing,Float64}[ismissing(v) ? missing : Float64(v) for v in c]
    history = Float64[]
    for i in perm
        if !ismissing(result[i])
            isfinite(result[i]) || throw(ArgumentError("non-finite observation"))
            push!(history,result[i])
        elseif !isempty(history)
            value = method == "arima" ? ar1_forecast(history) :
                rnn_forecast(history,rng;window,epochs)
            result[i] = value
            push!(history,value)
        end
    end
    return result
end

# Validate a homogeneous, regular Date/DateTime grid for the strict path.
# Sorting only determines chronological order; original row order is retained.
function strict_time_permutation(df, time_col)
    time_col === nothing && throw(ArgumentError("strict causal imputation requires a Date/DateTime time column"))
    time_col in propertynames(df) || throw(ArgumentError("unknown time column"))
    t = df[!,time_col]
    first(t) isa Union{Date,DateTime} ||
        throw(ArgumentError("strict causal timestamps must be Date or DateTime"))
    all(x -> typeof(x) === typeof(first(t)), t) ||
        throw(ArgumentError("strict causal timestamps must be complete and homogeneous"))
    perm = sortperm(t)
    length(perm) < 2 && return perm
    step = t[perm[2]] - t[perm[1]]
    for k in 2:length(perm)
        prev, current = t[perm[k-1]], t[perm[k]]
        current > prev || throw(ArgumentError("time column must contain unique timestamps"))
        current-prev == step || throw(ArgumentError("strict causal imputation requires regular timestamp spacing"))
    end
    return perm
end

# Union storage permits Float64 predictions without converting or rounding
# the originally observed cells. Model histories are still Float64.
function strict_output_column(c)
    T = Union{eltype(c),Float64}
    return Vector{T}(c)
end

function strict_temporal_imputation!(out, report, df, perm, method, rng, time_col, exclude;
                                     threshold, window, epochs)
    protected = Set(Symbol.(exclude))
    selected = Symbol[c for c in propertynames(df)
                      if c != time_col && !(c in protected) &&
                         Base.nonmissingtype(eltype(df[!,c])) <: Real]
    histories = [Float64[] for _ in selected]
    outputs = [strict_output_column(df[!,c]) for c in selected]
    original_missing = zeros(Int,length(selected))
    imputed = zeros(Int,length(selected))

    # Process rows before columns. In a valid fixed schema, the number and
    # order of RNG draws in a prefix cannot depend on any column's suffix.
    for (step,i) in enumerate(perm)
        for (j,c) in enumerate(selected)
            value = df[i,c]
            history = histories[j]
            if ismissing(value)
                original_missing[j] += 1
                if original_missing[j]/step >= threshold && !isempty(history)
                    predicted = method == "arima" ? ar1_forecast(history) :
                        rnn_forecast(history,rng;window,epochs)
                    outputs[j][i] = predicted
                    push!(history,predicted)
                    imputed[j] += 1
                else
                    # Do not compress elapsed time across an unfilled gap.
                    # Begin a new contiguous history at the next observation.
                    empty!(history)
                end
            else
                numeric = Float64(value)
                isfinite(numeric) || throw(ArgumentError("non-finite observation in $c"))
                push!(history,numeric)
            end
        end
    end
    for (j,c) in enumerate(selected)
        original_missing[j] == 0 && continue
        imputed[j] > 0 && (out[!,c] = outputs[j])
        push!(report,(String(c),method,imputed[j],original_missing[j]-imputed[j]))
    end
    return out,report
end

"""
    impute_advanced(df, method; threshold=0.1, time_col=nothing, exclude=Symbol[],
                    rng=MersenneTwister(42), window=5, epochs=20, strict_causal=false)

Distribution sampling is retrospective; don't apply it to all rows before
validation. ARIMA(1,0,0) and RNN forecasts use preceding history, but the
legacy default (`strict_causal=false`) uses a whole-table missing-rate gate
and processes columns sequentially with a shared RNG. Its outputs are not
guaranteed prefix-invariant; it is retained for compatibility.

For time-ordered evaluation, pass `strict_causal=true` (ARIMA/RNN only).
Require a valid, regular Date/DateTime grid with unique timestamps; process
rows chronologically, preserving input row order in the result. For each
missing cell, apply `threshold` to the cumulative *original* missing fraction
in its column through that row, independent of future rows. Short contiguous
histories use the last observed or filled value; leading gaps stay missing.
If a gap is left unfilled, reset the contiguous history rather than skipping
a time step. Threshold zero attempts every missing cell with available history.
The row-by-row RNG schedule is prefix-invariant for fixed input schema, seed,
parameters and a valid regular time grid. Changing the column schema/order
can change RNG draws. Observed cells retain their original values; numeric
model histories and predictions use Float64.

Return the imputed table and a retrospective audit report. In strict mode,
report all selected numeric columns with original missingness, even if none
was filled. The report aggregates the supplied scope and is not a predictive
feature. Batch validation may reject invalid suffixes; the guarantee concerns
imputed values on valid inputs, not streaming error handling or fold isolation.
"""
function impute_advanced(df::DataFrame, method::String; threshold::Real=0.1,
                         time_col::Union{Nothing,Symbol}=nothing, exclude=Symbol[],
                         rng::AbstractRNG=MersenneTwister(42), window::Int=5, epochs::Int=20,
                         strict_causal::Bool=false)
    method in ("distribution","arima","rnn") || throw(ArgumentError("unknown advanced method: $method"))
    strict_causal && method == "distribution" && throw(ArgumentError("distribution is not a strict causal method"))
    0 <= threshold <= 1 || throw(ArgumentError("threshold must be in [0,1]"))
    1 <= window <= 250 && epochs > 0 || throw(ArgumentError("invalid RNN window/epochs"))
    out = copy(df)
    report = DataFrame(Column=String[],Method=String[],ImputedCount=Int[],RemainingMissing=Int[])
    nrow(df) == 0 && return out,report
    time_col = isnothing(time_col) ? detect_time_column(df) : time_col
    if strict_causal
        perm = strict_time_permutation(df,time_col)
        return strict_temporal_imputation!(out,report,df,perm,method,rng,time_col,exclude;
                                          threshold,window,epochs)
    end
    perm = method == "distribution" ? Int[] : time_permutation(df,time_col)
    for name in names(df)
        Symbol(name) == time_col && continue
        Symbol(name) in Symbol.(exclude) && continue
        c = df[!,name]
        nmiss = count(ismissing,c)
        (nmiss > 0 && nmiss/nrow(df) >= threshold && Base.nonmissingtype(eltype(c)) <: Real) || continue
        obs = Float64.(collect(skipmissing(c)))
        all(isfinite,obs) || throw(ArgumentError("non-finite observation in $name"))
        if !isempty(obs)
            if method == "distribution"
                mu = mean(obs)
                sigma = length(obs) == 1 ? 0.0 : std(obs)
                out[!,name] = Union{Missing,Float64}[ismissing(v) ? mu + sigma*randn(rng) : Float64(v) for v in c]
            else
                out[!,name] = temporal_fill(c,perm,method,rng;window,epochs)
            end
        end
        remaining = count(ismissing,out[!,name])
        push!(report,(name,method,nmiss-remaining,remaining))
    end
    return out,report
end

"""Save the imputation audit report as CSV or JSON."""
function save_imputation_report(report::DataFrame, filename::String)
    ext = lowercase(splitext(filename)[2])
    ext in (".csv",".json") || throw(ArgumentError("use CSV or JSON"))
    mkpath(dirname(abspath(filename)))
    if ext == ".csv"
        CSV.write(filename,report)
    else
        open(filename,"w") do io
            JSON.print(io,[Dict(n=>row[n] for n in names(report)) for row in eachrow(report)])
        end
    end
    return filename
end

end
