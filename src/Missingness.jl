module Missingness

using DataFrames, Dates, Random

export MissingnessResult, simulate_mcar, simulate_mar, simulate_mnar, simulate_gaps, missingness_summary

"""
Result of a controlled missingness simulation. `truth` is a copy of the input
table; `data` is a separately copied table with induced missing values.
`mask` marks only newly hidden cells, while `eligible_mask` marks observed
cells eligible for simulation. Both BitMatrices align with `truth` in row
and column order. `columns` and `rows` record the selected scope, including
any pre-existing missing cells. `requested_rate` is relative to eligible
cells (a target count fraction for MCAR/gaps and an expected fraction for
MAR/MNAR).
The stored tables and masks are mutable; treat them as read-only
experiment artifacts. Column vectors are copied, not recursively deep-copied.
Use only `data` (never `truth`) as model/imputation input.
"""
struct MissingnessResult
    truth::DataFrame
    data::DataFrame
    mask::BitMatrix
    eligible_mask::BitMatrix
    columns::Vector{Symbol}
    rows::Vector{Int}
    mechanism::Symbol
    requested_rate::Float64
end

# Deterministic scope ordering, independent of the order of selector arguments.
function simulation_scope(df, columns, rows)
    isempty(columns) && throw(ArgumentError("select at least one column"))
    length(unique(columns)) == length(columns) || throw(ArgumentError("duplicate columns"))
    all(c -> c in propertynames(df), columns) || throw(ArgumentError("unknown selected column"))
    all(i -> !(i isa Bool) && 1 <= i <= nrow(df), rows) ||
        throw(ArgumentError("row indices must be integers in 1:nrow(df)"))
    length(unique(rows)) == length(rows) || throw(ArgumentError("duplicate row indices"))
    selected = Symbol[c for c in propertynames(df) if c in columns]
    row_ids = sort!(Int[i for i in rows])
    eligible = falses(nrow(df), ncol(df))
    for (j, c) in enumerate(propertynames(df))
        c in selected || continue
        col = df[!, c]
        for i in row_ids
            eligible[i,j] = !ismissing(col[i])
        end
    end
    return selected, row_ids, eligible
end

function build_result(df, mask, eligible, columns, rows, mechanism, rate)
    truth, data = DataFrame(df; copycols=true), DataFrame(df; copycols=true)
    for (j, c) in enumerate(propertynames(data))
        indices = findall(view(mask, :, j))
        isempty(indices) && continue
        allowmissing!(data, c)
        data[!, c][indices] .= missing
    end
    return MissingnessResult(truth, data, mask, eligible, columns, rows, mechanism, rate)
end

"""
    simulate_mcar(df; columns, rate, rows=1:nrow(df), rng=MersenneTwister(42))

Uniformly hide a fixed number of observed cells without replacement:
`round(Int, rate * count(eligible_mask))` (nearest integer, ties to even).
Every subset of that size has equal probability under a uniform RNG.
Conditional on the chosen scope and original observation status, the mask
does not depend on observed values. This is fixed-count MCAR, not independent
Bernoulli missingness. Existing missingness is not assumed to be MCAR.

Pass explicit feature column symbols, excluding targets, identifiers and
timestamps. Only specified row positions are eligible; duplicates and unknown
selectors are rejected. No input cells are modified. A scope with zero eligible
cells induces zero missing values; its achieved eligible-cell rate is undefined.
Default RNG is local and reproducible; an explicit RNG is advanced on draws.
"""
function simulate_mcar(df::AbstractDataFrame; columns::AbstractVector{Symbol},
                       rate::Real, rows::AbstractVector{<:Integer}=1:nrow(df),
                       rng::AbstractRNG=MersenneTwister(42))
    isfinite(rate) && 0 <= rate <= 1 || throw(ArgumentError("rate must be finite and in [0,1]"))
    r = Float64(rate)
    selected, row_ids, eligible = simulation_scope(df, columns, rows)
    candidates = findall(eligible)
    k = round(Int, r * length(candidates))
    mask = falses(size(eligible))
    if k == length(candidates)
        mask .= eligible
    elseif k > 0
        for j in randperm(rng, length(candidates))[1:k]
            mask[candidates[j]] = true
        end
    end
    return build_result(df, mask, eligible, selected, row_ids, :mcar, r)
end

# Stable logistic function, including large positive and negative log odds.
function logistic_probability(x::Float64)
    if x >= 0
        return inv(1 + exp(-x))
    end
    ex = exp(x)
    return ex / (1 + ex)
end

# Calibrate the intercept to the eligible-cell mixture, not the row mixture.
# With delta = log(odds_ratio), p_low = logistic(a), p_high = logistic(a+delta).
function stratum_probabilities(rate::Float64, odds_ratio::Float64,
                                   n_low::Int, n_high::Int)
    (rate == 0 || rate == 1 || odds_ratio == 1) && return (rate, rate)
    n = n_low + n_high
    n == 0 && return (rate, rate)
    delta = log(odds_ratio)
    target_logit = log(rate) - log1p(-rate)
    # Both component probabilities bracket the requested mixture rate.
    lo = target_logit - max(0.0, delta)
    hi = target_logit - min(0.0, delta)
    weight_high = n_high / n
    weight_low = n_low / n
    for _ in 1:64
        a = (lo + hi) / 2
        mixture = weight_low * logistic_probability(a) +
                  weight_high * logistic_probability(a + delta)
        if mixture < rate
            lo = a
        else
            hi = a
        end
    end
    a = (lo + hi) / 2
    return (logistic_probability(a), logistic_probability(a + delta))
end

"""
    simulate_mar(df; columns, covariate, threshold, odds_ratio, rate,
                 rows=1:nrow(df), rng=MersenneTwister(42))

Induce observed-covariate MAR using two strata of a protected numeric column.
Rows with `covariate >= threshold` have missingness odds `odds_ratio` times
those of lower rows, for interior rates. An odds ratio above one increases
missingness in the high stratum; below one reverses the association.
The two Bernoulli probabilities are calibrated so the mean probability over
eligible cells equals `rate`. Unlike fixed-count MCAR, the achieved rate is
random, not guaranteed to equal the requested rate. An odds ratio of one
gives independent, equal-probability masking conditional on eligibility.

The covariate must be distinct from all masked columns, and observed and
finite (real-valued) for every selected row. Threshold and odds ratio must be
finite, with strictly positive odds ratio. Only originally observed selected
cells are eligible. No masked-column values enter the probabilities.
The covariate, all other unselected columns and pre-existing missing cells
are preserved. Rates zero and one mask none and all eligible cells, respectively.

This is conditional on the supplied observed covariate and original
eligibility; it makes no claim about the mechanism of pre-existing missingness.
Calibration uses all eligible cells in the supplied scope, so it is not an
online or prefix-causal mechanism. Split data first for predictive studies,
use only covariates available at the intended decision time, and record
threshold, odds ratio, scope and RNG alongside the returned masks.
"""
function simulate_mar(df::AbstractDataFrame; columns::AbstractVector{Symbol},
                      covariate::Symbol, threshold::Real, odds_ratio::Real,
                      rate::Real, rows::AbstractVector{<:Integer}=1:nrow(df),
                      rng::AbstractRNG=MersenneTwister(42))
    isfinite(rate) && 0 <= rate <= 1 || throw(ArgumentError("rate must be finite and in [0,1]"))
    isfinite(threshold) || throw(ArgumentError("threshold must be finite"))
    odds = Float64(odds_ratio)
    isfinite(odds) && odds > 0 || throw(ArgumentError("odds_ratio must be finite and positive"))
    r = Float64(rate)
    selected, row_ids, eligible = simulation_scope(df, columns, rows)
    covariate in propertynames(df) || throw(ArgumentError("unknown MAR covariate"))
    covariate in selected && throw(ArgumentError("MAR covariate must not be masked"))
    high = falses(nrow(df))
    driver = df[!, covariate]
    for i in row_ids
        value = driver[i]
        value isa Real && isfinite(value) ||
            throw(ArgumentError("MAR covariate must be observed and finite in selected rows"))
        high[i] = value >= threshold
    end
    candidates = findall(eligible)
    mask = falses(size(eligible))
    if r == 1
        mask .= eligible
    elseif r > 0 && !isempty(candidates)
        n_high = count(I -> high[I[1]], candidates)
        p_low, p_high = stratum_probabilities(r, odds, length(candidates)-n_high, n_high)
        for I in candidates
            mask[I] = rand(rng) < (high[I[1]] ? p_high : p_low)
        end
    end
    return build_result(df, mask, eligible, selected, row_ids, :mar, r)
end

"""
    simulate_mnar(df; columns, thresholds, odds_ratio, rate,
                  rows=1:nrow(df), rng=MersenneTwister(42))

Induce self-masked, value-dependent MNAR: an eligible cell in column `c` is
in the high stratum when its own original value is greater than or equal to
`thresholds[c]`. Supply exactly one finite real threshold per selected column
in a dictionary keyed by column symbol. For interior rates, high-stratum
missingness odds are `odds_ratio` times low-stratum odds, with one common
intercept calibrated over all eligible cells across the selected columns.
Draw independent Bernoulli indicators conditional on the supplied truth table.
The expected overall eligible-cell fraction is `rate`; realized fractions,
including those for individual columns, need not equal it.

Only originally observed selected cells are eligible. Each eligible value
must be finite and real-valued; pre-existing `missing` values are preserved
and excluded from calibration. Values outside the scope are not inspected.
Rates zero and one mask none and all eligible cells, respectively. A ratio
of one gives equal probabilities; a single occupied stratum also gives no
value-dependent contrast. The MNAR label describes the intended simulation
family, not proof of MNAR in a realized dataset.

This is a controlled sensitivity experiment on a truth table, not a way to
infer the missing values or identify the mechanism of real missingness.
Whole-scope calibration is not prefix-causal. Split first for predictive
studies and keep `truth`, masks, and hidden-value information strictly outside
model fitting and inference. Record thresholds, odds ratio, scope and RNG
alongside returned masks.
"""
function simulate_mnar(df::AbstractDataFrame; columns::AbstractVector{Symbol},
                       thresholds::AbstractDict, odds_ratio::Real, rate::Real,
                       rows::AbstractVector{<:Integer}=1:nrow(df),
                       rng::AbstractRNG=MersenneTwister(42))
    isfinite(rate) && 0 <= rate <= 1 || throw(ArgumentError("rate must be finite and in [0,1]"))
    odds = Float64(odds_ratio)
    isfinite(odds) && odds > 0 || throw(ArgumentError("odds_ratio must be finite and positive"))
    r = Float64(rate)
    selected, row_ids, eligible = simulation_scope(df, columns, rows)
    Set(keys(thresholds)) == Set(selected) ||
        throw(ArgumentError("thresholds must contain exactly the selected column symbols"))
    for c in selected
        t = thresholds[c]
        t isa Real && isfinite(t) || throw(ArgumentError("MNAR thresholds must be finite real values"))
    end

    candidates = findall(eligible)
    high = falses(length(candidates))
    column_names = propertynames(df)
    for (k, I) in enumerate(candidates)
        value = df[I[1], I[2]]
        value isa Real && isfinite(value) ||
            throw(ArgumentError("MNAR eligible cells must be finite real values"))
        high[k] = value >= thresholds[column_names[I[2]]]
    end

    mask = falses(size(eligible))
    if r == 1
        mask .= eligible
    elseif r > 0 && !isempty(candidates)
        n_high = count(high)
        p_low, p_high = stratum_probabilities(r, odds, length(candidates)-n_high, n_high)
        for (k, I) in enumerate(candidates)
            mask[I] = rand(rng) < (high[k] ? p_high : p_low)
        end
    end
    return build_result(df, mask, eligible, selected, row_ids, :mnar, r)
end

# The gap simulator uses a regular, ordered time grid; never silently sort
# the table or treat a missing timestamp as just another adjacent row.
function validate_gap_time(df, time_col)
    time_col in propertynames(df) || throw(ArgumentError("unknown time column"))
    t = df[!, time_col]
    isempty(t) && return
    first(t) isa Union{Date,DateTime} ||
        throw(ArgumentError("time column must contain Date or DateTime values"))
    all(x -> typeof(x) === typeof(first(t)), t) ||
        throw(ArgumentError("time column must be complete and use one timestamp type"))
    length(t) < 2 && return
    step = t[2] - t[1]
    for i in 2:length(t)
        t[i] > t[i-1] || throw(ArgumentError("timestamps must be strictly increasing"))
        t[i] - t[i-1] == step ||
            throw(ArgumentError("gap simulation requires regular timestamp spacing"))
    end
end

# Maximal runs of available cells, column by column. Each tuple stores
# (column index, first row, last row). Short fragments cannot host a gap.
function gap_segments(eligible::BitMatrix, min_length::Int)
    runs = NTuple{3,Int}[]
    for j in axes(eligible,2)
        i = 1
        while i <= size(eligible,1)
            if !eligible[i,j]
                i += 1
                continue
            end
            lo = i
            while i <= size(eligible,1) && eligible[i,j]
                i += 1
            end
            i-lo >= min_length && push!(runs,(j,lo,i-1))
        end
    end
    return runs
end

"""
    simulate_gaps(df; columns, time_col=:time, rate, gap_lengths=2:5,
                  warmup=0, rows=1:nrow(df), rng=MersenneTwister(42))

Induce separated contiguous blocks of missing observations on a regular
single-series time grid. Require a complete, strictly increasing Date or
DateTime column of uniform spacing; do not sort or alter timestamps. Select
explicit feature columns (never the time column), and protect the first
`warmup` table rows in addition to any excluded rows/columns. Warm-up means
no newly induced gaps, not a guarantee of complete originally observed history.

The target number of newly masked cells is
`round(Int, rate * count(eligible_mask))`. Select a feasible integer gap
length uniformly from `gap_lengths` bounded by remaining budget and the
longest available segment, then a start uniformly among all available starts
for that length across columns. Mask its entire block and reserve adjacent
available cells in that column as separators. Repeatedly split available
segments; never overlap blocks or cross an originally missing or excluded
cell. Each maximal induced run has length within `gap_lengths`; existing
missingness may touch induced runs in the final data.

The greedy procedure can stop below budget (even at rate one) because of
length limits, separation or scope fragmentation. It neither exceeds the
rounded target nor guarantees a globally optimal packing. Inspect
`missingness_summary(result)` for the actual rate. The selected scope and
eligibility exclude warm-up rows; the input and existing missingness remain
unchanged. Gaps are per column, not synchronized multi-sensor outages.

This is an offline, value-independent conditional-on-eligibility simulator,
not an online outage model. It uses the entire supplied scope; split first
for predictive evaluation and do not use simulator truth or masks as model
features. Record the time grid, length range, warm-up, scope, seed and masks.
The greedy search scans available segments on each draw; it is not intended
as a streaming or globally optimized gap allocator.
"""
function simulate_gaps(df::AbstractDataFrame; columns::AbstractVector{Symbol},
                       time_col::Symbol=:time, rate::Real,
                       gap_lengths::UnitRange{Int}=2:5, warmup::Integer=0,
                       rows::AbstractVector{<:Integer}=1:nrow(df),
                       rng::AbstractRNG=MersenneTwister(42))
    isfinite(rate) && 0 <= rate <= 1 || throw(ArgumentError("rate must be finite and in [0,1]"))
    !isempty(gap_lengths) && first(gap_lengths) >= 1 ||
        throw(ArgumentError("gap_lengths must be a nonempty positive integer range"))
    !(warmup isa Bool) && 0 <= warmup <= nrow(df) ||
        throw(ArgumentError("warmup must be an integer in 0:nrow(df)"))
    validate_gap_time(df, time_col)
    time_col in columns && throw(ArgumentError("time column must not be masked"))
    selected, row_ids, eligible = simulation_scope(df, columns, rows)
    w = Int(warmup)
    filter!(i -> i > w, row_ids)
    eligible[1:w,:] .= false

    r = Float64(rate)
    remaining = round(Int, r * count(eligible))
    mask = falses(size(eligible))
    min_length, max_length = first(gap_lengths), last(gap_lengths)
    runs = gap_segments(eligible, min_length)
    while remaining >= min_length && !isempty(runs)
        longest = maximum(run -> run[3]-run[2]+1, runs)
        width = rand(rng, min_length:min(max_length, remaining, longest))
        total_starts = sum(run -> max(0,run[3]-run[2]-width+2), runs)
        pick = rand(rng, 1:total_starts)
        for k in eachindex(runs)
            j,lo,hi = runs[k]
            starts = max(0,hi-lo-width+2)
            if pick > starts
                pick -= starts
                continue
            end
            start = lo+pick-1
            stop = start+width-1
            mask[start:stop,j] .= true
            remaining -= width
            deleteat!(runs,k)
            # Leave one non-induced cell adjacent to each new block whenever
            # that cell belongs to the available segment.
            start-lo-1 >= min_length && push!(runs,(j,lo,start-2))
            hi-stop-1 >= min_length && push!(runs,(j,stop+2,hi))
            break
        end
    end
    return build_result(df, mask, eligible, selected, row_ids, :gaps, r)
end

"""
    missingness_summary(result)

Return a named tuple of requested and achieved rates and cell counts. The
eligible rate uses originally observed selected cells; the induced overall
rate and total missing rate use all table cells, including protected columns.
Rates with a zero denominator are `missing`, not zero. Total missingness
includes the original missing values. Compute metrics before modifying the
result snapshots.
"""
function missingness_summary(result::MissingnessResult)
    n = length(result.mask)
    eligible = count(result.eligible_mask)
    induced = count(result.mask)
    original = sum(count(ismissing, c) for c in eachcol(result.truth))
    total = sum(count(ismissing, c) for c in eachcol(result.data))
    return (mechanism=result.mechanism, requested_rate=result.requested_rate,
            total_cells=n, eligible_cells=eligible, induced_missing=induced,
            original_missing=original, total_missing=total,
            achieved_eligible_rate=eligible == 0 ? missing : induced / eligible,
            induced_overall_rate=n == 0 ? missing : induced / n,
            total_missing_rate=n == 0 ? missing : total / n)
end

end # module
