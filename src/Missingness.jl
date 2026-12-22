module Missingness

using DataFrames, Random

export MissingnessResult, simulate_mcar, simulate_mar, missingness_summary

"""
Result of a controlled missingness simulation. `truth` is a copy of the input
table; `data` is a separately copied table with induced missing values.
`mask` marks only newly hidden cells, while `eligible_mask` marks observed
cells eligible for simulation. Both BitMatrices align with `truth` in row
and column order. `columns` and `rows` record the selected scope, including
any pre-existing missing cells. `requested_rate` is relative to eligible
cells (a target count fraction for MCAR and an expected fraction for MAR). The stored tables and masks are mutable; treat them as read-only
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
function mar_stratum_probabilities(rate::Float64, odds_ratio::Float64,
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
        p_low, p_high = mar_stratum_probabilities(r, odds, length(candidates)-n_high, n_high)
        for I in candidates
            mask[I] = rand(rng) < (high[I[1]] ? p_high : p_low)
        end
    end
    return build_result(df, mask, eligible, selected, row_ids, :mar, r)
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
