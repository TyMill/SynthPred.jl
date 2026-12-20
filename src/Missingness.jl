module Missingness

using DataFrames, Random

export MissingnessResult, simulate_mcar, missingness_summary

"""
Result of a controlled missingness simulation. `truth` is a copy of the input
table; `data` is a separately copied table with induced missing values.
`mask` marks only newly hidden cells, while `eligible_mask` marks observed
cells eligible for simulation. Both BitMatrices align with `truth` in row
and column order. `columns` and `rows` record the selected scope, including
any pre-existing missing cells. `requested_rate` is relative to eligible
cells. The stored tables and masks are mutable; treat them as read-only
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
