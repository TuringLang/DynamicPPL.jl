module DynamicPPLInferenceObjectsExt

using DynamicPPL:
    AbstractMCMC, ParamsWithStats, VarNamedTuple, _sampling_output_params, densify!!
using InferenceObjects: InferenceObjects

const Draws = AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}}

# ArviZ names for Turing's statistics; all but `lp` match ArviZ's MCMCChains extension.
const STAT_NAMES = Dict(
    :logjoint => :lp,
    :hamiltonian_energy => :energy,
    :hamiltonian_energy_error => :energy_error,
    :max_hamiltonian_energy_error => :max_energy_error,
    :nom_step_size => :step_size_nom,
    :numerical_error => :diverging,
    :is_adapt => :tune,
)

"""
    convert_to_inference_data(output::SamplingOutput; kwargs...) -> InferenceData

Convert `ParamsWithStats` or `VarNamedTuple` draws to an `InferenceData`.

Each top-level variable becomes one `posterior` array with dimensions
`(draw, chain, size(value)...)`; nested fields such as `a.x` from a submodel become a
variable named `Symbol("a.x")`. `:=` values are stored like any other variable. Statistics
go to `sample_stats`, renamed to ArviZ conventions (`logjoint` → `lp`,
`numerical_error` → `diverging`, …). `output.iterations` labels the `draw` dimension.
If every chain has sampling statistics, each group's `attrs` record per-chain vectors
`start_time` and `stop_time` (Unix seconds); sampler states are omitted.
Statistics absent from some draws are padded there with `false` if boolean and `NaN`
otherwise, elementwise for arrays.

Values must be real scalars or dense real arrays after expanding nested submodel fields, so
arrays of submodels, `LKJCholesky` values and unfactorised log-likelihoods of sliced
observations (`Y[:, i] ~ MvNormal(...)`; pass `factorize=true`) are unsupported.

Throw an `ArgumentError` if a value or statistic is not a real number or real array
(`missing` included), if an array is only partly assigned (`x[1] ~ …` without `x[2]`), if
the variables differ between draws, or if renaming makes two statistics collide. Throw a
`DimensionMismatch` if a variable or statistic changes shape between draws.

With `group=:prior`, the draws go to the `prior` and `sample_stats_prior` groups instead.
Keywords whose value is another `SamplingOutput` with the same iterations and chains, such
as `log_likelihood=pointwise_loglikelihoods(model, output; factorize=true)` or
`posterior_predictive=predict(model, output)`, are converted the same way, using only
their parameters. A `prior` keyword holding a `SamplingOutput` is a separate run of any
length: it is converted with `group=:prior`, together with the `prior_predictive` and
`sample_stats_prior` keywords and every keyword that is not a group, such as `coords`,
`dims` and `library`. Pass `attrs` as a `Dict` or another `AbstractDict`. Remaining
keywords are forwarded to `InferenceObjects.from_namedtuple`.
"""
function InferenceObjects.convert_to_inference_data(
    output::Draws;
    group::Symbol=:posterior,
    coords=(;),
    attrs::AbstractDict=Dict{String,Any}(),
    kwargs...,
)
    if group === :posterior && get(kwargs, :prior, nothing) isa Draws
        # `from_namedtuple`'s groups other than the prior run's; other keywords reach both.
        other_groups = (
            :posterior_predictive,
            :sample_stats,
            :predictions,
            :log_likelihood,
            :observed_data,
            :constant_data,
            :predictions_constant_data,
        )
        posterior_kwargs = Base.structdiff(
            values(kwargs), NamedTuple{(:prior, :prior_predictive, :sample_stats_prior)}
        )
        prior_kwargs = Base.structdiff(
            values(kwargs), NamedTuple{(:prior, other_groups...)}
        )
        return merge(
            InferenceObjects.convert_to_inference_data(
                output; coords, attrs, posterior_kwargs...
            ),
            InferenceObjects.convert_to_inference_data(
                kwargs[:prior]; group=:prior, coords, attrs, prior_kwargs...
            ),
        )
    end
    group in (:posterior, :prior) || throw(
        ArgumentError(
            "`group` must be `:posterior` or `:prior`; pass other groups as keywords, " *
            "e.g. `posterior_predictive=…`",
        ),
    )
    groups = map(values(kwargs)) do value
        value isa Draws || return value
        value.iterations == output.iterations && size(value) == size(output) || throw(
            ArgumentError(
                "a `SamplingOutput` group must match the $(group)'s draws and chains",
            ),
        )
        return _stack(map(_params, value.samples))
    end
    times = output.sampling_stats
    if !any(ismissing, times)
        attrs = merge(
            Dict{String,Any}(
                "start_time" => [t.start for t in times],
                "stop_time" => [t.stop for t in times],
            ),
            attrs,
        )
    end
    params = _stack(map(_params, output.samples))
    stats = _stack(map(_stats, output.samples); pad=true)
    own_groups = if group === :prior
        (; prior=params, sample_stats_prior=stats)
    else
        (; sample_stats=stats)
    end
    return InferenceObjects.from_namedtuple(
        group === :prior ? nothing : params;
        own_groups...,
        coords=(; draw=output.iterations, pairs(coords)...),
        attrs,
        groups...,
    )
end

function AbstractMCMC.from_samples(::Type{InferenceObjects.InferenceData}, output::Draws)
    return InferenceObjects.convert_to_inference_data(output)
end

_params(draw) = NamedTuple(_variables(densify!!(_sampling_output_params(draw))))

function _stats(draw::ParamsWithStats)
    stats = [get(STAT_NAMES, k, k) => _checked(k, v) for (k, v) in pairs(draw.stats)]
    allunique(map(first, stats)) || throw(
        ArgumentError("statistics $(keys(draw.stats)) collide after renaming for ArviZ")
    )
    return NamedTuple(stats)
end
_stats(::VarNamedTuple) = (;)

function _variables(vnt::VarNamedTuple, prefix::String="")
    variables = Pair{Symbol,Any}[]
    for (sym, value) in pairs(vnt.data)
        name = prefix * string(sym)
        if value isa VarNamedTuple
            append!(variables, _variables(value, name * "."))
        else
            push!(variables, Symbol(name) => _checked(name, value))
        end
    end
    return variables
end

function _checked(name, value)
    value isa Union{Real,AbstractArray{<:Real}} && return value
    # TODO: Support blocks, partly observed arrays, submodel arrays, and LKJCholesky.
    return throw(
        ArgumentError(
            "`$name` holds a `$(typeof(value))`; ArviZ conversion needs a real number or " *
            "a fully assigned real array (for sliced observations, pass `factorize=true`)",
        ),
    )
end

# Stack draws into `(draw, chain, size(value)...)` arrays, one per variable.
function _stack(draws::AbstractMatrix{<:NamedTuple}; pad=false)
    names = keys(first(draws))
    for draw in draws
        issetequal(keys(draw), names) && continue
        pad || throw(
            ArgumentError(
                "draws hold different names, $(keys(draw)) and $names; ArviZ " *
                "conversion needs the same names in every draw",
            ),
        )
        blank = (; (name => missing for name in mapreduce(keys, union, draws))...)
        return _stack(map(d -> merge(blank, d), draws))
    end
    return NamedTuple{names}(
        map(names) do name
            vals = map(draw -> draw[name], draws)
            if any(ismissing, vals)
                # InferenceObjects overflows on `missing`; `false` keeps ArviZ masks `Bool`.
                present = vals[findfirst(!ismissing, vals)]
                gap = map(v -> v isa Bool ? false : oftype(float(v), NaN), present)
                vals = replace(vals, missing => gap)
            end
            allequal(map(size, vals)) ||
                throw(DimensionMismatch("`$name` changes shape between draws"))
            array = stack(vals)
            n = ndims(array)
            return permutedims(array, (n - 1, n, 1:(n - 2)...))
        end,
    )
end

end
