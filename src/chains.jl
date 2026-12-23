"""
    ParamsWithStats

A struct which contains parameter values extracted from a `VarInfo`, along with any
statistics associated with the VarInfo. The statistics are provided as a NamedTuple and are
optional.
"""
struct ParamsWithStats{P<:VarNamedTuple,S<:NamedTuple}
    params::P
    stats::S
end

"""
    ParamsWithStats(
        init_strategy::AbstractInitStrategy,
        model::Model,
        stats::NamedTuple=NamedTuple();
        include_colon_eq::Bool=true,
        include_log_probs::Bool=true,
    )

Generate a `ParamsWithStats` by re-evaluating the given `model` with the provided
`init_strategy`. Re-evaluation of the model is often necessary to obtain correct parameter
values as well as log probabilities. This is especially true when using linked VarInfos,
i.e., when variables have been transformed to unconstrained space, and if this is not done,
subtle correctness bugs may arise: see, e.g.,
https://github.com/TuringLang/Turing.jl/issues/2195.

`include_colon_eq` controls whether variables on the left-hand side of `:=` are included in
the resulting parameters.

`include_log_probs` controls whether log probabilities (log prior, log likelihood, and log
joint) are added to the resulting statistics NamedTuple.
"""
function ParamsWithStats(
    init_strategy::AbstractInitStrategy,
    model::DynamicPPL.Model,
    stats::NamedTuple=NamedTuple();
    include_colon_eq::Bool=true,
    include_log_probs::Bool=true,
)
    # Route through the same `@noinline _pws_eval` barrier as the vector-based method below,
    # so the accumulator tuple -- and hence the `(retval, varinfo)` result of `init!!` -- is
    # concretely typed at the call site rather than `Union`-typed (see `_pws_eval` for why
    # this matters on Julia 1.12 `-O2`).
    return if include_log_probs
        accs = (
            DynamicPPL.LogPriorAccumulator(),
            DynamicPPL.LogLikelihoodAccumulator(),
            DynamicPPL.RawValueAccumulator(include_colon_eq),
        )
        _pws_eval(model, accs, init_strategy, stats, true)
    else
        accs = (DynamicPPL.RawValueAccumulator(include_colon_eq),)
        _pws_eval(model, accs, init_strategy, stats, false)
    end
end

"""
    ParamsWithStats(
        varinfo::AbstractVarInfo,
        stats::NamedTuple=NamedTuple();
        include_log_probs::Bool=true,
    )

There is one case where re-evaluation is not necessary, which is when the VarInfos all
already contain `DynamicPPL.RawValueAccumulator`. This accumulator stores values
as seen during the model evaluation, so the values can be simply read off. In this case,
the `model` argument can be omitted, and no re-evaluation will be performed. However, it is
the caller's responsibility to ensure that `RawValueAccumulator` is indeed present
inside `varinfo`.

`include_log_probs` controls whether log probabilities (log prior, log likelihood, and log
joint) are added to the resulting statistics NamedTuple.
"""
function ParamsWithStats(
    varinfo::AbstractVarInfo, stats::NamedTuple=NamedTuple(); include_log_probs::Bool=true
)
    params = densify!!(get_raw_values(varinfo))
    if include_log_probs
        has_prior_acc = DynamicPPL.hasacc(varinfo, Val(:LogPrior))
        has_likelihood_acc = DynamicPPL.hasacc(varinfo, Val(:LogLikelihood))
        if has_prior_acc
            stats = merge(stats, (logprior=DynamicPPL.getlogprior(varinfo),))
        end
        if has_likelihood_acc
            stats = merge(stats, (loglikelihood=DynamicPPL.getloglikelihood(varinfo),))
        end
        if has_prior_acc && has_likelihood_acc
            stats = merge(stats, (logjoint=DynamicPPL.getlogjoint(varinfo),))
        end
    end
    return ParamsWithStats(params, stats)
end

"""
    ParamsWithStats(
        param_vector::AbstractVector,
        ldf::DynamicPPL.LogDensityFunction,
        stats::NamedTuple=NamedTuple();
        include_colon_eq::Bool=true,
        include_log_probs::Bool=true,
    )

Generate a `ParamsWithStats` by re-evaluating the given `ldf` with the provided
`param_vector`.

This method obtains parameter values and statistics in one model evaluation, without
constructing an intermediate value trace.

Furthermore, if the `LogDensityFunction` has all fixed transforms (i.e., was constructed
with `fix_transforms=true`), and neither `include_log_probs` nor `include_colon_eq` is
set, then model re-evaluation is skipped entirely and the raw parameter values are
extracted directly from the parameter vector using the cached transforms.
"""
function ParamsWithStats(
    param_vector::AbstractVector,
    ldf::DynamicPPL.LogDensityFunction,
    stats::NamedTuple=NamedTuple();
    include_colon_eq::Bool=true,
    include_log_probs::Bool=true,
)
    return pws_with_eval(param_vector, ldf, stats; include_colon_eq, include_log_probs)
end
function pws_with_eval(
    param_vector::AbstractVector,
    ldf::DynamicPPL.LogDensityFunction,
    stats::NamedTuple=NamedTuple();
    include_colon_eq::Bool=true,
    include_log_probs::Bool=true,
)
    strategy = InitFromVector(param_vector, ldf)
    # `_pws_eval` is called separately from each branch so that `accs` -- and hence the
    # `(retval, varinfo)` tuple returned by `init!!` inside it -- has a concrete type at each
    # call site. If `accs` were `Union`-typed here, Julia 1.12's `-O2` optimizer would
    # heap-box that union-typed tuple and, because `retval` is unused, leave its pointer
    # fields uninitialized across a GC safepoint while the box is GC-rooted; a garbage
    # collection landing there scans those fields and segfaults in `gc_mark_obj8`.
    return if include_log_probs
        accs = (
            DynamicPPL.LogPriorAccumulator(),
            DynamicPPL.LogLikelihoodAccumulator(),
            DynamicPPL.RawValueAccumulator(include_colon_eq),
        )
        _pws_eval(ldf.model, accs, strategy, stats, true)
    else
        accs = (DynamicPPL.RawValueAccumulator(include_colon_eq),)
        _pws_eval(ldf.model, accs, strategy, stats, false)
    end
end
@noinline function _pws_eval(
    model::Model, accs::Tuple, strategy, stats::NamedTuple, include_log_probs::Bool
)
    # UnlinkAll() actually doesn't have any impact here, because there isn't even a
    # LogJacobianAccumulator; consequently, it doesn't matter whether we interpret the
    # parameters as being in linked space or not. However, we just include it for clarity.
    _, vi = DynamicPPL.init!!(model, VarInfo(AccumulatorTuple(accs)), strategy, UnlinkAll())
    params = densify!!(get_raw_values(vi))
    if include_log_probs
        stats = merge(
            stats,
            (
                logprior=DynamicPPL.getlogprior(vi),
                loglikelihood=DynamicPPL.getloglikelihood(vi),
                logjoint=DynamicPPL.getlogjoint(vi),
            ),
        )
    end
    return ParamsWithStats(params, stats)
end

# Specialisation for when the LDF is known to have all fixed transforms. In this case, we
# can avoid reevaluating the model because the transformed values + their transforms are
# all known (unless we need log probs, or `:=` results, in which case we will just have
# to reevaluate anyway).
function ParamsWithStats(
    param_vector::AbstractVector,
    ldf::LogDensityFunction{M,A,L,F,V,D,X,C,true},
    stats::NamedTuple=NamedTuple();
    include_colon_eq::Bool=true,
    include_log_probs::Bool=true,
) where {M,A,L,F,V,D,X,C}
    return if include_log_probs || include_colon_eq
        pws_with_eval(param_vector, ldf, stats; include_colon_eq, include_log_probs)
    else
        actual_length = length(param_vector)
        expected_length = LogDensityProblems.dimension(ldf)
        if actual_length != expected_length
            throw(
                ArgumentError(
                    "The length of the input vector is $(actual_length), but the LogDensityFunction expects a vector of length $(expected_length) based on the ranges that were extracted when the LogDensityFunction was constructed.",
                ),
            )
        end
        params = VarNamedTuple()
        for (vn, rat) in pairs(ldf._varname_ranges)
            top_sym = AbstractPPL.getsym(vn)
            template = get(ldf._varname_ranges.data, top_sym, DynamicPPL.NoTemplate())
            raw_val = rat.transform.transform(param_vector[rat.range])
            params = DynamicPPL.templated_setindex!!(params, raw_val, vn, template)
        end
        params = densify!!(params)
        ParamsWithStats(params, stats)
    end
end

function Base.show(io::IO, ::MIME"text/plain", pws::ParamsWithStats)
    printstyled(io, "ParamsWithStats"; bold=true)
    print(io, "\n ├─ ")
    if isempty(pws.params)
        printstyled(io, "params"; bold=true)
        println(io, " (empty)")
    else
        printstyled(io, "params"; bold=true)
        print(io, "\n │  ")
        DynamicPPL.VarNamedTuples.vnt_pretty_print(io, pws.params, " │  ", 0)
        println(io)
    end
    print(io, " └─ ")
    printstyled(io, "stats"; bold=true)
    if isempty(pws.stats)
        println(io, " (empty)")
    else
        n = length(pws.stats)
        for (i, (k, v)) in enumerate(pairs(pws.stats))
            if i == n
                print(io, "\n    └─ ")
            else
                print(io, "\n    ├─ ")
            end
            printstyled(io, k; color=:blue)
            print(io, " = ")
            show(io, v)
        end
    end
    return nothing
end

function Base.:(==)(pws1::ParamsWithStats, pws2::ParamsWithStats)
    return (pws1.params == pws2.params) & (pws1.stats == pws2.stats)
end
function Base.isequal(pws1::ParamsWithStats, pws2::ParamsWithStats)
    return isequal(pws1.params, pws2.params) && isequal(pws1.stats, pws2.stats)
end
function Base.hash(pws::ParamsWithStats, h::UInt)
    return hash(pws.params, hash(pws.stats, hash(:ParamsWithStats, h)))
end

"""
    InitFromParams(
        ps::ParamsWithStats,
        fallback::Union{Nothing,AbstractInitStrategy}=InitFromPrior()
    )

Initialise a model using the parameters stored in `ps`. The stats are ignored. `fallback` is
used if the model requires the value of a parameter which is not present in `ps.params`.
"""
function InitFromParams(
    ps::ParamsWithStats, fallback::Union{Nothing,AbstractInitStrategy}=InitFromPrior()
)
    return InitFromParams(ps.params, fallback)
end

_sampling_output_params(draw::ParamsWithStats) = draw.params
_sampling_output_params(draw::VarNamedTuple) = draw

"""
    getindex(output::AbstractMCMC.SamplingOutput, vn::VarName)
    getindex(output::AbstractMCMC.SamplingOutput, s::Symbol)

Return an iterations × chains matrix for `vn` or `s`, throwing a `KeyError` if any draw
lacks it. A `VarName` may name part of a stored variable, such as `@varname(x[1])`. A
`Symbol` names a statistic or a top-level variable, throwing an `ArgumentError` if it names
both anywhere in the output.
"""
function Base.getindex(
    output::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}}, vn::VarName
)
    return map(output.samples) do draw
        params = _sampling_output_params(draw)
        return haskey(params, vn) ? params[vn] : throw(KeyError(vn))
    end
end

function Base.getindex(
    output::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}}, s::Symbol
)
    stats(draw) = draw isa ParamsWithStats ? draw.stats : (;)
    any(draw -> haskey(stats(draw), s), output.samples) || return output[VarName{s}()]
    # `.data` alone can hold an emptied template; `keys` lists only stored variables.
    isvar(p) = haskey(p.data, s) && any(vn -> AbstractPPL.getsym(vn) === s, keys(p))
    if any(isvar ∘ _sampling_output_params, output.samples)
        throw(ArgumentError("`$s` is both a statistic and a variable; use `@varname($s)`"))
    end
    return map(draw -> get(() -> throw(KeyError(s)), stats(draw), s), output.samples)
end

"""
    chunk_ranges(n::Int, nchunks::Int)

Split `1:n` into at most `nchunks` contiguous ranges of as equal length as possible.
"""
function chunk_ranges(n::Int, nchunks::Int)
    nchunks = min(nchunks, n)
    bounds = round.(Int, range(0, n; length=(nchunks + 1)))
    return [(bounds[i] + 1):bounds[i + 1] for i in 1:nchunks]
end

"""
    reevaluate_with_chain(rng, model, chain::SamplingOutput, accs, fallback=nothing; multithreaded=false)

Evaluate each draw with `accs`, returning `(retval, varinfo)` pairs. Use `InitFromPrior()`
as `fallback` to sample missing parameters. Serial evaluation uses `rng` directly;
threaded evaluation seeds a separate RNG per draw before starting tasks. Accumulators are
copied per draw on both paths.
"""
function reevaluate_with_chain(
    rng::Random.AbstractRNG,
    model::DynamicPPL.Model,
    chain::AbstractMCMC.SamplingOutput,
    accs::NTuple{N,DynamicPPL.AbstractAccumulator},
    fallback::Union{DynamicPPL.AbstractInitStrategy,Nothing}=nothing;
    multithreaded::Bool=false,
) where {N}
    vi = DynamicPPL.VarInfo(DynamicPPL.AccumulatorTuple(accs))
    function evaluate(r, ps)
        return DynamicPPL.init!!(
            r,
            model,
            copy(vi),
            DynamicPPL.InitFromParams(_sampling_output_params(ps), fallback),
            DynamicPPL.UnlinkAll(),
        )
    end
    return map_chain_samples(evaluate, rng, chain.samples; multithreaded)
end

function map_chain_samples(f::F, rng, samples; multithreaded) where {F}
    if !multithreaded || isempty(samples)
        return map(ps -> f(rng, ps), samples)
    end
    # Each sample gets a fresh generator built from its own seed, so `rng` only has to
    # produce the seeds: copying it would rule out generators such as `RandomDevice`.
    seeds = rand(rng, UInt, length(samples))
    tasks = map(chunk_ranges(length(samples), Threads.nthreads())) do idxs
        Threads.@spawn map(i -> f(Random.Xoshiro(seeds[i]), samples[i]), idxs)
    end
    return reshape(reduce(vcat, fetch.(tasks)), size(samples))
end

function Base.convert(
    ::Type{AbstractMCMC.ParamsWithStats{<:NamedTuple{(:values, :names)}}},
    draw::Union{ParamsWithStats,VarNamedTuple},
)
    params = Iterators.flatten(
        AbstractPPL.varname_and_value_leaves(vn, value) for
        (vn, value) in pairs(_sampling_output_params(draw))
    )
    stats = draw isa ParamsWithStats ? draw.stats : (;)
    if !all(stat -> stat isa Union{Real,Missing}, stats)
        stats = flat_leaves(
            leaf for leaf in AbstractPPL.varname_and_value_leaves(stats) if
            last(leaf) isa Union{Real,Missing}
        )
    end
    return AbstractMCMC.ParamsWithStats(flat_leaves(params), stats)
end

function flat_leaves(leaves)
    # A flat draw holds `missing` by omitting the name.
    leaves = [leaf for leaf in leaves if !ismissing(last(leaf))]
    for (vn, value) in leaves
        value isa Real ||
            throw(ArgumentError("flat draw leaf `$vn` must be real, got $(typeof(value))"))
    end
    # `Union{}` is the identity of `promote_type`, so an empty draw is `Union{}[]`.
    T = mapreduce(typeof ∘ last, promote_type, leaves; init=Union{})
    values = T[last(leaf) for leaf in leaves]
    return (; values, names=Symbol[Symbol(vn) for (vn, _) in leaves])
end

"""
    returned(model::Model, chain::AbstractMCMC.SamplingOutput)

Return a matrix of model return values evaluated at each draw's parameters.
"""
function returned(
    model::Model, chain::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}}
)
    return map(draw -> returned(model, _sampling_output_params(draw)), chain.samples)
end

for f in (:logjoint, :logprior, :(Distributions.loglikelihood))
    @eval function $f(
        model::Model,
        chain::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}},
    )
        return map(draw -> $f(model, _sampling_output_params(draw)), chain.samples)
    end
end

for f in (:pointwise_logdensities, :pointwise_loglikelihoods, :pointwise_prior_logdensities)
    @eval begin
        """
            $($f)(model::Model, chain::AbstractMCMC.SamplingOutput; factorize=false)

        Evaluate `$($f)` at each draw and return a `SamplingOutput` of `VarNamedTuple`s.
        Keep the input's iteration indices and tag; omit sampling statistics and sampler
        states. All model parameters must be supplied in each draw.

        $(_FACTORIZE_KWARG_DOC)
        """
        function $f(
            model::Model,
            chain::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}};
            factorize=false,
        )
            densities = map(chain.samples) do draw
                $f(model, InitFromParams(_sampling_output_params(draw), nothing); factorize)
            end
            return AbstractMCMC.SamplingOutput(densities, chain)
        end
    end
end

"""
    predict([rng::AbstractRNG,] model::Model, params::Union{VarNamedTuple,ParamsWithStats}; include_all=false)

Sample predictions using a `VarNamedTuple` or the parameters of a `ParamsWithStats`
to initialise latent LHS variables, drawing absent latent values from their priors.
Existing observed and fixed bindings retain their roles.

!!! warning "Partially supplied multivariate variables"
    For a variable such as `x ~ MvNormal(...)`, supplying only `x[1]` resamples the whole vector.
    Use separate scalar `~` statements to condition on individual components.

Return a [`ParamsWithStats`](@ref) containing predicted parameters and freshly evaluated
log probabilities. By default, omit parameters supplied in `params`; set `include_all=true`
to retain them. If omitted, `rng` defaults to `Random.default_rng()`.
"""
function predict(
    rng::Random.AbstractRNG, model::Model, params::VarNamedTuple; include_all::Bool=false
)
    vi = VarInfo(
        AccumulatorTuple(
            LogPriorAccumulator(), LogLikelihoodAccumulator(), RawValueAccumulator(true)
        ),
    )
    _, vi = init!!(rng, model, vi, InitFromParams(params), UnlinkAll())
    prediction = ParamsWithStats(vi)
    return if include_all
        prediction
    else
        # Re-key `params` with the model's templates, as `to_samples` does, so the model's
        # leaves below match any index form in `params`; keep only the parts the model holds.
        supplied = VarNamedTuple()
        for (vn, value) in pairs(params)
            # Must read `params` at the model's keys, not expand `value`: expanding reads
            # unassigned elements and treats a `Tuple` as a single leaf.
            leaves = if haskey(prediction.params, vn)
                ((vn, value),)
            else
                model_leaves = Iterators.filter(l -> subsumes(vn, l), keys(prediction.params))
                ((l, params[l]) for l in model_leaves if haskey(params, l))
            end
            for (leaf, leaf_value) in leaves
                template = prediction.params.data[AbstractPPL.getsym(leaf)]
                supplied = templated_setindex!!(supplied, leaf_value, leaf, template)
            end
        end
        predicted_params = VarNamedTuple()
        # Raw values retain sampled-variable boundaries before arrays are densified.
        for (vn, value) in pairs(get_raw_values(vi))
            leaves = AbstractPPL.varname_and_value_leaves(vn, value)
            isempty(leaves) && haskey(supplied, vn) && !ismissing(supplied[vn]) && continue
            keep_all = all(
                p -> !haskey(supplied, first(p)) || ismissing(supplied[first(p)]), leaves
            )
            retained = keep_all ? ((vn, value),) : leaves
            for (leaf, leaf_value) in retained
                if keep_all || !haskey(supplied, leaf) || ismissing(supplied[leaf])
                    predicted_params = templated_setindex!!(
                        predicted_params,
                        leaf_value,
                        leaf,
                        prediction.params.data[AbstractPPL.getsym(leaf)],
                    )
                end
            end
        end
        ParamsWithStats(densify!!(predicted_params), prediction.stats)
    end
end
function predict(rng::Random.AbstractRNG, model::Model, params::ParamsWithStats; kwargs...)
    return predict(rng, model, params.params; kwargs...)
end
function predict(model::Model, params::Union{VarNamedTuple,ParamsWithStats}; kwargs...)
    return predict(Random.default_rng(), model, params; kwargs...)
end

"""
    predict([rng::AbstractRNG,] model::Model, chain::AbstractMCMC.SamplingOutput; include_all=false, multithreaded=false)

Sample predictions using each draw's parameters, drawing absent variables from their priors.

Return a `SamplingOutput` with the input's iteration indices and tag, and freshly evaluated
log probabilities. Set `include_all=true` to retain parameters supplied by each input draw.
Sampling times and sampler states are not carried over to the predictions.
Set `multithreaded=true` to evaluate draws in parallel using a separate RNG seeded for each draw.
Those predictions differ from the single-threaded ones for that same `rng`, which draws
every sample from one stream.
"""
function predict(
    rng::Random.AbstractRNG,
    model::Model,
    chain::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}};
    include_all::Bool=false,
    multithreaded::Bool=false,
)
    evaluate(rng, draw) = predict(rng, model, _sampling_output_params(draw); include_all)
    predictions = map_chain_samples(evaluate, rng, chain.samples; multithreaded)
    return AbstractMCMC.SamplingOutput(predictions, chain)
end
function predict(
    model::Model,
    chain::AbstractMCMC.SamplingOutput{<:Union{ParamsWithStats,VarNamedTuple}};
    kwargs...,
)
    return predict(Random.default_rng(), model, chain; kwargs...)
end
