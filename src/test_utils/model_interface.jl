# model_interface.jl
# ------------------
#
# This file contains the functions that the models inside models.jl should
# implement.

"""
    logprior_true(model, args...)

Return the `logprior` of `model` for `args`.

This should generally be implemented by hand for every specific `model`.

See also: [`logjoint_true`](@ref), [`loglikelihood_true`](@ref).
"""
function logprior_true end

"""
    loglikelihood_true(model, args...)

Return the `loglikelihood` of `model` for `args`.

This should generally be implemented by hand for every specific `model`.

See also: [`logjoint_true`](@ref), [`logprior_true`](@ref).
"""
function loglikelihood_true end

"""
    logjoint_true(model, args...)

Return the `logjoint` of `model` for `args`.

Defaults to `logprior_true(model, args...) + loglikelihood_true(model, args..)`.

This should generally be implemented by hand for every specific `model`
so that the returned value can be used as a ground-truth for testing things like:

1. Validity of evaluation of `model` using a particular implementation of `AbstractVarInfo`.
2. Validity of a sampler when combined with DynamicPPL by running the sampler twice: once targeting ground-truth functions, e.g. `logjoint_true`, and once targeting `model`.

And more.

See also: [`logprior_true`](@ref), [`loglikelihood_true`](@ref).
"""
function logjoint_true(model::Model, args...)
    return logprior_true(model, args...) + loglikelihood_true(model, args...)
end

"""
    logjoint_true_with_logabsdet_jacobian(model::Model, args...)

Return a tuple `(args_unconstrained, logjoint)` of `model` for `args`.

Unlike [`logjoint_true`](@ref), the returned logjoint computation includes the
log-absdet-jacobian adjustment, thus computing logjoint for the unconstrained variables.

Note that `args` are assumed be in the support of `model`, while `args_unconstrained`
will be unconstrained.

This should generally not be implemented directly, instead one should implement
[`logprior_true_with_logabsdet_jacobian`](@ref) for a given `model`.

See also: [`logjoint_true`](@ref), [`logprior_true_with_logabsdet_jacobian`](@ref).
"""
function logjoint_true_with_logabsdet_jacobian(model::Model, args...)
    args_unconstrained, lp = logprior_true_with_logabsdet_jacobian(model, args...)
    return args_unconstrained, lp + loglikelihood_true(model, args...)
end

"""
    logprior_true_with_logabsdet_jacobian(model::Model, args...)

Return a tuple `(args_unconstrained, logprior_unconstrained)` of `model` for `args...`.

Unlike [`logprior_true`](@ref), the returned logprior computation includes the
log-absdet-jacobian adjustment, thus computing logprior for the unconstrained variables.

Note that `args` are assumed be in the support of `model`, while `args_unconstrained`
will be unconstrained.

See also: [`logprior_true`](@ref).
"""
function logprior_true_with_logabsdet_jacobian end

"""
    varnames(model::Model)

Return a collection of `VarName` as they are expected to appear in the model.

Even though it is recommended to implement this by hand for a particular `Model`, a default
implementation that evaluates the model is provided.
"""
function varnames(model::Model)
    vval_acc = DynamicPPL.VectorValueAccumulator()
    vi = VarInfo((vval_acc,))
    _, vi = DynamicPPL.init!!(model, vi, InitFromPrior(), UnlinkAll())
    vvals = DynamicPPL.getacc(vi, Val(DynamicPPL.accumulator_name(vval_acc))).values
    # Concretise the element type.
    return [x for x in keys(vvals)]
end

"""
    posterior_mean(model::Model)

Return a `NamedTuple` compatible with `varnames(model)` where the values represent
the posterior mean under `model`.

"Compatible" means that a `varname` from `varnames(model)` can be used to extract the
corresponding value using e.g. `AbstractPPL.getvalue(posterior_mean(model), varname)`.
"""
function posterior_mean end

"""
    rand_prior_true([rng::AbstractRNG, ]model::DynamicPPL.Model)

Return a `NamedTuple` of realizations from the prior of `model` compatible with `varnames(model)`.
"""
function rand_prior_true(model::DynamicPPL.Model)
    return rand_prior_true(Random.default_rng(), model)
end

"""
    test_model_laws(model, o::NamedTuple, p::NamedTuple; arguments=(;), covariate=nothing, rng)

Test the laws listed under [`DynamicPPL.conditioned`](@ref) on `model`. `o` and `p` bind
disjoint variables that `model` leaves unbound. `arguments` maps argument observations of
`model` to replacement values, and `covariate` names an argument that cannot be bound.

Models are compared by their free variables, their `conditioned` and `fixed` contents by
lookup, and their log density at a shared draw, not by `==`.
"""
function test_model_laws(
    model,
    o::NamedTuple,
    p::NamedTuple;
    arguments=(;),
    covariate=nothing,
    rng=Random.default_rng(),
)
    vns(nt) = map(k -> AbstractPPL.VarName{k}(), keys(nt))
    function holds(values, nt)
        return all(vn -> haskey(values, vn), vns(nt)) &&
               all(k -> isequal(values[AbstractPPL.VarName{k}()], nt[k]), keys(nt))
    end
    @testset "model laws" begin
        listing = conditioned(model)
        mo = condition(model, o)
        mp = fix(model, p)
        @test holds(conditioned(mo), o)                                            # C1
        @test _equivalent(decondition(mo, vns(o)...), model, rng)                  # C2
        @test _equivalent(condition(mo, p), condition(condition(model, p), o), rng)  # C3
        @test _same_lookup(conditioned(model), listing)                           # C4
        @test holds(fixed(mp), p)                                                  # F1
        @test _equivalent(unfix(mp, vns(p)...), model, rng)                        # F2
        @test _equivalent(decondition(mo, vns(p)...), mo, rng)                     # R1
        @test _equivalent(unfix(mp, vns(o)...), mp, rng)                           # R1
        θ = rand(rng, mp)
        pointwise = pointwise_loglikelihoods(
            condition(model, p), InitFromParams(θ, nothing)
        )
        terms = sum(vn -> sum(pointwise[vn]), vns(p))
        @test logjoint(mp, θ) + terms ≈ logjoint(condition(model, p), θ)            # D1
        @test_throws ArgumentError fix(mo, o)                                      # X1
        @test_throws ArgumentError condition(mp, p)                                # X2
        @test _equivalent(fix(mo, p), condition(mp, o), rng)                       # X3
        for (k, v) in pairs(arguments)
            vn = AbstractPPL.VarName{k}()
            @test haskey(conditioned(model), vn)                                   # A1
            @test_throws ArgumentError fix(model, vn => v)                         # A2
            @test isequal(conditioned(condition(model, vn => v))[vn], v)           # A3
            @test any(
                n -> AbstractPPL.subsumes(vn, n), keys(rand(rng, decondition(model, vn)))
            )  # A4
        end
        if covariate !== nothing
            @test_throws ArgumentError condition(model, covariate => 1.0)          # U1
        end
        again = condition(model, o)
        @test isequal(mo, again) && hash(mo) == hash(again)                       # E1
        @test !(mo == again) || _equivalent(mo, again, rng)                         # E1
        removals = [
            [(mo, decondition, vn) for vn in vns(o)]
            [(mp, unfix, vn) for vn in vns(p)]
            [(model, decondition, AbstractPPL.VarName{k}()) for k in keys(arguments)]
        ]
        for (parent, at) in (
            (_at_field, @varname(s)),
            (_at_index, @varname(s[2])),
            (_at_prefix, @varname(s.q)),
        )
            for (m, remove, vn) in removals
                inside = parent(remove(m, vn))
                outside = remove(parent(m), AbstractPPL.prefix(vn, at))
                @test _equivalent(inside, outside, rng)                            # S1
            end
            for (m, remove) in ((mo, decondition), (mp, unfix))
                @test _equivalent(parent(remove(m)), remove(parent(m), @varname(s)), rng)  # S1
            end
        end
    end
end

# Parents for S1, which places a submodel under a field, under an index, and with its own
# prefix.
@model _at_field(c) = s ~ to_submodel(c)
@model function _at_index(c)
    s = Vector{Any}(undef, 2)
    return s[2] ~ to_submodel(c)
end
@model _at_prefix(c) = s ~ to_submodel(prefix(c, @varname(q)))

function _same_lookup(a, b)
    return all(k -> haskey(b, k) && isequal(a[k], b[k]), keys(a)) &&
           all(k -> haskey(a, k), keys(b))
end
function _equivalent(a, b, rng)
    θ = rand(rng, a)
    return Set(keys(θ)) == Set(keys(rand(rng, b))) &&
           _same_lookup(conditioned(a), conditioned(b)) &&
           _same_lookup(fixed(a), fixed(b)) &&
           logjoint(a, θ) ≈ logjoint(b, θ)
end
