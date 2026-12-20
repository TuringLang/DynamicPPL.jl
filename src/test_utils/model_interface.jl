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
    test_model_laws(model, o, p; arguments=(), covariate=nothing, rng=Random.default_rng())

Test `model` against the laws listed under [`DynamicPPL.conditioned`](@ref).

`o` and `p` bind disjoint variables that `model` leaves unbound; the checks that remove or
rebind the names of an empty one are skipped. `arguments` maps entries of `model`'s
positional arguments, passed as data or as `missing`, to replacement values; the laws pass
these to `model.f`, so `model` must come straight from its constructor. `covariate` names an
argument that cannot be bound. `o`, `p` and `arguments` are each a `NamedTuple` or
a collection of `VarName => value` pairs.

Models are compared by their free variables, their `conditioned` and `fixed` contents by
lookup, and their log density at a shared draw, not by `==`. S1 and S2 place `model` under
a field, an index, its own prefix, two levels, beside a second child, and without a prefix.
"""
function test_model_laws(
    model, o, p; arguments=(), covariate=nothing, rng=Random.default_rng()
)
    o, p, arguments = _pairs(o), _pairs(p), _pairs(arguments)
    vns(ps) = map(first, ps)
    holds(values, ps) = all(((vn, v),) -> haskey(values, vn) && isequal(values[vn], v), ps)
    ≃(a, b) = _equivalent(a, b, rng)
    unchanged = deepcopy((conditioned(model), fixed(model), model.args))
    data = filter(((vn, _),) -> !DynamicPPL._anymissing(_argument(model, vn)), arguments)
    @testset "model laws" begin
        mo = condition(model, o...)
        mp = fix(model, p...)
        @test holds(conditioned(mo), o)                                         # C1
        isempty(o) || @test decondition(mo, vns(o)...) ≃ model                  # C2
        @test condition(mo, p...) ≃ condition(condition(model, p...), o...)     # C3
        @test holds(fixed(mp), p)                                               # F1
        isempty(p) || @test unfix(mp, vns(p)...) ≃ model                        # F2
        draw = rand(rng, model)
        for (op, m, ps) in ((condition, mo, o), (fix, mp, p))
            others = map(((vn, _),) -> vn => draw[vn], ps)
            @test op(m, others...) ≃ op(model, others...)                       # rule 3
        end
        removals = [
            [(mo, decondition, vn) for vn in vns(o)]
            [(mp, unfix, vn) for vn in vns(p)]
            [(model, decondition, vn) for vn in vns(data)]
        ]
        for (m, remove, vn) in removals
            role, other =
                remove === decondition ? (conditioned, fixed) : (fixed, conditioned)
            removed = remove(m, vn)
            @test !any(k -> _overlaps(k, vn), keys(role(removed)))              # R1
            @test _same_lookup(role(removed), role(m), k -> !_overlaps(k, vn))  # R1
            @test _same_lookup(other(removed), other(m))                        # R1
        end
        isempty(p) || @test decondition(mp, vns(p)...) ≃ mp                     # R1
        isempty(o) || @test unfix(mo, vns(o)...) ≃ mo                           # R1
        θ = rand(rng, mp)
        pointwise = pointwise_loglikelihoods(
            condition(model, p...), InitFromParams(θ, nothing)
        )
        terms = sum(vn -> sum(pointwise[vn]), vns(p); init=0.0)
        @test logjoint(mp, θ) + terms ≈ logjoint(condition(model, p...), θ)     # D1
        isempty(o) || @test_throws ArgumentError fix(mo, o...)                  # X1
        isempty(p) || @test_throws ArgumentError condition(mp, p...)            # X2
        @test fix(mo, p...) ≃ condition(mp, o...)                               # X3
        for (vn, v) in arguments
            passed = _passing(model, vn, v)
            @test condition(model, vn => v) ≃ passed                            # A5
            bound = conditioned(condition(model, vn => v))[vn]
            @test isequal(bound, _argument(passed, vn))                         # A3
            ismissing(_argument(model, vn)) || continue
            @test model ≃ decondition(passed, vn)                               # A6
            @test decondition(model, vn) ≃ model                                # R1
        end
        for (vn, v) in data
            @test isequal(conditioned(model)[vn], _argument(model, vn))         # A1
            @test_throws ArgumentError fix(model, vn => v)                      # A2
            latent = decondition(model, vn)
            new = setdiff(Set(keys(rand(rng, latent))), Set(keys(rand(rng, model))))
            @test !isempty(new) && all(k -> AbstractPPL.subsumes(vn, k), new)   # A4
            @test condition(latent, vn => _argument(model, vn)) ≃ model         # A4
        end
        if covariate !== nothing
            @test_throws ArgumentError condition(model, covariate => 1.0)       # U1
            @test_throws ArgumentError fix(model, covariate => 1.0)             # U1
        end
        again = condition(model, o...)
        @test !isequal(mo, again) || hash(mo) == hash(again)                    # E1
        @test (mo == again) !== true || (isequal(mo, again) && mo ≃ again)      # E1
        isempty(o) && isempty(p) || @test !isequal(mo, mp)                      # E1
        for (parent, at) in _parents()
            # S1
            for (m, remove, vn) in removals
                _needs_size(vn) && continue
                outside = remove(parent(m, model), DynamicPPL._prefixed(vn, at))
                @test parent(remove(m, vn), model) ≃ outside
            end
            for (m, remove) in ((mo, decondition), (mp, unfix))
                @test parent(remove(m), model) ≃ _remove_at(remove, parent(m, model), at)
            end
            # S2
            for (m, op, ps) in ((mo, condition, o), (mp, fix, p)), (vn, v) in ps
                _needs_size(vn) && continue
                outside = op(parent(model, model), DynamicPPL._prefixed(vn, at) => v)
                inside = parent(op(model, vn => v), model)
                @test _equivalent(outside, inside, rng; lookup=false)
                @test_throws ArgumentError rand(
                    rng, op(parent(m, model), DynamicPPL._prefixed(vn, at) => v)
                )
            end
            for (vn, v) in arguments
                _needs_size(vn) && continue
                outside = condition(parent(model, model), DynamicPPL._prefixed(vn, at) => v)
                if ismissing(_argument(model, vn))
                    inside = parent(condition(model, vn => v), model)
                    @test _equivalent(outside, inside, rng; lookup=false)
                else
                    @test_throws ArgumentError rand(rng, outside)
                end
            end
        end
        @test isequal(unchanged, (conditioned(model), fixed(model), model.args))  # C4
    end
end

_pairs(nt::NamedTuple) = map((k, v) -> AbstractPPL.VarName{k}() => v, keys(nt), values(nt))
_pairs(ps) = Tuple(ps)

_argument(model, vn) = AbstractPPL.getoptic(vn)(model.args[AbstractPPL.getsym(vn)])
function _passing(model, vn, value)
    sym, optic = AbstractPPL.getsym(vn), AbstractPPL.getoptic(vn)
    arg = model.args[sym]
    # As in `condition`, a value at an array's data converts exactly to its type; at a
    # `missing` position it widens the argument.
    if arg isa AbstractArray && optic isa AbstractPPL.Index
        (; ix, kw) = AbstractPPL.concretize_top_level(optic, arg)
        held = view(arg, ix...; kw...)
        T = DynamicPPL._nonmissing_type(arg)
        exact(h, v) = DynamicPPL._entry_value(T, !DynamicPPL._allmissing(h), v)
        value = ndims(held) > 0 ? map(exact, held, value) : exact(held[], value)
    end
    arg = Accessors.set(arg, optic, value)
    return model.f(merge(model.args, NamedTuple{(sym,)}((arg,)))...; model.defaults...)
end

_overlaps(a, b) = AbstractPPL.subsumes(a, b) || AbstractPPL.subsumes(b, a)

# Parents for S1 and S2, each with the address of the tested child or `nothing` for none.
# Their arguments take names such as `var"#c"`, which models rarely use: an unprefixed
# child's variables share the parent's names, where an argument would make them covariates.
@model _at_field(var"#c") = s ~ to_submodel(var"#c")
@model function _at_index(var"#c")
    s = Vector{Any}(undef, 2)
    return s[2] ~ to_submodel(var"#c")
end
@model _at_prefix(var"#c") = s ~ to_submodel(prefix(var"#c", @varname(q)))
@model _two_level(var"#c") = s ~ to_submodel(_at_index(var"#c"))
@model _two_children(var"#c", var"#d") = (
    s ~ to_submodel(var"#c"); t ~ to_submodel(var"#d")
)
@model _unprefixed(var"#c") = s ~ to_submodel(var"#c", false)
function _parents()
    return (
        ((c, _) -> _at_field(c), @varname(s)),
        ((c, _) -> _at_index(c), @varname(s[2])),
        ((c, _) -> _at_prefix(c), @varname(s.q)),
        ((c, _) -> _two_level(c), @varname(s.s[2])),
        (_two_children, @varname(s)),
        ((c, _) -> _unprefixed(c), nothing),
    )
end
# S1 and S2 leave out `begin`, `end`, `:` and `CartesianIndex`, which a parent cannot size
# without a template.
function _needs_size(vn)
    optic = AbstractPPL.getoptic(vn)
    optic isa AbstractPPL.Index || return false
    return AbstractPPL.is_dynamic(optic) ||
           any(i -> i isa Union{Colon,CartesianIndex}, optic.ix)
end
_remove_at(remove, model, ::Nothing) = remove(model)
_remove_at(remove, model, at) = remove(model, at)

function _same_lookup(a, b, within=Returns(true))
    return all(k -> !within(k) || (haskey(b, k) && isequal(a[k], b[k])), keys(a)) &&
           all(k -> !within(k) || haskey(a, k), keys(b))
end
# S2 passes `lookup=false`: a parent's `conditioned` and `fixed` omit its children's bindings.
function _equivalent(a, b, rng; lookup=true)
    θ = rand(rng, a)
    return Set(keys(θ)) == Set(keys(rand(rng, b))) &&
           (!lookup || _same_lookup(conditioned(a), conditioned(b))) &&
           (!lookup || _same_lookup(fixed(a), fixed(b))) &&
           logjoint(a, θ) ≈ logjoint(b, θ) &&
           loglikelihood(a, θ) ≈ loglikelihood(b, θ)
end
