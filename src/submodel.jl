"""
    Submodel{M,AutoPrefix}

A wrapper around a model, plus a flag indicating whether it should be automatically
prefixed with the left-hand variable in a `~` statement.
"""
struct Submodel{M,AutoPrefix}
    model::M
end

"""
    to_distribution(model)

Convert `model` to a distribution for use on the right-hand side of `~`.

In `variables ~ to_distribution(model)`, `variables` receives the latent variables
represented by the resulting distribution. The concrete representation and density depend
on the method for `typeof(model)`. This differs from [`to_submodel`](@ref), which assigns a
wrapped model's return value to the left-hand side and records its latent variables
separately.
"""
function to_distribution end

abstract type _StanDifferentiableFunction end
(f::_StanDifferentiableFunction)(x::AbstractArray{<:Real}) = _stan_value(f, x)

function _stan_value end
function _stan_value_and_pushforward end
function _stan_value_and_pullback end

# ----------------------
# Constructing submodels
# ----------------------

"""
    to_submodel(model::Model[, auto_prefix::Bool])

Wrap `model` for use on the right-hand side of `~`.

In `value ~ to_submodel(model)`, `model` is evaluated, its return value is assigned to
`value`, and its latent variables are recorded separately in the surrounding trace. By
default, their names are prefixed with the left-hand side: a latent variable `x` becomes
`value.x`. This differs from [`to_distribution`](@ref), which assigns the represented latent
variables themselves to the left-hand side.

Conceptually, `to_submodel(model)` is a `returned_value(model)` wrapper: its value is the
model's return value, not its latent variables.

`Submodel` is not a `Distribution`; it provides this tilde behavior but no standalone
`logpdf` method.

!!! warning
    Operations normally associated with `left ~ right`, such as [`condition`](@ref), do not
    necessarily work with `to_submodel`.

!!! warning
    Keep `auto_prefix=true` unless the wrapped model has been explicitly prefixed. Disabling
    automatic prefixing can make latent-variable names collide.

# Arguments

- `model::Model`: the model to wrap.
- `auto_prefix::Bool=true`: whether to prefix the model's latent variables with the
  left-hand side of `~`.

# Examples

```jldoctest submodel-to_submodel
julia> using DynamicPPL, Distributions

julia> @model function demo1(x)
           x ~ Normal()
           return 1 + abs(x)
       end;

julia> @model function demo2(x, y)
            a ~ to_submodel(demo1(x))
            return y ~ Uniform(0, a)
       end;
```

When sampling from `demo2(missing, 0.4)`, the latent variable `x` is prefixed with `a`, the
left-hand side of the tilde:

```jldoctest submodel-to_submodel
julia> model = demo2(missing, 0.4);

julia> haskey(rand(model), @varname(a.x))
true
```

The variable `a` receives the return value of `demo1` and can be used in subsequent lines,
as in the definition of `y` above.

We can verify that the log joint probability of the model accumulated in `vi` is correct:

```jldoctest submodel-to_submodel
julia> accs = setacc!!(VarInfo(), RawValueAccumulator(false));

julia> _, accs = init!!(model, accs, InitFromPrior(), UnlinkAll());

julia> x = get_raw_values(accs)[@varname(a.x)];

julia> getlogjoint(accs) ≈ logpdf(Normal(), x) + logpdf(Uniform(0, 1 + abs(x)), 0.4)
true
```

## Without automatic prefixing

If `auto_prefix=false`, the submodel's latent-variable names are unchanged.
```jldoctest submodel-to_submodel-prefix; setup=:(using Distributions)
julia> @model function demo1(x)
           x ~ Normal()
           return 1 + abs(x)
       end;

julia> @model function demo2_no_prefix(x, z)
            a ~ to_submodel(demo1(x), false)
            return z ~ Uniform(-a, 1)
       end;

julia> model = demo2_no_prefix(missing, 0.4);

julia> haskey(rand(model), @varname(x))  # here we just use `x` instead of `a.x`
true
```
However, not using prefixing is generally not recommended as it can lead to variable name
clashes unless one is careful. For example, if the same submodel is used multiple times in a
model, not using prefixing will lead to variable name clashes.

One can manually specify a prefix using [`prefix(::Model, prefix_varname)`](@ref):

```jldoctest submodel-to_submodel-prefix
julia> @model function demo2(x, y, z)
            a ~ to_submodel(prefix(demo1(x), @varname(sub1)), false)
            b ~ to_submodel(prefix(demo1(y), @varname(sub2)), false)
            return z ~ Uniform(-a, b)
       end;

julia> model = demo2(missing, missing, 0.4);

julia> haskey(rand(model), @varname(sub1.x))
true

julia> haskey(rand(model), @varname(sub2.x))
true
```
"""
to_submodel(m::Model, auto_prefix::Bool=true) = Submodel{typeof(m),auto_prefix}(m)

# ---------------------------
# Submodels in tilde-pipeline
# ---------------------------

"""
    DynamicPPL.tilde_assume!!(
        context::AbstractContext,
        right::DynamicPPL.Submodel,
        vn::VarName,
        ::Any,
        vi::AbstractVarInfo
    )

Evaluate the submodel with the given context.
"""
function tilde_assume!!(
    context::AbstractContext,
    right::DynamicPPL.Submodel,
    vn::VarName,
    ::Any,
    vi::AbstractVarInfo,
)
    return _evaluate!!(right, vi, context, vn)
end

"""
    inherit_bindings(parent::Model, right, vn::VarName)

Return `right`, or for a submodel at `vn`, the submodel whose model also holds the bindings
and removals of `parent`. Names are absolute: the child's own bindings take the prefix the
child receives at `vn`, and `parent`'s removals apply to them. A parent binding cannot
replace one of the child's, including its argument observations.
"""
inherit_bindings(::Model, right, ::VarName) = right
function inherit_bindings(
    parent::Model, submodel::Submodel{M,AutoPrefix}, vn::VarName
) where {M<:Model,AutoPrefix}
    inargnames(vn, parent) && throw(
        ArgumentError(
            "`$(prefix(parent.context, vn))`: submodel LHS cannot be an argument"
        ),
    )
    vn_prefix = if AutoPrefix
        prefix(parent.context, vn)
    else
        last(extract_prefixes(parent.context))
    end
    child = submodel.model
    _check_namespace(parent.bindings.observed, vn_prefix)
    _check_namespace(parent.bindings.fixed, vn_prefix)
    own = prefix_cond_and_fixed_variables(child.bindings, vn_prefix)
    pb = parent.bindings
    foreach(m -> _check_index_form(m, vn_prefix), pb.deconditioned)
    foreach(m -> _check_index_form(m, vn_prefix), pb.unfixed)
    observed = _remove_all(own.observed, pb.deconditioned)
    fixed = _remove_all(own.fixed, pb.unfixed)
    _check_disjoint(pb.observed, observed)
    _check_disjoint(pb.observed, fixed)
    _check_disjoint(pb.fixed, observed)
    _check_disjoint(pb.fixed, fixed)
    model = _with_bindings(
        child,
        _merge_below(pb.observed, observed, vn_prefix),
        _merge_below(pb.fixed, fixed, vn_prefix),
        own.deconditioned,
        (pb.unfixed..., own.unfixed...),
    )
    model = _inherit_removals(pb.deconditioned, model, vn_prefix)
    _check_child_arguments(pb, model, vn_prefix)
    return to_submodel(model, AutoPrefix)
end
# A removal must index a submodel address in the address's form: `begin`, `end`, masks,
# `CartesianIndex` and a linear index into a matrix of submodels would match no submodel.
_check_index_form(marker, ::Nothing) = nothing
_check_index_form(::Union{Nothing,VarNamedTuple}, ::VarName) = nothing
function _check_index_form(marker::VarName, vn_prefix::VarName)
    AbstractPPL.getsym(marker) === AbstractPPL.getsym(vn_prefix) || return nothing
    _same_index_form(AbstractPPL.getoptic(vn_prefix), AbstractPPL.getoptic(marker)) ||
        throw(
            ArgumentError(
                "`$marker` cannot be matched to the submodel at `$vn_prefix`: index a " *
                "submodel address with as many indices as it has, and without `begin`, " *
                "`end`, Boolean masks or `CartesianIndex`",
            ),
        )
    return nothing
end
function _same_index_form(
    p::AbstractPPL.Property{S}, optic::AbstractPPL.Property{S}
) where {S}
    return _same_index_form(p.child, optic.child)
end
function _same_index_form(p::AbstractPPL.Index, optic::AbstractPPL.Index)
    length(p.ix) == length(optic.ix) &&
        !_needs_shape(AbstractPPL.ohead(optic)) &&
        !any(_is_cartesian, optic.ix) || return false
    return _same_index_form(p.child, optic.child)
end
_same_index_form(p, optic) = true
_is_cartesian(i) = i isa Union{CartesianIndex,AbstractArray{<:CartesianIndex}}

# A function barrier: Julia 1.10 splits the small `Union` that `_merge_below` returns only
# at a call, so building the `NamedTuple` inline leaves the submodel's type abstract.
function _with_bindings(child::Model, observed, fixed, deconditioned, unfixed)
    return _rebuild(child; bindings=(; observed, fixed, deconditioned, unfixed))
end

"""
    prefix_cond_and_fixed_variables(bindings::NamedTuple, prefix)

Prefix the conditioned and fixed values and the removal markers in `bindings` with
`prefix`, a `VarName` or `nothing`.
"""
prefix_cond_and_fixed_variables(bindings::NamedTuple, ::Nothing) = bindings
function prefix_cond_and_fixed_variables(bindings::NamedTuple, vn_prefix::VarName)
    prefix_marker(::Nothing) = vn_prefix
    prefix_marker(marker::VarName) = AbstractPPL.prefix(marker, vn_prefix)
    prefix_marker(markers::VarNamedTuple) = _prefix_values(markers, vn_prefix)
    return (;
        observed=_prefix_values(bindings.observed, vn_prefix),
        fixed=_prefix_values(bindings.fixed, vn_prefix),
        deconditioned=map(prefix_marker, bindings.deconditioned),
        unfixed=map(prefix_marker, bindings.unfixed),
    )
end
_prefix_values(values::VarNamedTuple, ::Nothing) = values
_prefix_values(values::VarNamedTuple{()}, ::VarName) = values
function _prefix_values(values::VarNamedTuple, vn_prefix::VarName)
    return setindex!!(VarNamedTuple(), values, vn_prefix)
end

# A binding at the submodel's address must hold the child's variables, not a value.
_check_namespace(::VarNamedTuple, ::Nothing) = nothing
function _check_namespace(values::VarNamedTuple, vn::VarName)
    haskey(values, vn) || return nothing
    values[vn] isa Union{VarNamedTuple,NamedTuple} || throw(
        ArgumentError(
            "`$vn` is a submodel's address; bind the submodel's variables below it instead",
        ),
    )
    return nothing
end

# The child reads only names below `vn_prefix`; merging the parent's whole table there would
# cost its size on every submodel entry, quadratic in the number of children.
_merge_below(parent::VarNamedTuple, ::VarNamedTuple{()}, vn_prefix) = parent
function _merge_below(parent::VarNamedTuple, child::VarNamedTuple, vn_prefix)
    vn_prefix === nothing && return merge(parent, child)
    node = _node_at(parent, vn_prefix)
    node === nothing && return child
    return setindex!!(VarNamedTuple(), merge(node, _node_at(child, vn_prefix)), vn_prefix)
end

_remove_all(values::VarNamedTuple, ::Tuple{}) = values
function _remove_all(values::VarNamedTuple, markers::Tuple)
    for marker in markers
        values = if marker === nothing
            VarNamedTuple()
        elseif marker isa VarNamedTuple
            foldl(_remove, keys(marker); init=values)
        else
            _remove(values, marker)
        end
    end
    return values
end

_check_disjoint(::VarNamedTuple, ::VarNamedTuple{()}) = nothing
_check_disjoint(::VarNamedTuple{()}, ::VarNamedTuple) = nothing
_check_disjoint(::VarNamedTuple{()}, ::VarNamedTuple{()}) = nothing
function _check_disjoint(parent::VarNamedTuple, child::VarNamedTuple)
    mapreduce(&, child; init=true) do (vn, _)
        overlaps(parent, vn) && _throw_replaced(vn)
        return true
    end
    return nothing
end
@noinline function _throw_replaced(vn)
    throw(
        ArgumentError(
            "a parent binding cannot replace the submodel's binding of `$vn`; remove the submodel's binding first",
        ),
    )
end

# A parent binding cannot replace a submodel's argument observation either.
_check_child_arguments(::NamedTuple, ::Model{F,A,D,()}, vn_prefix) where {F,A,D} = nothing
function _check_child_arguments(pb::NamedTuple, child::Model, vn_prefix)
    pb.observed isa VarNamedTuple{()} && pb.fixed isa VarNamedTuple{()} && return nothing
    # Only parent bindings below the child's prefix can name its argument observations.
    vn_prefix === nothing ||
        overlaps(pb.observed, vn_prefix) ||
        overlaps(pb.fixed, vn_prefix) ||
        return nothing
    # The child holds the parent's removals, which name its arguments with `vn_prefix`.
    prefixed = if vn_prefix === nothing
        child
    else
        contextualize(child, PrefixContext(vn_prefix, child.context))
    end
    arguments = _argument_observations(prefixed)
    _check_disjoint(pb.observed, arguments)
    _check_disjoint(pb.fixed, arguments)
    return nothing
end

# A parent's removal within a submodel argument becomes the submodel's argument marker, so it
# resolves against the argument as the submodel's own `decondition` would; other removals
# stay names.
_inherit_removals(::Tuple{}, model::Model, vn_prefix) = model
function _inherit_removals(parent::Tuple, model::Model, vn_prefix)
    prefixed = if vn_prefix === nothing
        model
    else
        contextualize(model, PrefixContext(vn_prefix, model.context))
    end
    observations = _argument_observations(prefixed)
    markers = _inherit_markers(parent, model.bindings.deconditioned, prefixed, observations)
    (; observed, fixed, unfixed) = model.bindings
    return _with_bindings(model, observed, fixed, markers, unfixed)
end
# Recursion over the tuple keeps the markers' types inferable. As in `_mark`, an address that
# removes no argument observation leaves the markers unchanged. A mask stays one address,
# which the argument marker resolves.
_inherit_markers(::Tuple{}, markers::Tuple, ::Model, observations) = markers
function _inherit_markers(parent::Tuple, markers::Tuple, model::Model, observations)
    m = first(parent)
    part = _argument_part(model, m)
    if part === nothing
        markers = (m, markers...)
    else
        vn = _resolved(model, part)
        if overlaps(observations, vn) && !any(k -> _covers(k, vn), markers)
            markers = _mark_argument(markers, model, vn)
        end
    end
    return _inherit_markers(Base.tail(parent), markers, model, observations)
end
# The part of the removal `m` within an argument of `model`, or `nothing`. A removal that
# passes the prefix at a range, as `a[1:2].y[2]` passes `a[1]`, keeps its part `a[1].y[2]`.
_argument_part(::Model, ::Union{Nothing,VarNamedTuple}) = nothing
function _argument_part(model::Model, m::VarName)
    own_prefix = last(extract_prefixes(model.context))
    vn = own_prefix === nothing ? m : _below(own_prefix, m)
    (vn === nothing || vn == own_prefix) && return nothing
    return _is_own_argument(model, vn) ? vn : nothing
end
function _below(p::VarName, vn::VarName)
    AbstractPPL.getsym(p) === AbstractPPL.getsym(vn) || return nothing
    rest = _optic_below(AbstractPPL.getoptic(p), AbstractPPL.getoptic(vn))
    return rest === nothing ? nothing : AbstractPPL.append_optic(p, rest)
end
_optic_below(::AbstractPPL.Iden, optic) = optic
function _optic_below(p::AbstractPPL.Property{S}, optic::AbstractPPL.Property{S}) where {S}
    return _optic_below(p.child, optic.child)
end
function _optic_below(p::AbstractPPL.Index, optic::AbstractPPL.Index)
    subsumes(AbstractPPL.ohead(optic), AbstractPPL.ohead(p)) || return nothing
    return _optic_below(p.child, optic.child)
end
_optic_below(p, optic) = nothing

# When automatic prefixing is used, the submodel itself doesn't carry the
# prefix, as the prefix is obtained from the LHS of `~` (whereas the submodel
# is on the RHS). The prefix can only be obtained in `tilde_assume!!`, and then
# passed into this function.
#
# `parent_context` here refers to the context of the model that contains the
# submodel.
function _evaluate!!(
    submodel::Submodel{M,AutoPrefix},
    vi::AbstractVarInfo,
    parent_context::AbstractContext,
    left_vn::VarName,
) where {M<:Model,AutoPrefix}
    # First, we construct the context to be used when evaluating the submodel. There
    # are several considerations here:
    # (1) We need to apply an appropriate PrefixContext when evaluating the submodel, but
    # _only_ if automatic prefixing is supposed to be applied.
    submodel_context_prefixed = if AutoPrefix
        PrefixContext(left_vn, submodel.model.context)
    else
        submodel.model.context
    end

    # (2) We need to respect the leaf-context of the parent model. This, unfortunately,
    # means disregarding the leaf-context of the submodel.
    submodel_context = setleafcontext(
        submodel_context_prefixed, leafcontext(parent_context)
    )

    # (3) The parent's context supplies its prefixes; `inherit_bindings`, its bindings.
    eval_context = setleafcontext(parent_context, submodel_context)

    # (4) Finally, we need to store that context inside the submodel.
    model = contextualize(submodel.model, eval_context)

    # Evaluate the wrapped model. These two lines are a verbatim copy of the body of
    # `_evaluate!!(model::Model, ::AbstractVarInfo)` (in `model.jl`), and the duplication is
    # deliberate: DO NOT replace them with `return _evaluate!!(model, vi)`. Each level of
    # submodel nesting grows the contextualised `Model`'s context type, and routing the
    # recursion through the shared `_evaluate!!(::Model, ...)` method trips Julia's recursion
    # limiter, which widens the `Model` argument to abstract and collapses the return type to
    # `Any`. Calling `model.f` directly avoids that. See
    # https://github.com/TuringLang/DynamicPPL.jl/pull/1427 and
    # https://github.com/TuringLang/Turing.jl/issues/2844 for the full explanation.
    args, kwargs = make_evaluate_args_and_kwargs(model, vi)
    return model.f(args...; kwargs...)
end

function tilde_observe!!(
    ::AbstractContext, ::DynamicPPL.Submodel, left, ::Nothing, template, ::AbstractVarInfo
)
    throw(ArgumentError("`x ~ to_submodel(...)` is not supported when `x` is a literal"))
end
