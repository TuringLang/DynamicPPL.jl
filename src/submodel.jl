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
    inherit_bindings(f, parent::Model, right, vn::VarName, template, vi)

Evaluate `right` with `f`, which calls `tilde_assume!!`, after inheriting the parent's
bindings.

For a submodel at `vn`, apply the parent's bindings and removals below its address in
its own names. Parent bindings cannot replace the child's bindings or argument observations.
Evaluate inside the inheritance barrier because the resulting submodel type can depend
on runtime bindings. `f` comes from the tilde-statement, so each level of nested submodels
calls `tilde_assume!!` from a different method: Julia 1.10 widens the types of a recursive
call made from the same method at every level.
"""
function inherit_bindings(f::F, parent::Model, right, vn::VarName, template, vi) where {F}
    inargnames(vn, parent) && _check_argument(parent, vn, template)
    return f(parent.context, right, vn, template, vi)
end
# Inlined: as a call it costs each child about 15 ns more.
@inline function inherit_bindings(
    f::F, parent::Model, submodel::Submodel{M,AutoPrefix}, vn::VarName, template, vi
) where {F,M<:Model,AutoPrefix}
    inargnames(vn, parent) && throw(
        ArgumentError(
            "`$(prefix(parent.context, vn))`: submodel LHS cannot be an argument"
        ),
    )
    child = submodel.model
    # The child's names, as the parent's tilde-statements would write them.
    own_prefix = last(extract_prefixes(child.context))
    address = if !AutoPrefix
        own_prefix
    elseif own_prefix === nothing
        vn
    else
        AbstractPPL.prefix(own_prefix, vn)
    end
    (; values, in_submodels) = parent.bindings
    values = (; conditioned=_without_markers(parent, values.conditioned), values.fixed)
    inside = map(v -> _values_below(v, address), values)
    removed = map(mask -> _removals_below(mask, address), in_submodels)
    return _inherit(
        f,
        parent,
        submodel,
        address,
        inside.conditioned,
        inside.fixed,
        removed.deconditioned,
        removed.unfixed,
        vn,
        template,
        vi,
    )
end
# A function barrier: whether the parent binds below `address` is known only at run time, and
# splitting here keeps the submodel's type to one per case. Separate arguments, not a tuple or
# `Vararg`, keep nested submodels inferred under Julia's recursion limit.
function _inherit(
    f::F,
    parent::Model,
    submodel::Submodel{M,AutoPrefix},
    address,
    conditioned_inside,
    fixed_inside,
    deconditioned,
    unfixed,
    vn,
    template,
    vi,
) where {F,M,AutoPrefix}
    child = submodel.model
    own = child.bindings
    # Errors name the child's variables as its output does.
    absolute(k) = prefix(parent.context, _prefixed(k, address))
    deconditioned = _shaped(child, deconditioned, absolute, Val(true))
    unfixed = _shaped(child, unfixed, absolute, Val(true))
    conditioned = _cut_markers(child, own.values.conditioned, deconditioned)
    conditioned_inside = _shaped(child, conditioned_inside, absolute)
    fixed_inside = _shaped(child, fixed_inside, absolute)
    conditioned = _remove(conditioned, deconditioned, absolute)
    fixed = _remove(own.values.fixed, unfixed, absolute)
    # TODO: with an unprefixed child sharing its argument, a parent cannot bind its entries.
    _check_disjoint(conditioned_inside, conditioned, absolute)
    _check_disjoint(conditioned_inside, fixed, absolute)
    _check_disjoint(fixed_inside, conditioned, absolute)
    _check_disjoint(fixed_inside, fixed, absolute)
    model = _with_bindings(
        child,
        merge(conditioned_inside, conditioned),
        merge(fixed_inside, fixed),
        _merge_in_submodels(deconditioned, own.in_submodels.deconditioned),
        _merge_in_submodels(unfixed, own.in_submodels.unfixed),
    )
    return f(parent.context, to_submodel(model, AutoPrefix), vn, template, vi)
end

# The parent cannot size a child's argument, so it binds or removes the argument's elements in
# growable storage; give that storage the argument's shape, as a template would. An entry
# outside the argument throws.
_shaped(::Model, removed::AllAddresses, absolute, removal) = removed
function _shaped(model::Model, values::VarNamedTuple, absolute, removal=Val(false))
    return _map_arguments(model, values) do values, vn, arg
        sym = AbstractPPL.getsym(vn)
        haskey(values.data, sym) || return values
        node = values.data[sym]
        _check_entries(node, arg, vn, absolute, removal)
        return setindex!!(values, _shaped(node, arg, vn, absolute, removal), vn)
    end
end
_shaped(node, arg, ::VarName, absolute, removal=Val(false)) = node
function _shaped(
    node::VarNamedTuples.PartialArray{<:Any,<:Any,<:VarNamedTuples.GrowableArray},
    arg::AbstractArray,
    vn::VarName,
    absolute,
    ::Val{removal}=Val(false),
) where {removal}
    for i in CartesianIndices(node.mask)
        ix = Tuple(i)
        node.mask[i] && !checkbounds(Bool, arg, ix...) || continue
        name = AbstractPPL.append_optic(vn, AbstractPPL.Index(ix, (;)))
        _throw_beyond(arg, name, vn, absolute; removal)
    end
    # A removal with one index per dimension already matches the argument's positions.
    removal && ndims(node) == ndims(arg) && return node
    T = eltype(node.data)
    data = T <: eltype(arg) ? similar(arg) : similar(arg, T)
    mask = fill!(similar(data, Bool), false)
    for i in CartesianIndices(node.mask)
        node.mask[i] || continue
        data[Tuple(i)...] = node.data[i]
        mask[Tuple(i)...] = true
    end
    return VarNamedTuples.PartialArray(data, mask)
end
function _shaped(
    node::VarNamedTuples.PartialArray{<:Any,<:Any,<:VarNamedTuples.GrowableArray},
    arg::Tuple,
    vn::VarName,
    absolute,
    ::Val{removal}=Val(false),
) where {removal}
    for i in CartesianIndices(node.mask)
        node.mask[i] || continue
        name = AbstractPPL.append_optic(vn, AbstractPPL.Index(Tuple(i), (;)))
        VarNamedTuples._tuple_index(AbstractPPL.getoptic(name), arg, absolute(name))
        checkbounds(Bool, keys(arg), i[1]) ||
            _throw_beyond(arg, name, vn, absolute; removal)
    end
    T = eltype(node.data)
    slots = ntuple(Val(length(arg))) do i
        set = checkbounds(Bool, node.mask, i) && node.mask[i]
        set ? VarNamedTuples.TupleSlot{T}(node.data[i]) : VarNamedTuples.TupleSlot{T}()
    end
    return VarNamedTuples.PartialTuple(slots)
end

# A parent's bindings and removals reach a child's argument only by whole entries too.
_check_entries(node, arg, vn::VarName, absolute, removal) = nothing
function _check_entries(
    node::VarNamedTuples.PartialArray, arg, vn::VarName, absolute, removal
)
    for i in CartesianIndices(node.mask)
        node.mask[i] && node.data[i] isa VarNamedTuples._PartialNode || continue
        entry = AbstractPPL.append_optic(vn, AbstractPPL.Index(Tuple(i), (;)))
        _throw_inside(entry, absolute)
    end
end
function _check_entries(
    node::VarNamedTuple, arg, vn::VarName, absolute, ::Val{removal}
) where {removal}
    for k in keys(node.data)
        _check_within(arg, AbstractPPL.Property{k}(), vn, absolute, removal, _isabsent(arg))
        node.data[k] isa VarNamedTuples._PartialNode || continue
        _isabsent(arg) || k in _fieldnames(arg) || continue
        entry = AbstractPPL.append_optic(vn, AbstractPPL.Property{k}())
        _throw_inside(entry, absolute)
    end
end

# Markers stand for the model's own arguments, which its submodels do not see.
function _without_markers(model::Model, values::VarNamedTuple)
    return _map_arguments(model, values) do values, vn, arg
        sym = AbstractPPL.getsym(vn)
        haskey(values.data, sym) || return values
        node = _unmarked(values.data[sym], arg)
        data = Base.structdiff(values.data, NamedTuple{(sym,)})
        return VarNamedTuple(
            node === nothing ? data : merge(data, NamedTuple{(sym,)}((node,)))
        )
    end
end
_unmarked(node, arg) = _cut(node, true, arg)
_unmarked(::VarNamedTuples.PartialArray{FromArgument}, arg) = nothing

# A function barrier: Julia 1.10 splits the small `Union` that `merge` returns only at a
# call, so building the `NamedTuple` inline leaves the submodel's type abstract.
function _with_bindings(child::Model, conditioned, fixed, deconditioned, unfixed)
    conditioned = _keep_argument_shapes(child, deconditioned, conditioned)
    fixed = _keep_argument_shapes(child, unfixed, fixed)
    values = (; conditioned, fixed)
    in_submodels = (; deconditioned, unfixed)
    return _rebuild(child; bindings=(; values, in_submodels))
end

_keep_argument_shapes(::Model, ::VarNamedTuple{()}, values::VarNamedTuple) = values
function _keep_argument_shapes(model::Model, removed, values::VarNamedTuple)
    return _map_arguments(model, values) do values, vn, arg
        arg isa Union{AbstractArray,Tuple} || return values
        sym = AbstractPPL.getsym(vn)
        node = get(values.data, sym, nothing)
        node isa Union{Nothing,VarNamedTuple} || return values
        cut = removed isa AllAddresses ? true : _node_at(removed, vn)
        cut === nothing && return values
        cut isa VarNamedTuple && !any(in(_fieldnames(arg)), keys(cut.data)) && return values
        if node isa VarNamedTuple && !isempty(node.data)
            shaped = VarNamedTuple()
            for (k, value) in pairs(node.data)
                field = getproperty(arg, k)
                value isa FromArgument &&
                    field isa AbstractArray &&
                    (value = _fill_markers(field))
                shaped = templated_setindex!!(shaped, value, _field_name(vn, k), arg)
            end
            return setindex!!(values, shaped.data[sym], vn)
        end
        node = if arg isa Tuple
            VarNamedTuples.PartialTuple(map(_ -> VarNamedTuples.TupleSlot{FromArgument}(), arg))
        else
            VarNamedTuples.PartialArray(
                similar(arg, FromArgument), fill!(similar(arg, Bool), false)
            )
        end
        return setindex!!(values, node, vn)
    end
end

_prefixed(vn::VarName, ::Nothing) = vn
_prefixed(vn::VarName, address::VarName) = AbstractPPL.prefix(vn, address)

_prefix_values(values::VarNamedTuple, ::Nothing) = values
_prefix_values(values::VarNamedTuple{()}, ::VarName) = values
function _prefix_values(values::VarNamedTuple, vn_prefix::VarName)
    return setindex!!(VarNamedTuple(), values, vn_prefix)
end
_unprefix_values(values::VarNamedTuple, ::Nothing) = values
function _unprefix_values(values::VarNamedTuple, vn_prefix::VarName)
    return something(_node_at(values, vn_prefix), VarNamedTuple())
end

# The parent's values below the submodel's address, under the child's names. A value bound
# at or above the address would have to hold the child's variables, not a value.
_values_below(values::VarNamedTuple, ::Nothing) = values
function _values_below(values::VarNamedTuple, address::VarName)
    node = _path_node(values, AbstractPPL.varname_to_optic(address))
    node === nothing && return VarNamedTuple()
    node isa VarNamedTuple && return node
    # Below an index a bound `NamedTuple` stays whole, alone or in an array bound above the
    # address; its fields are the submodel's names.
    value = haskey(values, address) ? values[address] : nothing
    value isa NamedTuple && return _as_fields(value)
    throw(
        ArgumentError(
            "`$address` is a submodel's address; bind the submodel's variables below it instead",
        ),
    )
end
# A removal at or above the submodel's address removes every name in the child.
_removals_below(mask, ::Nothing) = mask
_removals_below(all::AllAddresses, ::VarName) = all
function _removals_below(mask::VarNamedTuple, address::VarName)
    node = _path_node(mask, AbstractPPL.varname_to_optic(address))
    node === nothing && return VarNamedTuple()
    node isa VarNamedTuple && return node
    node isa VarNamedTuples._PartialNode && throw(
        ArgumentError(
            "`$address` is a submodel's address; remove the submodel's variables below it instead",
        ),
    )
    return AllAddresses()
end

_check_disjoint(::VarNamedTuple, ::VarNamedTuple{()}, absolute) = nothing
_check_disjoint(::VarNamedTuple{()}, ::VarNamedTuple, absolute) = nothing
_check_disjoint(::VarNamedTuple{()}, ::VarNamedTuple{()}, absolute) = nothing
# Walks the parent's side, which is small next to a child's argument observations.
function _check_disjoint(parent::VarNamedTuple, child::VarNamedTuple, absolute)
    mapreduce(&, parent; init=true) do (vn, _)
        overlaps(child, vn) && _throw_replaced(absolute(vn))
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
    model = _rebuild(submodel.model; context=eval_context)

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
