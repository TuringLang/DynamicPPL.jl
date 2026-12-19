abstract type ConditionOrFix end
struct Condition <: ConditionOrFix end
struct Fix <: ConditionOrFix end

"""
    CondFixContext{CF<:ConditionOrFix,Values<:VarNamedTuple,Ctx<:AbstractContext}

Model context that contains values that are to be either conditioned on or fixed.

If `CF` is `Condition`, the values are to be conditioned on; if `CF` is `Fix`, the values
are to be fixed.

The values are stored as a `VarNamedTuple`.
"""
struct CondFixContext{CF<:ConditionOrFix,Values<:VarNamedTuple,Ctx<:AbstractContext} <:
       AbstractParentContext
    values::Values
    context::Ctx

    function CondFixContext{CF}(
        values::VarNamedTuple, context::AbstractContext=DefaultContext()
    ) where {CF<:ConditionOrFix}
        return new{CF,typeof(values),typeof(context)}(values, context)
    end
end
function CondFixContext{CF}(
    ::VarNamedTuple{()}, context::AbstractContext=DefaultContext()
) where {CF<:ConditionOrFix}
    # If there are no values, just return the child context.
    return context
end
function CondFixContext{CF}(
    values::VarNamedTuple, context::CondFixContext{CF}
) where {CF<:ConditionOrFix}
    # Note that `values` takes precedence over `context.values`, i.e., the outermost
    # `CondFixContext`'s values override those of the inner `CondFixContext`.
    merged_values = merge(context.values, values)
    return CondFixContext{CF}(merged_values, childcontext(context))
end
# For method ambiguity resolution
function CondFixContext{CF}(
    ::VarNamedTuple{()}, context::CondFixContext{CF}
) where {CF<:ConditionOrFix}
    return context
end

function Base.show(io::IO, context::CondFixContext{CF}) where {CF<:ConditionOrFix}
    return print(io, "CondFixContext{$CF}($(context.values), $(childcontext(context)))")
end
function Base.:(==)(
    c1::CondFixContext{CF}, c2::CondFixContext{CF}
) where {CF<:ConditionOrFix}
    return (c1.values == c2.values) & (childcontext(c1) == childcontext(c2))
end
function Base.isequal(
    c1::CondFixContext{CF}, c2::CondFixContext{CF}
) where {CF<:ConditionOrFix}
    return isequal(c1.values, c2.values) && isequal(childcontext(c1), childcontext(c2))
end

childcontext(context::CondFixContext) = context.context
function setchildcontext(parent::CondFixContext{CF}, child::AbstractContext) where {CF}
    return CondFixContext{CF}(parent.values, child)
end

"""
    all_cf_values(::Type{CF}, context::AbstractContext)

Return a VarNamedTuple containing all the conditioned or fixed values in `context` and its
descendants. The first argument `CF` specifies whether to get conditioned or fixed values.
"""
function all_cf_values(::Type{CF}, context::AbstractContext) where {CF<:ConditionOrFix}
    return VarNamedTuple()
end
function all_cf_values(
    ::Type{CF}, context::AbstractParentContext
) where {CF<:ConditionOrFix}
    return all_cf_values(CF, childcontext(context))
end
function all_cf_values(::Type{CF}, context::CondFixContext{CF}) where {CF<:ConditionOrFix}
    # Note that `context.values` takes precedence over values from descendants.
    return merge(all_cf_values(CF, childcontext(context)), context.values)
end
function all_cf_values(::Type{CF}, context::PrefixContext) where {CF<:ConditionOrFix}
    return _prefix_values(all_cf_values(CF, childcontext(context)), context.vn_prefix)
end

"""
    conditioned(context::AbstractContext)

Return `VarNamedTuple` of values that are conditioned on under `context`.

Note that this will recursively traverse the context stack and return a merged version of
the condition values.
"""
conditioned(ctx::AbstractContext) = all_cf_values(Condition, ctx)

"""
    fixed(context::AbstractContext)

Return a `VarNamedTuple` containing the values that are fixed under `context`.

Note that this will recursively traverse the context stack and return a merged version of
the fix values.
"""
fixed(ctx::AbstractContext) = all_cf_values(Fix, ctx)
