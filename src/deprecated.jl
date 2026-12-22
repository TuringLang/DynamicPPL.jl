@deprecate generated_quantities(model, params) returned(model, params)

typed_identity = Bijectors.VectorBijectors.TypedIdentity()

"""
    CondFixContext{CF<:ConditionOrFix,Values<:VarNamedTuple,Ctx<:AbstractContext}

Deprecated context that held conditioned (`CF = Condition`) or fixed (`CF = Fix`) values.
Bindings live on the [`Model`](@ref): use `condition` and `fix` instead. A `Model` whose
context holds a `CondFixContext` throws an `ArgumentError`.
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

childcontext(context::CondFixContext) = context.context
function setchildcontext(parent::CondFixContext{CF}, child::AbstractContext) where {CF}
    return CondFixContext{CF}(parent.values, child)
end

function _check_context(::CondFixContext)
    throw(
        ArgumentError(
            "a model's context cannot hold a `CondFixContext`; use `condition` or `fix` on the model instead",
        ),
    )
end

function conditioned(::AbstractContext)
    throw(
        ArgumentError(
            "conditioned values are no longer stored in contexts; use `conditioned(model)`"
        ),
    )
end
function fixed(::AbstractContext)
    throw(
        ArgumentError("fixed values are no longer stored in contexts; use `fixed(model)`")
    )
end
