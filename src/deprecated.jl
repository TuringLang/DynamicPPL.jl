@deprecate generated_quantities(model, params) returned(model, params)

typed_identity = Bijectors.VectorBijectors.TypedIdentity()

"""
    CondFixContext{CF<:Union{Condition,Fix},Values<:VarNamedTuple,Ctx<:AbstractContext}

Deprecated context that held conditioned (`CF = Condition`) or fixed (`CF = Fix`)
values. It remains only so that a `Model` whose context holds one throws an
`ArgumentError`; use `condition` and `fix` instead.
"""
struct CondFixContext{
    CF<:Union{Condition,Fix},Values<:VarNamedTuple,Ctx<:AbstractContext
} <: AbstractParentContext
    values::Values
    context::Ctx

    function CondFixContext{CF}(
        values::VarNamedTuple, context::AbstractContext=DefaultContext()
    ) where {CF}
        return new{CF,typeof(values),typeof(context)}(values, context)
    end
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
