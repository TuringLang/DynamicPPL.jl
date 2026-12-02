function _throw_unsupported_storage(::NoTemplate, vn)
    return _throw_binding_error(
        vn,
        "indexed binding lacks storage; pass an `@of`/`of` template as the last positional argument, or bind the whole value",
    )
end
function _throw_unsupported_storage(value, vn)
    remedy = if value isa AbstractArray
        "use collect or pass a plain Array before constructing the model (axes or metadata may be lost)"
    else
        "use supported Array/NamedTuple storage and matching index/field addresses"
    end
    return _throw_binding_error(vn, "unsupported binding storage $(typeof(value)); $remedy")
end
