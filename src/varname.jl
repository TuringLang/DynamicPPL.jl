"""
    inargnames(varname::VarName, model::Model)

Statically check whether the variable of name `varname` is an argument of the `model`.

Possibly existing indices of `varname` are neglected.
"""
@generated function inargnames(
    ::VarName{s}, ::Model{_F,argnames,defaultnames}
) where {s,argnames,defaultnames,_F}
    return s in argnames || s in defaultnames
end

# An argument that holds no observation: `missing`, or an empty positional or keyword splat.
_isabsent(x) = x === missing || x === () || x === (;)
