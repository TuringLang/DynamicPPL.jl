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

"""
    inmissings(varname::VarName, model::Model)

Statically check whether the argument named by the root of `varname` was passed as
`missing`, or is an empty splat, which makes it latent even if the model body assigns to it.
"""
@generated function inmissings(
    ::VarName{s}, ::Model{_F,argnames,defaultnames,_L,Targs,Tdefaults}
) where {s,_F,argnames,defaultnames,_L,Targs,Tdefaults}
    types = Dict(
        zip(
            (argnames..., defaultnames...), (fieldtypes(Targs)..., fieldtypes(Tdefaults)...)
        ),
    )
    return haskey(types, s) && types[s] <: Union{Missing,Tuple{},@NamedTuple{}}
end

# An argument that holds no observation: `missing`, or an empty positional or keyword splat.
_isabsent(x) = x === missing || x === () || x === (;)
