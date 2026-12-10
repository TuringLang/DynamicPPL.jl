function Base.merge(a::VarNamedTuple, b::VarNamedTuple, cs::VarNamedTuple...)
    return merge(merge(a, b), cs...)
end
Base.merge(x1::VarNamedTuple, x2::VarNamedTuple) = _merge(x1, x2, Val(true))
Base.merge(x1::VarNamedTuple) = x1

# This needs to be a generated function for type stability.
@generated function _merge(
    vnt1::VarNamedTuple{names1}, vnt2::VarNamedTuple{names2}, ::Val{true}
) where {names1,names2}
    all_names = union(names1, names2)
    exs = Expr[]
    push!(exs, :(data = (;)))
    for name in all_names
        val_expr = if name in names1 && name in names2
            :(_merge(vnt1.data.$name, vnt2.data.$name, Val(true)))
        elseif name in names1
            :(vnt1.data.$name)
        else
            :(vnt2.data.$name)
        end
        push!(exs, :(data = merge(data, NamedTuple{($(QuoteNode(name)),)}(($val_expr,)))))
    end
    push!(exs, :(return VarNamedTuple(data)))
    return Expr(:block, exs...)
end

# A whole value and values set inside it never merge: whole-then-inside would drop the rest
# of the whole value, and rejecting both orders keeps the result independent of call order.
const _WholeValue = Union{AbstractArray,Tuple,NamedTuple}
const _PartialNode = Union{PartialArray,PartialTuple,VarNamedTuple}
_merge(::_WholeValue, ::_PartialNode, ::Val{true}) = _throw_mixed_depth_merge()
_merge(::_PartialNode, ::_WholeValue, ::Val{true}) = _throw_mixed_depth_merge()
function _throw_mixed_depth_merge()
    throw(
        ArgumentError(
            "Cannot merge a whole value with values set inside it, such as `x` with " *
            "`x[1]`, in either order. Set the whole value with the change applied, or " *
            "remove the existing value first (for a model, with `decondition` or `unfix`).",
        ),
    )
end

"""
    subset(vnt::VarNamedTuple, vns)

Create a new `VarNamedTuple` containing only the variables subsumed by ones in `vns`.
"""
function DynamicPPL.subset(parent_vnt::VarNamedTuple, vns)
    return mapfoldl(
        identity,
        function (acc_vnt, pair)
            name, value = pair
            return if any(vn -> subsumes(vn, name), vns)
                templated_setindex!!(
                    acc_vnt, value, name, parent_vnt.data[AbstractPPL.getsym(name)]
                )
            else
                acc_vnt
            end
        end,
        parent_vnt;
        init=VarNamedTuple(),
    )
end

"""
    apply!!(func, vnt::VarNamedTuple, name::VarName)

Apply `func` to the subdata at `name` in `vnt`, and set the result back at `name`.

Like `map_values!!`, but only for a single `VarName`.

```jldoctest
julia> using DynamicPPL: VarNamedTuple, setindex!!

julia> using DynamicPPL.VarNamedTuples: apply!!

julia> vnt = VarNamedTuple()
VarNamedTuple()

julia> vnt = setindex!!(vnt, [1, 2, 3], @varname(a))
VarNamedTuple
└─ a => [1, 2, 3]

julia> apply!!(x -> x .+ 1, vnt, @varname(a))
VarNamedTuple
└─ a => [2, 3, 4]
```
"""
function apply!!(func, vnt::VarNamedTuple, name::VarName)
    if !haskey(vnt, name)
        throw(KeyError(name))
    end
    subdata = _getindex_optic(vnt, name)
    new_subdata = func(subdata)
    # The MustOverwrite is a performance optimisation: Since we've already checked that
    # the key exists, we know that no new fields will be created.
    return _setindex_optic!!(
        vnt,
        new_subdata,
        AbstractPPL.varname_to_optic(name),
        NoTemplate(),
        MustOverwrite(name),
    )
end

"""
    _map_pairs_recursive!!(func, x, vn)

Call `func` on `vn => x`, except if `x` is a `VarNamedTuple`, `PartialArray` or
`PartialTuple`, in which case call `_map_pairs_recursive!!` recursively on all their
elements, updating `vn` with the right prefix.

This is the internal implementation of `map_pairs!!`, but because it has a method defined
for literally every type in existence, we hide it behind the interface of the more
discriminating `map_pairs!!`. It makes the implementation a bit simpler, compared to
checking element types within `map_pairs!!` itself.
"""
_map_pairs_recursive!!(pairfunc, x, vn) = pairfunc(vn => x)
_map_values_recursive!!(func, x) = func(x)

# TODO(mhauru) The below is type unstable for some complex VarNames. My example case
# for which type stability fails is @varname(e.f[3].g.h[2].i). I don't understand this
# well, but I think it's just because constant propagation gives up at some point, and fails
# to go through the lines that figure out `new_et`. I could be wrong. I tried fixing this by
# lifting the first three lines of the function into a generated function, but that seems
# to run into trouble when trying to call Core.Compiler.return_type recursively on the same
# function. An earlier implementation of this function that only operated on the values,
# not on pairs of key => value, was type stable (presumably because it was a bit easier on
# constant propagation).
function _map_pairs_recursive!!(func, pa::PartialArray, vn)
    return if eltype(pa) <: ArrayLikeBlock || ArrayLikeBlock <: eltype(pa)
        # There are (or might be) some ALBs
        _map_pairs_recursive_pa_alb!!(func, pa, vn)
    else
        # There are definitely no ALBs
        _map_pairs_recursive_pa_noalb!!(func, pa, vn)
    end
end
function _map_values_recursive!!(func, pa::PartialArray)
    return if eltype(pa) <: ArrayLikeBlock || ArrayLikeBlock <: eltype(pa)
        # There are (or might be) some ALBs
        _map_values_recursive_pa_alb!!(func, pa)
    else
        # There are definitely no ALBs
        _map_values_recursive_pa_noalb!!(func, pa)
    end
end

function _map_pairs_recursive_pa_alb!!(pairfunc, pa::PartialArray, vn)
    # Ask the compiler to infer the return type of applying func recursively to eltype(pa).
    et = eltype(pa)
    index_type = AbstractPPL.Index{NTuple{ndims(pa),Int},@NamedTuple{},AbstractPPL.Iden}
    new_vn_type = Core.Compiler.return_type(
        AbstractPPL.append_optic, Tuple{typeof(vn),index_type}
    )
    new_et = Core.Compiler.return_type(
        Tuple{typeof(_map_pairs_recursive!!),typeof(pairfunc),et,new_vn_type}
    )
    # Confusingly, sometimes the compiler just gives up and returns Union{}. We'll bail it
    # out. TODO(penelopeysm): I have noticed that sometimes return_type is not amazingly
    # good at inferring types, especially when there are ArrayLikeBlocks -- Not sure if
    # there is a better way to hack into the type system here.
    new_et = new_et == Union{} ? Any : new_et
    new_data = if new_et <: et
        # We can reuse the existing data array.
        pa.data
    else
        # We need to allocate a new data array.
        similar(pa.data, new_et)
    end
    # If there are any ArrayLikeBlocks, we will need to modify the mask during the
    # iteration, so make a copy. The alternative, which avoids mutating, is to store a Dict
    # of already-visited ArrayLikeBlocks along with the result of applying `func` to them,
    # but that is more expensive.
    mask = copy(pa.mask)
    for i in CartesianIndices(mask)
        if mask[i]
            val = pa.data[i]
            if val isa ArrayLikeBlock
                # Create the new value, set it at all the places where it needs to be set,
                # and mark those places as visited.
                new_vn = AbstractPPL.append_optic(vn, AbstractPPL.Index(val.ix, val.kw))
                new_val = _map_pairs_recursive!!(pairfunc, val, new_vn)
                new_data[val.ix..., val.kw...] .= new_val
                mask[val.ix..., val.kw...] .= false
            else
                new_vn = AbstractPPL.append_optic(vn, AbstractPPL.Index(Tuple(i), (;)))
                new_data[i] = _map_pairs_recursive!!(pairfunc, val, new_vn)
            end
        end
    end
    # The above type inference may be overly conservative, so we concretise the eltype.
    return _concretise_eltype!!(PartialArray(new_data, pa.mask))
end
function _map_values_recursive_pa_alb!!(func, pa::PartialArray)
    et = eltype(pa)
    new_et = Core.Compiler.return_type(
        Tuple{typeof(_map_values_recursive!!),typeof(func),et}
    )
    new_et = new_et == Union{} ? Any : new_et
    new_data = if new_et <: et
        pa.data
    else
        similar(pa.data, new_et)
    end
    mask = copy(pa.mask)
    for i in CartesianIndices(mask)
        if mask[i]
            val = pa.data[i]
            if val isa ArrayLikeBlock
                # Create the new value, set it at all the places where it needs to be set,
                # and mark those places as visited.
                new_val = _map_values_recursive!!(func, val)
                new_data[val.ix..., val.kw...] .= new_val
                mask[val.ix..., val.kw...] .= false
            else
                new_data[i] = _map_values_recursive!!(func, val)
            end
        end
    end
    return _concretise_eltype!!(PartialArray(new_data, pa.mask))
end

function _map_pairs_recursive_pa_noalb!!(pairfunc, pa::PartialArray, vn)
    # Don't have to faff with ALBs. Just map `func` over all elements that are set.
    mask = pa.mask
    ci = CartesianIndices(mask)
    ixs_subset = @view ci[mask]
    data_subset = @view pa.data[mask]
    index_type = AbstractPPL.Index{NTuple{ndims(pa),Int},@NamedTuple{},AbstractPPL.Iden}
    new_vn_type = Core.Compiler.return_type(
        AbstractPPL.append_optic, Tuple{typeof(vn),index_type}
    )
    et = eltype(pa)
    new_et = Core.Compiler.return_type(
        Tuple{typeof(_map_pairs_recursive!!),typeof(pairfunc),eltype(pa),new_vn_type}
    )
    function inner(data_i, ix_i)
        new_vn = AbstractPPL.append_optic(vn, AbstractPPL.Index(Tuple(ix_i), (;)))
        return _map_pairs_recursive!!(pairfunc, data_i, new_vn)
    end
    return if new_et <: et
        # Can write into existing data array.
        map!(inner, view(pa.data, mask), data_subset, ixs_subset)
        pa
    else
        # Need to allocate a new data array.
        new_pa_data = similar(pa.data, new_et)
        map!(inner, view(new_pa_data, mask), data_subset, ixs_subset)
        _concretise_eltype!!(PartialArray(new_pa_data, pa.mask))
    end
end
function _map_values_recursive_pa_noalb!!(func, pa::PartialArray)
    mask = pa.mask
    et = eltype(pa)
    new_et = Core.Compiler.return_type(
        Tuple{typeof(_map_values_recursive!!),typeof(func),eltype(pa)}
    )
    return if new_et <: et
        # Can write into existing data array.
        new_pa_data = view(pa.data, mask)
        # According to the docstring of `map!` on 1.11, "unexpected behaviour" may happen if
        # the input and output alias each other. But the docstring on 1.12 says that you can
        # do this, so...
        # https://docs.julialang.org/en/v1/base/collections/#Julia-1.12-9b4e28751024c91d
        map!(Base.Fix1(_map_values_recursive!!, func), new_pa_data, new_pa_data)
        pa
    else
        # Need to allocate a new data array.
        new_pa_data = similar(pa.data, new_et)
        map!(
            Base.Fix1(_map_values_recursive!!, func),
            view(new_pa_data, mask),
            view(pa.data, mask),
        )
        _concretise_eltype!!(PartialArray(new_pa_data, pa.mask))
    end
end

function _map_pairs_recursive!!(pairfunc, pt::PartialTuple, vn)
    return PartialTuple(
        ntuple(Val(length(pt.data))) do i
            new_vn = AbstractPPL.append_optic(vn, AbstractPPL.Index((i,), (;)))
            _map_slot(x -> _map_pairs_recursive!!(pairfunc, x, new_vn), pt.data[i])
        end,
    )
end
function _map_values_recursive!!(func, pt::PartialTuple)
    return _map_slots(Base.Fix1(_map_values_recursive!!, func), pt)
end

function _map_pairs_recursive!!(pairfunc, alb::ArrayLikeBlock, vn)
    new_block = _map_pairs_recursive!!(pairfunc, alb.block, vn)
    return ArrayLikeBlock(new_block, alb.ix, alb.kw, alb.index_size)
end
function _map_values_recursive!!(func, alb::ArrayLikeBlock)
    new_block = _map_values_recursive!!(func, alb.block)
    return ArrayLikeBlock(new_block, alb.ix, alb.kw, alb.index_size)
end

@generated function _map_pairs_recursive!!(
    pairfunc, vnt::VarNamedTuple{Names}, vn::T
) where {Names,T}
    exs = Expr[]
    for name in Names
        push!(
            exs,
            :(_map_pairs_recursive!!(
                pairfunc,
                vnt.data.$name,
                AbstractPPL.append_optic(vn, AbstractPPL.Property{$(QuoteNode(name))}()),
            )),
        )
    end
    return quote
        return VarNamedTuple(NamedTuple{Names}(($(exs...),)))
    end
end
@generated function _map_values_recursive!!(func, vnt::VarNamedTuple{Names}) where {Names}
    exs = Expr[]
    for name in Names
        push!(exs, :(_map_values_recursive!!(func, vnt.data.$name)))
    end
    return quote
        return VarNamedTuple(NamedTuple{Names}(($(exs...),)))
    end
end

"""
    map_pairs!!(func, vnt::VarNamedTuple)

Apply `func` to all key => value pairs of `vnt`, in place if possible.

`func` should accept a pair of `VarName` and value, and return the new value to be set.
"""
@generated function map_pairs!!(func, vnt::VarNamedTuple{Names}) where {Names}
    exs = Expr[]
    for name in Names
        push!(
            exs,
            :(_map_pairs_recursive!!(func, vnt.data.$name, VarName{$(QuoteNode(name))}())),
        )
    end
    return quote
        return VarNamedTuple(NamedTuple{Names}(($(exs...),)))
    end
end

"""
    map_values!!(func, vnt::VarNamedTuple)

Apply `func` to elements of `vnt`, in place if possible.
"""
@generated function map_values!!(func, vnt::VarNamedTuple{Names}) where {Names}
    # NOTE(penelopeysm): The definition of this function, and the functions it recurses
    # into, is almost entirely the same as for map_pairs!!, except that we don't generate
    # and pass around the VarName. This leads to a LOT of code duplication, unfortunately.
    # One could get rid of this by defining:
    #
    #   map_values!!(func, vnt) = map_pairs!!((pair) -> func(pair.second), vnt)
    #
    # Unfortunately, that does cause substantial performance regressions on functions such
    # as unflatten!! (differences of 10x have been seen on some models). So do make sure
    # you benchmark any changes to this function carefully.
    #
    # We could also use @eval to reduce the code duplication, but I personally don't think
    # it's worth the added complexity right now. I would be open to a PR that changed this,
    # though.
    exs = Expr[]
    for name in Names
        push!(exs, :(_map_values_recursive!!(func, vnt.data.$name)))
    end
    return quote
        return VarNamedTuple(NamedTuple{Names}(($(exs...),)))
    end
end

"""
    mapreduce(f, op, vnt::VarNamedTuple; init)

Apply `f` to all elements of `vnt`, and reduce the results using `op`, starting from `init`.

The order is the same as in `mapfoldl`, i.e. left-associative with `init` as the
left-most value.

`init` is a keyword argument to conform to the usual `mapreduce` interface in Base, but it
is not optional.

`f` op` should accept pairs of `varname => value`.
"""
@generated function Base.mapreduce(
    f, op, vnt::VarNamedTuple{Names}; init::InitType=nothing
) where {Names,InitType}
    # NOTE(penelopeysm): I tried doing a separate implementation for mapreduce and
    # mapreduce_pairs, just like for map and map_pairs, but it actually led to slowdowns.
    if InitType === Nothing
        return quote
            throw(
                ArgumentError(
                    "mapreduce without init is not implemented for VarNamedTuple."
                ),
            )
        end
    end

    exs = Expr[:(result = init)]
    for name in Names
        push!(
            exs,
            quote
                result = _mapreduce_recursive(
                    f, op, vnt.data.$name, VarName{$(QuoteNode(name))}(), result
                )
            end,
        )
    end
    push!(exs, :(return result))
    return Expr(:block, exs...)
end

# Our mapreduce is always left-associative.
Base.mapfoldl(f, op, vnt::VarNamedTuple; init=nothing) = mapreduce(f, op, vnt; init=init)

_mapreduce_recursive(f, op, x, vn, init) = op(init, f(vn => x))
function _mapreduce_recursive(f, op, alb::ArrayLikeBlock, vn, init)
    return _mapreduce_recursive(f, op, alb.block, vn, init)
end

# As above but with a prefix VarName `vn`.
@generated function _mapreduce_recursive(
    f, op, vnt::VarNamedTuple{Names}, vn, init
) where {Names}
    exs = Expr[:(result = init)]
    for name in Names
        push!(
            exs,
            quote
                result = _mapreduce_recursive(
                    f,
                    op,
                    vnt.data.$name,
                    AbstractPPL.prefix(VarName{$(QuoteNode(name))}(), vn),
                    result,
                )
            end,
        )
    end
    push!(exs, :(return result))
    return Expr(:block, exs...)
end

function _mapreduce_recursive(f, op, pa::PartialArray, vn, init)
    result = init
    # If there are any ArrayLikeBlocks, we will need to modify the mask during the
    # iteration, so make a copy. The alternative, which avoids mutating, is to store a Set
    # of already-visited ArrayLikeBlocks, but that is more expensive.
    mask = if eltype(pa) <: ArrayLikeBlock || ArrayLikeBlock <: eltype(pa)
        copy(pa.mask)
    else
        pa.mask
    end
    for i in CartesianIndices(mask)
        if mask[i]
            val = pa.data[i]
            is_alb = val isa ArrayLikeBlock
            if is_alb
                # Don't visit the same ArrayLikeBlock multiple times.
                mask[val.ix..., val.kw...] .= false
            end
            optic = if is_alb
                AbstractPPL.Index(val.ix, val.kw)
            else
                AbstractPPL.Index(Tuple(i), (;))
            end
            new_vn = AbstractPPL.append_optic(vn, optic)
            result = _mapreduce_recursive(f, op, pa.data[i], new_vn, result)
        end
    end
    return result
end

function _mapreduce_recursive(f, op, pt::PartialTuple, vn, init)
    result = init
    for (i, slot) in enumerate(pt.data)
        _isset(slot) || continue
        new_vn = AbstractPPL.append_optic(vn, AbstractPPL.Index((i,), (;)))
        result = _mapreduce_recursive(f, op, slot.value, new_vn, result)
    end
    return result
end

"""
    densify!!(vnt::VarNamedTuple)

Convert any `PartialArray`s in `vnt` where all elements are filled to just normal arrays.
"""
@generated function densify!!(vnt::VarNamedTuple{Names}) where {Names}
    exs = Expr[]
    for name in Names
        push!(exs, :(densify!!(vnt.data.$name)))
    end
    return :(VarNamedTuple(NamedTuple{Names}(($(exs...),))))
end
# The method on PartialArrays is inherently type unstable because it has to check
# `all(pa.mask)`, which cannot be inferred at compile time.
function densify!!(pa::PartialArray)
    # Don't densify GrowableArrays, since we can't be sure that that's what the user really
    # intended.
    if pa.data isa GrowableArray
        return pa
    end

    # We can't densify a PA whose elements are ALBs, VNTs or PartialTuples (densifying would
    # lose their indexing / ALB semantics). But we still recursively densify the elements
    # themselves, so that any nested PAs inside VNTs get densified.
    et = eltype(pa)
    has_albs = (et <: ArrayLikeBlock || ArrayLikeBlock <: et)
    has_vnts = (et <: Union{VarNamedTuple,PartialTuple} || VarNamedTuple <: et)
    if has_albs || has_vnts
        # `map` reads every entry, and reading an unset non-isbits entry throws.
        all(pa.mask) && return PartialArray(map(densify!!, pa.data), pa.mask)
        new_data = copy(pa.data)
        for i in findall(pa.mask)
            new_data = _setindex_partial_array_data!!(
                new_data, pa.mask, densify!!(pa.data[i]), i
            )
        end
        return PartialArray(new_data, pa.mask)
    end

    # If the mask is not all true, then it's not dense. The function past this point is no
    # longer type stable.
    if !all(pa.mask)
        return pa
    end

    # If we reach here, then we can make a serious attempt at densifying.
    has_nested_pas = (et <: PartialArray || PartialArray <: et)
    return if has_nested_pas
        # Attempt to recursively densify the elements.
        new_data = map(densify!!, pa.data)
        if !(any(x -> x isa PartialArray, new_data))
            # Inner PAs were densified successfully, so we can densify this PA too
            new_data
        else
            pa
        end
    else
        # No nested PAs, so we can just densify this PA directly.
        pa.data
    end
end
# Keep the tuple node, so its elements stay separate keys, and densify the elements.
densify!!(pt::PartialTuple) = _map_slots(densify!!, pt)
@inline densify!!(@nospecialize(x::Any)) = x

# TODO(mhauru) We could try to keep the return types of these more tight, rather than always
# return the same, abstract element type. Would that be better? It would be faster in some
# cases, but would be less consistent, and could result in a lot of allocations in the
# mapreduce, as the element type is gradually expanded.
Base.keys(vnt::VarNamedTuple) = mapreduce(first, push!, vnt; init=VarName[])
Base.values(vnt::VarNamedTuple) = mapreduce(pair -> pair.second, push!, vnt; init=Any[])

function Base.length(vnt::VarNamedTuple)
    len = 0
    for subdata in vnt.data
        len += _leaf_count(subdata)
    end
    return len
end

# A fully set partial node holding a copy of the whole value `x`.
_split(x::AbstractArray) = PartialArray(copy(x), fill!(similar(x, Bool), true))
_split(x::Tuple) = PartialTuple(map(TupleSlot, x))

_isempty_node(x) = false
_isempty_node(pa::PartialArray) = !any(pa.mask)
_isempty_node(pt::PartialTuple) = !any(_isset, pt.data)

"""
    delete!!(vnt::VarNamedTuple, vn::VarName)

Remove the value at `vn` and everything below it, pruning nodes left empty. An index or
field below a whole array, tuple or `NamedTuple` value removes that part of a copy. An
absent `vn` leaves the values unchanged; per-dimension indices skip positions beyond the
stored extent.
"""
function BangBang.delete!!(vnt::VarNamedTuple, vn::VarName)
    result = _delete_optic(vnt, AbstractPPL.varname_to_optic(vn))
    return result === nothing ? VarNamedTuple() : result
end

# Return the node without the address, or `nothing` if nothing remains.
_delete_optic(x, ::AbstractPPL.Iden) = nothing
function _delete_optic(x, optic::AbstractPPL.AbstractOptic)
    throw(ArgumentError("Cannot remove part of a value of type $(typeof(x))."))
end
function _delete_optic(vnt::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    haskey(vnt.data, S) || return vnt
    child = _delete_optic(vnt.data[S], optic.child)
    data = if child === nothing
        Base.structdiff(vnt.data, NamedTuple{(S,)})
    else
        merge(vnt.data, NamedTuple{(S,)}((child,)))
    end
    return isempty(data) ? nothing : VarNamedTuple(data)
end
_delete_optic(::VarNamedTuple, ::AbstractPPL.Index) = nothing
function _delete_optic(x::NamedTuple, optic::AbstractPPL.Property)
    return _delete_optic(VarNamedTuple(x), optic)
end
_delete_optic(x::AbstractArray, optic::AbstractPPL.Index) = _delete_optic(_split(x), optic)
_delete_optic(x::Tuple, optic::AbstractPPL.Index) = _delete_optic(_split(x), optic)
function _delete_optic(pa::PartialArray, optic::AbstractPPL.Index)
    _check_index_form(pa, optic.ix, nothing; colon=true)
    coptic = AbstractPPL.concretize_top_level(optic, pa.data)
    ix = _within_extent(pa.mask, coptic.ix)
    ix === nothing && return pa
    pa = copy(pa)
    if coptic.child isa AbstractPPL.Iden
        BangBang.delete!!(pa, ix...; coptic.kw...)
    else
        i = only(getindex(LinearIndices(pa.mask), ix...; coptic.kw...))
        if pa.mask[i]
            child = _delete_optic(pa.data[i], coptic.child)
            child === nothing ? (pa.mask[i] = false) : (pa.data[i] = child)
        end
    end
    return _isempty_node(pa) ? nothing : pa
end
function _delete_optic(pt::PartialTuple, optic::AbstractPPL.Index)
    i = only(_tuple_index(optic, pt.data).ix)
    slot = _slot(pt, i)
    _isset(slot) || return pt
    child = _delete_optic(slot.value, optic.child)
    new_slot = child === nothing ? typeof(slot)() : typeof(slot)(child)
    result = PartialTuple(Base.setindex(pt.data, new_slot, i))
    return _isempty_node(result) ? nothing : result
end

"""
    overlaps(vnt::VarNamedTuple, vn::VarName)

Return `true` if `vnt` holds a value at, above or below `vn`. A whole value covers every
address below it.
"""
overlaps(vnt::VarNamedTuple, vn::VarName) = _overlaps(vnt, AbstractPPL.varname_to_optic(vn))
_overlaps(x, ::AbstractPPL.Iden) = !_isempty_node(x)
_overlaps(x, ::AbstractPPL.AbstractOptic) = true
_overlaps(::VarNamedTuple, ::AbstractPPL.Index) = false
# Extensions resolve fields of arrays that have them, such as `ComponentArray`s.
_overlaps(::PartialArray, ::AbstractPPL.Property) = false
function _overlaps(vnt::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    return haskey(vnt.data, S) && _overlaps(vnt.data[S], optic.child)
end
function _overlaps(pa::PartialArray, optic::AbstractPPL.Index)
    _check_index_form(pa, optic.ix, nothing; colon=true)
    coptic = AbstractPPL.concretize_top_level(optic, pa.data)
    ix = _within_extent(pa.mask, coptic.ix)
    ix === nothing && return false
    # Views resolve selectors and component ranges, which `LinearIndices` does not.
    mask = view(pa.mask, ix...; coptic.kw...)
    data = view(pa.data, ix...; coptic.kw...)
    return any(i -> mask[i] && _overlaps(data[i], coptic.child), eachindex(mask, data))
end
# The positions of `ix` within `mask`, or `nothing` if none; indexing checks other forms. A
# range may extend past growable storage, whose extent is the largest index bound so far.
function _within_extent(mask::AbstractArray, ix::Tuple)
    checkbounds(Bool, mask, ix...) && return ix
    inds = Base.to_indices(mask, ix)
    all(i -> i isa Integer, inds) && return nothing
    length(inds) == ndims(mask) && !any(i -> i isa Base.LogicalIndex, inds) || return ix
    kept = map((i, ax) -> filter(in(ax), vcat(i)), inds, axes(mask))
    return any(isempty, kept) ? nothing : kept
end
function _overlaps(pt::PartialTuple, optic::AbstractPPL.Index)
    i = only(_tuple_index(optic, pt.data).ix)
    checkbounds(Bool, keys(pt.data), i) || return false
    return _isset(pt.data[i]) && _overlaps(pt.data[i].value, optic.child)
end

"""
    covers(vnt::VarNamedTuple, vn::VarName)

Return `true` if `vnt` holds a value at or above every address in `vn`.
"""
covers(vnt::VarNamedTuple, vn::VarName) = _covers(vnt, AbstractPPL.varname_to_optic(vn))
_covers(x, ::AbstractPPL.AbstractOptic) = true
# A record has no known extent and growable storage may lack positions, so neither is covered.
_covers(::VarNamedTuple, ::AbstractPPL.Iden) = false
function _covers(pa::PartialArray, optic::AbstractPPL.Iden)
    pa.data isa GrowableArray && return false
    return all(pa.mask) && all(x -> _covers(x, optic), pa.data)
end
function _covers(pt::PartialTuple, optic::AbstractPPL.Iden)
    return all(s -> _isset(s) && _covers(s.value, optic), pt.data)
end
_covers(::VarNamedTuple, ::AbstractPPL.Index) = false
# As for `_overlaps`, extensions resolve fields of arrays.
_covers(::PartialArray, ::AbstractPPL.Property) = false
function _covers(vnt::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    return haskey(vnt.data, S) && _covers(vnt.data[S], optic.child)
end
function _covers(pa::PartialArray, optic::AbstractPPL.Index)
    coptic = AbstractPPL.concretize_top_level(optic, pa.data)
    checkbounds(Bool, pa.mask, coptic.ix...) || return false
    mask = view(pa.mask, coptic.ix...; coptic.kw...)
    data = view(pa.data, coptic.ix...; coptic.kw...)
    return all(i -> mask[i] && _covers(data[i], coptic.child), eachindex(mask, data))
end
function _covers(pt::PartialTuple, optic::AbstractPPL.Index)
    i = only(_tuple_index(optic, pt.data).ix)
    checkbounds(Bool, keys(pt.data), i) || return false
    return _isset(pt.data[i]) && _covers(pt.data[i].value, optic.child)
end
