# ── Bindings ──────────────────────────────────────────────────────────────────

# Bindings are keyed by the names at the model's tilde-statements, before any prefix: a
# submodel keeps its own as built. No name is bound in both roles, and a bound value wins over
# a removal.
const NO_BINDINGS = (;
    # What `condition` and `fix` bound, and `FromArgument` markers for argument observations.
    values=(; conditioned=VarNamedTuple(), fixed=VarNamedTuple()),
    # `true` at each indexed address bound. `values` stores a range position by position,
    # yet rule 3 of the `conditioned` docstring treats it as one binding.
    spans=(; conditioned=VarNamedTuple(), fixed=VarNamedTuple()),
    # `true` at each address that `decondition` or `unfix` removed, or `AllAddresses()` once
    # every name was removed. Kept as removals, not deleted from `values`: argument data stays
    # in the argument, and a submodel's own bindings exist only once the body builds it.
    removals=(; deconditioned=VarNamedTuple(), unfixed=VarNamedTuple()),
)

# Removals of every name: a singleton, so `conditioned` and submodel evaluation stay inferred,
# and models that remove every name compare and hash alike.
struct AllAddresses end

# Marks an argument entry that a tilde-statement observes, as a value in `values.conditioned`;
# the tilde reads the argument's value there, as the body holds it.
struct FromArgument end
# A marker stands for each entry below it, as a stored value does in `values[vn]` and `haskey`.
Base.getindex(marker::FromArgument, ::Any...; kwargs...) = marker
Base.getproperty(marker::FromArgument, ::Symbol) = marker
VarNamedTuples._haskey_optic(::FromArgument, ::AbstractPPL.Index) = true
VarNamedTuples._haskey_optic(::FromArgument, ::AbstractPPL.Property) = true

struct Condition end
struct Fix end

# A role's field in `values` and `spans`, and its field in `removals`.
_role(::Type{Condition}) = (:conditioned, :deconditioned)
_role(::Type{Fix}) = (:fixed, :unfixed)
function _role_bindings(model::Model, ::Type{CF}) where {CF}
    (; values, spans, removals) = model.bindings
    bound, removed = _role(CF)
    return values[bound], spans[bound], removals[removed]
end
function _with_role(model::Model, ::Type{CF}, values, spans, removed) where {CF}
    bound, removal = _role(CF)
    old = model.bindings
    bindings = (;
        values=merge(old.values, NamedTuple{(bound,)}((values,))),
        spans=merge(old.spans, NamedTuple{(bound,)}((spans,))),
        removals=merge(old.removals, NamedTuple{(removal,)}((removed,))),
    )
    return _rebuild(model; bindings)
end

arguments(model::Model) = merge(model.args, model.defaults)
function _isargument(
    ::Model{F,argnames,defaultnames}, ::VarName{sym}
) where {F,argnames,defaultnames,sym}
    return sym in argnames || sym in defaultnames
end

# An argument that holds no observation: `missing`, or an empty positional or keyword splat.
_isabsent(x) = x === missing || x === () || x === (;)

# `vn` relative to the model's prefix, below which every binding and removal lies.
function _unprefixed(model::Model, vn::VarName)
    own_prefix = last(extract_prefixes(model.context))
    own_prefix === nothing && return vn
    vn != own_prefix && subsumes(own_prefix, vn) ||
        throw(ArgumentError("`$vn`: address is not below model prefix $own_prefix"))
    return AbstractPPL.unprefix(vn, own_prefix)
end

# The value at `vn`, indexing into a value stored above it; `_path_node` stops at that value.
function _node_at(values::VarNamedTuple, vn::VarName)
    return overlaps(values, vn) ? VarNamedTuples._getindex_optic(values, vn) : nothing
end
# The node at `optic`, decided by type along record fields and positions; an empty node is
# still returned. A leaf, any node but a partial one, is the node of every address below it.
_path_node(x, ::AbstractPPL.AbstractOptic) = x
_path_node(::VarNamedTuples._PartialNode, ::AbstractPPL.AbstractOptic) = nothing
_path_node(x::VarNamedTuples._PartialNode, ::AbstractPPL.Iden) = x
function _path_node(vnt::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    return haskey(vnt.data, S) ? _path_node(vnt.data[S], optic.child) : nothing
end
function _path_node(
    node::Union{VarNamedTuples.PartialArray,VarNamedTuples.PartialTuple},
    optic::AbstractPPL.Index,
)
    head = AbstractPPL.Index(optic.ix, optic.kw, AbstractPPL.Iden())
    VarNamedTuples._overlaps(node, head) || return nothing
    return _path_node(VarNamedTuples._getindex_optic(node, head, nothing), optic.child)
end
# The node of the argument at the root of `vn`, kept when every observation in it is removed,
# so that it keeps the passed positions.
function _argument_node(values::VarNamedTuple, vn::VarName)
    return get(values.data, AbstractPPL.getsym(vn), nothing)
end

function _bind(::Type{CF}, model::Model, values...) where {CF}
    new = _make_condfix_values(model, values...; role=CF)
    new.values isa VarNamedTuple{()} && return model
    _check_binding(CF, model, new.values)
    own_prefix = last(extract_prefixes(model.context))
    bound = _unprefix_values(new.values, own_prefix)
    spans = _unprefix_values(new.spans, own_prefix)
    map(arg -> _check_argument_size(model, bound, arg), Val.(args_on_lhs(model)))
    old, old_spans, removed = _role_bindings(model, CF)
    old = _drop_markers(model, _cut_markers(model, old, bound), bound)
    _check_overlap(old_spans, bound, spans, k -> prefix(model.context, k))
    values = _merge_bindings(model, old, bound)
    return _with_role(model, CF, values, merge(old_spans, spans), removed)
end
# Like `merge`, but an argument array bound in both, at its size, keeps a `Union` eltype:
# `merge` widens markers and values beside them to `Any`, and evaluation stops inferring.
function _merge_bindings(model::Model, old::VarNamedTuple, new::VarNamedTuple)
    return _merge_bindings(model, old, new, Val(args_on_lhs(model)))
end
function _merge_bindings(::Model, old::VarNamedTuple, new::VarNamedTuple, ::Val{()})
    return merge(old, new)
end
function _merge_bindings(
    model::Model, old::VarNamedTuple, new::VarNamedTuple, ::Val{syms}
) where {syms}
    sym, rest = first(syms), Val(Base.tail(syms))
    a, b = get(old.data, sym, nothing), get(new.data, sym, nothing)
    arguments(model)[sym] isa AbstractArray &&
        a isa VarNamedTuples.PartialArray &&
        b isa VarNamedTuples.PartialArray || return _merge_bindings(model, old, new, rest)
    data = similar(b.data, Union{eltype(a.data),eltype(b.data)})
    mask = copy(b.mask)
    for i in eachindex(mask)
        if mask[i]
            data[i] = b.data[i]
        elseif a.mask[i]
            data[i], mask[i] = a.data[i], true
        end
    end
    node = NamedTuple{(sym,)}((VarNamedTuples.PartialArray(data, mask),))
    old = VarNamedTuple(merge(old.data, node))
    new = VarNamedTuple(Base.structdiff(new.data, NamedTuple{(sym,)}))
    return _merge_bindings(model, old, new, rest)
end

# A binding at an address bound before replaces it; one inside, around or across an earlier
# one throws. `merge` rejects a whole value with values set inside it, but it cannot see an
# indexed address that `values` stores position by position, so `spans` records them.
function _check_overlap(old_spans, new, new_spans, absolute)
    # Also keeps `condition` in a model body free of allocations: `keys` allocates.
    old_spans isa VarNamedTuple{()} && return nothing
    for k in keys(new_spans)
        !_rebinds(old_spans, k) && overlaps(old_spans, k) && _throw_overlap(absolute(k))
    end
    for k in keys(new)
        !overlaps(new_spans, k) && overlaps(old_spans, k) && _throw_overlap(absolute(k))
    end
    return nothing
end
# Whether `k` is the address of one earlier binding, as one element or as one range: `spans`
# reads back an array where `k` is a range over elements bound one by one, and a partial node
# where `k` is the whole argument and was bound by index.
function _rebinds(spans, k)
    return haskey(spans, k) &&
           !(_node_at(spans, k) isa Union{AbstractArray,VarNamedTuples._PartialNode})
end
@noinline function _throw_overlap(vn)
    throw(
        ArgumentError(
            "`$vn` lies inside, around or across an address already bound; bind each address once, or remove the earlier binding first",
        ),
    )
end

function _check_binding(::Type{CF}, model::Model, new::VarNamedTuple) where {CF}
    other = CF === Fix ? model.bindings.values.conditioned : model.bindings.values.fixed
    mapreduce(&, new; init=true) do (vn, value)
        name = _unprefixed(model, vn)
        _check_value(CF, vn, value)
        overlaps(other, name) && _throw_binding(
            vn,
            if _path_node(other, AbstractPPL.varname_to_optic(name)) isa
                Union{FromArgument,VarNamedTuples.PartialArray{FromArgument}}
                " is an argument observation; `decondition` it before fixing it"
            else
                " is already bound in the other role; remove that binding first"
            end,
        )
        _is_covariate(model, AbstractPPL.getsym(name)) && _throw_covariate(vn)
        return true
    end
    return nothing
end
@noinline _throw_binding(vn, msg...) = throw(ArgumentError(string("`", vn, "`", msg...)))
# An argument whose name never appears on the left of `~`.
function _is_covariate(model::Model, sym::Symbol)
    return haskey(arguments(model), sym) && !(sym in args_on_lhs(model))
end
@noinline _throw_covariate(vn) =
    _throw_binding(vn, " is a covariate; covariates cannot be bound")

# Only user values reach here: argument observations are markers, never `missing`.
function _check_value(::Type{CF}, vn, value) where {CF}
    value isa Union{TransformedValue,AbstractVarInfo} && _throw_wrapped(value)
    _anymissing(value, Nothing) || return nothing
    verb = CF === Fix ? :unfix : :decondition
    return _throw_binding(
        vn, ": a binding cannot hold `missing` or `nothing`; use `$verb` to make it latent"
    )
end

# Evaluation writes a partial binding of an argument array into a copy of the argument, so
# the binding must have the argument's shape.
function _check_argument_size(model::Model, values::VarNamedTuple, ::Val{sym}) where {sym}
    arg = arguments(model)[sym]
    node = _node_at(values, VarName{sym}())
    arg isa AbstractArray && node isa VarNamedTuples.PartialArray || return nothing
    size(node.data) == size(arg) || _throw_argument_size(sym, arg)
    return nothing
end
@noinline function _throw_argument_size(name, arg)
    throw(
        ArgumentError(
            "a partial binding of argument `$name` must have its size $(size(arg))"
        ),
    )
end

function _unbind(::Type{CF}, model::Model) where {CF}
    return _with_role(model, CF, VarNamedTuple(), VarNamedTuple(), AllAddresses())
end
# Removed names enter as bindings do, so they resolve against the same storage.
function _unbind(::Type{CF}, model::Model, names...) where {CF}
    given = _make_condfix_values(model, map(_removal, names)...; role=nothing).values
    removed = _unblock(_unprefix_values(given, last(extract_prefixes(model.context))))
    map(arg -> _check_argument_size(model, removed, arg), Val.(args_on_lhs(model)))
    values, spans, removals = _role_bindings(model, CF)
    absolute = k -> prefix(model.context, k)
    spans = _remove(spans, removed, absolute)
    values = _remove(_cut_markers(model, values, removed), removed, absolute)
    return _with_role(model, CF, values, spans, _merge_removals(removals, removed))
end
_removal(name::Union{Symbol,VarName}) = name => true
_removal(template::Type{<:AbstractPPL.OfType}) = template

# Store each position of a block on its own: a later removal of part of the block, or a
# submodel whose prefix lies inside it, must find its positions.
_unblock(x) = x
_unblock(vnt::VarNamedTuple) = VarNamedTuple(map(_unblock, vnt.data))
_unblock(pa::VarNamedTuples.PartialArray{<:Number}) = pa
function _unblock(pa::VarNamedTuples.PartialArray)
    set = map(view(pa.data, pa.mask)) do x
        _unblock(x isa VarNamedTuples.ArrayLikeBlock ? copy(x.block) : x)
    end
    data = similar(pa.data, eltype(set))
    data[pa.mask] = set
    return VarNamedTuples.PartialArray(data, copy(pa.mask))
end
_unblock(pt::VarNamedTuples.PartialTuple) = VarNamedTuples._map_slots(_unblock, pt)

# Add the removed addresses `new` to `old`: one around earlier ones replaces them, and one that
# an earlier one covers adds nothing. Types follow the input types: evaluation runs this.
_merge_removals(::AllAddresses, ::Union{VarNamedTuple,AllAddresses}) = AllAddresses()
_merge_removals(::VarNamedTuple, ::AllAddresses) = AllAddresses()
function _merge_removals(old::VarNamedTuple, new::VarNamedTuple)
    # A removal is `true`, in its template's eltype, and covers every address below it.
    return VarNamedTuples._merge(
        old, new, (o, n) -> o isa Real || n isa Real || merge(o, n)
    )
end

# Remove the values that `removed` covers. A value it reaches in part throws rather than
# split: blocks, records or values of unknown extent can hold more or less than it removes.
# `absolute` gives the error the name that output uses.
_remove(::VarNamedTuple, ::AllAddresses, absolute) = VarNamedTuple()
function _remove(values::VarNamedTuple, removed::VarNamedTuple, absolute)
    _apart(values, removed) && return values
    kept = _without(values, k -> VarNamedTuples.covers(removed, k))
    for k in keys(kept)
        overlaps(removed, k) && _throw_part_of_binding(absolute(k))
    end
    return kept
end
# Whether `cut` reaches nothing in `node` that the walk over every entry below must remove,
# such as an argument's markers, which `_cut_markers` removes where `cut` reaches them in part.
_apart(node, cut) = false
_apart(::FromArgument, ::VarNamedTuples._PartialNode) = true
_apart(::VarNamedTuples.PartialArray{FromArgument}, ::VarNamedTuples.PartialArray) = true
function _apart(node::VarNamedTuple, cut::VarNamedTuple)
    return all(
        k -> !haskey(node.data, k) || _apart(node.data[k], cut.data[k]), keys(cut.data)
    )
end
function _apart(node::VarNamedTuples.PartialArray, cut::VarNamedTuples.PartialArray)
    ndims(node) == ndims(cut) || return false
    return all(CartesianIndices(node.mask)) do i
        c = node.mask[i] ? _cut_at(cut, i) : nothing
        c === nothing || _apart(node.data[i], c)
    end
end
# `values` itself when nothing is dropped: models compare their bindings by identity. `keys`
# allocates a vector of abstract names, so it is built only when something is dropped.
function _without(values::VarNamedTuple, drop)
    dropped = mapfoldl(identity, (found, (k, _)) -> found || drop(k), values; init=false)
    return dropped ? subset(values, filter(!drop, keys(values))) : values
end
@noinline function _throw_part_of_binding(vn)
    throw(
        ArgumentError(
            "a removal reaches the value bound at `$vn` without naming that address or " *
            "one above it; remove that value by its address, or bind its parts " *
            "separately to remove them one by one",
        ),
    )
end

# ── Binding inputs ────────────────────────────────────────────────────────────

# Each method returns `acc` with the values of its input added. `role` is `Condition` or `Fix`
# for bindings, and `nothing` for the `true` placeholders of removed names, which take storage
# as values do but are not checked as them.
function _add_values(model, acc, values, template, role)
    return _add_values(model, acc, VarNamedTuple(values), template, role)
end
function _add_values(model, acc, ::Type{<:AbstractPPL.OfType}, template, role)
    throw(
        ArgumentError(
            "pass at most one `@of`/`of` template, as the last positional argument"
        ),
    )
end
function _add_values(
    model, acc, values::Union{TransformedValue,AbstractVarInfo}, template, role
)
    return _throw_wrapped(values)
end
@noinline function _throw_wrapped(x)
    throw(
        ArgumentError(
            "bindings are `NamedTuple`s, `VarNamedTuple`s, `AbstractDict`s or `Symbol`/`VarName` pairs of plain values, not a `$(nameof(typeof(x)))`",
        ),
    )
end
function _add_values(model, acc, values::Union{Tuple,AbstractDict}, template, role)
    return foldl((acc, v) -> _add_values(model, acc, v, template, role), values; init=acc)
end
function _add_values(model, acc, values::VarNamedTuple, template, role)
    values = _bind_fields(model, values, nothing)
    foreach(keys(values)) do vn
        overlaps(acc.values, vn) && _throw_repeated(vn)
        _check_within(model, vn; removal=role === nothing)
    end
    # Later pairs write into the result, which must not share the caller's storage.
    return (; values=merge(acc.values, copy(values)), acc.spans)
end
function _add_values(model, acc, (sym, value)::Pair{Symbol}, template, role)
    return _add_values(model, acc, VarName{sym}() => value, template, role)
end
# A `NamedTuple` input binds its leaves, as `(s=(a=0.3,),)` binds `s.a`; at a top-level
# key that is an argument, it binds the argument's value.
_bind_fields(::Model, value, vn) = value
function _bind_fields(model::Model, value::Union{NamedTuple,VarNamedTuple}, vn)
    own_prefix = last(extract_prefixes(model.context))
    if vn !== nothing &&
        (own_prefix === nothing || vn != own_prefix && subsumes(own_prefix, vn))
        name = own_prefix === nothing ? vn : AbstractPPL.unprefix(vn, own_prefix)
        return _isargument(model, name) ? value : _as_fields(value)
    end
    data = value isa VarNamedTuple ? value.data : value
    names = keys(data)
    fields = ntuple(Val(length(names))) do i
        _bind_fields(model, data[i], _prefixed(VarName{names[i]}(), vn))
    end
    return VarNamedTuple(NamedTuple{names}(fields))
end
_as_fields(value) = value
function _as_fields_expr(ex, T::Type)
    T <: VarNamedTuple && return _as_fields_expr(:($ex.data), fieldtype(T, :data))
    T <: NamedTuple || return ex
    fields = map((k, F) -> _as_fields_expr(:($ex.$k), F), fieldnames(T), fieldtypes(T))
    return :(VarNamedTuple(NamedTuple{$(fieldnames(T))}(($(fields...),))))
end
# Generated: Julia 1.10 and 1.12 do not inline a recursive method, so each level allocates.
@generated _as_fields(value::Union{NamedTuple,VarNamedTuple}) =
    _as_fields_expr(:value, value)
# Turns a namespace stored field by field back into the record the tilde needs.
_from_fields(value) = value
_from_fields(value::VarNamedTuple) = map(_from_fields, NamedTuple(value))
_from_fields(value::AbstractArray{<:Number}) = value
_from_fields(value::AbstractArray) = map(_from_fields, value)
# Vector masks as the positions they select, which storage built without a template can look
# up. Storage without a template rejects the `CartesianIndex` positions of an N-d mask.
function _by_position(vn::VarName{sym}) where {sym}
    return VarName{sym}(_by_position(AbstractPPL.getoptic(vn)))
end
_by_position(optic::AbstractPPL.AbstractOptic) = optic
function _by_position(optic::AbstractPPL.Index)
    ix = map(i -> i isa AbstractVector{Bool} ? findall(i) : i, optic.ix)
    return AbstractPPL.Index(ix, optic.kw, _by_position(optic.child))
end
function _by_position(optic::AbstractPPL.Property{S}) where {S}
    return AbstractPPL.Property{S}(_by_position(optic.child))
end
function _add_values(model, acc, (vn, value)::Pair{<:VarName}, template, role)
    removal = role === nothing
    _check_within(model, vn; removal)
    removal || _check_value(role, vn, value)
    vn = _by_position(vn)
    vn_optic = AbstractPPL.getoptic(vn)
    # An integer or `CartesianIndex` array of any dimension can name a position twice; a
    # Boolean mask cannot.
    repeats = _has_index(
        i -> i isa AbstractArray && !(i isa AbstractArray{Bool}) && !allunique(i), vn_optic
    )
    (repeats || overlaps(acc.values, vn)) && _throw_repeated(vn)
    name = _unprefixed(model, vn)
    arg = get(arguments(model), AbstractPPL.getsym(name), nothing)
    optic = AbstractPPL.getoptic(name)
    if optic isa AbstractPPL.Index && arg isa Union{AbstractArray,Tuple} && !_isabsent(arg)
        positions = arg isa Tuple ? keys(arg) : arg
        head = AbstractPPL.concretize_top_level(optic, positions)
        selected = view(positions, head.ix...; head.kw...)
        if ndims(selected) > 0
            removal || value isa AbstractArray || _throw_range_shape(vn, size(selected))
            # Tuple expansion and conversion below need the check that storage makes.
            removal || Base.setindex_shape_check(value, size(selected)...)
            # A tuple has no positions to block, so it binds and removes its elements.
            if arg isa Tuple
                return foldl(
                    zip(selected, removal ? Iterators.repeated(value) : value); init=acc
                ) do acc, (i, v)
                    e = VarName{AbstractPPL.getsym(name)}(AbstractPPL.Index((i,), (;)))
                    _add_values(model, acc, prefix(model.context, e) => v, template, role)
                end
            end
        end
        if role === Condition && arg isa AbstractArray
            T = _nonmissing_type(arg)
            removed = model.bindings.removals.deconditioned
            replaced = _replaces_data(removed, arg, name, head)
            value = if ndims(selected) > 0
                replaced isa Bool || (replaced = reshape(replaced, axes(value)))
                _entry_value.(T, replaced, value)
            else
                _entry_value(T, only(replaced), value)
            end
        end
    end
    # An argument array holds its fields by position, as its markers do, so that `x.a` and
    # `x[1]` of a `ComponentVector` reach the same entries.
    _has_index(vn_optic) ||
        arg isa AbstractArray ||
        return (; values=setindex!!(acc.values, value, vn), acc.spans)
    path = AbstractPPL.Property{AbstractPPL.getsym(name)}(optic)
    (
        _indexes_record(model.bindings.values.conditioned, path) ||
        _indexes_record(model.bindings.values.fixed, path)
    ) &&
        _throw_binding(vn, " indexes a value bound field by field; name its fields instead")
    root_template = _binding_template(model, vn, template, arg)
    root_template isa NoTemplate &&
        (AbstractPPL.is_dynamic(vn_optic) || _has_index(i -> i isa Colon, vn_optic)) &&
        _throw_dynamic_index(vn)
    _check_binding_indices(root_template, vn_optic, vn)
    values = templated_setindex!!(acc.values, value, vn, root_template)
    # The range-shape check above skips an argument passed absent, so a non-array value at a
    # range is stored as a block; `_check_entries` rejects it, as it does a parent's binding.
    if _isabsent(arg) &&
        optic isa AbstractPPL.Index &&
        !(removal || value isa AbstractArray)
        at = prefix(model.context, VarName{AbstractPPL.getsym(name)}())
        _check_entries(_node_at(values, at), arg, at, identity, Val(false))
    end
    spans = removal ? acc.spans : templated_setindex!!(acc.spans, true, vn, root_template)
    return (; values, spans)
end
# A value replacing observed data converts exactly to the data's type, so 0.1 into `Float32`
# throws `InexactError`; elsewhere it widens the argument copy, as a draw does.
function _entry_value(T, replaced::Bool, value)
    replaced || return value
    converted = convert(T, value)
    # `==` admits -0.0 into `Int`; `isequal` admits `NaN`.
    exact = converted == value || isequal(converted, value)
    return exact ? converted : throw(InexactError(:convert, T, value))
end
# Whether each position of `head` holds passed data that `decondition` never removed. The
# removal record outlives later bindings, so a rebinding converts as the first binding did.
function _replaces_data(removed, arg, name, head)
    # Decided from types where possible, so that the converted value's type is static.
    removed isa VarNamedTuple{()} && _missing_in_type(typeof(arg)) === false && return true
    return map(view(CartesianIndices(arg), head.ix...; head.kw...)) do i
        e = VarName{AbstractPPL.getsym(name)}(AbstractPPL.Index(Tuple(i), (;)))
        !_allmissing(arg[i]) && !(removed isa AllAddresses || overlaps(removed, e))
    end
end
# A record bound field by field has no positions, so an index into it, such as `x[1]` of a
# `ComponentVector` bound as `x.a` and `x.b`, would otherwise match nothing.
_indexes_record(node, optic) = false
_indexes_record(::VarNamedTuple, ::AbstractPPL.Index) = true
function _indexes_record(node::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    return haskey(node.data, S) && _indexes_record(node.data[S], optic.child)
end
@noinline function _throw_repeated(vn)
    throw(
        ArgumentError(
            "`$vn` repeats or overlaps an address in the same call; give each position once"
        ),
    )
end

_check_binding_indices(template, ::AbstractPPL.Iden, vn) = nothing
function _check_binding_indices(template, optic::AbstractPPL.Property{S}, vn) where {S}
    optic.child isa AbstractPPL.Iden && return nothing
    child = VarNamedTuples.SharedGetProperty{S}()(template)
    return _check_binding_indices(child, optic.child, vn)
end
function _check_binding_indices(template, optic::AbstractPPL.Index, vn)
    if template isa NoTemplate
        sizes = VarNamedTuples.get_maximum_size_from_indices(optic.ix...; optic.kw...)
        positions = CartesianIndices(map(Base.OneTo, sizes))
        checkbounds(Bool, positions, optic.ix...) || throw(
            ArgumentError(
                "`$vn` lies outside one-based storage; pass an `@of`/`of` template for other axes",
            ),
        )
    end
    optic.child isa AbstractPPL.Iden && return nothing
    head = AbstractPPL.concretize_top_level(AbstractPPL.ohead(optic), template)
    child = VarNamedTuples.index_template(template, head)
    return _check_binding_indices(child, optic.child, vn)
end
@noinline function _throw_range_shape(vn, sz)
    return _throw_binding(vn, " selects $sz positions; bind an array of that size")
end

@noinline function _throw_dynamic_index(vn::VarName)
    # Show `end` as written, not as `DynamicIndex(end)`; the group matches nested parentheses.
    shown = replace(string(vn), r"DynamicIndex\(((?:[^()]|\((?1)\))*)\)" => s"\1")
    throw(
        ArgumentError(
            "`$shown`: `begin`, `end` and `:` need the shape of the value they index; pass a template with `@of`, or name the positions instead",
        ),
    )
end

# Storage for the root of `vn`: the template passed with the bindings, else `arg`.
function _binding_template(model::Model, vn::VarName, template::NamedTuple, arg)
    # A template unlike the body's `x` can leave a binding unused without error, since
    # tilde-statements see entries such as `x[i]`, never `x` itself.
    haskey(template, AbstractPPL.getsym(vn)) && return template[AbstractPPL.getsym(vn)]
    arg isa Union{AbstractArray,Tuple,NamedTuple} && !_isabsent(arg) || return NoTemplate()
    own_prefix = last(extract_prefixes(model.context))
    own_prefix === nothing && return arg
    # The template skips the prefix, as `PrefixContext` does for a tilde-statement.
    return SkipTemplate{optic_skip_length(AbstractPPL.getoptic(own_prefix)) + 1}(arg)
end

# True even for `x[]`, which has no indices for `_has_index(Returns(true), optic)` to test.
_has_index(::AbstractPPL.Iden) = false
_has_index(::AbstractPPL.Index) = true
_has_index(optic::AbstractPPL.Property) = _has_index(optic.child)
# Whether an index in `optic` satisfies `f`.
_has_index(f, ::AbstractPPL.Iden) = false
_has_index(f, optic::AbstractPPL.Index) = any(f, optic.ix) || _has_index(f, optic.child)
_has_index(f, optic::AbstractPPL.Property) = _has_index(f, optic.child)

# An argument is bound and removed only by its entries, such as `y[1]`, `y[2:3]` or `y.a`.
function _check_within(model::Model, vn::VarName; removal=false)
    name = _unprefixed(model, vn)
    sym = AbstractPPL.getsym(name)
    haskey(arguments(model), sym) || return nothing
    absolute = k -> prefix(model.context, k)
    at = VarName{sym}()
    return _check_within(
        arguments(model)[sym], AbstractPPL.getoptic(name), at, absolute, removal
    )
end
_check_within(value, optic, at::VarName, absolute, removal) = nothing
function _check_within(value, optic::AbstractPPL.Index, at::VarName, absolute, removal)
    _check_entry(optic, at, absolute)
    _isabsent(value) && return nothing
    entry = AbstractPPL.append_optic(at, optic)
    value isa Union{AbstractArray,Tuple} || _throw_binding(
        absolute(entry),
        " indexes an argument value of type $(typeof(value)); bind or remove it whole",
    )
    _check_entry_storage(value, absolute(at))
    _beyond(value, entry) || return nothing
    positions = value isa Tuple ? keys(value) : value
    head = AbstractPPL.concretize_top_level(optic, positions)
    return _throw_beyond(value, AbstractPPL.append_optic(at, head), at, absolute; removal)
end
function _check_within(
    value, optic::AbstractPPL.Property{S}, at::VarName, absolute, _
) where {S}
    if !_isabsent(value) && !(S in _fieldnames(value))
        _throw_binding(
            absolute(AbstractPPL.append_optic(at, AbstractPPL.ohead(optic))),
            " names no entry of the argument `$(AbstractPPL.getsym(at))`; an argument is bound and removed only whole or by an entry, one index or field of it.",
        )
    end
    return _check_entry(optic, at, absolute)
end
# Entry bindings and removals are stored in `similar(arg, T)`, which keeps the structure of a
# `Symmetric`, a `Diagonal` or a row vector, and is sparse for a sparse array, whose unstored
# entries are `zero(T)`; such storage cannot hold arbitrary entries.
_check_entry_storage(arg, vn) = nothing
# `similar` of an `Array` is an `Array`; skipping the test saves two allocations per binding.
_check_entry_storage(::Array, vn) = nothing
function _check_entry_storage(arg::AbstractArray, vn)
    storage = similar(arg, Bool)
    typeof(storage) === typeof(similar(arg, Bool, axes(arg))) &&
        !(storage isa SparseArrays.AbstractSparseArray) &&
        return nothing
    return _throw_binding(
        vn,
        " is a `$(nameof(typeof(arg)))`, which is bound only whole; pass `collect($vn)` to bind or remove its entries",
    )
end
# Each container inside an argument stays wholly observed or wholly drawn.
function _check_entry(optic, at::VarName, absolute)
    optic.child isa AbstractPPL.Iden && return nothing
    return _throw_inside(AbstractPPL.append_optic(at, AbstractPPL.ohead(optic)), absolute)
end
@noinline function _throw_inside(entry::VarName, absolute)
    sym = AbstractPPL.getsym(entry)
    throw(
        ArgumentError(
            "a binding or removal lies inside the entry `$(absolute(entry))` of the argument `$sym`; an argument is bound and removed only by whole entries. Bind or remove `$(absolute(entry))` whole, or pass it as its own argument.",
        ),
    )
end

# ── Argument observations ─────────────────────────────────────────────────────

# Mark `x` at `vn`, except its entries that are wholly `missing`.
function _set_observed!!(vnt, x, vn)
    _anymissing(x) || return templated_setindex!!(vnt, FromArgument(), vn, x)
    _check_missing_containers(x, vn)
    _allmissing(x) && return vnt
    for (k, e) in _entries(x)
        _anymissing(e) && !_allmissing(e) && _throw_nested_missing(vn, k)
    end
    if x isa AbstractArray
        markers = VarNamedTuples.PartialArray(_fill_markers(x), map(!_allmissing, x))
        return templated_setindex!!(vnt, markers, vn, x)
    end
    for (k, e) in _entries(x)
        _allmissing(e) && continue
        vnt = templated_setindex!!(
            vnt, FromArgument(), AbstractPPL.append_optic(vn, _child_optic(k)), x
        )
    end
    return vnt
end
# Only an `Array` or a value that is not an array, dictionary or set may hold `missing`, at
# any depth: addresses reach its entries by position or field, as the tilde-statement and
# `VarNamedTuple` do; other arrays, dictionaries and sets may index differently.
function _check_missing_containers(x, vn)
    x === missing && return nothing
    x isa Array ||
        !(x isa Union{AbstractArray,AbstractDict,AbstractSet}) ||
        _throw_missing_container(vn, x)
    for (k, e) in _entries(x)
        _anymissing(e) &&
            _check_missing_containers(e, AbstractPPL.append_optic(vn, _child_optic(k)))
    end
    return nothing
end
@noinline function _throw_nested_missing(vn::VarName, k)
    entry = AbstractPPL.append_optic(vn, _child_optic(k))
    throw(
        ArgumentError(
            "the argument `$vn` holds `missing` inside its entry `$entry`, which also holds data; `missing` may appear only at an argument's top level, as an entry that is `missing` or holds only `missing`. Pass `$entry` as its own argument, or flatten the argument.",
        ),
    )
end
@noinline function _throw_missing_container(vn::VarName, x)
    throw(
        ArgumentError(
            "`$vn`, a `$(nameof(typeof(x)))`, holds `missing`; only an `Array`, a `Tuple`, a `NamedTuple` or a struct that is not an array, a dictionary or a set may hold `missing` entries. Pass an `Array`, e.g. `collect($vn)`, or pass the missing entries as their own arguments.",
        ),
    )
end
_fill_markers(x::AbstractArray) = fill!(similar(x, FromArgument, axes(x)), FromArgument())

# Visits arguments last first, which decides the error thrown when several are invalid.
function _map_arguments(f, model::Model, values::VarNamedTuple)
    return _map_arguments(f, model, values, Val(args_on_lhs(model)))
end
_map_arguments(f, ::Model, values::VarNamedTuple, ::Val{()}) = values
function _map_arguments(f, model::Model, values::VarNamedTuple, ::Val{syms}) where {syms}
    values = _map_arguments(f, model, values, Val(Base.tail(syms)))
    sym = first(syms)
    return f(values, VarName{sym}(), arguments(model)[sym])
end

# Split partially reached argument markers so `_remove` and `merge` meet only whole markers.
function _cut_markers(model::Model, values::VarNamedTuple, edit)
    return _map_arguments(model, values) do values, vn, arg
        optic = AbstractPPL.varname_to_optic(vn)
        node, cut = _path_node(values, optic), _path_node(edit, optic)
        node !== nothing && cut isa VarNamedTuples._PartialNode || return values
        node = _cut(node, cut, arg)
        # An argument with every field removed is latent, not bound to an empty record.
        return if node isa VarNamedTuple{()}
            _without(values, k -> subsumes(vn, k))
        else
            setindex!!(values, node, vn)
        end
    end
end
# A binding of a whole argument replaces the markers left in it, which `merge` would reject
# as values set inside it.
function _drop_markers(model::Model, values::VarNamedTuple, new::VarNamedTuple)
    return _map_arguments(model, values) do values, vn, arg
        node = _path_node(values, AbstractPPL.varname_to_optic(vn))
        node !== nothing && VarNamedTuples.covers(new, vn) || return values
        left = _cut(node, true, arg)
        left === nothing || VarNamedTuples._leaf_count(left) == 0 || return values
        return subset(values, filter(k -> !subsumes(vn, k), keys(values)))
    end
end
_marked(node) = node isa FromArgument
function _marked(pa::VarNamedTuples.PartialArray)
    return any(i -> pa.mask[i] && _marked(pa.data[i]), eachindex(pa.mask))
end
_marked(pt::VarNamedTuples.PartialTuple) = any(s -> s.isset && _marked(s.value), pt.data)
_marked(vnt::VarNamedTuple) = any(_marked, values(vnt.data))
# `node` with its markers that `cut` covers removed, or `nothing` for a marker it covers, and
# those it reaches in part split. Stored values stay for `_remove` and `merge`, and an emptied
# array or tuple stays, keeping its type.
_cut(node, cut, arg) = node
_cut(::FromArgument, cut, arg) = nothing
# A marker splits as `cut` names the argument: by field, such as a `ComponentVector`'s, or
# by position.
function _cut(marker::FromArgument, cut::VarNamedTuple, arg)
    names = _fieldnames(arg)
    any(in(names), keys(cut.data)) || return marker
    markers = VarNamedTuple(NamedTuple{names}(map(_ -> FromArgument(), names)))
    return _cut(markers, cut, arg)
end
function _cut(::FromArgument, cut::VarNamedTuples.PartialArray, arg)
    arg isa AbstractArray || throw(
        ArgumentError(
            "a removal indexes an argument value of type $(typeof(arg)); remove it whole",
        ),
    )
    return _cut!!(_fill_markers(arg), fill!(similar(arg, Bool), true), cut, arg)
end
function _cut(::FromArgument, cut::VarNamedTuples.PartialTuple, arg)
    markers = map(_ -> VarNamedTuples.TupleSlot(FromArgument()), arg)
    return _cut(VarNamedTuples.PartialTuple(markers), cut, arg)
end
function _cut(node::VarNamedTuples.PartialArray, cut, arg)
    return _cut!!(copy(node.data), copy(node.mask), cut, arg)
end
function _cut!!(data, mask, cut, arg)
    cut isa VarNamedTuples.PartialArray &&
        ndims(cut) != ndims(mask) &&
        throw(
            ArgumentError(
                "a removal indexes an argument array of $(ndims(mask)) dimensions with " *
                "$(ndims(cut)) indices; pass an `@of`/`of` template of the argument's shape",
            ),
        )
    for i in CartesianIndices(mask)
        mask[i] || continue
        c = _cut_at(cut, i)
        (c === nothing || !_marked(data[i])) && continue
        e = _cut(data[i], c, arg[i])
        e === nothing ? (mask[i] = false) : (data = BangBang.setindex!!(data, e, i))
    end
    return VarNamedTuples.PartialArray(data, mask)
end
function _cut(node::VarNamedTuples.PartialTuple, cut, arg)
    slots = ntuple(length(node.data)) do i
        slot = node.data[i]
        c = _cut_at(cut, i)
        slot.isset && c !== nothing && _marked(slot.value) || return slot
        e = _cut(slot.value, c, arg[i])
        return e === nothing ? typeof(slot)() : VarNamedTuples.TupleSlot(e)
    end
    return VarNamedTuples.PartialTuple(slots)
end
function _cut(node::VarNamedTuple, cut, arg)
    kept = NamedTuple()
    for k in keys(node.data)
        c = _cut_at(cut, k)
        e = node.data[k]
        c === nothing || !_marked(e) || (e = _cut(e, c, getproperty(arg, k)))
        e === nothing || (kept = merge(kept, NamedTuple{(k,)}((e,))))
    end
    return VarNamedTuple(kept)
end
_cut_at(cut, _) = cut
# A growable `cut`, from a parent that lacks the argument's size, may be smaller.
function _cut_at(cut::VarNamedTuples.PartialArray, i)
    return checkbounds(Bool, cut.mask, i) && cut.mask[i] ? cut.data[i] : nothing
end
function _cut_at(cut::VarNamedTuples.PartialTuple, i)
    return cut.data[i].isset ? cut.data[i].value : nothing
end
_cut_at(cut::VarNamedTuple, k::Symbol) = get(cut.data, k, nothing)
# `node` with each marker replaced by the argument's value there. Only entries with markers
# read the argument, which may lack those bound explicitly.
_resolve(node, arg) = node
_resolve(::FromArgument, arg) = arg
function _resolve(pa::VarNamedTuples.PartialArray, arg)
    _marked(pa) || return VarNamedTuples._concretise_eltype!!(pa)
    # A copy keeps the argument's array type, such as a `ComponentVector`'s fields.
    return VarNamedTuples.PartialArray(_write_bound(copy(arg), pa), copy(pa.mask))
end
function _resolve(pt::VarNamedTuples.PartialTuple, arg)
    slots = ntuple(length(pt.data)) do i
        slot = pt.data[i]
        slot.isset && _marked(slot.value) || return slot
        return VarNamedTuples.TupleSlot(_resolve(slot.value, arg[i]))
    end
    return VarNamedTuples.PartialTuple(slots)
end
function _resolve(node::VarNamedTuple, arg)
    resolved = map(keys(node.data), values(node.data)) do k, e
        _marked(e) ? _resolve(e, getproperty(arg, k)) : e
    end
    return VarNamedTuple(NamedTuple{keys(node.data)}(resolved))
end

# Whether `x` or an entry at any depth inside it is `missing` or an `M`.
function _anymissing(x, ::Type{M}=Missing) where {M}
    x isa Union{Missing,M} && return true
    return _missing_in_type(typeof(x), M) !== false &&
           any(e -> _anymissing(e, M), _contents(x))
end
# A non-empty container whose entries are all `missing` is `missing` as a whole. The type
# check avoids reading arrays that cannot hold `missing`, whose entries may be unassigned.
function _allmissing(x)
    x === missing && return true
    _missing_in_type(typeof(x)) === false && return false
    names = _fieldnames(x)
    return !isempty(names) && all(k -> _allmissing(getproperty(x, k)), names)
end
_allmissing(x::Base.Pairs) = _allmissing(values(x))
function _allmissing(x::Union{AbstractArray,Tuple,NamedTuple})
    return _missing_in_type(typeof(x)) !== false && !isempty(x) && all(_allmissing, x)
end
# Take `T` from the signature: on Julia 1.12+, Mooncake (to 0.5.75) mistypes a `PiNode` in
# an inlined `nonmissingtype(eltype(x))` and aborts. Remove once Mooncake fixes that.
_nonmissing_type(::AbstractArray{T}) where {T} = nonmissingtype(T)
# A dictionary holds its keys and values and a set its elements, not its storage fields.
_contents(x::AbstractDict) = Iterators.flatten((keys(x), values(x)))
_contents(x::AbstractSet) = x
_contents(x) = (last(e) for e in _entries(x))
# The entries that an address can reach inside `x`, as `key => value` pairs.
_entries(x::Union{AbstractArray,Tuple}) = pairs(x)
_entries(x) = (k => getproperty(x, k) for k in _fieldnames(x))
# The fields an address can name in `x`; arrays and tuples are addressed by position.
_fieldnames(x) = propertynames(x)
_fieldnames(::Union{AbstractArray,Tuple}) = ()
# Dictionaries and sets are bound only whole: their properties are storage.
_fieldnames(::Union{AbstractDict,AbstractSet}) = ()
_child_optic(k::Union{Integer,CartesianIndex}) = AbstractPPL.Index(Tuple(k), (;))
_child_optic(k::Symbol) = AbstractPPL.Property{k}()

# ── Evaluation ────────────────────────────────────────────────────────────────

"""
    prepare_model_argument(model::Model, name::VarName, value)

Return the value of the argument `name` that the model body sees: `value` itself when it is
observed whole, the bound value itself when `name` is bound whole, and otherwise a copy of
`value` holding the partial bindings of `model` at `name`, so that evaluation never writes
into the caller's argument. A `missing` `value` not bound whole stays `missing`: only the
body gives it storage. A `value` other than the model's own argument is already a copy, and
is written into.
"""
function prepare_model_argument(model::Model, name::VarName, value)
    # Argument bindings enter the body as passed data, which code before the tilde-statement
    # may change: a conditioned tilde observes the changed value, a fixed one restores the
    # bound value. Other variables are bound at their tilde-statement.
    (; values) = model.bindings
    conditioned, fixed = _node_at(values.conditioned, name), _node_at(values.fixed, name)
    # `fix` rejects any position under a marker.
    conditioned isa FromArgument && return value
    _iswhole(conditioned) && return conditioned
    _iswhole(fixed) && return fixed
    # An absent argument gets storage only from the body; tildes read its bindings.
    _isabsent(value) && return value
    base = value === arguments(model)[AbstractPPL.getsym(name)] ? _own_copy(value) : value
    conditioned, fixed = map(
        n -> _shaped(n, base, name, k -> prefix(model.context, k), Val(false)),
        (conditioned, fixed),
    )
    return _write_bound(_write_bound(base, conditioned), fixed)
end

# Whether the argument at the root of `vn` holds its bindings when the body runs, as
# `prepare_model_argument` writes them.
function _holds_bindings(model::Model, vn::VarName)
    _isargument(model, vn) || return false
    sym = AbstractPPL.getsym(vn)
    _isabsent(arguments(model)[sym]) || return true
    (; conditioned, fixed) = model.bindings.values
    return _iswhole(_node_at(conditioned, VarName{sym}())) ||
           _iswhole(_node_at(fixed, VarName{sym}()))
end

# Only a plain bound value replaces the argument. Any node, even one for which `haskey`
# holds, writes its positions into a copy, so the argument keeps the rest.
_iswhole(node) = true
_iswhole(::Union{Nothing,VarNamedTuples._PartialNode}) = false
# Write the set positions of a binding node into `dest`.
_write_bound(dest, value) = value
_write_bound(dest, ::Union{Nothing,FromArgument}) = dest
_write_bound(dest, ::VarNamedTuples.PartialArray{FromArgument}) = dest
function _write_bound(dest, node::VarNamedTuples.PartialArray)
    for i in CartesianIndices(node.mask)
        node.mask[i] || continue
        ix = Tuple(i)
        value = _write_bound(dest[ix...], node.data[i])
        # As at a tilde-statement: an array without `setindex!`, such as a range, is copied.
        dest = _set_optic!!(dest, value, AbstractPPL.Index(ix, (;)))
    end
    return dest
end
# Built by position: writes at a run-time index give a tuple of mixed element types a `Union`
# type, and Mooncake 0.5.75 on Julia 1.12 then miscompiles a later model's gradient.
function _write_bound(dest::Tuple, node::VarNamedTuples.PartialTuple)
    return ntuple(Val(length(dest))) do i
        set = i <= length(node.data) && node.data[i].isset
        return set ? _write_bound(dest[i], node.data[i].value) : dest[i]
    end
end
function _write_bound(dest, node::VarNamedTuple)
    for k in keys(node.data)
        dest = BangBang.setproperty!!(
            dest, k, _write_bound(getproperty(dest, k), node.data[k])
        )
    end
    return dest
end

# `vn` is the name at the tilde-statement, by which bindings are keyed.
function hasconditioned(model::Model, vn::VarName)
    return _isbound(model.bindings.values.conditioned, model, vn)
end
hasfixed(model::Model, vn::VarName) = _isbound(model.bindings.values.fixed, model, vn)
function getconditioned(model::Model, vn::VarName, dist)
    return _bound_value(model, model.bindings.values.conditioned, vn, dist)
end
function getfixed(model::Model, vn::VarName, dist, value)
    (; fixed) = model.bindings.values
    # The bound value is written into the body's value of the argument.
    _isargument(model, vn) && _check_shape(model, vn, value)
    return _check_fixed_tilde_size(_bound_value(model, fixed, vn, dist), dist, vn)
end
function _check_fixed_tilde_size(value::Union{Real,AbstractArray}, dist::Distribution, vn)
    expected = size(dist)
    size(value) == expected || throw(
        ArgumentError(
            "Fixed value at `$vn` has size $(size(value)), but the distribution has sample size $expected.",
        ),
    )
    return value
end
_check_fixed_tilde_size(value, dist, vn) = value
# A local bound by element or field has no extent of its own; `dist` says what it must hold.
function _bound_value(model::Model, values::VarNamedTuple, vn::VarName, dist)
    _in_part(_path_node(values, AbstractPPL.varname_to_optic(vn)), dist) &&
        _throw_partly_bound(model, vn)
    return _from_fields(values[vn])
end
_in_part(node, dist) = false
# An observation may be a batch of draws along trailing dimensions; `fix` takes one draw.
function _in_part(
    node::VarNamedTuples.PartialArray{<:Any,<:Any,<:VarNamedTuples.GrowableArray},
    dist::Distribution{<:ArrayLikeVariate{N}},
) where {N}
    sz = size(node)
    return length(sz) < N || sz[1:N] != size(dist)
end
function _in_part(
    node::Union{NamedTuple,VarNamedTuple}, dist::Distributions.ProductNamedTupleDistribution
)
    return !all(k -> haskey(node isa VarNamedTuple ? node.data : node, k), keys(dist.dists))
end

# An argument supplies whatever its binding leaves unbound, so only a complete binding binds
# it; a local bound by element or field is checked against its distribution when read. An
# argument passed absent and not bound whole is read as a local: the body may allocate it.
_isbound(::VarNamedTuple{()}, ::Model, ::VarName) = false
function _isbound(values::VarNamedTuple, model::Model, vn::VarName)
    if _holds_bindings(model, vn)
        # A growable array has no known extent, so it never covers an argument, which may
        # hold positions it lacks. A whole bound value covers every address below it,
        # including those it lacks.
        VarNamedTuples.covers(values, vn) && haskey(values, vn) && return true
        return _isbound_argument(values, model, vn)
    end
    haskey(values, vn) && return true
    overlaps(values, vn) && _throw_partly_bound(model, vn)
    return false
end
# A fully observed argument has one marker matching every address, so the body's data is
# observed wherever it sits, even after a reshape. A partly observed argument (one passed
# with `missing` entries) has a marker per entry; an address beyond them is unbound here, so
# that `_check_argument`, which has the body's value, can report a changed shape first.
# Whole bound arrays and inherited bindings are checked alike. This path runs out of line:
# inlined, it slows successful lookups by 3 to 6%.
@noinline function _isbound_argument(values::VarNamedTuple, model::Model, vn::VarName)
    extent = _extent(_argument_node(values, vn))
    extent === nothing || !_beyond(extent, vn) || return false
    overlaps(values, vn) || return false
    # A record bound field by field covers the argument at `vn` when it binds each field; an
    # absent argument has no fields to cover.
    optic = AbstractPPL.varname_to_optic(vn)
    node = _has_index(optic) ? nothing : _path_node(values, optic)
    arg = arguments(model)[AbstractPPL.getsym(vn)]
    node isa VarNamedTuple && !_isabsent(arg) || return false
    return _covers_fields(node, AbstractPPL.getoptic(vn)(arg))
end
_covers_fields(node, arg) = VarNamedTuples._covers(node, AbstractPPL.Iden())
function _covers_fields(node::VarNamedTuple, arg)
    return all(propertynames(arg)) do k
        haskey(node.data, k) && _covers_fields(node.data[k], getproperty(arg, k))
    end
end
@noinline function _throw_partly_bound(model::Model, vn::VarName)
    throw(
        ArgumentError(
            "`$(prefix(model.context, vn))` is partly bound: one tilde-statement cannot mix bound and latent positions",
        ),
    )
end
@noinline function _check_argument(model::Model, vn::VarName, value)
    _check_shape(model, vn, value)
    (; conditioned, fixed) = model.bindings.values
    (overlaps(conditioned, vn) || overlaps(fixed, vn)) && _throw_partly_bound(model, vn)
    return nothing
end
# The body may reshape an argument only if it holds only data or only `missing` and nothing in
# it is bound or removed, or if it was passed absent and is not bound whole.
function _check_shape(model::Model, vn::VarName, value)
    (; conditioned, fixed) = model.bindings.values
    c, f = _argument_node(conditioned, vn), _argument_node(fixed, vn)
    value = _as_record(value)
    # A whole fixed value replaces the argument, so markers emptied beside it give no shape.
    _iswhole(f) || _check_extent(_as_record(c), model, vn, value)
    _check_extent(_as_record(f), model, vn, value)
    # Otherwise the passed argument gives the extent, as for a record bound by field or an
    # argument removed whole; a whole binding replaces the argument.
    free = c === nothing && f === nothing
    arg = arguments(model)[AbstractPPL.getsym(vn)]
    _extent(c) === nothing &&
        _extent(f) === nothing &&
        !_iswhole(c) &&
        !_iswhole(f) &&
        _check_extent(_as_record(arg), model, vn, value; passed=true, free)
    return nothing
end
# A struct is shaped by its field names, as a `NamedTuple` is; names known only at run time
# give no shape.
function _as_record(x)
    names = _fieldnames(x)
    names isa Tuple{Symbol,Vararg{Symbol}} || return x
    return NamedTuple{names}(map(k -> getproperty(x, k), names))
end
_as_record(x::VarNamedTuples._PartialNode) = x
_as_record(x::Base.Pairs) = values(x)
# The positions or fields that an argument's observations or bindings span; storage is
# growable only where no array was passed, so it has none.
_extent(node) = nothing
_extent(node::Union{AbstractArray,Tuple,NamedTuple}) = node
function _extent(node::VarNamedTuples.PartialArray)
    return node.data isa VarNamedTuples.GrowableArray ? nothing : node.mask
end
_extent(node::VarNamedTuples.PartialTuple) = node.data
function _check_extent(
    node, model::Model, vn::VarName, value; passed=false, free=passed, appended=false
)
    extent = _extent(node)
    extent === nothing && return nothing
    reshaped = if extent isa NamedTuple
        # Fields are matched by name, so reordering them keeps the shape.
        value isa NamedTuple &&
            (length(value) != length(extent) || !all(in(keys(extent)), keys(value)))
    else
        value isa Union{AbstractArray,Tuple} && axes(value) != axes(extent)
    end
    reshaped || _beyond(extent, vn) || return nothing
    # A passed argument that is absent, or wholly `missing` and `free` of bindings and removals,
    # may change shape; testing that scans it.
    passed && (_isabsent(node) || free && _allmissing(node)) && return nothing
    sym = AbstractPPL.getsym(vn)
    bound = !passed && extent === node
    reshaped && _throw_reshaped(extent, value, model, sym, bound)
    name = VarName{sym}(AbstractPPL.concretize_top_level(AbstractPPL.getoptic(vn), extent))
    absolute = k -> prefix(model.context, k)
    return _throw_beyond(extent, name, VarName{sym}(), absolute; bound, appended)
end
function _beyond(arg::AbstractArray, vn::VarName)
    optic = AbstractPPL.getoptic(vn)
    # Arrays can accept keyword selectors that `checkbounds` cannot resolve.
    optic isa AbstractPPL.Index && isempty(optic.kw) || return false
    return !checkbounds(Bool, arg, AbstractPPL.concretize_top_level(optic, arg).ix...)
end
_beyond(arg::Tuple, vn::VarName) = _beyond(keys(arg), vn)
# A field that a passed record lacks exists at a tilde-statement only if the body adds it.
_beyond(::NamedTuple, ::VarName) = false
@noinline function _throw_reshaped(extent, value, model::Model, sym::Symbol, bound::Bool)
    name = prefix(model.context, VarName{sym}())
    if extent isa NamedTuple
        measure, passed, body = "fields", keys(extent), keys(value)
        by, eg = "field", ""
    else
        passed, body = map(x -> map(length, axes(x)), (extent, value))
        measure = passed == body ? "axes" : "size"
        passed == body && ((passed, body) = map(axes, (extent, value)))
        by, eg = "position", ", e.g. `model(vcat($name, fill(missing, n)))`"
    end
    msg = if bound || _allmissing(arguments(model)[sym])
        "the argument `$name` has $measure $body at its tilde-statement but $measure $passed as bound by `condition` or `fix`; a bound argument must keep its shape, since its entries are matched by $by. Keep the shape, or bind a value of the body's $measure instead."
    else
        "the argument `$name` has $measure $body at its tilde-statement but $measure $passed as passed to the model; an argument that holds both data and `missing`, or has an entry bound or removed, must keep its shape, since its entries are matched by $by. Keep the shape, or pass the reshaped or extended argument instead$eg."
    end
    throw(ArgumentError(msg))
end
# `name` lies outside `arg`, the value at `at`; `absolute` maps an address to the name users
# see, with any submodel prefix.
@noinline function _throw_beyond(
    arg::Union{AbstractArray,Tuple},
    name::VarName,
    at::VarName,
    absolute;
    removal=false,
    bound=false,
    appended=false,
)
    sym = AbstractPPL.getsym(at)
    extent = if arg isa AbstractArray && !(arg isa AbstractVector)
        "size $(size(arg))"
    else
        length(arg) == 1 ? "1 entry" : "$(length(arg)) entries"
    end
    eg = arg isa AbstractVector ? ", e.g. `model(vcat($sym, fill(missing, n)))`" : ""
    tail = if removal
        "there is nothing there to remove."
    elseif bound
        "a bound argument must keep its shape. Bind a value with an entry there instead."
    elseif appended
        "it holds `missing` at its tilde-statement, but entries that the body adds to an argument of only data are observed. Pass the extended argument instead, with `missing` where values should be drawn$eg."
    else
        "a model cannot extend an argument it observes. Pass the extended argument instead, with `missing` where values should be drawn$eg."
    end
    what = if bound
        "value bound to `$sym` by `condition` or `fix`"
    else
        "argument `$sym` passed to the model"
    end
    throw(
        ArgumentError("`$(absolute(name))` lies beyond the $what, which has $extent; $tail")
    )
end

# The value passed to the model decides what is observed, so `missing` here is the body's.
function _observed_argument(value, model::Model, vn::VarName, whole)
    _check_observed(model, vn, whole)
    return value
end
function _observed_argument(::Missing, model::Model, vn::VarName, whole)
    return _throw_observed_missing(model, vn, whole)
end
function _observed_argument(value::Base.Pairs, model::Model, vn::VarName, whole)
    return _observed_argument(values(value), model, vn, whole)
end
function _observed_argument(
    value::Union{AbstractArray{>:Missing},Tuple,NamedTuple},
    model::Model,
    vn::VarName,
    whole,
)
    _check_observed(model, vn, whole)
    any(ismissing, value) && _throw_observed_missing(model, vn, whole)
    # Densities reject a `Missing` element type even when no entry is `missing`.
    value isa AbstractArray || return value
    return convert(AbstractArray{_nonmissing_type(value)}, value)
end
# An argument of only data with nothing bound or removed has one marker, so the type of its
# bindings frees it at compile time.
function _check_observed(model::Model, vn::VarName, whole)
    _argument_node(model.bindings.values.conditioned, vn) isa FromArgument && return nothing
    return _check_shape(model, vn, whole)
end
# Roles are fixed at construction: an address where the passed value held data is observed,
# so a body that sets it to `missing` (`y[2] = missing` before `y[2] ~ D`) makes this throw.
@noinline function _throw_observed_missing(model::Model, vn::VarName, whole)
    sym = AbstractPPL.getsym(vn)
    node = _node_at(model.bindings.values.conditioned, VarName{sym}())
    if node isa FromArgument
        _check_extent(
            arguments(model)[sym], model, vn, NoTemplate(); passed=true, appended=true
        )
    else
        _check_extent(node, model, vn, whole)
    end
    throw(
        ArgumentError(
            "`$(prefix(model.context, vn))` is observed, since the value passed to the model or bound by `condition` holds data there, but the body holds `missing` at its tilde-statement",
        ),
    )
end
