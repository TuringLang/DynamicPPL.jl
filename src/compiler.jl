const INTERNALNAMES = (:__model__, :__varinfo__)

drop_escape(x) = x
function drop_escape(expr::Expr)
    Meta.isexpr(expr, :escape) && return drop_escape(expr.args[1])
    return Expr(expr.head, map(x -> drop_escape(x), expr.args)...)
end

get_top_level_symbol(expr::Symbol) = expr
function get_top_level_symbol(expr::Expr)
    # TODO(penelopeysm): what about Meta.isexpr(expr, :$)?
    if Meta.isexpr(expr, :ref)
        return get_top_level_symbol(expr.args[1])
    elseif Meta.isexpr(expr, :.)
        return get_top_level_symbol(expr.args[1])
    else
        error("unreachable")
    end
end

"""
    make_varname_expression(expr)

Return a `VarName` based on `expr`.
"""
function make_varname_expression(expr)
    # HACK: Usage of `drop_escape` is unfortunate. It's a consequence of the fact that in
    # DynamicPPL we the entire function body. Instead we should be more selective with our
    # escape. Until that's the case, we remove them all.
    return drop_escape(AbstractPPL.varname(expr, false))
end

"""
    isassumption(expr[, vn])

Return an expression that can be evaluated to check if `expr` is an assumption in the
model.

Let `expr` be `:(x[1])`. It is an assumption in the following cases:
    1. `x` is not among the input data to the model,
    2. `x` is among the input data to the model but with a value `missing`, or
    3. `x` is among the input data to the model with a value other than missing,
       but `x[1] === missing`.

Cases 2 and 3 read the value passed to the model, even if the body rebinds `x`: model
construction conditions on the argument's entries that are not `missing`. An empty tuple or
record, such as an empty splat, counts as `missing`, as does a non-empty array, tuple or
`NamedTuple` whose entries are all `missing`. `condition` and `decondition` override this.

When `expr` is not an expression or symbol (i.e., a literal), this expands to `false`.

If `vn` is specified, it will be assumed to refer to a expression which evaluates to a
`VarName`, and this will be used in the subsequent checks. If `vn` is not specified,
`(@varname \$expr)` will be used in its place.
"""
function isassumption(expr::Union{Expr,Symbol}, vn=make_varname_expression(expr))
    return quote
        !$(DynamicPPL.hasconditioned)(__model__, $vn)
    end
end

# failsafe: a literal is never an assumption
isassumption(expr, vn) = :(false)
isassumption(expr) = :(false)

# If we're working with, say, a `Symbol`, then we're not going to `view`.
maybe_view(x) = x
maybe_view(x::Expr) = :(@views($x))

"""
    isliteral(expr)

Return `true` if `expr` is a literal, e.g. `1.0` or `[1.0, ]`, and `false` otherwise.
"""
isliteral(e) = false
isliteral(::Number) = true
function isliteral(e::Expr)
    # In the special case that the expression is of the form `abc[blahblah]`, we consider it
    # to be a literal if `abc` is a literal. This is necessary for cases like
    # [1.0, 2.0][idx...] ~ Normal()
    # which are generated when turning `.~` expressions into loops over `~` expressions.
    if e.head == :ref
        return isliteral(e.args[1])
    end
    return !isempty(e.args) && all(isliteral, e.args)
end

"""
    check_tilde_rhs(x)

Check if the right-hand side `x` of a `~` is a `Distribution` or an array of
`Distributions`, then return `x`.
"""
function check_tilde_rhs(@nospecialize(x))
    return throw(
        ArgumentError(
            "the right-hand side of a `~` must be a `Distribution`, an array of `Distribution`s, or a submodel",
        ),
    )
end
check_tilde_rhs(x::Distribution) = x
check_tilde_rhs(x::AbstractArray{<:Distribution}) = x
check_tilde_rhs(x::Submodel{M,AutoPrefix}) where {M,AutoPrefix} = x

"""
    check_dot_tilde_rhs(x)

Check if the right-hand side `x` of a `.~` is a `UnivariateDistribution`, then return `x`.
"""
function check_dot_tilde_rhs(@nospecialize(x))
    return throw(
        ArgumentError("the right-hand side of a `.~` must be a `UnivariateDistribution`")
    )
end
function check_dot_tilde_rhs(::AbstractArray{<:Distribution})
    msg = """
        As of v0.35, DynamicPPL does not allow arrays of distributions in `.~`. \
        Please use `product_distribution` instead, or write a loop if necessary. \
        See https://github.com/TuringLang/DynamicPPL.jl/releases/tag/v0.35.0 for more \
        details.\
    """
    return throw(ArgumentError(msg))
end
check_dot_tilde_rhs(x::UnivariateDistribution) = x

# A non-empty container whose entries are all `missing` is `missing` as a whole. The type
# check avoids reading arrays that cannot hold `missing`, whose entries may be unassigned.
_allmissing(x) = x === missing
_allmissing(x::Base.Pairs) = _allmissing(values(x))
function _allmissing(x::Union{AbstractArray,Tuple,NamedTuple})
    return _missing_in_type(typeof(x)) !== false && !isempty(x) && all(_allmissing, x)
end

# `vn` is the name at the tilde-statement, by which bindings are keyed.
function hasconditioned(model::Model, vn::VarName)
    return _isbound(model.bindings.values.conditioned, model, vn)
end
hasfixed(model::Model, vn::VarName) = _isbound(model.bindings.values.fixed, model, vn)
function getconditioned(model::Model, vn::VarName, dist)
    return _bound_value(model, model.bindings.values.conditioned, vn, dist)
end
function getfixed(model::Model, vn::VarName, dist, value=NoTemplate())
    (; fixed) = model.bindings.values
    # The bound value is written into the body's value of the argument, whose positions it
    # must keep, as on the latent path.
    inargnames(vn, model) && _check_extent(_argument_node(fixed, vn), model, vn, value)
    return _bound_value(model, fixed, vn, dist)
end
# A local bound by element or field has no extent of its own; `dist` says what it must hold.
function _bound_value(model::Model, values::VarNamedTuple, vn::VarName, dist)
    _in_part(_path_node(values, AbstractPPL.varname_to_optic(vn)), dist) &&
        throw(_partly_bound(prefix(model.context, vn)))
    return _bound_value(values[vn])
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
function _in_part(node::VarNamedTuple, dist::Distributions.ProductNamedTupleDistribution)
    return !all(k -> haskey(node.data, k), keys(dist.dists))
end

# An argument supplies whatever its binding leaves unbound, so only a complete binding binds
# it; a local bound by element or field is checked against its distribution when read.
_isbound(::VarNamedTuple{()}, ::Model, ::VarName) = false
function _isbound(values::VarNamedTuple, model::Model, vn::VarName)
    if inargnames(vn, model)
        # A growable array has no known extent, so it never covers an argument, which may
        # hold positions it lacks. A whole bound value covers every address below it,
        # including those it lacks.
        VarNamedTuples.covers(values, vn) && haskey(values, vn) && return true
        return _isbound_argument(values, model, vn)
    end
    haskey(values, vn) && return true
    overlaps(values, vn) && throw(_partly_bound(prefix(model.context, vn)))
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
    return overlaps(values, vn) && _covers_record(values, model, vn)
end
@noinline function _check_argument(model::Model, vn::VarName, value)
    # TODO: data observed through an index valid for the passed shape, e.g. `y[end]`, is
    # unchecked.
    (; conditioned, fixed) = model.bindings.values
    c, f = _argument_node(conditioned, vn), _argument_node(fixed, vn)
    _check_extent(c, model, vn, value)
    _check_extent(f, model, vn, value)
    # Without a bound extent, an array or tuple argument passed with data has latent entries
    # only once removed, and removal keeps the passed shape.
    _extent(c) === nothing &&
        _extent(f) === nothing &&
        _check_extent(arguments(model)[AbstractPPL.getsym(vn)], model, vn, value, true)
    (overlaps(conditioned, vn) || overlaps(fixed, vn)) &&
        throw(_partly_bound(prefix(model.context, vn)))
    return nothing
end
# The node of the argument at the root of `vn`, kept when every observation in it is removed,
# so that it keeps the passed positions.
function _argument_node(values::VarNamedTuple, vn::VarName)
    return _path_node(
        values, AbstractPPL.varname_to_optic(VarName{AbstractPPL.getsym(vn)}())
    )
end
# The positions that an argument's observations or bindings span; storage is growable only
# where no array was passed, so it has none.
_extent(node) = nothing
_extent(node::Union{AbstractArray,Tuple}) = node
function _extent(node::VarNamedTuples.PartialArray)
    return node.data isa VarNamedTuples.GrowableArray ? nothing : node.mask
end
_extent(node::VarNamedTuples.PartialTuple) = node.data
function _check_extent(node, model::Model, vn::VarName, value, passed=false)
    extent = _extent(node)
    extent === nothing && return nothing
    reshaped = value isa Union{AbstractArray,Tuple} && axes(value) != axes(extent)
    reshaped || _beyond(extent, vn) || return nothing
    # A passed argument that is absent or wholly `missing` is free; testing that scans it.
    passed && (_isabsent(node) || _allmissing(node)) && return nothing
    sym = AbstractPPL.getsym(vn)
    reshaped && _throw_reshaped(extent, value, model, sym, !passed && extent === node)
    name = VarName{sym}(AbstractPPL.concretize_top_level(AbstractPPL.getoptic(vn), extent))
    return _throw_beyond(extent, name, VarName{sym}(), k -> prefix(model.context, k))
end
function _beyond(arg::AbstractArray, vn::VarName)
    optic = AbstractPPL.getoptic(vn)
    optic isa AbstractPPL.Index && isempty(optic.kw) || return false
    return !checkbounds(Bool, arg, AbstractPPL.concretize_top_level(optic, arg).ix...)
end
_beyond(arg::Tuple, vn::VarName) = _beyond(keys(arg), vn)
@noinline function _throw_reshaped(extent, value, model::Model, sym::Symbol, bound::Bool)
    name = prefix(model.context, VarName{sym}())
    passed, body = map(x -> map(length, axes(x)), (extent, value))
    measure = passed == body ? "axes" : "size"
    passed == body && ((passed, body) = map(axes, (extent, value)))
    msg = if bound || _allmissing(arguments(model)[sym])
        "the argument `$name` has $measure $body at its tilde-statement but $measure $passed as bound by `condition` or `fix`; a bound argument must keep its shape, since its entries are matched by position. Keep the shape, or bind a value of the body's $measure instead."
    else
        "the argument `$name` has $measure $body at its tilde-statement but $measure $passed as passed to the model; an argument with entries to draw must keep its shape, since its entries are matched by position. Keep the shape, or pass the reshaped or extended argument instead, e.g. `model(vcat($name, fill(missing, n)))`."
    end
    throw(ArgumentError(msg))
end
# `name` lies outside `arg`, the value at `at`; `shown` maps an address to the name users see,
# with any submodel prefix.
@noinline function _throw_beyond(
    arg::Union{AbstractArray,Tuple}, name::VarName, at::VarName, shown; removal=false
)
    sym = AbstractPPL.getsym(at)
    extent = if arg isa AbstractArray && !(arg isa AbstractVector)
        "size $(size(arg))"
    else
        "$(length(arg)) entries"
    end
    tail = if removal
        "there is nothing there to remove."
    else
        eg = if arg isa AbstractVector
            ", e.g. `model(vcat($sym, fill(missing, n)))`"
        else
            ""
        end
        "a model cannot extend an argument it observes. Pass the extended argument instead, with `missing` where values should be drawn$eg."
    end
    throw(
        ArgumentError(
            "`$(shown(name))` lies beyond the argument `$sym` passed to the model, which has $extent; $tail",
        ),
    )
end
# A record bound field by field covers the argument at `vn` when it binds each of its fields.
function _covers_record(values::VarNamedTuple, model::Model, vn::VarName)
    node = _record_at(values, AbstractPPL.varname_to_optic(vn))
    arg = arguments(model)[AbstractPPL.getsym(vn)]
    # An absent argument has no fields to cover.
    (node === nothing || _isabsent(arg)) && return false
    return _covers_fields(node, AbstractPPL.getoptic(vn)(arg))
end
_record_at(node, optic) = nothing
_record_at(node::VarNamedTuple, ::AbstractPPL.Iden) = node
function _record_at(node::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    return haskey(node.data, S) ? _record_at(node.data[S], optic.child) : nothing
end
_covers_fields(node, arg) = VarNamedTuples._covers(node, AbstractPPL.Iden())
function _covers_fields(node::VarNamedTuple, arg)
    return all(propertynames(arg)) do k
        haskey(node.data, k) && _covers_fields(node.data[k], getproperty(arg, k))
    end
end
function _partly_bound(vn::VarName)
    return ArgumentError(
        "`$vn` is partly bound: one tilde-statement cannot mix bound and latent positions"
    )
end

# A record bound field by field is stored as a namespace; the tilde needs the record.
_bound_value(value) = value
_bound_value(value::VarNamedTuple) = map(_bound_value, NamedTuple(value))
_bound_value(value::AbstractArray{<:Number}) = value
_bound_value(value::AbstractArray) = map(_bound_value, value)

#################
# Main Compiler #
#################

"""
    @model(expr[, warn = false])

Macro to specify a probabilistic model.

If `warn` is `true`, a warning is displayed if internal variable names are used in the model
definition.

Samples from a multivariate distribution instance on the right-hand side of `~` must all
have the same dimension. A model may use an earlier random variable to construct instances
with different dimensions.

# Examples

Model definition:

```julia
@model function model(x, y = 42)
    ...
end
```

To generate a `Model`, call `model(xvalue)` or `model(xvalue, yvalue)`.

This custom distribution is invalid because samples from the same instance can have
different dimensions:

```julia
using DynamicPPL, Distributions, LinearAlgebra, Random

struct VariableLengthDistribution <: DiscreteMultivariateDistribution end
Base.length(::VariableLengthDistribution) = 5
function Base.rand(rng::Random.AbstractRNG, ::VariableLengthDistribution)
    return rand(rng, 0:1, rand(rng, 1:10))
end
function Distributions._logpdf(::VariableLengthDistribution, x::AbstractVector)
    return -length(x) * log(2)
end

@model function invalid_variable_length()
    x ~ VariableLengthDistribution()
end
```

Evaluating this model throws `DimensionMismatch` unless the draw happens to match the
declared dimension.

Instead, sample the dimension separately. Each `MvNormal` instance then has a fixed sample
dimension:

```julia
@model function variable_dimension()
    n ~ DiscreteUniform(1, 10)
    x ~ MvNormal(zeros(n), I)
end
```
"""
macro model(expr, warn=false)
    # include `LineNumberNode` with information about the call site in the
    # generated function for easier debugging and interpretation of error messages
    return esc(model(__module__, __source__, expr, warn))
end

function model(mod, linenumbernode, expr, warn)
    modeldef = build_model_definition(expr)

    # Collect the tilde roots in this pass: a separate pass would expand user macros twice.
    modeldef[:body], lhs_roots = generate_mainbody(mod, modeldef[:body], warn, true)

    return build_output(modeldef, linenumbernode, lhs_roots)
end

"""
    build_model_definition(input_expr)

Builds the `modeldef` dictionary from the model's expression, where
`modeldef` is a dictionary compatible with `MacroTools.combinedef`.
"""
function build_model_definition(input_expr)
    # Break up the model definition and extract its name, arguments, and function body
    modeldef = MacroTools.splitdef(input_expr)

    # Check that the function has a name
    # https://github.com/TuringLang/DynamicPPL.jl/issues/260
    haskey(modeldef, :name) ||
        throw(ArgumentError("anonymous functions without name are not supported"))

    # Print a warning if function body of the model is empty
    warn_empty(modeldef[:body])

    ## Construct model_info dictionary

    # Shortcut if the model does not have any arguments
    if !haskey(modeldef, :args) && !haskey(modeldef, :kwargs)
        return modeldef
    end

    # Ensure that all arguments have a name, i.e., are of the form `name` or `name::T`
    addargnames!(modeldef[:args])

    return modeldef
end

"""
    generate_mainbody(mod, expr, warn, warn_threads)

Generate the body of the main evaluation function from expression `expr`.

If `warn` is true, a warning is displayed if internal variables are used in the model
definition.

Return the body and the root symbols of the left-hand sides of its tilde-statements.
"""
function generate_mainbody(mod, expr, warn, warn_threads)
    found = (; warned=Symbol[], lhs_roots=Symbol[])
    return generate_mainbody!(mod, found, expr, warn, warn_threads), found.lhs_roots
end

generate_mainbody!(mod, found, x, warn, warn_threads) = x
function generate_mainbody!(mod, found, sym::Symbol, warn, warn_threads)
    if warn && sym in INTERNALNAMES && sym ∉ found.warned
        @warn "you are using the internal variable `$sym`"
        push!(found.warned, sym)
    end

    return sym
end
function generate_mainbody!(mod, found, expr::Expr, warn, warn_threads)
    # Do not touch interpolated expressions
    expr.head === :$ && return expr.args[1]

    # Flag to determine whether we've issued a warning for threadsafe macros Note that this
    # detection is not fully correct. We can only detect the presence of a macro that has
    # the symbol `Threads.@threads`, however, we can't detect if that *is actually*
    # Threads.@threads from Base.Threads.

    # Do we don't want escaped expressions because we unfortunately
    # escape the entire body afterwards.
    Meta.isexpr(expr, :escape) &&
        return generate_mainbody!(mod, found, expr.args[1], warn, warn_threads)

    # If it's a macro, we expand it
    if Meta.isexpr(expr, :macrocall)
        if (
            expr.args[1] == Symbol("@threads") ||
            expr.args[1] == Expr(:., :Threads, QuoteNode(Symbol("@threads"))) &&
            warn_threads
        )
            warn_threads = false
            @warn (
                "It looks like you are using `Threads.@threads` in your model definition." *
                "\n\nNote that since version 0.39 of DynamicPPL, threadsafe evaluation of models is disabled by default." *
                " If you need it, you will need to explicitly enable it by creating the model, and then running `model = setthreadsafe(model, true)`." *
                "\n\nThreadsafe model evaluation is only needed when parallelising tilde-statements (not arbitrary Julia code), and avoiding it can often lead to significant performance improvements." *
                "\n\nPlease see https://turinglang.org/docs/usage/threadsafe-evaluation/ for more details of when threadsafe evaluation is actually required."
            )
        end
        return generate_mainbody!(
            mod, found, macroexpand(mod, expr; recursive=true), warn, warn_threads
        )
    end

    # Modify dotted tilde operators.
    args_dottilde = getargs_dottilde(expr)
    if args_dottilde !== nothing
        L, R = args_dottilde
        return generate_mainbody!(
            mod, found, Base.remove_linenums!(generate_dot_tilde(L, R)), warn, warn_threads
        )
    end

    # Modify tilde operators.
    args_tilde = getargs_tilde(expr)
    if args_tilde !== nothing
        L, R = args_tilde
        left = generate_mainbody!(mod, found, L, warn, warn_threads)
        right = generate_mainbody!(mod, found, R, warn, warn_threads)
        isliteral(left) || push!(found.lhs_roots, get_top_level_symbol(left))
        return Base.remove_linenums!(generate_tilde(left, right))
    end

    # Modify the assignment operators.
    args_assign = getargs_coloneq(expr)
    if args_assign !== nothing
        L, R = args_assign
        return Base.remove_linenums!(
            generate_assign(
                generate_mainbody!(mod, found, L, warn, warn_threads),
                generate_mainbody!(mod, found, R, warn, warn_threads),
            ),
        )
    end

    return Expr(
        expr.head,
        map(x -> generate_mainbody!(mod, found, x, warn, warn_threads), expr.args)...,
    )
end

function generate_assign(left, right)
    # A statement `x := y` reduces to `x = y`, but if __varinfo__ has an accumulator for
    # RawValues then in addition we push!! the pair of `x` and `y` to the accumulator.
    @gensym acc right_val vn
    template = if left isa Symbol  # i.e. identity optic
        :($(NoTemplate)())
    else
        get_top_level_symbol(left)
    end
    return quote
        $right_val = $right
        if $(DynamicPPL.is_extracting_colon_eq_values)(__varinfo__)
            $vn = $(make_varname_expression(left))
            __varinfo__ = $(DynamicPPL.store_coloneq_value!!)(
                __model__.context, $vn, $right_val, $template, __varinfo__
            )
        end
        $left = $right_val
    end
end

function generate_tilde_literal(left, right)
    # If the LHS is a literal, it is always an observation
    @gensym value
    return quote
        $value, __varinfo__ = $(DynamicPPL.tilde_observe!!)(
            __model__.context,
            $(DynamicPPL.check_tilde_rhs)($right),
            $left,
            nothing,
            $(NoTemplate()),
            __varinfo__,
        )
        $value
    end
end

function set_tilde_value!!(::AbstractVarInfo, object, value, vn::VarName)
    _check_storage(object, vn)
    return _set_optic!!(object, value, AbstractPPL.getoptic(vn))
end
function _check_storage(object, vn::VarName)
    _isabsent(object) &&
        !(AbstractPPL.getoptic(vn) isa AbstractPPL.Iden) &&
        throw(
            ArgumentError(
                "`$vn`: `$(AbstractPPL.getsym(vn))` is `$(repr(object))`, so it has no storage for this element or field; pass storage with `missing` entries, or allocate it in the model body",
            ),
        )
    return nothing
end
_set_optic!!(object, value, ::AbstractPPL.Iden) = value
function _set_optic!!(object, value, optic::AbstractPPL.Property{S}) where {S}
    child = _set_optic!!(getproperty(object, S), value, optic.child)
    return BangBang.setproperty!!(object, S, child)
end
function _set_optic!!(object, value, optic::AbstractPPL.Index)
    (; ix, kw) = AbstractPPL.concretize_top_level(optic, object)
    if !(optic.child isa AbstractPPL.Iden)
        value = _set_optic!!(getindex(object, ix...; kw...), value, optic.child)
    end
    if !isempty(kw)
        setindex!(object, value, ix...; kw...)
        return object
    end
    if object isa AbstractArray
        # Needed while BangBang's `_index_dimension(())` throws (it sums an empty tuple).
        # `isa`, not `isempty`: Mooncake loses inference on `isempty(ix)` here.
        ix = ix isa Tuple{} ? (CartesianIndex(),) : ix
        if _is_read_only(object)
            # Observations write back what they read; thread-safe mode needs `===` storage.
            isequal(object[ix...], value) && return object
            return Accessors.set(object, Accessors.IndexLens(ix), value)
        end
        # BangBang applies slice checks to array-valued scalar writes whose type differs
        # from the eltype; remove this path when its applicability check handles them.
        if ix isa Tuple{Vararg{Union{Integer,CartesianIndex}}} &&
            value isa eltype(object) &&
            BangBang.implements(setindex!, typeof(object))
            object[ix...] = value
            return object
        end
    end
    # Widening converts retained elements unchecked, which can round them.
    return BangBang.setindex!!(object, value, ix...)
end

# Must copy these: `BangBang.implements(setindex!, T)` holds for them, but `setindex!` throws.
_is_read_only(x) = false
_is_read_only(x::AbstractArray) = parent(x) !== x && _is_read_only(parent(x))
# The `AbstractFill` case can move to a FillArrays package extension.
_is_read_only(::Union{AbstractRange,FillArrays.AbstractFill}) = true

assign_or_set!!(lhs::Symbol, rhs, vn) = drop_escape(:($lhs = $rhs))
function assign_or_set!!(lhs::Expr, rhs, vn)
    left_top_sym = get_top_level_symbol(lhs)
    return drop_escape(
        :(
            $left_top_sym = $(DynamicPPL.set_tilde_value!!)(
                __varinfo__, $left_top_sym, $rhs, $vn
            )
        ),
    )
end

"""
    generate_tilde(left, right)

Generate an `observe` expression for data variables and `assume` expression for parameter
variables.
"""
function generate_tilde(left, right)
    isliteral(left) && return generate_tilde_literal(left, right)
    template = if left isa Symbol  # i.e. identity optic
        :($(NoTemplate)())
    else
        get_top_level_symbol(left)
    end

    # Otherwise it is determined by the model or its value,
    # if the LHS represents an observation
    @gensym vn value dist supplied_val

    return quote
        $dist = $right
        $vn = $(make_varname_expression(left))
        # A fixed variable never reaches the assumption checks, which can reject its removals.
        if !($dist isa $(DynamicPPL.Submodel)) && $(DynamicPPL.hasfixed)(__model__, $vn)
            # $left may not be a simple varname, it might be x.a or x[1], in which case we
            # need to use the tilde setter to safely set it.
            $(assign_or_set!!(
                left,
                :($(DynamicPPL._check_fixed_tilde_size)(
                    $(DynamicPPL.getfixed)(__model__, $vn, $dist, $template), $dist, $vn
                )),
                vn,
            ))
        elseif $dist isa $(DynamicPPL.Submodel) || $(DynamicPPL.isassumption(left, vn))
            # A submodel is always evaluated; its bindings are the child's, under its prefix.
            $(generate_input_provenance_check(left, vn))
            $(generate_tilde_assume(left, dist, vn))
        else
            # If `vn` is not in `argnames`, then it's definitely been conditioned on (if
            # it's not in `argnames` and wasn't conditioned on, then `isassumption` would
            # be true).
            # An argument holds its bound values already, unless it was passed absent and
            # they have no storage there; see `prepare_model_argument`.
            # Note that it's important to always make sure that the variable `$supplied_val`
            # is defined (by putting $supplied_val outside the if/else block), otherwise
            # Libtask can trip up with variables that are only defined in one branch. See
            # eg. https://github.com/TuringLang/DynamicPPL.jl/pull/1110 for a discussion of
            # this.
            $supplied_val = if $(DynamicPPL._holds_bindings)(__model__, $vn)
                $(DynamicPPL._observed_argument)($(maybe_view(left)), __model__, $vn, $template)
            else
                $(DynamicPPL.getconditioned)(__model__, $vn, $dist)
            end

            $value, __varinfo__ = $(DynamicPPL.tilde_observe!!)(
                __model__.context,
                $(DynamicPPL.check_tilde_rhs)($dist),
                $supplied_val,
                $vn,
                $template,
                __varinfo__,
            )
            $(assign_or_set!!(left, value, vn))
            $value
        end
    end
end

# The value passed to the model decides what is observed, so `missing` here is the body's.
_observed_argument(value, ::Model, ::VarName, whole) = value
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
    any(ismissing, value) && _throw_observed_missing(model, vn, whole)
    # Densities reject a `Missing` element type even when no entry is `missing`.
    return _nonmissing_eltype(value)
end
# Roles are fixed at construction: an address where the passed value held data is observed,
# so a body that sets it to `missing` (`y[2] = missing` before `y[2] ~ D`) makes this throw.
@noinline function _throw_observed_missing(model::Model, vn::VarName, whole)
    sym = AbstractPPL.getsym(vn)
    node = _node_at(model.bindings.values.conditioned, VarName{sym}())
    if node isa FromArgument
        _check_extent(arguments(model)[sym], model, vn, NoTemplate())
    else
        _check_extent(node, model, vn, whole)
    end
    throw(
        ArgumentError(
            "`$(prefix(model.context, vn))` is observed, since the value passed to the model holds data there, but the body holds `missing` at its tilde-statement",
        ),
    )
end

_nonmissing_eltype(value) = value
# Take `T` from the signature: on Julia 1.12+, Mooncake (to 0.5.74) mistypes a `PiNode` in
# an inlined `nonmissingtype(eltype(x))` and aborts. Remove once Mooncake fixes that.
function _nonmissing_eltype(value::AbstractArray{T}) where {T}
    return convert(AbstractArray{nonmissingtype(T)}, value)
end

const INPUT_PROVENANCE_ACCNAME = :InputProvenance

# The input-provenance extension implements this hook.
check_input_provenance!!(vi::AbstractVarInfo, value, vn::VarName) = vi

# An indexed or property location can be assignable without having a readable value. The
# read is guarded in this function rather than in the model body, because Libtask cannot
# tape a `try` block and a closure over the left-hand side would box it for the whole model.
@noinline function read_input_provenance(f::F, args...) where {F}
    return try
        f(args...)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
end

# A bare symbol is already covered by the `isdefined` guard on the check itself.
generate_input_provenance_read(left::Symbol) = left
function generate_input_provenance_read(left::Expr)
    if Meta.isexpr(left, :ref)
        return :($(DynamicPPL.read_input_provenance)($(Base.maybeview), $(left.args...)))
    elseif Meta.isexpr(left, :.)
        return :($(DynamicPPL.read_input_provenance)($(getproperty), $(left.args...)))
    else
        error("unreachable")
    end
end

generate_input_provenance_check(::Any, ::Any) = nothing
function generate_input_provenance_check(left::Union{Expr,Symbol}, vn)
    @gensym value
    top_symbol = get_top_level_symbol(left)
    # The accumulator guard prevents an extra LHS read during ordinary evaluation.
    return quote
        if $(DynamicPPL.hasacc)(__varinfo__, $(Val(INPUT_PROVENANCE_ACCNAME))) &&
            $(Expr(:isdefined, top_symbol))
            $value = $(generate_input_provenance_read(left))
            __varinfo__ = $(DynamicPPL.check_input_provenance!!)(
                __varinfo__, $value, $(DynamicPPL.prefix)(__model__.context, $vn)
            )
        end
    end
end

function generate_tilde_assume(left, right, vn)
    # HACK: Because the Setfield.jl macro does not support assignment
    # with multiple arguments on the LHS, we need to capture the return-values
    # and then update the LHS variables one by one.
    @gensym value
    expr = if left isa Expr # as opposed to Symbol
        left_top_sym = get_top_level_symbol(left)
        :(
            $left_top_sym = $(DynamicPPL.set_tilde_value!!)(
                __varinfo__, $left_top_sym, $value, $vn
            )
        )
    else
        :($left = $value)
    end
    template = if left isa Symbol  # i.e. identity optic
        :($(NoTemplate)())
    else
        left_top_sym
    end
    @gensym c r v t i
    return quote
        $value, __varinfo__ = $(DynamicPPL.inherit_bindings)(
            ($c, $r, $v, $t, $i) -> $(DynamicPPL.tilde_assume!!)($c, $r, $v, $t, $i),
            __model__,
            $(DynamicPPL.check_tilde_rhs)($right),
            $vn,
            $template,
            __varinfo__,
        )
        $expr
        $value
    end
end

"""
    generate_dot_tilde(left, right)

Generate the expression that replaces `left .~ right` in the model body.
"""
function generate_dot_tilde(left, right)
    @gensym dist left_axes idx
    return quote
        $dist = $(DynamicPPL.check_dot_tilde_rhs)($right)
        $left_axes = axes($left)
        for $idx in Iterators.product($left_axes...)
            $left[$idx...] ~ $dist
        end
    end
end

# Note that we cannot use `MacroTools.isdef` because
# of https://github.com/FluxML/MacroTools.jl/issues/154.
"""
    isfuncdef(expr)

Return `true` if `expr` is any form of function definition, and `false` otherwise.
"""
function isfuncdef(e::Expr)
    return if Meta.isexpr(e, :function)
        # Classic `function f(...)`
        true
    elseif Meta.isexpr(e, :->)
        # Anonymous functions/lambdas, e.g. `do` blocks or `->` defs.
        true
    elseif Meta.isexpr(e, :(=)) && Meta.isexpr(e.args[1], :call)
        # Short function defs, e.g. `f(args...) = ...`.
        true
    else
        false
    end
end

"""
    replace_returns(expr)

Return `Expr` with all `return ...` statements replaced with
`return ..., DynamicPPL.return_values(__varinfo__)`.

Note that this method will _not_ replace `return` statements within function
definitions. This is checked using [`isfuncdef`](@ref).
"""
replace_returns(e) = e
function replace_returns(e::Expr)
    isfuncdef(e) && return e

    if Meta.isexpr(e, :return)
        # We capture the original return-value in `retval` and return
        # a `Tuple{typeof(retval),typeof(__varinfo__)}`.
        # If we don't capture the return-value separately, cases such as
        # `return x = 1` will result in `(x = 1, __varinfo__)` which will
        # mistakenly attempt to construct a `NamedTuple` (which fails on Julia 1.3
        # and is not our intent).
        @gensym retval
        return quote
            $retval = $(map(replace_returns, e.args)...)
            return $retval, __varinfo__
        end
    end

    return Expr(e.head, map(replace_returns, e.args)...)
end

# If it's just a symbol, e.g. `f(x) = 1`, then we make it `f(x) = return 1`.
add_return_to_last_statment(body) = Expr(:return, body)
function add_return_to_last_statment(body::Expr)
    # If the last statement is a return-statement, we don't do anything.
    # Otherwise we replace the last statement with a `return` statement.
    Meta.isexpr(body.args[end], :return) && return body
    # We need to copy the arguments since we are modifying them.
    new_args = copy(body.args)
    new_args[end] = Expr(:return, body.args[end])
    return Expr(body.head, new_args...)
end

hasmissing(::Type) = false
hasmissing(::Type{>:Missing}) = true
hasmissing(::Type{<:AbstractArray{TA}}) where {TA} = hasmissing(TA)
hasmissing(::Type{Union{}}) = false # issue #368

# Whether values of type `T` may hold `missing` anywhere inside, or `nothing` if a
# non-concrete element or field type leaves it to the values. A model copies its own
# arguments when it is evaluated; a deep or cyclic type counts as holding `missing`.
function _missing_in_type(T, depth)
    hasmissing(T) && return true
    T <: Union{Type,Model,Number} && return false
    isconcretetype(T) || return nothing
    depth > 8 && return true
    T <: AbstractArray && return _missing_in_type(eltype(T), depth + 1)
    decided = map(F -> _missing_in_type(F, depth + 1), fieldtypes(T))
    true in decided && return true
    return nothing in decided ? nothing : false
end
@generated _missing_in_type(::Type{T}) where {T} = _missing_in_type(T, 0)

# Whether `x` may hold `missing` anywhere inside, so that draws must go into a copy of it.
# Only values whose type leaves it open are inspected; a deep structure counts as holding
# `missing`, which costs only a copy.
function holdsmissing(x, depth=0)
    decided = _missing_in_type(typeof(x))
    decided === nothing || return decided
    depth > 8 && return true
    x isa AbstractArray &&
        return any(i -> isassigned(x, i) && holdsmissing(x[i], depth + 1), eachindex(x))
    n = fieldcount(typeof(x))
    return any(i -> isdefined(x, i) && holdsmissing(getfield(x, i), depth + 1), 1:n)
end

"""
    TypeWrap{T}

A wrapper type used internally to make expressions such as `::Type{TV}` in the model arguments
not ending up as a `DataType`.
"""
struct TypeWrap{T} end

function arg_type_is_type(e)
    return Meta.isexpr(e, :curly) && length(e.args) > 1 && e.args[1] === :Type
end

# The evaluator is always passed every argument, and a positional splat as one tuple.
function evaluator_arg(arg)
    name, type, is_splat, _ = MacroTools.splitarg(arg)
    type = is_splat && type !== :Any ? :(Tuple{Vararg{$type}}) : type
    return MacroTools.combinearg(name, type, false, nothing)
end

# A keyword splat is stored as one argument, its `NamedTuple`, so that bindings can address it.
function splitarg_to_expr((arg_name, arg_type, is_splat, default))
    return is_splat ? :($arg_name = $(Base.values)($arg_name)) : arg_name
end

"""
    transform_args(args)

Return transformed `args` used in both the model constructor and evaluator.

Specifically, this replaces expressions of the form `::Type{TV}=Vector{Float64}`
with `::TypeWrap{TV}=TypeWrap{Vector{Float64}}()` to avoid introducing `DataType`.
"""
function transform_args(args)
    splitargs = map(args) do arg
        arg_name, arg_type, is_splat, default = MacroTools.splitarg(arg)
        return if arg_type_is_type(arg_type)
            arg_name, :($TypeWrap{$(arg_type.args[2])}), is_splat, :($TypeWrap{$default}())
        else
            arg_name, arg_type, is_splat, default
        end
    end
    return map(Base.splat(MacroTools.combinearg), splitargs)
end

function namedtuple_from_splitargs(splitargs)
    names = map(first, splitargs)
    return :((; $(names...)))
end

"""
    build_output(modeldef, linenumbernode, lhs_roots)

Builds the output expression.

`lhs_roots` holds the root symbols of the left-hand sides of the model's tilde-statements.
"""
function build_output(modeldef, linenumbernode, lhs_roots)
    args = transform_args(modeldef[:args])
    kwargs = transform_args(modeldef[:kwargs])

    # Need to update `args` and `kwargs` since we might have added `TypeWrap` to the types.
    modeldef[:args] = args
    modeldef[:kwargs] = kwargs

    ## Build the anonymous evaluator from the user-provided model definition.
    evaluatordef = copy(modeldef)

    # Add the internal arguments to the user-specified arguments (positional + keywords).
    evaluatordef[:args] = vcat(
        [:(__model__::$(DynamicPPL.Model)), :(__varinfo__::$(DynamicPPL.AbstractVarInfo))],
        map(evaluator_arg, args),
    )
    # The evaluator takes a keyword splat as one keyword; the body still sees `Base.Pairs`.
    kwsplats = [arg.args[1] for arg in kwargs if Meta.isexpr(arg, :...)]
    evaluatordef[:kwargs] = [Meta.isexpr(arg, :...) ? arg.args[1] : arg for arg in kwargs]

    # Replace the user-provided function body with the version created by DynamicPPL.
    # We use `MacroTools.@q begin ... end` instead of regular `quote ... end` to ensure
    # that no new `LineNumberNode`s are added apart from the reference `linenumbernode`
    # to the call site.
    # NOTE: We need to replace statements of the form `return ...` with
    # `return (..., __varinfo__)` to ensure that the second
    # element in the returned value is always the most up-to-date `__varinfo__`.
    # See the docstrings of `replace_returns` for more info.
    evaluatordef[:body] = MacroTools.@q begin
        $(linenumbernode)
        $(map(n -> :($n = $(Base.pairs)($n)), kwsplats)...)
        $(replace_returns(add_return_to_last_statment(modeldef[:body])))
    end

    ## Build the model function.

    # Obtain or generate the name of the model to support functors:
    # https://github.com/TuringLang/DynamicPPL.jl/issues/367
    if MacroTools.@capture(modeldef[:name], ::T_)
        name = gensym(:f)
        modeldef[:name] = Expr(:(::), name, T)
    elseif MacroTools.@capture(modeldef[:name], (name_::_ | name_))
    else
        throw(ArgumentError("unsupported format of model function"))
    end

    args_split = map(MacroTools.splitarg, args)
    kwargs_split = map(MacroTools.splitarg, kwargs)
    args_nt = namedtuple_from_splitargs(args_split)
    kwargs_inclusion = map(splitarg_to_expr, kwargs_split)
    # Arguments on the left of `~` are observations; the others are covariates.
    # Only observations get markers, are copied before the body and accept bindings,
    # so the set is fixed here, at expansion, and stored in the model's type.
    args_on_lhs = Tuple(intersect(map(first, vcat(args_split, kwargs_split)), lhs_roots))

    # Update the function body of the user-specified model.
    # We use `MacroTools.@q begin ... end` instead of regular `quote ... end` to ensure
    # that no new `LineNumberNode`s are added apart from the reference `linenumbernode`
    # to the call site
    modeldef[:body] = MacroTools.@q begin
        $(linenumbernode)
        return $(DynamicPPL.Model){false}(
            $name, $args_nt, (; $(kwargs_inclusion...)); args_on_lhs=$(Val(args_on_lhs))
        )
    end

    return MacroTools.@q begin
        $(MacroTools.combinedef(evaluatordef))
        $(Base).@__doc__ $(MacroTools.combinedef(modeldef))
    end
end

function warn_empty(body)
    if all(l -> isa(l, LineNumberNode), body.args)
        @warn("Model definition seems empty, still continue.")
    end
    return nothing
end

"""
    convert_model_argument(param_eltype, model_argument)

Convert `model_argument` to the correct type, given the element type of the parameters being
used to evaluate the model. This function potentially also deep-copies `model_argument` if it
contains `missing` values.
"""
function convert_model_argument(param_eltype, model_argument)
    T = typeof(model_argument)
    # If the argument contains missing data, then we potentially need to deepcopy it. This
    # is because the argument may be e.g. a vector of missings, and evaluating a
    # tilde-statement like x[1] ~ Normal() would set x[1] = some_not_missing_value, thus
    # mutating x. If you then run the model again with the same argument, x[1] would no
    # longer be missing.
    return if holdsmissing(model_argument)
        # It is possible that we could skip the deepcopy, if the argument has to be promoted
        # anyway. For example, if we are running with ForwardDiff and the argument is a
        # Vector{Union{Missing, Float64}}, then we will convert it to a
        # Vector{Union{Missing, ForwardDiff.Dual{...}}} anyway, which will avoid mutating
        # the original argument. We can check for this by first converting and then only
        # deepcopying if the converted value aliases the original.
        # Note that indiscriminately deepcopying can not only lead to reduced performance,
        # but sometimes also incorrect behaviour with ReverseDiff.jl, because ReverseDiff
        # expects to be able to track array mutations. See e.g.
        # https://github.com/TuringLang/DynamicPPL.jl/pull/1015#issuecomment-3166011534
        converted_argument = convert(
            promote_model_type_argument(param_eltype, T), model_argument
        )
        if converted_argument === model_argument
            deepcopy(model_argument)
        else
            converted_argument
        end
    else
        model_argument
    end
end
# These methods handle arguments that are types rather than values.
function convert_model_argument(param_eltype, t::Type{<:Union{Real,AbstractArray}})
    return promote_model_type_argument(param_eltype, t)
end
function convert_model_argument(param_eltype, ::TypeWrap{T}) where {T}
    return TypeWrap{promote_model_type_argument(param_eltype, T)}()
end
# If the parameter element type is `Any`, then we don't need to do any conversion (but we
# might need to deepcopy).
function convert_model_argument(::Type{Any}, model_argument::T) where {T}
    return holdsmissing(model_argument) ? deepcopy(model_argument) : model_argument
end
# Extra methods to avoid method ambiguity.
convert_model_argument(::Type{Any}, t::Type{<:Union{Real,AbstractArray}}) = t
convert_model_argument(::Type{Any}, t::TypeWrap{T}) where {T} = t
# A model must not mutate its arguments, so a covariate is passed uncopied; a type argument
# still takes the parameters' element type.
convert_covariate(param_eltype, value) = value
function convert_covariate(param_eltype, t::Union{Type,TypeWrap})
    return convert_model_argument(param_eltype, t)
end

"""
    promote_model_type_argument(param_eltype, ::Type{T}) where {T}
    promote_model_type_argument(param_eltype, ::TypeWrap{T}) where {T}

For arguments to a model that are types rather than values, promote the type `T` to
match the element type of the parameters being used to evaluate the model.
"""
promote_model_type_argument(_, ::Type{T}) where {T} = T
function promote_model_type_argument(param_eltype, ::Type{T}) where {T<:Real}
    # TODO(penelopeysm): This actually might still be over-aggressive. For example, if
    # `param_eltype` is `Float32` and `T` is `Vector{Int}`, then (after going through the
    # Array method) we will promote to `Vector{Float64}`, which seems unnecessary. However,
    # there's no way to actually check if `T` is the type of something that will later be
    # assigned to, so this is 'safe'.
    return Base.promote_type(param_eltype, T)
end
# NOTE(penelopeysm): This doesn't work with other types of AbstractArray. To get around
# that, one could in principle use ArrayInterface.promote_eltype. However, it doesn't seem
# like there is (1) demand for that; and (2) sufficiently strong adoption of ArrayInterface
# to make that worth adding as a dependency.
function promote_model_type_argument(param_eltype, ::Type{Array{T,N}}) where {T,N}
    promoted_eltype = promote_model_type_argument(param_eltype, T)
    return Array{promoted_eltype,N}
end
