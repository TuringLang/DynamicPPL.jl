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
       but `x[1]` was `missing` when evaluation started or is `missing` at the tilde.

A non-empty array, tuple or `NamedTuple` whose entries are all `missing` counts as `missing`,
unless `condition` binds any of it.

When `expr` is not an expression or symbol (i.e., a literal), this expands to `false`.

If `vn` is specified, it will be assumed to refer to a expression which evaluates to a
`VarName`, and this will be used in the subsequent checks. If `vn` is not specified,
`(@varname \$expr)` will be used in its place.
"""
function isassumption(expr::Union{Expr,Symbol}, vn=make_varname_expression(expr))
    return quote
        if $(DynamicPPL.inargnames)($vn, __model__) &&
            !$(DynamicPPL.inmissings)($vn, __model__)
            $(DynamicPPL.isdeconditioned)(
                __model__, $(DynamicPPL.prefix)(__model__.context, $vn)
            ) || $(DynamicPPL._missing_at_entry)(__model__, $vn, $(maybe_view(expr)))
        elseif $(DynamicPPL.inargnames)($vn, __model__)
            !$(DynamicPPL.isconditioned_argument)(
                __model__, $(DynamicPPL.prefix)(__model__.context, $vn)
            )
        else
            !$(DynamicPPL.hasconditioned)(
                __model__, $(DynamicPPL.prefix)(__model__.context, $vn)
            )
        end
    end
end

# Evaluation writes draws into a copy of an argument that can hold `missing`, so `model.args`
# holds it as evaluation found it: an earlier draw does not change the role of an argument
# tilde, and a write in the body changes it only by leaving `missing` on the left.
function _missing_at_entry(model::Model, vn::VarName, live)
    # A live `missing` is drawn even where the argument held a value at entry. Users must
    # not shadow an argument with a tilde variable: bindings still address the argument.
    live === missing && return true
    arg = arguments(model)[AbstractPPL.getsym(vn)]
    arg isa AbstractArray && _missing_in_type(typeof(arg)) === false && return false
    entry = _entry_value(arg, AbstractPPL.concretize(AbstractPPL.getoptic(vn), arg))
    # `nothing`: the body extended the argument beyond what it held at entry.
    entry === nothing && return false
    return _allmissing(entry) &&
           !overlaps(model.bindings.observed, prefix(model.context, vn))
end
# A non-empty container whose entries are all `missing` is `missing` as a whole. The type
# check avoids reading arrays that cannot hold `missing`, whose entries may be unassigned.
_allmissing(x) = x === missing
function _allmissing(x::Union{AbstractArray,Tuple,NamedTuple})
    return _missing_in_type(typeof(x)) !== false && !isempty(x) && all(_allmissing, x)
end
# `optic(x)` without copying a slice, or `nothing` if `x` has no such position.
_entry_value(x, ::AbstractPPL.Iden) = x
function _entry_value(x, optic::AbstractPPL.Property{S}) where {S}
    return hasproperty(x, S) ? _entry_value(getproperty(x, S), optic.child) : nothing
end
function _entry_value(x, optic::AbstractPPL.Index)
    (; ix, kw, child) = optic
    if x isa Union{AbstractArray,Tuple} && isempty(kw)
        return if checkbounds(Bool, x isa Tuple ? keys(x) : x, ix...)
            _entry_value(Base.maybeview(x, ix...), child)
        else
            nothing
        end
    end
    here = AbstractPPL.Index(ix, kw, AbstractPPL.Iden())
    return AbstractPPL.canview(here, x) ? _entry_value(here(x), child) : nothing
end

# failsafe: a literal is never an assumption
isassumption(expr, vn) = :(false)
isassumption(expr) = :(false)

isfixed(expr, vn) = false
function isfixed(::Union{Symbol,Expr}, vn)
    return quote
        if $(DynamicPPL.inargnames)($vn, __model__)
            $(DynamicPPL.isfixed_argument)(
                __model__, $(DynamicPPL.prefix)(__model__.context, $vn)
            )
        else
            $(DynamicPPL.hasfixed)(__model__, $(DynamicPPL.prefix)(__model__.context, $vn))
        end
    end
end

# The argument supplies whatever its binding leaves unbound, so only a complete binding binds
# it; a local record bound field by field is instead the whole record.
function isfixed_argument(model::Model, vn::VarName)
    _check_complete(model.bindings.fixed, vn)
    return hasfixed(model, vn)
end
function isconditioned_argument(model::Model, vn::VarName)
    _check_complete(model.bindings.observed, vn)
    return hasconditioned(model, vn)
end
function _check_complete(values::VarNamedTuple, vn::VarName)
    node = _node_at(values, vn)
    node === nothing || _iscomplete(node) || throw(_partly_bound(vn))
    return nothing
end
function _partly_bound(vn::VarName)
    return ArgumentError(
        "`$vn` is partly bound: one tilde-statement cannot mix bound and latent positions"
    )
end

hasconditioned(model::Model, vn::VarName) = _hasbinding(model.bindings.observed, vn)
getconditioned(model::Model, vn::VarName) = _bound_value(model.bindings.observed[vn])
hasfixed(model::Model, vn::VarName) = _hasbinding(model.bindings.fixed, vn)
getfixed(model::Model, vn::VarName) = _bound_value(model.bindings.fixed[vn])

# A record bound field by field is stored as a namespace; the tilde needs the record.
_bound_value(value) = value
_bound_value(value::VarNamedTuple) = map(_bound_value, NamedTuple(value))
_bound_value(value::AbstractArray{<:Number}) = value
_bound_value(value::AbstractArray) = map(_bound_value, value)

_hasbinding(::VarNamedTuple{()}, ::VarName) = false
function _hasbinding(values::VarNamedTuple, vn::VarName)
    haskey(values, vn) && return true
    overlaps(values, vn) && throw(_partly_bound(vn))
    return false
end

"""
    isdeconditioned(model::Model, vn)

Return `true` if `decondition` has removed the argument observation at `vn` and no later
`condition` has bound it again.
"""
function isdeconditioned(model::Model, vn::VarName)
    (; observed, deconditioned) = model.bindings
    if any(m -> _covers(m, vn), deconditioned)
        node = _node_at(observed, vn)
        node === nothing && return true
        _iscomplete(node) || throw(_partly_bound(vn))
        return false
    end
    incomplete(m) = !_iscomplete(_node_at(observed, m))
    any(m -> _reaches(m, vn) && any(incomplete, _marked_below(m, vn)), deconditioned) &&
        throw(
            ArgumentError(
                "`$vn` is partly deconditioned: one tilde-statement cannot mix observed and latent positions",
            ),
        )
    return false
end

# A record bound field by field or a growable array has no known extent, so it is never
# complete: the argument may hold positions it lacks.
_iscomplete(node) = node !== nothing && VarNamedTuples._covers(node, AbstractPPL.Iden())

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
    lhs_roots = tilde_lhs_roots!(Symbol[], mod, modeldef[:body])

    # Generate main body
    modeldef[:body] = generate_mainbody(mod, modeldef[:body], warn, true)

    return build_output(modeldef, linenumbernode, lhs_roots)
end

"""
    tilde_lhs_roots!(roots, mod, expr)

Push the root symbol of the left-hand side of every `~` and `.~` in `expr` onto `roots`.
"""
tilde_lhs_roots!(roots, mod, expr) = roots
function tilde_lhs_roots!(roots, mod, expr::Expr)
    if Meta.isexpr(expr, :macrocall)
        return tilde_lhs_roots!(roots, mod, macroexpand(mod, expr; recursive=true))
    end
    args = something(getargs_tilde(expr), getargs_dottilde(expr), Some(nothing))
    if args !== nothing
        root = first(args)
        while Meta.isexpr(root, :ref) || Meta.isexpr(root, :.)
            root = root.args[1]
        end
        root isa Symbol && push!(roots, root)
    end
    foreach(arg -> tilde_lhs_roots!(roots, mod, arg), expr.args)
    return roots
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

Generate the body of the main evaluation function from expression `expr` and arguments
`args`.

If `warn` is true, a warning is displayed if internal variables are used in the model
definition.
"""
generate_mainbody(mod, expr, warn, warn_threads) =
    generate_mainbody!(mod, Symbol[], expr, warn, warn_threads)

generate_mainbody!(mod, found, x, warn, warn_threads) = x
function generate_mainbody!(mod, found, sym::Symbol, warn, warn_threads)
    if warn && sym in INTERNALNAMES && sym ∉ found
        @warn "you are using the internal variable `$sym`"
        push!(found, sym)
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
        return Base.remove_linenums!(
            generate_tilde(
                generate_mainbody!(mod, found, L, warn, warn_threads),
                generate_mainbody!(mod, found, R, warn, warn_threads),
            ),
        )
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
    object === missing &&
        !(AbstractPPL.getoptic(vn) isa AbstractPPL.Iden) &&
        throw(
            ArgumentError(
                "`$vn`: `$(AbstractPPL.getsym(vn))` is `missing`, so it has no storage for this element or field; pass storage with `missing` entries, or allocate it in the model body",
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
        if !($dist isa $(DynamicPPL.Submodel)) && $(DynamicPPL.isfixed(left, vn))
            # $left may not be a simple varname, it might be x.a or x[1], in which case we
            # need to use the tilde setter to safely set it.
            $(assign_or_set!!(
                left,
                :($(DynamicPPL._check_fixed_tilde_size)(
                    $(DynamicPPL.getfixed)(
                        __model__, $(DynamicPPL.prefix)(__model__.context, $vn)
                    ),
                    $dist,
                    $vn,
                )),
                vn,
            ))
        elseif $dist isa $(DynamicPPL.Submodel) || $(DynamicPPL.isassumption(left, vn))
            # A submodel is always evaluated; its bindings are the child's, under its prefix.
            $(generate_input_provenance_check(left, vn))
            $(generate_tilde_assume(
                left, :($(DynamicPPL.inherit_bindings)(__model__, $dist, $vn)), vn
            ))
        else
            # If `vn` is not in `argnames`, then it's definitely been conditioned on (if
            # it's not in `argnames` and wasn't conditioned on, then `isassumption` would
            # be true). An argument holds its bound values already; see
            # `prepare_model_argument`.
            # Note that it's important to always make sure that the variable `$supplied_val`
            # is defined (by putting $supplied_val outside the if/else block), otherwise
            # Libtask can trip up with variables that are only defined in one branch. See
            # eg. https://github.com/TuringLang/DynamicPPL.jl/pull/1110 for a discussion of
            # this.
            $supplied_val =
                if $(DynamicPPL.inargnames)($vn, __model__) &&
                    !$(DynamicPPL.inmissings)($vn, __model__)
                    $(DynamicPPL._observed_argument)($(maybe_view(left)), __model__, $vn)
                else
                    $(DynamicPPL.getconditioned)(
                        __model__, $(DynamicPPL.prefix)(__model__.context, $vn)
                    )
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

# A container that is not all `missing` is observed whole: no entry of it is imputed.
_observed_argument(value, ::Model, ::VarName) = value
function _observed_argument(value::Base.Pairs, model::Model, vn::VarName)
    return _observed_argument(values(value), model, vn)
end
function _observed_argument(
    value::Union{AbstractArray{>:Missing},Tuple,NamedTuple}, model::Model, vn::VarName
)
    any(ismissing, value) && throw(
        ArgumentError(
            "`$(prefix(model.context, vn))`: a tilde-statement over a whole container cannot impute `missing` argument entries; write one tilde-statement per imputed entry, or `decondition` the whole argument",
        ),
    )
    return _nonmissing(value)
end
# Densities reject a `Missing` element type even when no entry is `missing`.
_nonmissing(value) = value
function _nonmissing(value::AbstractArray)
    return convert(AbstractArray{nonmissingtype(eltype(value))}, value)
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
    return quote
        $value, __varinfo__ = $(DynamicPPL.tilde_assume!!)(
            __model__.context,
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
    T <: Union{Type,Model} && return false
    isconcretetype(T) || return nothing
    depth > 8 && return true
    T <: AbstractArray && return _missing_in_type(eltype(T), depth + 1)
    decided = map(F -> _missing_in_type(F, depth + 1), fieldtypes(T))
    return if any(isequal(true), decided)
        true
    elseif any(isnothing, decided)
        nothing
    else
        false
    end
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

# A keyword splat is stored as one argument, its `NamedTuple`, so that bindings can address it.
function splitarg_to_expr((arg_name, arg_type, is_splat, default))
    return is_splat ? :($arg_name = $(Base.values)($arg_name)) : arg_name
end

# The evaluator is always passed every argument, and a positional splat as one tuple.
function evaluator_arg(arg)
    name, type, is_splat, _ = MacroTools.splitarg(arg)
    type = is_splat && type !== :Any ? :(Tuple{Vararg{$type}}) : type
    return MacroTools.combinearg(name, type, false, nothing)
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
    names_expr = Expr(:tuple, map(QuoteNode, names)...)
    vals = Expr(:tuple, map(first, splitargs)...)
    return :(NamedTuple{$names_expr}($vals))
end

"""
    build_output(modeldef, linenumbernode)

Builds the output expression.
"""
function build_output(modeldef, linenumbernode, lhs_roots=Symbol[])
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
    kwargs_split = map(MacroTools.splitarg, kwargs)
    kwsplats = [name for (name, _, is_splat, _) in kwargs_split if is_splat]
    evaluatordef[:kwargs] = [s[3] ? s[1] : arg for (arg, s) in zip(kwargs, kwargs_split)]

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
    args_nt = namedtuple_from_splitargs(args_split)
    kwargs_inclusion = map(splitarg_to_expr, kwargs_split)
    arg_names = vcat(map(first, args_split), map(first, kwargs_split))
    args_on_lhs = Tuple(unique(filter(in(lhs_roots), arg_names)))

    # Update the function body of the user-specified model.
    # We use `MacroTools.@q begin ... end` instead of regular `quote ... end` to ensure
    # that no new `LineNumberNode`s are added apart from the reference `linenumbernode`
    # to the call site
    modeldef[:body] = MacroTools.@q begin
        $(linenumbernode)
        return $(DynamicPPL.Model){false}(
            $name,
            $args_nt,
            (; $(kwargs_inclusion...)),
            $(DynamicPPL.DefaultContext)();
            args_on_lhs=$(Val(args_on_lhs)),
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
# A covariate is only read, so it is passed as given; a type argument still takes the
# parameters' element type.
convert_covariate(param_eltype, value) = value
function convert_covariate(param_eltype, t::Union{Type,TypeWrap})
    return convert_model_argument(param_eltype, t)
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
