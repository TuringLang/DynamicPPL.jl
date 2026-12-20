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

Generate the body of the main evaluation function from expression `expr` and arguments
`args`.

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

# An argument passed absent takes storage for its entry bindings from the body's value `root`.
function _check_binding_storage(model::Model, vn::VarName, root)
    _isabsent(root) && _isargument(model, vn) || return nothing
    (; conditioned, fixed) = model.bindings.values
    overlaps(conditioned, vn) || overlaps(fixed, vn) || return nothing
    absolute = k -> prefix(model.context, k)
    AbstractPPL.getoptic(vn) isa AbstractPPL.Iden ||
        return _check_storage(root, vn, absolute)
    # A whole binding needs no storage, and the tilde-statement reports an observed `missing`.
    _node_at(conditioned, vn) isa VarNamedTuples._PartialNode ||
        _node_at(fixed, vn) isa VarNamedTuples._PartialNode ||
        return nothing
    throw(
        ArgumentError(
            "`$(prefix(model.context, vn))` is `$(repr(root))` at its tilde-statement, so it has no storage for its bound entries; allocate it in the model body, or pass storage with `missing` entries",
        ),
    )
end

function set_tilde_value!!(::AbstractVarInfo, object, value, vn::VarName)
    _check_storage(object, vn)
    return _set_optic!!(object, value, AbstractPPL.getoptic(vn))
end
function _check_storage(object, vn::VarName, absolute=identity)
    _isabsent(object) &&
        !(AbstractPPL.getoptic(vn) isa AbstractPPL.Iden) &&
        throw(
            ArgumentError(
                "`$(absolute(vn))`: `$(absolute(VarName{AbstractPPL.getsym(vn)}()))` is `$(repr(object))`, so it has no storage for this element or field; pass storage with `missing` entries, or allocate it in the model body",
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
        # BangBang (to 0.4.9) widens by an array's type, not its eltype, at a range: widen
        # here and leave the write to `setindex!!`, which `SubsamplingShape` extends.
        if !(ix isa Tuple{Vararg{Union{Integer,CartesianIndex}}}) &&
            value isa AbstractArray &&
            eltype(object) <: Union{Missing,Number} &&
            BangBang.implements(setindex!, typeof(object))
            T = promote_type(eltype(object), eltype(value))
            T <: eltype(object) || (object = copy!(similar(object, T), object))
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

    # The body's value of an argument at the root of `left`; a local may be undefined here.
    root = if left isa Symbol
        :($(DynamicPPL._isargument)(__model__, $vn) ? $left : nothing)
    else
        template
    end
    return quote
        $dist = $right
        $vn = $(make_varname_expression(left))
        $(DynamicPPL._check_binding_storage)(__model__, $vn, $root)
        # A fixed variable never reaches the assumption checks, which can reject its removals.
        if !($dist isa $(DynamicPPL.Submodel)) && $(DynamicPPL.hasfixed)(__model__, $vn)
            # $left may not be a simple varname, it might be x.a or x[1], in which case we
            # need to use the tilde setter to safely set it.
            $(assign_or_set!!(
                left, :($(DynamicPPL.getfixed)(__model__, $vn, $dist, $root)), vn
            ))
        elseif $dist isa $(DynamicPPL.Submodel) || $(DynamicPPL.isassumption(left, vn))
            # A submodel is always evaluated; its bindings are the child's, under its prefix.
            $(generate_input_provenance_check(left, vn))
            $(generate_tilde_assume(left, dist, vn, root))
        else
            # `vn` is conditioned. An argument already holds its bound values unless it was
            # passed absent and is not bound whole; see `prepare_model_argument`.
            # Note that it's important to always make sure that the variable `$supplied_val`
            # is defined (by putting $supplied_val outside the if/else block), otherwise
            # Libtask can trip up with variables that are only defined in one branch. See
            # eg. https://github.com/TuringLang/DynamicPPL.jl/pull/1110 for a discussion of
            # this.
            $supplied_val = if $(DynamicPPL._holds_bindings)(__model__, $vn)
                $(DynamicPPL._observed_argument)($(maybe_view(left)), __model__, $vn, $root)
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

function generate_tilde_assume(left, right, vn, root)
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
            # Not `tilde_assume!!` itself; see `inherit_bindings`.
            ($c, $r, $v, $t, $i) -> $(DynamicPPL.tilde_assume!!)($c, $r, $v, $t, $i),
            __model__,
            $(DynamicPPL.check_tilde_rhs)($right),
            $vn,
            $template,
            $root,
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

# Types and values nested deeper than this, or cyclic, count as holding `missing`, which
# costs only a copy.
const MISSING_SEARCH_DEPTH = 8

# Whether values of type `T` may hold `missing` or an `M` anywhere inside, or `nothing` if a
# non-concrete element or field type leaves it to the values. A model copies its own
# arguments when it is evaluated.
function _missing_in_type(T, depth, M)
    (hasmissing(T) || T >: M) && return true
    T <: Union{Type,Model,Number} && return false
    isconcretetype(T) || return nothing
    depth > MISSING_SEARCH_DEPTH && return true
    T <: AbstractArray && return _missing_in_type(eltype(T), depth + 1, M)
    decided = map(F -> _missing_in_type(F, depth + 1, M), fieldtypes(T))
    true in decided && return true
    return nothing in decided ? nothing : false
end
@generated function _missing_in_type(::Type{T}, ::Type{M}=Missing) where {T,M}
    return _missing_in_type(T, 0, M)
end

# Whether `x` may hold `missing` anywhere inside, so that draws must go into a copy of it.
# Only values whose type leaves it open are inspected.
function holdsmissing(x, depth=0)
    decided = _missing_in_type(typeof(x))
    decided === nothing || return decided
    depth > MISSING_SEARCH_DEPTH && return true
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
            _own_copy(model_argument)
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
    return holdsmissing(model_argument) ? _own_copy(model_argument) : model_argument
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
