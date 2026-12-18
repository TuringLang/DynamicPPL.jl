"""
    struct Model{F,argnames,defaultnames,args_on_lhs,Targs,Tdefaults,Ctx<:AbstractContext,Threaded,B}
        f::F
        args::NamedTuple{argnames,Targs}
        defaults::NamedTuple{defaultnames,Tdefaults}
        context::Ctx=DefaultContext()
        bindings::B
    end

A `Model` struct with model evaluation function of type `F`, arguments of names `argnames`
types `Targs`, default arguments of names `defaultnames` with types `Tdefaults`, and
evaluation context of type `Ctx`.

Here `argnames`, `defaultargnames`, and `args_on_lhs` are tuples of symbols, e.g. `(:a, :b)`.
`context` is by default `DefaultContext()`.

`args_on_lhs` names the arguments that occur on the left-hand side of `~`; they are observed
unless their value is `missing`, a non-empty container of `missing` entries, or an empty
splat.

`bindings` holds the model's conditioned and fixed values; see [`condition`](@ref) and
[`fix`](@ref).

The `Threaded` type parameter indicates whether the model requires threadsafe evaluation
(i.e., whether the model contains statements which modify the internal VarInfo that are
executed in parallel). By default, this is set to `false`.

The default arguments are used internally when constructing instances of the same model with
different arguments.

!!! note "Why keep `Model.f`?"
    Local models can capture variables from the enclosing function:

    ```julia
    function run_analysis(offset)
        @model function demo()
            x ~ Normal(offset, 1)
            return x
        end
        return demo()
    end
    ```

    `run_analysis(1)` and `run_analysis(2)` have the same evaluator type `F` but capture different
    offsets. The field `f` holds these values; the type alone cannot.

    Defining `(model::Model)(...)` or extending a global `get_evaluator` inside `run_analysis`
    requires a global method definition, which Julia rejects there. Using `eval` installs
    the method, but world age prevents the running `run_analysis` from calling it directly.
    We'd need a bridge such as `invokelatest` and separate storage for captures. Keeping `f`
    avoids both.
"""
struct Model{
    F,argnames,defaultnames,args_on_lhs,Targs,Tdefaults,Ctx<:AbstractContext,Threaded,B
} <: AbstractProbabilisticProgram
    f::F
    args::NamedTuple{argnames,Targs}
    defaults::NamedTuple{defaultnames,Tdefaults}
    context::Ctx
    bindings::B

    function Model{Threaded,args_on_lhs}(
        f::F,
        args::NamedTuple{argnames,Targs},
        defaults::NamedTuple{defaultnames,Tdefaults},
        context::Ctx,
        bindings::B,
    ) where {args_on_lhs,F,argnames,Targs,defaultnames,Tdefaults,Ctx,Threaded,B}
        Threaded isa Bool || throw(ArgumentError("`Threaded` must be a `Bool`"))
        _check_context(context)
        return new{F,argnames,defaultnames,args_on_lhs,Targs,Tdefaults,Ctx,Threaded,B}(
            f, args, defaults, context, bindings
        )
    end
end

# A model's context must not hold a `CondFixContext`: evaluation would ignore its values.
_check_context(::AbstractContext) = nothing
_check_context(context::AbstractParentContext) = _check_context(childcontext(context))
function _check_context(::CondFixContext)
    throw(
        ArgumentError(
            "a model's context cannot hold a `CondFixContext`; use `condition` or `fix` on the model instead",
        ),
    )
end

"""
    Model{Threaded}(f, args::NamedTuple, defaults::NamedTuple, context=DefaultContext(); args_on_lhs)

Create a model with evaluation function `f`, positional arguments `args` and keyword
arguments `defaults`.

`args_on_lhs` names the arguments that `f` places on the left-hand side of `~`, as a tuple of
symbols or a `Val` of one. It has no default: an evaluator rebuilt without it would treat its
observations as latent.
"""
function Model{Threaded}(
    f,
    args::NamedTuple,
    defaults::NamedTuple,
    context::AbstractContext=DefaultContext();
    args_on_lhs,
) where {Threaded}
    lhs = args_on_lhs isa Val ? args_on_lhs : Val(Tuple(args_on_lhs))
    return _model(Val(Threaded), lhs, f, args, defaults, context)
end
function _model(::Val{T}, ::Val{lhs}, f, args, defaults, context) where {T,lhs}
    for name in lhs
        name in keys(args) ||
            name in keys(defaults) ||
            throw(
                ArgumentError("`$name` in `args_on_lhs` is not an argument or keyword name")
            )
    end
    model = Model{T,lhs}(f, args, defaults, context, NO_BINDINGS)
    return _with_role(model, Condition, _argument_observations(model), VarNamedTuple())
end

"""
    requires_threadsafe(model::Model)

Return whether `model` has been marked as needing threadsafe evaluation (using
`setthreadsafe`).
"""
function requires_threadsafe(
    ::Model{F,A,D,M,Ta,Td,Ctx,Threaded}
) where {F,A,D,M,Ta,Td,Ctx,Threaded}
    return Threaded
end

args_on_lhs(::Model{F,A,D,L}) where {F,A,D,L} = L

# Rebuild `model` with new bindings or context; arguments stay as they are.
function _rebuild(model::Model; context=model.context, bindings=model.bindings)
    return Model{requires_threadsafe(model),args_on_lhs(model)}(
        model.f, model.args, model.defaults, context, bindings
    )
end

"""
    contextualize(model::Model, context::AbstractContext)

Return a new `Model` with the same evaluation function and other arguments, but
with its underlying context set to `context`. The model's bindings move to the prefix that
`context` gives.
"""
function contextualize(model::Model, context::AbstractContext)
    return _rebuild(model; context)
end

"""
    setleafcontext(model::Model, context::AbstractContext)

Return a new `Model` with its leaf context set to `context`. This is a convenience shortcut
for `contextualize(model, setleafcontext(model.context, context)`).
"""
function setleafcontext(model::Model, context::AbstractContext)
    return contextualize(model, setleafcontext(model.context, context))
end

"""
    setthreadsafe(model::Model, threadsafe::Bool)

Returns a new `Model` with its threadsafe flag set to `threadsafe`.

Threadsafe evaluation ensures correctness when executing model statements that mutate the
internal `VarInfo` object in parallel. For example, this is needed if tilde-statements are
nested inside `Threads.@threads` or similar constructs.

It is not needed for generic multithreaded operations that don't involve VarInfo. For
example, calculating a log-likelihood term in parallel and then calling `@addlogprob!`
outside of the parallel region is safe without needing to set `threadsafe=true`.

It is also not needed for multithreaded sampling with AbstractMCMC's `MCMCThreads()`.

Setting `threadsafe` to `true` increases the overhead in evaluating the model. Please see
[the Turing.jl docs](https://turinglang.org/docs/usage/threadsafe-evaluation/) for more
details.
"""
function setthreadsafe(model::Model{F,A,D,M}, threadsafe::Bool) where {F,A,D,M}
    return if requires_threadsafe(model) == threadsafe
        model
    else
        Model{threadsafe,M}(
            model.f, model.args, model.defaults, model.context, model.bindings
        )
    end
end

"""
    model | (x = 1.0, ...)

Return a `Model` which now treats variables on the right-hand side as observations.

See [`condition`](@ref) for more information and examples.
"""
Base.:|(model::Model, values::Union{NamedTuple,AbstractDict,Pair,Tuple,VarNamedTuple}) =
    condition(model, values)

"""
    condition(model::Model; values...)
    condition(model::Model, values::NamedTuple)

Return a `Model` which now treats the variables in `values` as observations.

See also: [`decondition`](@ref), [`conditioned`](@ref)

A model argument on the left-hand side of `~` is observed unless it is `missing` or a
non-empty container of `missing` entries; `condition` replaces its value and
[`decondition`](@ref) makes it latent. Names are absolute, including any prefix of `model`.
A later binding replaces earlier values of the same role at the same address, and one inside
or around an earlier binding, such as `x[1]` after `x`, throws `ArgumentError`. Binding a
variable that is already fixed throws, so `unfix` it first. An indexed partial address takes
its storage from an `@of`/`of` template passed as the last positional argument, an existing
binding, or the model argument of that name; an argument array that is passed in fixes its
size. The laws listed under [`conditioned`](@ref) hold. Values are not checked against their
distributions: the user must supply values that the distribution on the right of `~` can
produce.

# Examples
## Simple univariate model
```jldoctest condition
julia> using Distributions

julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
           return (; m=m, x=x)
       end
demo (generic function with 2 methods)

julia> model = demo();

julia> m, x = model(); (m != 1.0 && x != 100.0)
true

julia> # Create a new instance which treats `x` as observed
       # with value `100.0`, and similarly for `m=1.0`.
       conditioned_model = condition(model, x=100.0, m=1.0);

julia> m, x = conditioned_model(); (m == 1.0 && x == 100.0)
true

julia> # Let's only condition on `x = 100.0`.
       conditioned_model = condition(model, x = 100.0);

julia> m, x = conditioned_model(); (m != 1.0 && x == 100.0)
true

julia> # We can also use the nicer `|` syntax.
       conditioned_model = model | (x = 100.0, );

julia> m, x = conditioned_model(); (m != 1.0 && x == 100.0)
true
```

In the above we have specified the conditioning variables via keyword arguments. You can also
provide a `NamedTuple`, `AbstractDict{<:VarName}`, or a `VarNamedTuple`; internally these are
all converted to a `VarNamedTuple`.

For example, here we use a `Dict`:

```jldoctest condition
julia> conditioned_model_dict = condition(model, Dict(@varname(x) => 100.0));

julia> m, x = conditioned_model_dict(); (m != 1.0 && x == 100.0)
true

julia> # `|` also takes a `Pair{<:VarName}`, i.e. `vn => value` with `vn isa VarName`, or a
       # tuple of them.
       conditioned_model_pairs = model | (@varname(x) => 100.0);

julia> m, x = conditioned_model_pairs(); (m != 1.0 && x == 100.0)
true
```

## Condition only a part of a multivariate variable

A binding cannot hold `missing` or `nothing`; bind only the parts to observe, and use
[`decondition`](@ref) to make a conditioned part latent again.

However, note that in this case each element of the multivariate random variable must be on
its own tilde-statement. In other words, if we write `m ~ MvNormal(...)`, then conditioning
on only `m[1]` throws an `ArgumentError` when the tilde-statement runs. (In principle, for
some distributions this can be possible, specifically when the distribution can be
factorised into independent components, like an MvNormal with a diagonal covariance matrix.
However, this is not currently implemented.)

```jldoctest condition
julia> @model demo_joint() = m ~ product_distribution([Normal(), Normal()]);

julia> first_only = @vnt begin
           @template m = zeros(2)
           m[1] := 1.0
       end;

julia> condition(demo_joint(), first_only)()
ERROR: ArgumentError: `m` is partly bound: one tilde-statement cannot mix bound and latent positions
[...]

julia> @model function demo_mv(::Type{TV}=Float64) where {TV}
           m = Vector{TV}(undef, 2)
           m[1] ~ Normal()
           m[2] ~ Normal()
           return m
       end
demo_mv (generic function with 3 methods)

julia> model = demo_mv();

julia> condition(model, first_only)()[1]
1.0
```

Intuitively one might also expect to be able to write `model | (m[2] = 1.0, )`. You cannot
do this with a `NamedTuple` because the `VarName` `m[2]` cannot be represented as a `Symbol`
(i.e., `Symbol("m[2]")` is not the same as `@varname(m[2])`).

```jldoctest condition
julia> # (×) `m[2]` is not set to 1.0.
       m = condition(model, var"m[2]" = 1.0)(); m[2] == 1.0
false
```

But you _can_ do this if you use a `Dict` or a `VarNamedTuple` as the underlying storage
instead:

```jldoctest condition
julia> vnt = @vnt begin
           @template m = zeros(2)
           m[2] := 1.0
       end
VarNamedTuple
└─ m => PartialArray size=(2,) data::Vector{Float64}
        └─ (2,) => 1.0

julia> m = condition(model, vnt)(); (m[1] != 1.0 && m[2] == 1.0)
true
```

## Nested models

`condition` also supports the use of nested models through the use of [`to_submodel`](@ref).

```jldoctest condition
julia> @model demo_inner() = m ~ Normal()
demo_inner (generic function with 2 methods)

julia> @model function demo_outer()
           # By default, `to_submodel` prefixes the variables using the left-hand side of `~`.
           inner ~ to_submodel(demo_inner())
           return inner
       end
demo_outer (generic function with 2 methods)

julia> model = demo_outer();

julia> model() ≠ 1.0
true

julia> # To condition the variable inside `demo_inner` we need to refer to it as `inner.m`.
       conditioned_model = model | (@varname(inner.m) => 1.0, );

julia> conditioned_model()
1.0

julia> # If you attempt to condition on `inner` itself, it must refer to the prefixed
       # latent variables, not the return value. For example, this will work:
       conditioned_model2 = model | (inner = (m = 1.0,), );

julia> conditioned_model2()
1.0

julia> # However, if `inner` does not contain `m` inside it as a field, this will not
       # result in any conditioning:
       conditioned_model_fail = model | (inner = "something else", );

julia> conditioned_model_fail == 1.0
false
```
"""
function AbstractPPL.condition(model::Model, values...)
    # Positional arguments - need to handle cases carefully
    foreach(v -> _check_within(model, v), values)
    return _bind(Condition, model, _make_condfix_values(model, values...))
end
function AbstractPPL.condition(model::Model; values...)
    return _bind(Condition, model, VarNamedTuple(NamedTuple(values)))
end

"""
    _make_condfix_values(model, vals...)

Convert different types of input to a `VarNamedTuple` of values, suitable for storage in a
model's bindings.

This handles all the cases where `vals` is either already a `NamedTuple` or `AbstractDict`
(e.g. `model | (x=1, y=2)`), as well as if they are splatted (e.g.
`condition(model, :x => 1, :y => 2)`).

An `@of`/`of` template may come last. An indexed partial address takes its storage from the
template, an existing binding of its root, or the model argument of that name.
"""
function _make_condfix_values(model::Model, values...)
    template = (;)
    if !isempty(values) && last(values) isa Type{<:AbstractPPL.OfType}
        template = zero(last(values))
        values = Base.front(values)
    end
    return _add_values(model, VarNamedTuple(), values, template)
end
_make_condfix_values(::Model, x::Union{NamedTuple,VarNamedTuple}) = _make_condfix_values(x)
_check_within(::Model, ::Any; removal=false) = nothing
_check_within(model::Model, values::Tuple) = foreach(v -> _check_within(model, v), values)
function _check_within(model::Model, values::Union{AbstractDict,VarNamedTuple})
    return foreach(vn -> _check_within(model, vn), keys(values))
end
_check_within(model::Model, (vn, _)::Pair{<:VarName}) = _check_within(model, vn)
function _check_within(model::Model, vn::VarName; removal=false)
    name = _unprefixed(model, vn)
    sym = AbstractPPL.getsym(name)
    haskey(arguments(model), sym) || return nothing
    arg = arguments(model)[sym]
    absent = _isabsent(arg)
    if absent
        # An absent argument takes its positions from a binding with a known extent.
        (; conditioned, fixed) = model.bindings.values
        extent(values) = _extent(_node_at(values, VarName{sym}()))
        arg = something(extent(conditioned), extent(fixed), Some(nothing))
    end
    (; context) = model
    shown = k -> prefix(context, k)
    _check_within(arg, AbstractPPL.getoptic(name), VarName{sym}(), shown, removal, absent)
    return nothing
end
_check_within(value, optic, at::VarName, shown, removal, absent) = nothing
function _check_within(value, optic::AbstractPPL.Index, at::VarName, shown, removal, absent)
    _check_entry(optic, at, shown)
    value isa Tuple && VarNamedTuples._tuple_index(
        optic, value, shown(AbstractPPL.append_optic(at, optic))
    )
    # Arrays can accept keyword selectors that `checkbounds` cannot resolve.
    isempty(optic.kw) || return nothing
    value isa Union{AbstractArray,Tuple} || return nothing
    positions = value isa Tuple ? keys(value) : value
    head = AbstractPPL.concretize_top_level(AbstractPPL.ohead(optic), positions)
    checkbounds(Bool, positions, head.ix...) && return nothing
    name = AbstractPPL.append_optic(at, head)
    return _throw_beyond(value, name, at, shown; removal)
end
function _check_within(
    value, optic::AbstractPPL.Property{S}, at::VarName, shown, removal, absent
) where {S}
    if !absent && !(S in _fieldnames(value))
        removal && return nothing
        _throw_binding(
            shown(AbstractPPL.append_optic(at, AbstractPPL.ohead(optic))),
            " names no entry of the argument `$(AbstractPPL.getsym(at))`; an argument is bound only whole, by a top-level entry or by a field.",
        )
    end
    return _check_entry(optic, at, shown)
end
# An argument is bound and removed only by whole entries, so each container inside it stays
# wholly observed or wholly drawn.
function _check_entry(optic, at::VarName, shown)
    optic.child isa AbstractPPL.Iden && return nothing
    return _throw_inside(AbstractPPL.append_optic(at, AbstractPPL.ohead(optic)), shown)
end
@noinline function _throw_inside(entry::VarName, shown)
    sym = AbstractPPL.getsym(entry)
    throw(
        ArgumentError(
            "a binding or removal lies inside the entry `$(shown(entry))` of the argument `$sym`; an argument is bound and removed only by whole entries. Bind or remove `$(shown(entry))` whole, or pass it as its own argument.",
        ),
    )
end
_make_condfix_values(values::NamedTuple) = VarNamedTuple(values)
_make_condfix_values(values::VarNamedTuple) = values

"""
    decondition(model::Model)
    decondition(model::Model, variables...[, template])

Return a `Model` for which `variables...` are _not_ conditioned on. If no `variables` are
provided, then all conditioned variables will be removed.

Removal also makes argument observations at `variables` latent, and reaches the bindings of
submodels when they are evaluated. `variables` take the address forms that
[`condition`](@ref) accepts, and an indexed address takes its storage as there: from an
`@of`/`of` `template` passed last, an existing binding of its root, or the model argument
of that name.

This is essentially the inverse of [`condition`](@ref).

# Examples
```jldoctest decondition
julia> using Distributions

julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
           return (; m=m, x=x)
       end
demo (generic function with 2 methods)

julia> conditioned_model = condition(demo(), m = 1.0, x = 10.0);

julia> conditioned_model()
(m = 1.0, x = 10.0)

julia> # By specifying the `VarName` to `decondition`.
       model = decondition(conditioned_model, @varname(m));

julia> (m, x) = model(); (m ≠ 1.0 && x == 10.0)
true

julia> # `decondition` also accepts symbols, although VarNames are preferable for
       # type stability reasons.
       model = decondition(conditioned_model, :m);

julia> (m, x) = model(); (m ≠ 1.0 && x == 10.0)
true

julia> # `decondition` multiple at once:
       (m, x) = decondition(model, :m, :x)(); (m ≠ 1.0 && x ≠ 10.0)
true

julia> # `decondition` without any symbols will `decondition` all variables.
       (m, x) = decondition(model)(); (m ≠ 1.0 && x ≠ 10.0)
true
```

Removing a name removes every value bound at or below it. Removing part of a value bound
whole, such as `m[1]` of `m`, throws an `ArgumentError`; bind the elements by index, as
below, to remove them one by one. Argument observations can be made latent in part.

```jldoctest decondition
julia> @model function demo_mv(::Type{TV}=Float64) where {TV}
           m = Vector{TV}(undef, 2)
           m[1] ~ Normal()
           m[2] ~ Normal()
           return m
       end
demo_mv (generic function with 3 methods)

julia> model = demo_mv();

julia> using DynamicPPL.AbstractPPL: @of, of

julia> conditioned_model = condition(
           model, @varname(m[1:2]) => [1.0, 2.0], @of(m = of(Array, 2))
       );

julia> conditioned_model()
2-element Vector{Float64}:
 1.0
 2.0

julia> deconditioned_model = decondition(conditioned_model, @varname(m[1]));

julia> keys(rand(deconditioned_model))
1-element Vector{VarName}:
 m[1]

julia> deconditioned_model()[2]
2.0
```
"""
function AbstractPPL.decondition(
    model::Model, syms::Union{Symbol,VarName,Type{<:AbstractPPL.OfType}}...
)
    return _unbind(Condition, model, syms...)
end

"""
    conditioned(model::Model)

Return the conditioned values in `model`.
Argument observations are included; observations held by submodels built in the model body
are not.

# Examples
```jldoctest
julia> using Distributions

julia> using DynamicPPL: conditioned, contextualize, PrefixContext

julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
       end
demo (generic function with 2 methods)

julia> m = demo();

julia> # Returns all the variables we have conditioned on + their values.
       conditioned(condition(m, x=100.0, m=1.0))
VarNamedTuple
├─ x => 100.0
└─ m => 1.0

julia> # We can also condition on `a.m` _outside_ of the PrefixContext:
       cm = condition(contextualize(m, PrefixContext(@varname(a))), (@varname(a.m) => 1.0));

julia> conditioned(cm)
VarNamedTuple
└─ a => VarNamedTuple
        └─ m => 1.0

julia> # Now `a.x` will be sampled.
       keys(VarInfo(cm))
1-element Vector{VarName}:
 a.x

julia> # Argument observations are listed too, under the model's prefix.
       @model obs(y) = y ~ Normal();

julia> conditioned(contextualize(obs(1.0), PrefixContext(@varname(a))))
VarNamedTuple
└─ a => VarNamedTuple
        └─ y => 1.0
```
"""
function conditioned(model::Model)
    values = _map_arguments(model, model.bindings.values.conditioned) do values, vn, arg
        node = _node_at(values, vn)
        return node === nothing ? values : setindex!!(values, _resolve(node, arg), vn)
    end
    return _prefix_values(values, last(extract_prefixes(model.context)))
end

"""
    fix(model::Model; values...)
    fix(model::Model, values::NamedTuple)

Return a `Model` which now treats the variables in `values` as fixed.

See also: [`unfix`](@ref), [`fixed`](@ref)

!!! warning "Fixing applies to whole variables"
    Variables are treated as they occur in the model. A variable drawn from a multivariate
    distribution in a single tilde-statement (e.g. `x ~ MvNormal(...)`) is a *single* random
    variable, so a subset of its components cannot be fixed independently; only fixing the
    variable in its entirety is supported. Attempting to fix a subset may silently collapse
    the variable to just the supplied components, or leave it entirely unfixed and sampled
    from the prior. Declare components in a loop (`x[i] ~ ...`) if you need to fix them
    individually.

# Examples
## Simple univariate model
```jldoctest fix
julia> using Distributions

julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
           return (; m=m, x=x)
       end
demo (generic function with 2 methods)

julia> model = demo();

julia> m, x = model(); (m ≠ 1.0 && x ≠ 100.0)
true

julia> # Create a new instance which treats `x` as observed
       # with value `100.0`, and similarly for `m=1.0`.
       fixed_model = fix(model, x=100.0, m=1.0);

julia> m, x = fixed_model(); (m == 1.0 && x == 100.0)
true

julia> # Let's only fix on `x = 100.0`.
       fixed_model = fix(model, x = 100.0);

julia> m, x = fixed_model(); (m != 1.0 && x == 100.0)
true
```

## Other ways of specifying fixed values

Specifying fixed values can be done exactly in the same way as for [`condition`](@ref);
please see its docstring for more examples.

## Difference from `condition`

The only difference between fixing and conditioning is as follows:

- Conditioned variables are considered to be observations, and are thus included in the
  computation log-joint and log-likelihood, but not the log-prior.
- Fixed variables are considered to be constant, and are thus not included
  in any log-probability computations.

```jldoctest; setup=:(using DynamicPPL, Distributions)
julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
           return (; m=m, x=x)
       end
demo (generic function with 2 methods)

julia> model = demo();

julia> model_fixed = fix(model, m = 1.0);

julia> model_conditioned = condition(model, m = 1.0);

julia> logjoint(model_fixed, (x=1.0,))
-0.9189385332046728

julia> logjoint(model_conditioned, (x=1.0,))
-2.3378770664093453

julia> # The difference is the missing log-probability of `m`:
       logpdf(Normal(), 1.0)
-1.4189385332046727
```
"""
function AbstractPPL.fix(model::Model, values...)
    foreach(v -> _check_within(model, v), values)
    return _bind(Fix, model, _make_condfix_values(model, values...))
end
function AbstractPPL.fix(model::Model; values...)
    return _bind(Fix, model, VarNamedTuple(NamedTuple(values)))
end

"""
    unfix(model::Model)
    unfix(model::Model, variables...[, template])

Return a `Model` for which `variables...` are _not_ considered fixed. If no `variables` are
provided, then all fixed variables will be removed.

This is essentially the inverse of [`fix`](@ref).

Conceptually this is very similar to [`decondition`](@ref) and thus the same limitations
apply; please see its docstring for more details.

# Examples
```jldoctest unfix
julia> using Distributions

julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
           return (; m=m, x=x)
       end
demo (generic function with 2 methods)

julia> fixed_model = fix(demo(), m = 1.0, x = 10.0);

julia> fixed_model()
(m = 1.0, x = 10.0)

julia> # By specifying the `VarName` to `unfix`.
       model = unfix(fixed_model, @varname(m));

julia> (m, x) = model(); (m != 1.0 && x == 10.0)
true

julia> # When `NamedTuple` is used as the underlying, you can also provide
       # the symbol directly (though the `@varname` approach is preferable if
       # if the variable is known at compile-time).
       model = unfix(fixed_model, :m);

julia> (m, x) = model(); (m != 1.0 && x == 10.0)
true

julia> # `unfix` multiple at once:
       (m, x) = unfix(model, :m, :x)(); (m != 1.0 && x != 10.0)
true

julia> # `unfix` without any symbols will `unfix` all variables.
       (m, x) = unfix(model)(); (m != 1.0 && x != 10.0)
true
```
"""
AbstractPPL.unfix(model::Model, syms::Union{Symbol,VarName,Type{<:AbstractPPL.OfType}}...) =
    _unbind(Fix, model, syms...)

"""
    fixed(model::Model)

Return the fixed values in `model`.
Values fixed by submodels built in the model body are not included.

# Examples
```jldoctest
julia> using Distributions

julia> using DynamicPPL: fixed, contextualize, PrefixContext

julia> @model function demo()
           m ~ Normal()
           x ~ Normal(m, 1)
       end
demo (generic function with 2 methods)

julia> m = demo();

julia> # Returns all the variables we have fixed on + their values.
       fixed(fix(m, x=100.0, m=1.0))
VarNamedTuple
├─ x => 100.0
└─ m => 1.0

julia> # We can also fix `a.m` _outside_ of the PrefixContext:
       fm = fix(contextualize(m, PrefixContext(@varname(a))), (@varname(a.m) => 1.0));

julia> fixed(fm)
VarNamedTuple
└─ a => VarNamedTuple
        └─ m => 1.0

julia> # Now `a.x` will be sampled.
       keys(VarInfo(fm))
1-element Vector{VarName}:
 a.x
```
"""
function fixed(model::Model)
    return _prefix_values(
        model.bindings.values.fixed, last(extract_prefixes(model.context))
    )
end

"""
    prefix(model::Model, x::VarName)
    prefix(model::Model, x::Val{sym})
    prefix(model::Model, x::Any)

Return `model` but with all random variables prefixed by `x`, where `x` is either:
- a `VarName` (e.g. `@varname(a)`),
- a `Val{sym}` (e.g. `Val(:a)`), or
- for any other type, `x` is converted to a Symbol and then to a `VarName`. Note that
  this will introduce runtime overheads so is not recommended unless absolutely
  necessary.

# Examples

```jldoctest
julia> using DynamicPPL: prefix

julia> @model demo() = x ~ Dirac(1)
demo (generic function with 2 methods)

julia> rand(prefix(demo(), @varname(my_prefix)))
VarNamedTuple
└─ my_prefix => VarNamedTuple
                └─ x => 1

julia> rand(prefix(demo(), Val(:my_prefix)))
VarNamedTuple
└─ my_prefix => VarNamedTuple
                └─ x => 1
```
"""
prefix(model::Model, x::VarName) = contextualize(model, PrefixContext(x, model.context))
function prefix(model::Model, ::Val{sym}) where {sym}
    return contextualize(model, PrefixContext(VarName{sym}(), model.context))
end
function prefix(model::Model, x)
    return prefix(model, VarName{Symbol(x)}())
end

"""
    (model::Model)([rng, varinfo])

Sample from the prior of the `model` with random number generator `rng`.

Returns the model's return value.

Note that calling this with an existing `varinfo` object will mutate it.
"""
(model::Model)() = model(Random.default_rng(), VarInfo())
function (model::Model)(varinfo::AbstractVarInfo)
    return model(Random.default_rng(), varinfo)
end
# ^ Weird Documenter.jl bug means that we have to write the two above separately
# as it can only detect the `function`-less syntax.
function (model::Model)(rng::Random.AbstractRNG, varinfo::AbstractVarInfo=VarInfo(()))
    return first(init!!(rng, model, varinfo, InitFromPrior(), UnlinkAll()))
end

# ── Bindings ──────────────────────────────────────────────────────────────────

# Bindings are keyed by the names at the model's tilde-statements, before any prefix: a
# submodel keeps its own as built. No name is bound in both roles, and a bound value wins over
# a removal.
const NO_BINDINGS = (;
    # What `condition` and `fix` bound, and `FromArgument` markers for argument observations.
    values=(; conditioned=VarNamedTuple(), fixed=VarNamedTuple()),
    # `true` at each address whose submodel bindings `decondition` or `unfix` removed, or
    # `AllAddresses()` once every name was removed.
    # Kept as removals: a submodel's own bindings exist only once the body builds it.
    in_submodels=(; deconditioned=VarNamedTuple(), unfixed=VarNamedTuple()),
)

# Removals of every name: a singleton, so `conditioned` and submodel evaluation stay inferred,
# and models that remove every name compare and hash alike.
struct AllAddresses end

# The fields that hold a role: its values, then its removals in `in_submodels`.
_role(::Type{Condition}) = (:conditioned, :deconditioned)
_role(::Type{Fix}) = (:fixed, :unfixed)
function _role_bindings(model::Model, ::Type{CF}) where {CF}
    (; values, in_submodels) = model.bindings
    bound, removed = _role(CF)
    return values[bound], in_submodels[removed]
end
function _with_role(
    model::Model, ::Type{CF}, values, in_submodels
) where {CF<:Union{Condition,Fix}}
    old = model.bindings
    return _with_bindings(
        model,
        CF === Condition ? values : old.values.conditioned,
        CF === Fix ? values : old.values.fixed,
        CF === Condition ? in_submodels : old.in_submodels.deconditioned,
        CF === Fix ? in_submodels : old.in_submodels.unfixed,
    )
end

# Values enter a role only here, where every input is checked.
_bind(::Type{<:ConditionOrFix}, model::Model, ::VarNamedTuple{()}) = model
function _bind(::Type{CF}, model::Model, new::VarNamedTuple) where {CF<:ConditionOrFix}
    fields = _bind_fields(model, new, nothing)
    _check_binding(CF, model, fields)
    bound = _unprefix_values(fields, last(extract_prefixes(model.context)))
    map(arg -> _check_argument_size(model, bound, arg), Val.(args_on_lhs(model)))
    old, in_submodels = _role_bindings(model, CF)
    values = merge(_drop_markers(model, _cut_markers(model, old, bound), bound), bound)
    return _with_role(model, CF, _narrow_markers(model, values), in_submodels)
end
# `merge` widens an array of markers and bound values to `Any`; a `Union` with the argument's
# eltype keeps evaluation inferred.
function _narrow_markers(model::Model, values::VarNamedTuple)
    return _map_arguments(model, values) do values, vn, arg
        node = _node_at(values, vn)
        node isa VarNamedTuples.PartialArray{Any} || return values
        T = Union{FromArgument,eltype(arg)}
        all(i -> !node.mask[i] || node.data[i] isa T, eachindex(node.mask)) || return values
        data = similar(node.data, T)
        foreach(i -> node.mask[i] && (data[i] = node.data[i]), eachindex(node.mask))
        return setindex!!(values, VarNamedTuples.PartialArray(data, node.mask), vn)
    end
end

# A `NamedTuple` bound at a variable, record or submodel address binds its fields, as
# `@varname(s.a) => 0.3` does; at an argument it is the argument's value.
_bind_fields(::Model, value, vn) = value
function _bind_fields(model::Model, value::Union{NamedTuple,VarNamedTuple}, vn)
    own_prefix = last(extract_prefixes(model.context))
    if vn !== nothing &&
        (own_prefix === nothing || vn != own_prefix && subsumes(own_prefix, vn))
        name = own_prefix === nothing ? vn : AbstractPPL.unprefix(vn, own_prefix)
        # TODO: a `NamedTuple` for a child's `missing` record argument is "partly bound".
        return inargnames(name, model) ? value : _as_fields(value)
    end
    data = value isa VarNamedTuple ? value.data : value
    names = keys(data)
    fields = ntuple(Val(length(names))) do i
        _bind_fields(model, data[i], _field_name(vn, names[i]))
    end
    return VarNamedTuple(NamedTuple{names}(fields))
end
_field_name(::Nothing, k::Symbol) = VarName{k}()
function _field_name(vn::VarName, k::Symbol)
    return AbstractPPL.append_optic(vn, AbstractPPL.Property{k}())
end
_as_fields(value) = value
_as_fields(value::NamedTuple) = VarNamedTuple(map(_as_fields, value))
_as_fields(value::VarNamedTuple) = VarNamedTuple(map(_as_fields, value.data))

function _check_binding(::Type{CF}, model::Model, new::VarNamedTuple) where {CF}
    other = CF === Fix ? model.bindings.values.conditioned : model.bindings.values.fixed
    mapreduce(&, new; init=true) do (vn, value)
        name = _unprefixed(model, vn)
        # Only user values reach here: argument observations are markers, never `missing`.
        _hasmissing(value) && _throw_binding(
            vn,
            ": a binding cannot hold `missing` or `nothing`; use `",
            CF === Fix ? :unfix : :decondition,
            "` to make it latent",
        )
        overlaps(other, name) && _throw_binding(
            vn,
            if _is_marker(_path_node(other, AbstractPPL.varname_to_optic(name)))
                " is an argument observation; `decondition` it before fixing it"
            else
                " is already bound in the other role; remove that binding first"
            end,
        )
        inargnames(name, model) &&
            !(AbstractPPL.getsym(name) in args_on_lhs(model)) &&
            _throw_binding(vn, " is a covariate; covariates cannot be bound")
        return true
    end
    return nothing
end
@noinline _throw_binding(vn, msg...) = throw(ArgumentError(string("`", vn, "`", msg...)))

_is_marker(node) = node isa Union{FromArgument,VarNamedTuples.PartialArray{FromArgument}}

_hasmissing(x) = x === missing || x === nothing
_hasmissing(x::Union{AbstractArray,Tuple,NamedTuple}) = any(_hasmissing, x)
_hasmissing(::AbstractArray{<:Number}) = false

# Evaluation writes a partial binding of an argument array into a copy of the argument, so
# the binding must have the argument's shape.
function _check_argument_size(model::Model, values::VarNamedTuple, ::Val{sym}) where {sym}
    arg = arguments(model)[sym]
    node = _node_at(values, VarName{sym}())
    arg isa AbstractArray && node isa VarNamedTuples.PartialArray || return nothing
    size(node.data) == size(arg) || throw(
        ArgumentError(
            "a partial binding of argument `$sym` must have its size $(size(arg))"
        ),
    )
    return nothing
end

function _unbind(::Type{CF}, model::Model) where {CF<:ConditionOrFix}
    return _with_role(model, CF, VarNamedTuple(), AllAddresses())
end
# Removed names enter as bindings do, so they resolve against the same storage.
function _unbind(::Type{CF}, model::Model, names...) where {CF<:ConditionOrFix}
    foreach(name -> _check_within(model, name; removal=true), names)
    given = _unblock(_make_condfix_values(model, map(_removal, names)...))
    foreach(vn -> _unprefixed(model, vn), keys(given))
    removed = _unprefix_values(given, last(extract_prefixes(model.context)))
    map(arg -> _check_argument_size(model, removed, arg), Val.(args_on_lhs(model)))
    values, in_submodels = _role_bindings(model, CF)
    values = _remove(
        _cut_markers(model, values, removed), removed, k -> prefix(model.context, k)
    )
    return _with_role(model, CF, values, _merge_in_submodels(in_submodels, removed))
end
_removal(name::Symbol) = VarName{name}() => true
_removal(name::VarName) = name => true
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
_merge_in_submodels(old::VarNamedTuple, ::VarNamedTuple{()}) = old
_merge_in_submodels(::VarNamedTuple{()}, new::VarNamedTuple) = new
_merge_in_submodels(old::VarNamedTuple{()}, ::VarNamedTuple{()}) = old
_merge_in_submodels(::AllAddresses, ::Union{VarNamedTuple,AllAddresses}) = AllAddresses()
_merge_in_submodels(::VarNamedTuple, ::AllAddresses) = AllAddresses()
function _merge_in_submodels(old::VarNamedTuple, new::VarNamedTuple)
    return VarNamedTuples._merge(old, new, _merge_masks)
end
_merge_masks(old, new) = merge(old, new)
# A removal holds `true` (converted to its template's eltype) at its address, which covers
# every address below it.
_merge_masks(::Real, new) = true
_merge_masks(old, ::Real) = true
_merge_masks(::Real, ::Real) = true

# Remove the values that `removed` covers. A value it reaches in part throws rather than
# split: blocks, records or values of unknown extent can hold more or less than it removes.
# `absolute` gives the error the name that output uses.
_remove(::VarNamedTuple, ::AllAddresses, absolute) = VarNamedTuple()
_remove(values::VarNamedTuple, ::VarNamedTuple{()}, absolute) = values
function _remove(values::VarNamedTuple, removed::VarNamedTuple, absolute)
    _apart(values, removed) && return values
    kept = _without(values, k -> _covers(removed, k))
    for k in keys(kept)
        overlaps(removed, k) && _throw_part_of_binding(absolute(k))
    end
    return kept
end
# A record bound field by field has no positions, so an index into it, such as `x[1]` of a
# `ComponentVector` bound as `x.a` and `x.b`, would otherwise match nothing.
_indexes_record(node, optic) = false
_indexes_record(::VarNamedTuple, ::AbstractPPL.Index) = true
function _indexes_record(node::VarNamedTuple, optic::AbstractPPL.Property{S}) where {S}
    return haskey(node.data, S) && _indexes_record(node.data[S], optic.child)
end
# `values` itself when nothing is dropped: models compare their bindings by identity.
_without(values::VarNamedTuple{()}, drop) = values
# `keys` allocates a vector of abstract names, so it is built only when something is dropped.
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

# A mask covers `vn` when it removes all of it.
_covers(mask::VarNamedTuple, vn::VarName) = VarNamedTuples.covers(mask, vn)

# ── Binding inputs ────────────────────────────────────────────────────────────

function _add_values(model, vnt, values, template)
    return _add_values(model, vnt, VarNamedTuple(values), template)
end
function _add_values(model, vnt, ::Type{<:AbstractPPL.OfType}, template)
    throw(
        ArgumentError(
            "pass at most one `@of`/`of` template, as the last positional argument"
        ),
    )
end
function _add_values(model, vnt, values::Union{TransformedValue,AbstractVarInfo}, template)
    throw(
        ArgumentError(
            "bindings are `NamedTuple`s, `VarNamedTuple`s, `AbstractDict`s or `Symbol`/`VarName` pairs, not a `$(nameof(typeof(values)))`",
        ),
    )
end
function _add_values(model, vnt, values::Union{Tuple,AbstractDict}, template)
    return foldl((acc, v) -> _add_values(model, acc, v, template), values; init=vnt)
end
function _add_values(model, vnt, values::VarNamedTuple, template)
    for vn in keys(values)
        overlaps(vnt, vn) &&
            throw(ArgumentError("`$vn` occurs more than once in one binding call"))
    end
    # Later pairs write into the result, which must not share the caller's storage.
    return merge(vnt, copy(values))
end
function _add_values(model, vnt, (sym, value)::Pair{Symbol}, template)
    return _add_values(model, vnt, VarName{sym}() => value, template)
end
function _add_values(model, vnt, (vn, value)::Pair{<:VarName}, template)
    overlaps(vnt, vn) &&
        throw(ArgumentError("`$vn` occurs more than once in one binding call"))
    name = _unprefixed(model, vn)
    arg = get(arguments(model), AbstractPPL.getsym(name), nothing)
    # An argument array holds its fields by position, as its markers do, so that `x.a` and
    # `x[1]` of a `ComponentVector` reach the same entries.
    _has_index(AbstractPPL.getoptic(vn)) ||
        arg isa AbstractArray ||
        return setindex!!(vnt, value, vn)
    optic = AbstractPPL.Property{AbstractPPL.getsym(name)}(AbstractPPL.getoptic(name))
    (
        _indexes_record(model.bindings.values.conditioned, optic) ||
        _indexes_record(model.bindings.values.fixed, optic)
    ) && throw(
        ArgumentError(
            "`$vn` indexes a value bound field by field; name its fields instead"
        ),
    )
    root_template = _binding_template(model, vn, template)
    root_template isa NoTemplate &&
        AbstractPPL.is_dynamic(AbstractPPL.getoptic(vn)) &&
        _throw_dynamic_index(vn)
    _check_binding_indices(root_template, AbstractPPL.getoptic(vn), vn)
    # An argument array sets the precision, as its markers may be the template.
    T = if arg isa AbstractArray
        _eltype(arg, AbstractPPL.getoptic(name))
    else
        _eltype(root_template, AbstractPPL.getoptic(vn))
    end
    value = _convert_exact(T, value, vn)
    new = templated_setindex!!(vnt, value, vn, root_template)
    _isexact(new[vn], value) || throw(
        ArgumentError("`$vn`: $(repr(value)) is not exactly representable in its storage"),
    )
    return new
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
    # A binding used as storage resolves `begin` and `end` only in the last index.
    template isa VarNamedTuples.PartialArray &&
        AbstractPPL.is_dynamic(AbstractPPL.ohead(optic)) &&
        _throw_dynamic_index(vn)
    head = AbstractPPL.concretize_top_level(AbstractPPL.ohead(optic), template)
    child = VarNamedTuples.index_template(template, head)
    return _check_binding_indices(child, optic.child, vn)
end

@noinline function _throw_dynamic_index(vn)
    throw(
        ArgumentError(
            "`$vn`: `begin` and `end` need the shape of the value they index; pass a " *
            "template with `@of`, or name the positions instead",
        ),
    )
end

# Storage for the root of `vn`, in the order the docstring of `_make_condfix_values` gives.
function _binding_template(model::Model, vn::VarName, template::NamedTuple)
    # TODO: a wrong-shape template for a local array binds another element, unchecked.
    haskey(template, AbstractPPL.getsym(vn)) && return template[AbstractPPL.getsym(vn)]
    name = AbstractPPL.getsym(_unprefixed(model, vn))
    for values in model.bindings.values
        haskey(values.data, name) || continue
        node = values.data[name]
        node isa FromArgument && continue
        # Markers keep the argument's array type, such as a `ComponentVector`'s fields.
        node isa VarNamedTuples.PartialArray &&
            FromArgument <: eltype(node) &&
            return _skip_prefix(model, node.data)
        node = _template(node)
        node isa NoTemplate || return _skip_prefix(model, node)
    end
    arg = get(arguments(model), name, nothing)
    arg isa Union{AbstractArray,Tuple,NamedTuple} && !_isabsent(arg) || return NoTemplate()
    return _skip_prefix(model, arg)
end
# A growable node spans only the positions bound so far, so it cannot size others, also
# within a submodel's namespace.
_template(node) = node
_template(node::VarNamedTuple) = VarNamedTuple(map(_template, node.data))
function _template(node::VarNamedTuples.PartialArray)
    return node.data isa VarNamedTuples.GrowableArray ? NoTemplate() : node
end
# The template skips the prefix, as `PrefixContext` does for a tilde-statement.
function _skip_prefix(model::Model, template)
    own_prefix = last(extract_prefixes(model.context))
    own_prefix === nothing && return template
    n = optic_skip_length(AbstractPPL.getoptic(own_prefix)) + 1
    return SkipTemplate{n}(template)
end

_has_index(::AbstractPPL.Iden) = false
_has_index(::AbstractPPL.Index) = true
_has_index(optic::AbstractPPL.Property) = _has_index(optic.child)

# The element type that storage `template` gives the elements at `optic`, if it fixes one.
_eltype(template, optic) = Any
_eltype(template::VarNamedTuples.PartialArray, optic) = _eltype(template.data, optic)
function _eltype(template::AbstractArray, optic::AbstractPPL.Index)
    return optic.child isa AbstractPPL.Iden ? eltype(template) : Any
end

# Storage of element type `T` must hold `value` unchanged.
_convert_exact(::Type, value, vn) = value
# TODO: a ForwardDiff `Dual` into `Float64` argument storage throws `MethodError`.
function _convert_exact(::Type{T}, value::Number, vn) where {T<:Number}
    _converts(T, value) && isequal(convert(T, value), value) ||
        throw(ArgumentError("`$vn`: $(repr(value)) is not exactly representable as $T"))
    return convert(T, value)
end
function _convert_exact(::Type{T}, value::AbstractArray, vn) where {T<:Number}
    return map(v -> _convert_exact(T, v, vn), value)
end
# Whether `convert(T, value)` succeeds; Mooncake on Julia 1.10 rejects a `try` around it.
_converts(::Type, value) = true
function _converts(::Type{T}, value::Real) where {T<:Integer}
    return isinteger(value) && (!Base.hastypemax(T) || typemin(T) <= value <= typemax(T))
end
function _converts(::Type{T}, value::Complex) where {T<:Real}
    return isreal(value) && _converts(T, real(value))
end

# Storage converts written values; a conversion that changes a number is an error.
_isexact(stored, value) = true
_isexact(stored::Number, value::Number) = isequal(stored, value)
function _isexact(stored::Union{Tuple,AbstractArray}, value::Union{Tuple,AbstractArray})
    return length(stored) == length(value) && all(Base.splat(_isexact), zip(stored, value))
end

# ── Arguments ─────────────────────────────────────────────────────────────────

arguments(model::Model) = merge(model.args, model.defaults)

# `vn` relative to the model's prefix, below which every binding and removal lies.
function _unprefixed(model::Model, vn::VarName)
    own_prefix = last(extract_prefixes(model.context))
    own_prefix === nothing && return vn
    vn != own_prefix && subsumes(own_prefix, vn) ||
        throw(ArgumentError("`$vn`: address is not below model prefix $own_prefix"))
    return AbstractPPL.unprefix(vn, own_prefix)
end

# Marks an argument entry that a tilde-statement observes, as a value in `values.conditioned`;
# the tilde reads the argument's value there, as the body holds it.
struct FromArgument end
# A marker stands for each entry below it, as a stored value does in `values[vn]` and `haskey`.
Base.getindex(marker::FromArgument, ::Any...; kwargs...) = marker
Base.getproperty(marker::FromArgument, ::Symbol) = marker
VarNamedTuples._haskey_optic(::FromArgument, ::AbstractPPL.Index) = true
VarNamedTuples._haskey_optic(::FromArgument, ::AbstractPPL.Property) = true

# Argument observations are decided per entry at construction. An absent argument
# (`missing`, `()`, `(;)`) is latent. When `_missing_in_type` rules out `missing` from the
# type alone, or the value holds none, the argument is observed whole, as one
# `FromArgument()` marker that matches every address. Otherwise each top-level entry from
# `_entries` that is neither `missing` nor all `missing` (`_allmissing`) gets a marker at the
# address `_child_optic` builds from its key; an entry holding both data and `missing`
# throws, since the shape rule reaches only the top level.
#
# To support another container, add an `_entries` method returning one `key => value` pair
# per addressable entry, and a `_child_optic` method for a new key type. The tilde-statement
# and `VarNamedTuple` must accept those addresses too, which is why a `Dict` argument with
# `missing` entries is unsupported; structs expose addressed fields as `propertynames`. If
# arguments stop accepting `missing` entries, `_set_observed!!`, `_entries` and
# `_child_optic` can go; marker arrays remain for elementwise `decondition`.
#
# At a tilde-statement, `_isbound` reads these markers. A marked address is observed, and a
# body that sets it to `missing` throws. An unmarked address inside the passed extent, passed
# as `missing` or removed by `decondition`, is drawn, even where the body assigns data; the
# body's value must then keep the passed top-level axes, and the address lie within them. A
# fully observed argument's extent is checked only where the body holds `missing`, so data
# appended to it is observed. An argument passed wholly as `missing` has no markers, and
# checking it would cost every latent tilde-statement, so entries appended to it are drawn.
# An address over marked and unmarked entries, such as `y[1:2]` for `y = [1.0, missing]`,
# throws "partly bound". A fixed argument entry is checked as a drawn one.
function _argument_observations(model::Model)
    vnt = VarNamedTuple()
    for sym in args_on_lhs(model)
        value = arguments(model)[sym]
        _isabsent(value) && continue
        vnt = _set_observed!!(vnt, value, VarName{sym}())
    end
    return vnt
end
# Mark `x` at `vn`, less its entries that `_allmissing` holds for.
function _set_observed!!(vnt, x, vn)
    _allmissing(x) && return vnt
    _anymissing(x) || return templated_setindex!!(vnt, FromArgument(), vn, x)
    x isa AbstractDict && _throw_dict_missing(vn)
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
@noinline function _throw_nested_missing(vn::VarName, k)
    entry = AbstractPPL.append_optic(vn, _child_optic(k))
    throw(
        ArgumentError(
            "the argument `$vn` holds `missing` inside its entry `$entry`, which also holds data; `missing` may appear only at an argument's top level, as an entry that is `missing` or holds only `missing`. Pass `$entry` as its own argument, or flatten the argument.",
        ),
    )
end
@noinline function _throw_dict_missing(vn::VarName)
    throw(
        ArgumentError(
            "the argument `$vn` is a dictionary holding `missing`; a dictionary argument is observed whole, so it cannot hold `missing`. Pass a `NamedTuple`, or pass the missing entries as their own arguments.",
        ),
    )
end
_fill_markers(x::AbstractArray) = fill!(similar(x, FromArgument, axes(x)), FromArgument())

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
function _cut_markers(model::Model, values::VarNamedTuple, edit::VarNamedTuple)
    return _map_arguments(model, values) do values, vn, arg
        optic = AbstractPPL.varname_to_optic(vn)
        node, cut = _path_node(values, optic), _path_node(edit, optic)
        node !== nothing && cut isa _Partial || return values
        node = _cut(node, cut, arg)
        # An argument with every field removed is latent, not bound to an empty record.
        return if node isa VarNamedTuple{()}
            _without(values, k -> subsumes(vn, k))
        else
            setindex!!(values, node, vn)
        end
    end
end
function _cut_markers(
    ::Model, values::VarNamedTuple, ::Union{VarNamedTuple{()},AllAddresses}
)
    return values
end
# A binding of a whole argument replaces the markers left in it, which `merge` would reject
# as values set inside it.
function _drop_markers(model::Model, values::VarNamedTuple, new::VarNamedTuple)
    return _map_arguments(model, values) do values, vn, arg
        _covers(new, vn) || return values
        _only_markers(_path_node(values, AbstractPPL.varname_to_optic(vn))) || return values
        return subset(values, filter(k -> !subsumes(vn, k), keys(values)))
    end
end
_only_markers(node) = node isa FromArgument
function _only_markers(pa::VarNamedTuples.PartialArray)
    return all(i -> !pa.mask[i] || _only_markers(pa.data[i]), eachindex(pa.mask))
end
function _only_markers(pt::VarNamedTuples.PartialTuple)
    return all(s -> !s.isset || _only_markers(s.value), pt.data)
end
_only_markers(vnt::VarNamedTuple) = all(_only_markers, values(vnt.data))
_marked(node) = node isa FromArgument
function _marked(pa::VarNamedTuples.PartialArray)
    return any(i -> pa.mask[i] && _marked(pa.data[i]), eachindex(pa.mask))
end
_marked(pt::VarNamedTuples.PartialTuple) = any(s -> s.isset && _marked(s.value), pt.data)
_marked(vnt::VarNamedTuple) = any(_marked, values(vnt.data))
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
# `node` with its markers that `cut` covers removed, or `nothing` for a marker it covers, and
# those it reaches in part split. Stored values stay for `_remove` and `merge`, and an emptied
# array or tuple stays, keeping its type.
const _Partial = Union{
    VarNamedTuple,VarNamedTuples.PartialArray,VarNamedTuples.PartialTuple
}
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
# Whether `cut` reaches nothing in `node` that the walk over every entry below must remove,
# such as an argument's markers, which `_cut_markers` removes where `cut` reaches them in part.
_apart(node, cut) = false
_apart(::FromArgument, ::_Partial) = true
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
# Only entries with markers read the argument, which may lack those bound explicitly.
_resolve(node, arg) = node
_resolve(::FromArgument, arg) = arg
function _resolve(pa::VarNamedTuples.PartialArray, arg)
    _marked(pa) || return VarNamedTuples._concretise_eltype!!(pa)
    # A copy keeps the argument's array type, such as a `ComponentVector`'s fields.
    data = copy(arg)
    for i in CartesianIndices(pa.mask)
        pa.mask[i] && (data = BangBang.setindex!!(data, _resolve(pa.data[i], arg[i]), i))
    end
    return VarNamedTuples.PartialArray(data, copy(pa.mask))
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
    names = keys(node.data)
    resolved = map(names) do k
        if _marked(node.data[k])
            _resolve(node.data[k], getproperty(arg, k))
        else
            node.data[k]
        end
    end
    return VarNamedTuple(NamedTuple{names}(resolved))
end

function _anymissing(x)
    x === missing && return true
    return _missing_in_type(typeof(x)) !== false &&
           any(e -> _anymissing(last(e)), _entries(x))
end
# The entries that an address can reach inside `x`, as `key => value` pairs.
_entries(x::Union{AbstractArray,Tuple}) = pairs(x)
_entries(x::AbstractDict) = pairs(x)
_entries(x) = (k => getproperty(x, k) for k in _fieldnames(x))
# The fields an address can name in `x`; arrays and tuples are addressed by position.
_fieldnames(x) = propertynames(x)
_fieldnames(::Union{AbstractArray,Tuple}) = ()
_child_optic(k::Integer) = AbstractPPL.Index((k,), (;))
_child_optic(k::CartesianIndex) = AbstractPPL.Index(Tuple(k), (;))
_child_optic(k::Symbol) = AbstractPPL.Property{k}()

"""
    init!!(
        [rng::Random.AbstractRNG,]
        model::Model,
        varinfo::AbstractVarInfo,
        init_strategy::AbstractInitStrategy,
        [transform_strategy::AbstractTransformStrategy=UnlinkAll(),]
    )

Evaluate `model` with the given initialisation and transform strategies, resetting and
filling the accumulators in `varinfo`. Parameter values are recorded only if a value
accumulator is present.

`transform_strategy` controls the output representation and defaults to `UnlinkAll()`.

Returns a tuple of the model's return value, plus the updated `varinfo` object.
"""
function init!!(
    rng::Random.AbstractRNG,
    model::Model,
    vi::AbstractVarInfo,
    init_strategy::AbstractInitStrategy,
    transform_strategy::AbstractTransformStrategy=UnlinkAll(),
)
    ctx = InitContext(rng, init_strategy, transform_strategy)
    model = DynamicPPL.setleafcontext(model, ctx)
    return DynamicPPL.evaluate_nowarn!!(model, vi)
end
function init!!(
    model::Model,
    vi::AbstractVarInfo,
    init_strategy::AbstractInitStrategy=InitFromPrior(),
    transform_strategy::AbstractTransformStrategy=UnlinkAll(),
)
    return init!!(Random.default_rng(), model, vi, init_strategy, transform_strategy)
end

"""
    evaluate!!(model::Model, varinfo)

Evaluate the `model` with the given `varinfo`, wrapping it in a `ThreadSafeVarInfo` if the
model is marked as needing threadsafe evaluation.

!!! warning
    The semantics of this method are complicated. We **strongly** recommend that users do
    *not* use this method unless absolutely necessary. In the future this method will be
    deprecated and removed. As far as possible (and it should **always** be possible --
    please open an issue if you do not know how to adapt your code!) you should use the
    five-argument `init!!([rng,] model, ::VarInfo, init_strategy,
    transform_strategy)` method, which has more explicit semantics and allows you to have
    more control over each part of the evaluation process.

The exact semantics depend on the `model`'s context. Fundamentally, this method executes the
model evaluation function (i.e., the function used to define the model) using the given
`varinfo` as an argument. At each tilde-statement, `tilde_assume!!` or `tilde_observe!!` is
called, whose behaviour depends on the model's context.

Broadly speaking, if the leaf context is an `InitContext`, then this function:

- uses the initialisation strategy inside the `InitContext`;
- uses the transform strategy inside the `InitContext`;
- uses the accumulators inside `varinfo` (resetting them before evaluation);
- overwrites the values in `varinfo` with the new values obtained from the initialisation strategy.

If the leaf context is a `DefaultContext`, then this function:

- uses the values inside the `varinfo` as the initialisation strategy;
- derives a transform strategy from the `varinfo`'s stored variables (if a linked variable is
  stored, then the transform strategy will treat that variable as linked; likewise for
  unlinked)
- uses the accumulators inside `varinfo` (resetting them before evaluation);
- records the values of executed sites in the reset value accumulator, omitting sites
  that are no longer executed.

The long-term plan for this method is to:

- Replace `DefaultContext` with `InitContext` by splitting up the functionality of `DefaultContext`
  into its constituent components
- Remove the `VarInfo` argument, and instead use only an `AccumulatorTuple`
- Separate the initialisation and transform strategies into separate arguments, instead of storing
  them inside the model's context.
"""
function AbstractPPL.evaluate!!(model::Model, varinfo::AbstractVarInfo)
    @warn (
        "Calling `evaluate!!(model, varinfo)` directly is not recommended and will be" *
        " deprecated in the future. Please switch to using `init!!([rng,] model," *
        " ::VarInfo, init_strategy, transform_strategy)` instead, which" *
        " has more explicit semantics and allows you to have more control over each" *
        " part of the evaluation process. Please see the DynamicPPL documentation" *
        " for more details: https://turinglang.org/DynamicPPL.jl/stable/evaluation"
    ) maxlog = 5
    return DynamicPPL.evaluate_nowarn!!(model, varinfo)
end

"""
    evaluate_nowarn!!(model::Model, varinfo)

This is the same as `evaluate!!(model, varinfo)` but without the deprecation warning.

!!! warning
    This is meant for internal use in DynamicPPL.jl only! If you rely on this method in your
    code, please note that it may break at any time.
"""
function evaluate_nowarn!!(model::Model, varinfo::AbstractVarInfo)
    if leafcontext(model.context) isa DefaultContext
        values, strategy = if hasacc(varinfo, Val(VECTORVAL_ACCNAME))
            copy(get_vector_values(varinfo)),
            infer_transform_strategy_from_values(get_vector_values(varinfo))
        else
            VarNamedTuple(), UnlinkAll()
        end
        ctx = InitContext(InitFromParams(values, nothing), strategy)
        model = setleafcontext(model, ctx)
    end
    return if requires_threadsafe(model)
        # Use of float_type_with_fallback(eltype(x)) is necessary to deal with cases where x is
        # a gradient type of some AD backend.
        param_eltype = DynamicPPL.get_param_eltype(varinfo, model.context)
        wrapper = ThreadSafeVarInfo(varinfo, param_eltype)
        result, wrapper_new = _evaluate!!(model, wrapper)
        # TODO(penelopeysm): If seems that if you pass a TSVI to this method, it
        # will return the underlying VI, which is a bit counterintuitive (because
        # calling TSVI(::TSVI) returns the original TSVI, instead of wrapping it
        # again).
        accs = map(getaccs(wrapper_new)) do acc
            if acc isa TSVNTAccumulator
                VNTAccumulator{accumulator_name(acc)}(acc.f, acc.values)
            else
                acc
            end
        end
        return result, setaccs!!(wrapper_new.varinfo, accs)
    else
        _evaluate!!(model, resetaccs!!(varinfo))
    end
end

"""
    _evaluate!!(model::Model, varinfo)

Evaluate the `model` with the given `varinfo`.

This function does not wrap the varinfo in a `ThreadSafeVarInfo`. It also does not
reset the log probability of the `varinfo` before running.
"""
function _evaluate!!(model::Model, varinfo::AbstractVarInfo)
    args, kwargs = make_evaluate_args_and_kwargs(model, varinfo)
    return model.f(args...; kwargs...)
end

"""
    make_evaluate_args_and_kwargs(model, varinfo)

Return the arguments and keyword arguments to be passed to the evaluator of the model, i.e. `model.f`e.
"""
@generated function make_evaluate_args_and_kwargs(
    model::Model{_F,argnames,defaultnames,lhs}, varinfo::AbstractVarInfo
) where {_F,argnames,defaultnames,lhs}
    # Call the helpers by name, not as `$f`: interpolation reads the binding in the
    # generator's world, which predates `convert_model_argument` (an error since Julia 1.12).
    # Tilde-statements write only into arguments on their left-hand side, so only those
    # are copied when they can hold `missing`.
    function prepare(var, source)
        eltype = :(get_param_eltype(varinfo, model.context))
        value = :(model.$source.$var)
        var in lhs || return :(convert_covariate($eltype, $value))
        return :(prepare_model_argument(
            model, $(VarName{var}()), convert_model_argument($eltype, $value)
        ))
    end
    unwrap_args = [prepare(var, :args) for var in argnames]
    prepare_kwargs = [prepare(var, :defaults) for var in defaultnames]
    return quote
        args = (model, varinfo, $(unwrap_args...))
        kwargs = NamedTuple{defaultnames}(($(prepare_kwargs...),))
        return args, kwargs
    end
end

"""
    prepare_model_argument(model::Model, name::VarName, value)

Return the value of the argument `name` that the model body sees: `value` itself when it is
observed whole, the bound value itself when `name` is bound whole, and otherwise a copy of
`value` holding the partial bindings of `model` at `name`, so that evaluation never writes
into the caller's argument. A `missing` `value` takes storage from the bindings instead, or
stays `missing` when they give none. A `value` other than the model's own argument is
already a copy, and is written into.
"""
function prepare_model_argument(model::Model, name::VarName, value)
    # Argument bindings enter the body like passed data, so code before a tilde-statement sees
    # body transforms of them; a conditioned tilde-statement observes the transformed value, a
    # fixed one restores the bound value.
    # Other left-hand-side variables are bound by `condition` and `fix` at their tilde.
    (; values) = model.bindings
    conditioned, fixed = _node_at(values.conditioned, name), _node_at(values.fixed, name)
    # `fix` rejects any position under a marker.
    conditioned isa FromArgument && return value
    _iswhole(conditioned) && return conditioned
    _iswhole(fixed) && return fixed
    base = if _isabsent(value)
        something(_storage(conditioned), _storage(fixed), value)
    elseif value === arguments(model)[AbstractPPL.getsym(name)]
        deepcopy(value)
    else
        value
    end
    # Without storage, the tilde-statements read the bindings themselves.
    _isabsent(base) && return value
    shown = k -> prefix(model.context, k)
    conditioned, fixed = map(
        n -> _shaped(n, base, name, shown, Val(false)), (conditioned, fixed)
    )
    return _write_bound(_write_bound(base, conditioned), fixed)
end

# Whether the argument at the root of `vn` holds its bindings when the body runs, as
# `prepare_model_argument` writes them.
function _holds_bindings(model::Model, vn::VarName)
    inargnames(vn, model) || return false
    sym = AbstractPPL.getsym(vn)
    _isabsent(arguments(model)[sym]) || return true
    (; conditioned, fixed) = model.bindings.values
    return _fills(_node_at(conditioned, VarName{sym}())) ||
           _fills(_node_at(fixed, VarName{sym}()))
end
# A whole value, or a binding with storage, gives an absent argument a value.
_fills(node) = _iswhole(node)
_fills(node::VarNamedTuples.PartialArray) = !(node.data isa VarNamedTuples.GrowableArray)

function _node_at(values::VarNamedTuple, vn::VarName)
    return overlaps(values, vn) ? VarNamedTuples._getindex_optic(values, vn) : nothing
end
# Only a plain bound value replaces the argument. Any node, even one for which `haskey`
# holds, writes its positions into a copy, so the argument keeps the rest.
_iswhole(node) = true
function _iswhole(
    ::Union{Nothing,VarNamedTuple,VarNamedTuples.PartialArray,VarNamedTuples.PartialTuple}
)
    return false
end
# Storage for an absent argument: `missing` wherever the binding leaves a position unbound.
_storage(node) = nothing
function _storage(node::VarNamedTuples.PartialArray)
    node.data isa VarNamedTuples.GrowableArray && return nothing
    return fill!(similar(node.data, Union{Missing,eltype(node.data)}), missing)
end

# Write the set positions of a binding node into `dest`.
_write_bound(dest, value) = value
_write_bound(dest, ::Union{Nothing,FromArgument}) = dest
_write_bound(dest, ::VarNamedTuples.PartialArray{FromArgument}) = dest
function _write_bound(dest, node::VarNamedTuples.PartialArray)
    for i in CartesianIndices(node.mask)
        node.mask[i] || continue
        ix = Tuple(i)
        dest = BangBang.setindex!!(dest, _write_bound(dest[ix...], node.data[i]), ix...)
    end
    return dest
end
function _write_bound(dest, node::VarNamedTuples.PartialTuple)
    for (i, slot) in enumerate(node.data)
        slot.isset || continue
        dest = BangBang.setindex!!(dest, _write_bound(dest[i], slot.value), i)
    end
    return dest
end
function _write_bound(dest, node::VarNamedTuple)
    for k in keys(node.data)
        dest = BangBang.setproperty!!(
            dest, k, _write_bound(getproperty(dest, k), node.data[k])
        )
    end
    return dest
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

"""
    get_param_eltype(varinfo::AbstractVarInfo, context::AbstractContext)

Get the element type of the parameters being used to evaluate a model, using a `varinfo`
under the given `context`. For example, when evaluating a model with ForwardDiff AD, this
should return `ForwardDiff.Dual`.

For `InitContext`, query its initialisation strategy. For other leaf contexts, infer
this type from recorded vectorised values, or return `Union{}` if no value accumulator
is present. Parent contexts delegate to their child context.

See the docstring of `get_param_eltype(strategy::AbstractInitStrategy)` for the
strategy interface.
"""
function get_param_eltype(vi::AbstractVarInfo, ctx::AbstractParentContext)
    return get_param_eltype(vi, DynamicPPL.childcontext(ctx))
end
function get_param_eltype(vi::AbstractVarInfo, ::AbstractContext)
    hasacc(vi, Val(VECTORVAL_ACCNAME)) || return Union{}
    return get_param_eltype(InitFromParams(get_vector_values(vi), nothing))
end
function get_param_eltype(::AbstractVarInfo, ctx::InitContext)
    return get_param_eltype(ctx.strategy)
end

"""
    getargnames(model::Model)

Get a tuple of the argument names of the `model`.
"""
getargnames(model::Model{_F,argnames}) where {argnames,_F} = argnames

"""
    nameof(model::Model)

Get the name of the `model` as `Symbol`.
"""
Base.nameof(model::Model) = Symbol(model.f)
Base.nameof(model::Model{<:Function}) = nameof(model.f)

"""
    rand([rng=Random.default_rng()], model::Model)

Sample a `VarNamedTuple` of raw values from the prior of `model`.
"""
function Base.rand(rng::Random.AbstractRNG, model::Model)
    vi = VarInfo((RawValueAccumulator(false),))
    vi = last(init!!(rng, model, vi, InitFromPrior(), UnlinkAll()))
    return get_raw_values(vi)
end
Base.rand(model::Model) = rand(Random.default_rng(), model)

"""
    logjoint(model::Model, params)
    logjoint(model::Model, init_strategy::AbstractInitStrategy)
    logjoint(model::Model, varinfo::AbstractVarInfo)

Return the log joint probability of variables `params` for the probabilistic `model`, or the
log joint of the data in `varinfo` if provided.

`params` is wrapped in `InitFromParams(params, nothing)`, so every random variable must be
given. To control how missing values are filled, pass an `AbstractInitStrategy` instead, such
as `InitFromParams(params, InitFromPrior())`. With a random fallback, each call draws the
missing values afresh and scores that draw; it does not marginalise them out.

Note that this probability always refers to the parameters in unlinked space, i.e., the
return value of `logjoint` does not depend on whether `VarInfo` has been linked or not.

See also [`logprior`](@ref) and [`loglikelihood`](@ref).

# Examples
```jldoctest; setup=:(using Distributions)
julia> @model function demo(x)
           m ~ Normal()
           for i in eachindex(x)
               x[i] ~ Normal(m, 1.0)
           end
       end
demo (generic function with 2 methods)

julia> # Using a `NamedTuple`.
       logjoint(demo([1.0]), (m = 100.0, ))
-9902.33787706641

julia> # Using a `OrderedDict`.
       logjoint(demo([1.0]), OrderedDict(@varname(m) => 100.0))
-9902.33787706641

julia> # Truth.
       logpdf(Normal(100.0, 1.0), 1.0) + logpdf(Normal(), 100.0)
-9902.33787706641
```
"""
function logjoint(model::Model, init_strategy::AbstractInitStrategy)
    vi = VarInfo(AccumulatorTuple(LogPriorAccumulator(), LogLikelihoodAccumulator()))
    return getlogjoint(last(init!!(model, vi, init_strategy, UnlinkAll())))
end
function logjoint(model::Model, params)
    return logjoint(model, InitFromParams(params, nothing))
end
function logjoint(model::Model, varinfo::AbstractVarInfo)
    return logjoint(model, get_values(varinfo))
end

"""
    logprior(model::Model, params)
    logprior(model::Model, init_strategy::AbstractInitStrategy)
    logprior(model::Model, varinfo::AbstractVarInfo)

Return the log prior probability of variables `params` for the probabilistic `model`, or the
log prior of the data in `varinfo` if provided. As with [`logjoint`](@ref), an
`AbstractInitStrategy` can be passed in place of `params`.

Note that this probability always refers to the parameters in unlinked space, i.e., the
return value of `logprior` does not depend on whether `VarInfo` has been linked or not.

See also [`logjoint`](@ref) and [`loglikelihood`](@ref).

# Examples
```jldoctest; setup=:(using Distributions)
julia> @model function demo(x)
           m ~ Normal()
           for i in eachindex(x)
               x[i] ~ Normal(m, 1.0)
           end
       end
demo (generic function with 2 methods)

julia> # Using a `NamedTuple`.
       logprior(demo([1.0]), (m = 100.0, ))
-5000.918938533205

julia> # Using a `OrderedDict`.
       logprior(demo([1.0]), OrderedDict(@varname(m) => 100.0))
-5000.918938533205

julia> # Truth.
       logpdf(Normal(), 100.0)
-5000.918938533205
```
"""
function logprior(model::Model, init_strategy::AbstractInitStrategy)
    vi = VarInfo(AccumulatorTuple(LogPriorAccumulator()))
    return getlogprior(last(init!!(model, vi, init_strategy, UnlinkAll())))
end
function logprior(model::Model, params)
    return logprior(model, InitFromParams(params, nothing))
end
function logprior(model::Model, varinfo::AbstractVarInfo)
    return logprior(model, get_values(varinfo))
end

"""
    loglikelihood(model::Model, params)
    loglikelihood(model::Model, init_strategy::AbstractInitStrategy)
    loglikelihood(model::Model, varinfo::AbstractVarInfo)

Return the log likelihood of variables `params` for the probabilistic `model`, or the log
likelihood of the data in `varinfo` if provided. As with [`logjoint`](@ref), an
`AbstractInitStrategy` can be passed in place of `params`.

See also [`logjoint`](@ref) and [`logprior`](@ref).

# Examples
```jldoctest; setup=:(using Distributions)
julia> @model function demo(x)
           m ~ Normal()
           for i in eachindex(x)
               x[i] ~ Normal(m, 1.0)
           end
       end
demo (generic function with 2 methods)

julia> # Using a `NamedTuple`.
       loglikelihood(demo([1.0]), (m = 100.0, ))
-4901.418938533205

julia> # Using a `OrderedDict`.
       loglikelihood(demo([1.0]), OrderedDict(@varname(m) => 100.0))
-4901.418938533205

julia> # Truth.
       logpdf(Normal(100.0, 1.0), 1.0)
-4901.418938533205
"""
function Distributions.loglikelihood(model::Model, init_strategy::AbstractInitStrategy)
    vi = VarInfo(AccumulatorTuple(LogLikelihoodAccumulator()))
    return getloglikelihood(last(init!!(model, vi, init_strategy, UnlinkAll())))
end
function Distributions.loglikelihood(model::Model, params)
    return loglikelihood(model, InitFromParams(params, nothing))
end
function Distributions.loglikelihood(model::Model, varinfo::AbstractVarInfo)
    return loglikelihood(model, get_values(varinfo))
end

# Implemented & documented in DynamicPPLMCMCChainsExt
function predict end

"""
    returned(model::Model, parameters...)
    returned(model::Model, init_strategy::AbstractInitStrategy)

Initialise a `model` using the given `parameters`, or the given `init_strategy`, and return
the model's return value. The
parameters must be provided in a format that can be wrapped in an `InitFromParams`, i.e.,
`InitFromParams(parameters..., nothing)` must be a valid `AbstractInitStrategy` (where
`nothing` is the fallback strategy to use if parameters are not provided).

As far as DynamicPPL is concerned, `parameters` can be a singular `NamedTuple`,
`VarNamedTuple`, `ParamsWithStats` or `AbstractDict{<:VarName}`; however this method is left
flexible to allow for other packages that wish to extend `InitFromParams`. With a random
fallback in `init_strategy`, each call draws the missing values afresh.

# Example
```jldoctest
julia> using DynamicPPL, Distributions

julia> @model function demo()
           m ~ Normal()
           return (mp1 = m + 1,)
       end
demo (generic function with 2 methods)

julia> model = demo();

julia> returned(model, (; m = 1.0))
(mp1 = 2.0,)

julia> returned(model, Dict{VarName,Float64}(@varname(m) => 2.0))
(mp1 = 3.0,)
```
"""
function returned(model::Model, init_strategy::AbstractInitStrategy)
    return first(init!!(model, VarInfo(AccumulatorTuple()), init_strategy, UnlinkAll()))
end
function returned(model::Model, parameters...)
    # Note: we can't use `fix(model, parameters)` because
    # https://github.com/TuringLang/DynamicPPL.jl/issues/1097
    return returned(model, InitFromParams(parameters..., nothing))
end

function AbstractPPL.evaluate!!(model::Model, context::AbstractContext, vi::AbstractVarInfo)
    return evaluate_nowarn!!(setleafcontext(model, context), vi)
end
