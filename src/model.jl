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
    return Model{T,lhs}(f, args, defaults, context, NO_BINDINGS)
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
with its underlying context set to `context`.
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

julia> # There's also an option using `|` by letting the right-hand side be a tuple
       # with elements of type `Pair{<:VarName}`, i.e. `vn => value` with `vn isa VarName`.
       conditioned_model_pairs = model | (@varname(x) => 100.0);

julia> m, x = conditioned_model_pairs(); (m != 1.0 && x == 100.0)
true
```

## Condition only a part of a multivariate variable

A binding cannot hold `missing` or `nothing`; bind only the parts to observe, and use
[`decondition`](@ref) to make a conditioned part latent again.

However, note that in this case each element of the multivariate random variable must be on
its own tilde-statement. In other words, if we write `m ~ MvNormal(...)`, then we cannot
condition on only `m[1]`. Attempting to do so may abort model evaluation with an unrelated
`DimensionMismatch`, or the conditioning may be silently ignored, with `m` sampled afresh.
(In principle, for some distributions this can be possible, specifically when the
distribution can be factorised into independent components, like an MvNormal with a
diagonal covariance matrix. However, this is not currently implemented.)

```jldoctest condition
julia> @model function demo_mv(::Type{TV}=Float64) where {TV}
           m = Vector{TV}(undef, 2)
           m[1] ~ Normal()
           m[2] ~ Normal()
           return m
       end
demo_mv (generic function with 3 methods)

julia> model = demo_mv();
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
    return _bind(Condition, model, _make_condfix_values(model, values...))
end
function AbstractPPL.condition(model::Model; values...)
    return _bind(Condition, model, VarNamedTuple(NamedTuple(values)))
end

"""
    _make_condfix_values(model, vals...)

Convert different types of input to a `VarNamedTuple` of values, suitable for storage in the
bindings of `model`.

This handles all the cases where `vals` is either already a `NamedTuple` or `AbstractDict`
(e.g. `model | (x=1, y=2)`), as well as if they are splatted (e.g.
`condition(model, :x => 1, :y => 2)`). An `@of`/`of` template may come last. An indexed
partial address takes its storage from the template, an existing binding of its root, or the
model argument of that name.
"""
_make_condfix_values(::Model, values::NamedTuple) = VarNamedTuple(values)
_make_condfix_values(::Model, values::VarNamedTuple) = values
function _make_condfix_values(model::Model, values...)
    template = (;)
    if !isempty(values) && last(values) isa Type{<:AbstractPPL.OfType}
        template = zero(last(values))
        values = Base.front(values)
    end
    return _add_values(model, VarNamedTuple(), values, template)
end

"""
    decondition(model::Model)
    decondition(model::Model, variables...)

Return a `Model` for which `variables...` are _not_ conditioned on. If no `variables` are
provided, then all conditioned variables will be removed.

Removal also makes argument observations at `variables` latent, and reaches the bindings of
submodels when they are evaluated.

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

julia> using DynamicPPL.AbstractPPL: @of, of

julia> conditioned_model = condition(
           demo_mv(), @varname(m[1:2]) => [1.0, 2.0], @of(m = of(Array, 2))
       );

julia> deconditioned_model = decondition(conditioned_model, @varname(m[1]));

julia> keys(rand(deconditioned_model))
1-element Vector{VarName}:
 m[1]

julia> deconditioned_model()[2]
2.0
```
"""
function AbstractPPL.decondition(model::Model, syms::Union{Symbol,VarName}...)
    return _unbind(Condition, model, syms...)
end

"""
    conditioned(model::Model)

Return the conditioned values in `model`, including its argument observations.
Observations held by submodels built in the model body are not included.

# Examples
```jldoctest
julia> using Distributions

julia> using DynamicPPL: conditioned, prefix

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

julia> # Argument observations are listed too, under the model's prefix.
       @model obs(y) = y ~ Normal();

julia> conditioned(prefix(obs(1.0), @varname(a)))
VarNamedTuple
└─ a => VarNamedTuple
        └─ y => 1.0
```
"""
function conditioned(model::Model)
    # Bindings mark the argument positions they replace, so that whole argument values never
    # meet bindings inside them in `merge`, which rejects such mixed depths.
    observed = model.bindings.observed
    markers = (observed, model.bindings.deconditioned...)
    return merge(_argument_observations(model, markers), observed)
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
    return _bind(Fix, model, _make_condfix_values(model, values...))
end
function AbstractPPL.fix(model::Model; values...)
    return _bind(Fix, model, VarNamedTuple(NamedTuple(values)))
end

"""
    unfix(model::Model)
    unfix(model::Model, variables...)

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
AbstractPPL.unfix(model::Model, syms::Union{Symbol,VarName}...) =
    _unbind(Fix, model, syms...)

"""
    fixed(model::Model)

Return the fixed values in `model`.
Values fixed by submodels built in the model body are not included.

# Examples
```jldoctest
julia> using Distributions

julia> using DynamicPPL: fixed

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

```
"""
fixed(model::Model) = model.bindings.fixed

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
function prefix(model::Model, x::VarName)
    bindings = prefix_cond_and_fixed_variables(model.bindings, x)
    return _rebuild(model; context=PrefixContext(x, model.context), bindings)
end
function prefix(model::Model, ::Val{sym}) where {sym}
    return prefix(model, VarName{sym}())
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

Return the value of the argument `name` that the model body sees: `value` itself, or a copy
holding the conditioned and fixed values of `model` at `name` when any binding or removal
touches it, so that evaluation never writes into the caller's argument. A `value` other than
the model's own argument is already a copy, and is written into.
"""
function prepare_model_argument(model::Model, name::VarName, value)
    vn = prefix(model.context, name)
    b = model.bindings
    _touches(b.observed, b.deconditioned, vn) ||
        _touches(b.fixed, b.unfixed, vn) ||
        return value
    observed, fixed = _node_at(b.observed, vn), _node_at(b.fixed, vn)
    _iswhole(observed) && return observed
    _iswhole(fixed) && return fixed
    base = if _isabsent(value)
        something(_storage(observed), _storage(fixed), value)
    elseif value === arguments(model)[AbstractPPL.getsym(name)]
        deepcopy(value)
    else
        value
    end
    # Without storage, the tilde-statements read the bindings themselves.
    _isabsent(base) && return value
    return _write_bound(_write_bound(base, observed), fixed)
end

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
_write_bound(dest, ::Nothing) = dest
function _write_bound(dest, node::VarNamedTuples.PartialArray)
    for i in eachindex(node.mask)
        node.mask[i] || continue
        dest = BangBang.setindex!!(dest, _write_bound(dest[i], node.data[i]), i)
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
function _touches(values::VarNamedTuple, markers::Tuple, vn::VarName)
    return overlaps(values, vn) || any(m -> _reaches(m, vn), markers)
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

# ── Bindings ──────────────────────────────────────────────────────────────────

# Each role, `Condition` and `Fix`, has a `VarNamedTuple` of bound values and a tuple of
# removal markers; no name is bound in both roles. Values are keyed by the names that
# `prefix(model.context, vn)` gives at the tilde-statement. A marker is `nothing` for every
# name, an absolute name, or the one `VarNamedTuple` that holds `true` at removed addresses
# of the model's own arguments. Markers make argument observations latent and reach the
# bindings of submodels when the submodel is entered.
const NO_BINDINGS = (;
    observed=VarNamedTuple(), fixed=VarNamedTuple(), deconditioned=(), unfixed=()
)

# The fields that hold a role's values and its markers.
_fields(::Type{Condition}) = (:observed, :deconditioned)
_fields(::Type{Fix}) = (:fixed, :unfixed)
function _with_role(model::Model, ::Type{CF}, values, markers) where {CF}
    role = NamedTuple{_fields(CF)}((values, markers))
    return _rebuild(model; bindings=merge(model.bindings, role))
end

# Values enter a role only here, where every input is checked.
_bind(::Type{<:ConditionOrFix}, model::Model, ::VarNamedTuple{()}) = model
function _bind(::Type{CF}, model::Model, new::VarNamedTuple) where {CF<:ConditionOrFix}
    new = _bind_fields(model, new, nothing)
    _check_binding(CF, model, new)
    old, markers = model.bindings[_fields(CF)]
    values = merge(old, new)
    map(arg -> _check_argument_size(model, values, arg), Val.(args_on_lhs(model)))
    return _with_role(model, CF, values, _unmark(markers, new))
end

# A `NamedTuple` bound at a variable, record or submodel address binds its fields, as
# `@varname(s.a) => 0.3` does; at an argument it is the argument's value.
_bind_fields(::Model, value, vn) = value
function _bind_fields(model::Model, value::Union{NamedTuple,VarNamedTuple}, vn)
    own_prefix = last(extract_prefixes(model.context))
    if vn !== nothing &&
        (own_prefix === nothing || vn != own_prefix && subsumes(own_prefix, vn))
        name = own_prefix === nothing ? vn : AbstractPPL.unprefix(vn, own_prefix)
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
    other = CF === Fix ? model.bindings.observed : model.bindings.fixed
    observations = CF === Fix ? _argument_observations(model) : VarNamedTuple()
    mapreduce(&, new; init=true) do (vn, value)
        _hasmissing(value) && _throw_binding(
            vn,
            ": a binding cannot hold `missing` or `nothing`; use `",
            CF === Fix ? :unfix : :decondition,
            "` to make it latent",
        )
        overlaps(other, vn) && _throw_binding(
            vn, " is already bound in the other role; remove that binding first"
        )
        overlaps(observations, vn) && _throw_binding(
            vn, " is an argument observation; `decondition` it before fixing it"
        )
        inargnames(_unprefixed(model, vn), model) &&
            !_is_own_argument(model, vn) &&
            _throw_binding(vn, " is a covariate; covariates cannot be bound")
        return true
    end
    return nothing
end
@noinline _throw_binding(vn, msg...) = throw(ArgumentError(string("`", vn, "`", msg...)))

_hasmissing(x) = x === missing || x === nothing
_hasmissing(x::Union{AbstractArray,Tuple,NamedTuple}) = any(_hasmissing, x)
_hasmissing(::AbstractArray{<:Number}) = false

# Evaluation writes a partial binding of an argument array into a copy of the argument, so
# the binding must have the argument's shape.
function _check_argument_size(model::Model, values::VarNamedTuple, ::Val{sym}) where {sym}
    arg = arguments(model)[sym]
    node = _node_at(values, prefix(model.context, VarName{sym}()))
    arg isa AbstractArray && node isa VarNamedTuples.PartialArray || return nothing
    size(node.data) == size(arg) || throw(
        ArgumentError(
            "a partial binding of argument `$sym` must have its size $(size(arg))"
        ),
    )
    return nothing
end

# Removing everything leaves the one marker that covers every name.
function _unbind(::Type{CF}, model::Model) where {CF<:ConditionOrFix}
    return _with_role(model, CF, VarNamedTuple(), (nothing,))
end
function _unbind(::Type{CF}, model::Model, syms...) where {CF<:ConditionOrFix}
    vns = Iterators.flatten(
        map(s -> _removal_addresses(model, s isa Symbol ? VarName{s}() : s), syms)
    )
    values, markers = old = Tuple(model.bindings[_fields(CF)])
    for vn in vns
        values = _remove(values, vn)
        markers = _mark(CF, markers, model, vn)
    end
    (values, markers) === old && return model
    return _with_role(model, CF, values, markers)
end

# Names compare by `subsumes`, which cannot resolve `begin` and `end` and reads a Boolean mask
# as integers. Both resolve against the model argument they index, the only value of known
# shape, and a mask becomes an address for each position it selects. Elsewhere the name stays
# as given: it may name a submodel's argument, against which the submodel resolves it.
function _removal_addresses(model::Model, vn::VarName)
    vn = _resolved(model, vn)
    local_vn = _unprefixed(model, vn)
    _needs_shape(AbstractPPL.getoptic(local_vn)) || return (vn,)
    arg = get(arguments(model), AbstractPPL.getsym(local_vn), missing)
    _isabsent(arg) && return (vn,)
    # Indexing the argument checks a mask's shape, as Julia does.
    part = AbstractPPL.getoptic(local_vn)(arg)
    mark = part isa AbstractArray ? map(Returns(true), part) : true
    local_vns = keys(templated_setindex!!(VarNamedTuple(), mark, local_vn, arg))
    return map(v -> _with_own_prefix(model, v), local_vns)
end
# `vn` with `begin` and `end` resolved against the model argument it indexes, if any.
function _resolved(model::Model, vn::VarName)
    local_vn = _unprefixed(model, vn)
    _needs_shape(AbstractPPL.getoptic(local_vn)) || return vn
    arg = get(arguments(model), AbstractPPL.getsym(local_vn), missing)
    _isabsent(arg) && return vn
    return _with_own_prefix(model, AbstractPPL.concretize(local_vn, arg))
end
function _with_own_prefix(model::Model, vn::VarName)
    own_prefix = last(extract_prefixes(model.context))
    return own_prefix === nothing ? vn : AbstractPPL.prefix(vn, own_prefix)
end
_needs_shape(::AbstractPPL.Iden) = false
_needs_shape(optic::AbstractPPL.Property) = _needs_shape(optic.child)
function _needs_shape(optic::AbstractPPL.Index)
    shaped(i) = i isa AbstractPPL.DynamicIndex || i isa AbstractArray{Bool}
    return any(shaped, optic.ix) || _needs_shape(optic.child)
end

# Remove the values bound at or below `vn`.
function _remove(values::VarNamedTuple, vn::VarName)
    optic = AbstractPPL.Property{AbstractPPL.getsym(vn)}(AbstractPPL.getoptic(vn))
    _indexes_record(values, optic) && throw(
        ArgumentError(
            "`$vn` indexes a value bound field by field; remove its fields by name"
        ),
    )
    overlaps(values, vn) || return values
    _needs_shape(AbstractPPL.getoptic(vn)) && throw(
        ArgumentError(
            "`$vn`: `begin`, `end` and Boolean masks resolve only against the value of a " *
            "model argument; name the positions instead",
        ),
    )
    kept = _without(values, k -> subsumes(vn, k))
    # Throw rather than split a stored value: splitting blocks, records or values of unknown
    # extent can remove more or less than `vn` names.
    overlaps(kept, vn) && _throw_part_of_binding(vn, kept)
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
function _without(values::VarNamedTuple, drop)
    ks = keys(values)
    return any(drop, ks) ? subset(values, filter(!drop, ks)) : values
end
@noinline function _throw_part_of_binding(vn, values)
    reached = filter(k -> overlaps(subset(values, (k,)), vn), keys(values))
    throw(
        ArgumentError(
            "`$vn` reaches the value bound at `$(join(reached, "`, `"))` without naming " *
            "that address or one above it; remove that value by its address, or bind its " *
            "parts separately to remove them one by one",
        ),
    )
end

# A marker covers `vn` when it removes all of it, and reaches `vn` when it removes any part.
# `vn` is an argument address, which a name marker covers whole or misses, as `_cut!` notes.
_covers(marker::Nothing, ::VarName) = true
_covers(marker::VarName, vn::VarName) = subsumes(marker, vn)
_covers(markers::VarNamedTuple, vn::VarName) = VarNamedTuples.covers(markers, vn)
_reaches(::Nothing, ::VarName) = true
_reaches(marker::VarName, vn::VarName) = subsumes(marker, vn) || subsumes(vn, marker)
_reaches(markers::VarNamedTuple, vn::VarName) = overlaps(markers, vn)
# The marked addresses within `vn`. Marked argument addresses are compared by storage, as
# `_reaches` compares them: a field of a `ComponentVector` is stored by index.
_marked_below(::Nothing, ::VarName) = ()
_marked_below(marker::VarName, vn::VarName) = subsumes(vn, marker) ? (marker,) : ()
function _marked_below(markers::VarNamedTuple, vn::VarName)
    return filter(k -> overlaps(subset(markers, (k,)), vn), keys(markers))
end

# A binding at or above a marked argument address unmarks it. Other markers also reach
# submodels, so they stay.
_unmark(::Tuple{}, ::VarNamedTuple) = ()
function _unmark(markers::Tuple, new::VarNamedTuple)
    vns = keys(new)
    bound(k) = any(vn -> subsumes(vn, k), vns)
    markers = map(m -> m isa VarNamedTuple ? _without(m, bound) : m, markers)
    return filter(m -> !(m isa VarNamedTuple && isempty(m)), markers)
end

# Mark `vn` as removed, unless a marker covers it. An address in the model's own arguments is
# marked only where it removes an argument observation; any other name may reach a
# submodel's bindings.
function _mark(::Type{CF}, markers::Tuple, model::Model, vn::VarName) where {CF}
    own = _is_own_argument(model, vn)
    if own && !(CF === Condition && overlaps(_argument_observations(model), vn))
        return markers
    end
    any(m -> _covers(m, vn), markers) && return markers
    # The new marker replaces the names below it.
    markers = filter(m -> !(m isa VarName && subsumes(vn, m)), markers)
    return own ? _mark_argument(markers, model, vn) : (markers..., vn)
end
# Marked argument addresses share one `VarNamedTuple`, so removing many elements of an
# argument keeps one marker type. It is copied: other models share it. A range is marked
# element by element: a later mark that overlaps a block would replace all of it.
function _mark_argument(markers::Tuple, model::Model, vn::VarName)
    i = findfirst(m -> m isa VarNamedTuple, markers)
    set = i === nothing ? VarNamedTuple() : copy(markers[i])
    local_vn = _unprefixed(model, vn)
    part = AbstractPPL.getoptic(local_vn)(arguments(model)[AbstractPPL.getsym(local_vn)])
    mark = part isa AbstractArray ? map(Returns(true), part) : true
    set = templated_setindex!!(set, mark, vn, _argument_template(model, vn))
    return i === nothing ? (set, markers...) : Base.setindex(markers, set, i)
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

# Only the model's own tilde-statements address an argument on the left-hand side of `~`:
# `inherit_bindings` rejects an argument as a submodel's address.
function _is_own_argument(model::Model, vn::VarName)
    return AbstractPPL.getsym(_unprefixed(model, vn)) in args_on_lhs(model)
end

# Argument observations as listed by `conditioned`: the entries of each argument on the
# left-hand side of `~` that a tilde observes, under the model's prefix, less the addresses
# that `markers` remove.
function _argument_observations(model::Model, markers=model.bindings.deconditioned)
    vnt = VarNamedTuple()
    for sym in args_on_lhs(model)
        value = arguments(model)[sym]
        _isabsent(value) && continue
        vnt = _set_observed!!(vnt, value, VarName{sym}(), value, model, markers)
    end
    return _prefix_values(vnt, last(extract_prefixes(model.context)))
end
# Set `x` at `vn`, less its entries that `_allmissing` holds for and the addresses that
# `markers` remove.
function _set_observed!!(vnt, x, vn, template, model, markers)
    pvn = prefix(model.context, vn)
    (_allmissing(x) || any(m -> _covers(m, pvn), markers)) && return vnt
    removed = any(m -> _reaches(m, pvn), markers)
    _anymissing(x) || removed || return templated_setindex!!(vnt, x, vn, template)
    # An array whose entries are each kept or dropped whole is set in one step.
    cut = x isa AbstractArray ? _removed_entries(markers, pvn, x) : nothing
    if cut !== nothing
        keep = map((e, c) -> !c && !_allmissing(e), x, cut)
        if !any(i -> keep[i] && _anymissing(x[i]), eachindex(x))
            return templated_setindex!!(
                vnt, VarNamedTuples.PartialArray(copy(x), keep), vn, template
            )
        end
    end
    for (k, e) in _entries(x)
        vnt = _set_observed!!(
            vnt, e, AbstractPPL.append_optic(vn, _child_optic(k)), template, model, markers
        )
    end
    return vnt
end
# The entries of the array `x` at `vn` that markers remove whole, or `nothing` if a marker
# removes part of an entry.
function _removed_entries(markers::Tuple, vn::VarName, x::AbstractArray)
    cut = fill!(similar(x, Bool), false)
    for m in markers
        _reaches(m, vn) && !_cut!(cut, m, vn) && return nothing
    end
    return cut
end
# Set the entries of `cut` that an argument marker removes whole; `false` if it removes part
# of an entry. A name marker never reaches an argument in part: `inherit_bindings` turns a
# parent's name within a submodel argument into the submodel's argument marker.
_cut!(cut, marker, vn) = false
function _cut!(cut::AbstractArray{Bool}, markers::VarNamedTuple, vn::VarName)
    node = _node_at(markers, vn)
    node isa VarNamedTuples.PartialArray && axes(node.mask) == axes(cut) || return false
    for i in eachindex(cut)
        node.mask[i] || continue
        VarNamedTuples._covers(node.data[i], AbstractPPL.Iden()) || return false
        cut[i] = true
    end
    return true
end
function _anymissing(x)
    x === missing && return true
    return _missing_in_type(typeof(x)) !== false &&
           any(e -> _anymissing(last(e)), _entries(x))
end
# The entries that an address can reach inside `x`, as `key => value` pairs.
_entries(x::Union{AbstractArray,Tuple,NamedTuple}) = pairs(x)
_entries(x) = (k => getproperty(x, k) for k in propertynames(x))
_child_optic(k::Integer) = AbstractPPL.Index((k,), (;))
_child_optic(k::CartesianIndex) = AbstractPPL.Index(Tuple(k), (;))
_child_optic(k::Symbol) = AbstractPPL.Property{k}()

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
    _has_index(AbstractPPL.getoptic(vn)) || return setindex!!(vnt, value, vn)
    root_template = _binding_template(model, vn, template)
    root_template isa NoTemplate &&
        AbstractPPL.is_dynamic(AbstractPPL.getoptic(vn)) &&
        throw(
            ArgumentError(
                "`$vn`: `begin` and `end` need the shape of the value they index; pass a " *
                "template with `@of`, or name the positions instead",
            ),
        )
    value = _convert_exact(_eltype(root_template, AbstractPPL.getoptic(vn)), value, vn)
    new = templated_setindex!!(vnt, value, vn, root_template)
    _isexact(new[vn], value) || throw(
        ArgumentError("`$vn`: $(repr(value)) is not exactly representable in its storage"),
    )
    return new
end

# Storage for the root of `vn`, in the order the docstring of `_make_condfix_values` gives.
function _binding_template(model::Model, vn::VarName, template::NamedTuple)
    sym = AbstractPPL.getsym(vn)
    haskey(template, sym) && return template[sym]
    for values in (model.bindings.observed, model.bindings.fixed)
        haskey(values.data, sym) || continue
        node = values.data[sym]
        # A growable node spans only the positions bound so far, so it cannot size others.
        node isa VarNamedTuples.PartialArray &&
            node.data isa VarNamedTuples.GrowableArray || return node
    end
    return _argument_template(model, vn)
end
function _argument_template(model::Model, vn::VarName)
    name = AbstractPPL.getsym(_unprefixed(model, vn))
    arg = get(arguments(model), name, nothing)
    arg isa Union{AbstractArray,Tuple,NamedTuple} && !_isabsent(arg) || return NoTemplate()
    own_prefix = last(extract_prefixes(model.context))
    own_prefix === nothing && return arg
    # The template skips the prefix, as `PrefixContext` does for a tilde-statement.
    n = optic_skip_length(AbstractPPL.getoptic(own_prefix)) + 1
    return SkipTemplate{n}(arg)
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
