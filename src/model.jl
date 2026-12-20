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

`args_on_lhs` names the arguments that occur on the left-hand side of `~`. Each of their
entries that holds data and no `missing` is observed; the others are latent.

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
    # The markers record each entry's role from the argument here, so the model keeps its own
    # copy of an argument that can hold `missing`: the caller may change its value later.
    own(k, v) = k in lhs && holdsmissing(v) ? _own_copy(v) : v
    args = NamedTuple{keys(args)}(map(own, keys(args), values(args)))
    defaults = NamedTuple{keys(defaults)}(map(own, keys(defaults), values(defaults)))
    model = Model{T,lhs}(f, args, defaults, context, NO_BINDINGS)
    # Construction marks observed argument entries with `FromArgument`. An absent argument
    # (`missing`, `()`, `(;)`) is latent; one holding no `missing` gets one marker matching
    # every address, so data the body appends is observed. Otherwise each entry (rule 2) not
    # wholly `missing` gets a marker, and an entry mixing data and `missing` throws, since
    # roles are decided per entry. Entries the body appends to an argument passed as
    # `missing` are drawn: checking them would cost every latent tilde-statement.
    observations = VarNamedTuple()
    for sym in lhs
        value = arguments(model)[sym]
        _isabsent(value) && continue
        observations = _set_observed!!(observations, value, VarName{sym}())
    end
    return _with_role(model, Condition, observations, VarNamedTuple(), VarNamedTuple())
end
_own_copy(x::Array) = isbitstype(_nonmissing_type(x)) ? copy(x) : deepcopy(x)
_own_copy(x) = deepcopy(x)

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
    condition(model::Model, values...[, template])

Return a `Model` which now treats the variables in `values` as observations.

See also: [`decondition`](@ref), [`conditioned`](@ref)

An entry of a model argument on the left-hand side of `~` is observed if it holds data and
no `missing`; `condition` replaces its value and [`decondition`](@ref) makes it latent.
Names are absolute, including any prefix of `model`. `begin`, `end`, `:` and
`CartesianIndex` in an address take their size from an `@of`/`of` template passed as the
last positional argument, or from the model argument of that name. The rules and laws
listed under [`conditioned`](@ref) hold. Values are not checked against their distributions:
the user must supply values that the distribution on the right of `~` can produce.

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

julia> # A value bound at `inner` itself, rather than at its fields, throws when the
       # submodel is reached:
       (model | (inner = "something else", ))()
ERROR: ArgumentError: `inner` is a submodel's address; bind the submodel's variables below it instead
[...]
```
"""
AbstractPPL.condition(model::Model, values...) = _bind(Condition, model, values...)
function AbstractPPL.condition(model::Model; values...)
    return _bind(Condition, model, NamedTuple(values))
end

"""
    _make_condfix_values(model, vals...)

Convert different types of input to a `VarNamedTuple` of values, suitable for storage in a
model's bindings, and a `VarNamedTuple` holding `true` at each indexed address.

This handles all the cases where `vals` is either already a `NamedTuple` or `AbstractDict`
(e.g. `model | (x=1, y=2)`), as well as if they are splatted (e.g. `condition(model, x=1,
y=2)`).

An `@of`/`of` template may come last. An indexed partial address takes its size from the
template or the model argument of that name.
"""
function _make_condfix_values(model::Model, values...; role)
    template = (;)
    if !isempty(values) && last(values) isa Type{<:AbstractPPL.OfType}
        template = zero(last(values))
        values = Base.front(values)
    end
    acc = (; values=VarNamedTuple(), spans=VarNamedTuple())
    return _add_values(model, acc, values, template, role)
end
function _make_condfix_values(model::Model, x::Union{NamedTuple,VarNamedTuple}; role)
    x isa VarNamedTuple && foreach(vn -> _check_within(model, vn), keys(x))
    return (; values=_bind_fields(model, x, nothing), spans=VarNamedTuple())
end

"""
    decondition(model::Model)
    decondition(model::Model, variables...[, template])

Return a `Model` for which `variables...` are _not_ conditioned on. If no `variables` are
provided, then all conditioned variables will be removed.

Removal also makes argument observations at `variables` latent, and reaches the bindings of
submodels when they are evaluated. `variables` take the address forms that
[`condition`](@ref) accepts, and take their size as there: from an `@of`/`of` `template`
passed last, or from the model argument of that name.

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

Removing a name removes every value bound at or below it. Removing part of a bound value,
such as `m[1]` of a value bound at `m` or at `m[1:2]`, throws an `ArgumentError`; bind the
elements one by one, as below, to remove them one by one. Argument observations can be made
latent in part.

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

julia> template = @of(m = of(Array, 2));

julia> conditioned_model = condition(
           model, @varname(m[1]) => 1.0, @varname(m[2]) => 2.0, template
       );

julia> conditioned_model()
2-element Vector{Float64}:
 1.0
 2.0

julia> deconditioned_model = decondition(conditioned_model, @varname(m[1]), template);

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
Argument observations are included; observations that a submodel holds itself are not.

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
    fix(model::Model, values...[, template])

Return a `Model` which now treats the variables in `values` as fixed.

See also: [`unfix`](@ref), [`fixed`](@ref)

!!! warning "Fixing applies to whole variables"
    Variables are treated as they occur in the model. A variable drawn from a multivariate
    distribution in a single tilde-statement (e.g. `x ~ MvNormal(...)`) is a *single* random
    variable, so a subset of its components cannot be fixed independently; only fixing the
    variable in its entirety is supported. Fixing a subset throws an `ArgumentError` when the
    tilde-statement runs. Declare components in a loop (`x[i] ~ ...`) if you need to fix
    them individually.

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
AbstractPPL.fix(model::Model, values...) = _bind(Fix, model, values...)
AbstractPPL.fix(model::Model; values...) = _bind(Fix, model, NamedTuple(values))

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
Values that a submodel fixes itself are not included.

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
    return contextualize(model, PrefixContext(VarName{Symbol(x)}(), model.context))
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
    function prepare(var, source)
        value = :(convert_model_argument(
            get_param_eltype(varinfo, model.context), model.$source.$var
        ))
        var in lhs || return value
        return :(prepare_model_argument(model, $(VarName{var}()), $value))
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
