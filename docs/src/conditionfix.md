# Conditioning and fixing

A model written with `@model` describes a joint distribution over all the variables in its tilde-statements.
Before we can do inference with it, we usually need to say which of those variables we have data for, and sometimes we want to hold others at known values.
DynamicPPL provides two operations for this.
`condition` stores *observations* on a model; their distributions contribute to the likelihood.
`fix` stores values whose distributions contribute no density.
Both return a model with the requested *bindings* and leave the original model unchanged.

This page walks through a small linear regression, extending it step by step.
The later sections set out the rules that the examples follow.
The final section describes how to update code written for DynamicPPL 0.42.

## Missing data at a glance

In a model argument, `missing` marks a value you do not have: the model draws it instead of observing it. Draws go into a copy of each argument that can hold `missing`, so the data you pass in is not changed, except through a local alias such as `y = data.y` (see [Missing data](@ref)).

An argument passed as `missing`, or as an empty `Tuple` or `NamedTuple` such as an empty splat, is drawn at each of its tilde-statements unless bound, even if the body rebinds it. The body can therefore allocate storage for the draws, as in `x === missing && (x = Vector{Float64}(undef, n))`. The rules below apply to every other argument.

**Arguments, scalar tilde-statements** such as `y ~ Normal()`, `y[i] ~ Normal()` or `r.a ~ Normal()`:

  - If the value passed at the variable's address is `missing`, the variable is drawn; otherwise it is observed. The model records this when it is constructed, so a body that rebinds an argument, as in `y = reverse(y)`, changes the values observed but not which addresses are observed; if it leaves `missing` at an observed address, that address's tilde-statement throws. The address can be anywhere in an argument: the whole argument, an array or matrix entry, a tuple element, a field of a *record* (a `NamedTuple` or struct), a splat entry, a keyword default, or an argument passed to a submodel.
  - Until its tilde-statement runs, the model body sees the value passed in: `missing`, or the original data if that entry was deconditioned.
  - `nothing` has no special meaning. It is treated as data, so evaluating the density fails.

**Arguments, multivariate tilde-statements** such as `y ~ MvNormal(...)`, a matrix-variate distribution, a slice `y[1:2] ~ MvNormal(...)` or a record `r ~ product_distribution(...)`:

  - A value passed as `missing`, or as a non-empty array, tuple or record whose entries are all `missing`, is drawn jointly; this holds for a slice too. The check reaches into nested entries, so `(a = missing, b = [missing])` is drawn. A value with no `missing` entries is observed, and so is an empty array.
  - A value that is only partly `missing` raises an `ArgumentError`, because one multivariate draw cannot keep some entries and replace others. Either give each entry to be imputed its own scalar tilde-statement, or `decondition` the whole argument so that it is drawn jointly.
  - As with scalars, `nothing`, whole or as an entry, is treated as data, and evaluating the density fails.

**`condition` and `fix`, scalar tilde-statements:**

  - `condition` observes the value you bind, including at a `missing` entry of an argument: `condition(m, @varname(y[2]) => 5.0)` observes `y[2] = 5.0`.
  - `fix` holds the value you bind, but fixing data passed as an argument throws. To fix such an entry, `decondition` it first.
  - Bound values cannot contain `missing` or `nothing`. To make a variable latent again, use `decondition` or `unfix`; `decondition` also applies to data passed as arguments.

**`condition` and `fix`, multivariate tilde-statements:**

  - A multivariate tilde-statement observes, fixes or draws its variable as a whole. Binding the whole variable observes or fixes it; as with scalars, fixing argument data throws.
  - `condition` of some elements also works when the remaining elements are argument data: with `y = [1.0, missing]`, `condition(m, @varname(y[2]) => 5.0)` observes `y = [1.0, 5.0]`.
  - Other partial bindings raise an error, and so does `decondition` or `unfix` of a single element that the model observes or fixes. Bind or remove the whole variable instead.
  - As with scalars, bound values cannot contain `missing` or `nothing`.

The [Missing data](@ref) section gives worked examples.

## Observing data

Let's start with a model of noisy measurements `y` of a line with slope `m` and intercept `c`, taken at points `x`:

```@example conditionfix
using DynamicPPL, Distributions, Random
using DynamicPPL.AbstractPPL: @of, of

@model function linear_regression(x)
    m ~ Normal()
    c ~ Normal()
    y = zeros(length(x))
    for i in eachindex(x)
        y[i] ~ Normal(m * x[i] + c, 1)
    end
    return y
end

x = [0.0, 0.5, 1.0]
y_data = [3.0, 5.5, 8.0]
model = linear_regression(x)
nothing # hide
```

As written, every tilde-statement in this model is latent.
The local allocation of `y` gives each `y[i] ~ ...` a destination to write into; it does not make `y` observed.
To tell the model that we have measured `y`, we condition on it:

```@example conditionfix
observed = condition(model; y=y_data)
conditioned(observed)
```

`conditioned` lists the observations that the model now holds.
We can draw the remaining latent variables and evaluate the log likelihood of the data at those values:

```@example conditionfix
parameters = rand(Xoshiro(1), observed)
```

```@example conditionfix
loglikelihood(observed, parameters)
```

The draw contains `m` and `c` but not `y`.
`rand` draws the remaining latent variables from their prior distributions, not from the posterior: conditioning records the data, but it does not perform inference.

We could instead have passed the data as an argument.
A model argument that appears on the left-hand side of `~` supplies observations, so the following change gives the same observations:

```diff
-@model function linear_regression(x)
+@model function linear_regression_args(x, y)
     m ~ Normal()
     c ~ Normal()
-    y = zeros(length(x))
     for i in eachindex(x)
         y[i] ~ Normal(m * x[i] + c, 1)
     end
     return y
 end
```

```@example conditionfix
@model function linear_regression_args(x, y)
    m ~ Normal()
    c ~ Normal()
    for i in eachindex(x)
        y[i] ~ Normal(m * x[i] + c, 1)
    end
    return y
end

@assert conditioned(linear_regression_args(x, y_data)) == conditioned(observed)
conditioned(linear_regression_args(x, y_data))
```

The two forms differ when the body reassigns the argument; see [Common questions](@ref).

New data means a new model: call the model function again and repeat any `condition` and `fix` calls on the result.
Applying `conditioned` of the old model to the new one would observe the old data again, because it lists argument observations.

```@example conditionfix
new_data = linear_regression_args(x, [1.0, 2.0, 3.0])
conditioned(new_data)
```

## Fixing parameters

Now suppose that we know the intercept is 3.
It is a known constant rather than data, so we fix `c` instead of conditioning on it:

```@example conditionfix
fixed_model = fix(observed; c=3.0)
@assert fixed(fixed_model)[@varname(c)] == 3.0
@assert conditioned(fixed_model)[@varname(y)] == y_data
rand(Xoshiro(1), fixed_model)
```

Only `m` remains to be drawn.
`fixed_model` keeps the observations of `observed` and adds the fixed value of `c`; `fixed` and `conditioned` list fixed values and observations separately.

## Binding inputs and storage

So far we have passed bindings as keyword arguments.
`condition` and `fix` accept `NamedTuple`s, keyword arguments, `Symbol` or `VarName` pairs, dictionaries keyed by `Symbol` or `VarName`, `VarNamedTuple`s, and tuples of these inputs.
`model | values` abbreviates `condition(model, values)`.

```@example conditionfix
@assert conditioned(model | (; y=y_data)) == conditioned(observed)
@assert conditioned(model | (@varname(y) => y_data)) == conditioned(observed)
@assert conditioned(model | Dict(@varname(y) => y_data)) == conditioned(observed)
@assert conditioned(condition(model, :y => y_data)) == conditioned(observed)
@assert conditioned(condition(model, ((y=y_data,), :c => 3.0)))[@varname(c)] == 3.0
```

The first four lines give the same observations as `observed`.
The last passes a tuple of a `NamedTuple` and a pair, and binds both `y` and `c`.
An address may appear only once in a single call; `condition(model, @varname(y) => y_data, @varname(y[1]) => 1.0)` throws.
A `NamedTuple` binds its fields: `(s = (a = 0.3,),)` binds `@varname(s.a)`, so the other variables of a submodel or record `s` stay latent. Only at an argument of the model itself is a `NamedTuple` one value; to bind a submodel's `NamedTuple` argument whole, condition the submodel where it is built.

What if we have measured only the first point?
We can bind `y[1]` on its own, but the binding should then know what `y` looks like: whether it is an array, and of what size.
An indexed partial address takes this storage from the first of the following that applies:

  - an `@of`/`of` *template*, passed as the last positional argument;
  - an existing binding of the same root;
  - the model argument of that name.

An argument array that is passed in fixes the size: storage of another size throws.

In `linear_regression`, `y` is allocated in the body, which does not help: a future allocation in a model body does not supply storage to the binding call.
We supply the storage with a template:

```@example conditionfix
partial = condition(model, @varname(y[1]) => y_data[1], @of(y = of(Array, 3)))
@assert partial(Xoshiro(1))[1] == y_data[1]
partial(Xoshiro(1))
```

Calling the model runs it and returns `y`.
The first entry is the observation; the other two are drawn from the prior.
A template describes storage, not observations: unbound positions remain latent.
Template names are absolute, including any model prefix, and a template anywhere but last throws.

A `VarNamedTuple` built with `@vnt` can carry its own template, and then needs no separate one:

```@example conditionfix
observations = @vnt begin
    @template y = y_data
    y[1] := y_data[1]
end
@assert (model | observations)(Xoshiro(1))[1] == y_data[1]
conditioned(model | observations)
```

Without any storage, DynamicPPL assumes that `y` is a `Base.Vector` of unknown length and stores the binding in a `GrowableArray`, with a warning.
This works as long as `y` is indeed a `Base.Vector` and the model does not index it with `begin`, `end`, `:` or a Boolean mask.

!!! warning
    
    If you use custom array types that have different indexing semantics from `Base.Array`, such as `OffsetArray`s, supply a template; otherwise the binding may address the wrong element.

Typed templates also constrain conversion.
A value must be exactly representable in the element type, and an inexact conversion throws.
Here `0.5` is exact in `Float32`, so the binding is stored as `0.5f0`; `0.1` would throw:

```@example conditionfix
half = condition(model, @varname(y[1]) => 0.5, @of(y = of(Array, Float32, 3)))
@assert conditioned(half)[@varname(y[1])] === 0.5f0
```

Storage also comes with values that a model run produces.
`rand(rng, model)` records the latent variables it reaches, and a subset of that `VarNamedTuple` retains storage for its selected values.
This supports blockwise conditioning without reconstructing bindings from bare pairs:

```@example conditionfix
run_values = rand(Xoshiro(2), model)
block = subset(run_values, [@varname(y[1])])
blocked = condition(model, block)
@assert blocked(Xoshiro(1))[1] == run_values[@varname(y[1])]
storage_only = condition(model, @varname(y[1]) => 0.5, of(block))
@assert storage_only(Xoshiro(1))[1] == 0.5
```

The last two lines use `of(block)` only as a template, binding a different value.
`of` supports plain numeric arrays, real scalars and nested named fields.
Pass raw model-space values to `condition` and `fix`; a `TransformedValue` or a `VarInfo` throws.

## Binding rules

Each executed tilde-statement has one *role*: *latent*, *observed* or *fixed*.
A single multivariate tilde-statement cannot be partly observed or fixed while its remaining positions are latent; binding `m[1]` of `m ~ MvNormal(...)` throws when the tilde-statement runs.
An observation bound by element may hold a batch of draws: binding all four entries of a 2×2 `m` observes two draws of `m ~ MvNormal(zeros(2), I)`.

A later binding in the same role replaces one at the same address and keeps those at other addresses; a binding inside or around an earlier one, such as `y[1]` after `y`, throws.
Overlap between roles throws, so to move a variable from one role to another, remove the old role first:

```@example conditionfix
replaced = condition(observed; y=[1.0, 2.0, 3.0])
@assert replaced(Xoshiro(1)) == [1.0, 2.0, 3.0]
changed_role = fix(decondition(observed, @varname(y)); y=y_data)
@assert changed_role(Xoshiro(1)) == y_data
```

Here `replaced` swaps the observed values of `y`, and `changed_role` turns `y` from an observation into a fixed value.
Calling `fix(observed; y=y_data)` directly would throw.
A binding cannot hold `missing` or `nothing`: `condition` and `fix` throw.
Use [`decondition`](@ref) and [`unfix`](@ref) to make bound variables latent again.

*Covariates*, model arguments that the body only reads and never places on the left-hand side of `~`, cannot be bound; `x` in `linear_regression` is one.
A binding or removal of an argument's position outside the value passed, or below one of its top-level entries, throws.
Binding a property that names no entry of an argument, such as a field it lacks (`y.zzz`) or a property of an array (`y.parent` of a view), throws an `ArgumentError`; removing one is a no-op.
Other names are not checked against the model: a binding of a name no tilde-statement reaches, such as a misspelt variable, is kept and has no effect.

Bindings of an argument apply before the model body runs, and the caller's argument is not changed.
A binding of part of an argument is written into a copy of the argument at its position, while a binding of the whole argument replaces it with the bound value itself.
A tilde-statement on an observed argument uses the value the body holds at that point, so after `y = 2 .* y` a conditioned `y[1]` observes twice its bound value.
One on a fixed argument restores its bound value, although code before it saw the doubled value.
Local variables, such as `y` in `linear_regression`, obtain their bindings at the tilde-statement itself.
Bound values are used in place, not copied: a whole argument or a local variable receives the bound value itself, so the model body must not mutate it.

## Submodels

A prefixed submodel contributes the address on the left-hand side of `~`: in `a ~ to_submodel(child)`, a child variable `y` has address `a.y`.
`a` receives the child's return value; it is not itself a bindable random variable, and it cannot be a model argument.

A child observes its own arguments, as a top-level model does:

```@example conditionfix
@model inner(y, x) = (y ~ Normal(x, 1); y)
@model outer(y, x) = a ~ to_submodel(inner(y, x))
@assert loglikelihood(outer(1.0, 0.0), (;)) ≈ logpdf(Normal(), 1.0)
outer(1.0, 0.0)(Xoshiro(1))
```

The parent returns the child's return value, which is the observation `1.0`.

Parent bindings and removals reach the child at its address, including for a child constructed in the parent's body.
A child constructed in the parent's body takes its bindings and removals anew on every evaluation, whether the parent or the body applies them; to derive them once, build the child outside and pass it in, as in `@model outer(sub) = a ~ to_submodel(sub)` with `outer(decondition(g(x), @varname(x[2])))`.
A parent binding cannot replace a binding that the child holds, including an observation through its arguments, even in the same role.
That throws when the child is reached; remove the child's binding first:

```@example conditionfix
rebound = condition(decondition(outer(1.0, 0.0), @varname(a.y)), @varname(a.y) => 2.0)
@assert rebound(Xoshiro(1)) == 2.0
latent_child = decondition(outer(1.0, 0.0), @varname(a.y))
@assert haskey(rand(Xoshiro(1), latent_child), @varname(a.y))
```

Indexed addresses work the same way.
Here three copies of a scalar child sit at `z[1]`, `z[2]` and `z[3]`, and the template gives the namespace `z` its length:

```@example conditionfix
@model scalar_child() = (x ~ Normal(); x)
@model function indexed_parent()
    z = zeros(3)
    for i in eachindex(z)
        z[i] ~ to_submodel(scalar_child())
    end
    return z
end
bound_child = condition(indexed_parent(), @varname(z[1].x) => 1.0, @of(z = of(Array, 3)))
@assert bound_child(Xoshiro(1))[1] == 1.0
```

An *unprefixed submodel*, `a ~ to_submodel(child, false)`, contributes no address: its variable `x` has the parent's address `x`.
The rules above apply with an empty prefix, so parent bindings and removals at `x` reach the child.
A parent covariate named `x` blocks such a binding.

```@example conditionfix
@model unprefixed_parent() = a ~ to_submodel(scalar_child(), false)
unprefixed_bound = condition(unprefixed_parent(); x=1.0)
@assert unprefixed_bound(Xoshiro(1)) == 1.0
@assert haskey(rand(Xoshiro(1), decondition(unprefixed_bound, :x)), @varname(x))
```

## Removing bindings

We have already used `decondition` to change a variable's role.
`decondition(model, names...)` and `unfix(model, names...)` remove the selected role from the model and from its submodels, including those it constructs during evaluation.
With no names, they remove all bindings in that role.
Removing a whole name covers its descendants; removing one indexed position does not remove its siblings.
A bound value is removed only whole: after `condition(m; y=y_data)`, removing `@varname(y[1])` throws an `ArgumentError`, and removing `@varname(y[1:3])`, every position, removes it.
To remove elements one by one, bind them separately.

```@example conditionfix
@assert isempty(conditioned(decondition(observed)))
@assert isempty(fixed(unfix(changed_role)))
@assert isempty(conditioned(decondition(observed, @varname(y[1:3]))))
```

Removed names take the address forms that `condition` accepts, and resolve against the same storage: a template passed last, an existing binding of the same root, or the model argument of that name.
So `begin`, `end`, `:` and Boolean masks resolve wherever a binding would; without storage, the first three throw.
Where more of the address follows, as in `z[begin].x` below a submodel address, `begin` and `end` need a template; an existing binding does not resolve them.
A range at a submodel address reaches each submodel in it:

```@example conditionfix
released = decondition(bound_child, @varname(z[1:2].x))
@assert isempty(conditioned(released))
@assert released(Xoshiro(1))[1] != 1.0
first_released = decondition(bound_child, @varname(z[begin].x), @of(z = of(Array, 3)))
@assert isempty(conditioned(first_released))
```

A parent resolves its removals itself, without the shapes of a child's arguments.
To remove `@varname(a.y[end])` within a child argument `y`, pass a template such as `@of(a = (y = of(Array, 3),))`; within an array of submodels, which a template cannot describe, name the positions.

`decondition` also makes argument observations latent, whole or by element.
On a single multivariate tilde-statement, such as `y ~ MvNormal(...)`, removing one observed element throws when the statement runs, since it would be partly observed.

`conditioned` and `fixed` list the bindings held by the queried model, including its argument observations.
They do not run the model, so they omit values that its body binds on the submodels it constructs.

## Missing data

Returning to argument observations: what if some measurements are missing?
A whole `missing` argument supplies no observation.
A `missing` entry in an argument array is latent, so the model imputes it:

```@example conditionfix
@model function measurements(y)
    for i in eachindex(y)
        y[i] ~ Normal()
    end
    return y
end
imputation = measurements(Union{Missing,Float64}[missing, 2.0])
@assert conditioned(imputation)[@varname(y[2])] == 2.0
@assert keys(rand(Xoshiro(1), imputation)) == [@varname(y[1])]
imputation(Xoshiro(1))
```

`y[2]` is observed and `y[1]` is drawn.
This applies only to arguments: `missing` in an explicit `condition` or `fix` value throws.
Arguments are copied separately, so a draw into one argument does not show through another argument that shares its array.
A variable assigned from argument data in the body, such as `y = data.y`, is a local variable, not an argument: its tilde-statements draw it, overwriting the data instead of observing it. Put the argument on the left-hand side directly, or `condition` the local.

Each imputed entry must have its own tilde-statement.
A multivariate tilde-statement, such as `y ~ MvNormal(...)`, draws an argument array jointly when all its entries are `missing`, and throws when only some are; `decondition` the whole argument to draw it jointly.

An argument array with `missing` entries also provides storage for partial bindings:

```@example conditionfix
storage = Array{Union{Missing,Float64}}(missing, 3)
partial_argument = condition(measurements(storage), @varname(y[2]) => 2.0)
@assert partial_argument(Xoshiro(1))[2] == 2.0
@assert all(ismissing, storage)
```

A partial binding of a whole `missing` argument leaves the argument `missing`, and each tilde-statement on a bound element reads the binding; a body that allocates its own storage when the argument is `missing` therefore works unchanged.
A template, as in `condition(measurements(missing), @varname(y[2]) => 2.0, @of(y = of(Array, 3)))`, instead gives the body storage holding the bound values and `missing` elsewhere.

## Common questions

**When are bindings resolved?** A model's bindings never change: `condition`, `fix` and their inverses return new models.
Each `~` resolves its address when it runs, so data-dependent indices work.

**Why are removals through a parent applied late?** A child may be constructed inside the parent's body, so the parent's removals are kept until the child is reached.

**Does an argument observation see body transformations?** Yes.
A tilde-statement on an observed argument uses its current value, so `y = 2 .* y` before `y[i] ~ ...` observes the doubled values.
Which entries are observed follows the value passed, so a tilde-statement on an entry that the body sets to `missing` throws.
This also holds when `condition` binds the argument, because the binding replaces the argument before the body runs.
A conditioned local variable, by contrast, takes its bound value at the tilde-statement.

**Can the body change an argument's shape?** Not if the argument has an entry to draw or to fix.
An entry is drawn when it is passed as `missing`, or removed by `decondition` or `unfix`, and `condition` does not bind it; it is fixed when `fix` binds it.
Entries are matched to tilde-statements by position, so once the body reshapes, extends, filters or shortens such an argument, a tilde-statement that draws one of its entries, or finds `missing` at an observed one, throws; an entry bound by `fix` is checked where it is written.
An argument whose entries are all observed, as passed data or through `condition`, may change shape.
To forecast, pass the extended argument, with `missing` where values should be drawn, as in `model(vcat(y, fill(missing, n)))`.
Four cases are not checked, because checking them would cost valid tilde-statements:

  - data observed through an index valid for the passed shape, such as `x[end]` after the body shortens `x`;
  - data the body appends to a fully observed argument, which is observed;
  - entries the body appends to an argument passed wholly as `missing` and left unbound: they are drawn if the body appends before its first tilde-statement, and otherwise calling the model draws them but `rand(rng, model)` throws a `BoundsError`;
  - data the body appends inside an entry passed wholly as `missing`, which is drawn.

Only an argument's top level is checked: a container inside it may hold `missing` only if it holds nothing else, and since a binding cannot reach inside it either (see below), it is observed or drawn as a whole.

**Can a record be bound field by field?** Yes, when each field has its own tilde-statement: `condition(m, @varname(r.a) => 1.0)` binds one field and leaves the rest to the argument or to the model.
A single tilde-statement over the whole record, such as `r ~ product_distribution((a=Normal(), b=Normal()))`, needs every field bound.
An argument passed as `missing` has no fields to bind one by one: binding its fields throws when the model runs, with "partly bound" for a single tilde-statement even when every field is bound. Bind the whole record instead, as in `condition(m; r=(a=1.0, b=2.0))`.

**Can a binding reach inside an argument's entry?** No: `condition`, `fix`, `decondition` and `unfix` address an argument whole, by a top-level entry in any index form, or by a field of a record argument.
An address below such an entry, such as `y[1][2]` or `y.a[1]`, throws, so each container inside an argument is observed or drawn as a whole.
Bind or remove the whole entry, or pass the inner container as its own argument.

**Can a tuple slice be bound?** Directly binding `@varname(y[1:2])` of a tuple throws; bind the elements or the whole tuple. Through a parent, `@varname(a.y[1:2])` binds both tuple entries when its value is an array, one element per entry; a tuple or other value throws when the child is reached.

## Migration from 0.42

From DynamicPPL 0.42 to 0.43, conditioned and fixed values move from contexts onto `Model`; the steps below update code written for 0.42.

```@raw html
<details><summary>Migration steps</summary>
```

Use `condition`, `fix`, `decondition`, `unfix`, `conditioned` and `fixed` instead of constructing or inspecting `CondFixContext`; a model whose context holds one throws an `ArgumentError`.
`conditioned(context)` and `fixed(context)` become `conditioned(model)` and `fixed(model)`.

  - `condition` and `decondition` of a model argument now take effect: `condition(m; y=v)` replaces argument data, and `decondition(m, @varname(y))` makes it latent.
    Code that relied on these calls being ignored should drop them.
  - Argument bindings apply before the body runs: in `fix(f(missing); x=0.0)`, `ismissing(x)` before the tilde-statement returns `false`.
    If a branch must depend on whether the caller passed `missing`, pass that as a separate argument.
  - Replace explicit bindings containing `missing`, such as `condition(m; y=[missing, v])`, with bindings of the observed positions only, such as `condition(m, @varname(y[2]) => v)` with storage for `y`.
    For argument imputation, use the form in [Missing data](@ref).
  - A binding inside or around an earlier one in the same role throws: `condition(condition(m; y=[5.0, 6.0, 7.0]), @varname(y[1]) => 1.5)` becomes `condition(m; y=[1.5, 6.0, 7.0])`.
  - Overlapping observed and fixed bindings throw. Remove the old role first: `fix(condition(m; x=data); x=value)` becomes `fix(decondition(condition(m; x=data), @varname(x)); x=value)`, and `fix(f(data); x=value)` for an argument observation becomes `fix(decondition(f(data), @varname(x)); x=value)`.
  - A parent binding over a child's own binding throws. Remove it at the child's address first, as in `condition(decondition(p, @varname(a.y)), @varname(a.y) => v)`.
  - On a prefixed model, a relative name, previously ignored, now throws; use the absolute name: `condition(prefix(m, @varname(p)); y=v)` becomes `condition(prefix(m, @varname(p)), @varname(p.y) => v)`.
  - For partial writes into `Float32` storage, pass `Float32(0.1)` instead of `0.1`.

A splat on the left-hand side of `~` is bound as one argument: a positional splat `xs...` as a `Tuple`, a keyword splat `kw...` as a `NamedTuple`.
Passed values observe it, an empty splat leaves it latent, and `condition` replaces it:

```@example conditionfix
@model splat_model(; kw...) = kw ~ product_distribution((y=Normal(),))
@assert conditioned(splat_model(; y=2.0)) == VarNamedTuple(; kw=(y=2.0,))
@assert haskey(rand(Xoshiro(1), splat_model()), @varname(kw))
@assert logjoint(condition(splat_model(); kw=(; y=2.0)), (;)) ≈ logpdf(Normal(), 2.0)
```

`model.args` and `model.defaults` hold a splat under its name: for `@model f(xs...; kw...)`, `model.args.var"#splat#xs"` becomes `model.args.xs`, and `model.defaults.z` becomes `model.defaults.kw.z`.

### Direct construction and context access

`Model{Threaded,missings}` is gone; the model type no longer records which arguments are `missing`.
Use `@model` with `decondition` for latent arguments, or construct a model directly with `args_on_lhs`, the names of the arguments that the evaluator places on the left-hand side of `~`:

```@example conditionfix
generated = measurements([1.0, 2.0])
manual = Model{false}(generated.f, generated.args, generated.defaults; args_on_lhs=(:y,))
@assert manual(Xoshiro(1)) == [1.0, 2.0]
```

A handwritten evaluator must also perform the role lookup that `@model` generates at each tilde-statement; prefer reusing an evaluator from `@model`.

`contextualize(new, old.context)` no longer transfers bindings.
Replay the model's listings when their addresses and storage fit the new model:

```@example conditionfix
old = fixed_model
new = unfix(decondition(model))
new = condition(new, conditioned(old))
new = fix(new, fixed(old))
@assert conditioned(new) == conditioned(old)
@assert fixed(new) == fixed(old)
```

This does not transfer removals, or bindings that a model body applies to the submodels it constructs; reapply those separately.
Argument observations in `conditioned(old)` become explicit bindings.

```@raw html
</details>
```
