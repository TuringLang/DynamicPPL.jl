# 0.43.0 (unreleased)

`check_model` no longer throws a `MethodError` for observations that are not numbers, such as `Symbol`s, and now reports `NaN` inside tuple observations ([#1546](https://github.com/TuringLang/DynamicPPL.jl/pull/1546)).

Added `AbstractPPL.of(vnt::VarNamedTuple)`, which describes a `VarNamedTuple`'s storage as an AbstractPPL binding template. It supports numeric `Array`s, nested fields and scalars whose type `of` preserves; other storage, such as values set by index without a template or into a tuple, throws an `ArgumentError` ([#1547](https://github.com/TuringLang/DynamicPPL.jl/pull/1547), [#1549](https://github.com/TuringLang/DynamicPPL.jl/pull/1549)).

When rebuilding a `VarNamedTuple` from its skeleton, each nested array now keeps its original size. Previously, reusing the first array’s size could produce incorrectly sized arrays or throw a `BoundsError` ([#1540](https://github.com/TuringLang/DynamicPPL.jl/issues/1540)).

Partial bindings and latent argument reconstruction support plain `Array`s, numeric `Transpose`s of a `Matrix`, array-backed `ComponentArray`s by index, tuples, `NamedTuple`s and opted-in structs ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`VarNamedTuple` records indexed random variables in tuple templates and stores each element with its own type: for `x = (0, 0); x[2] ~ Normal(); x[1] ~ Normal()`, `VarInfo` and `LogDensityFunction` record both elements. An element recorded this way is addressed by a single integer, such as `x[1]` or `x[end]`; reading, writing or checking with `haskey` any other index, such as `x[1:2]` or `x[:]`, throws an `ArgumentError`. Whole tuple values, as in `VarNamedTuple(; x=(1.0, 2.0))`, still accept such indices ([#1539](https://github.com/TuringLang/DynamicPPL.jl/pull/1539), [#1549](https://github.com/TuringLang/DynamicPPL.jl/pull/1549)).

`fix` and `condition` now apply tuple values to indexed variables: for `x = (0.0, 0.0); x[1] ~ Normal()`, `fix(model; x=(1.0, 2.0))` previously had no effect and now fixes `x[1]` ([#1539](https://github.com/TuringLang/DynamicPPL.jl/pull/1539), [#1549](https://github.com/TuringLang/DynamicPPL.jl/pull/1549)).

`VarNamedTuple` accepts Boolean-mask and empty integer-vector indices without a template: `setindex!!(vnt, [1.0, 2.0], @varname(x[[true, false, true]]))` previously threw a `BoundsError`, and `setindex!!(vnt, Float64[], @varname(x[Int[]]))` an `ArgumentError` ([#1539](https://github.com/TuringLang/DynamicPPL.jl/pull/1539)).

`VarNamedTuple` writes and merges that widen non-`Array` storage with unassigned elements, such as an `OffsetArray` of vectors, no longer throw an `UndefRefError` ([#1539](https://github.com/TuringLang/DynamicPPL.jl/pull/1539)).

`templated_setindex!!` accepts another `VarNamedTuple`'s storage as a template when a slice of it, such as `z[1:2]`, holds a `VarNamedTuple`; it previously threw ([#1539](https://github.com/TuringLang/DynamicPPL.jl/pull/1539)).

Tilde statements on zero-dimensional arrays, such as `x = fill(0.0); x[] ~ Normal()`, no longer throw when values are recorded, as in `rand(model)` or `LogDensityFunction(model)`.

Tilde statements with keyword indices, such as `x[X=2] ~ Normal()` on a `DimArray`, keep the array type; previously `x` became its parent array, and thread-safe evaluation threw.

Tilde statements on FillArrays arrays and ranges, such as `x = Fill(0.0, 2); x[1] ~ Normal()` or the same on `1.0:2.0`, now rebind `x` to a modified copy; they previously threw.

`hash` now agrees with `isequal` for transformed values, transform strategies, `ParamsWithStats`, `VarNamedTuple` and log-probability accumulators, so `Set` and `Dict` no longer keep equal copies as separate keys ([#1543](https://github.com/TuringLang/DynamicPPL.jl/pull/1543)).

`@template` in `@vnt` and `templated_setindex!!` accept `AbstractPPL.of` type templates, such as `of(Array, 3)`, as well as concrete storage ([#1550](https://github.com/TuringLang/DynamicPPL.jl/pull/1550)).

`keys` and `values` descend into a `VarNamedTuple` stored over a slice: with `VarNamedTuple(; a=[1.0])` set at `z[1:2]` of a three-element template, `keys` previously returned `[z[1:2]]` and now returns `[z[1:2].a]`, and `haskey` returns `true` for that key ([#1550](https://github.com/TuringLang/DynamicPPL.jl/pull/1550)).

Growable-array creation warnings use a logging limit of one per array dimension and logger ([#1538](https://github.com/TuringLang/DynamicPPL.jl/pull/1538)).

`predict` on `SamplingOutput` accepts `multithreaded=true` ([#1530](https://github.com/TuringLang/DynamicPPL.jl/pull/1530)).

`predict` and pointwise log-density functions lost iteration labels when returning `MCMCChains.Chains` ([#1530](https://github.com/TuringLang/DynamicPPL.jl/pull/1530)).

Re-evaluating chain draws no longer shares a mutable accumulator between draws ([#1530](https://github.com/TuringLang/DynamicPPL.jl/pull/1530)).

`predict([rng,] model, params::VarNamedTuple)` now predicts from a single draw and returns a `ParamsWithStats`; set `include_all=true` to retain supplied parameters.

Fixed `VarNamedTuple` world-age errors when loading without a valid precompiled cache.

`subsample` accepts observations supplied as model arguments ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`to_samples(ParamsWithStats, chain, model)` omits `missing` chain entries ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

For a model whose arguments appear on the left-hand side of `~`, `gen_evaluator_call_with_types` returns the inner body callable rather than `model.f`; use the returned callable together with the returned argument types ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Known binding costs: in a model with 20 child calls, binding every child variable from the parent costs about 1.2 µs and 100 allocations per evaluation, against 0.2 µs and 2 allocations previously. This holds whether the bindings are one vector of records (`@varname(z) => [(x=…,) …]`), `z[i].x` pairs with an `@of` template, or a replay with `condition(new, conditioned(old))`. A whole-root `condition` or `fix` by keyword, `NamedTuple` or `@varname(x) => v` costs about the same as before when the root is unbound or holds a number. Other forms build and validate their bindings eagerly, at about 1.6 µs for `Symbol` pairs, 0.9 µs for `VarNamedTuple` inputs, 0.24–0.83 µs to rebind a root that holds an array or a concrete or `Vector{Missing}` argument, and 0.7–3 µs for fields, elements, namespaces, templates and prefixed models. Under Mooncake, a gradient through an eager form inside a model body is not type-inferred and takes about 30 µs or more, against 0.02–0.9 µs through a whole-root form ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

An array whose elements hold both observed and fixed values is evaluated with dynamic dispatch, which is less efficient than binding the whole array in a single role ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

On Julia 1.11 and later, Mooncake cannot differentiate a loop over a tuple argument with `missing` entries; it throws a `MethodError` for `increment!!`, as before this release. Use an array argument or unroll the loop ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Argument reconstruction and shape checks slow `LogDensityFunction` evaluation: with a half-missing vector of 1,000 two-element vectors, evaluation takes about 400 µs against 220 µs previously (1.8×) and scales linearly ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Fixed model argument evaluation world-age errors when loading without a valid precompiled cache.

`check_model` no longer reports an argument that is also conditioned; previously this returned `false` with "specified in both the model arguments and conditioned values" ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`condition` and `decondition` of a whole model argument or an element now take effect; previously they were ignored. `condition(m; x=v)` replaces argument data, and both `decondition(m, @varname(x))` and `decondition(m)` without names make it latent. For `@model f(x) = (x[1] ~ Normal(); x[2] ~ Normal())`, `condition(f([1.0, 2.0]), @varname(x[1]) => 5.0)` observes `x[1] = 5.0` instead of `1.0`, and `decondition(f([1.0, 2.0]), @varname(x[1]))` samples `x[1]`. Binding an element of an `Array{Missing}` argument such as `fill(missing, 2)` gives the model a copy with element type `Union{Missing,T}`; the argument is unchanged ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Model comparison and hashing include binding state; `==` delegates to `isequal`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Thread-safe tilde assignments now throw an `ArgumentError` if any container is replaced, including same-type immutable values: `(a = zero(T),)` → `Vector{T}(undef, n)`. Allocate mutable storage with `::Type{T}=Float64`; use `Vector{Union{Missing,Real}}` for imputation under AD. See [#1521](https://github.com/TuringLang/DynamicPPL.jl/pull/1521).

`VarNamedTuple` membership resolves `begin` and `end` against the stored array when it has a template. See [#1490](https://github.com/TuringLang/DynamicPPL.jl/pull/1490).

`ComponentVector` properties, including nested fields and slices, use consistent indices for membership, retrieval, and updates. See [#1491](https://github.com/TuringLang/DynamicPPL.jl/pull/1491).

Fixed type inference for thread-safe accumulator promotion on Julia 1.10: integer parameters, such as `x=1` for `x ~ Bernoulli(0.3)`, now select floating-point log-density storage with an inferable type. Related: [#1493](https://github.com/TuringLang/DynamicPPL.jl/pull/1493).

Missing accumulator lookups throw an `ArgumentError` naming the missing and available accumulators; for example, `get_vector_values(VarInfo())` names `:VectorValue`. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

Re-evaluation and `LogDensityFunction` construction no longer copy fixed transforms, so a `FixedTransform` whose callable compares by identity is preserved. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`pointwise_loglikelihoods` and `pointwise_logdensities` now record observations for threadsafe models, such as `setthreadsafe(model, true)`; previously they were silently omitted. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

Added `evaluate!!(model, context, vi)` to evaluate with an explicit leaf context and collect outputs in `vi`, such as `evaluate!!(model, InitContext(rng, InitFromPrior(), UnlinkAll()), VarInfo())`. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

## Breaking changes

`keys`, `haskey`, `length`, `values`, `isempty` and `is_transformed(vi)` on a `VarInfo` without a `VectorValueAccumulator` now throw an `ArgumentError` instead of reporting no variables. Record values with `VarInfo(VectorValueAccumulator(), DynamicPPL.default_accumulators()...)` in place of `VarInfo()`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`decondition(p, @varname(a.x))` for a child argument `x` now makes the whole argument latent; previously the child kept observing it. To keep some elements observed, rebind them: `condition(decondition(p, @varname(a.x)), @varname(a.x[2]) => v)`. Deconditioning a single element throws "submodels cannot observe through arguments" ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

A parent binding over a child's argument observation, whole or by element, now throws "parent and child bindings overlap"; remove the observation first. For a whole argument, `condition(p, @varname(a.x) => v)` → `condition(decondition(p, @varname(a.x)), @varname(a.x) => v)`. For an element, `fix(p, @varname(a.x[1]) => v)` → `fix(condition(decondition(p, @varname(a.x)), @varname(a.x[2]) => w), @varname(a.x[1]) => v)`, which retains an observation `w` at the second element; previously the fix replaced the first element and kept the other argument observations. Element bindings under `a.x`, in these recipes and in the previous entry, need storage for `a.x`. A child model passed to the parent as an argument provides it. For a child constructed in the parent body, pass a template with the first element binding, as in `condition(decondition(p, @varname(a.x)), @varname(a.x[2]) => w, @of(a = @of(x = of(Array, 2))))`; otherwise the binding throws "indexed binding lacks storage" ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Bindings must satisfy declared argument types: `fix(f(missing); x=[1])` for `x::Union{Missing,Vector{Float64}}` → `fix(f(missing); x=[1.0])` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`condition`, `fix`, `decondition` and `unfix` reject names whose root is not on a tilde LHS; remove bindings and removals for covariates or unused names ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

A parent covariate, including a keyword splat, blocks bindings of an unprefixed child's variable of the same name: `condition(parent(); x=v)` throws "covariates cannot be bound" instead of conditioning the child's `x`. Rename one of them or prefix the child ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Keywords passed to a keyword splat on a tilde's left-hand side now observe it: for `@model f(; kw...) = kw ~ D`, `f(; y=2.0)` observes `kw = (y=2.0,)`; previously `kw` was drawn and the keywords ignored. Call `f()` or `decondition` the model to draw it. A child observing its keyword splat, as in `a ~ to_submodel(f(; y=2.0))`, throws "submodels cannot observe through arguments"; previously the child drew `kw` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Submodel tilde addresses cannot be rooted in model arguments or use slices and masks: `x ~ to_submodel(child())` with argument `x` → `w ~ to_submodel(child()); x = w`; `z[1:2] ~ to_submodel(child())` → `w ~ to_submodel(child()); z[1:2] = w` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

A multivariate tilde over an argument array or tuple, or a slice of one, that contains `missing` entries now throws an `ArgumentError`, also after `decondition`: write one tilde per imputed entry, such as `y[i] ~ Normal()`, or draw a body-allocated array variable jointly ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

A tilde on an observed or conditioned argument now throws an `ArgumentError` ("local storage shape changed") if the body has reassigned the argument so that its axes change or it loses a field, as for fixed arguments and conditioned locals. Reassignment includes compound assignment, such as `x *= A`, and destructuring. Previously the tilde took its role from the original shape and its value from the new one: with `x = [1.0, 2.0, missing]`, `x = x[1:2]; x[end] ~ Normal()` drew `x[2]`, which is data. Place the tilde before the reshape: `x = reshape(x, 2, 2); x[2, 2] ~ Normal()` → `x[4] ~ Normal(); x = reshape(x, 2, 2)`. In-place size changes, such as `resize!`, `push!` or `deleteat!`, are not checked ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Keyword splats in `model.defaults` are nested under their generated name: for `@model f(; kw...)`, `model.defaults.z` → `model.defaults.var"#splat#kw".z` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

A tilde's left-hand side cannot name a variable that shadows a model argument, such as a closure parameter, a `let`, `local` or loop variable, or a comprehension variable; `@model` throws an `ArgumentError`. Previously the tilde observed the inner variable, or drew it if `missing`. If `x` is an argument, `(x -> x ~ Normal())` → `(z -> z ~ Normal())` and `let x = missing; x ~ Normal(); end` → `let z = missing; z ~ Normal(); end` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Internal binding interfaces changed: `getmissings`, `isassumption` and `isfixed` are removed; inspect observations with `conditioned(model)` and fixed values with `fixed(model)`. `PrefixContext` has an additional template field and type parameter ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Covariate arrays that share storage with latent arguments, including through views, `transpose` and `reshape`, are rejected with an `ArgumentError` when Julia's `Base.mightalias` detects the sharing. Previously they could stay stale or be written through, depending on how arguments were passed. Wrappers without a `Base.dataids` implementation, such as `PermutedDimsArray`, remain undetected. Even a view of only observed elements of a partly missing argument is rejected (`x = [missing, 2.0]; view(x, 2:2)`). Derive the covariate from the drawn value inside the model body or pass independent storage ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Two latent arguments sharing array storage now throw an `ArgumentError` with "latent storage aliases another argument path"; pass independent arrays, e.g. `LL(x, copy(x))` instead of `LL(x, x)` for `x = [missing]` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Observation hooks bypass contexts: context-specific `tilde_observe!!` → accumulator-specific `accumulate_observe!!` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`VarNamedTuple` lookups and model evaluation throw `ArgumentError` for indices with a different number of dimensions, indices using `begin`, `end` or `:`, or Boolean masks of a different shape, in values set by index without a template; previously these could return the wrong element or be treated as missing. Supply a template or the whole array, or pass the `VarNamedTuple` itself rather than a `Dict` of its pairs ([#1544](https://github.com/TuringLang/DynamicPPL.jl/pull/1544)).

`decondition(m, names...)` and `unfix(m, names...)` now remove bindings from submodels too, also when called without names: calls that requested recursive removal explicitly → ordinary calls. To limit removal to one child, edit that child before composing the parent. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Submodel observations: for fully observed data, `to_submodel(inner(y, x))` → `to_submodel(condition(inner(missing, x), (y=y,)))`. Previously the log likelihood of this form threw a `MethodError` on the `missing` argument. For partly missing arrays, bind only the observed indices and pass concrete argument storage. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Bindings live on `Model`, not in conditioning or fixing contexts: `conditioned(context)` and `fixed(context)` → `conditioned(model)` and `fixed(model)`; other context inspection → the public binding functions. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Argument bindings now apply before the model body runs: in `fix(f(missing); x=0.0)`, an `ismissing(x)` check before `x ~ ...` previously saw `missing` and returned `true`; it now sees `0.0` and returns `false`. If the branch must depend on the original input's missingness, pass that information as a separate argument ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`contextualize(new, old.context)` no longer transfers bindings: with `@model f() = x ~ Normal()`, `old = condition(f(); x=1.0)` and `new = f()`, it previously bound `x=1.0`; it now leaves `x` latent. When addresses and storage match, use `new = unfix(decondition(new)); new = condition(new, conditioned(old)); new = fix(new, fixed(old))`. Reapply removal instructions, and bindings that a model body applies to the submodels it constructs, separately. Preserve prefixes, and replay whole-value resizes before the partial removals that depend on them. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Dictionary bindings: `model | Dict(@varname(x) => v)` → `condition(model, @varname(x) => v)`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Indexed partial bindings require storage: `condition(m, @varname(z[1].x) => v)` → `condition(m, @varname(z[1].x) => v, @of(z = of(Array, n)))`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Binding templates must be the last positional argument: `condition(m, template, values)` → `condition(m, values, template)`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Partial bindings of a `missing` or `nothing` argument throw if any position remains unbound, even with a template. Pass concrete argument storage instead of the placeholder, such as an array with `missing` entries, or bind every position ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

An unprefixed submodel must be written as `a ~ to_submodel(m, false)` in the model body; one built elsewhere, as in `s = to_submodel(m, false); a ~ s`, throws an `ArgumentError` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Bindings at or above a prefixed model's prefix throw: `condition(prefix(m, :a), @varname(a) => (x=v,))` or `condition(prefix(m, :a); a=(x=v,))` → `condition(prefix(m, :a), @varname(a.x) => v)` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Ambiguous `NamedTuple` field edits without storage below an unreached child throw: supply structural storage with the binding, or remove the whole root and bind its replacement. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Explicit placeholder bindings throw: `condition(m; x=[missing, v])` → a binding of `x[2]` with storage for `x`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Nested `missing` argument values are rejected: instead of relying on implicit nested imputation, pass concrete values and `decondition` the latent positions. Whole `missing` or `nothing` arguments, and `missing` entries directly in a plain argument `Array` or tuple, remain latent ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Observation/fix overlap throws, including argument data: `fix(condition(m; x=v); x=w)` → `fix(decondition(m, @varname(x)); x=w)`; `fix(f(data); x=w)` → `fix(decondition(f(data), @varname(x)); x=w)`. For an element, decondition that element first. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Bindings outside a model prefix throw: `condition(prefix(m, @varname(p)); x=v)` → `condition(prefix(m, @varname(p)), @varname(p.x) => v)`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Partial edits of unclaimed containers, including `OffsetArray`s, `DimArray`s and dictionaries, throw: replace the whole value or use supported storage. Unclaimed arrays and dictionaries cannot supply latent storage; other unclaimed objects are shared as leaves, which latent tildes can replace but cannot write through. Opted-in structs must support reconstruction when made latent. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`ComponentArray` tildes must use indices: `x.a ~ ...` → `x[:a] ~ ...` and `x.a[1] ~ ...` → `x[:a][1] ~ ...`; property addresses throw an `ArgumentError` ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Successive bindings in the same role now merge for local storage and `missing` argument positions: `condition(condition(m; x=[5.0, 6.0, 7.0]), @varname(x[1]) => 1.5)` gives `x = [1.5, 6.0, 7.0]`; previously `x[2:3]` were latent and drawn from the prior. `fix` merges likewise ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

Partial binding conversions must be exact: `0.1` into `Float32` storage → `Float32(0.1)`; shape changes require whole-root removal before rebinding. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`Model{Threaded,missings}(...)` and `Model{Threaded}(f, args, context)` are removed: use `@model` with `decondition`, or `Model{Threaded}(f, args, defaults, context; args_on_lhs=...)` with a binding-aware evaluator. The `missings` type parameter is removed; dispatch on `Model` or `Model{typeof(f)}`. See [binding migration](docs/src/conditionfix.md#migration-to-model-owned-bindings) ([#1551](https://github.com/TuringLang/DynamicPPL.jl/pull/1551)).

`marginalize` and the `DynamicPPLMarginalLogDensitiesExt` extension are removed in DynamicPPL 0.43. Users requiring the existing Turing/MLD integration can remain on DynamicPPL 0.42.x with a compatible Turing release—for example, Turing 0.49.0—and MarginalLogDensities 0.4.3–0.4.x. See the [0.42 marginalisation documentation](https://turinglang.org/DynamicPPL.jl/v0.42/api/#Marginalisation).

On newer DynamicPPL versions, MLD’s generic API requires a manually constructed log-density adapter; no drop-in model-level replacement is currently available. Migration of the integration into MLD is proposed in [MLD #47](https://github.com/ElOceanografo/MarginalLogDensities.jl/pull/47).

`OnlyAccsVarInfo` is removed: `OnlyAccsVarInfo(accs...)` → `VarInfo(accs...)`, with the same constructor forms. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`VarInfo{Tfm,T,Accs}` → `VarInfo{Accs}`; dispatch on the old type parameters breaks. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`VarInfo()` no longer records parameter values: use `VarInfo(VectorValueAccumulator(), DynamicPPL.default_accumulators()...)` to record vectorised values and log densities. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`vi.values` is removed: use `get_vector_values(vi)`. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`get_values(vi)`: always-present `vi.values` → the `VarNamedTuple` of vectorised `TransformedValue`s in the optional `VectorValueAccumulator`; throws `ArgumentError` if that accumulator is absent. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`init!!` now defaults to `UnlinkAll()` regardless of the `VarInfo` contents: `init!!(rng, model, vi, init)` → `init!!(rng, model, vi, init, strategy)` to retain a chosen strategy. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

Partial `link!!(vi, vns, model)` / `invlink!!(vi, vns, model)` are removed: use `init!!(rng, model, vi, InitFromParams(get_vector_values(vi), nothing), LinkSome(Set(vns), fallback))` / `UnlinkSome(Set(vns), fallback)`, where `fallback` sets the transforms of all other variables; pass the strategy that produced `vi` to keep them. For the removed non-mutating `link` / `invlink` forms, pass `copy(vi)` as the output. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`setindex_with_dist!!` is removed: supply named values with `InitFromParams(params, nothing)` and an explicit strategy to `init!!`. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

`update_transform_strategy` is removed: construct `LinkSome`, `UnlinkSome`, or `WithTransforms` explicitly and pass the strategy to `init!!`. See [#1500](https://github.com/TuringLang/DynamicPPL.jl/pull/1500).

# 0.42.14

Added `SamplingOutput` support for `pointwise_logdensities`, `pointwise_loglikelihoods`, and `pointwise_prior_logdensities`, plus conversion to `MCMCChains.Chains`. See [#1506](https://github.com/TuringLang/DynamicPPL.jl/pull/1506).

# 0.42.13

Model bodies no longer contain a `try` block, so Libtask can tape them again.
Particle samplers such as `SMC`, `PG` and `CSMC` threw while building a `TapedTask` on 0.42.12, whether or not model checking was enabled.
See [#1487](https://github.com/TuringLang/DynamicPPL.jl/issues/1487).

## Breaking changes

`NamedDist` and distribution-driven site renaming have been removed.
Replace `x ~ NamedDist(dist, :y)` with `y ~ dist`, followed by `x = y` if a local alias is needed.
See [#1492](https://github.com/TuringLang/DynamicPPL.jl/pull/1492).

# 0.42.12

`predict` now takes `multithreaded`, which spreads the samples of the chain over threads.
Each sample is drawn with its own random number generator, seeded from `rng` before any thread starts, so a given `rng` gives the same predictions whatever the thread count.
Those predictions differ from the single-threaded ones for that same `rng`, which draws every sample from one stream.
See [#1170](https://github.com/TuringLang/DynamicPPL.jl/issues/1170).

`check_model` now warns when a latent tilde statement overwrites a value computed from a model input.
The check runs only when ForwardDiff is loaded and is best effort, so it can miss dependencies through untaken branches, conditions, and code it cannot differentiate.
See [#1465](https://github.com/TuringLang/DynamicPPL.jl/pull/1465).

# 0.42.11

Partial-array merges now expand growable storage when the other array has a template, including for matrices and higher-dimensional arrays. See [#1482](https://github.com/TuringLang/DynamicPPL.jl/pull/1482).

Stan programs can now be embedded as distributions in DynamicPPL models when BridgeStan is loaded, with ForwardDiff and Mooncake support. See [#1478](https://github.com/TuringLang/DynamicPPL.jl/pull/1478).

# 0.42.10

Thread-safe model evaluation now keeps accumulator state per task, preventing lost updates when tasks yield or migrate between threads. See [#924](https://github.com/TuringLang/DynamicPPL.jl/issues/924).

# 0.42.9

Added `independent_distribution` and `subsample` for fixed-minibatch log-density functions with scaled likelihoods. This is useful when implementing stochastic objectives in inference packages such as AdvancedVI and AdvancedHMC.

# 0.42.8

`get_parameter_values` and `get_colon_eq_values` now distinguish parameters introduced by `~` from values introduced by `:=`, while `get_raw_values` remains unchanged. See [#1473](https://github.com/TuringLang/DynamicPPL.jl/pull/1473).

`VarNamedTuple` now merges vector-backed `PartialArray`s from executions with different lengths, preserving valid tail entries and right-hand precedence on overlaps. See [#1472](https://github.com/TuringLang/DynamicPPL.jl/pull/1472).

# 0.42.7

The `Flat`, `FlatPos`, `BinomialLogit`, `OrderedLogistic`, and `LogPoisson` distributions have moved here from Turing, where they are re-exported. This makes them available for DynamicPPL's own test models and AD testing. See [Turing#2858](https://github.com/TuringLang/Turing.jl/issues/2858).

# 0.42.6

`VarNamedTuple` now accepts a `Symbol` in `getindex` and `haskey` as shorthand for an identity `VarName`, so `vnt[:x]` works like `vnt[@varname(x)]`. Symbols that are not Julia identifiers are rejected rather than parsed, so indexed or nested variables still need a `VarName`. See [#1429](https://github.com/TuringLang/DynamicPPL.jl/issues/1429).

# 0.42.5

Fixed `apply_transform_strategy` to return only the target transform's forward log-Jacobian when converting a `DynamicLink` value to a `FixedTransform` target. It previously added the source's forward Jacobian as well, so `getlogjac`, `getlogjoint_internal`, and `getlogprior_internal` were wrong whenever linked values were fed into a fixed-transform strategy. See [#1407](https://github.com/TuringLang/DynamicPPL.jl/issues/1407).

`marginalize` now constructs its default marginalizer with an explicit `Optim.LBFGS()`. The previous default, `MarginalLogDensities.LaplaceApprox()`, threw an `UndefVarError` once OptimizationOptimJL 0.4.19 stopped re-exporting `LBFGS`. See [#1447](https://github.com/TuringLang/DynamicPPL.jl/issues/1447).

`LogDensityProblems.logdensity(ldf, x)` now throws an `ArgumentError` when `x` does not have the dimension the `LogDensityFunction` was constructed with. A shorter vector previously threw a `BoundsError` from inside model evaluation, and a longer one silently returned the log density of the first `dimension(ldf)` elements.

# 0.42.4

`arraydist` on a vector of univariate distributions now builds its `Distributions.Product` through the inner constructor instead of `Product(dists)`, which is deprecated. The outer constructor calls `Base.depwarn`, and that walks a backtrace on every call, so models with an `arraydist` likelihood paid it once per evaluation. The return type is unchanged.

This restores the behaviour of the DistributionsAD implementation, which used the inner constructor for the same reason before `arraydist` moved here in 0.40.4.

# 0.42.3

Worked around an upstream Julia code-generation bug that, under concurrent allocation load, could crash the model re-evaluation performed by `ParamsWithStats`. The affected re-evaluation is now routed through an internal function barrier that avoids the miscompilation; behaviour is unchanged. The crash was originally reported in [AbstractMCMC.jl#214](https://github.com/TuringLang/AbstractMCMC.jl/issues/214).

# 0.42.2

Widened the `Mooncake` compat bound to `0.4.147, 0.5, 0.6`. Mooncake 0.6 is a breaking release (forward-mode redesign), but the reverse-mode rule API `DynamicPPLMooncakeExt` uses (`Mooncake.@zero_derivative`) and the prepared-cache API it relies on via AbstractPPL are unchanged, so no code changes were needed.

# 0.42.1

Fixed a type-inference failure that made nested submodels (a `~ to_submodel(...)` statement inside a model that is itself evaluated as a submodel) very slow.

Previously, evaluating a submodel recursed through the shared `_evaluate!!(::Model, ::AbstractVarInfo)` method. Each level of nesting adds another context layer to the `Model` type, which tripped Julia's type-inference recursion limit: from the first level of nesting onwards the return type was inferred as `Any` and evaluation fell back to runtime dispatch, slowing down both primal and gradient evaluation (the primal slowdown was roughly 15x, growing with nesting depth). Submodel evaluation now calls the model function directly, keeping nested submodels type-stable. See [Turing.jl#2844](https://github.com/TuringLang/Turing.jl/issues/2844).

# 0.42.0

`LogDensityFunction` now performs AD preparation through AbstractPPL's `prepare` / `value_and_gradient!!` interface instead of calling DifferentiationInterface directly. Internally this removes the `_use_closure` heuristic and the explicit `DI.Constant` plumbing; the choice between closure and constants now lives in AbstractPPL.

`logdensity_at` has been renamed to `logdensity_internal`. The old name is kept as a `const` alias so external callers do not break.

`LogDensityAt` is now a deprecation shim that emits a warning and returns an `AbstractPPL.Evaluators.VectorEvaluator` whose call forwards to `logdensity_internal`. New code should call `AbstractPPL.prepare(logdensity_internal, x; context=...)` directly.

## Breaking changes

`DifferentiationInterface` is no longer a hard dependency of DynamicPPL. With AbstractPPL `0.15.2`, the following backends now have native AbstractPPL extensions and only need the concrete AD package loaded:

  - `AutoForwardDiff` — load `ForwardDiff`
  - `AutoMooncake`, `AutoMooncakeForward` — load `Mooncake`

For other DI-routed backends like `AutoReverseDiff`, users must load `DifferentiationInterface` together with the concrete AD package:

```julia
using DynamicPPL, ADTypes, DifferentiationInterface, ReverseDiff
ldf = LogDensityFunction(model; adtype=AutoReverseDiff())
```

For distributed sampling the same packages must be loaded on every worker.

Compatibility bounds bumped:

  - `AbstractPPL` `0.14` → `0.15`
  - `Bijectors` `0.15.17` → `0.16`

The integration test suites for `MarginalLogDensities`, `ReverseDiff`, and `Enzyme` now live in their own environments under `test/ext/DynamicPPL*Ext/` and run as separate CI jobs.

# 0.41.8

Override `MarginalLogDensities.optimize_marginal!` for `LogDensityFunctionWrapper` so the underlying `OptimizationProblem` is rebuilt with the current non-marginalised parameters on each call, rather than reusing a stale problem.

# 0.41.7

Enable usage of `ComponentVector`s on the left-hand side of tilde-statements.

Accessing a nonexistent variable in a `VarNamedTuple` now throws a `KeyError` with the original `VarName`, instead of an opaque `type NamedTuple has no field ...` error.

# 0.41.6

Add a `factorize::Bool` keyword argument for `pointwise_logdensities(model, values)`, which controls whether pointwise logdensities for factorisable distributions (e.g. `MvNormal`, `product_distribution`, etc.) are returned as a single log-density for the whole distribution, or as an array of log-densities for each factor.
The same argument is also added to `pointwise_loglikelihoods` and `pointwise_prior_logdensities`.

# 0.41.5

Make sure that `DynamicPPL.TestUtils.AD.run_ad(...; verbose=false)` _truly_ silences all messages.

# 0.41.4

Improve docs (in particular, make sure that outer constructors of structs also appear in the built docs).

# 0.41.3

Add a lower-level constructor for `LogDensityFunction` which directly takes a VNT of `RangeAndTransform`s plus a sample vectorised input.
This is only intended for use in Turing: users should not need to use this directly.

All other constructors are still available and unchanged in behaviour.

To facilitate the functionality needed for Turing, this also adds more accessor functions for `LogDensityFunction`, namely `get_all_ranges_and_transforms`, `get_sample_input_vector`.

# 0.41.2

Export the accessor functions `get_values(::VarInfo)` and `get_logdensity_callable(::LogDensityFunction)`, so that users do not need to access internal fields of these types directly.

# 0.41.1

Fix a missing interpolation in the DynamicPPL compiler which would cause errors if DynamicPPL was not loaded explicitly by the user.

Also fixes a bug with `predict(::Model, ::MCMCChains.Chains)` where an error would be thrown if unnecessary parameters were removed from the chain before calling `predict`.

# 0.41.0

## Breaking changes

### Unification of transformed values

Previously, there were separate types `UntransformedValue`, `VectorValue`, and `LinkedVectorValue`, which were all subtypes of `AbstractTransformedValue`.
The abstract type has been removed, and all of these have been unified in a single `TransformedValue` struct, which wraps the (maybe transformed) value, plus an `AbstractTransform` that describes the inverse transformation (to get back to the raw value).

Concretely,

  - `UntransformedValue(val)` is now `TransformedValue(val, NoTransform())`
  - `VectorValue(vec, tfm)` is now `TransformedValue(vec, Unlink())`
  - `LinkedVectorValue(vec, tfm)` is now `TransformedValue(vec, DynamicLink())`

**Note that this means for `VectorValue` and `LinkedVectorValue`, the transform is no longer stored on the value itself.**
This means that given one of these values, you *cannot* access the raw value without knowing the distribution from which it was sampled.

The reason why this is done is that the transform may in principle change between model executions.
This can happen if the prior distribution of a variable depends on the value of another variable.
Previously, in DynamicPPL, we *always* made sure to recompute the transform during model evaluation; however, this was not enforced by the data structure.
The current implementation makes it impossible to accidentally use an outdated transform, and is therefore more robust.

The function `DynamicPPL.get_raw_value(::TransformedValue[, ::Distribution])` has been added to simplify the extraction of the raw value from a `TransformedValue`.
The distribution argument is only needed if the transform is `DynamicLink` or `Unlink`.

### Addition of `FixedTransform`

The above unification allows us to introduce a new transform subtype, `FixedTransform{F}`, which wraps a known function `F` that is assumed to always be static, allowing the transform to be cached and reused across model executions.
**This should only be used when it is known ahead of time that the transform will never change between model executions.**
It is the user's responsibility to ensure that this is the case.
Using `FixedTransform` when the transform does change between model executions can lead to incorrect results.

For many simple distributions, this in fact saves absolutely no time, because deriving the transform from the distribution takes almost negligible time (~ 1 ns!).
However, there are some edge cases for which this is not the case: for example, `product_distribution([Beta(2, 2), Normal()])` is quite slow (~ 3 µs).
In such cases, using `FixedTransform` can lead to substantial performance improvements.

To see how to use `FixedTransform`, please see the documentation at https://turinglang.org/DynamicPPL.jl/stable/fixed_transforms.
The following entry points are provided:

  - `DynamicPPL.get_fixed_transforms(::Model, ::AbstractTransformStrategy)`
  - The `fix_transforms` keyword argument to `LogDensityFunction`
  - `FixedTransformAccumulator` for specialised use cases

### Removal of `getindex(vi::VarInfo, vn::VarName)`

The main role of `VarInfo` was to store vectorised transformed values.
Previously, these were stored as `VectorValue`s or `LinkedVectorValue`s: these used to carry the inverse transform with them, which allowed you to access the raw value via `vi[vn]`, or equivalently `getindex(vi, vn)`.

The problem with this is that (as described above) the correct transform may depend on the values of the variables themselves.
That means that if we update the vectorised value without changing the transform, we could end up with an inconsistent state and incorrect results.
In particular, this is *exactly* what the function `unflatten!!` does: it updates the vectorised values but does not touch the transform.

In the current version, we have removed this method to prevent the possibility of obtaining incorrect results.

**How do I get around this?**

There are two ways of working around this.
The first is to access the transformed value in the VarInfo, and then get the raw value from that: `DynamicPPL.get_raw_value(DynamicPPL.get_transformed_value(vi, vn)[, dist])`.
Note that the `dist` argument corresponds to the distribution for `vn` (see above for more information).

The recommended way of avoiding this, however, is to migrate to using `OnlyAccsVarInfo`.*
In particular, to access raw (untransformed) values, you should use an `OnlyAccsVarInfo` with a `RawValueAccumulator`.
These are guaranteed to be always up-to-date and you do not have to mess around with transforms.
There is [a migration guide available on the DynamicPPL documentation](https://turinglang.org/DynamicPPL.jl/stable/migration/) and we are very happy to add more examples to this if you run into something that is not covered.

### `ParamsWithStats`

There is a new constructor added, `ParamsWithStats(::AbstractInitStrategy, ::Model[, state::NamedTuple])`.
This rederives the parameters and statistics by re-evaluating the model with the given initialisation strategy.

The constructor `ParamsWithStats(vi::AbstractVarInfo, model::Model[, state])` has been removed (its signature was in fact too broad); if `varinfo isa DynamicPPL.VarInfo`, please use `ParamsWithStats(InitFromParams(vi.values), model[, state])` instead, which is exactly equivalent.

The model-less constructor `ParamsWithStats(vi::AbstractVarInfo)` still exists: it reads the parameters and statistics directly from the `VarInfo`'s accumulators without re-evaluating the model.

## Miscellaneous breaking changes

  - Removed the `varinfo` keyword argument from `DynamicPPL.TestUtils.AD.run_ad`, and replaced the `varinfo` field in the returned `ADResult` with `ldf::LogDensityFunction`.
  - Removed the method `Bijectors.bijector(::DynamicPPL.Model)`; equivalent information can be obtained with `get_fixed_transforms` (although it returns a `VarNamedTuple` of transforms rather than a single stacked transform).
  - Removed the function `set_transformed!!`, which was not used anywhere in DynamicPPL and Turing, and is dangerous as it can lead to an inconsistent state.
  - The functions `pointwise_logdensities(::Model, ::AbstractVarInfo)` have been replaced with `pointwise_logdensities(::Model, ::AbstractInitStrategy)` (for the same reasons as `ParamsWithStats` explained above). The same workaround of using `InitFromParams(vi.values)` applies here if you have a `VarInfo` and want to get pointwise log-densities for it.

## Non-breaking changes

`RangeAndTransform` and `get_range_and_transform` are now part of DynamicPPL's public API, and allow users to access the internal representation of a LogDensityFunction.
Please see the API docs for more information.

## Internal changes

The following functions were not exported; we document changes in them for completeness.

  - Given the above changes, the old framework of `AbstractTransformation`, `StaticTransformation`, and `DynamicTransformation` are no longer needed, and have been removed.
    The (rarely used) methods of `link`, `link!!`, `invlink`, and `invlink!!` that took an `AbstractTransformation` as the first argument have been removed.
    The functions `default_transformation` and `transformation` have also been removed, as well as the entire family of internal functions `to_maybe_linked_internal`, `from_maybe_linked_internal`, `from_internal_transform`, `from_linked_internal_transform`, `from_maybe_linked_internal_transform`, `to_internal_transform`, `to_linked_internal_transform`, `to_maybe_linked_internal_transform`, `internal_to_linked_internal_transform`, and `linked_internal_to_internal_transform`.

  - `RangeAndLinked` has been expanded to `RangeAndTransform`: instead of just carrying a Boolean indicating whether the transform is `DynamicLink` or `Unlink`, it now stores the full transform.
    This is done in order to accommodate `FixedTransform`.
  - Consequently, `get_ranges_and_linked` has been renamed to `get_rangeandtransforms`.
    Its function is still to return a `VarNamedTuple` of `RangeAndTransform`s.
  - `update_link_status!!` has been renamed to `update_transform_status!!`.
  - `from_internal_transform` and `from_linked_internal_transform` have been removed, since the new `TransformedValue`s do not store the transform with them.
  - Removed `getargnames`, `getmissings`, and `Base.nameof(::Model)` from the public API (export and documentation) as they are considered internal implementation details.
  - Removed the dead code for the unexported functions `varnames_in_chain`, `varnames_in_chain!`, `varname_in_chain`, `varname_in_chain!`, `values_from_chain`, and `values_from_chain!`.

# 0.40.24

Fix a missing interpolation in the DynamicPPL compiler which would cause errors if DynamicPPL was not loaded explicitly by the user.

Also fixes a bug with `predict(::Model, ::MCMCChains.Chains)` where an error would be thrown if unnecessary parameters were removed from the chain before calling `predict`.

This is a backport of v0.41.1.

# 0.40.23

Fix incorrect behaviour when generating a new VarInfo with an `UnlinkSome` transform strategy (all variables would be instantiated as unlinked regardless of the fallback transform strategy).

# 0.40.22

Add a method for `AbstractMCMC.from_samples` to convert from a matrix of `VarNamedTuple`s to `MCMCChains.Chains`.

# 0.40.21

Improve performance on `RawValueAccumulator` with vector-valued parameters.

# 0.40.20

Added a public function, `DynamicPPL.extract_prefixes(::AbstractContext)`, to more generally handle the removal of `PrefixContext` entries from the context stack.

Also exports `SkipTemplate` and `NoTemplate` from DynamicPPL.

# 0.40.19

Fixed `check_model()` occasionally failing to catch duplicate `VarName` assignments correctly when using multithreading with thread-safe variables.

# 0.40.18

Added a check on `unflatten!!` to error if the input vector was too long.

# 0.40.17

Implemented missing methods for `Base.copy` on internal structs.

# 0.40.16

Fixed `Base.copy` for `VNTAccumulator` and `TSVNTAccumulator` to also copy the `acc.f` field, not just `acc.values`.
This makes sure that the accumulator is thread-safe if `acc.f` contains some mutable state.

# 0.40.15

DynamicPPL now allows you to set the type that log-probabilities are initialised with, using the `DynamicPPL.set_logprob_type!` function.
This records a compile-time preference so requires restarting Julia to take effect.

This allows model log-probability accumulation to work with different numerical precisions.
For example, if your model is defined using distributions that are parameterised by `Float32` only (and avoid promoting them to `Float64` elsewhere in the model), and you call `DynamicPPL.set_logprob_type!(Float32)`, the resulting log-probabilities will also be `Float32`.

Previously, DynamicPPL would automatically choose a `Float64` log-probability, causing any lower-precision model to be promoted.

The function `DynamicPPL.get_input_vector_type(::LogDensityFunction)` is now exported, in order to help with querying the type that log-probabilities are initialised with.

`DynamicPPL.typed_identity` is deprecated; please use `Bijectors.VectorBijectors.TypedIdentity()` instead (it does the same thing).

# 0.40.14

Fixed `check_model()` erroneously failing for models such as `x[1:2] .~ univariate_dist`.

# 0.40.13

Fixed `densify!!` not recursing into `VarNamedTuple`s or `ArrayLikeBlock`s inside `PartialArray`s.
Previously, nested `PartialArray`s buried inside these types were never visited, so they were not densified even when fully filled.

# 0.40.12

Added the `InitFromParams(::ParamsWithStats)` method, which delegates to `InitFromParams(::VarNamedTuple)`.

# 0.40.11

Fixed the implementations of `Base.:(==)` and `Base.isequal` for `DynamicPPL.ParamsWithStats` to not require triple-equality of the fields.

# 0.40.10

Added pretty-printing for `DynamicPPL.ParamsWithStats`.

# 0.40.9

Added more docs on special VNT operations, namely `densify!!` and `skeleton`.

# 0.40.8

Added the `skeleton(::VarNamedTuple)` function, which creates a completely blank VarNamedTuple except for any PartialArrays, which are retained with their original shape and type but with all elements set to `nothing`.

# 0.40.7

Expanded DynamicPPLMooncakeExt precompilation workload.

# 0.40.6

Add an extra constructor for `LogDensityFunction(::Model, logdensity_function, ::AbstractTransformStrategy[, accs; adtype])`, which is a shorthand for generating the vectorised values according to the given transform strategy, and then calling the existing constructor with those values.
This allows you to conveniently construct a linked `LogDensityFunction` in one line via

```julia
ldf = LogDensityFunction(model, logdensity_function, LinkAll())
```

instead of the old route where you had to create a `VarInfo` or `VectorValueAccumulator` first.

Added a method `rand([rng,] ::LogDensityFunction[, init_strategy])` which allows you to sample new parameter vectors from a `LogDensityFunction` directly.

Added a `transform_strategy` keyword argument to `DynamicPPL.TestUtils.run_ad`.
It is intended to (eventually) replace the `varinfo` keyword argument; however, for now both are still supported for backwards compatibility.
If both `varinfo` and `transform_strategy` are passed, then `varinfo` takes precedence.

Added a small precompilation workload to DynamicPPLMooncakeExt, which should reduce the time to first gradient down on Turing models.

# 0.40.5

Remove DynamicPPL's internal variable transformation code and replace it directly with the new `Bijectors.VectorBijectors` module.
There should be no difference for end-users, _apart from_ increased performance in many cases.

If you were extending the internal `from_vec_transform`, `to_vec_transform`, `from_linked_vec_transform`, `to_linked_vec_transform`, or `tovec` methods, please note that these have been removed.
In place of this, you should implement the `Bijectors.VectorBijectors` interface, which is public and is guaranteed to be semver-compliant now onwards.
Please see [the Bijectors documentation](https://turinglang.org/Bijectors.jl/stable/vector/) for more information.

# 0.40.4

Moved `filldist` and `arraydist` from DistributionsAD.jl to DynamicPPL.jl (with greatly simplified definitions).

# 0.40.3

Added a convenience function, `get_priors(::AbstractVarInfo)`, which extracts the `VarNamedTuple` of prior distributions from a VarInfo that contains a `PriorDistributionAccumulator`.

# 0.40.2

Fix a bug where `DebugAccumulator` was being improperly mutated during model checks.

# 0.40.1

Fix AD performance with ReverseDiff (v0.39.9 inadvertently introduced a bug that did not cause any correctness issues, but did cause severe slowdowns with ReverseDiff -- this patch reverts that).

# 0.40

v0.40 of DynamicPPL brings with it a complete rewrite of DynamicPPL's core data structure, `VarInfo`.

The main breaking change for users here is the removal of non-array indexing in random variables of DynamicPPL models, and the stipulation that arrays of random variables do not change size during model execution.
Other breaking changes relate to the function signatures of some core DynamicPPL functions, and will not affect you unless you are developing against DynamicPPL.

**In return for these breaking changes, there are major improvements in both performance and robustness of DynamicPPL models.**

There is a *lot* more documentation at https://turinglang.org/DynamicPPL.jl/v0.40/, covering [model evaluation](https://turinglang.org/DynamicPPL.jl/v0.40/evaluation/), [tilde-statements](https://turinglang.org/DynamicPPL.jl/v0.40/tilde/), [LogDensityFunction](https://turinglang.org/DynamicPPL.jl/v0.40/ldf/overview/), and much more.
If you are unsure about anything, the docs are a great place to start; otherwise, please open an issue and we are happy to help.

## What's new

### `VarNamedTuple`

DynamicPPL now exports a new type, called `VarNamedTuple`, which stores values keyed by `VarName`s.
With it are exported a few new functions for using it: `map_values!!`, `map_pairs!!`, `apply!!`.
[The DynamicPPL documentation now has a series of pages about `VarNamedTuple`, covering its motivation, implementation, and how it is used in DynamicPPL.](https://turinglang.org/DynamicPPL.jl/v0.40/vnt/motivation/)

`VarNamedTuple` is now used internally in many different parts: In `VarInfo`, in `values_as_in_model`, in `LogDensityFunction`, etc.
Almost all of the changes in this version are a consequence resulting from the consistent use of `VarNamedTuple` for various features internally.

In particular, this version of DynamicPPL has much more robust handling of variables with indices, such as `x[1]` and `x[2]`.
For example:

  - You can condition on `x[1]` and `x[2]` separately, or even on `x[:]`, even if they are part of the same array `x ~ dist`.
    This is subject to you specifying the correct template for `x` in the conditioning values (please see [the main TuringLang docs](https://turinglang.org/docs/usage/varnamedtuple/#creating-varnamedtuples) for more details).

  - You can use arbitrary arrays in a DynamicPPL model (e.g. `OffsetArray`, `StaticArray`, etc) and DynamicPPL will handle the indexing correctly.
  - In the outputs of functions such as `rand(model)` you can index into them with `VarName`s such as `x[1:2]` or `x[end]`, even if the model had `x[1]` and `x[2]` in separate tilde-statements.

The bottom line is that indexing into DynamicPPL's data structures now has the same semantics as the model itself.
Previously, this was not always the case; there were many silent errors where variables were ignored when their indices did not line up exactly.

### Performance

This release includes significant performance improvements for many common operations in DynamicPPL, with speedups of up to several orders of magnitude.
See e.g. [this PR](https://github.com/TuringLang/DynamicPPL.jl/pull/1212) for some benchmarks.

### Conditioning and fixing

Conditioning and fixing now exclusively use VarNamedTuple internally.
You can still condition or fix a model with the same API as before (with NamedTuple or Dict).
However, for most precise control over exactly which variables are conditioned as well as the templates for any arrays present, you can also condition directly using a `VarNamedTuple`.
For example:

```julia
@model f() = x ~ Normal()
vnt = @vnt begin
    x := 1
end
f() | vnt  # Condition f on x == 1.
```

This release also exports `DynamicPPL.conditioned(::Model)` and `DynamicPPL.fixed(::Model)`, which are a way to quickly see what variables have been conditioned or fixed in a model.
For example, carrying on from the above, `conditioned(f() | vnt)` will return `vnt`.

For more details, see [the conditioning and fixing docs](https://turinglang.org/DynamicPPL.jl/v0.40/conditionfix/).

### VarInfo linking

Linking (and inverse linking) with VarInfos obeys the same interface as before, but is substantially faster than before.

You can now also generate a linked VarInfo _directly_, without first creating an unlinked one and then linking it, using `VarInfo([rng,] model, InitFromPrior(), LinkAll())`.
See the docstring of `VarInfo` for more details.

Linking is also more robust: it used to assume that the prior distribution of a variable didn't change from one execution to another (as it does in e.g. `truncated(dist; lower=x)` where `x` is a random variable).
This is no longer the case; linking should thus be safer to do.
The cost to pay is that calls to `link!!` and `invlink!!` (and the non-mutating versions) now trigger a model evaluation, to determine the correct priors to use.
(However, even with a model evaluation, in many cases linking is still substantially faster than the old implementation.)

### Results of `predict` now include `:=` statements

The chain generated from `predict(model, chain::MCMCChains.Chains)` will now include values for `x := y` statements in the model.
(For FlexiChains, this was already the case.)

### Accumulator interface exports more functions

To define your own accumulator, you have to overload a number of functions.
These are described in the `AbstractAccumulator` docstring.
These functions are now exported.

We now also export more of the accumulators defined in DynamicPPL so that they can be used in upstream packages.
See [the accumulator docs](https://turinglang.org/DynamicPPL.jl/v0.40/accs/overview/) for more info.

## Breaking changes for model users

### Only array indexing in random variables

This used to be possible:

```julia
@model function f()
    x = Dict()
    x["a"] ~ Normal()
    return nothing
end
```

In v0.40 this will not work, as DynamicPPL assumes that any random variable with an index comes from an `AbstractArray`.
Please consider rewriting your model to use NamedTuples instead (note that `x = (;); x.a ~ Normal()` will work -- you do not need the NamedTuple to already have a field `a`, it will be added for you).

Support for e.g. `Dict`s is something we would like to add in the future (see https://github.com/TuringLang/DynamicPPL.jl/issues/1263).
If you have a strong need to use other containers of random variables, please open an issue!

### Arrays on the LHS of tildes should not change size or container type

```julia
@model function f()
    x = zeros(1)
    x[1] ~ Normal()
    push!(x, 0.0)
    x[2] ~ Normal()
    return nothing
end
```

A model like the above would previously have worked, but will now error.
In general we expect that `x` is an array with a specific container type and size throughout the model execution.
(The element type may change without any problem.)

The reason for this is because DynamicPPL internally tracks users' arrays each time it sees on in a tilde-statement.
Consequently, upon the first call to `x[1]`, DynamicPPL will register `x` as an array of length 1.
When the second tilde-statement is reached, an error will be thrown since `x[2]` is out of bounds.
(Because the statement `push!(x, 0.0)` is _not_ in a tilde-statement, DynamicPPL has no way of knowing about this.)

In general, there should be no real reason why arrays need to change size during model execution.
In many cases it would in fact be better to not do so: in the above example, `x` can obviously be initialised with length 2.

You can still use arrays that change size as long as they are not used on the left-hand side of a tilde.

### `rand([rng,] model)` always returns a `VarNamedTuple`

Previously, calling `rand(rng, T, model)` would return a type `T` of values.
In v0.40, the type argument has been removed and this function always returns a `VarNamedTuple` of values.

If you need a different output type, you can convert the `VarNamedTuple` to your desired type, using either `NamedTuple(vnt)` or `Dict{K,V}(pairs(vnt))`.

### `values_as(varinfo, type)` is removed

The function `values_as(varinfo, type)` has been removed.

The specific case of `values_as(varinfo, Vector)` has been replaced by `internal_values_as_vector(varinfo)`.
This is more explicit in saying that the values returned are the internal, vectorised representation of the variables in `varinfo`.
Previously, `values_as` would return raw (untransformed) values for other types, but internal values for `Vector`, which was inconsistent.

You can still use `varinfo[:]` as shorthand for `internal_values_as_vector(varinfo)`.

### `values_as_in_model`

`ValuesAsInModelAccumulator` has been renamed to `RawValueAccumulator`.
Furthermore, the function `values_as_in_model` has been removed.
In its place, you should directly use the accumulator API to:

  - add a `RawValueAccumulator(include_colon_eq::Bool)` to the VarInfo, e.g. using `setacc!!`
  - run the model
  - extract the values.
    To do so, we now export a convenience function `get_raw_values(::AbstractVarInfo)` that will get the stored `VarNamedTuple` of raw values.
    This is exactly analogous to how `getlogprior(::AbstractVarInfo)` extracts the log-prior from a `LogPriorAccumulator`.

### Pointwise logdensities

Calling `pointwise_logdensities(model, varinfo)` now returns a `VarNamedTuple` of log-densities rather than an `OrderedDict`.

Models with implicitly broadcasted observations (e.g. `y ~ Normal()` where `y` is an observed `Array`) will now return an `Array` of log-densities, one per element of `y`.
To recover the previous behaviour, you can sum the log-densities.

The method `pointwise_logdensities(model, chain::MCMCChains.Chains)` no longer accepts a `Tout` argument to control the output type; it always returns a new `MCMCChains.Chains`.

The internal argument `whichlogprob` for `pointwise_logdensities` is removed.
As a replacement you should just directly use `pointwise_logdensities`, `pointwise_loglikelihoods`, or `pointwise_prior_logdensities` as appropriate.

## Breaking changes for DynamicPPL developers

The following changes relate to the internal API of DynamicPPL and will not affect you unless you are developing against DynamicPPL.

### Overhaul of `VarInfo`

DynamicPPL tracks variable values during model execution using one of the `AbstractVarInfo` types.
Previously, there were many versions of them: `VarInfo`, both "typed" and "untyped", and `SimpleVarInfo` with both `NamedTuple` and `OrderedDict` as storage backends.
These have all been replaced by a rewritten implementation of `VarInfo`, which is backed by `VarNamedTuple` (see above for more details on this).
While the basics of the `VarInfo` interface remain the same, this brings with it many changes:

#### No more many `AbstractVarInfo` types

`SimpleVarInfo`, `untyped_varinfo`, `typed_varinfo`, and many other constructors, some exported some not, have been removed.
The remaining one is `VarInfo(...)`, which can take a model or a collection of values.
See the docstring for details.

Some related types and functions, that were not exported but may have been used by some, have also been removed, most notably `VarNamedVector` and its associated functions like `loosen_types!!` and `tighten_types!!`.

#### Setting and getting values

Previously the various `AbstractVarInfo` types had a multitude of functions for setting values:
`push!!`, `push!`, `setindex!`, `update!`, `update_internal!`, `insert_internal!`, `reset!`, etc.
These have all been replaced by two functions

  - `setindex_internal!!` is the one to use for setting the internal, vectorised representation of a variable. See the docstring for details.
  - `setindex_with_dist!!` is to be used when setting an `AbstractTransformedValue` into a VarInfo's values.

The order of the arguments for some of these functions has also changed, and now more closely matches the usual convention for `setindex!!`.

Note that `setindex!` (with a single `!`) is not defined, and thus you can't do `varinfo[varname] = new_value`.
Likewise, `setindex!!` does not exist: all modifications to a VarInfo should go via `setindex_internal!!` or (preferably `setindex_with_dist!!`).
However, you should really try not to use these functions unless you absolutely must!
They are quite low-level and we much prefer that you use the accumulator API instead.

`unflatten` works as before, but has been renamed to `unflatten!!`, since it may mutate the first argument and aliases memory with the second argument (it uses views rather than copies of the input vector).

There are probably also changes to the `VarInfo` interface that we've neglected to document here, since the overhaul of `VarInfo` has been quite complete.
If anything related to `VarInfo` is behaving unexpectedly, e.g. the arguments or return type of a function seem to have changed, please check the docstring, which should be comprehensive.

### Initialisation strategies

The interface for `AbstractInitStrategy` is slightly different: `DynamicPPL.init` must now return an `AbstractTransformedValue` instead of a tuple of `(transformed value, transform)`.
Please see the docstring, or [the initialisation strategies docs](https://turinglang.org/DynamicPPL.jl/v0.40/init/), for details.

Each initialisation strategy can decide what kind of `AbstractTransformedValue` to return.
This has no impact on whether the log-Jacobian is calculated or not, as that is determined by the *transform strategy* (see below).

### `init!!` and transform strategies

The initialisation strategy argument to `init!!` used to default to `InitFromPrior()`.
It is now mandatory to specify this explicitly.

When using `InitContext`, you can (and indeed sometimes must) now specify a *transform strategy* which controls whether values are interpreted as being in transformed space or not.
This in turn controls whether:

 1. Linked or unlinked values are stored in the VarInfo (and accumulators);
 2. The forward transform to calculate and accumulate the log-Jacobian for (if the transform strategy specifies no transformation, then the log-Jacobian is zero).

This is specified by passing an `AbstractTransformStrategy` as the last argument to `init!!`, i.e., `init!!(rng, model, vi, init_strategy, transform_strategy::AbstractTransformStrategy)`.

When calling `init!!(rng, model, vi, init_strategy)` without a transform strategy, it is automatically inferred from the current transformation state of `vi`.
This mimics the current behaviour of DynamicPPL.
However, when `vi isa OnlyAccsVarInfo`, this is not possible and thus a transform strategy **must** be provided.

In turn this also means that *initialisation strategies* are free to generate any `AbstractTransformedValue` that they like.
The conversion to the correct space is now the responsibility of the *transform strategy*.

Please see [the transform strategies docs](https://turinglang.org/DynamicPPL.jl/v0.40/transforms/) for more details.

### Function signature changes in tilde-pipeline

`tilde_assume!!`, `tilde_observe!!`, `accumulate_assume!!`, and `accumulate_observe!!` now take extra arguments.
Please see [the tilde-statements docs](https://turinglang.org/DynamicPPL.jl/v0.40/tilde/) for the full picture.

In particular

  - `tilde_assume!!(ctx, dist, vn, vi)` is now `tilde_assume!!(ctx, dist, vn, template, vi)`, where `template` is the value for the top-level symbol in `vn`.
    For example, if `vn` is `@varname(x[1])`, then `template` is the current value of `x` in the model.
    The DynamicPPL compiler is responsible for generating and providing this argument.

  - Likewise, `tilde_observe!!(ctx, dist, left, vn, vi)` is now `tilde_observe!!(ctx, dist, left, vn, template, vi)`, where `template` is the same as above.
  - `accumulate_assume!!(acc::AbstractAccumulator, val, logjac, vn, dist)` is now `accumulate_assume!!(acc, val, tval, logjac, vn, dist, template)`.
    `template` is the same as above.
    `tval` is either the `AbstractTransformedValue` that `DynamicPPL.init` provided (for InitContext), or the `AbstractTransformedValue` found inside the VarInfo (for DefaultContext).
  - `accumulate_assume!!(vi::AbstractVarInfo, val, logjac, vn, dist)` is now `accumulate_assume!!(vi, val, tval, logjac, vn, dist, template)`.
  - `accumulate_observe!!(acc::AbstractAccumulator, dist, left, vn)` is now `accumulate_observe!!(acc, dist, left, vn, template)`.
  - `accumulate_observe!!(vi::AbstractVarInfo, dist, left, vn)` is now `accumulate_observe!!(vi, dist, left, vn, template)`.

### `DynamicPPL.DebugUtils`

`DynamicPPL.DebugUtils.check_model_and_trace` is removed; use `DynamicPPL.DebugUtils.check_model` instead.

The signature of `DynamicPPL.DebugUtils.check_model` itself is also changed.
Instead of taking a `VarInfo` as the second argument, it doesn't need a `VarInfo` at all; it simply samples from the prior of the model.
To make this reproducible you can optionally pass `rng` as a first argument (before the model).

`DynamicPPL.DebugUtils.has_static_constraints` no longer accepts an `error_on_failure` keyword argument.
It now only checks for static constraints and does not otherwise perform model checks.
If you want to perform model checks, call `check_model` on top of this.

### `DynamicPPL.evaluate!!(model, varinfo)` now warns

This method has very complicated semantics; it's difficult to use properly.
In DynamicPPL we are moving away from trying to encode all the different ways of evaluating a model in the `varinfo` object, and in a future release of DynamicPPL this method will be removed entirely.

For now, the method still exists, but we would like to strongly encourage users to avoid using this method.
In place you should use `init!!([rng,] model, oavi::OnlyAccsVarInfo, init_strategy, transform_strategy)` instead, which is much more explicit, and more closely matches what DynamicPPL.jl will use exclusively in the future.
Please see [the model evaluation docs](https://turinglang.org/DynamicPPL.jl/v0.40/evaluation/) for more details.

### `ConditionContext` and `FixedContext` merged

The underlying code for `ConditionContext` and `FixedContext` is almost completely the same.
In this release, to reduce code duplication, they have been merged into a single implementation, `CondFixContext{Condition}` and `CondFixContext{Fix}`, where the type parameter controls whether conditioning or fixing is performed.

### Other miscellaneous breaking changes

  - The `Experimental` module had functions like `Experimental.determine_suitable_varinfo` for determining which `AbstractVarInfo` type was suitable for a given model. This is now redundant and has been removed.
  - `Bijectors.bijector(::Model)`, which creates a bijector from the vectorised variable space of the model to the linked variable space of the model, now has slightly different optional arguments. See the docstring for details.
  - `NamedDist` no longer allows variable names with `Colon`s in them, such as `x[:]`.
  - `value_iterator_from_chain` is removed; please use `AbstractMCMC.to_samples(DynamicPPL.ParamsWithStats, chain, model)` instead.

# 0.39.15

Fix AD performance with ReverseDiff (v0.39.9 inadvertently introduced a bug that did not cause any correctness issues, but did cause severe slowdowns with ReverseDiff -- this patch reverts that).

This is a backport of the same patch in v0.40.1.

# 0.39.14

Optimise AD performance with ReverseDiff.

# 0.39.13

Add compatibility with Mooncake.jl 0.5.

# 0.39.12

When constructing an `MCMCChains.Chains`, sampler statistics that are not `Union{Real,Missing}` are dropped from the chain (previously this would cause chain construction to fail).
Note that MCMCChains in general cannot contain non-numeric statistics, so this is the only reasonable behaviour.

# 0.39.11

Allow passing `accs::Union{NTuple{N,AbstractAccumulator},AccumulatorTuple}` into the `LogDensityFunction` constructor to specify custom accumulators to use when evaluating the model.
Previously, this was hard-coded.

# 0.39.10

Rename the internal functions `matchingvalue` and `get_matching_type` to `convert_model_argument` and `promote_model_type_argument` respectively.
The behaviour of `promote_model_type_argument` has also been slightly changed in some edge cases: for example, `promote_model_type_argument(ForwardDiff.Dual{Nothing,Float64,0}, Vector{Real})` now returns `Vector{ForwardDiff.Dual{Nothing,Real,0}}` instead of `Vector{ForwardDiff.Dual{Nothing,Float64,0}}`.
In other words, abstract types in the type argument are now properly respected.

This should have almost no impact on end users (unless you were passing `::Type{T}=Vector{Real}` into the model, with an abstract eltype).

# 0.39.9

The internals of `LogDensityFunction` have been changed slightly so that you do not need to specify `function_annotation` when performing AD with Enzyme.jl.
There are also some small performance improvements with other AD backends.

# 0.39.8

Allow the `getlogdensity` argument of `LogDensityFunction` to accept callable structs as well as functions.

# 0.39.7

Improve concreteness when merging two `Metadata` structs.

# 0.39.6

Mark `haskey(varinfo, varname)` as having zero derivative to make life easier for AD.

# 0.39.5

Fixed a bug which prevented passing immutable data (such as NamedTuples or ordinary structs) as arguments to DynamicPPL models, or fixing the model on such data.

# 0.39.4

Removed the internal functions `DynamicPPL.getranges`, `DynamicPPL.vector_getrange`, and `DynamicPPL.vector_getranges` (the new LogDensityFunction construction does exactly the same thing, so this specialised function was not needed).

# 0.39.3

`DynamicPPL.TestUtils.AD.run_ad` now generates much prettier output.
In particular, when a test fails, it also tells you the tolerances needed to make it pass.

# 0.39.2

`returned(model, parameters...)` now accepts any arguments that can be wrapped in `InitFromParams` (previously it would only accept `NamedTuple`, `AbstractDict{<:VarName}`, or a chain).

There should also be some minor performance improvements (maybe 10%) on AD with ForwardDiff / Mooncake.

# 0.39.1

`LogDensityFunction` now allows you to call `logdensity_and_gradient(ldf, x)` with `AbstractVector`s `x` that are not plain Vectors (they will be converted internally before calculating the gradient).

# 0.39.0

## Breaking changes

### Fast Log Density Functions

This version provides a reimplementation of `LogDensityFunction` that provides performance improvements on the order of 2–10× for both model evaluation as well as automatic differentiation.
Exact speedups depend on the model size: larger models have less significant speedups because the bulk of the work is done in calls to `logpdf`.

For more information about how this is accomplished, please see https://github.com/TuringLang/DynamicPPL.jl/pull/1113 as well as the `src/logdensityfunction.jl` file, which contains extensive comments.

As a result of this change, `LogDensityFunction` no longer stores a VarInfo inside it.
In general, if `ldf` is a `LogDensityFunction`, it is now only valid to access `ldf.model` and `ldf.adtype`.
If you were previously relying on this behaviour, you will need to store a VarInfo separately.

### Threadsafe evaluation

DynamicPPL models have traditionally supported running some probabilistic statements (e.g. tilde-statements, or `@addlogprob!`) in parallel.
Prior to DynamicPPL 0.39, thread safety for such models used to be enabled by default if Julia was launched with more than one thread.

In DynamicPPL 0.39, **thread-safe evaluation is now disabled by default**.
If you need it (see below for more discussion of when you _do_ need it), you **must** now manually mark it as so, using:

```julia
@model f() = ...
model = f()
model = setthreadsafe(model, true)
```

The problem with the previous on-by-default is that it can sacrifice a huge amount of performance when thread safety is not needed.
This is especially true when running Julia in a notebook, where multiple threads are often enabled by default.
Furthermore, it is not actually the correct approach: just because Julia has multiple threads does not mean that a particular model actually requires threadsafe evaluation.

**A model requires threadsafe evaluation if, and only if, the VarInfo object used inside the model is manipulated in parallel.**
This can occur if any of the following are inside `Threads.@threads` or other concurrency functions / macros:

  - tilde-statements
  - calls to `@addlogprob!`
  - any direct manipulation of the special `__varinfo__` variable

If you have none of these inside threaded blocks, then you do not need to mark your model as threadsafe.
**Notably, the following do not require threadsafe evaluation:**

  - Using threading for any computation that does not involve VarInfo. For example, you can calculate a log-probability in parallel, and then add it using `@addlogprob!` outside of the threaded block. This does not require threadsafe evaluation.
  - Sampling with `AbstractMCMC.MCMCThreads()`.

For more information about threadsafe evaluation, please see [the Turing docs](https://turinglang.org/docs/usage/threadsafe-evaluation/).

When threadsafe evaluation is enabled for a model, an internal flag is set on the model.
The value of this flag can be queried using `DynamicPPL.requires_threadsafe(model)`, which returns a boolean.
This function is newly exported in this version of DynamicPPL.

### Parent and leaf contexts

The `DynamicPPL.NodeTrait` function has been removed.
Instead of implementing this, parent contexts should subtype `DynamicPPL.AbstractParentContext`.
This is an abstract type which requires you to overload two functions, `DynamicPPL.childcontext` and `DynamicPPL.setchildcontext`.

There should generally be few reasons to define your own parent contexts (the only one we are aware of, outside of DynamicPPL itself, is `Turing.Inference.GibbsContext`), so this change should not really affect users.

Leaf contexts require no changes, apart from a removal of the `NodeTrait` function.

`ConditionContext` and `PrefixContext` are no longer exported.
You should not need to use these directly, please use `AbstractPPL.condition` and `DynamicPPL.prefix` instead.

### ParamsWithStats

In the 'stats' part of `DynamicPPL.ParamsWithStats`, the log-joint is now consistently represented with the key `logjoint` instead of `lp`.

### Miscellaneous

Removed the method `returned(::Model, values, keys)`; please use `returned(::Model, ::AbstractDict{<:VarName})` instead.

The unexported functions `supports_varname_indexing(chain)`, `getindex_varname(chain)`, and `varnames(chain)` have been removed.

The method `DynamicPPL.init` (for implementing `AbstractInitStrategy`) now has a different signature: it must return a tuple of the generated value, plus a transform function that maps it back to unlinked space.
This is a generalisation of the previous behaviour, where `init` would always return an unlinked value (in effect forcing the transform to be the identity function).

The family of functions `returned(model, chain)`, along with the same signatures of `pointwise_logdensities`, `logjoint`, `loglikelihood`, and `logprior`, have been changed such that if the chain does not contain all variables in the model, an error is thrown.
Previously the behaviour would have been to sample missing variables.

# 0.38.10

`returned(model, chain)` and `pointwise_logdensities(model, chain)` will now error if a value for a random variable cannot be found in the chain.
(Previously, they would instead resample such variables, which could lead to silent mistakes.)

If you encounter this error and it is accompanied by a warning about `hasvalue` not being implemented, you should be able to fix this by [using FlexiChains instead of MCMCChains](https://github.com/penelopeysm/FlexiChains.jl).
(Alternatively, implementations of `hasvalue` for unsupported distributions are more than welcome; these must be provided in the Distributions extension of AbstractPPL.jl.)

# 0.38.9

Remove warning when using Enzyme as the AD backend.

# 0.38.8

Added a new exported struct, `DynamicPPL.ParamsWithStats`.
This can broadly be used to represent the output of a model: it consists of an `OrderedDict` of `VarName` parameters and their values, along with a `stats` NamedTuple which can hold arbitrary data, such as (but not limited to) log-probabilities.

Implemented the functions `AbstractMCMC.to_samples` and `AbstractMCMC.from_samples`, which convert between an `MCMCChains.Chains` object and a matrix of `DynamicPPL.ParamsWithStats` objects.

# 0.38.7

Made a small tweak to DynamicPPL's compiler output to avoid potential undefined variables when resuming model functions midway through (e.g. with Libtask in Turing's SMC/PG samplers).

# 0.38.6

Renamed keyword argument `only_ddpl` to `only_dppl` for `Experimental.is_suitable_varinfo`.

# 0.38.5

Improve performance of VarNamedVector, mostly by changing how it handles contiguification.

# 0.38.4

Improve performance of VarNamedVector. It should now be very nearly on par with Metadata for all models we've benchmarked on.

# 0.38.3

Add an implementation of `returned(::Model, ::AbstractDict{<:VarName})`.
Please note we generally recommend using Dict, as NamedTuples cannot correctly represent variables with indices / fields on the left-hand side of tildes, like `x[1]` or `x.a`.

The generic method `returned(::Model, values, keys)` is deprecated and will be removed in the next minor version.

# 0.38.2

Added a compatibility entry for JET@0.11.

# 0.38.1

Added `from_linked_vec_transform` and `from_vec_transform` methods for `ProductNamedTupleDistribution`.
This patch allows sampling from `ProductNamedTupleDistribution` in DynamicPPL models.

# 0.38.0

## Breaking changes

### Introduction of `InitContext`

DynamicPPL 0.38 introduces a new evaluation context, `InitContext`.
It is used to generate fresh values for random variables in a model.

Evaluation contexts are stored inside a `DynamicPPL.Model` object, and control what happens with tilde-statements when a model is run.
The two major leaf (basic) contexts are `DefaultContext` and, now, `InitContext`.
`DefaultContext` is the default context, and it simply uses the values that are already stored in the `VarInfo` object passed to the model evaluation function.
On the other hand, `InitContext` ignores values in the VarInfo object and inserts new values obtained from a specified source.
(It follows also that the VarInfo being used may be empty, which means that `InitContext` is now also the way to obtain a fresh VarInfo for a model.)

DynamicPPL 0.38 provides three flavours of _initialisation strategies_, which are specified as the second argument to `InitContext`:

  - `InitContext(rng, InitFromPrior())`: New values are sampled from the prior distribution (on the right-hand side of the tilde).
  - `InitContext(rng, InitFromUniform(a, b))`: New values are sampled uniformly from the interval `[a, b]`, and then invlinked to the support of the distribution on the right-hand side of the tilde.
  - `InitContext(rng, InitFromParams(p, fallback))`: New values are obtained by indexing into the `p` object, which can be a `NamedTuple` or `Dict{<:VarName}`. If a variable is not found in `p`, then the `fallback` strategy is used, which is simply another of these strategies. In particular, `InitFromParams` enables the case where different variables are to be initialised from different sources.

(It is possible to define your own initialisation strategy; users who wish to do so are referred to the DynamicPPL API documentation and source code.)

**The main impact on the upcoming Turing.jl release** is that, instead of providing initial values for sampling, the user will be expected to provide an initialisation strategy instead.
This is a more flexible approach, and not only solves a number of pre-existing issues with initialisation of Turing models, but also improves the clarity of user code.
In particular:

  - When providing a set of fixed parameters (i.e. `InitFromParams(p)`), `p` must now either be a NamedTuple or a Dict. Previously Vectors were allowed, which is error-prone because the ordering of variables in a VarInfo is not obvious.
  - The parameters in `p` must now always be provided in unlinked space (i.e., in the space of the distribution on the right-hand side of the tilde). Previously, whether a parameter was expected to be in linked or unlinked space depended on whether the VarInfo was linked or not, which was confusing.

### Removal of `SamplingContext`

For developers working on DynamicPPL, `InitContext` now completely replaces what used to be `SamplingContext`, `SampleFromPrior`, and `SampleFromUniform`.
Evaluating a model with `SamplingContext(SampleFromPrior())` (e.g. with `DynamicPPL.evaluate_and_sample!!(model, VarInfo(), SampleFromPrior())` has a direct one-to-one replacement in `DynamicPPL.init!!(model, VarInfo(), InitFromPrior())`.
Please see the docstring of `init!!` for more details.
Likewise `SampleFromUniform()` can be replaced with `InitFromUniform()`.
`InitFromParams()` provides new functionality which was previously implemented in the roundabout way of manipulating the VarInfo (e.g. using `unflatten`, or even more hackily by directly modifying values in the VarInfo), and then evaluating using `DefaultContext`.

The main change that this is likely to create is for those who are implementing samplers or inference algorithms.
The exact way in which this happens will be detailed in the Turing.jl changelog when a new release is made.
Broadly speaking, though, `SamplingContext(MySampler())` will be removed so if your sampler needs custom behaviour with the tilde-pipeline you will likely have to define your own context.

### Removal of `DynamicPPL.Sampler`

`DynamicPPL.Sampler` and **all associated interface functions** have also been removed entirely.
If you were using these, the corresponding replacements are:

  - `DynamicPPL.Sampler(S)`: just don't wrap `S`; but make sure `S` subtypes `AbstractMCMC.AbstractSampler`
  - `DynamicPPL.initialstep`: directly implement `AbstractMCMC.step` and `AbstractMCMC.step_warmup` as per the AbstractMCMC interface
  - `DynamicPPL.loadstate`: `Turing.loadstate` (will be introduced in the next version)
  - `DynamicPPL.default_chain_type`: removed, just use the `chain_type` keyword argument directly
  - `DynamicPPL.initialsampler`: `Turing.Inference.init_strategy` (will be introduced in the next version; note that this function must return an `AbstractInitStrategy`, see above for explanation)
  - `DynamicPPL.default_varinfo`: `Turing.Inference.default_varinfo` (will be introduced in the next version)
  - `DynamicPPL.TestUtils.test_sampler` and related methods: removed, please implement your own testing utilities as needed

### Simplification of the tilde-pipeline

There are now only two functions in the tilde-pipeline that need to be overloaded to change the behaviour of tilde-statements, namely, `tilde_assume!!` and `tilde_observe!!`.
Other functions such as `tilde_assume` and `assume` (and their `observe` counterparts) have been removed.

Note that this was effectively already the case in DynamicPPL 0.37 (where they were just wrappers around each other).
The separation of these functions was primarily implemented to avoid performing extra work where unneeded (e.g. to not calculate the log-likelihood when `PriorContext` was being used). This functionality has since been replaced with accumulators (see the 0.37 changelog for more details).

### Removal of the `"del"` flag

Previously `VarInfo` (or more correctly, the `Metadata` object within a `VarInfo`), had a flag called `"del"` for all variables. If it was set to `true` the variable was to be overwritten with a new value at the next evaluation. The new `InitContext` and related changes above make this flag unnecessary, and it has been removed.

The only flag other than `"del"` that `Metadata` ever used was `"trans"`. Thus the generic functions `set_flag!`, `unset_flag!` and `is_flagged!` have also been removed in favour of more specific ones. We've also used this opportunity to name the `"trans"` flag and the corresponding `istrans` function to be more explicit. The new, exported interface consists of the `is_transformed` and `set_transformed!!` functions.

### Removal of `resume_from`

The `resume_from=chn` keyword argument to `sample` has been removed; please use the `initial_state` argument instead.
`loadstate` will be exported from Turing in the next release of Turing.

### Change of output type for `pointwise_logdensities`

The functions `pointwise_prior_logdensities`, `pointwise_logdensities`, and `pointwise_loglikelihoods` when called on `MCMCChains.Chains` objects, now return new `MCMCChains.Chains` objects by default, instead of dictionaries of matrices.

If you want the old behaviour, you can pass `OrderedDict` as the third argument, i.e., `pointwise_logdensities(model, chain, OrderedDict)`.

## Other changes

### `predict(model, chain; include_all)`

The `include_all` keyword argument for `predict` now works even when no RNG is specified (previously it would only work when an RNG was explicitly passed).

### `DynamicPPL.setleafcontext(model, context)`

This convenience method has been added to quickly modify the leaf context of a model.

### Reimplementation of functions using `InitContext`

A number of functions have been reimplemented and unified with the help of `InitContext`.
In particular, this release brings substantial performance improvements for `returned` and `predict`.
Their APIs are the same.

### Upstreaming of VarName functionality

The implementation of the `varname_leaves` and `varname_and_value_leaves` functions have been moved to AbstractPPL.jl.
Their behaviour is otherwise identical, and they are still accessible from the DynamicPPL module (though still not exported).

# 0.37.5

A minor optimisation for Enzyme AD on DynamicPPL models.

# 0.37.4

An extension for MarginalLogDensities.jl has been added.

Loading DynamicPPL and MarginalLogDensities now provides the `DynamicPPL.marginalize` function to marginalise out variables from a model.
This is useful for averaging out random effects or nuisance parameters while improving inference on fixed effects/parameters of interest.
The `marginalize` function returns a `MarginalLogDensities.MarginalLogDensity`, a function-like callable struct that returns the approximate log-density of a subset of the parameters after integrating out the rest of them.
By default, this uses the Laplace approximation and sparse AD, making the marginalisation computationally very efficient.
Note that the Laplace approximation relies on the model being differentiable with respect to the marginalised variables, and that their posteriors are unimodal and approximately Gaussian.

Please see [the MarginalLogDensities documentation](https://eloceanografo.github.io/MarginalLogDensities.jl/stable) and the [new Marginalisation section of the DynamicPPL documentation](https://turinglang.org/DynamicPPL.jl/v0.37/api/#Marginalisation) for further information.

# 0.37.3

Prevents inlining of `DynamicPPL.istrans` with Enzyme, which allows Enzyme to differentiate models where `VarName`s have the same symbol but different types.

# 0.37.2

Make the `resume_from` keyword work for multiple-chain (parallel) sampling as well.
Prior to this version, it was silently ignored.
Note that to get the correct behaviour you also need to have a recent version of MCMCChains (v7.2.1).

# 0.37.1

Update DynamicPPLMooncakeExt to work with Mooncake 0.4.147.

# 0.37.0

DynamicPPL 0.37 comes with a substantial reworking of its internals.
Fundamentally, there is no change to the actual modelling syntax: if you are a Turing.jl user, for example, this release will not affect you too much (apart from the changes to `@addlogprob!`).
Any such changes will be covered separately in the Turing.jl changelog when a release is made.
However, if you are a package developer or someone who uses DynamicPPL's functionality directly, you will notice a number of changes.

To avoid overwhelming the reader, we begin by listing the most important, user-facing changes, before explaining the changes to the internals in more detail.

Note that virtually all changes listed here are breaking.

**Public-facing changes**

## Submodel macro

The `@submodel` macro is fully removed; please use `to_submodel` instead.

## `DynamicPPL.TestUtils.AD.run_ad`

The three keyword arguments, `test`, `reference_backend`, and `expected_value_and_grad` have been merged into a single `test` keyword argument.
Please see the API documentation for more details.
(The old `test=true` and `test=false` values are still valid, and you only need to adjust the invocation if you were explicitly passing the `reference_backend` or `expected_value_and_grad` arguments.)

There is now also an `rng` keyword argument to help seed parameter generation.

Instead of specifying `value_atol` and `grad_atol`, you can now specify `atol` and `rtol` which are used for both value and gradient.
Their semantics are the same as in Julia's `isapprox`; two values are equal if they satisfy either `atol` or `rtol`.

Finally, the `ADResult` object returned by `run_ad` now has both `grad_time` and `primal_time` fields, which contain (respectively) the time it took to calculate the gradient of logp, and the time taken to calculate logp itself.
Times are reported in seconds.
Previously there was only a single `time_vs_primal` field which represented the ratio of these two.
You can of course access the same quantity by dividing `grad_time` by `primal_time`.

## `DynamicPPL.TestUtils.check_model`

You now need to explicitly pass a `VarInfo` argument to `check_model` and `check_model_and_trace`.
Previously, these functions would generate a new VarInfo for you (using an optionally provided `rng`).

## Evaluating model log-probabilities in more detail

Previously, during evaluation of a model, DynamicPPL only had the capability to store a _single_ log probability (`logp`) field.
`DefaultContext`, `PriorContext`, and `LikelihoodContext` were used to control what this field represented: they would accumulate the log joint, log prior, or log likelihood, respectively.

In this version, we have overhauled this quite substantially.
The technical details of exactly _how_ this is done is covered in the 'Accumulators' section below, but the upshot is that the log prior, log likelihood, and log Jacobian terms (for any linked variables) are separately tracked.

Specifically, you will want to use the following functions to access these log probabilities:

  - `getlogprior(varinfo)` to get the log prior. **Note:** This version introduces new, more consistent behaviour for this function, in that it always returns the log-prior of the values in the original, untransformed space, even if the `varinfo` has been linked.
  - `getloglikelihood(varinfo)` to get the log likelihood.
  - `getlogjoint(varinfo)` to get the log joint probability. **Note:** Similar to `getlogprior`, this function now always returns the log joint of the values in the original, untransformed space, even if the `varinfo` has been linked.

If you are using linked VarInfos (e.g. if you are writing a sampler), you may find that you need to obtain the log probability of the variables in the transformed space.
To this end, you can use:

  - `getlogjac(varinfo)` to get the log Jacobian of the link transforms for any linked variables.
  - `getlogprior_internal(varinfo)` to get the log prior of the variables in the transformed space.
  - `getlogjoint_internal(varinfo)` to get the log joint probability of the variables in the transformed space.

Since transformations only apply to random variables, the likelihood is unaffected by linking.

## Removal of `PriorContext` and `LikelihoodContext`

Following on from the above, a number of DynamicPPL's contexts have been removed, most notably `PriorContext` and `LikelihoodContext`.
Although these are not the only _exported_ contexts, we consider unlikely that anyone was using _other_ contexts manually: if you have a question about contexts _other_ than these, please continue reading the 'Internals' section below.

If you were evaluating a model with `PriorContext`, you can now just evaluate it with `DefaultContext`, and instead of calling `getlogp(varinfo)`, you can call `getlogprior(varinfo)` (and similarly for the likelihood).

If you were constructing a `LogDensityFunction` with `PriorContext`, you can now stick to `DefaultContext`.
`LogDensityFunction` now has an extra field, called `getlogdensity`, which represents a function that takes a `VarInfo` and returns the log density you want.
Thus, if you pass `getlogprior_internal` as the value of this parameter, you will get the same behaviour as with `PriorContext`.
(You should consider whether your use case needs the log prior in the transformed space, or the original space, and use (respectively) `getlogprior_internal` or `getlogprior` as needed.)

The other case where one might use `PriorContext` was to use `@addlogprob!` to add to the log prior.
Previously, this was accomplished by manually checking `__context__ isa DynamicPPL.PriorContext`.
Now, you can write `@addlogprob (; logprior=x, loglikelihood=y)` to add `x` to the log-prior and `y` to the log-likelihood.

## Removal of `order` and `num_produce`

The `VarInfo` type used to carry with it:

  - `num_produce`, an integer which recorded the number of observe tilde-statements that had been evaluated so far; and
  - `order`, an integer per `VarName` which recorded the value of `num_produce` at the time that the variable was seen.

These fields were used in particle samplers in Turing.jl.
In DynamicPPL 0.37, these fields and the associated functions have been removed:

  - `get_num_produce`
  - `set_num_produce!!`
  - `reset_num_produce!!`
  - `increment_num_produce!!`
  - `set_retained_vns_del!`
  - `setorder!!`

Because this is one of the more arcane features of DynamicPPL, some extra explanation is warranted.

`num_produce` and `order`, along with the `del` flag in `VarInfo`, were used to control whether new values for variables were sampled during model execution.
For example, the particle Gibbs method has a _reference particle_, for which variables are never resampled.
However, if the reference particle is _forked_ (i.e., if the reference particle is selected by a resampling step multiple times and thereby copied), then the variables that have not yet been evaluated must be sampled anew to ensure that the new particle is independent of the reference particle.

Previously, this was accomplished by setting the `del` flag in the `VarInfo` object for all variables with `order` greater or equal to than `num_produce`.
Note that setting the `del` flag does not itself trigger a new value to be sampled; rather, it indicates that a new value should be sampled _if the variable is encountered again_.
[This Turing.jl PR](https://github.com/TuringLang/Turing.jl/pull/2629) changes the implementation to set the `del` flag for _all_ variables in the `VarInfo`.
Since the `del` flag only makes a difference when encountering a variable, this approach is entirely equivalent as long as the same variable is not seen multiple times in the model.
The interested reader is referred to that PR for more details.

**Internals**

## Accumulators

This release overhauls how VarInfo objects track variables such as the log joint probability. The new approach is to use what we call accumulators: Objects that the VarInfo carries on it that may change their state at each `tilde_assume!!` and `tilde_observe!!` call based on the value of the variable in question. They replace both variables that were previously hard-coded in the `VarInfo` object (`logp` and `num_produce`) and some contexts. This brings with it a number of breaking changes:

  - `PriorContext` and `LikelihoodContext` no longer exist. By default, a `VarInfo` tracks both the log prior and the log likelihood separately, and they can be accessed with `getlogprior` and `getloglikelihood`. If you want to execute a model while only accumulating one of the two (to save clock cycles), you can do so by creating a `VarInfo` that only has one accumulator in it, e.g. `varinfo = setaccs!!(varinfo, (LogPriorAccumulator(),))`.
  - `MiniBatchContext` does not exist anymore. It can be replaced by creating and using a custom accumulator that replaces the default `LikelihoodContext`. We may introduce such an accumulator in DynamicPPL in the future, but for now you'll need to do it yourself.
  - `tilde_observe` and `observe` have been removed. `tilde_observe!!` still exists, and any contexts should modify its behaviour. We may further rework the call stack under `tilde_observe!!` in the near future.
  - `tilde_assume` no longer returns the log density of the current assumption as its second return value. We may further rework the `tilde_assume!!` call stack as well.
  - For literal observation statements like `0.0 ~ Normal(blahblah)` we used to call `tilde_observe!!` without the `vn` argument. This method no longer exists. Rather we call `tilde_observe!!` with `vn` set to `nothing`.
  - `@addlogprob!` now _always_ adds to the log likelihood. Previously it added to the log probability that the execution context specified, e.g. the log prior when using `PriorContext`.
  - `getlogp` now returns a `NamedTuple` with keys `logprior` and `loglikelihood`. If you want the log joint probability, which is what `getlogp` used to return, use `getlogjoint`.
  - Correspondingly `setlogp!!` and `acclogp!!` should now be called with a `NamedTuple` with keys `logprior` and `loglikelihood`. The `acclogp!!` method with a single scalar value has been deprecated and falls back on `accloglikelihood!!`, and the single scalar version of `setlogp!!` has been removed. Corresponding setter/accumulator functions exist for the log prior as well.

## Evaluation contexts

Historically, evaluating a DynamicPPL model has required three arguments: a model, some kind of VarInfo, and a context.
It's less known, though, that since DynamicPPL 0.14.0 the _model_ itself actually contains a context as well.
This version therefore excises the context argument, and instead uses `model.context` as the evaluation context.

The upshot of this is that many functions that previously took a context argument now no longer do.
There were very few such functions where the context argument was actually used (most of them simply took `DefaultContext()` as the default value).

`evaluate!!(model, varinfo, ext_context)` is removed, and broadly speaking you should replace calls to that with `new_model = contextualize(model, ext_context); evaluate!!(new_model, varinfo)`.
If the 'external context' `ext_context` is a parent context, then you should wrap `model.context` appropriately to ensure that its information content is not lost.
If, on the other hand, `ext_context` is a `DefaultContext`, then you can just drop the argument entirely.

**To aid with this process, `contextualize` is now exported from DynamicPPL.**

The main situation where one _did_ want to specify an additional evaluation context was when that context was a `SamplingContext`.
Doing this would allow you to run the model and sample fresh values, instead of just using the values that existed in the VarInfo object.
Thus, this release also introduces the **unexported** function `evaluate_and_sample!!`.
Essentially, `evaluate_and_sample!!(rng, model, varinfo, sampler)` is a drop-in replacement for `evaluate!!(model, varinfo, SamplingContext(rng, sampler))`.
**Do note that this is an internal method**, and its name or semantics are liable to change in the future without warning.

There are many methods that no longer take a context argument, and listing them all would be too much.
However, here are the more user-facing ones:

  - `LogDensityFunction` no longer has a context field (or type parameter)
  - `DynamicPPL.TestUtils.AD.run_ad` no longer uses a context (and the returned `ADResult` object no longer has a context field)
  - `VarInfo(rng, model, sampler)` and other VarInfo constructors / functions that made VarInfos (e.g. `typed_varinfo`) from a model
  - `(::Model)(args...)`: specifically, this now only takes `rng` and `varinfo` arguments (with both being optional)
  - If you are using the `__context__` special variable inside a model, you will now have to use `__model__.context` instead

And a couple of more internal changes:

  - Just like `evaluate!!`, the other functions `_evaluate!!`, `evaluate_threadsafe!!`, and `evaluate_threadunsafe!!` now no longer accept context arguments
  - `evaluate!!` no longer takes rng and sampler (if you used this, you should use `evaluate_and_sample!!` instead, or construct your own `SamplingContext`)
  - The model evaluation function, `model.f` for some `model::Model`, no longer takes a context as an argument
  - The internal representation and API dealing with submodels (i.e., `ReturnedModelWrapper`, `Sampleable`, `should_auto_prefix`, `is_rhs_model`) has been simplified. If you need to check whether something is a submodel, just use `x isa DynamicPPL.Submodel`. Note that the public API i.e. `to_submodel` remains completely untouched.

# 0.36.15

Bumped minimum Julia version to 1.10.8 to avoid potential crashes with `Core.Compiler.widenconst` (which Mooncake uses).

# 0.36.14

Added compatibility with AbstractPPL@0.12.

# 0.36.13

Added documentation for the `returned(::Model, ::MCMCChains.Chains)` method.

# 0.36.12

Removed several unexported functions.
The only notable one is `DynamicPPL.alg_str`, which was used in old versions of AdvancedVI and the Turing test suite.

# 0.36.11

Make `ThreadSafeVarInfo` hold a total of `Threads.nthreads() * 2` logp values, instead of just `Threads.nthreads()`.
This fix helps to paper over the cracks in using `threadid()` to index into the `ThreadSafeVarInfo` object.

# 0.36.10

Added compatibility with ForwardDiff 1.0.

# 0.36.9

Fixed a failure when sampling from `ProductNamedTupleDistribution` due to
missing `tovec` methods for `NamedTuple` and `Tuple`.

# 0.36.8

Made `LogDensityFunction` a subtype of `AbstractMCMC.AbstractModel`.

# 0.36.7

Added compatibility with MCMCChains 7.0.

# 0.36.6

`DynamicPPL.TestUtils.run_ad` now takes an extra `context` keyword argument, which is passed to the `LogDensityFunction` constructor.

# 0.36.5

`varinfo[:]` now returns an empty vector if `varinfo::DynamicPPL.NTVarInfo` is empty, rather than erroring.

In its place, `check_model` now issues a warning if the model is empty.

# 0.36.4

Added compatibility with DifferentiationInterface.jl 0.7, and also with JET.jl 0.10.

The JET compatibility entry should only affect you if you are using DynamicPPL on the Julia 1.12 pre-release.

# 0.36.3

Moved the `bijector(model)`, where `model` is a `DynamicPPL.Model`, function from the Turing main repo.

# 0.36.2

Improved docstrings for AD testing utilities.

# 0.36.1

Fixed a missing method for `tilde_assume`.

# 0.36.0

**Breaking changes**

## Submodels: conditioning

Variables in a submodel can now be conditioned and fixed in a correct way.
See https://github.com/TuringLang/DynamicPPL.jl/issues/857 for a full illustration, but essentially it means you can now do this:

```julia
@model function inner()
    x ~ Normal()
    return y ~ Normal()
end
@model function outer()
    return a ~ to_submodel(inner() | (x=1.0,))
end
```

and the `a.x` variable will be correctly conditioned.
(Previously, you would have to condition `inner()` with the variable `a.x`, meaning that you would need to know what prefix to use before you had actually prefixed it.)

## Submodel prefixing

The way in which VarNames in submodels are prefixed has been changed.
This is best explained through an example.
Consider this model and submodel:

```julia
using DynamicPPL, Distributions
@model inner() = x ~ Normal()
@model outer() = a ~ to_submodel(inner())
```

In previous versions, the inner variable `x` would be saved as `a.x`.
However, this was represented as a single symbol `Symbol("a.x")`:

```julia
julia> dump(keys(VarInfo(outer()))[1])
VarName{Symbol("a.x"), typeof(identity)}
  optic: identity (function of type typeof(identity))
```

Now, the inner variable is stored as a field `x` on the VarName `a`:

```julia
julia> dump(keys(VarInfo(outer()))[1])
VarName{:a, Accessors.PropertyLens{:x}}
  optic: Accessors.PropertyLens{:x} (@o _.x)
```

In practice, this means that if you are trying to condition a variable in the submodel, you now need to use

```julia
outer() | (@varname(a.x) => 1.0,)
```

instead of either of these (which would have worked previously)

```julia
outer() | (@varname(var"a.x") => 1.0,)
outer() | (a.x=1.0,)
```

In a similar way, if the variable on the left-hand side of your tilde statement is not just a single identifier, any fields or indices it accesses are now properly respected.
Consider the following setup:

```julia
using DynamicPPL, Distributions
@model inner() = x ~ Normal()
@model function outer()
    a = Vector{Float64}(undef, 1)
    a[1] ~ to_submodel(inner())
    return a
end
```

In this case, the variable sampled is actually the `x` field of the first element of `a`:

```julia
julia> only(keys(VarInfo(outer()))) == @varname(a[1].x)
true
```

Before this version, it used to be a single variable called `var"a[1].x"`.

Note that if you are sampling from a model with submodels, this doesn't affect the way you interact with the `MCMCChains.Chains` object, because VarNames are converted into Symbols when stored in the chain.
(This behaviour will likely be changed in the future, in that Chains should be indexable by VarNames and not just Symbols, but that has not been implemented yet.)

## AD testing utilities

`DynamicPPL.TestUtils.AD.run_ad` now links the VarInfo by default.
To disable this, pass the `linked=false` keyword argument.
If the calculated value or gradient is incorrect, it also throws a `DynamicPPL.TestUtils.AD.ADIncorrectException` rather than a test failure.
This exception contains the actual and expected gradient so you can inspect it if needed; see the documentation for more information.
From a practical perspective, this means that if you need to add this to a test suite, you need to use `@test run_ad(...) isa Any` rather than just `run_ad(...)`.

## SimpleVarInfo linking / invlinking

Linking a linked SimpleVarInfo, or invlinking an unlinked SimpleVarInfo, now displays a warning instead of an error.

## VarInfo constructors

`VarInfo(vi::VarInfo, values)` has been removed. You can replace this directly with `unflatten(vi, values)` instead.

The `metadata` argument to `VarInfo([rng, ]model[, sampler, context, metadata])` has been removed.
If you were not using this argument (most likely), then there is no change needed.
If you were using the `metadata` argument to specify a blank `VarNamedVector`, then you should replace calls to `VarInfo` with `DynamicPPL.typed_vector_varinfo` instead (see 'Other changes' below).

The `UntypedVarInfo` constructor and type is no longer exported.
If you needed to construct one, you should now use `DynamicPPL.untyped_varinfo` instead.

The `TypedVarInfo` constructor and type is no longer exported.
The _type_ has been replaced with `DynamicPPL.NTVarInfo`.
The _constructor_ has been replaced with `DynamicPPL.typed_varinfo`.

Note that the exact kind of VarInfo returned by `VarInfo(rng, model, ...)` is an implementation detail.
Previously, it was guaranteed that this would always be a VarInfo whose metadata was a `NamedTuple` containing `Metadata` structs.
Going forward, this is no longer the case, and you should only assume that the returned object obeys the `AbstractVarInfo` interface.

**Other changes**

While these are technically breaking, they are only internal changes and do not affect the public API.
The following four functions have been added and/or reworked to make it easier to construct VarInfos with different types of metadata:

 1. `DynamicPPL.untyped_varinfo([rng, ]model[, sampler, context])`
 2. `DynamicPPL.typed_varinfo([rng, ]model[, sampler, context])`
 3. `DynamicPPL.untyped_vector_varinfo([rng, ]model[, sampler, context])`
 4. `DynamicPPL.typed_vector_varinfo([rng, ]model[, sampler, context])`

The reason for this change is that there were several flavours of VarInfo.
Some, like `typed_varinfo`, were easy to construct because we had convenience methods for them; however, the others were more difficult.
This change makes it easier to access different VarInfo types, and also makes it more explicit which one you are constructing.

# 0.35.9

Fixed the `isnan` check introduced in 0.35.7 for distributions which returned NamedTuple.

# 0.35.8

Added the `DynamicPPL.TestUtils.AD.run_ad` function to test the correctness and/or benchmark the performance of an automatic differentiation backend on DynamicPPL models.
Please see [the docstring](https://turinglang.org/DynamicPPL.jl/api/#DynamicPPL.TestUtils.AD.run_ad) for more information.

# 0.35.7

`check_model_and_trace` now errors if any NaN's are encountered when evaluating the model.

# 0.35.6

Fixed the implementation of `.~`, such that running a model with it no longer requires DynamicPPL itself to be loaded.

# 0.35.5

Several internal methods have been removed:

  - `DynamicPPL.getall(vi::AbstractVarInfo)` has been removed. You can directly replace this with `getindex_internal(vi, Colon())`.
  - `DynamicPPL.setall!(vi::AbstractVarInfo, values)` has been removed. Rewrite the calling function to not assume mutation and use `unflatten(vi, values)` instead.
  - `DynamicPPL.replace_values(md::Metadata, values)` and `DynamicPPL.replace_values(nt::NamedTuple, values)` (where the `nt` is a NamedTuple of Metadatas) have been removed. Use `DynamicPPL.unflatten_metadata` as a direct replacement.
  - `DynamicPPL.set_values!!(vi::AbstractVarInfo, values)` has been renamed to `DynamicPPL.set_initial_values(vi::AbstractVarInfo, values)`; it also no longer mutates the varinfo argument.

The **exported** method `VarInfo(vi::VarInfo, values)` has been deprecated, and will be removed in the next minor version. You can replace this directly with `unflatten(vi, values)` instead.

# 0.35.4

Fixed a type instability in an implementation of `with_logabsdet_jacobian`, which resulted in the log-jacobian returned being an Int in some cases and a Float in others.
This resolves an Enzyme.jl error on a number of models.
More generally, this version also changes the type of various log probabilities to be more consistent with one another.
Although we aren't fully there yet, our eventual aim is that log probabilities will generally default to Float64 on 64-bit systems, and Float32 on 32-bit systems.
If you run into any issues with these types, please get in touch.

# 0.35.3

`model | (@varname(x) => 1.0, @varname(y) => 2.0)` now works.
Previously, this would throw a `MethodError` if the tuple had more than one element.

# 0.35.2

`unflatten(::VarInfo, params)` now works with params that have non-float types (such as Int or Bool).

# 0.35.1

`subset(::AbstractVarInfo, ::AbstractVector{<:VarName})` now preserves the ordering of the varnames in the original varinfo argument.
Previously, this would select the varnames according to their order in the second argument.
This fixes an upstream Turing.jl issue with Gibbs sampling when a component sampler was assigned multiple variables.

# 0.35.0

**Breaking changes**

## `.~` right hand side must be a univariate distribution

Previously we allowed statements like

```julia
x .~ [Normal(), Gamma()]
```

where the right hand side of a `.~` was an array of distributions, and ones like

```julia
x .~ MvNormal(fill(0.0, 2), I)
```

where the right hand side was a multivariate distribution.

These are no longer allowed. The only things allowed on the right hand side of a `.~` statement are univariate distributions, such as

```julia
x = Array{Float64,3}(undef, 2, 3, 4)
x .~ Normal()
```

The reasons for this are internal code simplification and the fact that broadcasting where both sides are multidimensional but of different dimensions is typically confusing to read.

If the right hand side and the left hand side have the same dimension, one can simply use `~`. Arrays of distributions can be replaced with `product_distribution`. So instead of

```julia
x .~ [Normal(), Gamma()]
x .~ Normal.(y)
x .~ MvNormal(fill(0.0, 2), I)
```

do

```julia
x ~ product_distribution([Normal(), Gamma()])
x ~ product_distribution(Normal.(y))
x ~ MvNormal(fill(0.0, 2), I)
```

This is often more performant as well. Note that using `~` rather than `.~` does change the internal storage format a bit: With `.~` `x[i]` are stored as separate variables, with `~` as a single multivariate variable `x`. In most cases this does not change anything for the user, but if it does cause issues, e.g. if you are dealing with `VarInfo` objects directly and need to keep the old behavior, you can always expand into a loop, such as

```julia
dists = Normal.(y)
for i in 1:length(dists)
    x[i] ~ dists[i]
end
```

Cases where the right hand side is of a different dimension than the left hand side, and neither is a scalar, must be replaced with a loop. For example,

```julia
x = Array{Float64,3}(undef, 2, 3, 4)
x .~ MvNormal(fill(0, 2), I)
```

should be replaced with something like

```julia
x = Array{Float64,3}(2, 3, 4)
for i in 1:3, j in 1:4
    x[:, i, j] ~ MvNormal(fill(0, 2), I)
end
```

This release also completely rewrites the internal implementation of `.~`, where from now on all `.~` statements are turned into loops over `~` statements at macro time. However, the only breaking aspect of this change is the above change to what's allowed on the right hand side.

## Remove indexing by samplers

This release removes the feature of `VarInfo` where it kept track of which variable was associated with which sampler. This means removing all user-facing methods where `VarInfo`s where being indexed with samplers. In particular,

  - `link` and `invlink`, and their `!!` versions, no longer accept a sampler as an argument to specify which variables to (inv)link. The `link(varinfo, model)` methods remain in place, and as a new addition one can give a `Tuple` of `VarName`s to (inv)link only select variables, as in `link(varinfo, varname_tuple, model)`.
  - `set_retained_vns_del_by_spl!` has been replaced by `set_retained_vns_del!` which applies to all variables.
  - `getindex`, `setindex!`, and `setindex!!` no longer accept samplers as arguments
  - `unflatten` no longer accepts a sampler as an argument
  - `eltype(::VarInfo)` no longer accepts a sampler as an argument
  - `keys(::VarInfo)` no longer accepts a sampler as an argument
  - `VarInfo(::VarInfo, ::Sampler, ::AbstractVector)` no longer accepts the sampler argument.
  - `push!!` and `push!` no longer accept samplers or `Selector`s as arguments
  - `getgid`, `setgid!`, `updategid!`, `getspace`, and `inspace` no longer exist

## Reverse prefixing order

  - For submodels constructed using `to_submodel`, the order in which nested prefixes are applied has been changed.
    Previously, the order was that outer prefixes were applied first, then inner ones.
    This version reverses that.
    To illustrate:
    
    ```julia
    using DynamicPPL, Distributions
    
    @model function subsubmodel()
        return x ~ Normal()
    end
    
    @model function submodel()
        x ~ to_submodel(prefix(subsubmodel(), :c), false)
        return x
    end
    
    @model function parentmodel()
        x1 ~ to_submodel(prefix(submodel(), :a), false)
        return x2 ~ to_submodel(prefix(submodel(), :b), false)
    end
    
    keys(VarInfo(parentmodel()))
    ```
    
    Previously, the final line would return the variable names `c.a.x` and `c.b.x`.
    With this version, it will return `a.c.x` and `b.c.x`, which is more intuitive.
    (Note that this change brings `to_submodel`'s behaviour in line with the now-deprecated `@submodel` macro.)
    
    This change also affects sampling in Turing.jl.

## `LogDensityFunction` argument order

  - The method `LogDensityFunction(varinfo, model, sampler)` has been removed.
    The only accepted order is `LogDensityFunction(model, varinfo, context; adtype)`.
    (For an explanation of `adtype`, see below.)
    The varinfo and context arguments are both still optional.

**Other changes**

## New exports

`LogDensityFunction` and `predict` are now exported from DynamicPPL.

## `LogDensityProblems` interface

LogDensityProblemsAD is now removed as a dependency.
Instead of constructing a `LogDensityProblemAD.ADgradient` object, we now directly use `DifferentiationInterface` to calculate the gradient of the log density with respect to model parameters.

Note that if you wish, you can still construct an `ADgradient` out of a `LogDensityFunction` object (there is nothing preventing this).

However, in this version, `LogDensityFunction` now takes an extra AD type argument.
If this argument is not provided, the behaviour is exactly the same as before, i.e. you can calculate `logdensity` but not its gradient.
However, if you do pass an AD type, that will allow you to calculate the gradient as well.
You may thus find that it is easier to instead do this:

```julia
@model f() = ...

ldf = LogDensityFunction(f(); adtype=AutoForwardDiff())
```

This will return an object which satisfies the `LogDensityProblems` interface to first-order, i.e. you can now directly call both

```
LogDensityProblems.logdensity(ldf, params)
LogDensityProblems.logdensity_and_gradient(ldf, params)
```

without having to construct a separate `ADgradient` object.

If you prefer, you can also construct a new `LogDensityFunction` with a new AD type afterwards.
The model, varinfo, and context will be taken from the original `LogDensityFunction`:

```julia
@model f() = ...

ldf = LogDensityFunction(f())  # by default, no adtype set
ldf_with_ad = LogDensityFunction(ldf, AutoForwardDiff())
```

# 0.34.2

  - Fixed bugs in ValuesAsInModelContext as well as DebugContext where underlying PrefixContexts were not being applied.
    From a user-facing perspective, this means that for models which use manually prefixed submodels, e.g.
    
    ```julia
    using DynamicPPL, Distributions
    
    @model inner() = x ~ Normal()
    
    @model function outer()
        x1 ~ to_submodel(prefix(inner(), :a), false)
        return x2 ~ to_submodel(prefix(inner(), :b), false)
    end
    ```
    
    will: (1) no longer error when sampling due to `check_model_and_trace`; and (2) contain both submodel's variables in the resulting chain (the behaviour before this patch was that the second `x` would override the first `x`).

  - More broadly, implemented a general `prefix(ctx::AbstractContext, ::VarName)` which traverses the context tree in `ctx` to apply all necessary prefixes. This was a necessary step in fixing the above issues, but it also means that `prefix` is now capable of handling context trees with e.g. multiple prefixes at different levels of nesting.

# 0.34.1

  - Fix an issue that prevented merging two VarInfos if they had different dimensions for a variable.

  - Upper bound the compat version of KernelAbstractions to work around an issue in determining the right VarInfo type to use.

# 0.34.0

**Breaking**

  - `rng` argument removed from `values_as_in_model`, and `varinfo` made non-optional. This means that the only signatures allowed are
    
    ```
    values_as_in_model(::Model, ::Bool, ::AbstractVarInfo)
    values_as_in_model(::Model, ::Bool, ::AbstractVarInfo, ::AbstractContext)
    ```
    
    If you aren't using this function (it's probably only used in Turing.jl) then this won't affect you.

# 0.33.1

Reworked internals of `condition` and `decondition`.
There are no changes to the public-facing API, but internally you can no longer use `condition` and `decondition` on an `AbstractContext`, you can only use it on a `DynamicPPL.Model`. If you want to modify a context, use `ConditionContext` and `decondition_context`.

# 0.33.0

**Breaking**

  - `values_as_in_model()` now requires an extra boolean parameter, specifying whether variables on the lhs of `:=` statements are to be included in the resulting `OrderedDict` of values.
    The type signature is now `values_as_in_model([rng,] model, include_colon_eq::Bool [, varinfo, context])`

**Other**

  - Moved the implementation of `predict` from Turing.jl to DynamicPPL.jl; the user-facing behaviour is otherwise the same
  - Improved error message when a user tries to initialise a model with parameters that don't correspond strictly to the underlying VarInfo used
