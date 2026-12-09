# The contents of this file will move to AbstractPPL.

#
# The `prepare` protocol
#
# Provisional: this protocol may change when it moves to AbstractPPL.
#
# `AbstractPPL.prepare(f, x)` returns a value `p` that evaluates `f` repeatedly at inputs
# shaped like `x`, either a vector or a `NamedTuple`. The protocol is a set of methods, not
# a type; any value that implements them qualifies:
#
#   - `p(y)` evaluates `f` at `y`, an input of the prepared kind.
#   - `value_and_gradient!!(p, y)` also returns the gradient when `p` was prepared with an
#     AD backend; higher orders are optional.
#   - For vector input, `LogDensityProblems.dimension(p)` and
#     `LogDensityProblems.capabilities(p)` give the input length and derivative order.
#
# Preparing does one-time work so that repeated calls are cheap and safe: it fixes the
# input layout so that each call can be checked, sets up AD once, and may hold workspace
# that calls reuse. Prepared values are called directly, not through `evaluate!!`;
# AbstractPPL will remove its `evaluate!!` methods for them, and `evaluate!!` remains for
# models.
#
# Laws:
#
#   - P1: `prepare(f, x)(y) == f(y)` for every valid `y`; preparing changes speed, never
#     the value.
#   - P2: `first(value_and_gradient!!(prepare(adtype, f, x), y)) ≈ prepare(f, x)(y)`; the
#     AD backend runs its own evaluation, so rounding may differ.
#   - P3: an input of the wrong length or shape throws `DimensionMismatch`.
#   - P4: a call doesn't change later results. `!!` outputs may alias internal storage, so
#     callers copy what they keep.
#
# For a DynamicPPL `Model`, the AD form is `prepare(model, x; adtype)`, and the result is a
# `LogDensityFunction`. The positional `prepare(adtype, model, x)` waits until AbstractPPL
# stops dispatching AD backends on the first argument, which makes it ambiguous today.
#
# A package's `prepare` may build on AbstractPPL's generic `prepare` for an inner function:
# `LogDensityFunction` prepares `logdensity_internal` with `adtype` and passes gradient
# calls to it, so the model-specific and AD-specific work stay in separate layers.

"""
    conditioned(model)

Return the observed values that `model` holds, as a collection keyed by `VarName` that
supports `keys`, `haskey` and `getindex`. Under A1 these include argument observations:
model arguments on the left of `~` whose values are not `missing`.

# Laws

Write `m ≃ m′` when both models have the same free variables, the same `conditioned` and
`fixed` contents by lookup, and the same log density. `o` and `p` bind disjoint variables
that `m` leaves unbound, and `names(o)` are their `VarName`s.

  - C1: `conditioned(condition(m, o))` contains `o`.
  - C2: `decondition(condition(m, o), names(o)...) ≃ m`.
  - C3: `condition(condition(m, o), p) ≃ condition(condition(m, p), o)`. Where bindings
    overlap, the later one wins at the addresses it covers and the earlier one keeps the
    rest.
  - C4: `condition` returns a new model and leaves `m` unchanged.
  - F1: `fixed(fix(m, p))` contains `p`.
  - F2: `unfix(fix(m, p), names(p)...) ≃ m`.
  - R1: `decondition(m, vn)` either throws `ArgumentError` or leaves nothing at or below
    `vn` conditioned and the bindings outside `vn` unchanged; likewise `unfix`.
  - D1: a fixed variable contributes no density; an observed one contributes its log
    likelihood at the bound value.
  - X1, X2: `fix` of an observed address and `condition` of a fixed one throw
    `ArgumentError`; remove the old role first.
  - X3: `fix(condition(m, o), p) ≃ condition(fix(m, p), o)`.
  - A1: `conditioned(m)` includes argument observations.
  - A2: `fix` of an argument observation throws `ArgumentError`.
  - A3: `condition` of an argument observation replaces its value.
  - A4: `decondition` of an argument observation makes it latent.
  - A5: `missing` may appear in an argument only at its top level: as an entry, as in
    `y = [1.0, missing]`; as a field, as in `y = (a = missing, b = 2.0)`; or as a top-level
    entry or field that holds only `missing` and is drawn whole, as in
    `y = [fill(missing, 2), [3.0]]`. Deeper down, `missing` may not sit beside data, as in
    `y = [[1.0, missing]]`, `y = (a = [1.0, missing],)` or `y = [(a = missing, b = 2.0)]`.
    Such a model is unsupported: implementations may throw `ArgumentError` but need not
    detect every case, so avoiding it is the caller's responsibility. A5 restricts only
    where `missing` sits: an argument may otherwise be of any type, and tilde-statements
    may observe it at any address the left of `~` supports, such as `y[1][2]` or `y.a[1]`.
  - A6: `condition`, `fix`, `decondition` and `unfix` address an argument only whole (`y`),
    by a top-level entry (`y[1]`, `y[1, 2]`, `y[2:3]`) or by a field (`y.a`). An address
    below a top-level entry or field, such as `y[1][2]`, `y[1].a`, `y.a[1]` or `y.a.b`,
    throws `ArgumentError`; bind or remove the enclosing `y[1]` or `y.a` whole instead.
    A6 restricts only the addresses these four operations accept, not those that
    tilde-statements observe. With A5, every container inside an argument is wholly
    observed or wholly drawn.
  - U1: binding a name that the model cannot contain throws `ArgumentError` where the model
    can know it.
  - E1: `==`, `isequal` and `hash` agree, and `m == m′` implies `m ≃ m′`.
  - W1: `arguments(with_arguments(m, a))` agrees with `a` on the names in `a`, and is
    unchanged elsewhere.
  - W2: `with_arguments` keeps `conditioned` and `fixed` contents, apart from argument
    observations, which follow the new values.

[`DynamicPPL.TestUtils.test_model_laws`](@ref) checks these laws for a model.

Provisional: this interface may change when it moves to AbstractPPL.
"""
function conditioned end

"""
    fixed(model)

Return the fixed values that `model` holds, in the same form as [`conditioned`](@ref).
"""
function fixed end

"""
    arguments(model)

Return the argument values that `model` was instantiated with, as a `NamedTuple`. A splat
is one argument under its own name: a `Tuple` for `xs...`, a `NamedTuple` for `kw...`.
"""
function arguments end

"""
    with_arguments(model, new::NamedTuple)

Return `model` with the arguments named in `new` replaced. Conditioned and fixed values are
kept; argument observations follow the new values, and `missing` releases one. A
`decondition` of an argument element carries over by position if the new value holds that
element: `x[end]` keeps naming the element that was last when it was deconditioned. It
lapses where the new value lacks the element or holds `missing` there, so a later
replacement observes that element again. The result is the model that the same `condition`,
`fix`, `decondition` and `unfix` calls give on the new arguments, so a call that would throw
there throws here. A splat is replaced as one argument, as [`arguments`](@ref) lists it.
Throw `ArgumentError` for a name that is not an argument of `model`.
"""
function with_arguments end
