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
