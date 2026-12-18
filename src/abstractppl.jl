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

# Rules

`condition`, `fix`, `decondition` and `unfix` bind and remove values under these rules;
where a rule says that something throws, it throws `ArgumentError`.

 1. Roles. A variable is latent, observed or fixed. Constructing a model decides the roles
    of its arguments from their values: data is observed and `missing` is latent; other
    variables start latent. Afterwards only the four operations change roles. Binding a
    value that contains `missing` or `nothing` throws; `decondition` and `unfix` make a
    variable latent. Binding a covariate, an argument whose name never appears on the left
    of `~` in the model body, throws, and so does fixing argument data.
 2. Entries. An entry of an argument `y` is `y` itself or one index or field applied to
    it, such as `y[1]`, `y[1, 2]`, `y[2:3]`, `y[:, 1]` or `y.a`; a `Tuple` is indexed one
    element at a time, so `y[1:2]` of a `Tuple` throws. The four operations address an
    argument only by its entries: an address such as `y[1][2]` or `y.a.b` throws, although
    tilde-statements may use it. Local variables take any address. In an argument on the
    left of `~`, `missing` may be the whole argument, an entry, or the only content of an
    entry, which is then wholly latent, as in `[1.0, missing]` or
    `[fill(missing, 2), [3.0]]`; only an `Array`, a `Tuple`, a `NamedTuple`, or a struct
    that is not an `AbstractArray`, may hold `missing` entries. Any other `missing`, as in
    `[[1.0, missing]]` or `view([1.0, missing], :)`, throws when the model is constructed.
 3. Size. Integers, ranges, integer vectors, Boolean masks and fields select positions
    without a size. `begin`, `end`, `:` and `CartesianIndex` need one, from the model's
    argument of that name or from a template, the storage passed with the bindings by
    `@of`; an existing binding does not supply it, and without one they throw. A parent
    does not see its children's arguments, so through a parent these forms need a
    template. A value bound at a range, integer vector, mask or `:` of an argument is an
    array of the shape it selects. Bindings of an argument's entries take their storage
    from the argument or, for an argument passed as `missing`, from the value the body
    assigns; a tilde-statement that finds neither throws.
 4. One binding per address. Repeating an address in one call throws, and a later call's
    binding replaces an earlier one at the same address. A binding inside or around another,
    in one call or across calls, or at an address bound in the other role, throws. On a
    model's own arguments, a binding at any entry replaces the data there. A bound value can
    be removed only whole: removing an address inside it throws. Argument data can be
    removed at any entry, and removing an address that the other rules accept but that holds
    nothing changes nothing.
 5. Body. Before the body runs, bindings of an argument are written into a copy of it, and
    a whole binding replaces it; the caller's value is not changed. The body may transform
    an argument, but one with an entry to draw or to fix must keep its passed shape. An
    argument passed as `missing` and not bound whole is the exception: it stays `missing`
    until the body assigns it, and its tilde-statements, like those of local variables,
    read their bindings when they run. A tilde-statement whose variable is partly latent
    and partly observed or fixed throws when it runs.
 6. Submodels. A parent addresses a child's variables through the child's prefix, as in
    `s.x`, or by the child's own names when it is included without one, as by
    `to_submodel(c, false)`. The parent's bindings and removals act as if applied to the
    child, and its removals reach the child's own bindings; a parent binding at an address
    the child binds, including through its argument data, throws when the child is
    reached. On a model returned by `prefix(m, @varname(p))`, bindings and removals use
    absolute names such as `p.x`; a relative name throws.

# Laws

Write `m ≃ m′` when both models have the same free variables, the same `conditioned` and
`fixed` contents by lookup, and the same log density. `o` and `p` bind disjoint variables
that `m` leaves unbound, and `names(o)` are their `VarName`s.

  - C1: `conditioned(condition(m, o))` contains `o`.
  - C2: `decondition(condition(m, o), names(o)...) ≃ m`.
  - C3: `condition(condition(m, o), p) ≃ condition(condition(m, p), o)`.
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
  - U1: binding a name that the model cannot contain throws `ArgumentError` where the model
    can know it.
  - E1: `==`, `isequal` and `hash` agree, and `m == m′` implies `m ≃ m′`.
  - S1: let a parent contain `s ~ to_submodel(c)` and bind nothing at or overlapping
    `vn′ = AbstractPPL.prefix(vn, @varname(s))`. Replacing `c` by `decondition(c, vn)` gives
    a model `≃` to `decondition(parent, vn′)`, which throws `ArgumentError` on reaching `s`
    where `decondition(c, vn)` throws; likewise `unfix`. A parent binding cannot replace one
    of the child's.

Provisional: this interface may change when it moves to AbstractPPL. DynamicPPL's `Model`
does not yet follow these rules in full. For example, it accepts `missing` at any depth of
an argument, bindings at any address inside one, and bound values containing `missing`; it
merges overlapping bindings made in one call, and overlapping indexed bindings made across
calls, such as `x[1]` after `x[1:2]`; and it keeps, but does not apply, bindings of a
covariate and relative names on a prefixed model. Nor does it yet satisfy D1 for a
conditioned variable passed as `missing`, R1 for an address inside a bound value, X1, X2,
A1–A4, U1 or S1 for a submodel's own `condition` and `fix` bindings, which the parent's
`decondition` and `unfix` leave in place and its `condition` and `fix` can replace.
"""
function conditioned end

"""
    fixed(model)

Return the fixed values that `model` holds, in the same form as [`conditioned`](@ref).
"""
function fixed end
