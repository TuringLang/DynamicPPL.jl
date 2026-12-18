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
entries of model arguments on the left of `~` that hold data and no `missing`. They exclude
bindings that a submodel holds itself.

# Rules

`condition`, `fix`, `decondition` and `unfix` bind and remove values under these rules.
Where a rule says that something throws, it throws `ArgumentError` unless it names another
exception.

 1. Roles. A variable is latent, observed or fixed. Constructing a model decides the roles
    of its arguments on the left of `~` from their values: their data, called argument data,
    is observed, and `missing` is latent. Other variables start latent. Afterwards only the
    four operations change roles: `condition` observes, `fix` fixes, and `decondition` and
    `unfix` make a variable latent. Binding a value that contains `missing` or `nothing`
    throws, as do fixing argument data and binding a covariate (an argument whose name never
    appears on the left of `~` in the model body).
 2. Entries. An entry of an argument `y` is `y` itself or one index or field applied to it,
    such as `y[1]`, `y[1, 2]`, `y[2:3]`, `y[:, 1]` or `y.a`. The four operations address an
    argument only by its entries. An address below an entry, such as `y[1][2]` or `y.a.b`,
    throws, although tilde-statements may use it; so does an index or field that a passed
    argument lacks. A range over a `Tuple` argument binds each element separately, so each
    can be removed alone. Local variables take any address. In an argument on the left of
    `~`, `missing` may be the whole argument, an entry, or the only content of an entry,
    which is then wholly latent, as in `[1.0, missing]` or `[fill(missing, 2), [3.0]]`. Only
    an `Array`, a `Tuple`, a `NamedTuple`, or a struct that is neither an `AbstractArray`
    nor an `AbstractDict`, may hold `missing` entries; any other `missing`, as in
    `[[1.0, missing]]` or `view([1.0, missing], :)`, throws when the model is constructed.
 3. Size. Integers, ranges, integer vectors, Boolean masks and fields select positions
    without a size. `begin`, `end`, `:` and `CartesianIndex` need one, from the argument
    they index or from an `@of` template passed after the bindings or names; an existing
    binding does not supply it, and without one they throw. A parent does not see its
    children's arguments, so through a parent these forms need a template. A template gives
    a size only, never storage. A value bound at a range, integer vector, mask or `:` of an
    argument must be an array of the shape it selects.
 4. One binding per address. Repeating an address in one call throws, and a later call's
    binding replaces an earlier one at the same address. A binding that overlaps another at
    a different address, in one call or across calls, throws, as does one at or overlapping
    an address bound in the other role. Argument data counts as an observed binding, with
    two exceptions: `condition` at any entry of a model's own argument replaces the data
    there with a bound value, and argument data can be removed at any entry. Other bound
    values can be removed only whole: a removal that reaches part of one throws. Removing an
    address that the other rules accept but that holds nothing changes nothing.
 5. Body. Before the body runs, bindings of an argument are written into a copy of it, and a
    whole binding replaces it. The caller's argument is not changed, and a whole bound
    value, like a passed argument, reaches the body uncopied and unconverted. A value bound
    at an entry without data, passed as `missing` or deconditioned, is stored as a draw
    there would be, widening the copy's element type if needed. A value bound at an index of
    an array argument is converted to the array's element type at the positions that hold
    data, so binding `0.5` into `Int` data throws `InexactError`; at a `Tuple` element or a
    field, a bound value replaces data unconverted. An argument passed as `missing` and not
    bound whole stays `missing` until the body assigns it; bindings of its entries take
    their storage from the value the body assigns, and a tilde-statement that finds no
    storage throws. The body may transform an argument, but one passed with data or with
    `missing` entries must keep its passed shape if it has an entry to draw or to fix. A
    tilde-statement whose variable has positions in more than one role throws when it runs.
 6. Submodels. A parent addresses a child's variables through the child's prefix, as in
    `s.x`, or by the child's own names when it is included without one, as by
    `to_submodel(c, false)`. The parent's bindings and removals act as if applied to the
    child; a parent binding at or overlapping an address that the child binds, including
    through its argument data, throws when the child is reached. On a model returned by
    `prefix(m, @varname(p))`, bindings and removals use absolute names such as `p.x`; a
    relative name throws.

A `VarNamedTuple` of values for a model's own arguments is taken as it is: its values are
neither converted nor checked against the shapes of rule 3, and a range in it binds each
element separately. One that binds part of an argument array must have the array's size.

# Laws

Write `m ≃ m′` when both models have the same free variables, the same `conditioned` and
`fixed` contents by lookup, and the same log density. `o` and `p` bind disjoint variables
that `m` leaves unbound, and `names(o)` are their `VarName`s. Where a law requires a throw,
it is an `ArgumentError` unless the law says otherwise.

  - C1: `conditioned(condition(m, o))` contains `o`.
  - C2: `decondition(condition(m, o), names(o)...) ≃ m`.
  - C3: `condition(condition(m, o), p) ≃ condition(condition(m, p), o)`.
  - C4: each of the four operations returns a model and leaves `m` unchanged.
  - F1: `fixed(fix(m, p))` contains `p`.
  - F2: `unfix(fix(m, p), names(p)...) ≃ m`.
  - R1: `decondition(m, vn)` either throws or removes exactly the conditioned values at or
    below `vn`, leaving every other binding unchanged; likewise `unfix` for fixed values.
  - D1: a fixed variable contributes no density; an observed one contributes its log
    likelihood at the bound value.
  - X1, X2: `fix` of an observed address and `condition` of a fixed one throw; remove the
    old role first.
  - X3: `fix(condition(m, o), p) ≃ condition(fix(m, p), o)`.
  - A1: `conditioned(m)` includes argument observations.
  - A2: `fix` of an argument observation throws.
  - A3: `condition` of an argument observation replaces its value.
  - A4: for an argument observation `vn` and `v = conditioned(m)[vn]`, `decondition(m, vn)`
    makes exactly the variables at or below `vn` latent, and
    `condition(decondition(m, vn), vn => v) ≃ m`.
  - A5: let `m` be constructed with arguments `args`, and `m′` with `v` placed at an entry
    `vn` of `args`. Unless `condition(m, vn => v)` throws, it is `≃ m′`.
  - A6: let `m` be constructed with `missing` at an entry `vn` of an argument on the left of
    `~`, and `m′` with a value there of the shape that `m` draws. If the body does not read
    `vn` before its tilde-statement, `m ≃ decondition(m′, vn)`.
  - U1: binding a name that the model cannot contain throws where its arguments show it, as
    for a covariate, a field that an argument lacks or an index beyond it.
  - E1: `==`, `isequal` and `hash` agree, and `m == m′` implies `m ≃ m′`.
  - S1: let a parent contain `s ~ to_submodel(c)` or `s ~ to_submodel(c, false)`, write
    `s.vn` for `AbstractPPL.prefix(vn, @varname(s))` in the first case and for `vn` in the
    second, and let the parent bind nothing at or overlapping `s.vn`. Let `vn` use no
    `begin`, `end`, `:` or `CartesianIndex`, which a parent cannot size without a template.
    Then `decondition(parent, s.vn)` is `≃` the parent with `c` replaced by
    `decondition(c, vn)`, and, where `decondition(c, vn)` throws, throws the same exception
    on reaching `s`; likewise `unfix`.
  - S2: for such a parent and `vn`, `condition(parent, s.vn => v)` has the same free
    variables and log density as the parent with `c` replaced by `condition(c, vn => v)`. It
    throws on reaching `s` where `condition(c, vn => v)` throws, with the same exception,
    and also where `c` binds, or holds argument data, at or overlapping `vn`; likewise
    `fix`.

Provisional: this interface may change when it moves to AbstractPPL. DynamicPPL's `Model`
does not yet follow these rules in full. For example, it accepts `missing` at any depth of
an argument, bindings at any address inside one, and bound values containing `missing`; it
takes no template, and `begin` or `end` throws `MethodError` in a binding and is ignored in
a removal; it merges overlapping bindings made in one call, and overlapping indexed bindings
made across calls, such as `x[1]` after `x[1:2]`; and it keeps, but does not apply, bindings
of a covariate or of relative names on a prefixed model, and `condition` bindings of
argument data. Nor does it yet satisfy X1, X2, A1–A6 or U1; D1 for a conditioned argument
entry; R1 for an address inside a bound value; S1 for a submodel's own bindings, which the
parent's `decondition` and `unfix` leave in place; or S2 for argument entries and for a
submodel's own bindings, which the parent's `condition` and `fix` replace.
"""
function conditioned end

"""
    fixed(model)

Return the fixed values that `model` holds, in the same form as [`conditioned`](@ref).
"""
function fixed end
