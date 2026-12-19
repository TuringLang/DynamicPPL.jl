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

`condition`, `fix`, `decondition` and `unfix` follow these rules. Where a rule says that
something throws, it throws `ArgumentError` unless it names another exception.

 1. Roles. A variable is latent, observed or fixed. Constructing a model observes each entry
    (rule 2) of an argument on the left of `~` that holds data, called argument data, and
    leaves `missing` entries and other variables latent. Construction copies an argument
    that can hold `missing`, so later changes to the caller's array leave its roles
    unchanged. Afterwards only the four operations change roles: `condition` observes, `fix`
    fixes, and `decondition` and `unfix` make a variable latent. Binding a value that
    contains `missing` or `nothing` throws, as do fixing at or overlapping observed argument
    data and binding a covariate, an argument whose name never appears on the left of `~` in
    the model body. A tilde-statement whose variable has positions in more than one role
    throws when it runs.
 2. Addresses. The four operations address an argument `y` only by its entries: `y` itself
    or one index or field of it, such as `y[2:3]`, `y[:, 1]` or `y.a`. A deeper address,
    such as `y[1][2]`, throws, although tilde-statements may use it; so does an index or
    field that the passed value lacks. An index into a `Dict`, or into any passed value that
    is not `missing`, an array or a `Tuple`, throws. Local variables take any address. In an
    argument on the left of `~`, `missing` may be the whole argument, an entry, or the only
    content of an entry, as in `[fill(missing, 2), [3.0]]`; only an `Array`, `Tuple`,
    `NamedTuple` or struct that is neither an `AbstractArray` nor an `AbstractDict` may hold
    `missing` entries, and any other `missing`, as in `[[1.0, missing]]` or
    `view([1.0, missing], :)`, throws when the model is constructed. Integers, ranges,
    integer vectors, Boolean masks and fields need no size; `begin`, `end`, `:` and
    `CartesianIndex` take their size from the argument they index or from an `@of` template
    passed last, never from an existing binding, and throw without one. A template gives a
    size only, never storage; one whose size differs from the argument's throws when part of
    the argument is bound or removed. A value bound at a range, integer vector, mask or `:`
    of an argument must be an array that `setindex!` accepts there; another array throws
    `DimensionMismatch`.
 3. Bindings. Repeated or overlapping addresses in one call throw, in a removal too. A later
    call's binding replaces an earlier one in the same role at the same address, as if the
    earlier had not been made, where two addresses are the same if they select the same
    positions, both as one element or both as an array, however written; any other overlap
    between bindings throws. A removal that reaches part of a bound value throws. A range
    over a `Tuple` argument binds each element separately, so each can be removed alone.
    Removing an accepted address that holds nothing changes nothing. A pair binds its value
    whole at its address, as does a `Dict{VarName}` at each key; a `NamedTuple`,
    `VarNamedTuple` or keyword input names leaves, as `(x = (a = (b = 1.0,),),)` binds
    `x.a.b`, except that a key naming one of the model's own arguments binds that argument
    whole. A `VarNamedTuple` of values for the model's own arguments is taken as it is: its
    values are neither converted nor checked against the range shapes of rule 2; a range in
    it binds each element separately, and a `VarNamedTuple` that binds part of an argument
    array must have the array's size.
 4. Arguments. Where the body keeps an argument's shape, bindings and removals of it that
    these rules accept act as if the model had been constructed with every bound value
    written at once into a copy of the passed argument and with `missing` passed at every
    removed entry; `condition` observes the written values and `fix` fixes them. A fixed
    entry takes its bound value again at its tilde-statement, whatever the body did to it
    before. A bound value is stored as a draw at that position would be; at an index of
    array data it must also convert exactly to the element type, so binding `0.5` into `Int`
    data or `0.1` into `Float32` data throws `InexactError`, and a value that does not
    convert at all throws `MethodError`. A whole bound value reaches the body uncopied and
    unconverted. A body that reads a removed entry before its tilde-statement still sees the
    passed data, not `missing`. An argument passed as `missing` and not bound whole stays
    `missing` until the body assigns it; bindings of its entries take their storage from
    what the body assigns, and a tilde-statement that finds none throws. The body may change
    the shape of an argument that holds only data or only `missing` and has nothing bound or
    removed, or of one passed as `missing` and not bound whole. Otherwise a tilde-statement
    on the reshaped argument throws.
 5. Submodels. A parent addresses a child's variables through the child's prefix, as in
    `s.x`, or by the child's own names when it is included without one, as by
    `to_submodel(c, false)`. On a model returned by `prefix(m, @varname(p))`, bindings and
    removals use absolute names such as `p.x`; a relative name throws. A parent's bindings
    and removals act as if applied to the child, as S1 and S2 state, with four exceptions.
    `begin`, `end`, `:` and `CartesianIndex` need a template. A range bound over a child's
    `Tuple` argument is one binding, as over an array. A `NamedTuple` or `VarNamedTuple`
    input binds a child's record argument by field, not whole. A binding at or overlapping
    an address that the child binds, or observes through its argument data, throws when the
    child is reached.

# Laws

Write `m ≃ m′` when both models have the same free variables, the same `conditioned` and
`fixed` contents by lookup, and the same log density. `o` and `p` bind disjoint variables
that are latent in `m`, and `names(o)` are their `VarName`s. Where a law requires a throw,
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
    likelihood at the value its tilde-statement observes, which is the bound value unless
    the body transforms an argument before it.
  - X1, X2: `fix` of an observed address and `condition` of a fixed one throw; remove the
    old role first.
  - X3: `fix(condition(m, o), p) ≃ condition(fix(m, p), o)`.
  - A1: `conditioned(m)` includes argument observations.
  - A2: `fix` of an argument observation throws.
  - A3: `condition` of an argument observation replaces its value.
  - A4: for an argument observation `vn` and `v = conditioned(m)[vn]`, where the body keeps
    the argument's shape, `decondition(m, vn)` makes exactly the variables at or below `vn`
    latent, and `condition(decondition(m, vn), vn => v) ≃ m`.
  - A5: let `m` be constructed with arguments `args`, and `m′` with `v` placed at an entry
    `vn` of `args`. Where the body keeps the argument's shape, `condition(m, vn => v)` is
    `≃ m′` unless it throws.
  - A6: let `m` be constructed with `missing` at an entry `vn` of an argument on the left of
    `~`, and `m′` with a value there of the shape that `m` draws. If the body keeps the
    argument's shape and does not read `vn` before its tilde-statement,
    `m ≃ decondition(m′, vn)`.
  - U1: binding a name that the model cannot contain throws where its arguments show it, as
    for a covariate, a field that an argument lacks or an index beyond it.
  - E1: `==`, `isequal` and `hash` agree, and `m == m′` implies `m ≃ m′`.
  - S1: let a parent contain `s ~ to_submodel(c)` or `s ~ to_submodel(c, false)`, write
    `s.vn` for `AbstractPPL.prefix(vn, @varname(s))` in the first case and for `vn` in the
    second, and let the parent bind nothing at or overlapping `s.vn`. Let `vn` use no
    `begin`, `end`, `:` or `CartesianIndex`. Then `decondition(parent, s.vn)` is `≃` the
    parent with `c` replaced by `decondition(c, vn)`, and, where `decondition(c, vn)`
    throws, throws the same exception on reaching `s`; likewise `unfix`.
  - S2: for such a parent and `vn`, `condition(parent, s.vn => v)` has the same free
    variables and log density as the parent with `c` replaced by `condition(c, vn => v)`. It
    throws on reaching `s` where `c` binds, or observes argument data, at or overlapping
    `vn`, and otherwise where `condition(c, vn => v)` throws, with the same exception;
    likewise `fix`.

Provisional: this interface may change when it moves to AbstractPPL. DynamicPPL's `Model`
does not yet follow these rules in full. For example, it holds the caller's argument rather
than a copy and decides roles at each tilde-statement from the value there, so changes to
the caller's array or assignments in the body change roles. It also writes a value fixed at
an entry of an argument array into the caller's array when the model is evaluated, if the
array can store the value and cannot hold `missing`. It accepts `missing` at any depth of an
argument, bindings at any address inside one, and bound values containing `missing` or
`nothing`. A `NamedTuple` input binds each top-level key whole. It takes no template and no
size from an argument: in a binding, `begin`, `end` or `:` throws even where the argument
has a size, and in a removal, `begin` or `end` is ignored. It merges repeated and
overlapping bindings made in one call, and overlapping indexed bindings made across calls,
such as `x[1]` after `x[1:2]`, and removes part of a value bound at a range. It keeps, but
does not apply, bindings of a covariate or of relative names on a prefixed model, and
`condition` bindings of argument entries, observing the passed value there, even `missing`.
A tilde-statement whose variable is partly bound or partly `missing` observes or fixes it
whole: with only `v[1] => 0.5` fixed, `v ~ MvNormal(zeros(2), I)` sets `v` to `[0.5]`. Nor
does it yet satisfy X1, X2, A1–A6 or U1; D1 for a conditioned argument entry; C2, F2 and R1
for an address inside a bound value; S1 for a submodel's own bindings, which the parent's
`decondition` and `unfix` leave in place; or S2 for argument entries and for a submodel's
own bindings, which the parent's `condition` and `fix` replace.
"""
function conditioned end

"""
    fixed(model)

Return the fixed values that `model` holds, in the same form as [`conditioned`](@ref).
"""
function fixed end
