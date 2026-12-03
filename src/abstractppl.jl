# The contents of this file will move to AbstractPPL.

"""
    conditioned(model)

Return the observed values that `model` holds, argument observations included, as a
collection keyed by `VarName` that supports `keys`, `haskey` and `getindex`.

# Laws

Write `m ≃ m′` when both models have the same free variables, the same `conditioned` and
`fixed` contents by lookup, and the same log density. `o` and `p` bind disjoint variables
that `m` leaves unbound, and `names(o)` are their `VarName`s.

  - C1: `conditioned(condition(m, o))` contains `o`.
  - C2: `decondition(condition(m, o), names(o)...) ≃ m`.
  - C3: `condition(condition(m, o), p) ≃ condition(condition(m, p), o)`; at one address
    the later value wins.
  - C4: `condition` returns a new model and leaves `m` unchanged.
  - F1: `fixed(fix(m, p))` contains `p`.
  - F2: `unfix(fix(m, p), names(p)...) ≃ m`.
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
  - W1: `arguments(with_arguments(m, a))` agrees with `a` on the names in `a`, and is
    unchanged elsewhere.
  - W2: `with_arguments` keeps `conditioned` and `fixed` contents, apart from argument
    observations, which follow the new values.

[`DynamicPPL.TestUtils.test_model_laws`](@ref) checks these laws for a model.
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
element and lapses otherwise: `x[end]` keeps naming the element that was last when it was
deconditioned. The result is the model that the same `condition`, `fix`, `decondition` and
`unfix` calls give on the new arguments, so a call that would throw there throws here. A
splat is replaced as one argument, as [`arguments`](@ref) lists it. Throw `ArgumentError` for a name that is not an argument of `model`.
"""
function with_arguments end
