module DynamicPPLInputProvenanceExt

using DynamicPPL: DynamicPPL
using ForwardDiff: ForwardDiff
using SparseArrays: SparseArrays

#
# Model-input provenance tracking
#

# Consider this model:
#
#     @model function demo(y)
#         z = exp(y)
#         z ~ Normal()
#     end
#
# The tilde statement classifies `z` as latent and overwrites `exp(y)`. A user may instead
# have intended to observe the transformed input, so `check_model` should warn that the
# existing value depends on a model input.
#
# To detect this, the check treats all continuous model inputs as a vector `x` and runs the
# model once more with dual numbers carrying a single tangent. Under ordinary dual rules,
# a scalar or structured intermediate `z = f(x)` carries directional derivative data
# `dz = J_f(x) * v` with the same structure. Immediately before a latent tilde statement
# overwrites an existing `z`, a NaN tangent in any numeric leaf indicates that `z` was
# computed from a model input and may have been intended as an observation. One direction
# suffices because the check needs only this yes-or-no signal, not a full Jacobian or the
# identity of each contributing input.
#
# A finite shared direction can miss dependencies when contributions cancel or a derivative
# is zero. This implementation instead uses NaN tangents as absorbing provenance markers:
# arithmetic cannot cancel them, and multiplication by a zero derivative retains the marker.
# This keeps the existing dual-number rules and needs only one model evaluation.
#
# Integers cannot carry a NaN tangent, and a dual number cannot be an index, a range bound or
# an array size. Integer inputs are therefore tracked as `TrackedInteger`s, which are still
# `Integer`s and become NaN-tangent dual numbers when mixed with floats. `Bool` inputs are not
# tracked, because conditions and masks require an actual `Bool`.
#
# Floats, integer arrays and integer scalars are traced in separate evaluations. A model that
# rejects one kind, as `Categorical(K)` does for a tracked `K`, is still checked for the others.
#
# A dedicated provenance number could instead carry `(value, depends)`. Model inputs would
# start as `(x, true)` and constants as `(c, false)`. Each numeric operation `g` would lift as
#
#     g((x1, d1), ..., (xn, dn)) = (g(x1, ..., xn), d1 || ... || dn)
#
# This still needs only one model pass and constant metadata per scalar, rather than one
# independent direction per input. The rules record data provenance rather than derivatives:
# they preserve a dependency when contributions cancel, or when `g` is locally flat or
# non-differentiable, provided `g` has a rule. The new number would therefore need its own
# numeric and package integrations.
#
# Only the executed path is checked: `if y > 0; x = exp(y); x ~ Normal(); end`
# misses the overwrite with `y=-1`. In `x = y > 0 ? 1.0 : 2.0; x ~ Normal()`,
# the selected constant carries no marker. Input-derived indexing, conversions, and foreign
# calls can also lose provenance; exact tracking requires control- and data-flow analysis.
#
# Libtask.jl's lowered-IR transformation and control-flow analysis provide a relevant
# precedent.

struct InputProvenanceTag end

struct InputProvenanceAccumulator <: DynamicPPL.AbstractAccumulator
    vns::Set{DynamicPPL.VarName}
    # Variables reported by an earlier evaluation. Never mutated, so copies can share it.
    reported::Set{DynamicPPL.VarName}
end
function InputProvenanceAccumulator(reported=Set{DynamicPPL.VarName}())
    return InputProvenanceAccumulator(Set{DynamicPPL.VarName}(), reported)
end

function DynamicPPL.accumulator_name(::Type{InputProvenanceAccumulator})
    return DynamicPPL.INPUT_PROVENANCE_ACCNAME
end
function Base.copy(acc::InputProvenanceAccumulator)
    return InputProvenanceAccumulator(copy(acc.vns), acc.reported)
end
function DynamicPPL.reset(acc::InputProvenanceAccumulator)
    return InputProvenanceAccumulator(acc.reported)
end
function DynamicPPL.split(acc::InputProvenanceAccumulator)
    return InputProvenanceAccumulator(acc.reported)
end
function DynamicPPL.combine(
    acc1::InputProvenanceAccumulator, acc2::InputProvenanceAccumulator
)
    return InputProvenanceAccumulator(union(acc1.vns, acc2.vns), acc1.reported)
end
function DynamicPPL.accumulate_assume!!(
    acc::InputProvenanceAccumulator, val, tval, logjac, vn, dist, template
)
    return acc
end
function DynamicPPL.accumulate_observe!!(
    acc::InputProvenanceAccumulator, dist, val, vn, template
)
    return acc
end

# `Vector{typeof(x)}(undef, n)` leaves the marker uninitialised, so it is a fixed bit pattern
# rather than a `Bool`, which arbitrary memory would often match.
const INPUT_MARKER = 0x9e3779b97f4a7c15

struct TrackedInteger{T<:Integer} <: Integer
    value::T
    marker::UInt64
    function TrackedInteger{T}(x::Integer, derived::Bool) where {T<:Integer}
        return new{T}(x, derived ? INPUT_MARKER : zero(UInt64))
    end
end
function TrackedInteger{T}(x::TrackedInteger) where {T<:Integer}
    return TrackedInteger{T}(x.value, _isderived(x))
end
# Resolves the ambiguity with `(::Type{T})(x::T) where {T<:Number}`.
TrackedInteger{T}(x::TrackedInteger{T}) where {T<:Integer} = x
for S in (:Integer, :Rational, :AbstractFloat, :BigFloat)
    @eval TrackedInteger{T}(x::$S) where {T<:Integer} = TrackedInteger{T}(T(x), false)
end

_isderived(x::TrackedInteger) = x.marker === INPUT_MARKER

const INTEGER_TYPES = (nameof.(Base.BitInteger_types)..., :BigInt)
const FLOAT_TYPES = (:Float16, :Float32, :Float64, :BigFloat)

const TrackedFloat{V} = ForwardDiff.Dual{InputProvenanceTag,V,1}

function Base.float(x::TrackedInteger)
    v = float(x.value)
    return ForwardDiff.Dual{InputProvenanceTag}(v, _isderived(x) ? oftype(v, NaN) : zero(v))
end
function Base.convert(::Type{TrackedFloat{V}}, x::TrackedInteger) where {V}
    return convert(TrackedFloat{V}, float(x))
end

for T in (:Signed, :Unsigned, INTEGER_TYPES..., FLOAT_TYPES...)
    @eval Base.$T(x::TrackedInteger) = $T(x.value)
end

function Base.promote_rule(
    ::Type{TrackedInteger{T}}, ::Type{TrackedInteger{S}}
) where {T<:Integer,S<:Integer}
    return TrackedInteger{promote_type(T, S)}
end
for S in (:Bool, INTEGER_TYPES...)
    @eval function Base.promote_rule(
        ::Type{TrackedInteger{T}}, ::Type{$S}
    ) where {T<:Integer}
        return TrackedInteger{promote_type(T, $S)}
    end
end
for F in FLOAT_TYPES
    @eval function Base.promote_rule(
        ::Type{TrackedInteger{T}}, ::Type{$F}
    ) where {T<:Integer}
        return TrackedFloat{promote_type(T, $F)}
    end
end
function Base.promote_rule(
    ::Type{TrackedInteger{T}}, ::Type{TrackedFloat{V}}
) where {T<:Integer,V}
    return TrackedFloat{promote_type(T, V)}
end
function Base.promote_rule(
    ::Type{TrackedFloat{V}}, ::Type{TrackedInteger{T}}
) where {V,T<:Integer}
    return TrackedFloat{promote_type(T, V)}
end

Base.widen(::Type{TrackedInteger{T}}) where {T<:Integer} = TrackedInteger{widen(T)}

for op in (:+, :-, :*, :rem, :mod, :&, :|, :xor, :gcd)
    @eval function Base.$op(x::TrackedInteger{T}, y::TrackedInteger{T}) where {T<:Integer}
        value = $op(x.value, y.value)
        return TrackedInteger{typeof(value)}(value, _isderived(x) || _isderived(y))
    end
end
for R in (:ToZero, :Down, :Up)
    @eval function Base.div(
        x::TrackedInteger{T}, y::TrackedInteger{T}, r::RoundingMode{$(QuoteNode(R))}
    ) where {T<:Integer}
        return TrackedInteger{T}(div(x.value, y.value, r), _isderived(x) || _isderived(y))
    end
end
for op in (:-, :~)
    @eval function Base.$op(x::TrackedInteger)
        value = $op(x.value)
        return TrackedInteger{typeof(value)}(value, _isderived(x))
    end
end
for op in (:<<, :>>, :>>>), S in (Int, UInt)
    @eval function Base.$op(x::TrackedInteger{T}, n::$S) where {T<:Integer}
        return TrackedInteger{T}($op(x.value, n), _isderived(x))
    end
end
for op in (:<, :<=, :(==))
    @eval begin
        function Base.$op(x::TrackedInteger{T}, y::TrackedInteger{T}) where {T<:Integer}
            return $op(x.value, y.value)
        end
    end
    for F in (:AbstractFloat, :BigFloat)
        @eval begin
            Base.$op(x::TrackedInteger, y::$F) = $op(x.value, y)
            Base.$op(x::$F, y::TrackedInteger) = $op(x, y.value)
        end
    end
end
# ForwardDiff treats an integer operand as a constant, which would drop the marker.
for op in (:+, :-, :*, :/)
    @eval begin
        Base.$op(x::TrackedFloat, y::TrackedInteger) = $op(x, float(y))
        Base.$op(x::TrackedInteger, y::TrackedFloat) = $op(float(x), y)
    end
end

# Uninitialised memory can hold markers left by an earlier array, and `similar(y)` is a common
# way to allocate latent variables.
const TrackedNumber = Union{TrackedInteger,ForwardDiff.Dual{InputProvenanceTag}}
function Base.similar(::Array, ::Type{T}, dims::Dims{N}) where {T<:TrackedNumber,N}
    x = Array{T,N}(undef, dims)
    return isconcretetype(T) ? fill!(x, zero(T)) : x
end
Base.similar(x::Vector{T}) where {T<:TrackedNumber} = similar(x, T, size(x))
Base.similar(x::Matrix{T}) where {T<:TrackedNumber} = similar(x, T, size(x))

Base.trailing_zeros(x::TrackedInteger) = trailing_zeros(x.value)
Base.hash(x::TrackedInteger, h::UInt) = hash(x.value, h)
Base.show(io::IO, x::TrackedInteger) = show(io, x.value)

function _dualize_input(x::T) where {T<:AbstractFloat}
    return ForwardDiff.Dual{InputProvenanceTag}(x, oftype(x, NaN))
end
_dualize_input(x::T) where {T<:Integer} = TrackedInteger{T}(x, true)
_dualize_input(x::Bool) = x

# Laziness marks structural zeros without materializing them.
struct DualizedSparseArray{D,N,A<:SparseArrays.AbstractSparseArray} <: AbstractArray{D,N}
    parent::A
end
function DualizedSparseArray(
    x::A
) where {T,Ti,N,A<:SparseArrays.AbstractSparseArray{T,Ti,N}}
    D = Base.promote_op(_dualize_input, T)
    return DualizedSparseArray{D,N,A}(x)
end
Base.parent(x::DualizedSparseArray) = x.parent
Base.size(x::DualizedSparseArray) = size(parent(x))
Base.IndexStyle(::Type{<:DualizedSparseArray{D,N,A}}) where {D,N,A} = Base.IndexStyle(A)
Base.getindex(x::DualizedSparseArray, I...) = _dualize_input(parent(x)[I...])
SparseArrays.nnz(x::DualizedSparseArray) = SparseArrays.nnz(parent(x))

# Keeping the CSC interface lets `*` and the other sparse methods stay linear in the
# number of stored entries rather than the number of array entries.
struct DualizedSparseMatrixCSC{D,Ti,A<:SparseArrays.AbstractSparseMatrixCSC{<:Any,Ti}} <:
       SparseArrays.AbstractSparseMatrixCSC{D,Ti}
    parent::A
    nzval::Vector{D}
end
function DualizedSparseMatrixCSC(
    x::A
) where {T,Ti,A<:SparseArrays.AbstractSparseMatrixCSC{T,Ti}}
    D = Base.promote_op(_dualize_input, T)
    nzval = convert(Vector{D}, map(_dualize_input, SparseArrays.nonzeros(x)))
    return DualizedSparseMatrixCSC{D,Ti,A}(x, nzval)
end
Base.parent(x::DualizedSparseMatrixCSC) = x.parent
Base.size(x::DualizedSparseMatrixCSC) = size(parent(x))
SparseArrays.getcolptr(x::DualizedSparseMatrixCSC) = SparseArrays.getcolptr(parent(x))
SparseArrays.rowvals(x::DualizedSparseMatrixCSC) = SparseArrays.rowvals(parent(x))
SparseArrays.nonzeros(x::DualizedSparseMatrixCSC) = x.nzval
function Base.getindex(x::DualizedSparseMatrixCSC, i::Integer, j::Integer)
    return _dualize_input(parent(x)[i, j])
end
Base.getindex(x::DualizedSparseMatrixCSC, i::Integer) = _dualize_input(parent(x)[i])

_dualize_input(x::SparseArrays.AbstractSparseMatrixCSC) = DualizedSparseMatrixCSC(x)
_dualize_input(x::SparseArrays.AbstractSparseArray) = DualizedSparseArray(x)

# Tracks the numbers of type `T` inside a model input and leaves everything else unchanged.
_track_input(::Type{T}, x::T) where {T<:Real} = _dualize_input(x)
function _track_input(::Type{T}, x::SparseArrays.AbstractSparseArray) where {T<:Real}
    return eltype(x) <: T ? _dualize_input(x) : x
end
function _track_input(::Type{T}, x::Union{AbstractArray,NamedTuple,Tuple}) where {T<:Real}
    return map(Base.Fix1(_track_input, T), x)
end
_track_input(::Type{<:Real}, x) = x

_track_floats(x) = _track_input(AbstractFloat, x)

_track_integer_arrays(x::AbstractArray) = _track_input(Integer, x)
_track_integer_arrays(x::Union{NamedTuple,Tuple}) = map(_track_integer_arrays, x)
_track_integer_arrays(x) = x

_track_integer_scalars(x::Integer) = _dualize_input(x)
_track_integer_scalars(x::Union{NamedTuple,Tuple}) = map(_track_integer_scalars, x)
_track_integer_scalars(x) = x

function _has_input_provenance(x::ForwardDiff.Dual{InputProvenanceTag})
    # `Vector{typeof(x)}(undef, n)` can contain arbitrary tangents. `isnan` rejects
    # finite garbage, but stale NaNs can still cause false warnings. For bits-type
    # arrays, `isassigned(a, i)` only checks bounds: it returns true for an in-bounds
    # element even if no value has been written there.
    # `undef` leaves no "unwritten" flag; detecting untouched elements requires
    # tracking writes separately.
    return any(isnan, ForwardDiff.partials(x))
end
_has_input_provenance(x::TrackedInteger) = _isderived(x)
function _has_input_provenance(xs::AbstractArray)
    return any(i -> isassigned(xs, i) && _has_input_provenance(xs[i]), eachindex(xs))
end
_has_input_provenance(xs::Union{Tuple,NamedTuple}) = any(_has_input_provenance, xs)
_has_input_provenance(::Any) = false

function DynamicPPL.check_input_provenance!!(
    vi::DynamicPPL.AbstractVarInfo,
    value::Union{
        ForwardDiff.Dual{InputProvenanceTag},TrackedInteger,AbstractArray,Tuple,NamedTuple
    },
    vn::DynamicPPL.VarName,
)
    accname = Val(DynamicPPL.INPUT_PROVENANCE_ACCNAME)
    _has_input_provenance(value) || return vi

    return DynamicPPL.map_accumulator!!(vi, accname) do acc
        (vn in acc.vns || vn in acc.reported) && return acc
        vns = copy(acc.vns)
        push!(vns, vn)
        @warn (
            "Variable $(vn) has a value derived from a model input before its tilde " *
            "statement, but it is classified as latent and that value will be " *
            "overwritten. It might be intended as an observation."
        )
        return InputProvenanceAccumulator(vns, acc.reported)
    end
end

function check_input_provenance(rng, model, params)
    reported = Set{DynamicPPL.VarName}()
    for track in (_track_floats, _track_integer_arrays, _track_integer_scalars)
        reported = check_input_provenance(rng, model, params, track, reported)
    end
    return nothing
end

# Returns the variables reported so far.
function check_input_provenance(rng, model, params, track::F, reported) where {F}
    args = track(model.args)
    defaults = track(model.defaults)
    # Without an input of this kind there is nothing to trace.
    any(_has_input_provenance, (args, defaults)) || return reported

    traced_model = DynamicPPL.Model{
        DynamicPPL.requires_threadsafe(model),DynamicPPL.args_on_lhs(model)
    }(
        model.f, args, defaults, model.context, model.bindings
    )
    vi = DynamicPPL.VarInfo((InputProvenanceAccumulator(reported),))
    strategy = DynamicPPL.InitFromParams(params, nothing)

    try
        _, vi = DynamicPPL.init!!(rng, traced_model, vi, strategy, DynamicPPL.UnlinkAll())
        accname = Val(DynamicPPL.INPUT_PROVENANCE_ACCNAME)
        return union(reported, DynamicPPL.getacc(vi, accname).vns)
    catch err
        err isa InterruptException && rethrow()
        # This is a best-effort debug check. Valid models are not required to accept
        # ForwardDiff dual numbers or `TrackedInteger`s, so an unsupported trace must not make
        # `check_model` fail.
        @debug "Skipped the input provenance check." exception = (err, catch_backtrace())
        return reported
    end
end

end # module
