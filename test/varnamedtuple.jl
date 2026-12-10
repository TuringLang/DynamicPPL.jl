module VarNamedTupleTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using Combinatorics: Combinatorics
using OrderedCollections: OrderedDict
using Test: @inferred, @test, @test_throws, @testset, @test_broken, @test_logs
using DynamicPPL: DynamicPPL, @varname, VarNamedTuple, subset, @vnt, overlaps
using DynamicPPL.VarNamedTuples:
    PartialArray,
    ArrayLikeBlock,
    map_pairs!!,
    map_values!!,
    apply!!,
    densify!!,
    skeleton,
    templated_setindex!!,
    GrowableArray,
    grow_to_indices!!,
    MustNotOverwrite,
    MustNotOverwriteError,
    NoTemplate,
    templated_setindex_no_overwrite!!,
    covers
using AbstractPPL: AbstractPPL, VarName, concretize, prefix, @opticof
using BangBang: setindex!!, empty!!
using DimensionalData: DimensionalData as DD
using InvertedIndices: InvertedIndices as II
using OffsetArrays: OffsetArrays as OA
using ComponentArrays: ComponentArrays as CA

struct GetSetTestCase
    # The VarName being set.
    vn
    # Its value.
    val
    # The structure of the top-level symbol in `vn`. Its values are unused.
    template
    # Sub-optics of `vn` that can be accessed once it has been set in a VNT.
    suboptics
end

function test_get_set(
    c::GetSetTestCase; templated_unstable=false, unstable=false, skip_setindex=false
)
    @testset "Templated setindex $(c.vn)" begin
        vnt = VarNamedTuple()
        vnt = if templated_unstable
            vnt_copy = deepcopy(vnt)
            @test_throws ErrorException @inferred(
                DynamicPPL.templated_setindex!!(vnt_copy, c.val, c.vn, c.template)
            )
            DynamicPPL.templated_setindex!!(vnt, c.val, c.vn, c.template)
        else
            @inferred(DynamicPPL.templated_setindex!!(vnt, c.val, c.vn, c.template))
        end
        @test @inferred(DynamicPPL.getindex(vnt, c.vn)) == c.val
        for optic in c.suboptics
            new_vn = AbstractPPL.append_optic(c.vn, optic)
            new_val = optic(c.val)
            @test @inferred(DynamicPPL.getindex(vnt, new_vn)) == new_val
        end
        test_invariants(vnt)
    end
    if !skip_setindex
        @testset "setindex $(c.vn)" begin
            vnt = VarNamedTuple()
            vnt = if unstable
                vnt_copy = deepcopy(vnt)
                @test_throws ErrorException (@inferred(
                    DynamicPPL.setindex!!(vnt_copy, c.val, c.vn)
                ))
                DynamicPPL.setindex!!(vnt, c.val, c.vn)
            else
                @inferred(DynamicPPL.setindex!!(vnt, c.val, c.vn))
            end
            @test @inferred(DynamicPPL.getindex(vnt, c.vn)) == c.val
            for optic in c.suboptics
                new_vn = AbstractPPL.append_optic(c.vn, optic)
                new_val = optic(c.val)
                @test @inferred(DynamicPPL.getindex(vnt, new_vn)) == new_val
            end
            test_invariants(vnt)
        end
    end
end

"""
    test_invariants(vnt::VarNamedTuple; skip=())

Test properties that should hold for all VarNamedTuples.

Uses @test for all the tests. Intended to be called inside a @testset.

`skip` is a tuple of symbols indicating which tests are to be skipped.
"""
function test_invariants(vnt::VarNamedTuple)
    # These will be needed repeatedly.
    vnt_keys = keys(vnt)
    vnt_values = values(vnt)

    # Check that for all keys in vnt, haskey is true, and resetting the value is a no-op.
    for k in vnt_keys
        @test haskey(vnt, k)
        v = getindex(vnt, k)
        # ArrayLikeBlocks and PartialArrays are implementation details, and should not be
        # exposed through getindex.
        @test !(v isa ArrayLikeBlock)
        @test !(v isa PartialArray)
        vnt2 = setindex!!(copy(vnt), v, k)
        equality = (vnt == vnt2)
        # The value may be `missing` if vnt itself has values that are missing.
        @test equality === true || equality === missing
        @test isequal(vnt, vnt2)
        @test hash(vnt) == hash(vnt2)
    end

    # Check that merge with an empty VarNamedTuple is a no-op.
    @test isequal(merge(vnt, VarNamedTuple()), vnt)
    @test isequal(merge(VarNamedTuple(), vnt), vnt)

    # Check that the VNT can be constructed back from its keys and values.
    vnt4 = VarNamedTuple()
    for (k, v) in zip(vnt_keys, vnt_values)
        vnt4 = templated_setindex!!(vnt4, v, k, vnt.data[AbstractPPL.getsym(k)])
    end
    @test isequal(vnt, vnt4)

    # Check that vnt isempty only if it has no keys
    was_empty = isempty(vnt)
    @test isequal(was_empty, isempty(vnt_keys))
    @test isequal(was_empty, isempty(vnt_values))

    # Check that vnt can be emptied
    @test empty(vnt) === VarNamedTuple()
    emptied_vnt = empty!!(copy(vnt))
    @test isempty(emptied_vnt)
    @test isempty(keys(emptied_vnt))
    @test isempty(values(emptied_vnt))

    # Check that the copy protected the original vnt from being modified.
    @test isempty(vnt) == was_empty

    # Check that map is a no-op when using identity functions.
    @test isequal(map_pairs!!(pair -> pair.second, copy(vnt)), vnt)
    @test isequal(map_values!!(identity, copy(vnt)), vnt)

    # Check that subsetting works as expected.
    @test isequal(subset(vnt, vnt_keys), vnt)
    @test isequal(subset(vnt, VarName[]), VarNamedTuple())
end

""" A type that has a size but is not an Array. Used in ArrayLikeBlock tests."""
struct SizedThing{T<:Tuple}
    size::T
end
Base.size(st::SizedThing) = st.size

struct TaggedAxis{Tag} <: AbstractUnitRange{Int}
    stop::Int
end
Base.first(::TaggedAxis) = 1
Base.last(axis::TaggedAxis) = axis.stop
Base.length(axis::TaggedAxis) = axis.stop
Base.getindex(axis::TaggedAxis, i::Int) = getindex(Base.OneTo(axis.stop), i)

struct TaggedVector{Tag,T} <: AbstractVector{T}
    data::Vector{T}
end
TaggedVector{Tag}(data::Vector{T}) where {Tag,T} = TaggedVector{Tag,T}(data)
Base.size(vector::TaggedVector) = size(vector.data)
Base.axes(vector::TaggedVector{Tag}) where {Tag} = (TaggedAxis{Tag}(length(vector.data)),)
Base.getindex(vector::TaggedVector, i::Int) = vector.data[i]
Base.setindex!(vector::TaggedVector, value, i::Int) = setindex!(vector.data, value, i)
function Base.similar(
    vector::TaggedVector, ::Type{T}, axes::Tuple{TaggedAxis{Tag}}
) where {T,Tag}
    return TaggedVector{Tag}(similar(vector.data, T, length(only(axes))))
end

@testset "VarNamedTuple" begin
    @testset "dynamic indices into array leaves" begin
        for x in ([1.0, 2.0], view([1.0, 2.0], :), OA.OffsetArray([1.0, 2.0], 3:4))
            vnt = VarNamedTuple(; x)
            @test haskey(vnt, @varname(x[begin]))
            @test haskey(vnt, @varname(x[end]))
            @test haskey(vnt, @varname(x[begin:end]))
            @test !haskey(vnt, @varname(x[begin - 1]))
            @test !haskey(vnt, @varname(x[end + 1]))
        end
        @test haskey(VarNamedTuple(; x=[1.0 2.0; 3.0 4.0]), @varname(x[end, end]))
    end

    @testset "dynamic indices into partial array leaves" begin
        template = [0.0, 0.0]
        partial = DynamicPPL.templated_setindex!!(
            VarNamedTuple(), 1.0, @varname(x[1]), template
        )
        # `x[2]` is still masked, so the last index is absent and retrieval throws.
        @test haskey(partial, @varname(x[begin]))
        @test !haskey(partial, @varname(x[end]))
        @test_throws BoundsError partial[@varname(x[end])]

        filled = DynamicPPL.templated_setindex!!(partial, 2.0, @varname(x[2]), template)
        @test haskey(filled, @varname(x[end]))
        @test filled[@varname(x[end])] == 2.0
    end

    @testset "Construction" begin
        vnt1 = VarNamedTuple()
        test_invariants(vnt1)
        vnt1 = setindex!!(vnt1, 1.0, @varname(a))
        vnt1 = setindex!!(vnt1, [1, 2, 3], @varname(b))
        vnt1 = setindex!!(vnt1, "a", @varname(c.d.e))
        test_invariants(vnt1)

        vnt2 = VarNamedTuple(;
            a=1.0, b=[1, 2, 3], c=VarNamedTuple(; d=VarNamedTuple(; e="a"))
        )
        test_invariants(vnt2)
        @test vnt1 == vnt2

        vnt3 = VarNamedTuple((;
            a=1.0, b=[1, 2, 3], c=VarNamedTuple((; d=VarNamedTuple((; e="a"))))
        ))
        test_invariants(vnt3)
        @test vnt1 == vnt3

        vnt4 = VarNamedTuple(
            OrderedDict(
                @varname(a) => 1.0, @varname(b) => [1, 2, 3], @varname(c.d.e) => "a"
            ),
        )
        test_invariants(vnt4)
        @test vnt1 == vnt4

        vnt5 = VarNamedTuple((
            (@varname(a), 1.0), (@varname(b), [1, 2, 3]), (@varname(c.d.e), "a")
        ))
        test_invariants(vnt5)
        @test vnt1 == vnt5
    end

    @testset "Symbol indexing" begin
        vnt = VarNamedTuple(; γ=0.5, x=[1.0, 2.0], nested=VarNamedTuple(; value="value"))

        @test @inferred((v -> v[:γ])(vnt)) === vnt[@varname(γ)]
        @test vnt[Symbol("γ")] === vnt[@varname(γ)]
        @test vnt[Symbol('x')] === vnt[@varname(x)]
        @test vnt[:nested] === vnt[@varname(nested)]
        @test @inferred(haskey(vnt, :γ))
        @test !haskey(vnt, :missing)
        @test_throws KeyError vnt[:missing]

        @test vnt[@varname(x[1])] == 1.0
        @test vnt[@varname(nested.value)] == "value"
        for invalid_key in
            (Symbol("x[1]"), Symbol("nested.value"), Symbol("x y"), Symbol(""))
            @test_throws ArgumentError vnt[invalid_key]
            @test_throws ArgumentError haskey(vnt, invalid_key)
        end

        dotted = Symbol("x.y")
        unusual_vnt = VarNamedTuple(NamedTuple{(dotted,)}((1.0,)))
        @test unusual_vnt[VarName{dotted}()] == 1.0
        @test_throws ArgumentError unusual_vnt[dotted]

        partial = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2))
        @test !haskey(partial, :x)
        @test_throws ArgumentError partial[:x]
        complete = templated_setindex!!(partial, 2.0, @varname(x[2]), zeros(2))
        @test haskey(complete, :x)
        @test complete[:x] == [1.0, 2.0]
    end

    @testset "individual get/set" begin
        @testset "top-level" begin
            test_get_set(GetSetTestCase(@varname(a), 0.0, 0.0, []))
            test_get_set(
                GetSetTestCase(
                    @varname(b),
                    [1, 2, 3],
                    zeros(3),
                    [
                        @opticof(_[1]),
                        @opticof(_[2]),
                        @opticof(_[3]),
                        @opticof(_[1:3]),
                        @opticof(_[:]),
                        @opticof(_[1:2])
                    ],
                ),
            )
        end

        @testset "Array indices" begin
            test_get_set(GetSetTestCase(@varname(c[2]), 0.42, zeros(3), []))
            leaf = VarNamedTuple(; c=fill(0.0))
            @test setindex!!(leaf, 0.42, @varname(c[]))[@varname(c[])] == 0.42
            # Should still be type stable even though the eltype of the template is different, since
            # the eltype is taken from the value.
            test_get_set(GetSetTestCase(@varname(c[2]), "a", zeros(3), []))
            test_get_set(
                GetSetTestCase(
                    @varname(c[2:3]),
                    [0.42, 1.42],
                    zeros(3),
                    [@opticof(_[1]), @opticof(_[2])],
                ),
            )
        end

        @testset "Properties" begin
            test_get_set(GetSetTestCase(@varname(d.a), 0.42, (; a=1.0), []))
            test_get_set(GetSetTestCase(@varname(d.a.b), 0.42, (; a=(; b=1.0)), []))
            # Same as above, should still be type stable.
            test_get_set(GetSetTestCase(@varname(d.a.b), "a", (; a=(; b=1.0)), []))
            test_get_set(GetSetTestCase(@varname(d.a[2]), 0.42, (; a=zeros(3)), []))
            test_get_set(
                GetSetTestCase(@varname(d.a[2].e), 0.42, (; a=fill((; e=3.0), 3)), [])
            )
            test_get_set(
                GetSetTestCase(
                    @varname(e.a.b),
                    [1.0, 2.0],
                    (; a=(; b=1.0)),
                    [@opticof(_[1]), @opticof(_[2]), @opticof(_[:]), @opticof(_[1:2])],
                ),
            )
        end

        @testset "Heavily nested optics" begin
            # TODO(penelopeysm): This is the only combination of things I can find for which
            # templated_setindex!! is not type stable. It needs to at least have property ->
            # index -> property -> index.
            vnt = VarNamedTuple()
            a = (; b=[nothing, (; y=zeros(2))])
            test_get_set(
                GetSetTestCase(@varname(a.b[2].y[1]), 1.0, a, []); templated_unstable=true
            )
            # Apart from the fact that it's 4 levels deep, to trigger the issue, the array
            # template provided (in this case, the element `b`) must also have an abstract
            # eltype. That's why we have to put `nothing` as the first element, rather than
            # just using fill((; y=zeros(2)), 2) as the template, because that does pass.
            # See for yourself:
            a2 = (; b=fill((; y=zeros(2)), 2))
            test_get_set(GetSetTestCase(@varname(a.b[2].y[1]), 1.0, a2, []))
        end

        @testset "Matrices" begin
            test_get_set(GetSetTestCase(@varname(f[1]), 1.0, zeros(2, 2), []))
            # Without a template this will fail because we don't know how big the second dim is,
            # hence skipping the untemplated setindex.
            test_get_set(
                GetSetTestCase(@varname(f[1, :]), [1.0, 2.0], zeros(2, 2), []);
                skip_setindex=true,
            )
            test_get_set(GetSetTestCase(@varname(x[1, 1:3]), rand(3), rand(3, 3), []))
            test_get_set(GetSetTestCase(@varname(f[1, 1]), 1.0, zeros(2, 2), []))
            test_get_set(GetSetTestCase(@varname(f[1, 1]), "a", zeros(2, 2), []))
            test_get_set(
                GetSetTestCase(@varname(f[2, 2].b), 1.0, fill((; b=2.0), 2, 2), [])
            )
        end

        @testset "Nested single-index" begin
            test_get_set(GetSetTestCase(@varname(g[2][2]), 1.0, fill(zeros(2), 2), []))
            gelem = (; a=fill(zeros(2), 2))
            g = fill(fill(gelem, 2), 2)
            test_get_set(GetSetTestCase(@varname(g[2][2].a[1][1]), 1.0, g, []))
        end

        @testset "Nested multi-index" begin
            test_get_set(GetSetTestCase(@varname(g[1:2][2]), 1.0, zeros(2), []))
            test_get_set(
                GetSetTestCase(@varname(g[1:2][2].a), 1.0, fill((; a=1.0), 2), []);
            )
        end

        @testset "OffsetArray" begin
            oa = OA.OffsetArray(zeros(5), 11:15)
            test_get_set(GetSetTestCase(@varname(oa[11]), 1.0, oa, []); skip_setindex=true)
            test_get_set(
                GetSetTestCase(@varname(x.oa[11]), 1.0, (; oa=oa), []); skip_setindex=true
            )
            oa2 = OA.OffsetArray(fill((; g="a"), 5, 4), 11:15, -2:1)
            test_get_set(
                GetSetTestCase(@varname(oa2[11, -1].g), 1.0, oa2, []); skip_setindex=true
            )
            test_get_set(
                GetSetTestCase(@varname(oa2[11, -1]), 1.0, oa2, []); skip_setindex=true
            )
        end

        @testset "ComponentArray" begin
            @testset "ComponentVector property membership and updates" begin
                for (template, property, index, value) in (
                    (
                        CA.ComponentVector(; a=1.0, b=2.0),
                        @varname(x.b),
                        @varname(x[2]),
                        3.0,
                    ),
                    (
                        CA.ComponentVector(; a=[1.0, 2.0], b=3.0),
                        @varname(x.a),
                        @varname(x[1:2]),
                        [4.0, 5.0],
                    ),
                    (
                        CA.ComponentVector(; a=(; b=[1.0, 2.0]), c=3.0),
                        @varname(x.a.b[2]),
                        @varname(x[2]),
                        4.0,
                    ),
                    (
                        CA.ComponentVector(; a=(; b=[1.0, 2.0]), c=3.0),
                        @varname(x.a.b),
                        @varname(x[1:2]),
                        [4.0, 5.0],
                    ),
                    (
                        CA.ComponentVector(; a=[1.0, 2.0, 3.0], b=4.0),
                        @varname(x.a[1:2]),
                        @varname(x[1:2]),
                        [5.0, 6.0],
                    ),
                    (
                        CA.ComponentVector(; a=(; b=[1.0, 2.0, 3.0]), c=4.0),
                        @varname(x.a.b[2:3]),
                        @varname(x[2:3]),
                        [5.0, 6.0],
                    ),
                )
                    for set_vn in (property, index)
                        vnt = templated_setindex!!(VarNamedTuple(), value, set_vn, template)
                        for get_vn in (property, index)
                            @test haskey(vnt, get_vn)
                            @test vnt[get_vn] == value
                            updated = templated_setindex!!(
                                copy(vnt), 2 .* value, get_vn, template
                            )
                            @test updated[property] == updated[index] == 2 .* value
                        end
                        @test !haskey(vnt, @varname(x.absent))
                    end
                end
            end

            @testset "Unset component properties" begin
                for (template, unset) in (
                    (CA.ComponentVector(; a="a", b="b"), @varname(x.b)),
                    (CA.ComponentVector(; a="a", b=["b", "c"]), @varname(x.b[1])),
                    (CA.ComponentVector(; a="a", b=(; c="c")), @varname(x.b.c)),
                )
                    vnt = templated_setindex!!(
                        VarNamedTuple(), "set", @varname(x.a), template
                    )
                    @test haskey(vnt, @varname(x.a))
                    @test !haskey(vnt, unset)
                    @test !haskey(vnt, @varname(x[2]))
                end
            end

            ca = CA.ComponentArray(; a=1.0, b=2.0)
            test_get_set(GetSetTestCase(@varname(x[1]), 1.0, ca, []))
            test_get_set(GetSetTestCase(@varname(x[2]), 2.0, ca, []))
            test_get_set(GetSetTestCase(@varname(x.a), 1.0, ca, []))
            test_get_set(GetSetTestCase(@varname(x.b), 2.0, ca, []))
            test_get_set(GetSetTestCase(@varname(x[1:2]), [1.0, 2.0], ca, []))

            # ComponentVector with array-valued fields
            ca3 = CA.ComponentArray(; a=[1.0, 2.0], b=[3.0, 4.0])
            test_get_set(GetSetTestCase(@varname(x.a), [1.0, 2.0], ca3, []))
            test_get_set(GetSetTestCase(@varname(x.b), [3.0, 4.0], ca3, []))
            test_get_set(GetSetTestCase(@varname(x.a[1]), 1.0, ca3, []))

            # with nested fields
            ca4 = CA.ComponentArray(; a=(; x=1.0, y=2.0))
            test_get_set(GetSetTestCase(@varname(x.a.x), 10.0, ca4, []))
            test_get_set(GetSetTestCase(@varname(x.a.y), 20.0, ca4, []))
            test_get_set(GetSetTestCase(@varname(x[1]), 10.0, ca4, []))
            test_get_set(GetSetTestCase(@varname(x[2]), 20.0, ca4, []))

            # Mixed index/property access
            val = rand()
            vns = (@varname(x[1]), @varname(x.a))
            for set_vn in vns
                vnt = DynamicPPL.templated_setindex!!(VarNamedTuple(), val, set_vn, ca)
                for get_vn in vns
                    @test vnt[get_vn] == val
                end
            end

            # Check that setting one and overwriting with the other works
            val = rand()
            new_val = val + 1
            for (vn1, vn2) in
                ((@varname(x[1]), @varname(x.a)), (@varname(x.a), @varname(x[1])))
                vnt = VarNamedTuple()
                vnt = DynamicPPL.templated_setindex!!(vnt, val, vn1, ca)
                @test vnt[vn1] == vnt[vn2] == val # Sanity check.
                vnt = DynamicPPL.templated_setindex!!(vnt, new_val, vn2, ca)
                @test vnt[vn1] == vnt[vn2] == new_val
            end

            # Check that MustNotOverwrite is respected.
            for vn1 in vns
                vnt = DynamicPPL.templated_setindex!!(VarNamedTuple(), val, vn1, ca)
                for vn2 in vns
                    @test_throws MustNotOverwriteError DynamicPPL.VarNamedTuples.templated_setindex_no_overwrite!!(
                        vnt, new_val, vn2, ca
                    )
                end
            end
        end

        @testset "InvertedIndices" begin
            # TODO(penelopeysm): Templated setindex fails for II.Not(). I really don't know
            # why but there is some failure in constant propagation when setting the mask
            # using Not(3). Here is a minimiser that illustrates the difference between
            # Not(3) and 1:2:
            #
            #     pa = PartialArray(randn(3), fill(false, 3))
            #     @descend BangBang.setindex!!(pa, [1.0, 2.0], Not(3))
            #     @descend BangBang.setindex!!(pa, [1.0, 2.0], 1:2)
            test_get_set(
                GetSetTestCase(@varname(x[II.Not(3)]), randn(2), zeros(3), []);
                templated_unstable=true,
                skip_setindex=true,
            )
        end

        @testset "DimensionalData" begin
            da = DD.DimArray(randn(3), (DD.X))
            test_get_set(
                GetSetTestCase(@varname(da[DD.X(2)]), 1.0, da, []); skip_setindex=true
            )
            test_get_set(
                GetSetTestCase(@varname(x.da[DD.X(2)]), 1.0, (; da=da), []);
                skip_setindex=true,
            )
            da2 = DD.DimArray(fill((; g="a"), 3, 5), (DD.X, DD.Y))
            test_get_set(
                GetSetTestCase(@varname(da2[DD.X(2), DD.Y(1)]), 1.0, da2, []);
                skip_setindex=true,
            )
            test_get_set(
                GetSetTestCase(@varname(da2[DD.X(2), DD.Y(1)].g), "b", da2, []);
                skip_setindex=true,
            )
        end
    end

    @testset "KeyError for missing properties" begin
        vnt = @vnt begin
            x.a := 1.0
        end
        # Should throw KeyError for missing top-level symbol
        @test_throws KeyError vnt[@varname(y)]
        # Should throw KeyError for missing nested property
        @test_throws KeyError vnt[@varname(x.b)]
        # Sanity check: accessing existing property should work
        @test vnt[@varname(x.a)] == 1.0
    end

    @testset "haskey on PartialArray" begin
        @testset "no ALBs" begin
            vnt = @vnt begin
                @template x = zeros(2)
                x[1] := 1.0
                x[2] := 2.0
            end
            # Sanity check
            @test haskey(vnt, @varname(x[1]))
            @test haskey(vnt, @varname(x[2]))
            @test !haskey(vnt, @varname(x[3]))
            # These should also be true
            @test haskey(vnt, @varname(x[1:2]))
            @test haskey(vnt, @varname(x[1:1]))
            @test haskey(vnt, @varname(x[2:2]))
            @test haskey(vnt, @varname(x[:]))
        end

        @testset "mixed values + ALBs" begin
            vnt2 = @vnt begin
                @template x = zeros(3)
                x[1] := 1.0
                x[2:3] := SizedThing((2,))
            end
            @test haskey(vnt2, @varname(x[1]))
            @test haskey(vnt2, @varname(x[2:3]))
            @test !haskey(vnt2, @varname(x[:]))
            @test !haskey(vnt2, @varname(x[1:2]))
            @test !haskey(vnt2, @varname(x))
        end

        @testset "only ALBs" begin
            vnt3 = @vnt begin
                @template x = zeros(3)
                x[1:3] := SizedThing((3,))
            end
            @test haskey(vnt3, @varname(x[1:3]))
            @test haskey(vnt3, @varname(x[:]))
            @test haskey(vnt3, @varname(x))
            @test !haskey(vnt3, @varname(x[1:2]))
            @test !haskey(vnt3, @varname(x[1]))
        end
    end

    @testset "Setting to same variable multiple times" begin
        # TODO(penelopeysm) write these
    end

    @testset "Chain of sets and gets" begin
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 32.0, @varname(a)))
        @test @inferred(getindex(vnt, @varname(a))) == 32.0
        @test haskey(vnt, @varname(a))
        @test !haskey(vnt, @varname(b))
        test_invariants(vnt)

        vnt = @inferred(setindex!!(vnt, [1, 2, 3], @varname(b)))
        @test @inferred(getindex(vnt, @varname(b))) == [1, 2, 3]
        @test @inferred(getindex(vnt, @varname(b[2]))) == 2
        @test haskey(vnt, @varname(b))
        @test haskey(vnt, @varname(b[1]))
        @test haskey(vnt, @varname(b[1:3]))
        @test !haskey(vnt, @varname(b[4]))
        test_invariants(vnt)

        vnt = @inferred(setindex!!(vnt, 64.0, @varname(a)))
        @test @inferred(getindex(vnt, @varname(a))) == 64.0
        @test @inferred(getindex(vnt, @varname(b))) == [1, 2, 3]
        test_invariants(vnt)

        vnt = @inferred(setindex!!(vnt, 15, @varname(b[2])))
        @test @inferred(getindex(vnt, @varname(b))) == [1, 15, 3]
        @test @inferred(getindex(vnt, @varname(b[2]))) == 15
        test_invariants(vnt)

        vnt = @inferred(setindex!!(vnt, [10], @varname(c.x.y)))
        @test @inferred(getindex(vnt, @varname(c.x.y))) == [10]
        test_invariants(vnt)

        vnt = @inferred(setindex!!(vnt, 11, @varname(c.x.y[1])))
        @test @inferred(getindex(vnt, @varname(c.x.y))) == [11]
        @test @inferred(getindex(vnt, @varname(c.x.y[1]))) == 11
        test_invariants(vnt)

        vnt = @inferred(templated_setindex!!(vnt, -1.0, @varname(d[4]), randn(4)))
        @test @inferred(getindex(vnt, @varname(d[4]))) == -1.0
        test_invariants(vnt)

        vnt = @inferred(setindex!!(vnt, -2.0, @varname(d[4])))
        @test @inferred(getindex(vnt, @varname(d[4]))) == -2.0
        test_invariants(vnt)

        e = (; f=fill((; g=(; h=fill((; i=0.0), 2))), 3))
        vnt = @inferred(templated_setindex!!(vnt, 1.0, @varname(e.f[3].g.h[2].i), e))
        @test @inferred(getindex(vnt, @varname(e.f[3].g.h[2].i))) == 1.0
        @test haskey(vnt, @varname(e.f[3].g.h[2].i))
        @test !haskey(vnt, @varname(e.f[2].g.h[2].i))
        test_invariants(vnt)

        # TODO(penelopeysm) This one fails type stability.
        # https://github.com/TuringLang/DynamicPPL.jl/issues/1207
        vnt = setindex!!(vnt, 2.0, @varname(e.f[3].g.h[2].i))
        @test @inferred(getindex(vnt, @varname(e.f[3].g.h[2].i))) == 2.0
        test_invariants(vnt)

        jval = fill(1.0, 4)
        vnt = @inferred(templated_setindex!!(vnt, jval, @varname(j[1:4]), zeros(4)))
        @test @inferred(getindex(vnt, @varname(j[1:4]))) == jval
        @test @inferred(getindex(vnt, @varname(j[2]))) == jval[2]
        @test haskey(vnt, @varname(j[4]))
        @test !haskey(vnt, @varname(j[5]))
        @test_throws BoundsError getindex(vnt, @varname(j[5]))
        test_invariants(vnt)

        j2val = fill(2.0, 4)
        vnt = @inferred(templated_setindex!!(vnt, j2val, @varname(j2[2:5]), zeros(5)))
        @test_throws BoundsError getindex(vnt, @varname(j2[1]))
        @test @inferred(getindex(vnt, @varname(j2[2:5]))) == j2val
        @test haskey(vnt, @varname(j2[5]))
        test_invariants(vnt)

        arr = fill(2.0, (4, 2))
        vn = @varname(k.l[2:5, 3, 1:2, 2])
        vnt = @inferred(templated_setindex!!(vnt, arr, vn, (; l=zeros(5, 3, 2, 2))))
        @test @inferred(getindex(vnt, vn)) == arr
        # A subset of the elements set just now.
        @test @inferred(getindex(vnt, @varname(k.l[2, 3, 1:2, 2]))) == fill(2.0, 2)
        test_invariants(vnt)

        # Not enough, or too many, indices.
        @test_throws BoundsError setindex!!(vnt, 0.0, @varname(k.l[1, 2, 3]))
        @test_throws BoundsError setindex!!(vnt, 0.0, @varname(k.l[1, 2, 3, 4, 5]))

        vnt = @inferred(templated_setindex!!(vnt, 1.0, @varname(m[2]), randn(3)))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(m[3])))
        @test @inferred(getindex(vnt, @varname(m[2:3]))) == [1.0, 1.0]
        @test !haskey(vnt, @varname(m[1]))
        test_invariants(vnt)
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(m[1])))
        @test @inferred(getindex(vnt, @varname(m[1:3]))) == ones(3)
        @test @inferred(getindex(vnt, @varname(m))) == ones(3)
        @test @inferred(getindex(vnt, @varname(m[:]))) == ones(3)
        test_invariants(vnt)

        # The below tests are mostly significant for the type stability aspect. For the last
        # test to pass, PartialArray needs to actively tighten its eltype when possible.
        vnt = VarNamedTuple()
        vnt = @inferred(templated_setindex!!(vnt, 1.0, @varname(n[1].a), [0.0, 0.0]))
        @test @inferred(getindex(vnt, @varname(n[1].a))) == 1.0
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(n[2].a)))
        @test @inferred(getindex(vnt, @varname(n[2].a))) == 1.0
        # This can't be type stable, because n[1] has inhomogeneous types.
        vnt = setindex!!(vnt, 1.0, @varname(n[1].b))
        @test getindex(vnt, @varname(n[1].b)) == 1.0
        # The setindex!! call can't be type stable either, but it should return a
        # VarNamedTuple with a concrete element type, and hence getindex can be inferred.
        vnt = setindex!!(vnt, 1.0, @varname(n[2].b))
        @test @inferred(getindex(vnt, @varname(n[2].b))) == 1.0
        test_invariants(vnt)

        # Some funky Symbols in VarNames.
        vn1 = VarName{Symbol("a b c")}()
        vnt = @inferred(setindex!!(vnt, 2, vn1))
        @test @inferred(getindex(vnt, vn1)) == 2
        test_invariants(vnt)
        vn2 = VarName{Symbol("1")}()
        vnt = @inferred(setindex!!(vnt, 3, vn2))
        @test @inferred(getindex(vnt, vn2)) == 3
        test_invariants(vnt)
        vn3 = VarName{Symbol("?!")}()
        vnt = @inferred(setindex!!(vnt, 4, vn3))
        @test @inferred(getindex(vnt, vn3)) == 4
        test_invariants(vnt)
        vnt = VarNamedTuple()
        vn4 = prefix(prefix(vn1, vn2), vn3)
        vnt = @inferred(setindex!!(vnt, 5, vn4))
        @test @inferred(getindex(vnt, vn4)) == 5
        test_invariants(vnt)
        vn5 = prefix(prefix(vn3, vn2), vn1)
        vnt = @inferred(setindex!!(vnt, 6, vn5))
        @test @inferred(getindex(vnt, vn5)) == 6
        test_invariants(vnt)

        vnt = VarNamedTuple()
        x = [1, 2, 3]
        vn = @varname(x[:])
        vnt = @inferred(templated_setindex!!(vnt, x, vn, x))
        @test haskey(vnt, vn)
        @test @inferred(getindex(vnt, vn)) == x
        test_invariants(vnt)

        vnt = VarNamedTuple()
        vn = @varname(y[:])
        vnt = @inferred(templated_setindex!!(vnt, SizedThing((3,)), vn, randn(3)))
        @test haskey(vnt, vn)
        @test vn in keys(vnt)
        @test @inferred(getindex(vnt, vn)) == SizedThing((3,))
        test_invariants(vnt)

        vnt = VarNamedTuple()
        x = fill("a", (3, 4))
        a = (; b=fill((; c=(; d=zeros(1, 5, 2, 4, 1))), 3))
        vn = @varname(a.b[3].c.d[1, 3:5, 2, :, 1])
        vnt = @inferred(templated_setindex!!(vnt, x, vn, a))
        @test haskey(vnt, vn)
        @test @inferred(getindex(vnt, vn)) == x
        test_invariants(vnt)

        # Indices on indices
        vnt = VarNamedTuple()
        vnt = @inferred(templated_setindex!!(vnt, 1, @varname(a[1][1]), [[randn()]]))
        @test @inferred(getindex(vnt, @varname(a[1][1]))) == 1
        vnt = @inferred(templated_setindex!!(vnt, 1, @varname(ab[1:2][1]), randn(2)))
        @test @inferred(getindex(vnt, @varname(ab[1]))) == 1
        @test @inferred(getindex(vnt, @varname(ab[1:2][1]))) == 1
        @test @inferred(getindex(vnt, @varname(ab[:][1]))) == 1
        @test_throws BoundsError getindex(vnt, @varname(ab[2]))
        vnt = @inferred(
            templated_setindex!!(vnt, [1], @varname(b[1].c[1]), [(; c=randn(1))])
        )
        @test @inferred(getindex(vnt, @varname(b[1].c[1]))) == [1]
        # TODO(penelopeysm) These all have to be changed to templated_setindex!!, but I
        # can't be bothered right now.
        # vnt = @inferred(setindex!!(vnt, [1], @varname(e[3, 2].f[2, 2][10, 10])))
        # @test @inferred(getindex(vnt, @varname(e[3, 2].f[2, 2][10, 10]))) == [1]
        # vnt = @inferred(setindex!!(vnt, [1], @varname(g[3, 2][10, 10].h[2, 2])))
        # @test @inferred(getindex(vnt, @varname(g[3, 2][10, 10].h[2, 2]))) == [1]
    end

    @testset "GrowableArray behaviour" begin
        @testset "grow_to_indices!! on PartialArray->GrowableArray" begin
            pa = PartialArray(GrowableArray(ones(2)), GrowableArray([false, true]))
            @test_throws BoundsError pa[1]
            @test pa[2] == 1.0
            pa = grow_to_indices!!(pa, 1:3)
            @test size(pa.data) == (3,)
            @test_throws BoundsError pa[1]
            @test pa[2] == 1.0
            # pa[3] should still error...
            @test_throws BoundsError pa[3]
            # ... but the underlying data should be there
            @test pa.mask[3] == false
        end

        @testset "grow_to_indices!! can't change dimensionality" begin
            pa = PartialArray(GrowableArray(ones(2)), GrowableArray([false, true]))
            @test_throws ArgumentError grow_to_indices!!(pa, 1, 2)
            pa = PartialArray(GrowableArray(randn(2, 2)), GrowableArray(fill(false, 2, 2)))
            @test_throws ArgumentError grow_to_indices!!(pa, 1)
        end

        @testset "Data is correctly copied when expanding" begin
            x = randn(2, 3)
            vnt = VarNamedTuple()
            for c in CartesianIndices((2, 3))
                vnt = setindex!!(vnt, x[c], @varname(x[c.I...]))
            end
            @test vnt[@varname(x)] == x
        end

        @testset "GrowableArrays and slices" begin
            # see e.g. https://github.com/TuringLang/DynamicPPL.jl/issues/1216
            vnt = VarNamedTuple()
            vnt = @inferred(setindex!!(vnt, 1.0, @varname(x[1:2][1])))
            vnt = @inferred(setindex!!(vnt, 1.0, @varname(x[2:3][1])))
            @test vnt[@varname(x[1])] == 1.0
            @test vnt[@varname(x[2])] == 1.0
            @test_throws BoundsError vnt[@varname(x[3])]

            # check overlapping indices
            vnt = VarNamedTuple()
            vnt = @inferred(setindex!!(vnt, 1.0, @varname(x[1:2][2])))
            vnt = @inferred(setindex!!(vnt, 2.0, @varname(x[2:3][1])))
            @test_throws BoundsError vnt[@varname(x[1])]
            @test vnt[@varname(x[2])] == 2.0
            @test_throws BoundsError vnt[@varname(x[3])]

            # slices of slices
            vnt = VarNamedTuple()
            vnt = @inferred(setindex!!(vnt, [1.0, 2.0], @varname(x[2:6][2:3])))
            vnt = @inferred(setindex!!(vnt, [3.0, 4.0], @varname(x[2:6][4:5])))
            @test vnt[@varname(x[3:6])] == [1.0, 2.0, 3.0, 4.0]
            @test_throws BoundsError vnt[@varname(x[1])]
            @test_throws BoundsError vnt[@varname(x[2])]
            @test_throws BoundsError vnt[@varname(x[7])]

            # overlapping slices of slices
            vnt = VarNamedTuple()
            vnt = @inferred(setindex!!(vnt, [1.0, 2.0], @varname(x[2:6][2:3])))
            vnt = @inferred(setindex!!(vnt, [3.0, 4.0], @varname(x[3:5][2:3])))
            @test vnt[@varname(x[3:5])] == [1.0, 3.0, 4.0]
            @test_throws BoundsError vnt[@varname(x[1])]
            @test_throws BoundsError vnt[@varname(x[2])]
            @test_throws BoundsError vnt[@varname(x[6])]
            @test_throws BoundsError vnt[@varname(x[7])]
        end

        @testset "GrowableArrays only need to grow when setting slices" begin
            # For VarNames like x[1:2][1], we need to make the inner GrowableArray (which is
            # initially created with length 1) grow to fit the indices 1:2. However, for
            # x[1][1,2], we need to make sure that we don't try to make the inner
            # GrowableArray (that has 2 dims) grow to fit index 1, which would error.
            vnt = VarNamedTuple()
            vnt = @inferred(setindex!!(vnt, 1.0, @varname(x[1][1, 2])))
            vnt = @inferred(setindex!!(vnt, 2.0, @varname(x[1][1, 2])))
            @test @inferred(vnt[@varname(x[1][1, 2])]) == 2.0
        end

        @testset "Boolean-mask and empty indices" begin
            mask = [true, false, true]
            vnt = setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x[mask]))
            @test keys(vnt) == [@varname(x[1]), @varname(x[3])]
            @test vnt[@varname(x[mask])] == [1.0, 2.0]
            vnt = setindex!!(VarNamedTuple(), Float64[], @varname(x[Int[]]))
            @test vnt[@varname(x[Int[]])] == Float64[]
        end

        @testset "widening storage with unassigned slots" begin
            template = OA.OffsetArray(Vector{Vector{Float64}}(undef, 3), 0:2)
            vector = templated_setindex!!(VarNamedTuple(), [1.0], @varname(x[1]), template)
            str = templated_setindex!!(VarNamedTuple(), "a", @varname(x[0]), template)
            @test merge(str, vector) ==
                templated_setindex!!(copy(vector), "a", @varname(x[0]), template)
            promoted = templated_setindex!!(vector, [2], @varname(x[2]), template)
            @test promoted[@varname(x[2])] == [2.0]
        end

        @testset "unassigned template entry" begin
            array = Vector{Vector{Float64}}(undef, 2)
            partial = templated_setindex!!(VarNamedTuple(), [2.0], @varname(x[2]), array)
            for template in (array, partial.data.x)
                vnt = templated_setindex!!(VarNamedTuple(), [2.0], @varname(x[2]), template)
                vnt = templated_setindex!!(vnt, 1.0, @varname(x[1][1]), template)
                @test vnt[@varname(x[1][1])] == 1.0
            end
        end

        @testset "PartialArray template holding a slice block" begin
            slices = fill(VarNamedTuple(), 3)
            inner = VarNamedTuple(; a=[1.0, 1.0])
            template = templated_setindex!!(
                VarNamedTuple(), inner, @varname(z[1:2]), slices
            )
            vn = @varname(z[1:2].a[1])
            @test templated_setindex!!(VarNamedTuple(), 3.0, vn, template.data.z)[vn] == 3.0
        end

        @testset "Merging" begin
            # Note that there are a couple more merge tests with ALBs under the merge
            # section.
            @testset "non-overlapping" begin
                v1 = setindex!!(VarNamedTuple(), 1.0, @varname(x[1]))
                v2 = setindex!!(VarNamedTuple(), 2.0, @varname(x[2]))
                vmerged = @inferred(merge(v1, v2))
                @test @inferred(vmerged[@varname(x[1])]) == 1.0
                @test @inferred(vmerged[@varname(x[2])]) == 2.0
                @test length(keys(vmerged)) == 2
            end

            @testset "overlapping" begin
                v1 = setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x[1:2]))
                v2 = setindex!!(VarNamedTuple(), [3.0, 4.0], @varname(x[2:3]))
                vmerged = @inferred(merge(v1, v2))
                @test @inferred(vmerged[@varname(x[1])]) == 1.0
                @test @inferred(vmerged[@varname(x[2])]) == 3.0
                @test @inferred(vmerged[@varname(x[3])]) == 4.0
                @test length(keys(vmerged)) == 3
            end
        end

        @testset "Warning when setting untemplated values" begin
            warnmsg = r"Creating a growable `Base.Array`"
            @test_logs (:warn, r"Creating a growable `Base.Array` of dimension 1") (
                :warn, r"Creating a growable `Base.Array` of dimension 2"
            ) for _ in 1:2
                setindex!!(VarNamedTuple(), 1.0, @varname(x[1]))
                setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x[1:2]))
                setindex!!(VarNamedTuple(), 1.0, @varname(x[1, 1]))
            end
            @test_logs (:warn, warnmsg) vnt = setindex!!(
                VarNamedTuple(), [1.0, 2.0], @varname(x[1:2])
            )
            @test_logs (:warn, warnmsg) vnt = setindex!!(
                VarNamedTuple(), 1.0, @varname(x[1])
            )
            @test_logs (:warn, warnmsg) vnt = setindex!!(
                VarNamedTuple(), 1.0, @varname(x[2])
            )
            # This shouldn't warn, because `x` is just the whole vector
            @test_logs vnt = setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x))
            # With a template it shouldn't warn
            @test_logs vnt = templated_setindex!!(
                VarNamedTuple(), 1.0, @varname(x[1]), zeros(2)
            )
        end

        @testset "Warning when trying to extract values" begin
            vnt = @vnt begin
                x[1] := 1.0
                x[2] := 2.0
            end
            warnmsg = r"Returning a `Base.Array` with"
            @test_logs (:warn, warnmsg) vnt[@varname(x)]
            # Indices resolved against the presumed size throw instead.
            for vn in (
                @varname(x[:][1]),
                @varname(x[:]),
                @varname(x[begin]),
                @varname(x[end]),
                @varname(x[1:end]),
            )
                @test_throws ArgumentError vnt[vn]
            end
            # These shouldn't warn because they are safe
            @test_logs vnt[@varname(x[1:2])]
            @test_logs vnt[@varname(x[1])]
        end
    end

    @testset "multiindices" begin
        # These tests essentially check that:
        #   (1) setting a slice works as expected
        #   (2) setting an index of a slice works as expected
        #   (3) setting a slice of a slice works as expected
        #
        # There used to be a litany of bugs around this. See DynamicPPL #1205.
        @testset for (index_chains, template_length) in [
            ((1:2, 1), 3),
            ((2:3, 1), 3),
            ((1:2, 2), 3),
            ((2:3, 2), 3),
            ((1:3, 1:2), 4),
            ((1:3, 2:3), 4),
            ((2:4, 1:2), 4),
            ((2:4, 2:3), 4),
            ((1:3, 1:2, 1), 4),
            ((1:3, 1:2, 2), 4),
            ((2:4, 2:3, 1), 4),
            ((2:4, 2:3, 2), 4),
            ((1:3, 2:3, 1), 4),
            ((1:3, 2:3, 2), 4),
            ((2:4, 1:2, 1), 4),
            ((2:4, 1:2, 2), 4),
            ((1:3, :), 4),
            ((2:4, :), 4),
            ((:, 1:3), 4),
            ((:, 2:4), 4),
            ((1:3, :, 1:2), 4),
            ((2:4, :, 1:2), 4),
            ((1:3, :, 2:3), 4),
            ((2:4, :, 2:3), 4),
            ((1:2, :, 1), 3),
            ((1:2, :, 2), 3),
            ((2:3, :, 1), 3),
            ((2:3, :, 2), 3),
        ]
            # I couldn't figure out a better way to do this. `@varname(x[index_chains...])`
            # works, but it gives the wrong thing: it gives you `x[1:2, 1]` instead of
            # `x[1:2][1]`.
            vn = if length(index_chains) == 2
                @varname(x[index_chains[1]][index_chains[2]])
            elseif length(index_chains) == 3
                @varname(x[index_chains[1]][index_chains[2]][index_chains[3]])
            else
                error("unsupported length")
            end
            # This gets the final position where the values should end up --
            # get_collapsed_indices((1:3, 2:3, 1), nothing) = 2
            function get_collapsed_indices(chain, init)
                if isnothing(init) || init isa Colon
                    return get_collapsed_indices(Base.tail(chain), first(chain))
                end
                isempty(chain) && return init
                inds = first(chain)
                return if inds isa Colon
                    get_collapsed_indices(Base.tail(chain), init)
                else
                    get_collapsed_indices(Base.tail(chain), init[inds])
                end
            end
            final_indices = get_collapsed_indices(index_chains, nothing)

            val = if final_indices isa Integer
                1.0
            else
                fill(1.0, length(final_indices))
            end

            for (func!!, args) in
                ((templated_setindex!!, (zeros(template_length),)), (setindex!!, ()))
                vnt = @inferred(
                    templated_setindex!!(VarNamedTuple(), val, vn, zeros(template_length))
                )
                @test @inferred(getindex(vnt, vn)) == val
                normalized_vn = @varname(x[final_indices])
                @test @inferred(getindex(vnt, normalized_vn)) == val

                # Check that other indices are not set
                for i in 1:template_length
                    if !(i in final_indices)
                        @test_throws BoundsError getindex(vnt, @varname(x[i]))
                    end
                end
            end
        end
    end

    @testset "chained multiindices [1:2][1] -> [1:2][2]" begin
        # These are particularly finicky to deal with. See
        # https://github.com/TuringLang/DynamicPPL.jl/issues/1205.
        #
        # The aim of these tests is to make sure that when you set [1:2][2], you don't
        # lose [1:2][1]. This could happen if you're not careful because when you
        # set [1:2][2], you get back a length-2 PartialArray with only the second element
        # set, and you could overwrite the entire [1:2] entry in the target PartialArray,

        x = zeros(2)
        for (func!!, args) in ((templated_setindex!!, (x,)), (setindex!!, ()))
            vnt = VarNamedTuple()

            vnt = @inferred(func!!(vnt, 1.0, @varname(x[1:2][1]), args...))
            @test @inferred(getindex(vnt, @varname(x[1:2][1]))) == 1.0
            @test @inferred(getindex(vnt, @varname(x[1]))) == 1.0
            @test_throws BoundsError getindex(vnt, @varname(x[2]))
            test_invariants(vnt)

            # Now set the second index
            vnt = @inferred(func!!(vnt, 2.0, @varname(x[1:2][2]), args...))
            @test @inferred(getindex(vnt, @varname(x[1:2][2]))) == 2.0
            @test @inferred(getindex(vnt, @varname(x[2]))) == 2.0
            test_invariants(vnt)

            # Check that the first index is still correct
            @test @inferred(getindex(vnt, @varname(x[1]))) == 1.0
            # Check that we can get both indices
            @test @inferred(getindex(vnt, @varname(x[1:2]))) == [1.0, 2.0]
            @test @inferred(getindex(vnt, @varname(x))) == [1.0, 2.0]

            @test keys(vnt) == [@varname(x[1]), @varname(x[2])]
            @test values(vnt) == [1.0, 2.0]
        end
    end

    @testset "chained multiindices [1:2][1] -> [end:end][1]" begin
        # See https://github.com/TuringLang/DynamicPPL.jl/issues/1205.
        # Note that this doesn't work with untemplated setindex!! because `end` will be
        # wrong.
        vnt = VarNamedTuple()
        x = zeros(3)

        vnt = @inferred(templated_setindex!!(vnt, 1.0, @varname(x[1:2][1]), x))
        @test @inferred(getindex(vnt, @varname(x[1:2][1]))) == 1.0
        @test @inferred(getindex(vnt, @varname(x[1]))) == 1.0
        @test_throws BoundsError getindex(vnt, @varname(x[2]))
        @test_throws BoundsError getindex(vnt, @varname(x[3]))
        test_invariants(vnt)

        # Now set the second index
        vnt = @inferred(templated_setindex!!(vnt, 2.0, @varname(x[end:end][1]), x))
        @test @inferred(getindex(vnt, @varname(x[end:end][1]))) == 2.0
        @test @inferred(getindex(vnt, @varname(x[3]))) == 2.0
        test_invariants(vnt)

        # Check that the first index is still correct
        @test @inferred(getindex(vnt, @varname(x[1]))) == 1.0
        # Check that we can get both indices
        @test @inferred(getindex(vnt, @varname(x[[1, 3]]))) == [1.0, 2.0]
        # Check that we can't get all three indices
        @test_throws BoundsError getindex(vnt, @varname(x[1:3]))
        @test_throws BoundsError getindex(vnt, @varname(x[:]))
        @test_throws ArgumentError getindex(vnt, @varname(x))

        @test keys(vnt) == [@varname(x[1]), @varname(x[3])]
        @test values(vnt) == [1.0, 2.0]
    end

    @testset "equality and hash" begin
        # Test all combinations of having or not having the below values set, and having
        # them set to any of the possible_values, and check that isequal and == return the
        # expected value.
        # NOTE: Be very careful adding new values to these sets. The below test has three
        # nested loops over Combinatorics.combinations, the run time can explode very, very
        # quickly.
        b = rand(3)
        c = (; d=[nothing, (; e=rand()), nothing])
        varnames_and_templates = (
            (@varname(b[1]), b), (@varname(b[3]), b), (@varname(c.d[2].e), c)
        )
        possible_values = (missing, 1, -0.0, 0.0)
        for vn_template_set in Combinatorics.combinations(varnames_and_templates)
            valuesets1 = Combinatorics.with_replacement_combinations(
                possible_values, length(vn_template_set)
            )
            valuesets2 = Combinatorics.with_replacement_combinations(
                possible_values, length(vn_template_set)
            )
            for vset1 in valuesets1, vset2 in valuesets2
                vnt1 = VarNamedTuple()
                vnt2 = VarNamedTuple()
                expected_isequal = true
                expected_doubleequal = true
                for ((vn, template), v1, v2) in zip(vn_template_set, vset1, vset2)
                    vnt1 = templated_setindex!!(vnt1, v1, vn, template)
                    vnt2 = templated_setindex!!(vnt2, v2, vn, template)
                    expected_isequal = expected_isequal & isequal(v1, v2)
                    expected_doubleequal = expected_doubleequal & (v1 == v2)
                end
                test_invariants(vnt1)
                test_invariants(vnt2)
                @test isequal(vnt1, vnt2) == expected_isequal
                @test (vnt1 == vnt2) === expected_doubleequal
                if expected_isequal
                    @test hash(vnt1) == hash(vnt2)
                end
            end
        end

        vnt_templated = templated_setindex!!(
            VarNamedTuple(), 1, @varname(x[1, 1]), zeros(Int, 1, 1)
        )
        vnt_growable = setindex!!(VarNamedTuple(), 1, @varname(x[1, 1]))
        @test isequal(vnt_templated, vnt_growable)
        @test hash(vnt_templated) == hash(vnt_growable)
        @test hash(GrowableArray([1])) == hash([1])
    end

    @testset "merge" begin
        vnt1 = VarNamedTuple()
        vnt2 = VarNamedTuple()
        expected_merge = VarNamedTuple()
        @test @inferred(merge(vnt1, vnt2)) == expected_merge

        vnt1 = setindex!!(vnt1, 1.0, @varname(a))
        vnt2 = setindex!!(vnt2, 2.0, @varname(b))
        vnt1 = setindex!!(vnt1, 1, @varname(c))
        vnt2 = setindex!!(vnt2, 2, @varname(c))
        expected_merge = setindex!!(expected_merge, 1.0, @varname(a))
        expected_merge = setindex!!(expected_merge, 2, @varname(c))
        expected_merge = setindex!!(expected_merge, 2.0, @varname(b))
        @test @inferred(merge(vnt1, vnt2)) == expected_merge
        test_invariants(vnt1)
        test_invariants(vnt2)

        vnt1 = VarNamedTuple()
        vnt2 = VarNamedTuple()
        expected_merge = VarNamedTuple()
        vnt1 = setindex!!(vnt1, [1], @varname(d.a))
        vnt2 = setindex!!(vnt2, [2, 2], @varname(d.b))
        vnt1 = setindex!!(vnt1, [1], @varname(d.c))
        vnt2 = setindex!!(vnt2, [2, 2], @varname(d.c))
        expected_merge = setindex!!(expected_merge, [1], @varname(d.a))
        expected_merge = setindex!!(expected_merge, [2, 2], @varname(d.c))
        expected_merge = setindex!!(expected_merge, [2, 2], @varname(d.b))
        @test @inferred(merge(vnt1, vnt2)) == expected_merge

        e = (; a=rand(11), b=[rand(20) for _ in 1:4])
        vnt1 = templated_setindex!!(vnt1, 1, @varname(e.a[1]), e)
        vnt2 = templated_setindex!!(vnt2, 2, @varname(e.a[2]), e)
        expected_merge = templated_setindex!!(expected_merge, 1, @varname(e.a[1]), e)
        expected_merge = setindex!!(expected_merge, 2, @varname(e.a[2]))
        vnt1 = setindex!!(vnt1, 1, @varname(e.a[3]))
        vnt2 = setindex!!(vnt2, 2, @varname(e.a[3]))
        expected_merge = setindex!!(expected_merge, 2, @varname(e.a[3]))
        @test @inferred(merge(vnt1, vnt2)) == expected_merge

        vnt1 = setindex!!(vnt1, fill(1, 4), @varname(e.a[7:10]))
        vnt2 = setindex!!(vnt2, fill(2, 4), @varname(e.a[8:11]))
        expected_merge = setindex!!(expected_merge, 1, @varname(e.a[7]))
        expected_merge = setindex!!(expected_merge, fill(2, 4), @varname(e.a[8:11]))
        @test @inferred(merge(vnt1, vnt2)) == expected_merge

        vnt1 = templated_setindex!!(vnt1, 1, @varname(e.b[1][13]), e)
        vnt2 = templated_setindex!!(vnt2, 2, @varname(e.b[2][13]), e)
        expected_merge = templated_setindex!!(expected_merge, 1, @varname(e.b[1][13]), e)
        expected_merge = templated_setindex!!(expected_merge, 2, @varname(e.b[2][13]), e)
        vnt1 = templated_setindex!!(vnt1, 1, @varname(e.b[3][13]), e)
        vnt2 = templated_setindex!!(vnt2, 2, @varname(e.b[3][13]), e)
        expected_merge = templated_setindex!!(expected_merge, 2, @varname(e.b[3][13]), e)
        @test @inferred(merge(vnt1, vnt2)) == expected_merge
        vnt1 = templated_setindex!!(vnt1, 1, @varname(e.b[4][13]), e)
        vnt2 = templated_setindex!!(vnt2, 2, @varname(e.b[4][14]), e)
        expected_merge = templated_setindex!!(expected_merge, 1, @varname(e.b[4][13]), e)
        expected_merge = templated_setindex!!(expected_merge, 2, @varname(e.b[4][14]), e)
        @test @inferred(merge(vnt1, vnt2)) == expected_merge

        struct A
            v # Just need something to disambiguate between two A's.
        end
        Base.size(::A) = (2,)

        @testset "with sized things: same indices" begin
            # When things are stored as ArrayLikeBlocks, need to be careful that merging
            # works correctly. There have been weird bugs in the past around this where
            # part of an ArrayLikeBlock was set, and then the merged result had ALBs from
            # both sides of the merge.
            for (vn, template) in
                [(@varname(x[1:2]), zeros(2)), (@varname(x[1:5][1:2]), zeros(5))]
                # Regardless of how we set it above, the VNT should always store it as
                # x[1:2].
                normalized_vn = @varname(x[1:2])

                # Without templating.
                vnt1 = @inferred(setindex!!(VarNamedTuple(), A(1.0), vn))
                vnt2 = @inferred(setindex!!(VarNamedTuple(), A(2.0), vn))
                @test vnt1[vn] == A(1.0)
                @test vnt2[vn] == A(2.0)
                merged = @inferred(merge(vnt1, vnt2))
                expected_merge = setindex!!(VarNamedTuple(), A(2.0), vn)
                @test merged == expected_merge
                @test only(keys(merged)) == normalized_vn
                @test merged[vn] == A(2.0)
                @test merged[normalized_vn] == A(2.0)

                # With templating.
                vnt1 = @inferred(
                    templated_setindex!!(VarNamedTuple(), A(1.0), vn, template)
                )
                @test vnt1[vn] == A(1.0)
                vnt2 = @inferred(
                    templated_setindex!!(VarNamedTuple(), A(2.0), vn, template)
                )
                @test vnt2[vn] == A(2.0)
                merged = @inferred(merge(vnt1, vnt2))
                expected_merge = templated_setindex!!(VarNamedTuple(), A(2.0), vn, template)
                @test merged == expected_merge
                @test only(keys(merged)) == normalized_vn
                @test merged[normalized_vn] == A(2.0)
            end
        end

        @testset "with sized things: different but overlapping indices" begin
            vn1 = @varname(x[1:2])
            vn2 = @varname(x[2:3])

            # Without templating.
            vnt1 = @inferred(setindex!!(VarNamedTuple(), A(1.0), vn1))
            @test vnt1[vn1] == A(1.0)
            vnt2 = @inferred(setindex!!(VarNamedTuple(), A(2.0), vn2))
            @test vnt2[vn2] == A(2.0)
            expected_merge = setindex!!(VarNamedTuple(), A(2.0), vn2)
            @test @inferred(merge(vnt1, vnt2)) == expected_merge
            @test merge(vnt1, vnt2)[vn2] == A(2.0)

            # With templating.
            vnt1 = @inferred(templated_setindex!!(VarNamedTuple(), A(1.0), vn1, zeros(3)))
            @test vnt1[vn1] == A(1.0)
            vnt2 = @inferred(templated_setindex!!(VarNamedTuple(), A(2.0), vn2, zeros(3)))
            @test vnt2[vn2] == A(2.0)
            merged = @inferred(merge(vnt1, vnt2))
            expected_merge = templated_setindex!!(VarNamedTuple(), A(2.0), vn2, zeros(3))
            @test merged == expected_merge
            @test only(keys(merged)) == vn2
            @test merge(vnt1, vnt2)[vn2] == A(2.0)
        end

        @testset "whole value and values set inside it" begin
            whole = VarNamedTuple(; x=[1.0, 2.0], t=(1, 2.0), r=(a=1.0, b=2.0))
            for (vn, template) in (
                (@varname(x[1]), [1.0, 2.0]),
                (@varname(t[1]), (1, 2.0)),
                (@varname(r.a), (a=1.0, b=2.0)),
            )
                part = templated_setindex!!(VarNamedTuple(), 9, vn, template)
                @test_throws "values set inside it" merge(whole, part)
                @test_throws "values set inside it" merge(part, whole)
            end
        end

        # TODO(penelopeysm): This set of tests fails. The reason is because later on we
        # have a VarName that looks like d[1, 1][14, 13], i.e., d must be a matrix of
        # matrices. So we have to provide that as the structure for d (via `f`). However,
        # when you try to set `d[1, 3:4]` to `["1", "1"]` BangBang.setindex!! errors.
        # https://github.com/JuliaFolds2/BangBang.jl/issues/44
        #
        # I honestly think this is so pathological that it's not worth worrying about too
        # much for now in DPPL. If someone complains about it, we can probably just honestly
        # say that it's an upstream issue.
        #
        # Of course, I would like to fix it in BangBang, but time and energy, blah blah.
        #= 
        d = (; d=fill(randn(20, 20), 4, 4))
        f = (; a=[(; b=(; c=fill(d, 4, 2)))])
        vnt1 = VarNamedTuple()
        vnt1 = templated_setindex!!(vnt1, ["1", "1"], @varname(f.a[1].b.c[2, 2].d[1, 3:4]), f)
        vnt2 = templated_setindex!!(vnt2, ["2", "2"], @varname(f.a[1].b.c[2, 2].d[1, 3:4]), f)
        expected_merge = setindex!!(
            expected_merge, ["2", "2"], @varname(f.a[1].b.c[2, 2].d[1, 3:4])
        )
        vnt1 = setindex!!(vnt1, :1, @varname(f.a[1].b.c[3, 2].d[1, 1][14, 13]))
        vnt2 = setindex!!(vnt2, :2, @varname(f.a[1].b.c[4, 2].d[1, 1][14, 13]))
        expected_merge = setindex!!(
            expected_merge, :1, @varname(f.a[1].b.c[3, 2].d[1, 1][14, 13])
        )
        expected_merge = setindex!!(
            expected_merge, :2, @varname(f.a[1].b.c[4, 2].d[1, 1][14, 13])
        )
        @test merge(vnt1, vnt2) == expected_merge
        test_invariants(vnt1)
        test_invariants(vnt2)
        =#
    end

    @testset "merging PartialArrays with different axes" begin
        @testset "mixed growable and templated storage (#1481)" begin
            growable = setindex!!(VarNamedTuple(), "left", @varname(x[1, 2]))
            templated = templated_setindex!!(
                VarNamedTuple(), "right", @varname(x[2, 1]), Matrix{String}(undef, 2, 2)
            )
            original_growable, original_templated = copy(growable), copy(templated)
            expected = setindex!!(copy(templated), "left", @varname(x[1, 2]))
            @test @inferred(merge(growable, templated)) == expected
            @test @inferred(merge(templated, growable)) == expected
            @test isequal(growable, original_growable)
            @test isequal(templated, original_templated)

            templated = setindex!!(templated, "overlap", @varname(x[1, 2]))
            @test merge(growable, templated)[@varname(x[1, 2])] == "overlap"
            @test merge(templated, growable)[@varname(x[1, 2])] == "left"

            growable = setindex!!(VarNamedTuple(), 1.0, @varname(x[3]))
            templated = templated_setindex!!(VarNamedTuple(), 2.0, @varname(x[1]), zeros(2))
            expected = setindex!!(copy(growable), 2.0, @varname(x[1]))
            @test @inferred(merge(growable, templated)) == expected
            @test @inferred(merge(templated, growable)) == expected

            for template in (zeros(2), zeros(1, 1), OA.OffsetArray(zeros(2, 2), 0:1, 0:1))
                growable = setindex!!(VarNamedTuple(), 1.0, @varname(x[2, 2]))
                templated = templated_setindex!!(
                    VarNamedTuple(), 2.0, @varname(x[1]), template
                )
                @test_throws ArgumentError merge(growable, templated)
                @test_throws ArgumentError merge(templated, growable)
            end
        end

        @testset "different vector lengths" begin
            vnt1 = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(1))
            vnt2 = templated_setindex!!(VarNamedTuple(), 2.0, @varname(x[1]), zeros(2))
            vnt2 = setindex!!(vnt2, 3.0, @varname(x[2]))
            @test @inferred(merge(vnt1, vnt2)) == vnt2

            expected = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2))
            expected = setindex!!(expected, 3.0, @varname(x[2]))
            @test @inferred(merge(vnt2, vnt1)) == expected

            bits1 = templated_setindex!!(VarNamedTuple(), false, @varname(x[1]), falses(1))
            bits2 = templated_setindex!!(VarNamedTuple(), true, @varname(x[1]), falses(2))
            bits2 = setindex!!(bits2, true, @varname(x[2]))
            @test @inferred(merge(bits1, bits2)) == bits2

            dims1 = templated_setindex!!(
                VarNamedTuple(), 1.0, @varname(x[1]), DD.DimArray(zeros(1), (DD.X,))
            )
            dims2 = templated_setindex!!(
                VarNamedTuple(), 2.0, @varname(x[1]), DD.DimArray(zeros(2), (DD.X,))
            )
            dims2 = setindex!!(dims2, 3.0, @varname(x[2]))
            merged_dims = @inferred merge(dims2, dims1)
            @test merged_dims[@varname(x[1])] == 1.0
            @test merged_dims[@varname(x[2])] == 3.0
            @test typeof(merged_dims.data.x.data) === typeof(dims2.data.x.data)

            coordinates1 = templated_setindex!!(
                VarNamedTuple(),
                1.0,
                @varname(x[1]),
                DD.DimArray(zeros(2), (DD.X([10, 20]),)),
            )
            coordinates2 = templated_setindex!!(
                VarNamedTuple(),
                2.0,
                @varname(x[1]),
                DD.DimArray(zeros(3), (DD.X([10, 20, 30]),)),
            )
            coordinates2 = setindex!!(coordinates2, 3.0, @varname(x[3]))
            merged_coordinates = @inferred merge(coordinates2, coordinates1)
            @test merged_coordinates[@varname(x[1])] == 1.0
            @test merged_coordinates[@varname(x[3])] == 3.0
            @test DD.dims(merged_coordinates.data.x.data) == (DD.X([10, 20, 30]),)

            incompatible_coordinates = templated_setindex!!(
                VarNamedTuple(),
                1.0,
                @varname(x[1]),
                DD.DimArray(zeros(2), (DD.X([20, 30]),)),
            )
            @test_throws ArgumentError merge(coordinates2, incompatible_coordinates)

            meters = PartialArray(
                TaggedVector{:meters}([1.0]), TaggedVector{:meters}([true])
            )
            seconds = PartialArray(
                TaggedVector{:seconds}([2.0, 3.0]), TaggedVector{:seconds}([true, true])
            )
            @test_throws ArgumentError merge(seconds, meters)
        end

        @testset "different dimensions" begin
            vnt1 = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(1))
            vnt2 = templated_setindex!!(VarNamedTuple(), 2.0, @varname(x[1]), zeros(1, 1))
            @test_throws ArgumentError merge(vnt1, vnt2)
        end

        @testset "different axis origins" begin
            vnt1 = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(1))
            vnt2 = templated_setindex!!(
                VarNamedTuple(), 2.0, @varname(x[0]), OA.OffsetArray(zeros(1), 0:0)
            )
            @test_throws ArgumentError merge(vnt1, vnt2)
        end
    end

    @testset "_setindex_optic!! with MustNotOverwrite" begin
        function test_must_not_overwrite(vnt, value, vn, template)
            # Avoid mutating
            vnt = deepcopy(vnt)
            # Check that calling `_setindex_optic!!` with `MustNotOverwrite` errors if the
            # variable already exists, and that it works if it doesn't.
            @test_throws MustNotOverwriteError templated_setindex_no_overwrite!!(
                vnt, value, vn, template
            )
            @inferred(templated_setindex!!(vnt, value, vn, template))
            return nothing
        end

        @testset "same variable" begin
            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x), NoTemplate())
            test_must_not_overwrite(vnt, 2.0, @varname(x), NoTemplate())

            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x.a), NoTemplate())
            test_must_not_overwrite(vnt, 2.0, @varname(x.a), NoTemplate())

            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2))
            test_must_not_overwrite(vnt, 2.0, @varname(x[1]), zeros(2))

            # Different indices, but the same slot
            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2, 2))
            test_must_not_overwrite(vnt, 2.0, @varname(x[1, 1]), zeros(2, 2))
        end

        @testset "setting a superset of an old variable" begin
            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x.a), NoTemplate())
            test_must_not_overwrite(vnt, 2.0, @varname(x), NoTemplate())

            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2))
            test_must_not_overwrite(vnt, 2.0, @varname(x), zeros(2))

            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2))
            test_must_not_overwrite(vnt, [2.0, 3.0], @varname(x[1:2]), zeros(2))

            vnt = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), zeros(2))
            test_must_not_overwrite(vnt, [2.0, 3.0], @varname(x[:]), zeros(2))
        end

        @testset "setting a subset of an old variable" begin
            vnt = templated_setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x), zeros(2))
            test_must_not_overwrite(vnt, 2.0, @varname(x[1]), zeros(2))

            vnt = templated_setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x), zeros(2))
            test_must_not_overwrite(vnt, 2.0, @varname(x[end]), zeros(2))

            vnt = templated_setindex!!(VarNamedTuple(), [1.0, 2.0], @varname(x), zeros(2))
            test_must_not_overwrite(vnt, [1.0, 2.0], @varname(x[1:2]), zeros(2))

            vnt = templated_setindex!!(
                VarNamedTuple(), [1.0, 2.0], @varname(x[1, :]), zeros(2, 2)
            )
            test_must_not_overwrite(vnt, [1.0, 2.0], @varname(x[:, 1]), zeros(2, 2))

            vnt = templated_setindex!!(
                VarNamedTuple(), [1.0, 2.0], @varname(x.a), (; a=zeros(2))
            )
            test_must_not_overwrite(vnt, [1.0, 2.0], @varname(x.a[1:2]), (; a=zeros(2)))

            vnt = templated_setindex!!(
                VarNamedTuple(), [1.0, 2.0], @varname(x.a), (; a=zeros(2))
            )
            test_must_not_overwrite(vnt, 2.0, @varname(x.a[1]), (; a=zeros(2)))

            vnt = templated_setindex!!(
                VarNamedTuple(), [1.0, 2.0], @varname(x.a), (; a=zeros(2))
            )
            test_must_not_overwrite(vnt, 2.0, @varname(x.a[end]), (; a=zeros(2)))

            vnt = templated_setindex!!(
                VarNamedTuple(), (; a=1.0), @varname(x), NoTemplate()
            )
            test_must_not_overwrite(vnt, 2.0, @varname(x.a), NoTemplate())
        end

        @testset "different sub-indices of the same slice" begin
            # Setting different sub-indices of the same slice should NOT error.
            # This is the bug from issue #1321.
            x = zeros(2)
            vnt = templated_setindex_no_overwrite!!(
                VarNamedTuple(), 1.0, @varname(x[1:2][1]), x
            )
            vnt = templated_setindex_no_overwrite!!(vnt, 2.0, @varname(x[1:2][2]), x)
            @test vnt[@varname(x)] == [1.0, 2.0]

            # But setting the SAME sub-index twice should still error.
            vnt2 = templated_setindex_no_overwrite!!(
                VarNamedTuple(), 1.0, @varname(x[1:2][1]), x
            )
            test_must_not_overwrite(vnt2, 2.0, @varname(x[1:2][1]), x)

            # Also test with a larger array and different slices.
            y = zeros(4)
            vnt3 = templated_setindex_no_overwrite!!(
                VarNamedTuple(), 1.0, @varname(y[1:3][1]), y
            )
            vnt3 = templated_setindex_no_overwrite!!(vnt3, 2.0, @varname(y[1:3][2]), y)
            test_must_not_overwrite(vnt3, [3.0, 4.0], @varname(y[1:3][2:3]), y)
            vnt3 = templated_setindex_no_overwrite!!(vnt3, 3.0, @varname(y[1:3][3]), y)
            @test vnt3[@varname(y[1:3])] == [1.0, 2.0, 3.0]
            # Setting an already-set sub-index, or slice, should error.
            test_must_not_overwrite(vnt3, 4.0, @varname(y[1:3][2]), y)
            test_must_not_overwrite(vnt3, [4.0, 5.0], @varname(y[2:3][1:2]), y)

            # Also try with indices of different slices
            z = zeros(3)
            vnt4 = templated_setindex_no_overwrite!!(
                VarNamedTuple(), [1.0, 2.0], @varname(z[1:2]), z
            )
            test_must_not_overwrite(vnt4, 3.0, @varname(z[2:3][1]), z)
            # but you can set it if it's not overlapping
            templated_setindex_no_overwrite!!(vnt4, 3.0, @varname(z[2:3][2]), z)
        end
    end

    @testset "subset" begin
        vnt = VarNamedTuple()
        vnt = setindex!!(vnt, 1.0, @varname(a))
        vnt = setindex!!(vnt, [1, 2, 3], @varname(b))
        vnt = setindex!!(vnt, [10], @varname(c.x.y))
        d = randn(3)
        vnt = templated_setindex!!(vnt, :1, @varname(d[1]), d)
        vnt = setindex!!(vnt, :2, @varname(d[2]))
        vnt = setindex!!(vnt, :3, @varname(d[3]))
        e = (; f=fill((; g=(; h=fill((; i=0.0), 2, 4, 1))), 3, 3))
        vnt = templated_setindex!!(vnt, 2.0, @varname(e.f[3, 3].g.h[2, 4, 1].i), e)
        p = fill(zeros(4, 5, 14), 2, 2)
        vnt = templated_setindex!!(
            vnt, SizedThing((3, 1, 4)), @varname(p[2, 1][2:4, 5:5, 11:14]), p
        )
        test_invariants(vnt)

        # TODO(mhauru) I'm a bit saddened by the lack of type stability for subset: It's
        # return type always infers as VarNamedTuple. Improving this would require a
        # different implementation of subset.
        @test subset(vnt, VarName[]) == VarNamedTuple()
        @test subset(vnt, (@varname(z),)) == VarNamedTuple()
        @test subset(vnt, (@varname(d[4]),)) == VarNamedTuple()
        @test subset(vnt, (@varname(d[1, 1]),)) == VarNamedTuple()
        @test subset(vnt, [@varname(a)]) == VarNamedTuple(; a=1.0)
        begin
            # These are a bit annoying to write out as we need to build the expected output
            # manually
            expected_vnt = setindex!!(VarNamedTuple(), [1, 2, 3], @varname(b))
            expected_vnt = templated_setindex!!(expected_vnt, :1, @varname(d[1]), randn(3))
            @test subset(vnt, [@varname(b), @varname(d[1])]) == expected_vnt
        end
        begin
            expected_vnt = templated_setindex!!(
                VarNamedTuple(), :2, @varname(d[2]), randn(3)
            )
            expected_vnt = setindex!!(expected_vnt, :3, @varname(d[3]))
            @test subset(vnt, [@varname(d[2:3])]) == expected_vnt
        end
        # For this one, we can't test exact equality because in the former case we
        # constructed a PartialArray by adding individual elements of d. In the latter
        # case we constructed it directly from a vector. So the internal representation
        # is different, even though in the first case, the PartialArray has all its mask
        # elements as true (and is thus conceptually the same as a full array).
        # We can however test that the underlying values are the same when we try to extract
        # them.
        subsetted_d = subset(vnt, [@varname(d)])
        expected_d = VarNamedTuple((@varname(d) => [:1, :2, :3],))
        for vn in [
            @varname(d),
            @varname(d[1]),
            @varname(d[2]),
            @varname(d[3]),
            @varname(d[:]),
            @varname(d[1:2]),
            @varname(d[2:3])
        ]
            @test getindex(subsetted_d, vn) == getindex(expected_d, vn)
        end

        @test subset(vnt, [@varname(c.x.y)]) == VarNamedTuple((@varname(c.x.y) => [10],))
        @test subset(vnt, [@varname(c)]) == VarNamedTuple((@varname(c.x.y) => [10],))
        begin
            expected_vnt = templated_setindex!!(
                VarNamedTuple(), 2.0, @varname(e.f[3, 3].g.h[2, 4, 1].i), e
            )
            @test subset(vnt, [@varname(e.f[3, 3].g.h[2, 4, 1].i)]) == expected_vnt
        end
        begin
            expected_vnt = templated_setindex!!(
                VarNamedTuple(),
                SizedThing((3, 1, 4)),
                @varname(p[2, 1][2:4, 5:5, 11:14]),
                p,
            )
            @test subset(vnt, [@varname(p[2, 1][2:4, 5:5, 11:14])]) == expected_vnt
        end
        # Cutting the last range a bit short should mean that nothing is returned.
        @test subset(vnt, [@varname(p[2, 1][2:4, 5:5, 11:13])]) == VarNamedTuple()
    end

    @testset "keys and values" begin
        vnt = VarNamedTuple()
        @test @inferred(keys(vnt)) == VarName[]
        @test @inferred(values(vnt)) == Any[]

        vnt = setindex!!(vnt, 1.0, @varname(a))
        # TODO(mhauru) that the below passes @inferred, but any of the later ones don't.
        # We should improve type stability of keys().
        @test @inferred(keys(vnt)) == [@varname(a)]
        @test @inferred(values(vnt)) == [1.0]

        vnt = setindex!!(vnt, [1, 2, 3], @varname(b))
        @test keys(vnt) == [@varname(a), @varname(b)]
        @test values(vnt) == [1.0, [1, 2, 3]]

        vnt = setindex!!(vnt, 15, @varname(b[2]))
        @test keys(vnt) == [@varname(a), @varname(b)]
        @test values(vnt) == [1.0, [1, 15, 3]]

        vnt = setindex!!(vnt, [10], @varname(c.x.y))
        @test keys(vnt) == [@varname(a), @varname(b), @varname(c.x.y)]
        @test values(vnt) == [1.0, [1, 15, 3], [10]]

        vnt = setindex!!(vnt, -1.0, @varname(d[4]))
        @test keys(vnt) == [@varname(a), @varname(b), @varname(c.x.y), @varname(d[4])]
        @test values(vnt) == [1.0, [1, 15, 3], [10], -1.0]

        vnt = setindex!!(vnt, 2.0, @varname(e.f[3, 3].g.h[2, 4, 1].i))
        @test keys(vnt) == [
            @varname(a),
            @varname(b),
            @varname(c.x.y),
            @varname(d[4]),
            @varname(e.f[3, 3].g.h[2, 4, 1].i),
        ]
        @test values(vnt) == [1.0, [1, 15, 3], [10], -1.0, 2.0]

        vnt = setindex!!(vnt, fill(1.0, 4), @varname(j[1:4]))
        @test keys(vnt) == [
            @varname(a),
            @varname(b),
            @varname(c.x.y),
            @varname(d[4]),
            @varname(e.f[3, 3].g.h[2, 4, 1].i),
            @varname(j[1]),
            @varname(j[2]),
            @varname(j[3]),
            @varname(j[4]),
        ]
        @test values(vnt) == [1.0, [1, 15, 3], [10], -1.0, 2.0, fill(1.0, 4)...]

        vnt = setindex!!(vnt, "a", @varname(j[6]))
        @test keys(vnt) == [
            @varname(a),
            @varname(b),
            @varname(c.x.y),
            @varname(d[4]),
            @varname(e.f[3, 3].g.h[2, 4, 1].i),
            @varname(j[1]),
            @varname(j[2]),
            @varname(j[3]),
            @varname(j[4]),
            @varname(j[6]),
        ]
        @test values(vnt) == [1.0, [1, 15, 3], [10], -1.0, 2.0, fill(1.0, 4)..., "a"]

        vnt = setindex!!(vnt, 1.0, @varname(n[2].a))
        @test keys(vnt) == [
            @varname(a),
            @varname(b),
            @varname(c.x.y),
            @varname(d[4]),
            @varname(e.f[3, 3].g.h[2, 4, 1].i),
            @varname(j[1]),
            @varname(j[2]),
            @varname(j[3]),
            @varname(j[4]),
            @varname(j[6]),
            @varname(n[2].a),
        ]
        @test values(vnt) == [1.0, [1, 15, 3], [10], -1.0, 2.0, fill(1.0, 4)..., "a", 1.0]

        vnt = setindex!!(vnt, SizedThing((3, 1, 4)), @varname(o[2:4, 5:5, 11:14]))
        @test keys(vnt) == [
            @varname(a),
            @varname(b),
            @varname(c.x.y),
            @varname(d[4]),
            @varname(e.f[3, 3].g.h[2, 4, 1].i),
            @varname(j[1]),
            @varname(j[2]),
            @varname(j[3]),
            @varname(j[4]),
            @varname(j[6]),
            @varname(n[2].a),
            @varname(o[2:4, 5:5, 11:14]),
        ]
        @test values(vnt) == [
            1.0,
            [1, 15, 3],
            [10],
            -1.0,
            2.0,
            fill(1.0, 4)...,
            "a",
            1.0,
            SizedThing((3, 1, 4)),
        ]

        vnt = setindex!!(vnt, SizedThing((3, 1, 4)), @varname(p[2, 1][2:4, 5:5, 11:14]))
        @test keys(vnt) == [
            @varname(a),
            @varname(b),
            @varname(c.x.y),
            @varname(d[4]),
            @varname(e.f[3, 3].g.h[2, 4, 1].i),
            @varname(j[1]),
            @varname(j[2]),
            @varname(j[3]),
            @varname(j[4]),
            @varname(j[6]),
            @varname(n[2].a),
            @varname(o[2:4, 5:5, 11:14]),
            @varname(p[2, 1][2:4, 5:5, 11:14]),
        ]
        @test values(vnt) == [
            1.0,
            [1, 15, 3],
            [10],
            -1.0,
            2.0,
            fill(1.0, 4)...,
            "a",
            1.0,
            SizedThing((3, 1, 4)),
            SizedThing((3, 1, 4)),
        ]
        test_invariants(vnt)
    end

    @testset "length" begin
        vnt = VarNamedTuple()
        @test @inferred(length(vnt)) == 0

        vnt = setindex!!(vnt, 1.0, @varname(a))
        @test @inferred(length(vnt)) == 1

        vnt = setindex!!(vnt, [1, 2, 3], @varname(b))
        @test @inferred(length(vnt)) == 2

        vnt = setindex!!(vnt, 15, @varname(b[2]))
        @test @inferred(length(vnt)) == 2

        vnt = setindex!!(vnt, [10, 11], @varname(c.x.y))
        @test @inferred(length(vnt)) == 3

        vnt = setindex!!(vnt, -1.0, @varname(d[4]))
        @test @inferred(length(vnt)) == 4

        vnt = setindex!!(vnt, ["a", "b"], @varname(d[1:2]))
        @test @inferred(length(vnt)) == 6

        vnt = setindex!!(vnt, 2.0, @varname(e.f[3].g.h[2].i))
        vnt = setindex!!(vnt, 3.0, @varname(e.f[3].g.h[2].j))
        @test @inferred(length(vnt)) == 8

        vnt = setindex!!(vnt, SizedThing((3, 2)), @varname(x[1, 2:4, 2, 1:2, 3]))
        @test @inferred(length(vnt)) == 14

        vnt = setindex!!(vnt, SizedThing((3, 2)), @varname(x[1, 4:6, 2, 1:2, 3]))
        @test @inferred(length(vnt)) == 14

        vnt = setindex!!(vnt, [:a, :b], @varname(y[4][3][2][1:2]))
        @test @inferred(length(vnt)) == 16
        test_invariants(vnt)
    end

    @testset "empty" begin
        # test_invariants already checks that many different kinds of VarNamedTuples can be
        # emptied with empty and empty!!. What remains to check here is that
        # 1) isempty gives the expected results:
        vnt = VarNamedTuple()
        @test @inferred(isempty(vnt)) == true
        vnt = setindex!!(vnt, 1.0, @varname(a))
        @test !@inferred(DynamicPPL.VarNamedTuples._has_partial_array(typeof(vnt)))
        @test @inferred(isempty(vnt)) == false
        test_invariants(vnt)

        # Setting an empty value inside a VNT doesn't mean that the VNT is empty
        vnt = VarNamedTuple()
        vnt = templated_setindex!!(vnt, [], @varname(a[1]), zeros(1))
        @test @inferred(isempty(vnt)) == false
        test_invariants(vnt)

        # 2) empty!! keeps PartialArrays in place:
        vnt = VarNamedTuple()
        vnt = @inferred(templated_setindex!!(vnt, [1, 2, 3], @varname(a[1:3]), zeros(4)))
        vnt = @inferred(empty!!(vnt))
        @test !haskey(vnt, @varname(a[1]))
        @test !haskey(vnt, @varname(a[1:3]))
        @test !haskey(vnt, @varname(a))
        # It's an empty PartialArray now, so attempting to extract anything will fail
        @test_throws BoundsError getindex(vnt, @varname(a[1]))
        @test_throws BoundsError getindex(vnt, @varname(a[1:3]))
        @test_throws ArgumentError getindex(vnt, @varname(a))
        # but checking it explicitly, it should still be there
        @test haskey(vnt.data, :a)
        @test vnt.data.a isa PartialArray
        @test !any(vnt.data.a.mask)
        # We can set data back into it and it will reuse the same template
        vnt = @inferred(setindex!!(vnt, [1, 2, 3], @varname(a[2:4])))
        @test @inferred(getindex(vnt, @varname(a[2:4]))) == [1, 2, 3]
        @test haskey(vnt, @varname(a[2:4]))
        @test !haskey(vnt, @varname(a[1]))
        test_invariants(vnt)
    end

    @testset "densification" begin
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[1, 1])))
        @test @inferred(getindex(vnt, @varname(a.b[1].c))) == fill(1.0, (1, 1))
        test_invariants(vnt)

        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[1, 1])))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[1, 2])))
        @test @inferred(getindex(vnt, @varname(a.b[1].c))) == fill(1.0, (1, 2))
        test_invariants(vnt)

        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[1, 1])))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[2, 1])))
        @test @inferred(getindex(vnt, @varname(a.b[1].c))) == fill(1.0, (2, 1))
        test_invariants(vnt)

        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[1, 1])))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[1, 2])))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[2, 1])))
        @test_throws ArgumentError @inferred(getindex(vnt, @varname(a.b[1].c)))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[2, 2])))
        @test @inferred(getindex(vnt, @varname(a.b[1].c))) == fill(1.0, (2, 2))
        vnt = @inferred(setindex!!(vnt, 1.0, @varname(a.b[1].c[3, 3])))
        @test_throws ArgumentError @inferred(getindex(vnt, @varname(a.b[1].c)))
        test_invariants(vnt)

        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, SizedThing((2,)), @varname(x[1:2])))
        @test_throws ArgumentError @inferred(getindex(vnt, @varname(x)))
        test_invariants(vnt)
    end

    @testset "block variables" begin
        # Tests for setting and getting block variables, i.e. variables that have a non-zero
        # size in a PartialArray, but are not Arrays themselves.
        expected_err = ArgumentError("""
            A non-Array value set with a range of indices must be retrieved with the same
            range of indices.
            """)
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, SizedThing((3,)), @varname(x[2:4])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(x[2:4]))
        @test @inferred(getindex(vnt, @varname(x[2:4]))) == SizedThing((3,))
        @test !haskey(vnt, @varname(x[2:3]))
        @test_throws expected_err getindex(vnt, @varname(x[2:3]))
        @test !haskey(vnt, @varname(x[3]))
        @test_throws expected_err getindex(vnt, @varname(x[3]))
        @test !haskey(vnt, @varname(x[1]))
        @test !haskey(vnt, @varname(x[5]))
        vnt = setindex!!(vnt, 1.0, @varname(x[1]))
        vnt = setindex!!(vnt, 1.0, @varname(x[5]))
        test_invariants(vnt)
        @test haskey(vnt, @varname(x[1]))
        @test haskey(vnt, @varname(x[5]))
        @test_throws expected_err getindex(vnt, @varname(x[1:4]))
        @test_throws expected_err getindex(vnt, @varname(x[2:5]))

        # Setting any of these indices should remove the block variable x[2:4].
        @testset "index = $index" for index in (2, 3, 4, 2:3, 3:5)
            # Test setting different types of values.
            vals = if index isa Int
                (2.0,)
            else
                (fill(2.0, length(index)), SizedThing((length(index),)))
            end
            @testset "val = $val" for val in vals
                vn = @varname(x[index])
                vnt2 = copy(vnt)
                vnt2 = setindex!!(vnt2, val, vn)
                test_invariants(vnt)
                @test !haskey(vnt2, @varname(x[2:4]))
                @test_throws BoundsError getindex(vnt2, @varname(x[2:4]))
                other_index = index in (2, 2:3) ? 4 : 2
                @test !haskey(vnt2, @varname(x[other_index]))
                @test_throws BoundsError getindex(vnt2, @varname(x[other_index]))
                @test haskey(vnt2, vn)
                @test getindex(vnt2, vn) == val
                @test haskey(vnt2, @varname(x[1]))
                @test_throws BoundsError getindex(vnt2, @varname(x[1:4]))
            end
        end

        # Extra checks, mostly for type stability and to confirm that multidimensional
        # blocks work too.
        val = SizedThing((2, 2))
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, val, @varname(y.z[1:2, 1:2])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(y.z[1:2, 1:2]))
        @test @inferred(getindex(vnt, @varname(y.z[1:2, 1:2]))) == val
        @test !haskey(vnt, @varname(y.z[1, 1]))
        @test_throws expected_err getindex(vnt, @varname(y.z[1, 1]))

        vnt = @inferred(setindex!!(vnt, val, @varname(y.z[2:3, 2:3])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(y.z[2:3, 2:3]))
        @test @inferred(getindex(vnt, @varname(y.z[2:3, 2:3]))) == val
        @test !haskey(vnt, @varname(y.z[1:2, 1:2]))
        @test_throws BoundsError getindex(vnt, @varname(y.z[1:2, 1:2]))

        vnt = @inferred(setindex!!(vnt, val, @varname(y.z[4:5, 2:3])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(y.z[2:3, 2:3]))
        @test @inferred(getindex(vnt, @varname(y.z[2:3, 2:3]))) == val
        @test haskey(vnt, @varname(y.z[4:5, 2:3]))
        @test @inferred(getindex(vnt, @varname(y.z[4:5, 2:3]))) == val

        # A lot like above, but with extra indices that are not ranges.
        val = SizedThing((2, 2))
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, val, @varname(y.z[2, 1:2, 3, 1:2, 4])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(y.z[2, 1:2, 3, 1:2, 4]))
        @test @inferred(getindex(vnt, @varname(y.z[2, 1:2, 3, 1:2, 4]))) == val
        @test !haskey(vnt, @varname(y.z[2, 1, 3, 1, 4]))
        @test_throws expected_err getindex(vnt, @varname(y.z[2, 1, 3, 1, 4]))

        vnt = @inferred(setindex!!(vnt, val, @varname(y.z[2, 2:3, 3, 2:3, 4])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(y.z[2, 2:3, 3, 2:3, 4]))
        @test @inferred(getindex(vnt, @varname(y.z[2, 2:3, 3, 2:3, 4]))) == val
        @test !haskey(vnt, @varname(y.z[2, 1:2, 3, 1:2, 4]))
        @test_throws BoundsError getindex(vnt, @varname(y.z[2, 1:2, 3, 1:2, 4]))

        vnt = @inferred(setindex!!(vnt, val, @varname(y.z[3, 2:3, 3, 2:3, 4])))
        test_invariants(vnt)
        @test haskey(vnt, @varname(y.z[2, 2:3, 3, 2:3, 4]))
        @test @inferred(getindex(vnt, @varname(y.z[2, 2:3, 3, 2:3, 4]))) == val
        @test haskey(vnt, @varname(y.z[3, 2:3, 3, 2:3, 4]))
        # Type inference fails on this one for Julia versions < 1.11
        @test @inferred(getindex(vnt, @varname(y.z[3, 2:3, 3, 2:3, 4]))) == val
    end

    @testset "VarNamedTuple stored over a slice" begin
        vnt = templated_setindex!!(
            VarNamedTuple(),
            VarNamedTuple(; a=[1.0]),
            @varname(z[1:2]),
            fill(VarNamedTuple(), 3),
        )
        @test keys(vnt) == [@varname(z[1:2].a)]
        test_invariants(vnt)
    end

    @testset "map and friends" begin
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 1, @varname(a)))
        vnt = @inferred(setindex!!(vnt, [2, 2], @varname(b[1:2])))
        vnt = @inferred(setindex!!(vnt, [3.0], @varname(c.d)))
        vnt = @inferred(setindex!!(vnt, "a", @varname(e.f[3].g.h[2].i)))
        # The below can't be type stable because the element type of `h` depends on whether
        # we are setting `h[2].j` (which overwrites the earlier `h[2]`) or some other
        # `h[index].j` (which would leave both `h[2].i` and `h[index].j` in the same array).
        vnt = setindex!!(vnt, 5.0, @varname(e.f[3].g.h[2].j))
        vnt = @inferred(
            setindex!!(vnt, SizedThing((2, 2)), @varname(y.z[3, 2:3, 3, 2:3, 4]))
        )
        vnt = @inferred(
            templated_setindex!!(vnt, SizedThing((2,)), @varname(v[:]), randn(2))
        )
        vnt = @inferred(setindex!!(vnt, "", @varname(w[4][3][2, 1])))
        test_invariants(vnt)

        struct AnotherSizedThing{T<:Tuple}
            size::T
        end
        Base.size(st::AnotherSizedThing) = st.size

        call_counter = 0
        function f_val(val)
            call_counter += 1
            if val isa Int
                return val + 10
            elseif val isa AbstractVector{Int}
                return val .+ 10
            elseif val isa Float64
                return val + 1.0
            elseif val isa AbstractVector{Float64}
                return val .- 1.0
            elseif val isa String
                return string(val, "b")
            elseif val isa SizedThing
                return AnotherSizedThing(size(val))
            else
                error("Unexpected value type $(typeof(val))")
            end
        end

        f_pair(pair) = f_val(pair.second)

        val_reduction = mapreduce(pair -> pair.second, vcat, vnt; init=Any[])
        @test val_reduction == vcat(
            Any[], 1, [2, 2], [3.0], "a", 5.0, SizedThing((2, 2)), SizedThing((2,)), ""
        )
        key_reduction = mapreduce(pair -> pair.first, vcat, vnt; init=Any[])
        @test key_reduction == vcat(
            @varname(a),
            @varname(b[1]),
            @varname(b[2]),
            @varname(c.d),
            @varname(e.f[3].g.h[2].i),
            @varname(e.f[3].g.h[2].j),
            @varname(y.z[3, 2:3, 3, 2:3, 4]),
            @varname(v[:]),
            @varname(w[4][3][2, 1]),
        )

        call_counter = 0
        reduction = mapreduce(f_pair, vcat, vnt; init=Any[])
        @test reduction == vcat(
            Any[],
            11,
            [12, 12],
            [2.0],
            "ab",
            6.0,
            AnotherSizedThing((2, 2)),
            AnotherSizedThing((2,)),
            "b",
        )
        # Check that f_pair gets called exactly once per element.
        @test call_counter == length(keys(vnt))

        # TODO(mhauru) This should hopefully be type stable, but fails to be so because of
        # some complex VarNames being too much for constant propagation. See comment in
        # src/varnamedtuple.jl for more.
        call_counter = 0
        vnt_mapped = map_pairs!!(f_pair, copy(vnt))
        # Check that f_pair gets called exactly once per element.
        @test call_counter == length(keys(vnt))
        @test vnt_mapped == map_values!!(f_val, copy(vnt))
        test_invariants(vnt_mapped)
        @test @inferred(getindex(vnt_mapped, @varname(a))) == 11
        @test @inferred(getindex(vnt_mapped, @varname(b[1:2]))) == [12, 12]
        @test @inferred(getindex(vnt_mapped, @varname(c.d))) == [2.0]
        @test @inferred(getindex(vnt_mapped, @varname(e.f[3].g.h[2].i))) == "ab"
        @test @inferred(getindex(vnt_mapped, @varname(e.f[3].g.h[2].j))) == 6.0
        @test @inferred(getindex(vnt_mapped, @varname(y.z[3, 2:3, 3, 2:3, 4]))) ==
            AnotherSizedThing((2, 2))
        @test @inferred(getindex(vnt_mapped, @varname(v[:]))) == AnotherSizedThing((2,))
        @test @inferred(getindex(vnt_mapped, @varname(w[4][3][2, 1]))) == "b"

        call_counter = 0
        vnt_applied = copy(vnt)
        vnt_applied = @inferred(apply!!(f_val, vnt_applied, @varname(a)))
        @test call_counter == 1
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(a))) == 11
        @test @inferred(getindex(vnt_applied, @varname(b[1:2]))) == [2, 2]

        vnt_applied = @inferred(apply!!(f_val, vnt_applied, @varname(b[1:2])))
        # Unlike map_pairs!!, apply!! operates on the whole value at once, rather than
        # element-wise, so this is only one more call.
        @test call_counter == 2
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(a))) == 11
        @test @inferred(getindex(vnt_applied, @varname(b[1:2]))) == [12, 12]

        vnt_applied = @inferred(apply!!(f_val, vnt_applied, @varname(c.d)))
        @test call_counter == 3
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(c.d))) == [2.0]

        vnt_applied = begin
            # The @inferred fails on Julia 1.10.
            @static if VERSION < v"1.11"
                apply!!(f_val, vnt_applied, @varname(e.f[3].g.h[2].i))
            else
                @inferred(apply!!(f_val, vnt_applied, @varname(e.f[3].g.h[2].i)))
            end
        end
        @test call_counter == 4
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(e.f[3].g.h[2].i))) == "ab"
        @test @inferred(getindex(vnt_applied, @varname(e.f[3].g.h[2].j))) == 5.0

        vnt_applied = begin
            # The @inferred fails on Julia 1.10.
            @static if VERSION < v"1.11"
                apply!!(f_val, vnt_applied, @varname(e.f[3].g.h[2].j))
            else
                @inferred(apply!!(f_val, vnt_applied, @varname(e.f[3].g.h[2].j)))
            end
        end
        @test call_counter == 5
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(e.f[3].g.h[2].j))) == 6.0

        # This can't be type stable because y.z might have many elements set, and we can't
        # know at compile time that this sets the only one, thus allowing the element type
        # to be AnotherSizedThing.
        vnt_applied = apply!!(f_val, vnt_applied, @varname(y.z[3, 2:3, 3, 2:3, 4]))
        @test call_counter == 6
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(y.z[3, 2:3, 3, 2:3, 4]))) ==
            AnotherSizedThing((2, 2))

        vnt_applied = apply!!(f_val, vnt_applied, @varname(v[:]))
        @test call_counter == 7
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(v[:]))) == AnotherSizedThing((2,))

        vnt_applied = @inferred(apply!!(f_val, vnt_applied, @varname(w[4][3][2, 1])))
        @test call_counter == 8
        test_invariants(vnt_applied)
        @test @inferred(getindex(vnt_applied, @varname(w[4][3][2, 1]))) == "b"

        # map a function that maps every key => value pair to key => key.
        # For this, use a simpler VarNamedTuple, because block variables don't work with
        # this mapping function. It also allows us to check type stability.
        vnt = VarNamedTuple()
        vnt = @inferred(setindex!!(vnt, 1, @varname(a)))
        vnt = @inferred(setindex!!(vnt, 2, @varname(b[2])))
        vnt = @inferred(setindex!!(vnt, [3.0], @varname(c.d)))
        vnt = @inferred(setindex!!(vnt, :oi, @varname(y.z[3, 2, 3, 2, 4])))
        vnt = @inferred(setindex!!(vnt, "", @varname(w[4][2, 1])))

        get_key(pair) = pair.first
        vnt_key_mapped = @inferred(map_pairs!!(get_key, copy(vnt)))
        vnt_key_mapped_expected = VarNamedTuple()
        for k in keys(vnt)
            vnt_key_mapped_expected = setindex!!(vnt_key_mapped_expected, k, k)
        end
        @test vnt_key_mapped == vnt_key_mapped_expected
    end

    @testset "Conversion to NamedTuple" begin
        @testset "type stability when it works" begin
            vnt = DynamicPPL.VarNamedTuple()
            @test @inferred(NamedTuple(vnt)) == NamedTuple()
            vnt = setindex!!(vnt, 1.0, @varname(a))
            @test @inferred(NamedTuple(vnt)) == (a=1.0,)
            vnt = setindex!!(vnt, [1, 2, 3], @varname(b))
            @test @inferred(NamedTuple(vnt)) == (a=1.0, b=[1, 2, 3])
            vnt = setindex!!(vnt, "wut", @varname(b[2]))
            @test @inferred(NamedTuple(vnt)) == (a=1.0, b=[1, "wut", 3])
        end

        @testset "invalid VarNames" begin
            vnt = DynamicPPL.VarNamedTuple()
            vnt = setindex!!(vnt, 1.0, @varname(a[1]))
            @test_throws ArgumentError NamedTuple(vnt)

            vnt = DynamicPPL.VarNamedTuple()
            vnt = setindex!!(vnt, 1.0, @varname(a.b))
            @test_throws ArgumentError NamedTuple(vnt)
        end
    end

    @testset "@vnt macro" begin
        @testset "no templates" begin
            vnt = @vnt begin
                a := 1.0
                b := [1, 15, 3]
                c.x.y := [10]
            end
            expected_vnt = VarNamedTuple()
            expected_vnt = setindex!!(expected_vnt, 1.0, @varname(a))
            expected_vnt = setindex!!(expected_vnt, [1, 15, 3], @varname(b))
            expected_vnt = setindex!!(expected_vnt, [10], @varname(c.x.y))
            @test vnt == expected_vnt
        end

        @testset "rhs values outside of vnt block" begin
            a = 1.0
            b = [1, 15, 3]
            cxy = [10]
            vnt = @vnt begin
                a := a
                b := b
                c.x.y := cxy
            end
            expected_vnt = VarNamedTuple()
            expected_vnt = setindex!!(expected_vnt, 1.0, @varname(a))
            expected_vnt = setindex!!(expected_vnt, [1, 15, 3], @varname(b))
            expected_vnt = setindex!!(expected_vnt, [10], @varname(c.x.y))
            @test vnt == expected_vnt
        end

        @testset "templates as top-level symbols" begin
            a = zeros(2, 2)
            vnt = @vnt begin
                @template a
                a[1] := 1.0
            end
            expected_vnt = VarNamedTuple()
            expected_vnt = templated_setindex!!(expected_vnt, 1.0, @varname(a[1]), a)
            @test vnt == expected_vnt
        end

        @testset "scoping of templates" begin
            a = zeros(2, 2)  # This should be ignored
            vnt = begin
                a = zeros(3)
                @vnt begin
                    @template a
                    a[1] := 1.0
                end
            end
            expected_vnt = VarNamedTuple()
            expected_vnt = templated_setindex!!(expected_vnt, 1.0, @varname(a[1]), zeros(3))
            @test vnt == expected_vnt
        end

        @testset "templates with assignment" begin
            a = zeros(3)
            vnt = @vnt begin
                @template b = a
                b[1] := 2.0
            end
            expected_vnt = VarNamedTuple()
            expected_vnt = templated_setindex!!(expected_vnt, 2.0, @varname(b[1]), a)
            @test vnt == expected_vnt
        end

        @testset "templates with expr" begin
            evalcount = Ref(0)
            function make_template()
                evalcount[] += 1
                return zeros(4)
            end
            vnt = @vnt begin
                @template c = make_template()
                c[1] := 1.0
                c[2] := 2.0
            end
            # Check that the template expression is only evaluated once.
            @test evalcount[] == 1

            expected_vnt = VarNamedTuple()
            expected_vnt = templated_setindex!!(expected_vnt, 1.0, @varname(c[1]), zeros(4))
            expected_vnt = templated_setindex!!(expected_vnt, 2.0, @varname(c[2]), zeros(4))
            @test vnt == expected_vnt
        end

        @testset "type templates" begin
            vnt = @vnt begin
                @template y = AbstractPPL.of(Array, 3)
                y[2] := 1.0
            end
            expected = templated_setindex!!(VarNamedTuple(), 1.0, @varname(y[2]), zeros(3))
            @test vnt == expected
        end
    end

    @testset "densify!!" begin
        vnt = @vnt begin
            @template x = zeros(2)
            x[1] := 1.0
            x[2] := 2.0
        end
        @test densify!!(vnt) == VarNamedTuple(; x=[1.0, 2.0])

        # Nested
        vnt = @vnt begin
            @template x = fill(zeros(2), 2)
            x[1][1] := 1.0
            x[2][1] := 2.0
            x[1][2] := 3.0
            x[2][2] := 4.0
        end
        @test densify!!(vnt) == VarNamedTuple(; x=[[1.0, 3.0], [2.0, 4.0]])

        # Check that it's type stable when there are no PAs.
        vnt = @vnt begin
            x := [1.0, 2.0]
            y := 3.0
            z := "a"
        end
        @test @inferred(densify!!(vnt)) == vnt

        # Check that it doesn't densify GrowableArrays (and that failing to do so is type
        # stable).
        vnt = @vnt begin
            x[1] := 1.0
            x[2] := 2.0
        end
        @test @inferred(densify!!(vnt)) == vnt

        # Check that it doesn't densify PAs that have VNTs. Note that this is not type
        # stable because it needs to recurse into the VNT to determine whether the VNT
        # itself has PAs that need to be densified.
        vnt = @vnt begin
            @template x = zeros(2)
            x[1].a := 1.0
            x[2].b := 2.0
        end
        @test densify!!(vnt) == vnt

        # Check that densify!! recurses into VNTs inside PAs (VNT -> PA -> VNT -> PA)
        vnt = @vnt begin
            @template x = fill((; y=zeros(2)), 1)
            x[1].y[1] := 1.0
            x[1].y[2] := 2.0
        end
        result = densify!!(vnt)
        # Outer PA (holding VNTs) should remain a PartialArray
        @test result.data.x isa PartialArray
        # Inner PA (holding Floats, fully filled) should be densified to a plain Vector
        @test result.data.x[1].data.y == [1.0, 2.0]
        @test !(result.data.x[1].data.y isa PartialArray)

        # Check that it doesn't densify PAs that have ALBs.
        # Note: this isn't type stable because it must recurse into each element of the PA
        # to check for densification opportunities.
        # This might seem silly, because neither Float64 and ALBs can be densified. The
        # problem here is that `eltype(pa.data)` (a mixture of Float64 and ALBs) is not
        # Union{Float64,ALB}, but rather just Any. Because of that, the compiler can't
        # statically determine that there aren't any e.g. VNTs that might themselves contain
        # PAs that need to be densified.
        vnt = @vnt begin
            @template x = zeros(3)
            x[1] := 1.0
            x[2:3] := SizedThing((2,))
        end
        @test densify!!(vnt) == vnt

        # Check with ComponentArrays
        x = CA.ComponentArray(; a=0.0, b=0.0)
        vnt = @vnt begin
            @template x
            x.a := 1.0
            x.b := 2.0
        end
        @test densify!!(vnt) == VarNamedTuple(; x=CA.ComponentArray(; a=1.0, b=2.0))
    end

    @testset "skeleton" begin
        function test_skeleton(orig_vnt, expected_skeleton)
            @test (@inferred skeleton(orig_vnt)) == expected_skeleton
            skel = skeleton(orig_vnt)
            # Check roundtrip reconstruction
            new_vnt = VarNamedTuple()
            for (vn, val) in pairs(orig_vnt)
                top_sym = AbstractPPL.getsym(vn)
                template = get(skel.data, top_sym, DynamicPPL.NoTemplate())
                new_vnt = DynamicPPL.templated_setindex!!(new_vnt, val, vn, template)
            end
            @test new_vnt == orig_vnt
        end

        # Empty
        v0 = VarNamedTuple()
        v0s = VarNamedTuple()
        test_skeleton(v0, v0s)

        # VNT
        v1 = @vnt begin
            y := 2.0
        end
        v1s = VarNamedTuple()
        test_skeleton(v1, v1s)

        # VNT -> VNT -> VNT -> ... but only VNTs
        v2 = @vnt begin
            y := 2.0
            z.a := 3.0
            a.b.c.d.e.f := [1.0, 2.0, 3.0]
            c := "string"
        end
        v2s = VarNamedTuple()
        test_skeleton(v2, v2s)

        # VNT -> PA[Float]
        v3 = @vnt begin
            @template x = zeros(2)
            x[1] := 1.0
        end
        v3s = VarNamedTuple(; x=fill(nothing, 2))
        test_skeleton(v3, v3s)

        # VNT -> VNT -> PA
        v4 = @vnt begin
            @template x = (; y=zeros(2))
            x.y[2] := 2.0
        end
        v4s = VarNamedTuple(; x=VarNamedTuple(; y=fill(nothing, 2)))
        test_skeleton(v4, v4s)

        # VNT -> PA -> VNT
        v5 = @vnt begin
            @template x = zeros(2)
            x[1].y := 2.0
        end
        v5s = VarNamedTuple(; x=fill(nothing, 2))
        test_skeleton(v5, v5s)

        # VNT -> PA -> VNT -> VNT
        v6 = @vnt begin
            @template x = fill((; y=3.0), 2)
            x[1].y.z := "wut"
        end
        v6s = VarNamedTuple(; x=fill(nothing, 2))
        test_skeleton(v6, v6s)

        # VNT -> PA -> PA
        v7 = @vnt begin
            @template x = [zeros(1), zeros(2)]
            x[1][1] := 1.0
            x[2][2] := 2.0
        end
        v7s = VarNamedTuple(; x=[[nothing], [nothing, nothing]])
        test_skeleton(v7, v7s)

        # VNT -> PA -> VNT -> PA
        v8 = @vnt begin
            @template x = fill((; y=zeros(2)), 3)
            x[3].y[2] := 2.0
        end
        v8s = VarNamedTuple(; x=fill(VarNamedTuple(; y=fill(nothing, 2)), 3))
        test_skeleton(v8, v8s)

        # VNT -> PA[Any]
        v9 = @vnt begin
            @template x = zeros(3)
            x[1] := 1.0
            x[2] := "wut"
        end
        v9s = VarNamedTuple(; x=fill(nothing, 3))
        test_skeleton(v9, v9s)

        # VNT -> PA with some entries needing to recurse
        v10 = @vnt begin
            @template x = fill((; y=zeros(2)), 3)
            x[3].y[2] := 2.0
            x[1] := 1.0
        end
        v10s = VarNamedTuple(; x=[nothing, nothing, VarNamedTuple(; y=fill(nothing, 2))])
        test_skeleton(v10, v10s)

        # VNT -> PA with different types of arrays
        v11 = @vnt begin
            @template x = OA.OffsetArray(zeros(3), -4:-2)
            x[-2] := 2.0
        end
        v11s = VarNamedTuple(; x=OA.OffsetArray(fill(nothing, 3), -4:-2))
        test_skeleton(v11, v11s)

        v12 = @vnt begin
            @template x = DD.DimArray(zeros(2, 3), (:a, :b))
            x[1, 2] := 2.0
        end
        v12s = VarNamedTuple(; x=DD.DimArray(fill(nothing, 2, 3), (:a, :b)))
        test_skeleton(v12, v12s)

        v13 = @vnt begin
            @template x = CA.ComponentArray(; a=0.0, b=0.0)
            x.a := 1.0
        end
        v13s = VarNamedTuple(; x=CA.ComponentArray(; a=nothing, b=nothing))
        test_skeleton(v13, v13s)

        # VNT -> PartialTuple
        v14 = @vnt begin
            @template x = (0, 0.0)
            x[2] := 1
        end
        v14s = VarNamedTuple(; x=(nothing, nothing))
        test_skeleton(v14, v14s)

        # VNT -> PartialTuple -> PA. Not inferable: an unset element has no skeleton.
        v15 = @vnt begin
            @template x = (zeros(2), 0)
            x[1][2] := 1.0
        end
        skel = skeleton(v15)
        @test skel == VarNamedTuple(; x=(fill(nothing, 2), nothing))
        @test templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1][2]), skel.data.x) ==
            v15
    end

    @testset "tuple Index nodes" begin
        mixed = (1.0f0, big"2.0")
        for (template, vns, parent) in (
            (mixed, (@varname(x[1]), @varname(x[2])), @varname(x)),
            ((a=mixed,), (@varname(x.a[1]), @varname(x.a[2])), @varname(x.a)),
            ([mixed], (@varname(x[1][1]), @varname(x[1][2])), @varname(x[1])),
            ((mixed, 0), (@varname(x[1][1]), @varname(x[1][2])), @varname(x[1])),
        )
            partial = templated_setindex!!(VarNamedTuple(), mixed[2], vns[2], template)
            @test keys(partial) == [vns[2]]
            @test !haskey(partial, vns[1])
            @test_throws BoundsError partial[vns[1]]
            @test_throws "some elements are not set" partial[parent]
            full = templated_setindex!!(partial, mixed[1], vns[1], template)
            @test keys(full) == collect(vns)
            @test full[vns[1]] === mixed[1] && full[vns[2]] === mixed[2]
            @test full[parent] isa typeof(mixed) && isequal(full[parent], mixed)
        end

        for (value, vn) in (
            ((a=(1.0f0, 2.0),), @varname(x.a[2])),
            ([(1.0f0, 2.0)], @varname(x[1][2])),
            (((1.0f0, 2.0),), @varname(x[1][2])),
        )
            whole = VarNamedTuple(; x=value)
            @test haskey(whole, vn)
            @test whole[vn] === 2.0
        end
        whole = VarNamedTuple(; x=(1.0, 2.0))
        @test !haskey(whole, @varname(x[3]))
        @test haskey(whole, @varname(x[:]))
        @test !haskey(whole, @varname(x[1:3]))
        @test VarNamedTuple(; x=())[@varname(x[:])] == ()

        array_in_tuple = ([0.0, 0.0], 0)
        vnt = templated_setindex!!(VarNamedTuple(), 1, @varname(x[2]), array_in_tuple)
        vnt = templated_setindex!!(vnt, 2.0, @varname(x[1][end]), array_in_tuple)
        @test keys(vnt) == [@varname(x[1][2]), @varname(x[2])]
        @test vnt[@varname(x[2])] === 1
        updated = setindex!!(copy(vnt), 3.0, @varname(x[1][2]))
        @test vnt[@varname(x[1][2])] == 2.0 && updated[@varname(x[1][2])] == 3.0
        test_invariants(vnt)
        vnt = templated_setindex!!(vnt, 3.0, @varname(x[1][1]), array_in_tuple)
        @test vnt[@varname(x)] == ([3.0, 2.0], 1)
        dense = densify!!(copy(vnt))
        @test keys(dense) == [@varname(x[1]), @varname(x[2])]
        @test typeof(@inferred(copy(dense))) === typeof(dense)
        nested = @vnt begin
            @template x = ((0, 0.0), 0)
            x[1][1] := 1
            x[1][2] := 2.0
            x[2] := 3
        end
        @test nested[@varname(x)] === ((1, 2.0), 3)
        @test haskey(nested, @varname(x))
        inner_unset = @vnt begin
            @template x = ((0.0, 0.0),)
            x[1][2] := 2.0
        end
        @test !haskey(inner_unset, @varname(x))
        tuples = [array_in_tuple]
        in_array = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1][1][1]), tuples)
        in_array = templated_setindex!!(in_array, 2.0, @varname(x[1][1][2]), tuples)
        @test keys(densify!!(copy(in_array))) == [@varname(x[1][1])]
        updated = setindex!!(copy(in_array), 9.0, @varname(x[1][1][1]))
        @test in_array[@varname(x[1][1][1])] == 1.0
        for (vn, template) in (
            (@varname(x[1][1]), [([0.0],), ([0.0],)]),
            (@varname(x[1].a), [(a=[0.0],), (a=[0.0],)]),
        )
            @test keys(
                densify!!(templated_setindex!!(VarNamedTuple(), [1.0], vn, template))
            ) == [vn]
        end
        nt_pairs = [(b=[0.0],), (b=[0.0],)]
        full = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1].b[1]), nt_pairs)
        full = templated_setindex!!(full, 2.0, @varname(x[2].b[1]), nt_pairs)
        @test isconcretetype(eltype(densify!!(full)[@varname(x)]))

        set1 = templated_setindex!!(VarNamedTuple(), mixed[1], @varname(x[1]), mixed)
        set2 = templated_setindex!!(VarNamedTuple(), mixed[2], @varname(x[2]), mixed)
        both = merge(set1, set2)
        @test !haskey(set1, @varname(x)) && haskey(both, @varname(x))
        @test_throws "non-identity VarNames" NamedTuple(both)
        @test both == merge(set2, set1)
        @test isequal(both, merge(set2, set1))
        @test hash(both) == hash(merge(set2, set1))
        @test both != set1
        for value in (nothing, Some(1))
            vnt = templated_setindex!!(set1, value, @varname(x[2]), mixed)
            @test vnt[@varname(x[2])] === merge(vnt, vnt)[@varname(x[2])] === value
        end
        array = templated_setindex!!(VarNamedTuple(), 5.0, @varname(x[2]), zeros(2))
        @test_throws "Cannot merge tuple and array nodes" merge(both, array)
        @test_throws "Cannot merge tuple and array nodes" merge(array, both)
        # Merging writes into neither input, and the later argument wins a nested overlap.
        vector_first = ([0.0, 0.0], 0.0)
        a = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1][1]), vector_first)
        b = templated_setindex!!(VarNamedTuple(), 2.0, @varname(x[1][2]), vector_first)
        @test merge(a, b)[@varname(x[1])] == [1.0, 2.0]
        @test keys(a) == [@varname(x[1][1])] && keys(b) == [@varname(x[1][2])]
        newer = templated_setindex!!(VarNamedTuple(), big"3.0", @varname(x[2]), mixed)
        @test isequal(merge(both, newer)[@varname(x)], (1.0f0, big"3.0"))

        @test isequal(map_values!!(v -> 2v, copy(both))[@varname(x)], (2.0f0, big"4.0"))
        @test map_pairs!!(p -> string(p.first), set2)[@varname(x[2])] == "x[2]"
        @test mapreduce(p -> p.second, +, both; init=0) == 3
        @test keys(densify!!(both)) == [@varname(x[1]), @varname(x[2])]
        @test empty!!(copy(both)) == VarNamedTuple()
        @test_throws "Cannot index a tuple with `x[1:2]`" haskey(both, @varname(x[1:2]))
        @test_throws "Cannot index a tuple with `x[1:2]`" both[@varname(x[1:2])]
        @test_throws "2-element PartialTuple" setindex!!(both, 3.0, @varname(x[3]))
        @test templated_setindex!!(VarNamedTuple(), 2.0, @varname(x[end]), mixed) ==
            templated_setindex!!(VarNamedTuple(), 2.0, @varname(x[2]), mixed)
        @test_throws MustNotOverwriteError templated_setindex_no_overwrite!!(
            both, 1.0f0, @varname(x[1]), mixed
        )
        @test_throws "a single integer" templated_setindex!!(
            VarNamedTuple(), [1.0, 2.0], @varname(x[1:2]), (0.0, 0.0)
        )
        @test sprint(show, MIME"text/plain"(), set2) == """
            VarNamedTuple
            └─ x => PartialTuple length=2
                    └─ (2,) => 2.0"""
    end
end

@testset "binding templates from storage" begin
    pa = templated_setindex!!(VarNamedTuple(), 1.0f0, @varname(x[2]), zeros(Float32, 3))
    @test AbstractPPL.of(VarNamedTuple(; a=pa, b=1.0)) ==
        AbstractPPL.of((a=(x=zeros(Float32, 3),), b=1.0))
    @test_throws "`a.x` of type String" AbstractPPL.of(
        VarNamedTuple(; a=VarNamedTuple(; x="a"))
    )
    @test_throws "would widen it to Float64" AbstractPPL.of(VarNamedTuple(; x=1//2))
    tuple_node = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1]), (0.0, 0.0))
    @test_throws "`x` of type" AbstractPPL.of(tuple_node)
end

@testset "delete!!, overlaps, covers and partial merges" begin
    whole = VarNamedTuple(; x=[1.0, 2.0, 3.0], t=(1, 2.0), r=(a=1.0, b=2.0))
    partial = templated_setindex!!(VarNamedTuple(), 9.0, @varname(x[2]), zeros(3))
    tuple_part = templated_setindex!!(VarNamedTuple(), 9, @varname(t[1]), (0, 0.0))
    matrix_part = templated_setindex!!(VarNamedTuple(), 1.0, @varname(x[1, 1]), zeros(2, 2))
    @test_throws "indexed with 2 and 1 dimensions" merge(
        matrix_part, setindex!!(VarNamedTuple(), 9.0, @varname(x[1]))
    )
    @test_throws "different axes; set values within the axes" merge(
        matrix_part, setindex!!(VarNamedTuple(), 9.0, @varname(x[3, 1]))
    )

    deleted = DynamicPPL.BangBang.delete!!(whole, @varname(x[2]))
    @test !haskey(deleted, @varname(x[2])) && deleted[@varname(x[3])] == 3.0
    @test whole[@varname(x)] == [1.0, 2.0, 3.0]
    @test deleted[@varname(t)] == (1, 2.0)
    @test !haskey(DynamicPPL.BangBang.delete!!(whole, @varname(t[1])), @varname(t[1]))
    @test !haskey(DynamicPPL.BangBang.delete!!(whole, @varname(r.a)), @varname(r.a))
    @test DynamicPPL.BangBang.delete!!(whole, @varname(y)) == whole
    pruned = DynamicPPL.BangBang.delete!!(partial, @varname(x[2]))
    @test isempty(keys(pruned))
    # Positions outside the stored extent are absent; a malformed mask is not.
    grown = setindex!!(VarNamedTuple(), 1.0, @varname(y[1]))
    grown = setindex!!(grown, 2.0, @varname(y[2]))
    @test keys(DynamicPPL.BangBang.delete!!(grown, @varname(y[2:3]))) == [@varname(y[1])]
    mask = @varname(x[[true, true]])
    @test_throws BoundsError DynamicPPL.BangBang.delete!!(partial, mask)

    @test overlaps(partial, @varname(x)) && overlaps(partial, @varname(x[1:2]))
    @test !overlaps(partial, @varname(x[1])) && !overlaps(partial, @varname(y))
    @test overlaps(whole, @varname(x[5])) && overlaps(whole, @varname(r.a))
    @test overlaps(tuple_part, @varname(t[1])) && !overlaps(tuple_part, @varname(t[3]))
    # A stored empty record is a value, as for `haskey`; an index is not a field.
    @test overlaps(VarNamedTuple(; x=VarNamedTuple()), @varname(x))
    @test !overlaps(setindex!!(VarNamedTuple(), 1.0, @varname(x.a)), @varname(x[1]))
    @test !overlaps(setindex!!(VarNamedTuple(), 1.0, @varname(x[1])), @varname(x.a))
    # A range reaches growable storage where it lies within the extent bound so far.
    grown = setindex!!(VarNamedTuple(), 1.0, @varname(y[2]))
    @test overlaps(grown, @varname(y[2:3])) && !overlaps(grown, @varname(y[3:4]))
    @test !overlaps(grown, @varname(y[3]))
    @test_throws "without a template" overlaps(grown, @varname(y[end]))
    component = @vnt begin
        @template x = CA.ComponentArray(; a=0.0, b=[0.0, 0.0])
        x.b[2] := 2.0
    end
    @test overlaps(component, @varname(x.b)) && !overlaps(component, @varname(x.a))
    @test overlaps(component, @varname(x[2:3])) && !overlaps(component, @varname(x[1:2]))
    @test covers(component, @varname(x[3])) && !covers(component, @varname(x[2:3]))
    @test covers(component, @varname(x.b[2])) && !covers(component, @varname(x.b))
    dims = @vnt begin
        @template x = DD.DimArray(zeros(2), (DD.X,))
        x[2] := 2.0
    end
    @test overlaps(dims, @varname(x[DD.X(2)])) && !overlaps(dims, @varname(x[DD.X(1)]))
    @test covers(dims, @varname(x[DD.X(2)])) && !covers(dims, @varname(x[DD.X(1)]))
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end
