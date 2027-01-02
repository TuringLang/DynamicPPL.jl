module DynamicPPLInputProvenanceExtTests

using DynamicPPL
using ForwardDiff: ForwardDiff
using Distributions: Categorical, MvNormal, Normal, Poisson
using LinearAlgebra: I
using SparseArrays: AbstractSparseMatrixCSC, nnz, sparse, sparsevec, spzeros
using Test: @test, @test_logs, @testset

@testset "input provenance warning" begin
    @model function derived_observation(y; sigma=1.0)
        m ~ Normal(0, sigma)
        v = exp(y) + sigma
        return v ~ Normal(m, sigma)
    end
    @test_logs (:warn, r"v.*derived from a model input.*classified as latent") check_model(
        derived_observation(1.0)
    )

    @model function unsupported_after_finding(y)
        v = exp(y)
        v ~ Normal()
        return Float64(y)
    end
    @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
        unsupported_after_finding(1.0)
    )

    @model function cancelling_dependencies(y)
        v = y[1] - y[2]
        return v ~ Normal()
    end
    for F in (Float32, Float64, BigFloat)
        @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
            cancelling_dependencies(F[1, 2])
        )
    end

    @model function ordinary_latent(y)
        x ~ Normal(y)
        return x
    end
    @test_logs check_model(ordinary_latent(1.0))

    @model function preallocated_latent()
        x = zeros(2)
        return x ~ MvNormal(zeros(2), I)
    end
    @test_logs check_model(preallocated_latent())

    @model function derived_index(y)
        x = exp.([y])
        return x[1] ~ Normal()
    end
    @test_logs (:warn, r"Variable x\[1\].*derived from a model input") check_model(
        derived_index(1.0)
    )

    @model function derived_property(y)
        state = (; x=exp(y))
        return state.x ~ Normal()
    end
    @test_logs (:warn, r"Variable state\.x.*derived from a model input") check_model(
        derived_property(1.0)
    )

    @model function derived_vector(y)
        x = exp.(y)
        return x ~ MvNormal(zeros(length(y)), I)
    end
    @test_logs (:warn, r"Variable x.*derived from a model input") check_model(
        derived_vector([1.0, 2.0])
    )

    @model function unassigned_index()
        x = Vector{Real}(undef, 1)
        return x[1] ~ Normal()
    end
    @test_logs check_model(unassigned_index())

    @model function derived_inner(y)
        v = exp(y)
        return v ~ Normal()
    end
    @model function derived_outer(y)
        return a ~ to_submodel(derived_inner(y))
    end
    @test_logs (:warn, r"Variable a\.v.*derived from a model input") check_model(
        derived_outer(1.0)
    )

    @model function integer_observation(y)
        v = y
        return v ~ Poisson(2)
    end
    for y in (3, Int8(3), big(3))
        @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
            integer_observation(y)
        )
    end

    # Integer inputs must still work as sizes, range bounds and indices.
    @model function integer_data(y, group, K, N; centered=true)
        a ~ MvNormal(zeros(K), I)
        k ~ Categorical(fill(1 / K, K))
        v = similar(y)
        v[1] ~ Poisson(2)
        if centered
            v = copy(y)
        end
        for i in 2:N
            v[i] ~ Poisson(exp(a[group[i]] + a[k]))
        end
    end
    @test_logs (:warn, r"Variable v\[2\]") (:warn, r"Variable v\[3\]") check_model(
        integer_data([1, 0, 4], [1, 2, 1], 2, 3)
    )

    # `Categorical(K)` rejects a tracked `K`, which must not hide the other inputs.
    @model function integer_array_only(y, K)
        k ~ Categorical(K)
        v = log.(y)
        return v ~ MvNormal(zeros(length(y)), I)
    end
    @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
        integer_array_only([1, 2], 3)
    )

    @model function typed_integer(y, n::Int)
        v = y * n
        return v ~ Normal()
    end
    @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
        typed_integer(1.0, 2)
    )

    @model function float_and_integer(y, n)
        v = y * n
        return v ~ Normal()
    end
    # Both inputs reach `v`, but it is reported once.
    @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
        float_and_integer(1.0, 2)
    )

    ext = Base.get_extension(DynamicPPL, :DynamicPPLInputProvenanceExt)
    for tangent in (0.0, 1.0, Inf)
        dual = ForwardDiff.Dual{ext.InputProvenanceTag}(1.0, tangent)
        @test !ext._has_input_provenance(dual)
    end
    for x in (
        sparse([1], [1], Float32[2], 3, 3),
        sparsevec([2], BigFloat[3], 4),
        sparse([1], [1], [2], 3, 3),
    )
        dual_x = ext._dualize_input(x)
        @test eltype(dual_x) === typeof(ext._dualize_input(one(eltype(x))))
        @test ndims(dual_x) == ndims(x)
        @test nnz(dual_x) == nnz(x)
        @test ext._has_input_provenance(dual_x)
    end
    # `similar` must not pick up markers left in memory by an earlier array.
    for x in (fill(1, 1000), fill(1.0, 1000)), _ in 1:20
        dual_x = ext._dualize_input.(x)
        @test !ext._has_input_provenance(similar(dual_x))
        GC.gc(false)
    end

    dual_zeros = ext._dualize_input(spzeros(3, 3))
    @test iszero(nnz(dual_zeros))
    @test ext._has_input_provenance(dual_zeros)
    # Sparse fast paths are only reachable through the CSC interface.
    @test dual_zeros isa AbstractSparseMatrixCSC

    @model function derived_structural_zero(y)
        v = exp(y[1])
        return v ~ Normal()
    end
    @test_logs (:warn, r"Variable v.*derived from a model input") check_model(
        derived_structural_zero(spzeros(1))
    )

    # A dropped marker hides an overwrite, so arithmetic must keep it and agree with `Int`.
    tracked = ext._dualize_input(6)
    marked = ext._has_input_provenance
    for op in (+, -, *, rem, mod, div, fld, cld, &, |, xor, gcd)
        for (a, b) in ((tracked, 4), (4, tracked), (tracked, tracked))
            @test op(a, b) == op(Int(a), Int(b))
            @test marked(op(a, b))
        end
        @test !marked(op(one(tracked), 4))
    end
    for op in (-, ~, abs, x -> x << 1, x -> x >> 1, x -> x >>> 1)
        @test op(tracked) == op(6)
        @test marked(op(tracked))
    end
    for op in (+, -, *, /), y in (1.5f0, 1.5, big(1.5), zero(float(tracked)))
        for (a, b) in ((tracked, y), (y, tracked))
            @test marked(op(a, b))
        end
    end
    for op in (<, <=, ==), other in (5, 6, 6.0, big(7.0))
        @test op(tracked, other) == op(6, other)
        @test op(other, tracked) == op(other, 6)
    end
    @test marked(binomial(tracked, 2))
    @test 2^tracked == 64
    @test hash(tracked) == hash(6)
    @test string(tracked) == "6"
    @test !marked(convert(typeof(tracked), 3.0))

    acc = ext.InputProvenanceAccumulator()
    vi = DynamicPPL.ThreadSafeVarInfo(OnlyAccsVarInfo((acc,)))
    dual = ext._dualize_input(1.0)
    @test_logs (:warn, r"Variable x.*derived from a model input") begin
        vi = DynamicPPL.check_input_provenance!!(vi, dual, @varname(x))
    end
    @test isempty(vi.varinfo.accs[:InputProvenance].vns)
    @test DynamicPPL.getacc(vi, Val(:InputProvenance)).vns == Set((@varname(x),))
    @test isempty(vi.varinfo.accs[:InputProvenance].vns)
end

end
