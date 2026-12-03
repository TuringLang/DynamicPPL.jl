module DynamicPPLForwardDiffExtTests

using DynamicPPL
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using Distributions: MvNormal, Normal
using LinearAlgebra: I
using Test: @test, @testset, @test_throws

@testset "ForwardDiff tweak_adtype" begin
    MODEL_SIZE = 10
    @model f() = x ~ MvNormal(zeros(MODEL_SIZE), I)
    model = f()
    x = randn(MODEL_SIZE)

    @testset "Chunk size setting" for chunksize in (nothing, 0)
        base_adtype = AutoForwardDiff(; chunksize=chunksize)
        new_adtype = DynamicPPL.tweak_adtype(base_adtype, model, x)
        @test new_adtype isa AutoForwardDiff{MODEL_SIZE}
    end

    @testset "Tag setting" begin
        base_adtype = AutoForwardDiff()
        new_adtype = DynamicPPL.tweak_adtype(base_adtype, model, x)
        @test new_adtype.tag isa ForwardDiff.Tag{DynamicPPL.DynamicPPLTag}
    end
end

@testset "ForwardDiff Dual into integer storage" begin
    @model g(x) = x[1] ~ Normal()
    model = decondition(g(zeros(Int, 1)))
    @test_throws ArgumentError condition(
        model, @varname(x[1]) => ForwardDiff.Dual(1.0, 1.0)
    )
    bound = condition(model, @varname(x[1]) => ForwardDiff.Dual(1, 0))
    @test conditioned(bound)[@varname(x[1])] === 1
end

end
