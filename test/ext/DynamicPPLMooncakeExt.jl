module DynamicPPLMooncakeExtTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using ADTypes: AutoMooncake, AutoMooncakeForward
using Distributions: Normal
using LogDensityProblems: logdensity_and_gradient
using Mooncake: Mooncake
using StableRNGs: StableRNG
using DynamicPPL:
    @model,
    LogDensityFunction,
    is_transformed,
    setthreadsafe,
    VarInfo,
    VectorValueAccumulator
using Test: @test_throws, @testset

@testset "DynamicPPLMooncakeExt" begin
    Mooncake.TestUtils.test_rule(
        StableRNG(123456),
        is_transformed,
        VarInfo(VectorValueAccumulator());
        unsafe_perturb=true,
        interface_only=true,
    )
end

@testset "Mooncake refuses thread-safe models" begin
    @model demo() = x ~ Normal()
    model = setthreadsafe(demo(), true)
    for adtype in (AutoMooncakeForward(), AutoMooncake())
        @test_throws ArgumentError logdensity_and_gradient(
            LogDensityFunction(model; adtype), [1.0]
        )
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
