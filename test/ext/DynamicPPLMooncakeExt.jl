module DynamicPPLMooncakeExtTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using Mooncake: Mooncake
using StableRNGs: StableRNG
using DynamicPPL: _current_task_id, is_transformed, VarInfo, VectorValueAccumulator
using Test: @test, @testset

@testset "DynamicPPLMooncakeExt" begin
    Mooncake.TestUtils.test_rule(
        StableRNG(123456),
        is_transformed,
        VarInfo(VectorValueAccumulator());
        unsafe_perturb=true,
        interface_only=true,
    )
end

@testset "Forward task identity" begin
    function with_task_identity(x)
        token = _current_task_id()
        return token === _current_task_id() ? x^2 : 0.0
    end
    cache = Mooncake.prepare_derivative_cache(with_task_identity, 3.0)
    for (x, expected) in ((3.0, (9.0, 6.0)), (4.0, (16.0, 8.0)), (3.0, (9.0, 6.0)))
        @test Mooncake.value_and_derivative!!(
            cache, (with_task_identity, Mooncake.NoTangent()), (x, 1.0)
        ) == expected
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
