module DynamicPPLDeprecatedTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using DynamicPPL
using DynamicPPL: CondFixContext, Condition, PrefixContext
using Distributions
using Test

@testset "deprecated.jl" begin
    @testset "context lookups throw" begin
        @test_throws "use `conditioned(model)`" conditioned(DefaultContext())
        @test_throws "use `fixed(model)`" fixed(DefaultContext())
    end

    @testset "a model's context cannot hold a CondFixContext" begin
        @model cond_in_context() = (m ~ Normal(); z ~ Normal(m, 1))
        ctx = CondFixContext{Condition}(VarNamedTuple(; m=1.0))
        for context in (ctx, PrefixContext(@varname(a), ctx))
            @test_throws "cannot hold a `CondFixContext`" contextualize(
                cond_in_context(), context
            )
        end
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
