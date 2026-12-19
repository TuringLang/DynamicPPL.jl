module DynamicPPLCondFixContextTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using DynamicPPL
using DynamicPPL: CondFixContext, Condition, Fix, PrefixContext
using Distributions
using LinearAlgebra: I
using Test

# Useful test context types. Note we have to overload equality because otherwise two VNTs
# with different masked entries can compare different under the default struct equality.
struct MyLeafContext <: AbstractContext end
struct MyParentContext{C<:AbstractContext} <: AbstractParentContext
    child::C
end
Base.:(==)(c1::MyParentContext, c2::MyParentContext) = c1.child == c2.child
Base.isequal(c1::MyParentContext, c2::MyParentContext) = isequal(c1.child, c2.child)
DynamicPPL.childcontext(ctx::MyParentContext) = ctx.child
DynamicPPL.setchildcontext(::MyParentContext, child) = MyParentContext(child)

@testset "CondFixContext" begin
    @testset "external facing condition & fix API" begin
        @model function demo_cond_fix()
            x ~ Normal()
            return y ~ Normal(x)
        end
        model = demo_cond_fix()

        # Assume that we've either conditioned or fixed `x` inside `op_model`.
        function test_logp_correct(
            op::Union{typeof(condition),typeof(fix)}, op_model::Model, x
        )
            y = 1.0
            eval_values = VarNamedTuple(; y=y)
            if op === condition
                # x should contribute to the log-likelihood, but `y` should still be
                # in the log-prior.
                @test logprior(op_model, eval_values) == logpdf(Normal(x), y)
                @test loglikelihood(op_model, eval_values) == logpdf(Normal(), x)
            else
                # `x` should not contribute at all
                @test logprior(op_model, eval_values) == logpdf(Normal(x), y)
                @test iszero(loglikelihood(op_model, eval_values))
            end
        end

        @testset "$op" for op in (condition, fix)
            @testset "Keyword arguments" begin
                x = 0.5
                op_model = op(model; x=x)
                test_logp_correct(op, op_model, x)
            end

            @testset "VarNamedTuple as positional argument" begin
                x = 0.5
                op_model = op(model, VarNamedTuple(; x=x))
                test_logp_correct(op, op_model, x)
                if op === condition
                    # Also test with `|`
                    test_logp_correct(condition, (model | VarNamedTuple(; x=x)), x)
                end
            end

            @testset "NamedTuple as positional argument" begin
                x = 0.5
                op_model = op(model, (; x))
                test_logp_correct(op, op_model, x)
                if op === condition
                    test_logp_correct(condition, (model | (; x=x)), x)
                end
            end

            @testset "Dict as positional argument" begin
                x = 0.5
                op_model = op(model, Dict(@varname(x) => x))
                test_logp_correct(op, op_model, x)
                test_logp_correct(op, op(model, Dict(:x => x)), x)
                if op === condition
                    test_logp_correct(condition, (model | Dict(@varname(x) => x)), x)
                end
            end

            @testset "Pair as positional argument" begin
                x = 0.5
                op_model = op(model, @varname(x) => x)
                test_logp_correct(op, op_model, x)
                if op === condition
                    test_logp_correct(condition, (model | (@varname(x) => x)), x)
                end
            end
        end
    end

    @testset "CondFixContext constructor" begin
        @testset "Doesn't create a new context if values are empty" begin
            for ctx_type in (Condition, Fix)
                ctx = @inferred(CondFixContext{ctx_type}(VarNamedTuple(), MyLeafContext()))
                @test ctx == MyLeafContext()
            end
        end

        @testset "Merging contexts of the same type" begin
            vnt = VarNamedTuple(; x=1, y=2)
            n2 = VarNamedTuple(; y=3, z=4)
            for ctx_type in (Condition, Fix)
                ctx = @inferred(CondFixContext{ctx_type}(vnt, CondFixContext{ctx_type}(n2)))
                @test Set(keys(ctx.values)) == Set([@varname(x), @varname(y), @varname(z)])
                @test ctx.values[@varname(x)] == 1
                @test ctx.values[@varname(y)] == 2  # Outer context takes precedence
                @test ctx.values[@varname(z)] == 4
                @test childcontext(ctx) isa DefaultContext
            end
            @model f() = x ~ MvNormal(zeros(3), I)
            @test_throws "values set inside it" condition(
                condition(f(); x=[1.0, 2.0, 3.0]), @varname(x[1]) => 9.0
            )
            # A scalar and a field inside it nest too, in either order and across roles.
            @model g() = a ~ Normal()
            a, ay = @varname(a) => 1.0, @varname(a.y) => 2.0
            @test_throws "values set inside it" condition(condition(g(), a), ay)
            @test_throws "values set inside it" condition(condition(g(), ay), a)
            @test_throws "other role" fix(condition(g(), ay), a)
            for leaf in (1.0, 1 + 2im, [1.0, 2.0], "a")
                @test_throws "other role" condition(fix(g(), @varname(a) => leaf), ay)
            end
        end
    end

    @testset "all_cf_values" begin
        @testset "$ctx_type" for (ctx_type, ext_func) in [
            (Condition, DynamicPPL.conditioned), (Fix, DynamicPPL.fixed)
        ]
            @testset "non-nested" begin
                vnt = @vnt begin
                    @template y = zeros(2)
                    x := 1
                    y[1] := 2
                end
                ctx = CondFixContext{ctx_type}(vnt)
                all_vals = @inferred(DynamicPPL.all_cf_values(ctx_type, ctx))
                @test all_vals == vnt
                all_vals = @inferred(ext_func(ctx))
                @test all_vals == vnt
            end

            @testset "nested" begin
                inner_vnt = @vnt begin
                    @template y = zeros(2)
                    x := 1
                    y[1] := 2
                end
                outer_vnt = VarNamedTuple(; a="a")
                # We need to stick a MyParentContext to separate the two CondFixContexts,
                # otherwise they'll be merged into one.
                ctx = CondFixContext{ctx_type}(
                    outer_vnt, MyParentContext(CondFixContext{ctx_type}(inner_vnt))
                )
                all_vals = @inferred(DynamicPPL.all_cf_values(ctx_type, ctx))
                expected = @vnt begin
                    @template y = zeros(2)
                    x := 1
                    y[1] := 2
                    a := "a"
                end
                # The order of keys may differ, so compare as sets
                @test Set(keys(all_vals)) == Set(keys(expected))
                @test all_vals[@varname(x)] == expected[@varname(x)]
                @test all_vals[@varname(y[1])] == expected[@varname(y[1])]
                @test all_vals[@varname(a)] == expected[@varname(a)]
            end
        end
    end

    @testset "Can fix immutable data safely" begin
        # extra regression test for
        # https://github.com/TuringLang/DynamicPPL.jl/issues/1176#issuecomment-3648871018
        @model function ntfix()
            m ~ Normal()
            data = (; x=undef)
            data.x ~ Normal(m, 1.0)
            return data.x
        end
        fixm = DynamicPPL.fix(ntfix(), (; data=(; x=5.0)))
        accs = VarInfo(RawValueAccumulator(false))
        retval, accs = DynamicPPL.init!!(fixm, accs, InitFromPrior(), UnlinkAll())
        # The fixed data should overwrite the NamedTuple that came before it
        @test retval == 5.0
        # `m` should still be sampled
        @test get_raw_values(accs)[@varname(m)] isa Real
    end

    @testset "can condition/fix on each individual part of a multivariate" begin
        @model function mvnorm()
            x ~ MvNormal(zeros(3), I)
            return x
        end
        @testset "with templating" begin
            vnt = @vnt begin
                @template x = zeros(3)
                x[1] := 1.0
                x[2] := 2.0
                x[3] := 3.0
            end
            for op in (condition, fix)
                op_model = op(mvnorm(), vnt)
                @test op_model() == [1.0, 2.0, 3.0]
            end
        end
        @testset "without templating" begin
            # Note that this is only guaranteed to work as long as rand(distribution)
            # returns a Base.Vector.
            vnt = @vnt begin
                x[1] := 1.0
                x[2] := 2.0
                x[3] := 3.0
            end
            for op in (condition, fix)
                op_model = op(mvnorm(), vnt)
                @test op_model() == [1.0, 2.0, 3.0]
            end
        end
    end

    @testset "merging growable and templated conditions (#1481)" begin
        @model function partial_array_model()
            x = zeros(2, 2)
            x[1, 1] ~ Normal()
            x[2, 1] ~ Normal()
            return x
        end
        @model function partial_array_parent(child_model)
            return child ~ to_submodel(child_model)
        end
        next_values = @vnt begin
            @template x = zeros(2, 2)
            x[2, 1] := 2.5
        end
        for op in (condition, fix)
            model = partial_array_model()
            nested = op(partial_array_parent(model), Dict(@varname(child.x[1, 1]) => 1.5))
            model = op(model, Dict(@varname(x[1, 1]) => 1.5))
            for (partial_model, values) in
                ((model, next_values), (nested, VarNamedTuple(; child=next_values)))
                @test returned(op(partial_model, values), VarNamedTuple()) ==
                    [1.5 0.0; 2.5 0.0]
            end
        end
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

    @testset "a binding that ends inside a range tilde" begin
        @model range_argument(x) = x[2:3] ~ MvNormal(zeros(2), I)
        partial = condition(range_argument(fill(missing, 3)), @varname(x[2]) => 1.0)
        @test_throws "partly bound" VarInfo(partial)
    end
end

@testset "PrefixContext + CondFixContext interactions" begin
    @testset "all_cf_values" begin
        @testset "$ctx_type" for ctx_type in (Condition, Fix)
            @testset "Prefix -> CondFix" begin
                vals = VarNamedTuple(; c=1, d=2)
                c1 = PrefixContext(@varname(a), CondFixContext{ctx_type}(vals))
                c1_vals = DynamicPPL.all_cf_values(ctx_type, c1)
                @test length(keys(c1_vals)) == 2
                @test c1_vals[@varname(a.c)] == 1
                @test c1_vals[@varname(a.d)] == 2
            end

            @testset "CondFix -> Prefix" begin
                vals = VarNamedTuple(; c=1, d=2)
                c2 = CondFixContext{ctx_type}(vals, PrefixContext(@varname(a)))
                c2_vals = DynamicPPL.all_cf_values(ctx_type, c2)
                @test length(keys(c2_vals)) == 2
                @test c2_vals[@varname(c)] == 1
                @test c2_vals[@varname(d)] == 2
            end

            @testset "Prefix -> CondFix -> Prefix -> CondFix" begin
                c5 = PrefixContext(
                    @varname(a),
                    CondFixContext{ctx_type}(
                        VarNamedTuple(; c=1),
                        PrefixContext(
                            @varname(b), CondFixContext{ctx_type}(VarNamedTuple(; d=2))
                        ),
                    ),
                )
                c5_vals = DynamicPPL.all_cf_values(ctx_type, c5)
                @test length(keys(c5_vals)) == 2
                @test c5_vals[@varname(a.c)] == 1
                @test c5_vals[@varname(a.b.d)] == 2
            end

            @testset "Prefix -> CondFix -> Prefix -> FixCond" begin
                inner_ctx_type = ctx_type === Condition ? Fix : Condition
                # the inner FixCond is the opposite type from the outer CondFix
                c6 = PrefixContext(
                    @varname(a),
                    CondFixContext{ctx_type}(
                        VarNamedTuple(; c=1),
                        PrefixContext(
                            @varname(b),
                            CondFixContext{inner_ctx_type}(VarNamedTuple(; d=2)),
                        ),
                    ),
                )
                @test only(keys(DynamicPPL.all_cf_values(ctx_type, c6))) == @varname(a.c)
                @test DynamicPPL.all_cf_values(ctx_type, c6)[@varname(a.c)] == 1
                @test only(keys(DynamicPPL.all_cf_values(inner_ctx_type, c6))) ==
                    @varname(a.b.d)
                @test DynamicPPL.all_cf_values(inner_ctx_type, c6)[@varname(a.b.d)] == 2
            end
        end
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
