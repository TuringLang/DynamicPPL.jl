module DynamicPPLChainsTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using AbstractMCMC: AbstractMCMC, SamplingOutput
using DynamicPPL
using Distributions
using LinearAlgebra
using Random: Xoshiro
using Test

struct Tag end
const Tagged = SamplingOutput{<:Any,<:Any,<:Any,<:Any,<:Any,Tag}

@testset "ParamsWithStats from VarInfo" begin
    @model function f(z)
        x ~ Normal()
        y := x + 1
        return z ~ Normal(y)
    end
    z = 1.0
    model = f(z)

    for init_strat in (InitFromPrior(), InitFromParams(get_vector_values(VarInfo(model))))
        @testset "with reevaluation" begin
            ps = ParamsWithStats(init_strat, model)
            @test haskey(ps.params, @varname(x))
            @test haskey(ps.params, @varname(y))
            @test length(ps.params) == 2
            @test haskey(ps.stats, :logprior)
            @test haskey(ps.stats, :loglikelihood)
            @test haskey(ps.stats, :logjoint)
            @test length(ps.stats) == 3
            @test ps.stats.logjoint ≈ ps.stats.logprior + ps.stats.loglikelihood
            @test ps.params[@varname(y)] ≈ ps.params[@varname(x)] + 1
            @test ps.stats.logprior ≈ logpdf(Normal(), ps.params[@varname(x)])
            @test ps.stats.loglikelihood ≈ logpdf(Normal(ps.params[@varname(y)]), z)
        end

        @testset "without colon_eq" begin
            ps = ParamsWithStats(init_strat, model; include_colon_eq=false)
            @test haskey(ps.params, @varname(x))
            @test length(ps.params) == 1
            @test haskey(ps.stats, :logprior)
            @test haskey(ps.stats, :loglikelihood)
            @test haskey(ps.stats, :logjoint)
            @test length(ps.stats) == 3
            @test ps.stats.logjoint ≈ ps.stats.logprior + ps.stats.loglikelihood
            @test ps.stats.logprior ≈ logpdf(Normal(), ps.params[@varname(x)])
            @test ps.stats.loglikelihood ≈ logpdf(Normal(ps.params[@varname(x)] + 1), z)
        end

        @testset "without log probs" begin
            ps = ParamsWithStats(init_strat, model; include_log_probs=false)
            @test haskey(ps.params, @varname(x))
            @test haskey(ps.params, @varname(y))
            @test length(ps.params) == 2
            @test isempty(ps.stats)
        end
    end

    @testset "no reevaluation" begin
        # Without VAIM, it should error
        vi = VarInfo()
        @test_throws ArgumentError get_raw_values(vi) # sanity check that it doesn't have VAIM
        vi = last(DynamicPPL.init!!(model, vi, InitFromPrior(), UnlinkAll()))
        @test_throws ArgumentError ParamsWithStats(vi)
        # With VAIM, it should work
        vi = VarInfo(RawValueAccumulator(true))
        vi = last(DynamicPPL.init!!(model, vi, InitFromPrior(), UnlinkAll()))
        ps = ParamsWithStats(vi)
        @test haskey(ps.params, @varname(x))
        @test haskey(ps.params, @varname(y))
        @test length(ps.params) == 2
        # Because we didn't evaluate with log prob accumulators, there should be no stats
        @test isempty(ps.stats)
    end
end

@testset "ParamsWithStats from LogDensityFunction" begin
    @testset "$(m.f)" for m in DynamicPPL.TestUtils.ALL_MODELS
        @testset "$transform_strategy" for transform_strategy in (UnlinkAll(), LinkAll())
            # Get the ParamsWithStats using LogDensityFunction
            ldf = LogDensityFunction(m, getlogjoint, transform_strategy)
            param_vector = rand(ldf)
            # This will give us a VNT of values.params`.
            actual_vnt = ParamsWithStats(param_vector, ldf).params
            # We should make sure that those values line up with the values inside the vector.
            accs = VarInfo(RawValueAccumulator(true))
            _, accs = DynamicPPL.init!!(
                m, accs, InitFromVector(param_vector, ldf), transform_strategy
            )
            expected_vnt = DynamicPPL.densify!!(get_raw_values(accs))

            # Iterate over all variables to check that their values match
            @test Set(keys(actual_vnt)) == Set(keys(expected_vnt))
            for vn in keys(actual_vnt)
                @test actual_vnt[vn] == expected_vnt[vn]
            end
        end
    end

    @testset "with fixed transforms" begin
        # Note: can't use ALL_MODELS here because that contains a model with dynamic transforms,
        # which would yield incorrect results with fix_transforms.
        @testset "$(m.f)" for m in DynamicPPL.TestUtils.DEMO_MODELS
            @testset "$transform_strategy" for transform_strategy in
                                               (UnlinkAll(), LinkAll())
                ldf_fixed = LogDensityFunction(
                    m, getlogjoint_internal, transform_strategy; fix_transforms=true
                )
                ldf_dynamic = LogDensityFunction(
                    m, getlogjoint_internal, transform_strategy
                )
                param_vector = rand(ldf_fixed)

                # Fast path (no log probs, no colon eq): should match the model-evaluation path
                fast = ParamsWithStats(
                    param_vector, ldf_fixed; include_log_probs=false, include_colon_eq=false
                )
                slow = ParamsWithStats(
                    param_vector,
                    ldf_dynamic;
                    include_log_probs=false,
                    include_colon_eq=false,
                )
                @test fast == slow
            end
        end

        @testset "check that model is actually not evaluated" begin
            should_error = false
            @model function prickly()
                x ~ Normal()
                return should_error && error("nope")
            end
            # need to construct LDF without erroring
            ldf = LogDensityFunction(
                prickly(), getlogjoint_internal, LinkAll(); fix_transforms=true
            )
            # now make the model error
            should_error = true
            @test_throws ErrorException prickly()()
            # check that ParamsWithStats doesn't error
            @test ParamsWithStats(
                [0.5], ldf; include_log_probs=false, include_colon_eq=false
            ) isa Any
            # but it does if you set either of them to true
            for (ilp, ice) in ((true, false), (false, true), (true, true))
                @test_throws ErrorException ParamsWithStats(
                    [0.5], ldf; include_log_probs=ilp, include_colon_eq=ice
                )
            end
        end
    end

    @testset "errors on invalid length" begin
        @model function f()
            x ~ Normal()
            y ~ Normal()
            return nothing
        end
        for fix_transforms in (false, true)
            ldf = LogDensityFunction(f(), getlogjoint_internal, UnlinkAll(); fix_transforms)
            for vec in (randn(1), randn(3))
                @test_throws ArgumentError ParamsWithStats(
                    vec, ldf; include_log_probs=false, include_colon_eq=false
                )
            end
        end
    end
end

@testset "ParamsWithStats hash" begin
    ps = () -> ParamsWithStats(VarNamedTuple(; x=[1.0]), (;))
    @test hash(ps()) == hash(ps())
end

@testset "no Union-typed VarInfo across init!! (Julia 1.12 -O2 GC miscompile guard)" begin
    # Regression guard for a Julia 1.12 `-O2` codegen/GC-rooting bug. Both `ParamsWithStats`
    # model-reevaluation methods choose an accumulator tuple based on `include_log_probs`. If
    # that choice is made *before* `init!!`, the resulting `(retval, varinfo)` tuple is
    # `Union`-typed; 1.12 heap-boxes it, leaves the dead `retval` pointer fields uninitialized
    # across a GC safepoint, and a GC landing there corrupts the heap (a `gc_mark_obj8`
    # segfault, only reproducible under concurrent allocation load). Routing `init!!` through
    # the `@noinline _pws_eval` barrier keeps the accumulator `VarInfo` concretely typed at
    # every call site. The union is a type-inference fact independent of Julia version (only
    # the crash is 1.12-specific), so assert it never reappears in the inferred IR.
    model = DynamicPPL.TestUtils.DEMO_MODELS[1]
    ldf = LogDensityFunction(model)
    param_vector = rand(ldf)
    # Compile both entry points (vector + strategy) so their method bodies are in the IR cache.
    ParamsWithStats(param_vector, ldf)
    ParamsWithStats(DynamicPPL.InitFromPrior(), model)

    is_union_of_vi(t) = t isa Union && all(u -> u <: DynamicPPL.VarInfo, Base.uniontypes(t))
    function offending_methods(f)
        hits = String[]
        for m in methods(f)
            body = try
                Base.bodyfunction(m)
            catch
                nothing
            end
            body === nothing && continue
            for (ci, _) in code_typed(body; optimize=true)
                any(is_union_of_vi, ci.ssavaluetypes) && push!(hits, string(m))
            end
        end
        return hits
    end
    offending = [
        offending_methods(DynamicPPL.pws_with_eval)
        offending_methods(ParamsWithStats)
    ]
    @test isempty(offending)
end

struct DrawAccumulator <: DynamicPPL.AbstractAccumulator
    values::Vector{Float64}
end
DynamicPPL.accumulator_name(::DrawAccumulator) = :draw_values
Base.copy(acc::DrawAccumulator) = DrawAccumulator(copy(acc.values))
DynamicPPL.reset(acc::DrawAccumulator) = (empty!(acc.values); acc)
function DynamicPPL.accumulate_assume!!(
    acc::DrawAccumulator, val, tval, logjac, vn, dist, template
)
    push!(acc.values, val)
    return acc
end
DynamicPPL.accumulate_observe!!(acc::DrawAccumulator, args...) = acc

@testset "SamplingOutput accumulator isolation" begin
    @model m() = x ~ Normal()
    draws = reshape([ParamsWithStats(VarNamedTuple(; x), (;)) for x in 1.0:3.0], 3, 1)
    chain = SamplingOutput(draws)
    for multithreaded in (false, true)
        results = DynamicPPL.reevaluate_with_chain(
            Xoshiro(1), m(), chain, (DrawAccumulator(Float64[]),); multithreaded
        )
        @test map(r -> DynamicPPL.getacc(last(r), Val(:draw_values)).values, results) ==
            reshape([[1.0], [2.0], [3.0]], 3, 1)
    end
end

@testset "SamplingOutput indexing" begin
    a = ParamsWithStats(VarNamedTuple(; x=[1, 2]), (; logjoint=-1))
    b = ParamsWithStats(VarNamedTuple(), (;))
    output = SamplingOutput([a a])
    @test output[@varname(x)] == output[:x] == fill([1, 2], 1, 2)
    @test output[@varname(x[2])] == [2 2]
    @test output[:logjoint] == [-1 -1]
    @test_throws KeyError SamplingOutput([a b])[@varname(x)]
    @test_throws KeyError SamplingOutput([a b])[:logjoint]
    @test_throws ArgumentError SamplingOutput([a ParamsWithStats(a.params, (; x=0))])[:x]
    # `empty!!` leaves `logjoint` in `.data` but stores no variable under it.
    vnt = empty!!(
        DynamicPPL.templated_setindex!!(VarNamedTuple(), 0, @varname(logjoint[1]), [0])
    )
    @test SamplingOutput([ParamsWithStats(vnt, (; logjoint=-1));;])[:logjoint] == [-1;;]
end

@testset "SamplingOutput evaluation" begin
    @model function m(y=ones(2))
        x ~ MvNormal(zeros(2), I)
        y ~ MvNormal(x, I)
        return x + y
    end
    params = [VarNamedTuple(; x=[i / 10, j / 10]) for i in 1:2, j in 1:2]
    fs = (pointwise_logdensities, pointwise_loglikelihoods, pointwise_prior_logdensities)
    for draws in (params, map(p -> ParamsWithStats(p, (;)), params))
        chain = SamplingOutput(draws; iterations=3:2:5, sampler_states=[:a, :b], tag=Tag)
        @test returned(m(), chain) == map(p -> p[@varname(x)] + ones(2), params)
        predicted = predict(Xoshiro(3), m(missing), chain; multithreaded=true)
        seeds = rand(Xoshiro(3), UInt, length(params))
        expected = map(
            i -> predict(Xoshiro(seeds[i]), m(missing), params[i]), eachindex(params)
        )
        @test vec(predicted.samples) == expected
        @test predicted.iterations == chain.iterations
        for f in (logjoint, logprior, loglikelihood)
            @test f(m(), chain) ≈ map(p -> f(m(), p), params)
        end
        for f in fs, factorize in (false, true)
            result = f(m(), chain; factorize)
            @test (size(result), result.iterations) == (size(chain), chain.iterations)
            @test result isa Tagged
            @test result.samples ==
                map(p -> f(m(), InitFromParams(p, nothing); factorize), params)
            @test_throws ErrorException f(m(), SamplingOutput(fill(VarNamedTuple(), 1, 1)))
        end
    end
end
@testset "Conversion to flat draws" begin
    T = AbstractMCMC.ParamsWithStats{<:NamedTuple{(:values, :names)}}
    flat = convert(T, ParamsWithStats(VarNamedTuple(; x=[1.0, 2.0]), (; ess=[0.5])))
    @test flat.params == (values=[1.0, 2.0], names=[Symbol("x[1]"), Symbol("x[2]")])
    @test flat.stats == (values=[0.5], names=[Symbol("ess[1]")])
    flat = convert(T, ParamsWithStats(VarNamedTuple(; x=1.0), (; lp=-1.0, status=:ok)))
    @test flat.stats == (values=[-1.0], names=[:lp])
    @test convert(T, VarNamedTuple(; a=missing)).params.values isa AbstractVector{<:Real}
    @test convert(T, VarNamedTuple(; k=1, m=0.5)).params.values isa Vector{Float64}
    @test_throws ArgumentError("flat draw leaf `s[1]` must be real, got String") convert(
        T, VarNamedTuple(; s=["a"])
    )
end
@testset "Prediction filtering preserves structured values" begin
    dist = product_distribution((; a=Normal(), b=Bernoulli(), c=MvNormal(zeros(2), 1)))
    @model function m(y=Any[missing, missing])
        y[1] ~ dist
        return y[2] ~ dist
    end
    partial = DynamicPPL.templated_setindex!!(
        VarNamedTuple(), rand(Xoshiro(2), dist), @varname(y[1]), zeros(2)
    )
    for params in (VarNamedTuple(), partial)
        chain = SamplingOutput(fill(params, 1, 1); tag=Tag)
        for include_all in (false, true)
            out = predict(Xoshiro(1), m(), chain; include_all)
            @test predict(Xoshiro(1), m(), params; include_all) == out[1, 1]
            @test predict(Xoshiro(1), m(), out[1, 1]; include_all) ==
                predict(Xoshiro(1), m(), out[1, 1].params; include_all)
            @test predict(m(), out[1, 1]) isa ParamsWithStats
        end
        @test predict(m(), params) isa ParamsWithStats
        full = predict(Xoshiro(1), m(), chain; include_all=true)
        @test full isa Tagged
        filtered = predict(Xoshiro(1), m(), chain)[1, 1].params
        @test haskey(filtered, @varname(y[1])) == !haskey(params, @varname(y[1]))
        restored = densify!!(merge(params, filtered))
        @test logjoint(m(), restored) ≈ only(logjoint(m(), full))
    end
end
@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
