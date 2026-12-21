module DynamicPPLLDFTests

using AbstractPPL: AbstractPPL
using Bijectors: Bijectors
using Chairmarks
using DynamicPPL
using Distributions
using ADTypes
using DynamicPPL.TestUtils.AD: run_ad, WithExpectedResult, NoTest
using LinearAlgebra: I
using Test
using LogDensityProblems: LogDensityProblems
using Random: Xoshiro
using StableRNGs: StableRNG

using DifferentiationInterface: DifferentiationInterface
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake
using OffsetArrays: OffsetArray

@model function issue_2844_nested_inner()
    p ~ Normal()
    return (; p)
end
@model function issue_2844_nested_middle()
    inner ~ to_submodel(issue_2844_nested_inner())
    return (; p=inner.p)
end
@model function issue_2844_nested_outer()
    middle ~ to_submodel(issue_2844_nested_middle())
    return 0.0 ~ Normal(middle.p)
end
# One submodel boundary deeper than `issue_2844_nested_outer`, so the inference test
# guards against a regression that merely pushes the recursion limit out by one level
# rather than removing it.
@model function issue_2844_nested_middle2()
    middle ~ to_submodel(issue_2844_nested_middle())
    return (; p=middle.p)
end
@model function issue_2844_nested_outer_deep()
    middle2 ~ to_submodel(issue_2844_nested_middle2())
    return 0.0 ~ Normal(middle2.p)
end

@testset "LogDensityFunction: constructors" begin
    dist = Beta(2, 2)
    @model f() = x ~ dist
    expected_ral_unlinked = @vnt begin
        x := DynamicPPL.RangeAndTransform(1:1, Unlink())
    end
    expected_ral_linked = @vnt begin
        x := DynamicPPL.RangeAndTransform(1:1, DynamicLink())
    end
    vi_unlinked = begin
        accs = VarInfo(VectorValueAccumulator())
        _, accs = init!!(f(), accs, InitFromPrior(), UnlinkAll())
        accs
    end
    vi_linked = begin
        accs = VarInfo(VectorValueAccumulator())
        _, accs = init!!(f(), accs, InitFromPrior(), LinkAll())
        accs
    end

    # Check that you can construct an LDF from a VarInfo, a VNT of vector values,
    # or a transform strategy itself.
    for arg in (
        VarInfo(f()),
        get_vector_values(VarInfo(f())),
        vi_unlinked,
        get_vector_values(vi_unlinked),
        UnlinkAll(),
    )
        for adtype in (nothing, AutoForwardDiff())
            ldf = LogDensityFunction(f(), getlogjoint_internal, arg; adtype=adtype)
            @test ldf._varname_ranges == expected_ral_unlinked
            @test ldf.transform_strategy == UnlinkAll()
            @test LogDensityProblems.logdensity(ldf, [0.5]) ≈ logpdf(Beta(2, 2), 0.5)
            if adtype === nothing
                @test ldf.adtype === nothing
            else
                @test ldf.adtype isa AutoForwardDiff
            end
        end
    end
    for arg in (
        link!!(VarInfo(f()), f()),
        get_vector_values(link!!(VarInfo(f()), f())),
        vi_linked,
        get_vector_values(vi_linked),
        LinkAll(),
    )
        for adtype in (nothing, AutoForwardDiff())
            ldf = LogDensityFunction(f(), getlogjoint_internal, arg; adtype=adtype)
            @test ldf._varname_ranges == expected_ral_linked
            @test ldf.transform_strategy == LinkAll()
            y = [0.5]
            x, logjac = Bijectors.with_logabsdet_jacobian(
                Bijectors.VectorBijectors.from_linked_vec(dist), y
            )
            @test LogDensityProblems.logdensity(ldf, y) ≈ logpdf(Beta(2, 2), x) + logjac
            if adtype === nothing
                @test ldf.adtype === nothing
            else
                @test ldf.adtype isa AutoForwardDiff
            end
        end
    end
end

@testset "LogDensityFunction: encoding respects root order" begin
    @model function f()
        x ~ Normal()
        return y ~ Normal(x)
    end
    model = f()
    x = TransformedValue([0.1], Unlink())
    y = TransformedValue([0.5], Unlink())
    # Thread-safe evaluation can collect these variables in either root order.
    values_xy = VarNamedTuple(; x, y)
    values_yx = VarNamedTuple(; y, x)
    ldf_xy = LogDensityFunction(model, getlogjoint_internal, values_xy)
    ldf_yx = LogDensityFunction(model, getlogjoint_internal, values_yx)
    vector_xy = to_vector_params(values_xy, ldf_xy)
    vector_yx = to_vector_params(values_xy, ldf_yx)

    @test vector_xy != vector_yx
    @test LogDensityProblems.logdensity(ldf_xy, vector_xy) ≈
        LogDensityProblems.logdensity(ldf_yx, vector_yx)
end

@model function missing_in_record(r)
    for i in eachindex(r.a)
        r.a[i] ~ Normal()
    end
end
@model missing_covariate(c) = m ~ Normal(sum(skipmissing(c)))
@testset "LogDensityFunction: ForwardDiff draws into a copied record" begin
    model = missing_in_record((a=Union{Missing,Float64}[missing],))
    ldf = LogDensityFunction(model; adtype=AutoForwardDiff())
    @test LogDensityProblems.logdensity_and_gradient(ldf, [0.5])[2] ≈ [-0.5]
    covariate_model = missing_covariate(Union{Missing,Float64}[1.0, missing])
    ldf = LogDensityFunction(covariate_model; adtype=AutoForwardDiff())
    @test LogDensityProblems.logdensity_and_gradient(ldf, [0.5])[2] ≈ [0.5]
end

@testset "LogDensityFunction: accessor functions" begin
    @model f() = x ~ Normal()
    ldf = LogDensityFunction(f(), getlogprior, UnlinkAll())
    @test DynamicPPL.get_logdensity_callable(ldf) == getlogprior
    @test DynamicPPL.get_input_vector_type(ldf) == Vector{Float64}
    @test DynamicPPL.get_sample_input_vector(ldf) isa Vector{Float64}
    @test length(DynamicPPL.get_sample_input_vector(ldf)) == 1
    rat = DynamicPPL.get_range_and_transform(ldf, @varname(x))
    @test rat.range == 1:1
    @test rat.transform isa Unlink
    vnt = DynamicPPL.get_all_ranges_and_transforms(ldf)
    @test only(keys(vnt)) == @varname(x)
    @test vnt[@varname(x)].range == 1:1
    @test vnt[@varname(x)].transform isa Unlink
end

@testset "LogDensityFunction: correctness with multiple threads" begin
    @testset "Threaded assume" begin
        @model function threaded_assume()
            x = zeros(10)
            Threads.@threads for i in eachindex(x)
                x[i] ~ Normal()
            end
        end
        model = setthreadsafe(threaded_assume(), true)
        ldf = DynamicPPL.LogDensityFunction(model)
        xs = rand(ldf)
        @test xs isa Vector{Float64} && length(xs) == 10
        @test LogDensityProblems.logdensity(ldf, xs) ≈ sum(logpdf.(Normal(), xs))
    end

    @testset "Threaded observe" begin
        @model function threaded_observe(y)
            x ~ Normal()
            Threads.@threads for i in eachindex(y)
                y[i] ~ Normal(x)
            end
        end
        N = 100
        model = setthreadsafe(threaded_observe(zeros(N)), true)
        ldf = DynamicPPL.LogDensityFunction(model)

        xs = [1.0]

        @test LogDensityProblems.logdensity(ldf, xs) ≈
            logpdf(Normal(), xs[1]) + N * logpdf(Normal(xs[1]), 0.0)
        @test ForwardDiff.derivative(
            x -> LogDensityProblems.logdensity(ldf, [x]), only(xs)
        ) ≈ -(N + 1) * only(xs)
    end
end

@testset "LogDensityFunction: interface" begin
    # miscellaneous parts of the LogDensityProblems interface
    @testset "dimensions" begin
        @model function m1()
            x ~ Normal()
            y ~ Normal()
            return nothing
        end
        model = m1()
        ldf = DynamicPPL.LogDensityFunction(model)
        @test LogDensityProblems.dimension(ldf) == 2

        @model function m2()
            x ~ Dirichlet(ones(4))
            y ~ Categorical(x)
            return nothing
        end
        model = m2()
        ldf = DynamicPPL.LogDensityFunction(model, getlogjoint_internal, UnlinkAll())
        @test LogDensityProblems.dimension(ldf) == 5
        ldf = DynamicPPL.LogDensityFunction(model, getlogjoint_internal, LinkAll())
        @test LogDensityProblems.dimension(ldf) == 4
    end

    @testset "logdensity checks the input length" begin
        @model function m3()
            x ~ Normal()
            y ~ Normal()
            return nothing
        end
        ldf = DynamicPPL.LogDensityFunction(m3())
        @test LogDensityProblems.logdensity(ldf, zeros(2)) isa Real
        @test_throws ArgumentError LogDensityProblems.logdensity(ldf, zeros(1))
        @test_throws ArgumentError LogDensityProblems.logdensity(ldf, zeros(3))
    end

    @testset "capabilities" begin
        @model f() = x ~ Normal()
        model = f()
        # No adtype
        ldf = DynamicPPL.LogDensityFunction(model)
        @test LogDensityProblems.capabilities(typeof(ldf)) ==
            LogDensityProblems.LogDensityOrder{0}()
        # With adtype
        ldf = DynamicPPL.LogDensityFunction(model; adtype=AutoForwardDiff())
        @test LogDensityProblems.capabilities(typeof(ldf)) ==
            LogDensityProblems.LogDensityOrder{1}()
    end

    @testset "Callable struct as getlogdensity" begin
        @model function f()
            x ~ Normal()
            return 1.0 ~ Normal(x)
        end
        struct ScaledLogLike
            scale::Float64
        end
        function (sll::ScaledLogLike)(vi::AbstractVarInfo)
            return sll.scale * getloglikelihood(vi)
        end
        model = f()
        sll = ScaledLogLike(2.0)
        ldf = DynamicPPL.LogDensityFunction(model, sll)
        x = [0.5]
        @test LogDensityProblems.logdensity(ldf, x) == sll.scale * logpdf(Normal(x[1]), 1.0)
    end

    @testset "Custom accumulators" begin
        # Define an accumulator that always throws an error to test that custom
        # accumulators can be used with LogDensityFunction
        struct ErrorAccumulatorException <: Exception end
        struct ErrorAccumulator <: DynamicPPL.AbstractAccumulator end
        DynamicPPL.accumulator_name(::ErrorAccumulator) = :ERROR
        DynamicPPL.accumulate_assume!!(
            ::ErrorAccumulator, ::Any, ::Any, ::Any, ::VarName, ::Distribution, ::Any
        ) = throw(ErrorAccumulatorException())
        DynamicPPL.accumulate_observe!!(
            ::ErrorAccumulator, ::Distribution, ::Any, ::Union{VarName,Nothing}, ::Any
        ) = throw(ErrorAccumulatorException())
        DynamicPPL.reset(ea::ErrorAccumulator) = ea
        Base.copy(ea::ErrorAccumulator) = ea
        # Construct an LDF
        @model function demo_error()
            return x ~ Normal()
        end
        model = demo_error()
        # check that passing accs as a tuple works
        ldf = LogDensityFunction(model, getlogjoint, UnlinkAll(), (ErrorAccumulator(),))
        @test_throws ErrorAccumulatorException LogDensityProblems.logdensity(ldf, [0.0])
        # check that passing accs as AccumulatorTuple also works
        ldf = LogDensityFunction(
            model, getlogjoint, UnlinkAll(), DynamicPPL.AccumulatorTuple(ErrorAccumulator())
        )
        @test_throws ErrorAccumulatorException LogDensityProblems.logdensity(ldf, [0.0])
    end
end

@testset "AbstractPPL.prepare on a model" begin
    model = DynamicPPL.TestUtils.demo_dot_assume_observe()
    @testset "$transform" for transform in (UnlinkAll(), LinkAll())
        x = rand(LogDensityFunction(model, getlogjoint_internal, transform))
        ldf = AbstractPPL.prepare(model, x; transform)
        @test ldf isa LogDensityFunction
        @test ldf.transform_strategy == transform
        @test @inferred(ldf(x)) == LogDensityProblems.logdensity(ldf, x)
        @testset "$adtype" for adtype in (AutoForwardDiff(), AutoMooncake())
            ldf = AbstractPPL.prepare(model, x; transform, adtype)
            value, grad = @inferred AbstractPPL.value_and_gradient!!(ldf, x)
            # P4: copy `grad` before the next call; it may alias internal storage.
            grad = copy(grad)
            @test AbstractPPL.value_and_gradient!!(ldf, x) == (value, grad)
            @test (value, grad) == LogDensityProblems.logdensity_and_gradient(ldf, x)
            @test_throws DimensionMismatch AbstractPPL.value_and_gradient!!(ldf, [x; 0.0])
            value32 = first(AbstractPPL.value_and_gradient!!(ldf, Float32.(x)))
            @test value32 ≈ value rtol = sqrt(eps(Float32))
        end
    end

    vals = DynamicPPL.TestUtils.rand_prior_true(model)
    # The unlinked vector holds `s` then `m`.
    x = [vals.s; vals.m]
    ldf = AbstractPPL.prepare(model, x; density=getloglikelihood)
    @test ldf(x) ≈ loglikelihood(model, vals)
    @test_throws DimensionMismatch ldf(x[1:(end - 1)])
    @test_throws DimensionMismatch AbstractPPL.prepare(model, [x; 0.0])
    @test_throws ArgumentError AbstractPPL.value_and_gradient!!(ldf, x)
    @test_throws ArgumentError AbstractPPL.prepare(model, vals)

    o = OffsetArray(x, 0:(length(x) - 1))
    @test_throws DimensionMismatch AbstractPPL.prepare(model, o)
    @test_throws DimensionMismatch ldf(o)

    @model f32() = y ~ Normal(0.0f0, 1.0f0)
    ldf32 = AbstractPPL.prepare(f32(), Float32[0]; adtype=AutoForwardDiff())
    # 0.1 is not exact in Float32; 0.5 is.
    @test_throws ArgumentError AbstractPPL.value_and_gradient!!(ldf32, [0.1])
    @test first(AbstractPPL.value_and_gradient!!(ldf32, [0.5])) ≈ ldf32([0.5])
end

@testset "rand() on LogDensityFunction interface" begin
    # Check that we can call rand
    @model function f()
        return x ~ Normal()
    end

    isa_single_float_vector(r) = r isa Vector{Float64} && length(r) == 1

    # It's hard to really *test* the output of rand
    @testset for init_strategy in (InitFromPrior(), InitFromUniform())
        @testset for tfm_strategy in (UnlinkAll(), LinkAll())
            rng = StableRNG(468)
            model = f()
            ldf = LogDensityFunction(model, getlogjoint_internal, tfm_strategy)
            rands = [Base.rand(rng, ldf, init_strategy) for _ in 1:1000]
            @test all(isa_single_float_vector, rands)
            @test mean(stack(rands)) ≈ 0.0 atol = 0.1
        end
    end

    # Check function interface
    ldf = LogDensityFunction(f())
    @test isa_single_float_vector(rand(ldf))
    @test isa_single_float_vector(rand(ldf, InitFromPrior()))
    @test isa_single_float_vector(rand(Xoshiro(468), ldf))
    @test isa_single_float_vector(rand(Xoshiro(468), ldf, InitFromPrior()))
end

@testset "Conversions to/from vectors" begin
    xdist, ydist = LogNormal(), Dirichlet(ones(3))
    @model function f()
        x ~ xdist
        y ~ ydist
        return nothing
    end
    model = f()

    xraw, yraw = 0.5, [0.2, 0.3, 0.5]
    raw_values = @vnt begin
        x := xraw
        y := yraw
    end

    function manual_make_vec(transform_strategy)
        # Manually construct the vector of values that we're interested in. This function
        # assumes that `x` will come before `y` in the LDF!
        xvec = if target_transform(transform_strategy, @varname(x)) isa DynamicLink
            Bijectors.VectorBijectors.to_linked_vec(xdist)(xraw)
        else
            Bijectors.VectorBijectors.to_vec(xdist)(xraw)
        end
        yvec = if target_transform(transform_strategy, @varname(y)) isa DynamicLink
            Bijectors.VectorBijectors.to_linked_vec(ydist)(yraw)
        else
            Bijectors.VectorBijectors.to_vec(ydist)(yraw)
        end
        return vcat(xvec, yvec)
    end

    @testset "$transform_strategy" for transform_strategy in (
        UnlinkAll(),
        LinkAll(),
        LinkSome(Set([@varname(x)]), UnlinkAll()),
        UnlinkSome(Set([@varname(x)]), LinkAll()),
    )
        ldf = LogDensityFunction(model, getlogjoint_internal, transform_strategy)

        @testset "InitFromVector -> raw values" begin
            # Test that initialising a model with `InitFromVector` will generate the correct
            # raw values.
            vec = manual_make_vec(transform_strategy)
            init_strategy = InitFromVector(vec, ldf)
            accs = VarInfo(RawValueAccumulator(false))
            _, accs = init!!(model, accs, init_strategy, UnlinkAll())
            new_raw_values = get_raw_values(accs)
            @test new_raw_values[@varname(x)] ≈ xraw
            @test new_raw_values[@varname(y)] ≈ yraw

            @testset "Throws an error if vector has wrong length" begin
                @test_throws ArgumentError InitFromVector(randn(100), ldf)
                @test_throws ArgumentError InitFromVector(Float64[], ldf)
            end
        end

        @testset "Raw values -> vector" begin
            # Test that initialising a model with raw values allows us to generate the right
            # vector (either indirectly via VectorValueAccumulator and to_vector_params, or
            # directly via VectorParamAccumulator).
            init_strategy = InitFromParams(raw_values)
            accs = VarInfo(VectorValueAccumulator(), VectorParamAccumulator(ldf))
            _, accs = init!!(model, accs, init_strategy, transform_strategy)

            vecvals = get_vector_values(accs)
            vec = to_vector_params(vecvals, ldf)
            @test vec ≈ manual_make_vec(transform_strategy)

            vecparams = get_vector_params(accs)
            @test vecparams ≈ manual_make_vec(transform_strategy)

            # This isn't really 'random' since the init strategy fully determines the
            # output, but we can check it
            @test Base.rand(ldf, init_strategy) ≈ manual_make_vec(transform_strategy)

            @testset "Throws an error if transform strategy doesn't line up" begin
                if transform_strategy != UnlinkAll()
                    accs = VarInfo(VectorValueAccumulator())
                    _, accs = init!!(model, accs, InitFromPrior(), UnlinkAll())
                    vecvals = get_vector_values(accs)
                    @test_throws ArgumentError to_vector_params(vecvals, ldf)

                    accs = VarInfo(VectorParamAccumulator(ldf))
                    @test_throws ArgumentError init!!(
                        model, accs, InitFromPrior(), UnlinkAll()
                    )
                end
            end

            @testset "Throws an error if there are extra variables" begin
                @model function extra_var_model()
                    x ~ xdist
                    y ~ ydist
                    return z ~ Normal()
                end
                extra_model = extra_var_model()

                accs = VarInfo(VectorValueAccumulator())
                _, accs = init!!(extra_model, accs, InitFromPrior(), transform_strategy)
                vecvals = get_vector_values(accs)
                @test_throws ArgumentError to_vector_params(vecvals, ldf)

                accs = VarInfo(VectorParamAccumulator(ldf))
                @test_throws KeyError init!!(
                    extra_model, accs, InitFromPrior(), transform_strategy
                )
            end

            @testset "Throws an error if there aren't enough variables" begin
                @model function fewer_var_model()
                    return x ~ xdist
                end
                fewer_model = fewer_var_model()

                accs = VarInfo(VectorValueAccumulator())
                _, accs = init!!(fewer_model, accs, InitFromPrior(), transform_strategy)
                vecvals = get_vector_values(accs)
                @test_throws ArgumentError to_vector_params(vecvals, ldf)

                accs = VarInfo(VectorParamAccumulator(ldf))
                _, accs = init!!(fewer_model, accs, InitFromPrior(), transform_strategy)
                @test_throws ArgumentError get_vector_params(accs)
            end

            @testset "Throws an error if the variable lengths aren't right" begin
                @model function different_var_model()
                    x ~ xdist
                    return y ~ Dirichlet(ones(4))  # as opposed to ones(3)
                end
                different_model = different_var_model()

                accs = VarInfo(VectorValueAccumulator())
                _, accs = init!!(different_model, accs, InitFromPrior(), transform_strategy)
                vecvals = get_vector_values(accs)
                @test_throws ArgumentError to_vector_params(vecvals, ldf)

                accs = VarInfo(VectorParamAccumulator(ldf))
                @test_throws ArgumentError init!!(
                    different_model, accs, InitFromPrior(), transform_strategy
                )
            end
        end

        @testset "Roundtrip" begin
            # Test that we can roundtrip from vector -> raw values -> vector
            vec = manual_make_vec(transform_strategy)
            init_strategy = InitFromVector(vec, ldf)

            accs = VarInfo(VectorValueAccumulator(), VectorParamAccumulator(ldf))
            _, accs = init!!(model, accs, init_strategy, transform_strategy)
            new_vecvals = get_vector_values(accs)
            new_vec = to_vector_params(new_vecvals, ldf)
            @test new_vec ≈ vec

            new_vec_params = get_vector_params(accs)
            @test new_vec_params ≈ vec
        end
    end
end

@testset "LogDensityFunction: Type stability" begin
    @testset "$(m.f)" for m in DynamicPPL.TestUtils.ALL_MODELS
        @testset "$tfm_strategy" for tfm_strategy in (UnlinkAll(), LinkAll())
            ldf = DynamicPPL.LogDensityFunction(
                m, DynamicPPL.getlogjoint_internal, tfm_strategy
            )
            x = rand(ldf)
            # The below type inference fails on v1.10.
            skip = (VERSION < v"1.11.0" && m.f === DynamicPPL.TestUtils.demo_nested_colons)
            @test begin
                @inferred LogDensityProblems.logdensity(ldf, x)
                true
            end skip = skip
        end
    end

    @testset "argument removals through submodels" begin
        @model function entries(y)
            for i in eachindex(y)
                y[i] ~ Normal()
            end
        end
        @model function parent(child)
            m ~ Normal()
            return a ~ to_submodel(child)
        end
        @model grandparent(child) = b ~ to_submodel(child)
        child = entries(Union{Missing,Float64}[1.0, missing])
        absent = entries(fill(missing, 2))
        for model in (
            unfix(parent(entries([1.0, 2.0]))),
            unfix(parent(child)),
            unfix(parent(fix(child, @varname(y[2]) => 1.0))),
            decondition(parent(child)),
            unfix(fix(parent(absent), @varname(a.y[2]) => 1.0)),
            unfix(fix(grandparent(parent(absent)), @varname(b.a.y[2]) => 1.0)),
            unfix(grandparent(fix(parent(absent), @varname(a.y[2]) => 1.0))),
        )
            ldf = LogDensityFunction(model, getlogjoint_internal, UnlinkAll())
            @test @inferred(LogDensityProblems.logdensity(ldf, rand(Xoshiro(1), ldf))) isa
                Float64
        end
    end

    # See https://github.com/TuringLang/DynamicPPL.jl/pull/1427.
    @testset "nested to_submodel return values" begin
        @testset "$(nameof(model.f))" for model in (
            issue_2844_nested_outer(), issue_2844_nested_outer_deep()
        )
            @testset "$tfm_strategy" for tfm_strategy in (UnlinkAll(), LinkAll())
                ldf = DynamicPPL.LogDensityFunction(
                    model, DynamicPPL.getlogjoint_internal, tfm_strategy
                )
                x = rand(ldf)
                @test @inferred(LogDensityProblems.logdensity(ldf, x)) isa Float64
            end
        end
    end
end

@testset "LogDensityFunction: performance" begin
    # Evaluating these three models should not lead to any allocations (but only when
    # not using TSVI).
    @model function f()
        x ~ Normal()
        return 1.0 ~ Normal(x)
    end
    @model function submodel_inner()
        m ~ Normal(0, 1)
        s ~ Exponential()
        return (m=m, s=s)
    end
    # Note that for the allocation tests to work on this one, `inner` has
    # to be passed as an argument to `submodel_outer`, instead of just
    # being called inside the model function itself
    @model function submodel_outer(inner)
        params ~ to_submodel(inner)
        y ~ Normal(params.m, params.s)
        return 1.0 ~ Normal(y)
    end
    # A submodel nested inside another submodel; see
    # https://github.com/TuringLang/DynamicPPL.jl/pull/1427.
    @model function submodel_middle(inner)
        mid ~ to_submodel(inner)
        return (m=mid.m, s=mid.s)
    end
    @model submodel_conditioned(inner, s) = params ~ to_submodel(inner | (; s))
    @model function submodel_record()
        x = (a=(b=0.0, c=0.0),)
        x.a.b ~ Normal()
        return x.a.c ~ Normal()
    end
    @model submodel_nested(inner, s) = params ~ to_submodel(inner | (x=(a=(b=s,),),))
    @model function submodel_fixed(inner)
        m ~ Normal()
        return outer ~ to_submodel(fix(inner, @varname(params.m) => m))
    end
    @testset for model in (
        f(),
        submodel_inner() | (; s=0.0),
        submodel_conditioned(submodel_inner(), 1.0),
        submodel_nested(submodel_record(), 1.0),
        submodel_fixed(submodel_conditioned(submodel_inner(), 1.0)),
        submodel_outer(submodel_inner()),
        submodel_outer(submodel_middle(submodel_inner())),
    )
        @testset for tfm_strategy in (UnlinkAll(), LinkAll())
            ldf = DynamicPPL.LogDensityFunction(model, getlogjoint_internal, tfm_strategy)
            x = rand(ldf)
            bench = median(@be LogDensityProblems.logdensity($ldf, $x))
            @test iszero(bench.allocs)
        end
    end
end

@testset "AD with LogDensityFunction" begin
    # Used as the ground truth that others are compared against.
    ref_adtype = AutoForwardDiff()

    test_adtypes = [AutoForwardDiff(), AutoMooncake(; config=nothing)]

    @testset "Correctness" begin
        @testset "$(m.f)" for m in DynamicPPL.TestUtils.ALL_MODELS
            f = LogDensityFunction(m, getlogjoint_internal, LinkAll())
            x = rand(f)

            # Calculate reference logp + gradient of logp using ForwardDiff
            ref_ad_result = run_ad(m, ref_adtype; params=x, test=NoTest())
            ref_logp, ref_grad = ref_ad_result.value_actual, ref_ad_result.grad_actual

            @testset "$adtype" for adtype in test_adtypes
                @info "Testing AD on: $(m.f) - $adtype"

                @test run_ad(
                    m, adtype; params=x, test=WithExpectedResult(ref_logp, ref_grad)
                ) isa Any
            end
        end
    end

    @testset "logdensity_and_gradient with views" begin
        # This test ensures that you can call `logdensity_and_gradient` with an array
        # type that isn't the same as the one used in the gradient preparation.
        @model function f()
            x ~ Normal()
            return y ~ Normal()
        end
        @testset "$adtype" for adtype in test_adtypes
            x = randn(2)
            ldf = LogDensityFunction(f(); adtype)
            logp, grad = LogDensityProblems.logdensity_and_gradient(ldf, x)
            logp_view, grad_view = LogDensityProblems.logdensity_and_gradient(
                ldf, (@view x[:])
            )
            @test logp == logp_view
            @test grad == grad_view
        end
    end

    @testset "argument bindings and `missing` entries" begin
        @model child(x) = (x[1] ~ Normal(); x[2] ~ Normal())
        @model function body_condition(inner, v)
            m ~ Normal()
            return a ~ to_submodel(condition(inner, @varname(x[1]) => v))
        end
        @model built(x) = a ~ to_submodel(child(x))
        @model function body_fix(inner)
            m ~ Normal()
            return a ~ to_submodel(fix(inner, @varname(x[1]) => m))
        end
        @model function observe_whole(x)
            m ~ Normal()
            return x ~ MvNormal(fill(m, 2), I)
        end
        @model function tuple_entries(y)
            m ~ Normal()
            for i in eachindex(y)
                y[i] ~ Normal(m)
            end
        end
        @model function chunks(y)
            m ~ Normal()
            for i in 1:2:length(y)
                y[i:(i + 1)] ~ MvNormal(fill(m, 2), I)
            end
        end
        inner = decondition(child(zeros(2)))
        # `body_condition` writes an `Int` and a `Float64` into `Float64` storage.
        @testset "$(model.f)" for (model, x) in (
            (body_condition(inner, 1), [0.3, -0.2]),
            (body_condition(inner, 1.0), [0.3, -0.2]),
            (body_condition(child([missing, 2.0]), 1.0), [0.3]),
            (body_fix(child([missing, 2.0])), [0.3]),
            (built(Union{Missing,Float64}[missing, 2.0]), [0.3]),
            (observe_whole(Union{Missing,Float64}[1.0, 2.0]), [0.3]),
            (tuple_entries((1.0, missing, 3.0)), [0.3, 0.7]),
            # Draws at a range of `Float64` data widen it to hold AD numbers.
            (decondition(chunks([0.1, 0.2, 0.3, 0.4]), @varname(y[1:2])), [0.3, 0.7, -0.2]),
        )
            ref = run_ad(model, ref_adtype; params=x, test=NoTest())
            expected = WithExpectedResult(ref.value_actual, ref.grad_actual)
            @testset "$adtype" for adtype in test_adtypes
                @test run_ad(model, adtype; params=x, test=expected) isa Any
            end
        end
    end

    # Test that various different ways of specifying array types as arguments work with all
    # ADTypes.
    @testset "Array argument types" begin
        test_m = randn(2, 3)

        function eval_logp_and_grad(model, m, adtype)
            ldf = LogDensityFunction(model(); adtype=adtype)
            return LogDensityProblems.logdensity_and_gradient(ldf, m[:])
        end

        @model function scalar_matrix_model((::Type{T})=Float64) where {T<:Real}
            m = Matrix{T}(undef, 2, 3)
            return m ~ filldist(MvNormal(zeros(2), I), 3)
        end

        scalar_matrix_model_reference = eval_logp_and_grad(
            scalar_matrix_model, test_m, ref_adtype
        )

        @model function matrix_model((::Type{T})=Matrix{Float64}) where {T}
            m = T(undef, 2, 3)
            return m ~ filldist(MvNormal(zeros(2), I), 3)
        end

        matrix_model_reference = eval_logp_and_grad(matrix_model, test_m, ref_adtype)

        @model function scalar_array_model((::Type{T})=Float64) where {T<:Real}
            m = Array{T}(undef, 2, 3)
            return m ~ filldist(MvNormal(zeros(2), I), 3)
        end

        scalar_array_model_reference = eval_logp_and_grad(
            scalar_array_model, test_m, ref_adtype
        )

        @model function array_model((::Type{T})=Array{Float64}) where {T}
            m = T(undef, 2, 3)
            return m ~ filldist(MvNormal(zeros(2), I), 3)
        end

        array_model_reference = eval_logp_and_grad(array_model, test_m, ref_adtype)

        @testset "$adtype" for adtype in test_adtypes
            scalar_matrix_model_logp_and_grad = eval_logp_and_grad(
                scalar_matrix_model, test_m, adtype
            )
            @test scalar_matrix_model_logp_and_grad[1] ≈ scalar_matrix_model_reference[1]
            @test scalar_matrix_model_logp_and_grad[2] ≈ scalar_matrix_model_reference[2]
            matrix_model_logp_and_grad = eval_logp_and_grad(matrix_model, test_m, adtype)
            @test matrix_model_logp_and_grad[1] ≈ matrix_model_reference[1]
            @test matrix_model_logp_and_grad[2] ≈ matrix_model_reference[2]
            scalar_array_model_logp_and_grad = eval_logp_and_grad(
                scalar_array_model, test_m, adtype
            )
            @test scalar_array_model_logp_and_grad[1] ≈ scalar_array_model_reference[1]
            @test scalar_array_model_logp_and_grad[2] ≈ scalar_array_model_reference[2]
            array_model_logp_and_grad = eval_logp_and_grad(array_model, test_m, adtype)
            @test array_model_logp_and_grad[1] ≈ array_model_reference[1]
            @test array_model_logp_and_grad[2] ≈ array_model_reference[2]
        end
    end
end

@testset "LogDensityFunction: fix_transforms correctness" begin
    # Helper function to check whether the AllFixed type parameter on LogDensityFunction is
    # set correctly.
    function has_all_fixed_transforms(
        ::LogDensityFunction{M,A,L,F,V,D,X,C,AF}
    ) where {M,A,L,F,V,D,X,C,AF}
        return AF
    end

    @testset "$(m.f)" for m in DynamicPPL.TestUtils.DEMO_MODELS
        @testset "$strategy" for strategy in (UnlinkAll(), LinkAll())
            ldf_dynamic = LogDensityFunction(m, getlogjoint_internal, strategy)
            ldf_fixed = LogDensityFunction(
                m, getlogjoint_internal, strategy; fix_transforms=true
            )
            @test has_all_fixed_transforms(ldf_fixed)
            # Check that the transform strategy does contain fixed transforms
            tfm_strategy = ldf_fixed.transform_strategy
            @test tfm_strategy isa WithTransforms
            transforms_vnt = tfm_strategy.transforms
            for v in DynamicPPL.TestUtils.varnames(m)
                @test transforms_vnt[v] isa DynamicPPL.FixedTransform
            end
            # Check that log-density evaluation is correct
            θ = rand(ldf_dynamic)
            @test LogDensityProblems.logdensity(ldf_fixed, θ) ≈
                LogDensityProblems.logdensity(ldf_dynamic, θ)
        end
    end
end

@testset "LogDensityAt deprecation shim" begin
    @model tiny() = x ~ Normal()
    ldf = LogDensityFunction(tiny())
    vnt = DynamicPPL.get_all_ranges_and_transforms(ldf)
    ts = ldf.transform_strategy
    accs = ldf._accs
    result = @test_logs (:warn, r"deprecated") DynamicPPL.LogDensityAt(
        ldf.model, DynamicPPL.getlogjoint_internal, vnt, ts, accs
    )
    @test result isa AbstractPPL.Evaluators.VectorEvaluator
end

struct _CustomMultiFieldLogProbAcc{T<:Real} <: DynamicPPL.LogProbAccumulator{T}
    logp::T
    tag::Symbol
end
DynamicPPL.logp(acc::_CustomMultiFieldLogProbAcc) = acc.logp
DynamicPPL.accumulator_name(::Type{<:_CustomMultiFieldLogProbAcc}) = :CustomMultiField

@testset "LogDensityFunction: pre-promoting LogProbAccumulators under AD" begin
    @model function loop_obs(y)
        μ ~ Normal(0, 1)
        for i in eachindex(y)
            y[i] ~ Normal(μ, 1)
        end
    end
    y = [1.0, -0.5, 0.25, 0.75]
    m = loop_obs(y)
    ldf = LogDensityFunction(m, getlogjoint_internal, LinkAll(); adtype=AutoForwardDiff())
    lp, g = @inferred LogDensityProblems.logdensity_and_gradient(ldf, [0.3])
    @test lp ≈ logpdf(Normal(0, 1), 0.3) + sum(logpdf.(Normal(0.3, 1), y))
    @test g ≈ [-0.3 + sum(y .- 0.3)]

    # Direct checks on `_promote_logprob_acc`: concrete promotion, NoLogProb preservation,
    # abstract parameter eltype fallback, multi-field subsampling accumulators, and
    # non-LogProbAccumulator / custom multi-field subtype passthrough.
    D = ForwardDiff.Dual{Nothing,Float64,2}
    @test DynamicPPL._promote_logprob_acc(LogPriorAccumulator(0.0), Float64) ===
        LogPriorAccumulator(0.0)
    @test DynamicPPL._promote_logprob_acc(LogPriorAccumulator(0.0), D) ===
        LogPriorAccumulator(zero(D))
    @test DynamicPPL._promote_logprob_acc(
        LogPriorAccumulator(DynamicPPL.NoLogProb()), D
    ) === LogPriorAccumulator(DynamicPPL.NoLogProb())
    @test DynamicPPL._promote_logprob_acc(LogPriorAccumulator(0.0), Real) ===
        LogPriorAccumulator(0.0)
    raw_acc = RawValueAccumulator(false)
    @test DynamicPPL._promote_logprob_acc(raw_acc, D) === raw_acc
    custom_acc = _CustomMultiFieldLogProbAcc(0.0, :custom)
    @test DynamicPPL._promote_logprob_acc(custom_acc, D) === custom_acc

    # Multi-field subsampling accumulators preserve all metadata fields when promoted.
    obs = @varname(y)
    ip = DynamicPPL.IndependentLogPriorAccumulator(obs, Val(true))
    ij = DynamicPPL.IndependentLogJacobianAccumulator(obs)
    il = DynamicPPL.IndependentLogLikelihoodAccumulator(obs, 2.0, 2, 4, 1:2, Val(true))
    @test DynamicPPL._promote_logprob_acc(ip, Float64) === ip
    @test DynamicPPL._promote_logprob_acc(ij, Float64) === ij
    @test DynamicPPL._promote_logprob_acc(il, Float64) === il
    @test DynamicPPL._promote_logprob_acc(ip, D) ===
        DynamicPPL.IndependentLogPriorAccumulator{D,typeof(obs),true}(zero(D), obs, false)
    @test DynamicPPL._promote_logprob_acc(ij, D) ===
        DynamicPPL.IndependentLogJacobianAccumulator{D,typeof(obs)}(zero(D), obs, false)
    @test DynamicPPL._promote_logprob_acc(il, D) ===
        DynamicPPL.IndependentLogLikelihoodAccumulator{
        D,typeof(obs),Float64,UnitRange{Int},true
    }(
        zero(D), obs, 2.0, 2, 4, 1:2, 0
    )

    # Abstract-eltype input vector (`Real[...]`) still evaluates cleanly.
    @test LogDensityProblems.logdensity(ldf, Real[0.3]) ≈ lp
end

end
