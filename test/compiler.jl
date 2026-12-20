module DynamicPPLCompilerTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using Distributions
using DynamicPPL
using FillArrays: Fill
using DimensionalData: DimensionalData as DD
using ForwardDiff: ForwardDiff
using REPL: REPL
using LinearAlgebra: I
using OffsetArrays: OffsetArray
using Random: Random
using Test

macro custom(expr)
    (Meta.isexpr(expr, :call, 3) && expr.args[1] === :~) || error("incorrect macro usage")
    quote
        $(esc(expr.args[2])) = 0.0
    end
end

macro mymodel1(ex)
    # check if expression was modified by the DynamicPPL "compiler"
    if ex == :(y ~ Uniform())
        return esc(:(x ~ Normal()))
    else
        return esc(:(z ~ Exponential()))
    end
end

struct MyModelStruct{T}
    x::T
end
Base.:~(x, y::MyModelStruct) = y.x
macro mymodel2(ex)
    # check if expression was modified by the DynamicPPL "compiler"
    if ex == :(y ~ Uniform())
        # Just returns 42
        return :(4 ~ MyModelStruct(42))
    else
        return :(return -1)
    end
end

# Used to test sampling of immutable types.
struct MyCoolStruct{T}
    a::T
end

module Issue537 end

module NoImportDPPLTest
    using Distributions
    using DynamicPPL: @model, fix, condition, VarNamedTuple, to_submodel
    using Test: @testset, @test
    # This module tests that the compiler interpolates all necessary DynamicPPL identifiers so
    # that the user doesn't need to `using DynamicPPL` in order to use the model macro. This can
    # be important if e.g. the user is only loading Turing.
    # See e.g.
    # https://github.com/TuringLang/DynamicPPL.jl/issues/868
    # https://github.com/TuringLang/DynamicPPL.jl/issues/1359
    @testset "module hygiene" begin
        @model inner() = b ~ Normal()
        @model function f(w)
            w ~ Normal()
            x ~ Normal()
            y ~ Normal(x)
            z ~ Normal(y)
            return a ~ to_submodel(inner())
        end
        @test rand(f(1.0)) isa VarNamedTuple
        @test rand(f(missing)) isa VarNamedTuple
        @test rand(condition(f(1.0), (; x=2.0))) isa VarNamedTuple
        @test rand(fix(f(1.0), (; x=2.0))) isa VarNamedTuple
        @test rand(fix(f(1.0), (; a=(; b=2.0)))) isa VarNamedTuple
    end
end

@testset "compiler.jl" begin
    @testset "model macro" begin
        @model function testmodel_comp(x, y)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x ~ Normal(m, sqrt(s))
            y ~ Normal(m, sqrt(s))

            return x, y
        end
        @test length(methods(testmodel_comp)) == 2
        testmodel_comp(1.0, 1.2)

        # check if drawing from the prior works
        @model function testmodel01(x=missing)
            x ~ Normal()
            return x
        end
        f0_mm = testmodel01()
        @test mean(f0_mm() for _ in 1:1000) ≈ 0.0 atol = 0.1

        # Test #544
        @model function testmodel02(x=missing)
            if x === missing
                x = Vector{Float64}(undef, 2)
            end
            x[1] ~ Normal()
            x[2] ~ Normal()
            return x
        end
        f0_mm = testmodel02()
        @test all(x -> isapprox(x, 0; atol=0.1), mean(f0_mm() for _ in 1:1000))

        @model function testmodel03(x=missing)
            x ~ Bernoulli(0.5)
            return x
        end
        f01_mm = testmodel03()
        @test mean(f01_mm() for _ in 1:1000) ≈ 0.5 atol = 0.1

        # test if we get the correct return values
        @model function testmodel1(x1, x2)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x1 ~ Normal(m, sqrt(s))
            x2 ~ Normal(m, sqrt(s))

            return x1, x2
        end
        @test length(methods(testmodel1)) == 2
        f1_mm = testmodel1(1.0, 10.0)
        @test f1_mm() == (1, 10)

        # alternatives with keyword arguments
        testmodel1kw(; x1, x2) = testmodel1(x1, x2)
        f1_mm = testmodel1kw(; x1=1.0, x2=10.0)
        @test f1_mm() == (1, 10)

        @model function testmodel2(; x1, x2)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x1 ~ Normal(m, sqrt(s))
            x2 ~ Normal(m, sqrt(s))

            return x1, x2
        end
        @test length(methods(testmodel2)) == 2
        f1_mm = testmodel2(; x1=1.0, x2=10.0)
        @test f1_mm() == (1, 10)

        @info "Testing the compiler's ability to catch bad models..."

        # Test for assertions in observe statements.
        @model function brokentestmodel_observe1(x1, x2)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x1 ~ Normal(m, sqrt(s))
            x2 ~ x1 + 2

            return x1, x2
        end

        btest = brokentestmodel_observe1(1.0, 2.0)
        @test_throws ArgumentError btest()

        @model function brokentestmodel_observe2(x)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x = Vector{Float64}(undef, 2)
            x ~ [Normal(m, sqrt(s)), 2.0]

            return x
        end

        btest = brokentestmodel_observe2([1.0, 2.0])
        @test_throws ArgumentError btest()

        # Test for assertions in assume statements.
        @model function brokentestmodel_assume1()
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x1 ~ Normal(m, sqrt(s))
            x2 ~ x1 + 2

            return x1, x2
        end

        btest = brokentestmodel_assume1()
        @test_throws ArgumentError btest()

        @model function brokentestmodel_assume2()
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))

            x = Vector{Float64}(undef, 2)
            x ~ [Normal(m, sqrt(s)), 2.0]

            return x
        end

        btest = brokentestmodel_assume2()
        @test_throws ArgumentError btest()

        # Test missing input arguments
        @model function testmodel_missing1(x)
            x ~ Bernoulli(0.5)
            return x
        end
        @test_throws MethodError testmodel_missing1()

        # Test missing initialization for vector observation turned parameter
        @model function testmodel_missing2(x)
            x[1] ~ Bernoulli(0.5)
            return x
        end
        @test_throws "has no storage" testmodel_missing2(missing)()

        # Test use of internal names
        @model function testmodel_missing3(x)
            x[1] ~ Bernoulli(0.5)
            global varinfo_ = __varinfo__
            global model_ = __model__
            global lp = getlogjoint(__varinfo__)
            return x
        end
        model = testmodel_missing3([1.0])
        varinfo = VarInfo(model)
        @test getlogjoint(varinfo) == lp
        @test varinfo_ isa AbstractVarInfo
        # During the model evaluation, its leaf context is changed to an InitContext, so
        # `model_` is not going to be equal to `model`. We can still check equality of `f`
        # though.
        @test model_.f === model.f
        @test model_.context isa DynamicPPL.InitContext
        @test model_.context.rng isa Random.AbstractRNG

        # disable warnings
        @model function testmodel_missing4(x)
            x[1] ~ Bernoulli(0.5)
            global varinfo_ = __varinfo__
            global model_ = __model__
            global lp = getlogjoint(__varinfo__)
            return x
        end false
        lpold = lp
        model = testmodel_missing4([1.0])
        varinfo = VarInfo(model)
        @test getlogjoint(varinfo) == lp == lpold

        # test DPPL#61
        @model function testmodel_missing5(z)
            m ~ Normal()
            z[1:end] ~ MvNormal(fill(m, length(z)), I)
            return m
        end
        model = testmodel_missing5(rand(10))
        @test all(z -> isapprox(z, 0; atol=0.2), mean(model() for _ in 1:1000))

        # test Turing#1464
        @model function gdemo(x)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, sqrt(s))
            for i in eachindex(x)
                x[i] ~ Normal(m, sqrt(s))
            end
        end
        x = [1.0, missing]
        VarInfo(gdemo(x))
        @test ismissing(x[2])

        # https://github.com/TuringLang/Turing.jl/issues/1464#issuecomment-731153615
        vi = VarInfo(gdemo(x))
        @test !haskey(vi, @varname(x[1]))
        @test haskey(vi, @varname(x[2]))
        vi = VarInfo(gdemo(x))
        @test !haskey(vi, @varname(x[1]))
        @test haskey(vi, @varname(x[2]))

        # Non-array variables
        @model function testmodel_nonarray(x, y)
            s ~ InverseGamma(2, 3)
            m ~ Normal(0, √s)
            for i in 1:(length(x.a) - 1)
                x.a[i] ~ Normal(m, √s)
            end

            # Dynamic indexing
            x.a[end] ~ Normal(100.0, 1.0)

            # Immutable set
            y.a ~ Normal()

            # Dotted
            z = Vector{Float64}(undef, 3)
            z[1:2] .~ Normal()
            z[end:end] .~ Normal()

            return (; s=s, m=m, x=x, y=y, z=z)
        end

        m_nonarray = testmodel_nonarray(
            MyCoolStruct([missing, missing]), MyCoolStruct(missing)
        )
        result = m_nonarray()
        @test !any(ismissing, result.x.a)
        @test result.y.a !== missing
        @test result.x.a[end] > 10
        @test Set(keys(VarInfo(m_nonarray))) == Set([
            @varname(m),
            @varname(s),
            @varname(x.a[1]),
            @varname(y.a),
            # this is the x.a[end]
            @varname(x.a[2]),
            # this is z[1:2] but dot-tilde'd
            @varname(z[1]),
            @varname(z[2]),
            # this is z[end:end]
            @varname(z[3])
        ])

        # Ensure that we can work with `Vector{Real}(undef, N)` which is the
        # reason why we're using `BangBang.prefermutation` in `src/compiler.jl`
        # rather than the default from Setfield.jl.
        # Related: https://github.com/jw3126/Setfield.jl/issues/157
        @model function vdemo()
            x = Vector{Real}(undef, 10)
            for i in eachindex(x)
                x[i] ~ Normal(0, sqrt(4))
            end

            return x
        end
        x = vdemo()()
        @test all((isassigned(x, i) for i in eachindex(x)))

        @testset "tuple Index nodes" begin
            @model function tuple_local()
                x = (0.0, 0.0)
                x[1] ~ Normal()
                x[2] ~ Normal()
                return x
            end
            draw = rand(Random.Xoshiro(1), tuple_local())
            @test collect(keys(draw)) == [@varname(x[1]), @varname(x[2])]
            @test [draw[@varname(x[1])], draw[@varname(x[2])]] ==
                rand(Random.Xoshiro(1), Normal(), 2)
            @test fix(tuple_local(); x=(1.0, 2.0))(Random.Xoshiro(1)) == (1.0, 2.0)
            fixed = fix(tuple_local(); x=(1.0f0, big"2.0"))(Random.Xoshiro(1))
            @test fixed isa Tuple{Float32,BigFloat} && fixed == (1.0f0, 2.0)
            @model lkj() = x ~ LKJCholesky(2, 1.0)
            msg = "a tuple value for `x` cannot supply an `LKJCholesky` factor"
            @test_throws ArgumentError(msg) DynamicPPL.init!!(
                lkj(), VarInfo(), InitFromParams(draw), UnlinkAll()
            )

            # The first draw leaves the mixed tuple `(missing, draw)` before the next tilde.
            @model function tuple_argument(x)
                x[2] ~ Normal()
                x[1] ~ Normal()
                return x
            end
            draw = rand(Random.Xoshiro(1), tuple_argument((missing, missing)))
            @test collect(keys(draw)) == [@varname(x[1]), @varname(x[2])]
            vi = VarInfo(Random.Xoshiro(1), tuple_argument((missing, 1.0)))
            @test collect(keys(vi)) == [@varname(x[1])]

            model = tuple_argument((missing, missing))
            ldf = LogDensityFunction(model)
            θ = [0.5, -1.0]
            vi = VarInfo(Random.Xoshiro(1), model)
            _, vi = DynamicPPL.init!!(model, vi, InitFromVector(θ, ldf), UnlinkAll())
            @test vi[:] ≈ θ
            logdensity = Base.Fix1(DynamicPPL.LogDensityProblems.logdensity, ldf)
            @test ForwardDiff.gradient(logdensity, θ) ≈ -θ
        end
    end

    # Test that that using @. to stop unwanted broadcasting on the RHS works.
    @testset "@. ~ with interpolation" begin
        @model function at_dot_with_interpolation()
            x = Vector{Float64}(undef, 2)
            # Without the interpolation the RHS would turn into `Normal.(sum.([1.0, 2.0]))`,
            # which would crash.
            @. x ~ $(Normal(sum([1.0, 2.0])))
        end

        # The main check is just that calling at_dot_with_interpolation() doesn't crash,
        # the check of the keys is not very important.
        @show keys(VarInfo(at_dot_with_interpolation())) == [@varname(x[1]), @varname(x[2])]
    end

    # A couple of uses of .~ that are no longer valid as of v0.35.
    @testset "old .~ syntax" begin
        @model function multivariate_dot_tilde()
            x = Vector{Float64}(undef, 2)
            x .~ MvNormal(zeros(2), I)
            return x
        end
        expected_error = ArgumentError(
            "the right-hand side of a `.~` must be a `UnivariateDistribution`"
        )
        @test_throws expected_error (multivariate_dot_tilde()(); true)

        @model function vector_dot_tilde()
            x = Vector{Float64}(undef, 2)
            x .~ [Normal(), Normal()]
            return x
        end
        expected_error = ArgumentError("""
            As of v0.35, DynamicPPL does not allow arrays of distributions in `.~`. \
            Please use `product_distribution` instead, or write a loop if necessary. \
            See https://github.com/TuringLang/DynamicPPL.jl/releases/tag/v0.35.0 for more \
            details.\
            """)
        @test_throws expected_error (vector_dot_tilde()(); true)
    end

    @testset "nested model" begin
        function makemodel(p)
            @model function testmodel(x)
                x[1] ~ Bernoulli(p)
                global lp = getlogjoint(__varinfo__)
                return x
            end
            return testmodel
        end
        model = makemodel(0.5)([1.0])
        varinfo = VarInfo(model)
        @test getlogjoint(varinfo) == lp
    end

    @testset "tilde names follow the left-hand side" begin
        @model function named_site()
            y ~ Normal()
            x = y
            return x
        end
        @test only(keys(VarInfo(named_site()))) == @varname(y)
        observed = condition(named_site(); y=2.0)
        @test observed() == 2.0
        @test loglikelihood(observed, VarNamedTuple()) == logpdf(Normal(), 2.0)
    end

    @testset "custom tilde" begin
        @model demo() = begin
            $(@custom m ~ Normal())
            return m
        end
        model = demo()
        @test all(iszero(model()) for _ in 1:1000)
    end
    @testset "docstring" begin
        "This is a test"
        @model function demo(x)
            m ~ Normal()
            return x ~ Normal(m, 1)
        end

        s = @doc(demo)
        @test string(s) == "This is a test\n"

        # Verify that adding docstring didn't completely break execution of model
        m = demo(0.0)
        @test m() isa Float64
    end
    @testset "type annotations" begin
        @model function demo_without(x)
            return x ~ Normal()
        end
        @test isempty(VarInfo(demo_without(0.0)))

        @model function demo_with(x::Real)
            return x ~ Normal()
        end
        @test isempty(VarInfo(demo_with(0.0)))
    end

    @testset "macros within model" begin
        # Macro expansion
        @model function demo1()
            @mymodel1(y ~ Uniform())
        end

        @test haskey(VarInfo(demo1()), @varname(x))

        # Interpolation
        # Will fail if:
        # 1. Compiler expands `y ~ Uniform()` before expanding the macros
        #    => returns -1.
        # 2. `@mymodel` is expanded before entire `@model` has been
        #    expanded => errors since `MyModelStruct` is not a distribution,
        #    and hence `tilde_observe` errors.
        @model function demo2()
            return $(@mymodel2(y ~ Uniform()))
        end
        @test demo2()() == 42
    end

    @testset "tilde roots come from the generated body" begin
        @model interpolated_lhs(x) = ($x[1] ~ Normal(); x)
        data = Union{Missing,Float64}[missing]
        interpolated_lhs(data)()
        @test ismissing(only(data))
        @model interpolated_tilde(x, y) = ($(y ~ Normal()); x ~ Normal())
        @test_throws "is a covariate" condition(interpolated_tilde(1.0, 2.0); y=1.0)
        observed = condition(interpolated_tilde(1.0, 2.0); x=3.0)
        @test conditioned(observed)[@varname(x)] == 3.0
    end

    @testset "to_submodel" begin
        # No prefix, 1 level.
        @model function demo1(x)
            return x ~ Normal()
        end
        @model function demo2(x, y)
            _ignore ~ to_submodel(demo1(x), false)
            return y ~ Uniform()
        end
        # No observation.
        m = demo2(missing, missing)
        vi = VarInfo(m)
        ks = keys(vi)
        @test @varname(x) ∈ ks
        @test @varname(y) ∈ ks

        # Observation in top-level.
        m = demo2(missing, 1.0)
        vi = VarInfo(m)
        ks = keys(vi)
        @test @varname(x) ∈ ks
        @test @varname(y) ∉ ks

        # Observation in nested model.
        m = demo2(1000.0, missing)
        vi = VarInfo(m)
        ks = keys(vi)
        @test @varname(x) ∉ ks
        @test @varname(y) ∈ ks

        # Observe all.
        m = demo2(1000.0, 0.5)
        vi = VarInfo(m)
        ks = keys(vi)
        @test isempty(ks)

        # Check values makes sense.
        @model function demo3(x, y)
            _ignore ~ to_submodel(demo1(x), false)
            return y ~ Normal(x)
        end
        m = demo3(1000.0, missing)
        # Mean of `y` should be close to 1000.
        @test abs(mean([rand(m)[@varname(y)] for i in 1:10]) - 1000) ≤ 10

        # Prefixed submodels and usage of submodel return values.
        @model function demo_return(x)
            x ~ Normal()
            return x
        end
        @model function demo_useval(x, y)
            sub1 ~ to_submodel(demo_return(x))
            sub2 ~ to_submodel(demo_return(y))
            return z ~ Normal(sub1 + sub2 + 100, 1.0)
        end
        m = demo_useval(missing, missing)
        vi = VarInfo(m)
        ks = keys(vi)
        @test @varname(sub1.x) ∈ ks
        @test @varname(sub2.x) ∈ ks
        @test @varname(z) ∈ ks
        @test abs(mean([rand(m)[@varname(z)] for i in 1:10]) - 100) ≤ 10

        # AR1 model. Dynamic prefixing.
        @model function AR1(num_steps, α, μ, σ, ::Type{TV}=Vector{Float64}) where {TV}
            η ~ MvNormal(zeros(num_steps), I)
            δ = sqrt(1 - α^2)
            x = TV(undef, num_steps)
            x[1] = η[1]
            @inbounds for t in 2:num_steps
                x[t] = @. α * x[t - 1] + δ * η[t]
            end
            return @. μ + σ * x
        end

        @model function demo(y)
            α ~ Uniform()
            μ ~ Normal()
            σ ~ truncated(Normal(); lower=0)
            num_steps = length(y[1])
            num_obs = length(y)
            @inbounds for i in 1:num_obs
                x ~ to_submodel(DynamicPPL.prefix(AR1(num_steps, α, μ, σ), "ar1_$i"), false)
                y[i] ~ MvNormal(x, 0.01 * I)
            end
        end

        ys = [randn(10), randn(10)]
        m = demo(ys)
        vi = VarInfo(m)

        for vn in
            [@varname(α), @varname(μ), @varname(σ), @varname(ar1_1.η), @varname(ar1_2.η)]
            @test vn ∈ keys(vi)
        end
    end

    @testset "check_tilde_rhs" begin
        @test_throws ArgumentError DynamicPPL.check_tilde_rhs(randn())

        x = Normal()
        @test DynamicPPL.check_tilde_rhs(x) === x

        x = [Laplace(), Normal(), MvNormal(zeros(3), I)]
        @test DynamicPPL.check_tilde_rhs(x) === x
    end
    @testset "isliteral" begin
        @test DynamicPPL.isliteral(:([1.0]))
        @test DynamicPPL.isliteral(:([[1.0], 1.0]))
        @test DynamicPPL.isliteral(:((1.0, 1.0)))

        @test !(DynamicPPL.isliteral(:([x])))
        @test !(DynamicPPL.isliteral(:([[x], 1.0])))
        @test !(DynamicPPL.isliteral(:((x, 1.0))))
    end

    @testset "array literals" begin
        # Verify that we indeed can parse this.
        @test @model(function array_literal_model()
            # `assume` and literal `observe`
            m ~ MvNormal(zeros(2), I)
            return [10.0, 10.0] ~ MvNormal(m, 0.25 * I)
        end) isa Function

        @model function array_literal_model2()
            # `assume` and literal `observe`
            m ~ MvNormal(zeros(2), I)
            return [10.0, 10.0] ~ MvNormal(m, 0.25 * I)
        end

        @test array_literal_model2()() == [10.0, 10.0]
    end

    # https://github.com/TuringLang/DynamicPPL.jl/issues/260
    @testset "anonymous function" begin
        error = ArgumentError("anonymous functions without name are not supported")
        @test_throws LoadError(@__FILE__, (@__LINE__) + 1, error) @macroexpand begin
            @model function (x)
                return x ~ Normal()
            end
        end
        @test_throws LoadError(@__FILE__, (@__LINE__) + 1, error) @macroexpand begin
            model = @model(x -> (x ~ Normal()))
        end
    end

    @testset "dispatching with model" begin
        f(x) = false

        @model demo() = x ~ Normal()
        @test !f(demo())
        f(::Model{typeof(demo)}) = true
        @test f(demo())

        # Leads to re-definition of `demo` and trait is not affected.
        @test length(methods(demo)) == 2
        @model demo() = x ~ Normal()
        @test length(methods(demo)) == 2
        @test f(demo())

        # Ensure we can specialize on arguments.
        @model demo(x) = x ~ Normal()
        @test length(methods(demo)) == 4
        @test f(demo(1.0))
        f(::Model{typeof(demo),(:x,)}) = false
        @test !f(demo(1.0))
        @test f(demo()) # should still be `true`

        # Set it to `false` again.
        f(::Model{typeof(demo),()}) = false
        @test !f(demo())
    end

    @testset "return value" begin
        # Make sure that a return-value of `x = 1` isn't combined into
        # an attempt at a `NamedTuple` of the form `(x = 1, __varinfo__)`.
        @model empty_model() = return x = 1
        empty_vi = VarInfo()
        retval_and_vi = DynamicPPL.init!!(empty_model(), empty_vi)
        @test retval_and_vi isa Tuple{Int,typeof(empty_vi)}

        # Even if the return-value is `AbstractVarInfo`, we should return
        # a `Tuple` with `AbstractVarInfo` in the second component too.
        @model demo() = return __varinfo__
        retval, vi = DynamicPPL.init!!(demo(), VarInfo())
        @test vi == VarInfo()
        @test retval == vi

        # We should not be altering return-values other than at top-level.
        @model function demo()
            # If we also replaced this `return` inside of `f`, then the
            # final `return` would be include `__varinfo__`.
            f(x) = return x^2
            return f(1.0)
        end
        retval, vi = DynamicPPL.init!!(demo(), VarInfo())
        @test retval isa Float64

        @model demo() = x ~ Normal()
        retval, vi = DynamicPPL.init!!(demo(), VarInfo())

        # Return-value when using `to_submodel`
        @model inner() = x ~ Normal()
        @model function outer()
            return _ignore ~ to_submodel(inner())
        end
        @test outer()() isa Real

        # Edge-cases.
        # `return` in the last statement.
        # Ref: issue #511.
        @model function demo_ret_in_last_stmt(x::Bool)
            # Two different values not supporting `iterate`.
            if x
                return Val(1)
            else
                return Val(2)
            end
        end

        model_true = demo_ret_in_last_stmt(true)
        @test model_true() === Val(1)

        model_false = demo_ret_in_last_stmt(false)
        @test model_false() === Val(2)

        # `return` with `return`
        @model function demo_ret_with_ret()
            return begin
                return Val(1)
                Val(2)
            end
        end
        @test demo_ret_with_ret()() === Val(1)
    end

    @testset "issue #368: hasmissing dispatch" begin
        @test !DynamicPPL.hasmissing(typeof(Union{}[]))

        # (nested) arrays with `Missing` eltypes
        @test DynamicPPL.hasmissing(Vector{Union{Missing,Float64}})
        @test DynamicPPL.hasmissing(Matrix{Union{Missing,Real}})
        @test DynamicPPL.hasmissing(Vector{Matrix{Union{Missing,Float32}}})

        # no `Missing`
        @test !DynamicPPL.hasmissing(Vector{Float64})
        @test !DynamicPPL.hasmissing(Matrix{Real})
        @test !DynamicPPL.hasmissing(Vector{Matrix{Float32}})
    end

    @testset "issue #393: anonymous argument with type parameter" begin
        @model f_393(::Val{ispredict}=Val(false)) where {ispredict} = ispredict ? 0 : 1
        @test f_393()() == 1
        @test f_393(Val(true))() == 0
    end

    @testset "splatting of args and kwargs" begin
        @model function f_splat_test_1(x; y::T=1, kwargs...) where {T}
            x ~ Normal(y, 1)
            return x, y, T, NamedTuple(kwargs)
        end

        # Non-empty `kwargs...`.
        res = f_splat_test_1(1; z=2, w=3)()
        @test res == (1, 1, Int, (z=2, w=3))

        # Empty `kwargs...`.
        res = f_splat_test_1(1)()
        @test res == (1, 1, Int, NamedTuple())

        @model function f_splat_test_2(x, args...; y::T=1, kwargs...) where {T}
            x ~ Normal(y, 1)
            return x, args, y, T, NamedTuple(kwargs)
        end

        # Non-empty `args...` and non-empty `kwargs...`.
        res = f_splat_test_2(1, 2, 3; z=2, w=3)()
        @test res == (1, (2, 3), 1, Int, (z=2, w=3))

        # Empty `args...` and empty `kwargs...`.
        res = f_splat_test_2(1)()
        @test res == (1, (), 1, Int, NamedTuple())

        # A keyword splat on the left of `~` is observed when keywords are passed.
        @model splat_lhs(; kw...) = kw ~ product_distribution((y=Normal(),))
        @test logjoint(splat_lhs(; y=2.0), (;)) ≈ logpdf(Normal(), 2.0)
        @test collect(keys(rand(splat_lhs()))) == [@varname(kw)]
        # An unused keyword splat is a covariate.
        @test_throws "covariate" condition(f_splat_test_1(1; z=2), @varname(kwargs) => 1)

        # A positional splat on the left of `~` is observed too, and binds by element.
        @model function splat_pos(xs...)
            for i in eachindex(xs)
                xs[i] ~ Normal()
            end
            return xs
        end
        @test splat_pos(10.0, 20.0)() == (10.0, 20.0)
        @test logjoint(splat_pos(10.0, 20.0), (;)) ≈
            logpdf(Normal(), 10.0) + logpdf(Normal(), 20.0)
        @test isempty(keys(rand(splat_pos())))
        @test Set(keys(rand(decondition(splat_pos(10.0, 20.0), @varname(xs))))) ==
            Set([@varname(xs[1]), @varname(xs[2])])
        @test condition(splat_pos(1.0, 2.0), @varname(xs[1]) => 5.0)() == (5.0, 2.0)
        # Splats alongside other, default and keyword arguments.
        @model function splat_mixed(a, b=2.0, xs::Real...; k=1.0, kw...)
            a ~ Normal(b)
            for i in eachindex(xs)
                xs[i] ~ Normal(k)
            end
            kw ~ product_distribution((u=Normal(),))
            return (a, b, xs, k, kw)
        end
        mixed = splat_mixed(1.0, 3.0, 4.0; k=2.0, u=7.0)
        @test mixed() == (1.0, 3.0, (4.0,), 2.0, (u=7.0,))
        @test logjoint(mixed, (;)) ≈
            logpdf(Normal(3.0), 1.0) + logpdf(Normal(2.0), 4.0) + logpdf(Normal(), 7.0)
        @test collect(keys(rand(splat_mixed(1.0)))) == [@varname(kw)]
    end

    @testset "issue #537: model with logging" begin
        # Make sure `Module` is valid to put in a model.
        @model demo_with_module() = Issue537
        model = demo_with_module()
        @test model() === Issue537

        # And one explicit test for logging so know that is working.
        @model demo_with_logging() = @info "hi"
        model = demo_with_logging()
        @test model() === nothing
        # Make sure that the log message is present.
        @test_logs (:info, "hi") model()
    end

    @testset ":= (tracked values)" begin
        @model function demo_tracked()
            x ~ Normal()
            y := 100 + x
            return (; x, y)
        end
        @model function demo_tracked_submodel_no_prefix()
            return vals ~ to_submodel(demo_tracked(), false)
        end
        for model in [demo_tracked(), demo_tracked_submodel_no_prefix()]
            # Make sure it's runnable and `y` is present in the return-value.
            @test model() isa NamedTuple{(:x, :y)}

            # `VarInfo` should only contain `x`.
            varinfo = rand(model)
            @test haskey(varinfo, @varname(x))
            @test !haskey(varinfo, @varname(y))

            # A `RawValueAccumulator` should preserve the combined values and their
            # provenance if `include_colon_eq` is set to `true`.
            vi = VarInfo((RawValueAccumulator(true),))
            _, vi = init!!(model, vi, InitFromPrior(), UnlinkAll())
            values = get_raw_values(vi)
            parameter_values = get_parameter_values(vi)
            colon_eq_values = get_colon_eq_values(vi)
            @test haskey(values, @varname(x))
            @test haskey(values, @varname(y))
            @test haskey(parameter_values, @varname(x))
            @test !haskey(parameter_values, @varname(y))
            @test haskey(colon_eq_values, @varname(y))

            # And if include_colon_eq is set to `false`, then `values` should only contain
            # `x`.
            vi = VarInfo((RawValueAccumulator(false),))
            _, vi = init!!(model, vi, InitFromPrior(), UnlinkAll())
            values = get_raw_values(vi)
            @test haskey(values, @varname(x))
            @test !haskey(values, @varname(y))
            @test isempty(get_colon_eq_values(vi))
        end

        @model function demo_tracked_return_x()
            x ~ Normal()
            y := 100 + x
            return x
        end
        @model function demo_tracked_submodel_prefix()
            return a ~ to_submodel(demo_tracked_return_x())
        end
        @model function demo_tracked_subsubmodel_prefix()
            return b ~ to_submodel(demo_tracked_submodel_prefix())
        end
        # As above, but the variables should now have their names prefixed with `b.a`.
        model = demo_tracked_subsubmodel_prefix()
        vnt = rand(model)
        @test haskey(vnt, @varname(b.a.x))
        @test length(keys(vnt)) == 1

        vi = VarInfo((RawValueAccumulator(true),))
        _, vi = init!!(model, vi, InitFromPrior(), UnlinkAll())
        values = get_raw_values(vi)
        colon_eq_values = get_colon_eq_values(vi)
        @test haskey(values, @varname(b.a.x))
        @test haskey(values, @varname(b.a.y))
        @test haskey(colon_eq_values, @varname(b.a.y))
    end

    @testset "signature parsing + TypeWrap" begin
        @model function demo_typewrap(
            a, b=1, ::Type{T1}=Float64; c, d=2, t::Type{T2}=Int
        ) where {T1,T2}
            return (; a, b, c, d, t)
        end

        model = demo_typewrap(1; c=2)
        res = model()
        @test res == (a=1, b=1, c=2, d=2, t=DynamicPPL.TypeWrap{Int}())
    end

    @testset "Threads.@threads detection" begin
        # Check that the compiler detects when `Threads.@threads` is used inside a model

        e1 = quote
            @model function f1()
                Threads.@threads for i in 1:10
                    x[i] ~ Normal()
                end
            end
        end
        @test_logs (:warn, r"threadsafe evaluation") eval(e1)

        e2 = quote
            @model function f2()
                for j in 1:10
                    Threads.@threads for i in 1:10
                        x[i] ~ Normal()
                    end
                end
            end
        end
        @test_logs (:warn, r"threadsafe evaluation") eval(e2)

        e3 = quote
            @model function f3()
                begin
                    Threads.@threads for i in 1:10
                        x[i] ~ Normal()
                    end
                end
            end
        end
        @test_logs (:warn, r"threadsafe evaluation") eval(e3)
    end

    @testset "no try block in a model body" begin
        # Libtask cannot tape a `try` block, so one in a model body breaks every particle
        # sampler. See #1487
        has_try(::Any) = false
        has_try(e::Expr) = Meta.isexpr(e, :try) || any(has_try, e.args)

        expr = @macroexpand @model function tilde_lhs_forms(y, s)
            a ~ Normal()
            b = [exp(y), exp(y)]
            b[1] ~ Normal()
            s.x ~ Normal()
            return b .~ Normal()
        end
        @test !has_try(expr)
    end

    @testset "guarded provenance read" begin
        read = DynamicPPL.read_input_provenance
        v = [1.0, 2.0, 3.0]
        # A scalar index stays a scalar and a range becomes a view, as `@views` would give.
        @test read(Base.maybeview, v, 2) === 2.0
        @test read(Base.maybeview, v, 1:2) isa SubArray
        # An unreadable location is reported as absent rather than throwing.
        @test read(Base.maybeview, v, 9) === nothing
        @test read(Base.maybeview, Vector{Vector{Float64}}(undef, 2), 1) === nothing
        @test read(getproperty, (; a=1.0), :zzz) === nothing
        # A property that only an overloaded `getproperty` can reach is still read, which
        # an `isdefined` guard would have missed.
        struct OnlyOverloaded
            d::Dict{Symbol,Float64}
        end
        Base.getproperty(o::OnlyOverloaded, s::Symbol) = getfield(o, :d)[s]
        o = OnlyOverloaded(Dict(:x => 1.5))
        @test !isdefined(o, :x)
        @test read(getproperty, o, :x) === 1.5
    end

    @testset "Immutable data as model arguments" begin
        # https://github.com/TuringLang/DynamicPPL.jl/issues/1176
        @model function nt(data)
            m ~ Normal()
            return data.x ~ Normal(m, 1.0)
        end
        data = (; x=5.0)
        retval, vi = DynamicPPL.init!!(nt(data), VarInfo(VectorValueAccumulator()))
        @test retval == 5.0
        @test vi isa VarInfo
        @test only(DynamicPPL.getindex_internal(vi, @varname(m))) isa Real
    end

    @testset "tilde writes keep storage" begin
        @model function alias_offset()
            x = OffsetArray(Any[0.0, 0.0], 0:1)
            y = x
            x[0] ~ MvNormal(zeros(2), I)
            return y[0]
        end
        @model function alias_zero_dim()
            x = Array{Any,0}(undef)
            x[] = 0.0
            y = x
            x[] ~ MvNormal(zeros(2), I)
            return y[]
        end
        @model function zero_dim()
            x = fill(0.0)
            x[] ~ Normal()
            return x
        end
        @model function dim_keyword()
            x = DD.DimArray([0.0, 0.0], DD.X([10, 20]))
            x[X=2] ~ Normal()
            return x
        end
        @model function dim_vectors()
            x = DD.DimArray([zeros(2), zeros(2)], DD.X([:a, :b]))
            x[DD.At(:a)] ~ MvNormal(zeros(2), I)
            return x
        end
        @test alias_offset()(Random.Xoshiro(1)) isa Vector{Float64}
        @test alias_zero_dim()(Random.Xoshiro(1)) isa Vector{Float64}
        @test rand(Random.Xoshiro(1), zero_dim())[@varname(x[])] ==
            rand(Random.Xoshiro(1), Normal())
        @test dim_keyword()(Random.Xoshiro(1)) isa DD.DimArray
        @test setthreadsafe(dim_keyword(), true)(Random.Xoshiro(1)) isa DD.DimArray
        @test eltype(dim_vectors()(Random.Xoshiro(1))) == Vector{Float64}
    end

    @testset "tilde writes copy read-only arrays" begin
        @model function draw_into(make, dist)
            x = make()
            x[1] ~ dist
            return x
        end
        any_fill() = Fill{Any}(zeros(2), 2)
        for (make, dist) in (
            (any_fill, MvNormal(zeros(2), I)),
            (() -> OffsetArray(any_fill(), 1:2), MvNormal(zeros(2), I)),
            (() -> 1.0:2.0, Normal()),
        )
            x = draw_into(make, dist)(Random.Xoshiro(1))
            @test x[1] == rand(Random.Xoshiro(1), dist)
            @test x[2] == make()[2]
        end
        @model observe_first(y) = y[1] ~ Normal()
        model = setthreadsafe(observe_first(Fill(1.0, 2)), true)
        @test logjoint(model, (;)) == logpdf(Normal(), 1.0)
    end

    @testset "tilde writes at a range widen by the value's element type" begin
        @model function columns()
            x = zeros(2, 2)
            x[:, 1] ~ MvNormal(zeros(2), I)
            x[:, 2] ~ MvNormal(x[:, 1], I)
            return x
        end
        ldf = LogDensityFunction(columns())
        logdensity = Base.Fix1(DynamicPPL.LogDensityProblems.logdensity, ldf)
        a, b = [0.5, -1.0], [0.25, 2.0]
        @test ForwardDiff.gradient(logdensity, [a; b]) ≈ [b - 2a; a - b]
    end

    @testset "convert_model_argument" begin
        tdual = ForwardDiff.Dual{Nothing,Float64,0}
        # no-op
        @test DynamicPPL.convert_model_argument(Float64, 1.0) == 1.0
        @testset "shouldn't promote types of value arguments" begin
            # i.e. this shouldn't become a dual.
            @test DynamicPPL.convert_model_argument(tdual, 1.0) == 1.0
        end
        @testset "arrays" begin
            # convert_model_argument should make sure to not deepcopy arrays if not needed
            x = [1.0]
            @test DynamicPPL.convert_model_argument(Float64, x) === x
            # but if there's a missing in the array, it should
            y = [1.0, missing]
            y_converted = DynamicPPL.convert_model_argument(Float64, y)
            @test y_converted !== y
            @test isequal(y_converted, y)
        end
        @testset "type arguments" begin
            # These tests with types / TypeWrap as the second argument also test
            # `promote_model_type_argument`.
            function test_type_conversion(
                ::Type{input}, ::Type{target}
            ) where {input,target}
                converted_type = DynamicPPL.convert_model_argument(tdual, input)
                @test converted_type == target
                typewrap = DynamicPPL.TypeWrap{input}()
                converted_typewrap = DynamicPPL.convert_model_argument(tdual, typewrap)
                @test converted_typewrap == DynamicPPL.TypeWrap{target}()
            end
            test_type_conversion(Float64, tdual)
            test_type_conversion(Real, ForwardDiff.Dual{Nothing,Real,0})
            test_type_conversion(Vector{Float64}, Vector{tdual})
            test_type_conversion(Vector{Real}, Vector{ForwardDiff.Dual{Nothing,Real,0}})
            test_type_conversion(Matrix{Float64}, Matrix{tdual})
            test_type_conversion(Matrix{Real}, Matrix{ForwardDiff.Dual{Nothing,Real,0}})
            test_type_conversion(Vector{Vector{Float64}}, Vector{Vector{tdual}})
            test_type_conversion(
                Vector{Vector{Real}}, Vector{Vector{ForwardDiff.Dual{Nothing,Real,0}}}
            )
        end
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
