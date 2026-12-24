module DynamicPPLModelTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using AbstractMCMC: AbstractMCMC
using AbstractPPL: AbstractPPL
using Distributions
using DynamicPPL
using LinearAlgebra: I, Cholesky
using MCMCChains: MCMCChains
using Random: Random, Xoshiro
using Test

short_varinfo_name(::DynamicPPL.ThreadSafeVarInfo) = "ThreadSafeVarInfo"
short_varinfo_name(::DynamicPPL.VarInfo) = "VarInfo"

function make_chain_from_prior(rng::Random.AbstractRNG, model::Model, n_iters::Int)
    vi = DynamicPPL.VarInfo((
        DynamicPPL.default_accumulators()..., DynamicPPL.RawValueAccumulator(false)
    ))
    ps = hcat([
        DynamicPPL.ParamsWithStats(
            last(DynamicPPL.init!!(rng, model, vi, InitFromPrior(), UnlinkAll()))
        ) for _ in 1:n_iters
    ])
    return AbstractMCMC.from_samples(MCMCChains.Chains, ps)
end
function make_chain_from_prior(model::Model, n_iters::Int)
    return make_chain_from_prior(Random.default_rng(), model, n_iters)
end

# TODO(penelopeysm): Get rid of whatever test uses this
function modify_value_representation(nt::NamedTuple)
    modified_nt = NamedTuple()
    for (key, value) in zip(keys(nt), values(nt))
        if length(value) == 1  # Scalar value
            modified_value = value[1]
        else  # Non-scalar value
            modified_value = value
        end
        modified_nt = merge(modified_nt, (key => modified_value,))
    end
    return modified_nt
end

innermost_distribution_type(d::Distribution) = typeof(d)
function innermost_distribution_type(d::Distributions.ReshapedDistribution)
    return innermost_distribution_type(d.dist)
end
function innermost_distribution_type(d::Distributions.Product)
    dists = map(innermost_distribution_type, d.v)
    if any(!=(dists[1]), dists)
        error("Cannot extract innermost distribution type from $d")
    end

    return dists[1]
end

const GDEMO_DEFAULT = DynamicPPL.TestUtils.demo_assume_observe_literal()

@testset "model.jl" begin
    @testset "convenience functions" begin
        model = GDEMO_DEFAULT

        # sample from model and extract variables
        accs = VarInfo()
        accs = setacc!!(accs, RawValueAccumulator(false))
        _, accs = init!!(model, accs, InitFromPrior(), UnlinkAll())
        raw_values = get_raw_values(accs)

        s = raw_values[@varname(s)]
        m = raw_values[@varname(m)]

        # extract log pdf of variable object
        lp = getlogjoint(accs)

        # log prior probability
        lprior = logprior(model, raw_values)
        @test lprior ≈ logpdf(InverseGamma(2, 3), s) + logpdf(Normal(0, sqrt(s)), m)

        # log likelihood
        llikelihood = loglikelihood(model, raw_values)
        @test llikelihood ≈ loglikelihood(Normal(m, sqrt(s)), [1.5, 2.0])

        # log joint probability
        ljoint = logjoint(model, raw_values)
        @test ljoint ≈ lprior + llikelihood
        @test ljoint ≈ lp

        #### logprior, logjoint, loglikelihood for MCMC chains ####
        @testset "$(model.f)" for model in DynamicPPL.TestUtils.DEMO_MODELS
            if model.f === DynamicPPL.TestUtils.demo_nested_colons
                # TODO(mhauru) The below test fails on this model, due to the VarName
                # s.params[1].subparams[:, 1, :], which AbstractPPL.varname_leaves splits
                # into subvarnames like s.params[1].subparams[:, 1, :][1, 1], but the chain
                # would know as s.params[1].subparams[1, 1, 1]. Unsure what the correct fix
                # is, so leaving this for later.
                @test false broken = true
                continue
            end
            N = 200
            chain = make_chain_from_prior(model, N)
            chain = MCMCChains.get_sections(chain, :parameters)
            logpriors = logprior(model, chain)
            loglikelihoods = loglikelihood(model, chain)
            logjoints = logjoint(model, chain)

            # Construct mapping of varname symbols to varname-parent symbols.
            # Here, varname_leaves is used to ensure compatibility with the
            # variables stored in the chain
            vnt = rand(model)
            chain_sym_map = Dict{Symbol,Symbol}()
            for vn_parent in keys(vnt)
                sym = DynamicPPL.getsym(vn_parent)
                vn_children = AbstractPPL.varname_leaves(vn_parent, vnt[vn_parent])
                for vn_child in vn_children
                    chain_sym_map[Symbol(vn_child)] = sym
                end
            end

            # compare them with true values
            for i in 1:N
                samples_dict = Dict()
                for chain_key in keys(chain)
                    value = chain[i, chain_key, 1]
                    key = chain_sym_map[chain_key]
                    existing_value = get(samples_dict, key, Float64[])
                    push!(existing_value, value)
                    samples_dict[key] = existing_value
                end
                samples = (; samples_dict...)
                samples = modify_value_representation(samples) # `modify_value_representation` defined in test/test_util.jl
                @test logpriors[i] ≈
                    DynamicPPL.TestUtils.logprior_true(model, samples[:s], samples[:m])
                @test loglikelihoods[i] ≈ DynamicPPL.TestUtils.loglikelihood_true(
                    model, samples[:s], samples[:m]
                )
                @test logjoints[i] ≈
                    DynamicPPL.TestUtils.logjoint_true(model, samples[:s], samples[:m])
            end
        end
    end

    @testset "model de/conditioning" begin
        @model function demo_condition()
            x ~ Normal()
            return y ~ Normal(x)
        end
        model = demo_condition()

        # Test that different syntaxes give the same bindings
        @testset "conditioning NamedTuple" begin
            expected_values = @vnt begin
                y := 2
            end
            @test conditioned(condition(model, (y=2,))) == expected_values
            @test conditioned(condition(model; y=2)) == expected_values
            @test conditioned(model | (y=2,)) == expected_values
            conditioned_model = condition(model, (y=2,))
            @test keys(VarInfo(conditioned_model)) == [@varname(x)]
        end

        @testset "conditioning AbstractDict" begin
            # condition just 1 variable
            expected_values = @vnt begin
                y := 2
            end
            @test conditioned(condition(model, Dict(@varname(y) => 2))) == expected_values
            @test conditioned(condition(model, @varname(y) => 2)) == expected_values
            @test conditioned(model | (@varname(y) => 2,)) == expected_values
            @test conditioned(model | (@varname(y) => 2)) == expected_values
            conditioned_model = condition(model, Dict(@varname(y) => 2))
            @test keys(VarInfo(conditioned_model)) == [@varname(x)]

            # condition 2 variables
            expected_values = @vnt begin
                x := 1
                y := 2
            end
            @test conditioned(condition(model, (@varname(x) => 1, @varname(y) => 2))) ==
                expected_values
            conditioned_model = condition(model, (@varname(x) => 1, @varname(y) => 2))
            @test keys(VarInfo(conditioned_model)) == []
        end

        @testset "conditioning VNT" begin
            # This is mostly to check that the VNT method exists
            expected_values = @vnt begin
                y := 2
            end
            @test conditioned(condition(model, expected_values)) == expected_values
            @test conditioned(model | expected_values) == expected_values
        end

        @testset "deconditioning" begin
            conditioned_model = condition(model, (y=2,))
            deconditioned_model = decondition(conditioned_model)
            @test keys(VarInfo(deconditioned_model)) == [@varname(x), @varname(y)]
        end
    end

    @testset "DynamicPPL#684: threadsafe evaluation with multiple types" begin
        @model function multiple_types(x)
            ns ~ filldist(Normal(0, 2.0), 3)
            m ~ Uniform(0, 1)
            return x ~ Normal(m, 1)
        end
        model = multiple_types(1)
        chain = make_chain_from_prior(model, 10)
        loglikelihood(model, chain)
        logprior(model, chain)
        logjoint(model, chain)
    end

    @testset "defaults without VarInfo, Sampler, and Context" begin
        model = GDEMO_DEFAULT

        Random.seed!(100)
        retval = model()

        Random.seed!(100)
        retval2 = model(Random.default_rng())
        @test retval2.s == retval.s
        @test retval2.m == retval.m
    end

    @testset "nameof" begin
        @model function test1(x)
            m ~ Normal(0, 1)
            return x ~ Normal(m, 1)
        end
        @model test2(x) = begin
            m ~ Normal(0, 1)
            x ~ Normal(m, 1)
        end
        function test3 end
        @model function (::typeof(test3))(x)
            m ~ Normal(0, 1)
            return x ~ Normal(m, 1)
        end
        function test4 end
        @model function (a::typeof(test4))(x)
            m ~ Normal(0, 1)
            return x ~ Normal(m, 1)
        end

        # use occursin because the actual name returned may include the module name
        @test occursin("test1", String(nameof(test1(rand()))))
        @test occursin("test2", String(nameof(test2(rand()))))
        @test occursin("test3", String(nameof(test3(rand()))))
        @test occursin("test4", String(nameof(test4(rand()))))

        # callables
        struct MyModel
            a::Int
        end
        @model function (f::MyModel)(x)
            m ~ Normal(f.a, 1)
            return x ~ Normal(m, 1)
        end
        struct MyZeroModel end
        @model function (::MyZeroModel)(x)
            m ~ Normal(0, 1)
            return x ~ Normal(m, 1)
        end

        @test occursin("MyModel(3)", String(nameof(MyModel(3)(rand()))))
        @test occursin("MyZeroModel()", String(nameof(MyZeroModel()(rand()))))
    end

    @testset "Internal methods" begin
        model = GDEMO_DEFAULT

        # Second component of return-value of `init!!` should be a `DynamicPPL.AbstractVarInfo`.
        evaluate_retval = DynamicPPL.init!!(model, VarInfo(), InitFromPrior(), UnlinkAll())
        @test evaluate_retval[2] isa DynamicPPL.AbstractVarInfo

        # Should not return `AbstractVarInfo` when we call the model.
        call_retval = model()
        @test !any(map(x -> x isa DynamicPPL.AbstractVarInfo, call_retval))
    end

    @testset "rand" begin
        model = GDEMO_DEFAULT

        Random.seed!(1776)
        s, m = model()
        sample_vnt = DynamicPPL.VarNamedTuple()
        sample_vnt = DynamicPPL.setindex!!(sample_vnt, s, @varname(s))
        sample_vnt = DynamicPPL.setindex!!(sample_vnt, m, @varname(m))

        # With explicit RNG
        @test rand(Random.seed!(1776), model) == sample_vnt
        # Without explicit RNG
        Random.seed!(1776)
        @test rand(model) == sample_vnt
    end

    @testset "default arguments" begin
        @model test_defaults(x, n=length(x)) = x ~ MvNormal(zeros(n), I)
        @test length(test_defaults(missing, 2)()) == 2
    end

    @testset "missing kwarg" begin
        @model test_missing_kwarg(; x=missing) = x ~ Normal(0, 1)
        @test @varname(x) in keys(rand(test_missing_kwarg()))
    end

    @testset "extract priors" begin
        @testset "$(model.f)" for model in DynamicPPL.TestUtils.DEMO_MODELS
            priors = extract_priors(model)

            # We know that any variable starting with `s` should have `InverseGamma`
            # and any variable starting with `m` should have `Normal`.
            for (vn, prior) in pairs(priors)
                if DynamicPPL.getsym(vn) == :s
                    @test innermost_distribution_type(prior) <: InverseGamma
                elseif DynamicPPL.getsym(vn) == :m
                    @test innermost_distribution_type(prior) <: Union{Normal,MvNormal}
                else
                    error("Unexpected variable name: $vn")
                end
            end
        end
    end

    @testset "TestUtils" begin
        @testset "$(model.f)" for model in DynamicPPL.TestUtils.DEMO_MODELS
            x = DynamicPPL.TestUtils.rand_prior_true(model)
            # `rand_prior_true` should return a `NamedTuple`.
            @test x isa NamedTuple

            # `rand` should give a VNT with have `varnames` as keys.
            x_rand_vnt = rand(model)
            for vn in DynamicPPL.TestUtils.varnames(model)
                @test haskey(x_rand_vnt, vn)
            end

            # Ensure log-probability computations are implemented.
            @test logprior(model, x) ≈ DynamicPPL.TestUtils.logprior_true(model, x...)
            @test loglikelihood(model, x) ≈
                DynamicPPL.TestUtils.loglikelihood_true(model, x...)
            @test logjoint(model, x) ≈ DynamicPPL.TestUtils.logjoint_true(model, x...)
            @test logjoint(model, x) !=
                DynamicPPL.TestUtils.logjoint_true_with_logabsdet_jacobian(model, x...)
            # Every latent can be conditioned on, which moves its prior term into the
            # likelihood.
            @test loglikelihood(condition(model, x), (;)) ≈
                DynamicPPL.TestUtils.logjoint_true(model, x...)
            # Ensure `varnames` is implemented.
            vi = last(DynamicPPL.init!!(model, VarInfo(VectorValueAccumulator())))
            @test all(collect(keys(vi)) .== DynamicPPL.TestUtils.varnames(model))
            # Ensure `posterior_mean` is implemented.
            @test DynamicPPL.TestUtils.posterior_mean(model) isa typeof(x)
        end
    end

    @testset "returned() on NamedTuple / Dict" begin
        @model function demo_returned()
            a ~ Normal()
            b ~ Normal()
            return (asq=a^2, bsq=b^2)
        end
        model = demo_returned()

        @testset "NamedTuple" begin
            params = (a=1.0, b=2.0)
            results = returned(model, params)
            @test results.asq == params.a^2
            @test results.bsq == params.b^2
            # `returned` should error when not all parameters are provided
            @test_throws ErrorException returned(model, (; a=1.0))
            @test_throws ErrorException returned(model, (a=1.0, b=missing))
        end
        @testset "Dict" begin
            params = Dict{VarName,Float64}(@varname(a) => 1.0, @varname(b) => 2.0)
            results = returned(model, params)
            @test results.asq == params[@varname(a)]^2
            @test results.bsq == params[@varname(b)]^2
            # `returned` should error when not all parameters are provided
            @test_throws ErrorException returned(
                model, Dict{VarName,Float64}(@varname(a) => 1.0)
            )
            @test_throws ErrorException returned(
                model, Dict{VarName,Any}(@varname(a) => 1.0, @varname(b) => missing)
            )
        end
    end

    @testset "log densities and returned() with an AbstractInitStrategy" begin
        @model function demo_strategy(x)
            m ~ Normal()
            s ~ Exponential()
            x ~ Normal(m, s)
            return (; m, s)
        end
        model = demo_strategy(1.5)
        lp = logpdf(Normal(), 0.5) + logpdf(Exponential(), 2.0)
        ll = logpdf(Normal(0.5, 2.0), 1.5)

        # The strategy is used as given, so its fallback supplies `s`.
        strategy = InitFromParams((; m=0.5), InitFromParams((; s=2.0), nothing))
        @test @inferred(logprior(model, strategy)) ≈ lp
        @test @inferred(loglikelihood(model, strategy)) ≈ ll
        @test @inferred(logjoint(model, strategy)) ≈ lp + ll
        @test @inferred(returned(model, strategy)) == (; m=0.5, s=2.0)

        # `InitFromPrior` fills in the missing `s`.
        result = returned(model, InitFromParams((; m=0.5), InitFromPrior()))
        @test result.m == 0.5 && result.s > 0
        @test isfinite(logjoint(model, InitFromPrior()))
    end

    @testset "Type stability of models" begin
        models_to_test = [
            DynamicPPL.TestUtils.DEMO_MODELS..., DynamicPPL.TestUtils.demo_lkjchol(2)
        ]
        @testset "$(model.f)" for model in models_to_test
            if model.f === DynamicPPL.TestUtils.demo_nested_colons && VERSION < v"1.11"
                # On v1.10, the demo_nested_colons model, which uses a lot of
                # NamedTuples, is badly type unstable. Not worth doing much about
                # it, since it's fixed on later Julia versions, so just skipping
                # these tests.
                @test false skip = true
                continue
            end
            example_values = DynamicPPL.TestUtils.rand_prior_true(model)
            varinfos = DynamicPPL.TestUtils.setup_varinfos(model, example_values)
            @testset "$(short_varinfo_name(varinfo))" for varinfo in varinfos
                @test begin
                    @inferred(
                        evaluate!!(
                            model,
                            InitContext(
                                InitFromParams(get_values(varinfo), nothing), UnlinkAll()
                            ),
                            VarInfo(),
                        )
                    )
                    true
                end

                varinfo_linked = DynamicPPL.link(varinfo, model)
                @test begin
                    @inferred(
                        evaluate!!(
                            model,
                            InitContext(
                                InitFromParams(get_values(varinfo_linked), nothing),
                                LinkAll(),
                            ),
                            VarInfo(),
                        )
                    )
                    true
                end
            end
        end
    end

    @testset "RawValueAccumulator" begin
        # On < 1.12, Cholesky compares the upper triangular elements even when it wraps a
        # LowerTriangular: https://github.com/JuliaLang/LinearAlgebra.jl/pull/1404
        test_is_equal(x, y) = @test x == y
        test_is_equal(x::Cholesky, y::Cholesky) = @test x.UL == y.UL

        @testset "$(model.f)" for model in DynamicPPL.TestUtils.ALL_MODELS
            vns = DynamicPPL.TestUtils.varnames(model)
            vns_split = DynamicPPL.TestUtils.varnames_split(model)
            example_values = DynamicPPL.TestUtils.rand_prior_true(model)

            # We can set the include_colon_eq arg to false because none of
            # the demo models contain :=. The behaviour when
            # include_colon_eq is true is tested in test/compiler.jl
            accs = VarInfo(RawValueAccumulator(false))
            _, accs = init!!(
                model, accs, InitFromParams(example_values, nothing), UnlinkAll()
            )
            raw_vals = get_raw_values(accs)
            # Ensure that all variables are found.
            vns_found = collect(keys(raw_vals))
            @test vns_split ∩ vns_found == vns_split ∪ vns_found
            # Ensure that the values are the same.
            for vn in vns
                test_is_equal(raw_vals[vn], AbstractPPL.getvalue(example_values, vn))
            end
        end

        @testset "Prefixing" begin
            @model inner() = x ~ Normal()

            @model function outer_auto_prefix()
                a ~ to_submodel(inner(), true)
                b ~ to_submodel(inner(), true)
                return nothing
            end
            @model function outer_manual_prefix()
                a ~ to_submodel(DynamicPPL.prefix(inner(), :a), false)
                b ~ to_submodel(DynamicPPL.prefix(inner(), :b), false)
                return nothing
            end

            for model in (outer_auto_prefix(), outer_manual_prefix())
                vi = VarInfo((RawValueAccumulator(false),))
                _, vi = init!!(model, vi, InitFromPrior(), UnlinkAll())
                vns = Set(keys(get_raw_values(vi)))
                @test vns == Set([@varname(a.x), @varname(b.x)])
            end
        end
    end

    @testset "Erroneous model call" begin
        # Calling a model with the wrong arguments used to lead to infinite recursion, see
        # https://github.com/TuringLang/Turing.jl/issues/2182. This guards against it.
        @model function a_model(x)
            m ~ Normal(0, 1)
            x ~ Normal(m, 1)
            return nothing
        end
        instance = a_model(1.0)
        # `instance` should be called with rng, context, etc., but one may easily get
        # confused and call it the way you are meant to call `a_model`.
        @test_throws MethodError instance(1.0)
    end

    @testset "Product distribution with changing support" begin
        @model function product_dirichlet()
            return x ~ product_distribution(fill(Dirichlet(ones(4)), 2, 3))
        end
        model = product_dirichlet()

        varinfo = DynamicPPL.VarInfo(model)
        logjoint = getlogjoint(varinfo) # unlinked space
        varinfo_linked = DynamicPPL.link(varinfo, model)
        varinfo_linked_result = last(
            DynamicPPL.init!!(
                model,
                VarInfo(),
                InitFromParams(get_vector_values(varinfo_linked), nothing),
                LinkAll(),
            ),
        )
        # getlogjoint should return the same result as before it was linked
        @test getlogjoint(varinfo_linked) ≈ getlogjoint(varinfo_linked_result)
        @test getlogjoint(varinfo_linked) ≈ logjoint
        # getlogjoint_internal shouldn't
        @test getlogjoint_internal(varinfo_linked) ≈
            getlogjoint_internal(varinfo_linked_result)
        @test !isapprox(getlogjoint_internal(varinfo_linked), logjoint)
    end

    @testset "predict" begin
        @testset "with MCMCChains.Chains" begin
            @model function linear_reg(x, y, σ=0.1)
                β ~ Normal(0, 1)
                for i in eachindex(y)
                    y[i] ~ Normal(β * x[i], σ)
                end
                # Insert a := block to test that it is not included in predictions
                return σ2 := σ^2
            end

            # Construct a chain with 'sampled values' of β
            ground_truth_β = 2
            β_chain = MCMCChains.Chains(
                rand(Normal(ground_truth_β, 0.002), 1000),
                [:β];
                info=(; varname_to_symbol=Dict(@varname(β) => :β)),
            )

            # Generate predictions from that chain
            xs_test = [10 + 0.1, 10 + 2 * 0.1]
            m_lin_reg_test = linear_reg(xs_test, fill(missing, length(xs_test)))
            predictions = DynamicPPL.predict(m_lin_reg_test, β_chain)

            # Also test a vectorized model
            @model function linear_reg_vec(x, y, σ=0.1)
                β ~ Normal(0, 1)
                return y ~ MvNormal(β .* x, σ^2 * I)
            end
            m_lin_reg_test_vec = linear_reg_vec(xs_test, missing)

            @testset "variables in chain" begin
                # Note that this also checks that variables on the lhs of :=,
                # such as σ2, are included in the resulting chain.
                @test Set(keys(predictions)) == Set([Symbol("y[1]"), Symbol("y[2]"), :σ2])
            end

            @testset "include_all=true" begin
                inc_predictions = DynamicPPL.predict(
                    m_lin_reg_test, β_chain; include_all=true
                )
                @test Set(keys(inc_predictions)) ==
                    Set([:β, Symbol("y[1]"), Symbol("y[2]"), :σ2])
                @test inc_predictions[:β] == β_chain[:β]
                # check rng is respected
                inc_predictions1 = DynamicPPL.predict(
                    Xoshiro(468), m_lin_reg_test, β_chain; include_all=true
                )
                inc_predictions2 = DynamicPPL.predict(
                    Xoshiro(468), m_lin_reg_test, β_chain; include_all=true
                )
                @test all(Array(inc_predictions1) .== Array(inc_predictions2))
            end

            @testset "accuracy" begin
                ys_pred = vec(mean(Array(MCMCChains.group(predictions, :y)); dims=1))
                @test ys_pred[1] ≈ ground_truth_β * xs_test[1] atol = 0.01
                @test ys_pred[2] ≈ ground_truth_β * xs_test[2] atol = 0.01
            end

            @testset "ensure that rng is respected" begin
                rng = Xoshiro(42)
                predictions1 = DynamicPPL.predict(rng, m_lin_reg_test, β_chain[1:2])
                predictions2 = DynamicPPL.predict(Xoshiro(42), m_lin_reg_test, β_chain[1:2])
                @test all(Array(predictions1) .== Array(predictions2))
            end

            @testset "accuracy on vectorized model" begin
                predictions_vec = DynamicPPL.predict(m_lin_reg_test_vec, β_chain)
                ys_pred_vec = vec(
                    mean(Array(MCMCChains.group(predictions_vec, :y)); dims=1)
                )

                @test ys_pred_vec[1] ≈ ground_truth_β * xs_test[1] atol = 0.01
                @test ys_pred_vec[2] ≈ ground_truth_β * xs_test[2] atol = 0.01
            end

            # Normal linreg model
            multiple_β_chain = MCMCChains.Chains(
                reshape(rand(Normal(ground_truth_β, 0.002), 1000, 2), 1000, 1, 2),
                [:β];
                info=(; varname_to_symbol=Dict(@varname(β) => :β)),
            )

            @testset "prediction from multiple chains" begin
                predictions = DynamicPPL.predict(m_lin_reg_test, multiple_β_chain)
                @test size(multiple_β_chain, 3) == size(predictions, 3)

                for chain_idx in MCMCChains.chains(multiple_β_chain)
                    ys_pred = vec(
                        mean(
                            Array(MCMCChains.group(predictions[:, :, chain_idx], :y));
                            dims=1,
                        ),
                    )
                    @test ys_pred[1] ≈ ground_truth_β * xs_test[1] atol = 0.01
                    @test ys_pred[2] ≈ ground_truth_β * xs_test[2] atol = 0.01
                end

                # Vectorized linreg model
                predictions_vec = DynamicPPL.predict(m_lin_reg_test_vec, multiple_β_chain)

                for chain_idx in MCMCChains.chains(multiple_β_chain)
                    ys_pred_vec = vec(
                        mean(
                            Array(MCMCChains.group(predictions_vec[:, :, chain_idx], :y));
                            dims=1,
                        ),
                    )
                    @test ys_pred_vec[1] ≈ ground_truth_β * xs_test[1] atol = 0.01
                    @test ys_pred_vec[2] ≈ ground_truth_β * xs_test[2] atol = 0.01
                end
            end

            @testset "multithreaded" begin
                mt1 = DynamicPPL.predict(
                    Xoshiro(468), m_lin_reg_test, β_chain; multithreaded=true
                )
                mt2 = DynamicPPL.predict(
                    Xoshiro(468), m_lin_reg_test, β_chain; multithreaded=true
                )
                @test Array(mt1) == Array(mt2)
                @test Set(keys(mt1)) == Set(keys(predictions))
                ys_pred = vec(mean(Array(MCMCChains.group(mt1, :y)); dims=1))
                @test ys_pred[1] ≈ ground_truth_β * xs_test[1] atol = 0.01
                @test ys_pred[2] ≈ ground_truth_β * xs_test[2] atol = 0.01

                mt3 = DynamicPPL.predict(
                    Xoshiro(468), m_lin_reg_test, multiple_β_chain; multithreaded=true
                )
                @test size(mt3, 3) == size(multiple_β_chain, 3)
                @test Set(keys(mt3)) == Set(keys(predictions))

                # `RandomDevice` cannot be copied, and only has to supply the seeds.
                mt4 = DynamicPPL.predict(
                    Random.RandomDevice(), m_lin_reg_test, β_chain; multithreaded=true
                )
                @test Set(keys(mt4)) == Set(keys(predictions))
            end

            @testset "predictions with subsetted chain" begin
                @model function f()
                    a ~ Normal()
                    b ~ Normal(a)
                    return x ~ Normal(b)
                end
                cmodel = f() | (; x=1.0)
                chn = make_chain_from_prior(cmodel, 10)
                # sanity check
                model = f()
                pdns = DynamicPPL.predict(model, chn)
                @test Set(keys(pdns)) == Set([:x])
                # now fix a and predict again
                fmodel = fix(f(), (; a=0.5))
                pdns = DynamicPPL.predict(fmodel, chn)
                @test Set(keys(pdns)) == Set([:x])
                # now subset chain to just b and predict; it should not error
                # because the chain's values of a are unneeded
                pdns = DynamicPPL.predict(fmodel, chn[[:b]])
                @test Set(keys(pdns)) == Set([:x])
            end
        end
    end

    @testset "ProductNamedTupleDistribution sampling" begin
        priors = (a=Normal(), b=Normal())
        d = product_distribution(priors)
        @model function sample_nt(priors_dist)
            x ~ priors_dist
            return x
        end
        model = sample_nt(d)
        @test model() isa NamedTuple
    end
end

@model function linear_local()
    y = zeros(2, 2)
    y[1] ~ Normal()
    return y[1]
end
@model function aliased_local()
    y = zeros(3, 3)
    y[4] ~ Normal()
    return y[4]
end
@model function last_local()
    y = zeros(3)
    y[end] ~ Normal()
    return y[3]
end
@model function masked_local()
    y = zeros(3)
    return y[[true, true, false]] ~ MvNormal(zeros(2), I)
end
@testset "values keyed in another index form without a template" begin
    vi = VarInfo(RawValueAccumulator(false))
    cartesian = Dict(@varname(y[1, 1]) => 1.0)
    @test_throws ArgumentError init!!(
        Xoshiro(1), linear_local(), vi, InitFromParams(cartesian, InitFromPrior())
    )
    untemplated = VarNamedTuple(pairs(cartesian))
    @test_throws ArgumentError haskey(untemplated, @varname(y[1]))
    @test_throws "`y[1]`" untemplated[@varname(y[1])]
    @test haskey(untemplated, @varname(y[1, 1])) && !haskey(untemplated, @varname(y[2, 2]))
    # Storage built from these keys is 2x2, where `y[4]` is `y[2, 2]` rather than `y[1, 2]`.
    aliased = Dict(@varname(y[1, 2]) => 1.0, @varname(y[2, 2]) => 2.0)
    @test_throws ArgumentError init!!(
        Xoshiro(1), aliased_local(), vi, InitFromParams(aliased, nothing)
    )
    linear = VarNamedTuple(pairs(Dict(@varname(y[1]) => 1.0)))
    @test isempty(DynamicPPL.predict(Xoshiro(1), linear_local(), linear).params)
    whole = VarNamedTuple(; y=[1.0 0.0; 0.0 0.0])
    @test isempty(DynamicPPL.predict(Xoshiro(1), linear_local(), whole).params)
    # Storage built from these keys has length 2, where `end` names `y[2]`.
    short = Dict(@varname(y[1]) => 1.0, @varname(y[2]) => 2.0)
    @test_throws ArgumentError returned(last_local(), short)
    @test_throws ArgumentError rand(Xoshiro(1), condition(last_local(), short))
    @test_throws ArgumentError logjoint(condition(last_local(), short), VarNamedTuple())
    @test_throws ArgumentError rand(Xoshiro(1), condition(masked_local(), short))
end

@model function first_of_two()
    x = Vector{Vector{Float64}}(undef, 2)
    return x[1] ~ MvNormal(zeros(2), I)
end
@testset "predict reads supplied values only where the model has variables" begin
    xs = Vector{Vector{Float64}}(undef, 2)
    xs[1] = [1.0, 2.0]
    predicted(x) = DynamicPPL.predict(Xoshiro(1), first_of_two(), VarNamedTuple(; x)).params
    @test isempty(predicted(xs))
    @test isempty(predicted((xs[1],)))
end

@model function laws_vector(y)
    a ~ Normal()
    b ~ Normal(a)
    for i in eachindex(y)
        y[i] ~ Normal(b)
    end
end
@model function laws_record(r, c)
    m ~ Normal(c)
    r.a ~ Normal(m)
    return r.b ~ Normal(r.a)
end
@model function laws_local()
    z = zeros(3)
    for i in 1:3
        z[i] ~ Normal()
    end
    r = (a=0.0, b=0.0)
    r.a ~ Normal()
    return r.b ~ Normal(r.a)
end
@model function laws_allocated(y)
    y === missing && (y = zeros(2))
    for i in 1:2
        y[i] ~ Normal()
    end
end
@model laws_named_c() = (c ~ Normal(); d ~ Normal(c))
@model laws_child(y) = (x ~ Normal(); y ~ Normal(x))
@model laws_parent() = (m ~ Normal(); a ~ to_submodel(laws_child(1.0)))
@testset "model laws" begin
    laws = DynamicPPL.TestUtils.test_model_laws
    y1, y2 = @varname(y[1]), @varname(y[2])
    laws(
        laws_vector([missing, 1.0]),
        (y1 => 0.3,),
        (a=-0.2,);
        arguments=(y1 => 0.5, y2 => 2.0),
    )
    laws(
        laws_vector([1.0, 2.0]),
        (a=0.3,),
        (b=-0.2,);
        arguments=(y1 => 2.0, @varname(y) => [3.0, 4.0]),
    )
    # 0.5 at `Float32` data converts exactly; 0.1 at a `missing` entry widens.
    laws(
        laws_vector(Union{Missing,Float32}[missing 1; 2 3]),
        (a=0.3,),
        (b=-0.2,);
        arguments=(@varname(y[1, :]) => [0.1, 0.5],),
    )
    laws(
        laws_record((a=missing, b=1.0), 0.0),
        (@varname(r.a) => 0.3,),
        (m=0.1,);
        arguments=(@varname(r.a) => 0.5, @varname(r.b) => 2.0),
        covariate=@varname(c),
    )
    laws(
        laws_local(),
        (@varname(z[1:2]) => [0.3, 0.4], @varname(r.a) => 0.1),
        (@varname(z[3]) => -0.2, @varname(r.b) => 0.5),
    )
    laws(
        laws_allocated(missing),
        (y1 => 0.3,),
        (y2 => -0.2,);
        arguments=(@varname(y) => [1.0, 2.0],),
    )
    laws(laws_parent(), (@varname(a.x) => 0.3,), (m=0.1,))
    # The parents that the laws build cannot capture a variable's name, and `o` and `p` may
    # be empty.
    laws(laws_named_c(), (c=0.3,), (d=1.5,))
    laws(laws_vector([1.0, 2.0]), (;), (;))
    prefixed = DynamicPPL.prefix(laws_vector([missing, 1.0]), @varname(p))
    laws(prefixed, (@varname(p.y[1]) => 0.3,), (@varname(p.a) => -0.2,))
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
