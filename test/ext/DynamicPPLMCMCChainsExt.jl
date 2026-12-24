module DynamicPPLMCMCChainsExtTests

using DynamicPPL, Distributions, MCMCChains, Test
using AbstractMCMC: AbstractMCMC
using AbstractPPL: AbstractPPL
using Random: Random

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

@testset "DynamicPPLMCMCChainsExt" begin
    @testset "SamplingOutput conversion" begin
        samples = fill(ParamsWithStats(VarNamedTuple(; x=1), (; ess=[2, 3])), 1, 1)
        # Exercise conversion to the native Int indices required by MCMCChains.
        output = AbstractMCMC.SamplingOutput(
            samples; iterations=big.(3:2:3), sampler_states=[:saved]
        )
        chain = MCMCChains.Chains(output)
        @test haskey(chain.info, :varname_to_symbol)
        @test isequal(AbstractMCMC.from_samples(MCMCChains.Chains, output).info, chain.info)
        converted = convert(MCMCChains.Chains, output)
        @test isequal(
            (converted.value, converted.info, range(converted)),
            (chain.value, chain.info, range(chain)),
        )
        @test output[1, 1].stats.ess == [2, 3]
        @test only(chain[Symbol("ess[2]")]) == 3
        shadow = ParamsWithStats(VarNamedTuple(; v=[3.0, 4.0]), (; v=[1.0, 2.0]))
        shadowed = AbstractMCMC.from_samples(MCMCChains.Chains, fill(shadow, 1, 1))
        @test names(shadowed) == [Symbol("v[1]"), Symbol("v[2]"), :v]
        @test range(chain) == output.iterations
        @test range(convert(Chains, AbstractMCMC.SamplingOutput(samples))) === 1:1
        @test chain.info.samplerstate === :saved
    end

    @testset "from_samples" begin
        @model function f(z)
            x ~ Normal()
            y := x + 1
            return z ~ Normal(y)
        end

        z = 1.0
        model = f(z)

        @testset "matrix" begin
            ps = [ParamsWithStats(InitFromPrior(), model) for _ in 1:50, _ in 1:3]
            c = AbstractMCMC.from_samples(MCMCChains.Chains, ps)
            @test c isa MCMCChains.Chains
            @test size(c, 1) == 50
            @test size(c, 3) == 3
            @test Set(c.name_map.parameters) == Set([:x, :y])
            @test Set(c.name_map.internals) == Set([:logprior, :loglikelihood, :logjoint])
            @test logpdf.(Normal(), c[:x]) ≈ c[:logprior]
            @test c.info.varname_to_symbol[@varname(x)] == :x
            @test c.info.varname_to_symbol[@varname(y)] == :y

            # with just VarNamedTuple
            vnts = [p.params for p in ps]
            c2 = AbstractMCMC.from_samples(MCMCChains.Chains, vnts)
            @test Set(keys(c2)) == Set([:x, :y])
            @test c2[:x] == c[:x]
            @test c2[:y] == c[:y]
            selected = MCMCChains.setrange(c[1:3, :, :], [2, 5, 9])
            @test range(predict(f(missing), selected)) == [2, 5, 9]
            @test range(pointwise_logdensities(model, selected)) == [2, 5, 9]
        end
    end

    @testset "to_samples" begin
        @model function f(z)
            x ~ Normal()
            y := x + 1
            return z ~ Normal(y)
        end
        # Make the chain first
        z = 1.0
        model = f(z)
        ps = hcat([ParamsWithStats(InitFromPrior(), model) for _ in 1:50])
        c = AbstractMCMC.from_samples(MCMCChains.Chains, ps)
        # Then convert back to ParamsWithStats
        arr_pss = AbstractMCMC.to_samples(ParamsWithStats, c, model)
        @test size(arr_pss) == (50, 1)
        for i in 1:50
            new_p = arr_pss[i, 1]
            p = ps[i]
            @test new_p.params == p.params
            @test new_p.stats == p.stats
        end
    end

    @testset "returned()" begin
        @testset "basic model" begin
            @model demo() = x ~ Normal()
            model = demo()

            chain = MCMCChains.Chains(
                randn(1000, 2, 1),
                [:x, :y],
                Dict(:internals => [:y]);
                info=(; varname_to_symbol=Dict(@varname(x) => :x)),
            )
            chain_generated = @test_nowarn returned(model, chain)
            @test size(chain_generated) == (1000, 1)
            @test mean(chain_generated) ≈ 0 atol = 0.1
        end

        @testset "demo models" begin
            @testset "$(model.f)" for model in DynamicPPL.TestUtils.ALL_MODELS
                chain = make_chain_from_prior(model, 10)
                # A simple way of checking that the computation is determinstic: run twice and compare.
                res1 = returned(model, MCMCChains.get_sections(chain, :parameters))
                res2 = returned(model, MCMCChains.get_sections(chain, :parameters))
                @test all(res1 .== res2)
            end
        end

        @testset "errors on missing variable" begin
            # Create a chain that only has `m`.
            @model function m_only()
                return m ~ Normal()
            end
            model_m_only = m_only()
            chain_m_only = AbstractMCMC.from_samples(
                MCMCChains.Chains,
                hcat([ParamsWithStats(InitFromPrior(), model_m_only) for _ in 1:50]),
            )

            # Define a model that needs both `m` and `s`.
            @model function f()
                m ~ Normal()
                s ~ Exponential()
                return y ~ Normal(m, s)
            end
            model = f() | (; y=1.0)
            @test_throws "No value was provided" returned(model, chain_m_only)
        end
    end
end

# test for `predict` is in `test/model.jl`

end # module
