module DynamicPPLInferenceObjectsExtTests

using DynamicPPL, Distributions, InferenceObjects, LinearAlgebra, Test
using AbstractMCMC: AbstractMCMC, SamplingOutput, SamplingStats

@testset "DynamicPPLInferenceObjectsExt" begin
    @model function inner()
        return a ~ Normal()
    end
    @model function f()
        s ~ Normal()
        W ~ filldist(Normal(), 2, 3)
        q ~ to_submodel(inner())
        d := s + 1
        return y ~ MvNormal(fill(s, 2), I)
    end
    model = f() | (; y=[0.5, -0.5])
    draws = [
        ParamsWithStats(InitFromPrior(), model, (; numerical_error=false)) for _ in 1:3,
        _ in 1:2
    ]
    times = [SamplingStats(1.0, 2.0, 1.0), SamplingStats(3.0, 5.0, 2.0)]
    output = SamplingOutput(draws; iterations=11:2:15, sampling_stats=times)

    @testset "mapping" begin
        ll = pointwise_loglikelihoods(model, output; factorize=true)
        idata = convert_to_inference_data(output; log_likelihood=ll)
        post = idata.posterior
        @test convert(InferenceData, output).posterior == post
        @test AbstractMCMC.from_samples(InferenceData, output).posterior == post
        @test Tuple(keys(post)) == (:s, :W, :var"q.a", :d)
        @test size(post[:W]) == (3, 2, 2, 3)
        @test post[:W][2, 1, :, :] == draws[2, 1].params[@varname(W)]
        @test collect(post[:s].dims[1]) == 11:2:15
        @test InferenceObjects.attributes(post)["stop_time"] == [2.0, 5.0]
        stats = idata.sample_stats
        @test eltype(stats[:diverging]) === Bool
        @test stats[:lp] == map(d -> d.stats.logjoint, draws)
        @test size(idata.log_likelihood[:y]) == (3, 2, 2)
        bare = convert_to_inference_data(SamplingOutput(map(d -> d.params, draws)))
        @test propertynames(bare) == (:posterior,)
        padded = convert_to_inference_data(
            SamplingOutput([
                ParamsWithStats(
                    draws[i, 1].params,
                    i == 1 ? (;) : (; n_steps=i, numerical_error=false, v=[i]),
                ) for i in 1:3, _ in 1:1
            ]),
        )
        @test isequal(padded.sample_stats[:n_steps], [NaN; 2.0; 3.0;;])
        @test eltype(padded.sample_stats[:diverging]) === Bool
        @test isequal(padded.sample_stats[:v], [NaN; 2.0; 3.0;;;])
        prior = SamplingOutput(draws[1:2, :])
        idata = convert_to_inference_data(output; prior, prior_predictive=prior)
        @test size(idata.prior[:W]) == size(idata.prior_predictive[:W]) == (2, 2, 2, 3)
    end

    @testset "indexed observations" begin
        @model function indexed(y)
            x ~ Normal()
            for i in eachindex(y)
                y[i] ~ Normal(x, 1)
            end
        end
        y = [0.5, -0.5]
        indexed_output = SamplingOutput([VarNamedTuple(; x=0.25);;])
        ll = pointwise_loglikelihoods(indexed(y), indexed_output; factorize=true)
        idata = convert_to_inference_data(indexed_output; log_likelihood=ll)
        @test Array(idata.log_likelihood[:y]) ≈
            reshape(logpdf.(Normal(0.25, 1), y), 1, 1, 2)
    end

    @testset "unsupported draws throw" begin
        convert_draws(draws) = convert_to_inference_data(SamplingOutput(draws))
        @model function partial()
            z = Vector{Float64}(undef, 2)
            return z[1] ~ Normal()
        end
        @test_throws ArgumentError convert_draws(
            fill(ParamsWithStats(InitFromPrior(), partial()), 2, 1)
        )
        @test_throws ArgumentError convert_draws(
            fill(ParamsWithStats(VarNamedTuple(; x=1.0), (; logjoint=1.0, lp=2.0)), 2, 1)
        )
        @test_throws ArgumentError convert_draws(
            [VarNamedTuple(; x=1.0); VarNamedTuple(; x=1.0, y=2.0);;]
        )
        @test_throws DimensionMismatch convert_draws(
            [VarNamedTuple(; x=[1.0]); VarNamedTuple(; x=[1.0, 2.0]);;]
        )
        @test_throws ArgumentError convert_to_inference_data(output; group=:predictions)
        one_chain = SamplingOutput(draws[:, 1:1]; iterations=output.iterations)
        @test_throws ArgumentError convert_to_inference_data(
            output; log_likelihood=one_chain
        )
    end
end

end
