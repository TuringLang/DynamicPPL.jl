module AccumulatorTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using Test
using Distributions
using DynamicPPL
using DynamicPPL:
    AccumulatorTuple,
    LogLikelihoodAccumulator,
    LogPriorAccumulator,
    NoLogProb,
    accumulate_assume!!,
    accumulate_observe!!,
    combine,
    promote_for_threadsafe_eval,
    getacc,
    map_accumulator,
    reset,
    setacc!!,
    split,
    PriorDistributionAccumulator,
    get_priors,
    @varname

TEST_ACCUMULATORS = (
    LogPriorAccumulator(1.0),
    LogLikelihoodAccumulator(1.0),
    LogJacobianAccumulator(1.0),
    LogJointInternalAccumulator(1.0),
    RawValueAccumulator(false),
    DynamicPPL.DebugRawValueAccumulator(),
    DynamicPPL.FixedTransformAccumulator(),
    DynamicPPL.VNTAccumulator{DynamicPPL.POINTWISE_ACCNAME}(
        DynamicPPL.PointwiseLogProb{true,true,false}()
    ),
    PriorDistributionAccumulator(),
    DynamicPPL.VectorValueAccumulator(),
    DynamicPPL.VectorParamAccumulator([], Bool[], VarNamedTuple()),
)

@testset "accumulators" begin
    @testset "individual accumulator types" begin
        @testset "constructors" begin
            @test LogPriorAccumulator(0.0) ==
                LogPriorAccumulator() ==
                LogPriorAccumulator{Float64}() ==
                LogPriorAccumulator{Float64}(0.0) ==
                DynamicPPL.reset(LogPriorAccumulator(1.0))
            @test LogLikelihoodAccumulator(0.0) ==
                LogLikelihoodAccumulator() ==
                LogLikelihoodAccumulator{Float64}() ==
                LogLikelihoodAccumulator{Float64}(0.0) ==
                DynamicPPL.reset(LogLikelihoodAccumulator(1.0))
            @test hash(LogPriorAccumulator(1)) == hash(LogPriorAccumulator(1.0))
        end

        @testset "float types" begin
            # f64
            @test DynamicPPL.reset(LogPriorAccumulator(1.0)) === LogPriorAccumulator(0.0)
            @test DynamicPPL.reset(LogPriorAccumulator()) === LogPriorAccumulator()

            # f32
            @test LogPriorAccumulator{Float32}() == LogPriorAccumulator(0.0f0)
            @test DynamicPPL.reset(LogPriorAccumulator(1.0f0)) ===
                LogPriorAccumulator(0.0f0)
            @test DynamicPPL.reset(LogPriorAccumulator{Float32}()) ===
                LogPriorAccumulator{Float32}()

            # nologprob
            @test LogPriorAccumulator(NoLogProb()) !== LogPriorAccumulator(0.0)
            @test LogPriorAccumulator(NoLogProb()) === LogPriorAccumulator(NoLogProb())
            @test DynamicPPL.reset(LogPriorAccumulator(NoLogProb())) ===
                LogPriorAccumulator(NoLogProb())
        end

        @testset "addition and incrementation" begin
            @test acclogp(LogPriorAccumulator(1.0f0), 1.0f0) == LogPriorAccumulator(2.0f0)
            @test acclogp(LogPriorAccumulator(1.0), 1.0f0) == LogPriorAccumulator(2.0)
            @test acclogp(LogLikelihoodAccumulator(1.0f0), 1.0f0) ==
                LogLikelihoodAccumulator(2.0f0)
            @test acclogp(LogLikelihoodAccumulator(1.0), 1.0f0) ==
                LogLikelihoodAccumulator(2.0)
        end

        @testset "addition to NoLogProb" begin
            for val in (1.0, 1.0f0, BigFloat(1.0), 1, UInt(1), Float16(1.0))
                @test acclogp(LogPriorAccumulator(NoLogProb()), val) ==
                    LogPriorAccumulator(val)
            end
        end

        @testset "split and combine" begin
            for acc in [
                LogPriorAccumulator(1.0),
                LogLikelihoodAccumulator(1.0),
                LogPriorAccumulator(1.0f0),
                LogLikelihoodAccumulator(1.0f0),
            ]
                @test combine(acc, split(acc)) == acc
            end

            acc = DynamicPPL.DebugRawValueAccumulator()
            split_acc, other_split_acc = split(acc), split(acc)
            @test split_acc.f.repeated_vns !== other_split_acc.f.repeated_vns
            push!(split_acc.f.repeated_vns, @varname(x))
            @test combine(acc, split_acc).f.repeated_vns == Set((@varname(x),))
        end

        @testset "conversions" begin
            @test convert(LogPriorAccumulator{Float32}, LogPriorAccumulator(1.0)) ==
                LogPriorAccumulator{Float32}(1.0f0)
            @test convert(
                LogLikelihoodAccumulator{Float32}, LogLikelihoodAccumulator(1.0)
            ) == LogLikelihoodAccumulator{Float32}(1.0f0)

            for Acc in (
                LogPriorAccumulator,
                LogLikelihoodAccumulator,
                LogJacobianAccumulator,
                LogJointInternalAccumulator,
            )
                for T in (Float32, Float64, BigFloat)
                    acc = Acc(T(1))
                    @test (@inferred promote_for_threadsafe_eval(acc, Float32)) === acc
                end
            end
        end

        @testset "accumulate_assume" begin
            val = 2.0
            tval = DynamicPPL.TransformedValue(nothing, NoTransform())
            logjac = pi
            vn = @varname(x)
            dist = Normal()
            template = nothing
            @test accumulate_assume!!(
                LogPriorAccumulator(1.0), val, tval, logjac, vn, dist, template
            ) == LogPriorAccumulator(1.0 + logpdf(dist, val))
            @test accumulate_assume!!(
                LogJacobianAccumulator(2.0), val, tval, logjac, vn, dist, template
            ) == LogJacobianAccumulator(2.0 + logjac)
            @test accumulate_assume!!(
                LogLikelihoodAccumulator(1.0), val, tval, logjac, vn, dist, template
            ) == LogLikelihoodAccumulator(1.0)
            @test accumulate_assume!!(
                LogJointInternalAccumulator(1.0), val, tval, logjac, vn, dist, template
            ) == LogJointInternalAccumulator(1.0 + logpdf(dist, val) - logjac)
        end

        @testset "accumulate_observe" begin
            right = Normal()
            left = 2.0
            vn = @varname(x)
            template = nothing
            @test accumulate_observe!!(
                LogPriorAccumulator(1.0), right, left, vn, template
            ) == LogPriorAccumulator(1.0)
            @test accumulate_observe!!(
                LogJacobianAccumulator(1.0), right, left, vn, template
            ) == LogJacobianAccumulator(1.0)
            @test accumulate_observe!!(
                LogLikelihoodAccumulator(1.0), right, left, vn, template
            ) == LogLikelihoodAccumulator(1.0 + logpdf(right, left))
            @test accumulate_observe!!(
                LogJointInternalAccumulator(1.0), right, left, vn, template
            ) == LogJointInternalAccumulator(1.0 + logpdf(right, left))
        end
    end

    @testset "accumulator tuples" begin
        # Some accumulators we'll use for testing
        lp_f64 = LogPriorAccumulator(1.0)
        lp_f32 = LogPriorAccumulator(1.0f0)
        ll_f64 = LogLikelihoodAccumulator(1.0)
        ll_f32 = LogLikelihoodAccumulator(1.0f0)

        @testset "constructors" begin
            @test AccumulatorTuple(lp_f64, ll_f64) == AccumulatorTuple((lp_f64, ll_f64))
            # Names in NamedTuple arguments are ignored
            @test AccumulatorTuple((; a=lp_f64)) == AccumulatorTuple(lp_f64)

            # Can't have two accumulators of the same type.
            @test_throws "duplicate field name" AccumulatorTuple(lp_f64, lp_f64)
            # Not even if their element types differ.
            @test_throws "duplicate field name" AccumulatorTuple(lp_f64, lp_f32)
        end

        @testset "basic operations" begin
            at_all64 = AccumulatorTuple(lp_f64, ll_f64)

            @test at_all64[:LogPrior] == lp_f64
            @test at_all64[:LogLikelihood] == ll_f64

            @test haskey(AccumulatorTuple(lp_f64), Val(:LogPrior))
            @test !haskey(AccumulatorTuple(lp_f64), Val(:LogLikelihood))
            @test length(AccumulatorTuple(lp_f64, ll_f64)) == 2
            @test keys(at_all64) == (:LogPrior, :LogLikelihood)
            @test collect(at_all64) == [lp_f64, ll_f64]

            # Replace the existing LogPriorAccumulator
            @test setacc!!(at_all64, lp_f32)[:LogPrior] == lp_f32
            # Check that setacc!! didn't modify the original
            @test at_all64 == AccumulatorTuple(lp_f64, ll_f64)
            # Add a new accumulator type.
            @test setacc!!(AccumulatorTuple(lp_f64), ll_f64) ==
                AccumulatorTuple(lp_f64, ll_f64)

            @test (@inferred getacc(at_all64, Val(:LogPrior))) == lp_f64
        end

        @testset "map_accumulator(s)!!" begin
            # map over all accumulators
            accs = AccumulatorTuple(lp_f32, ll_f32)
            @test (@inferred map(DynamicPPL.reset, AccumulatorTuple())) ==
                AccumulatorTuple()
            @test (@inferred map(DynamicPPL.reset, accs)) == AccumulatorTuple(
                LogPriorAccumulator(0.0f0), LogLikelihoodAccumulator(0.0f0)
            )
            # Test that the original wasn't modified.
            @test accs == AccumulatorTuple(lp_f32, ll_f32)

            # A map with a closure that changes the types of the accumulators.
            @test (@inferred map(acc -> promote_for_threadsafe_eval(acc, Float64), accs)) ==
                AccumulatorTuple(LogPriorAccumulator(1.0), LogLikelihoodAccumulator(1.0))

            # only apply to a particular accumulator
            @test map_accumulator(DynamicPPL.reset, accs, Val(:LogLikelihood)) ==
                AccumulatorTuple(lp_f32, LogLikelihoodAccumulator(0.0f0))
            @test map_accumulator(
                acc -> promote_for_threadsafe_eval(acc, Float64), accs, Val(:LogLikelihood)
            ) == AccumulatorTuple(lp_f32, LogLikelihoodAccumulator(1.0))
        end
    end

    @testset "PriorDistributionAccumulator" begin
        accs = DynamicPPL.VarInfo(
            PriorDistributionAccumulator(), RawValueAccumulator(false)
        )
        @model function f()
            x ~ Normal()
            return y ~ Normal(x)
        end
        _, accs = DynamicPPL.init!!(f(), accs, InitFromPrior(), UnlinkAll())
        vals = get_raw_values(accs)
        priors = get_priors(accs)
        @test priors[@varname(x)] == Normal()
        @test priors[@varname(y)] == Normal(vals[@varname(x)])
    end

    @testset "Base.copy" begin
        for acc in TEST_ACCUMULATORS
            # just check that it works.
            @test copy(acc) isa Any
        end

        vi = VarInfo(DynamicPPL.VectorParamAccumulator([1.0], [true], VarNamedTuple()))
        copied_vi = copy(vi)
        getacc(copied_vi, Val(:VectorParamAccumulator)).vals[1] = 2.0
        @test getacc(vi, Val(:VectorParamAccumulator)).vals == [1.0]
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
