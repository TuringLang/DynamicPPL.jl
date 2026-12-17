module DynamicPPLModelTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using AbstractMCMC: AbstractMCMC
using AbstractPPL: AbstractPPL
using Distributions
using DynamicPPL
using LinearAlgebra: I, Cholesky
using ComponentArrays: ComponentVector
using DimensionalData: DimensionalData as DD
using MCMCChains: MCMCChains
using OffsetArrays: OffsetArray
using Random: Random, Xoshiro
using StableRNGs: StableRNG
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
            @test condition(model, (y=2,)).bindings.values.conditioned == expected_values
            @test condition(model; y=2).bindings.values.conditioned == expected_values
            @test condition(model; y=2).bindings.values.conditioned == expected_values
            @test (model | (y=2,)).bindings.values.conditioned == expected_values
            conditioned_model = condition(model, (y=2,))
            @test keys(VarInfo(conditioned_model)) == [@varname(x)]
        end

        @testset "conditioning AbstractDict" begin
            # condition just 1 variable
            expected_values = @vnt begin
                y := 2
            end
            @test condition(model, Dict(@varname(y) => 2)).bindings.values.conditioned ==
                expected_values
            @test condition(model, @varname(y) => 2).bindings.values.conditioned ==
                expected_values
            @test (model | (@varname(y) => 2,)).bindings.values.conditioned ==
                expected_values
            @test (model | (@varname(y) => 2)).bindings.values.conditioned ==
                expected_values
            conditioned_model = condition(model, Dict(@varname(y) => 2))
            @test keys(VarInfo(conditioned_model)) == [@varname(x)]

            # condition 2 variables
            expected_values = @vnt begin
                x := 1
                y := 2
            end
            @test condition(
                model, (@varname(x) => 1, @varname(y) => 2)
            ).bindings.values.conditioned == expected_values
            conditioned_model = condition(model, (@varname(x) => 1, @varname(y) => 2))
            @test keys(VarInfo(conditioned_model)) == []
        end

        @testset "conditioning VNT" begin
            # This is mostly to check that the VNT method exists
            expected_values = @vnt begin
                y := 2
            end
            @test condition(model, (@vnt begin
                y := 2
            end)).bindings.values.conditioned == expected_values
            @test (model | (@vnt begin
                y := 2
            end)).bindings.values.conditioned == expected_values
        end

        @testset "deconditioning" begin
            conditioned_model = condition(model, (y=2,))
            deconditioned_model = decondition(conditioned_model)
            @test keys(VarInfo(deconditioned_model)) == [@varname(x), @varname(y)]
        end

        @testset "removal markers of arguments" begin
            @model function demo_argument(x)
                m ~ Normal()
                for i in eachindex(x)
                    x[i] ~ Normal(m)
                end
            end
            argmodel = demo_argument([1.0, 2.0])
            # A removal replaces the removals below it, and a later binding wins over it.
            once = decondition(decondition(argmodel, @varname(x[1])), @varname(x))
            @test once.bindings == decondition(argmodel, @varname(x)).bindings
            # Models that remove every name compare and hash alike.
            everything = decondition(argmodel)
            @test decondition(everything, @varname(x[1])) == everything
            @test hash(decondition(everything, @varname(x[1]))) == hash(everything)
            cycle(m) = decondition(condition(m, @varname(x) => [3.0, 4.0]), @varname(x))
            @test typeof(cycle(cycle(once))) == typeof(once)
            rebound = condition(once, @varname(x) => [3.0, 4.0])
            @test keys(rand(rebound)) == [@varname(m)]
            @test conditioned(rebound)[@varname(x)] == [3.0, 4.0]
            # An argument array left with bound values alone lists them by their own type.
            bound = decondition(condition(argmodel, @varname(x[1]) => 3.0), @varname(x[2]))
            @test eltype(conditioned(bound).data.x) === Float64
            # A marker at a submodel address still removes the child's own observation.
            @model inner_argument(y) = y ~ Normal()
            @model outer_argument() = a ~ to_submodel(inner_argument(1.0))
            replaced = condition(
                decondition(outer_argument(), @varname(a.y)), @varname(a.y) => 3.0
            )
            @test logjoint(replaced, (;)) ≈ logpdf(Normal(), 3.0)
            # Removing more elements of an argument keeps the model type.
            first_element = decondition(argmodel, @varname(x[1]))
            @test typeof(decondition(first_element, @varname(x[2]))) ==
                typeof(first_element)
            # Overlapping removals add up in either order.
            @model function vector_argument(x)
                for i in eachindex(x)
                    x[i] ~ Normal()
                end
            end
            overlapping = vector_argument([1.0, 2.0, 3.0])
            for (a, b) in
                ((@varname(x[1:2]), @varname(x[2:3])), (@varname(x[2:3]), @varname(x[1:2])))
                @test length(rand(decondition(decondition(overlapping, a), b))) == 3
            end
            @test Set(keys(rand(decondition(argmodel, @varname(x[end]))))) ==
                Set([@varname(m), @varname(x[2])])
            # Deriving models leaves the input model unchanged.
            before = deepcopy(first_element.bindings)
            decondition(first_element, @varname(x[2]))
            unfix(fix(first_element, @varname(m) => 0.0), @varname(m))
            condition(first_element, @varname(x[1]) => 3.0)
            @test first_element.bindings == before
            @test Set(keys(rand(first_element))) == Set([@varname(m), @varname(x[1])])
            given = DynamicPPL.templated_setindex!!(
                VarNamedTuple(), 3.0, @varname(x[1]), zeros(2)
            )
            condition(argmodel, given, @varname(x[2]) => 4.0)
            @test !haskey(given, @varname(x[2]))
            # Removing every element, one by one or as a range, removes the argument.
            @model whole_argument(x) = x ~ MvNormal(zeros(2), I)
            each = decondition(whole_argument([1.0, 2.0]), @varname(x[1]), @varname(x[2]))
            @test keys(rand(each)) == [@varname(x)]
            whole = decondition(each, @varname(x))
            @test keys(rand(whole)) == [@varname(x)]
            @test decondition(whole, @varname(x)) === whole
            # A whole removal also reaches the longer `x` of a child that shares the names.
            @model third_entry(x) = x[3] ~ Normal()
            @model shorter(x) = (
                x[1] ~ Normal();
                s ~ to_submodel(third_entry([missing, missing, 3.0]), false)
            )
            chained = decondition(
                decondition(shorter([1.0, 2.0]), @varname(x[1:2])), @varname(x)
            )
            @test loglikelihood(chained, InitFromPrior()) == 0.0
            range = decondition(whole_argument([1.0, 2.0]), @varname(x[1:2]))
            @test keys(rand(range)) == [@varname(x)]
            # A mask removes the argument positions it selects, after Julia's shape check.
            three_argument = demo_argument([1.0, 2.0, 3.0])
            masked = decondition(three_argument, @varname(x[[true, false, true]]))
            @test Set(keys(rand(masked))) ==
                Set([@varname(m), @varname(x[1]), @varname(x[3])])
            # Every index form outside the argument throws as an integer one does.
            for vn in (@varname(x[[true, false]]), @varname(x[3:4]), @varname(x[[1, 4]]))
                @test_throws "lies beyond the argument `x`" decondition(three_argument, vn)
            end
            @test_throws "nothing there to remove" decondition(
                three_argument, @varname(x[4])
            )
            outside = DynamicPPL.templated_setindex!!(
                VarNamedTuple(), 5.0, @varname(x[4]), zeros(4)
            )
            @test_throws "`x[4]` lies beyond" condition(three_argument, outside)
            covered = condition(demo_argument(missing), @varname(x) => [1.0, 2.0])
            @test_throws "`x[3]` lies beyond" fix(covered, @varname(x[3]) => 5.0)
            # An empty splat is absent, as `missing` is.
            @model splat_argument(x...) = (x[1] ~ Normal())
            unstored = condition(splat_argument(), @varname(x[1]) => 1.0)
            @test_throws "`x` is `()`, so it has no storage" unstored()
            # An argument is bound and removed only by whole entries, also when absent.
            inside = "inside the entry `x[1]` of the argument `x`"
            nested = demo_argument([[1.0, 2.0], [3.0]])
            @test_throws inside condition(nested, @varname(x[1][2]) => 1.0)
            for bind in (condition, fix, (|))
                @test_throws inside bind(nested, (@varname(x[1][2]) => 1.0,))
                @test_throws "`x[0]` lies beyond the argument `x`" bind(
                    three_argument, (@varname(x[0]) => 1.0,)
                )
            end
            @test_throws inside fix(demo_argument([missing, 2.0]), @varname(x[1].a) => 1.0)
            @test_throws inside decondition(nested, @varname(x[1][2]))
            @test_throws inside unfix(three_argument, @varname(x[1][3]))
            @test_throws inside condition(demo_argument(missing), @varname(x[1][2]) => 1.0)
            record = demo_argument((a=[1.0, 2.0],))
            @test_throws "inside the entry `x.a`" decondition(record, @varname(x.a[1]))
            @test decondition(record, @varname(x.b[1])) isa Model
            @model function matrix_argument(x)
                for i in axes(x, 1), j in axes(x, 2)
                    x[i, j] ~ Normal()
                end
            end
            diagonal = decondition(
                matrix_argument([1.0 2.0; 3.0 4.0]), @varname(x[[true false; false true]])
            )
            @test Set(keys(rand(diagonal))) == Set([@varname(x[1, 1]), @varname(x[2, 2])])
            # A parent's removal within a child's argument resolves at the parent, as
            # `condition` does: the child's argument shape comes from a template.
            @model linear_argument(x) =
                for i in eachindex(x)
                    x[i] ~ Normal()
                end
            @model outer_argument(f, x) = a ~ to_submodel(f(x))
            M = [1.0 2.0; 3.0 4.0]
            of3 = AbstractPPL.@of(a = (x=AbstractPPL.of(Array, 3),))
            of22 = AbstractPPL.@of(a = (x=AbstractPPL.of(Array, 2, 2),))
            forms = [
                (demo_argument, [1.0, 2.0, 3.0], @varname(x[end]), of3),
                (demo_argument, [1.0, 2.0, 3.0], @varname(x[[true, false, true]]), of3),
                (matrix_argument, M, @varname(x[3]), of22),
                (matrix_argument, M, @varname(x[:, 2]), of22),
                (linear_argument, M, @varname(x[1, 2]), of22),
            ]
            for (f, x, vn, template) in forms
                own = keys(rand(decondition(f(x), vn)))
                vn_a = AbstractPPL.prefix(vn, @varname(a))
                with = template === nothing ? () : (template,)
                parent = keys(rand(decondition(outer_argument(f, x), vn_a, with...)))
                @test Set(parent) == Set(map(k -> AbstractPPL.prefix(k, @varname(a)), own))
            end
            # Without a template, `end` or a slice, which need the argument's shape, throw
            # there or at the child; integer indices take the shape at the child.
            for (f, x, vn) in forms[[1, 4]]
                vn_a = AbstractPPL.prefix(vn, @varname(a))
                @test_throws ArgumentError rand(decondition(outer_argument(f, x), vn_a))
            end
            linear = decondition(outer_argument(linear_argument, M), @varname(a.x[1, 2]))
            @test keys(rand(linear)) == [@varname(a.x[1, 2])]
            linear = decondition(outer_argument(matrix_argument, M), @varname(a.x[3]))
            @test keys(rand(linear)) == [@varname(a.x[1, 2])]
            @test_throws BoundsError decondition(
                outer_argument(matrix_argument, M), @varname(a.x[2:5]), of22
            )
            # A removal outside the child leaves its bindings, and their type, alone.
            whole = outer_argument(demo_argument, [1.0, 2.0, 3.0])
            elsewhere = decondition(whole, @varname(b))
            θ = rand(whole)
            allocations(m) = (logjoint(m, θ); @allocations logjoint(m, θ))
            @test keys(rand(elsewhere)) == keys(θ)
            @test allocations(elsewhere) == allocations(whole)
            # A removal within an argument that holds no observation is a no-op.
            @model mv_argument(x) = x ~ MvNormal(zeros(2), I)
            absent = decondition(outer_argument(mv_argument, missing), @varname(a.x[1]))
            @test keys(rand(absent)) == [@varname(a.x)]
            # Tuple elements are addressed by a single integer.
            @model tuple_argument(x) = (x[1] ~ Normal(); x[2] ~ Normal())
            @test keys(rand(decondition(tuple_argument((1.0, 2.0)), @varname(x[2])))) ==
                [@varname(x[2])]
            @test_throws "single integer" decondition(
                tuple_argument((1.0, 2.0)), @varname(x[1:2])
            )
            # A field of a `ComponentVector` and its index name the same storage.
            @model function component_argument(x)
                x.a ~ Normal()
                return x.b ~ MvNormal(zeros(2), I)
            end
            component = component_argument(ComponentVector(; a=1.0, b=[2.0, 3.0]))
            @test_throws "partly bound" rand(decondition(component, @varname(x[2])))
            @test_throws "inside the entry `x.b`" decondition(component, @varname(x.b[1]))
            @test isempty(keys(rand(decondition(component, @varname(x.c)))))
            # Binding or removing a field leaves the other fields observed.
            @test isempty(keys(rand(condition(component, @varname(x.a) => 5.0))))
            @test keys(rand(decondition(component, @varname(x.a)))) == [@varname(x[1])]
            mixed = condition(decondition(component, @varname(x[1])), @varname(x.a) => 5.0)
            @test isempty(keys(rand(mixed)))
            by_index = conditioned(condition(component, @varname(x[1]) => 5.0))
            @test by_index[@varname(x.a)] == 5.0
            # A removal naming a position outside the argument throws, also from a parent.
            @test_throws "`x[3]` lies beyond the argument `x`" unfix(
                argmodel, @varname(x[3])
            )
            beyond = decondition(whole, @varname(a.x[4]))
            @test_throws "`a.x[4]` lies beyond the argument `x`" rand(beyond)
            for bind in (condition, fix)
                @test_throws "`a.x[0]` lies outside one-based storage" bind(
                    whole, @varname(a.x[0]) => 1.0
                )
            end
            for remove in (decondition, unfix)
                @test_throws "`a.x[0]` lies outside one-based storage" remove(
                    whole, @varname(a.x[0])
                )
            end
            @model function dimensional_argument(x)
                x = collect(x)
                for i in eachindex(x)
                    x[i] ~ Normal()
                end
                return x
            end
            dimensional = dimensional_argument(DD.DimArray([1.0, 2.0, 3.0], DD.X(1:3)))
            removed = decondition(dimensional, @varname(x[X=2]))
            @test keys(rand(Xoshiro(1), removed)) == [@varname(x[2])]
            @test [DynamicPPL.hasconditioned(removed, @varname(x[X=i])) for i in 1:3] == [true, false, true]
            for bind in (condition, fix)
                @test bind(removed, @varname(x[X=2]) => 5.0)() == [1.0, 5.0, 3.0]
            end
            @model dimensional_draw(x) = x[X=2] ~ Normal()
            removed = decondition(dimensional_draw(dimensional.args.x), @varname(x[X=2]))
            @test keys(rand(Xoshiro(1), removed)) == [@varname(x[2])]
            # A removal naming no field of the argument removes nothing, also from a parent.
            @test keys(rand(decondition(argmodel, @varname(x.a)))) == [@varname(m)]
            @test keys(rand(decondition(whole, @varname(a.x.q)))) == keys(θ)
            # A property of an argument addressed by position names none of its entries.
            viewed = demo_argument(view([1.0, 2.0, 3.0], 1:2))
            @test keys(rand(decondition(viewed, @varname(x.parent)))) == [@varname(m)]
            nested = outer_argument(demo_argument, view([1.0, 2.0, 3.0], 1:2))
            @test keys(rand(decondition(nested, @varname(a.x.parent)))) == [@varname(a.m)]
            # Removing every field of a record leaves no empty record bound.
            @model record_argument(x) = (x.a ~ Normal(); x.b ~ Normal())
            fields = (@varname(x.a), @varname(x.b))
            @test !haskey(
                conditioned(decondition(record_argument((a=1.0, b=2.0)), fields...)),
                @varname(x),
            )
        end

        @testset "removal of bound values" begin
            @model function three()
                x = zeros(3)
                for i in eachindex(x)
                    x[i] ~ Normal()
                end
            end
            listed(m) = keys(DynamicPPL.conditioned(m))
            of3 = AbstractPPL.@of(x = AbstractPPL.of(Array, 3))
            # A value is removed whole, never in part.
            whole = condition(three(), @varname(x) => [1.0, 2.0, 3.0])
            @test_throws "without naming" decondition(whole, @varname(x[2]))
            @test isempty(listed(decondition(whole, @varname(x))))
            fixed_whole = fix(three(), @varname(x) => [1.0, 2.0, 3.0])
            @test_throws "without naming" unfix(fixed_whole, @varname(x[2]))
            block = condition(three(), @varname(x[1:2]) => (1.0, 2.0), of3)
            @test_throws "without naming" decondition(block, @varname(x[1]))
            @test_throws "without naming" decondition(block, @varname(x[2:3]))
            @test isempty(listed(decondition(block, @varname(x[1:2]))))
            # Values bound separately are removed by any name at or above them.
            each = condition(three(), (@varname(x[i]) => Float64(i) for i in 1:3)..., of3)
            @test listed(decondition(each, @varname(x[2]))) ==
                [@varname(x[1]), @varname(x[3])]
            @test listed(decondition(each, @varname(x[2:3]))) == [@varname(x[1])]
            # `begin`, `end` and masks resolve against the storage of the bound values.
            @test listed(decondition(each, @varname(x[end]))) ==
                [@varname(x[1]), @varname(x[2])]
            @test listed(decondition(each, @varname(x[[true, false, true]]))) ==
                [@varname(x[2])]
            # Removing every position of a value removes the value.
            @test isempty(listed(decondition(whole, @varname(x[1:3]))))
            # A record bound field by field has no positions to remove.
            @model function record()
                x = ComponentVector(; a=0.0, b=[0.0, 0.0])
                x.a ~ Normal()
                return x.b ~ MvNormal(zeros(2), I)
            end
            fields = condition(record(), @varname(x.a) => 1.0, @varname(x.b) => [2.0, 3.0])
            @test_throws "field by field" decondition(fields, @varname(x[1]))
            of_record = AbstractPPL.@of(
                x = AbstractPPL.of(ComponentVector(; a=0.0, b=[0.0, 0.0]))
            )
            @test_throws "field by field" decondition(fields, @varname(x[1]), of_record)
            @test listed(decondition(fields, @varname(x.a))) == [@varname(x.b)]
            # A parent's removal reaches a submodel's binding on the same terms.
            @model outer() =
                a ~ to_submodel(condition(three(), @varname(x) => [1.0, 2.0, 3.0]))
            @test_throws "without naming" rand(decondition(outer(), @varname(a.x[2])))
            @test length(rand(decondition(outer(), @varname(a.x)))) == 3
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

@model function two_local()
    z = zeros(2)
    for i in 1:2
        z[i] ~ Normal()
    end
end
@testset "binding a local array element by element" begin
    z1 = @varname(z[1]) => 1.0
    z2 = @varname(z[2]) => 2.0
    model = condition(condition(two_local(), z1), z2)
    @test logjoint(model, VarNamedTuple()) ≈ logpdf(Normal(), 1.0) + logpdf(Normal(), 2.0)
    @test isempty(rand(Xoshiro(1), condition(fix(two_local(), z1), z2)))
end
@testset "binding a local array by Boolean mask without a template" begin
    @model function three_local()
        x = zeros(3)
        for i in 1:3
            x[i] ~ Normal()
        end
    end
    mask = @varname(x[[true, false, true]]) => [0.1, 0.2]
    for op in (condition, fix)
        @test keys(rand(op(three_local(), mask))) == [@varname(x[2])]
    end
    @test logjoint(condition(three_local(), mask), (; x=[0.0, 0.5, 0.0])) ≈
        sum(logpdf.(Normal(), [0.1, 0.5, 0.2]))
end

@model history_child(y) = y ~ Normal()
@model function history_model(x)
    m ~ Normal()
    for i in eachindex(x)
        x[i] ~ Normal(m)
    end
    z = zeros(2)
    for i in 1:2
        z[i] ~ Normal(m)
    end
    r = (a=0.0, b=0.0)
    r.a ~ Normal()
    r.b ~ Normal(r.a)
    a ~ to_submodel(history_child(1.0))
    return nothing
end
@testset "random binding histories match a reference" begin
    parents = [
        @varname(x[1]) => @varname(m),
        @varname(x[2]) => @varname(m),
        @varname(z[1]) => @varname(m),
        @varname(z[2]) => @varname(m),
        @varname(r.b) => @varname(r.a),
    ]
    all_vns = [@varname(m); first.(parents); @varname(r.a); @varname(a.y)]
    xdata = Dict(@varname(x[1]) => 1.0, @varname(x[2]) => 2.0)
    parent = Dict(parents)
    # Each address takes its value from a fixed binding, an observed binding or argument
    # data that `decondition` has not removed, in that order; otherwise it is drawn.
    argdata(vn) = vn == @varname(a.y) ? 1.0 : get(xdata, vn, nothing)
    function role(ref, vn)
        haskey(ref.fixed, vn) && return (:fixed, ref.fixed[vn])
        haskey(ref.observed, vn) && return (:observed, ref.observed[vn])
        data = vn in ref.removed ? nothing : argdata(vn)
        return data === nothing ? (:latent, nothing) : (:observed, data)
    end
    # A parent binding cannot replace a child's own argument observation.
    shadows_child(ref) = any(
        d -> haskey(d, @varname(a.y)) && !(@varname(a.y) in ref.removed),
        (ref.observed, ref.fixed),
    )
    function check(model, ref)
        latent = Set(vn for vn in all_vns if role(ref, vn)[1] === :latent)
        params = rand(StableRNG(0), model)
        @test Set(keys(params)) == latent
        value(vn) = vn in latent ? params[vn] : role(ref, vn)[2]
        dist(vn) = haskey(parent, vn) ? Normal(value(parent[vn])) : Normal()
        function lp(kind)
            return sum(
                vn -> role(ref, vn)[1] === kind ? logpdf(dist(vn), value(vn)) : 0.0, all_vns
            )
        end
        @test logprior(model, params) ≈ lp(:latent)
        @test loglikelihood(model, params) ≈ lp(:observed)
        cond, fixd = conditioned(model), fixed(model)
        for vn in all_vns
            r, v = role(ref, vn)
            own = vn != @varname(a.y) || haskey(ref.observed, vn)
            @test haskey(cond, vn) == (r === :observed && own)
            r === :observed && own && @test cond[vn] == v
            @test haskey(fixd, vn) == (r === :fixed)
        end
    end
    for seed in 1:6
        rng = StableRNG(seed)
        model = history_model([1.0, 2.0])
        ref = (;
            observed=Dict{VarName,Float64}(),
            fixed=Dict{VarName,Float64}(),
            removed=Set{VarName}(),
        )
        for step in 1:12
            op = rand(rng, (:condition, :fix, :decondition, :unfix))
            vn, v = rand(rng, all_vns), round(randn(rng); digits=2)
            new = deepcopy(ref)
            before = deepcopy(model.bindings)
            if op in (:condition, :fix)
                bind = op === :condition ? condition : fix
                roles = (new.observed, new.fixed)
                mine, other = op === :condition ? roles : reverse(roles)
                # Cross-role overlap, and fixing argument data, throw at the call.
                if haskey(other, vn) ||
                    (op === :fix && haskey(xdata, vn) && !(vn in ref.removed))
                    @test_throws ArgumentError bind(model, vn => v)
                    continue
                end
                next = bind(model, vn => v)
                mine[vn] = v
            else
                next = (op === :decondition ? decondition : unfix)(model, vn)
                delete!(op === :decondition ? new.observed : new.fixed, vn)
                removes = op === :decondition && argdata(vn) !== nothing
                removes && push!(new.removed, vn)
            end
            @test model.bindings == before
            if shadows_child(new)
                @test_throws ArgumentError rand(next)
                continue
            end
            model, ref = next, new
            check(model, ref)
        end
    end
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

@model function laws_demo(y, z)
    a ~ Normal()
    b ~ Normal(a)
    c ~ Normal(b + z)
    return y ~ Normal(c)
end
@model function laws_vector(y)
    a ~ Normal()
    b ~ Normal(a)
    for i in eachindex(y)
        y[i] ~ Normal(b)
    end
end
@testset "model laws" begin
    model = laws_demo(1.5, 0.1)
    DynamicPPL.TestUtils.test_model_laws(
        model, (a=0.3,), (b=-0.2,); arguments=(y=2.0,), covariate=@varname(z)
    )
    DynamicPPL.TestUtils.test_model_laws(
        laws_vector([1.5, 2.5]), (a=0.3,), (b=-0.2,); arguments=(y=[2.0, 3.0],)
    )
end

@model deconditioned_mv(x) = x ~ MvNormal(zeros(2), I)
@model deconditioned_record(r) = r ~ product_distribution((a=Normal(), b=Normal()))
@model record_local() = (r ~ product_distribution((a=Normal(), b=Normal())); r)
@model mv_local() = x ~ MvNormal(zeros(2), I)
@model normal_local() = x ~ Normal()
@model independent_local() = x ~ independent_distribution(Normal())
@model absent_entries(x=missing) = (
    x = coalesce(x, zeros(2)); x[1] ~ Normal(); x[2] ~ Normal()
)
@testset "rebinding deconditioned arguments" begin
    mv = decondition(deconditioned_mv(zeros(2)))
    @test_throws "partly bound" condition(mv, @varname(x[1]) => 0.5)()
    record = deconditioned_record((a=1.0, b=2.0))
    @test_throws "partly bound" condition(decondition(record), @varname(r.a) => 3.0)()
    rebound = condition(decondition(record, @varname(r.a)), @varname(r.a) => 3.0)
    @test rebound() == (a=3.0, b=2.0)
    @test loglikelihood(rebound, (;)) ≈ logpdf(Normal(), 3.0) + logpdf(Normal(), 2.0)
    @test_throws "partly bound" fix(decondition(record), @varname(r.a) => 3.0)()
    # A local record bound by all its fields is the whole record.
    @test fix(record_local(), @varname(r.a) => 1.0, @varname(r.b) => 2.0)() ==
        (a=1.0, b=2.0)
    # A local bound in part, by field or by element, throws at its tilde-statement.
    for bind in (condition, fix)
        @test_throws "partly bound" bind(record_local(), @varname(r.a) => 1.0)()
        @test_throws "partly bound" bind(mv_local(), @varname(x[1]) => 1.0)()
    end
    # An observed local bound by element may hold a batch of draws.
    batch = (@varname(x[1]) => 1.0, @varname(x[2]) => 2.0)
    for model in (normal_local(), independent_local())
        @test loglikelihood(condition(model, batch...), (;)) ≈
            loglikelihood(Normal(), [1.0, 2.0])
    end
    draws = [@varname(x[i, j]) => Float64(i + 2(j - 1)) for i in 1:2, j in 1:2]
    @test loglikelihood(condition(mv_local(), draws...), (;)) ≈
        loglikelihood(MvNormal(zeros(2), I), [1.0 3.0; 2.0 4.0])
    other = condition(decondition(record, @varname(r.a)), @varname(r.b) => 3.0)
    @test_throws "partly bound" other()
    # A whole fixed value applies even where part of the argument is deconditioned.
    partly = deconditioned_mv(Union{Missing,Float64}[1.0, missing])
    @test fix(decondition(partly, @varname(x[1])); x=[5.0, 6.0])() == [5.0, 6.0]
    # A binding within an absent argument never reads the argument.
    absent = condition(absent_entries(), @varname(x[1]) => 5.0)
    @test conditioned(absent)[@varname(x[1])] == 5.0
    @test keys(rand(decondition(absent, @varname(x[1])))) ==
        [@varname(x[1]), @varname(x[2])]
    beyond = condition(absent_entries(), @varname(x[3]) => 1.0)
    beyond = fix(
        beyond, @varname(x[2]) => 2.0, AbstractPPL.@of(x = AbstractPPL.of(Array, 2))
    )
    @test_throws "`x[3]` lies beyond the argument `x`" beyond()
    narrow = decondition(absent_entries(Float32[1, 2]), @varname(x[1]))
    @test_throws "not exactly representable" condition(narrow, @varname(x[1]) => 0.1)
end

@model fixed_size() = x ~ MvNormal(zeros(2), I)
@model fixed_arg(x) = x ~ MvNormal(zeros(2), I)
@model fixed_kw(; x=missing) = x ~ MvNormal(zeros(2), I)
@model fixed_elem(x) = (x[1] ~ MvNormal(zeros(2), I); x)
@model fixed_uni() = x ~ Normal()
@model fixed_matrix() = x ~ filldist(Normal(), 2, 2)
@model fixed_outer() = a ~ to_submodel(fixed_size())
@model fixed_cholesky() = x ~ LKJCholesky(2, 1.0)
@testset "fixed values match the distribution's sample size" begin
    for model in [
        fix(fixed_size(); x=ones(3)),
        fix(decondition(fixed_arg(zeros(2))); x=ones(3)),
        fix(fixed_arg([missing, missing, missing]); x=ones(3)),
        fix(fixed_kw(); x=ones(3)),
        fix(fixed_elem(Any[missing]), @varname(x[1]) => ones(3)),
        fix(fixed_uni(); x=ones(3)),
        fix(fixed_matrix(); x=ones(4)),
        fix(fixed_outer(), @varname(a.x) => ones(3)),
    ]
        @test_throws "but the distribution has sample size" model(Xoshiro(1))
    end
    @test fix(fixed_size(); x=ones(2))(Xoshiro(1)) == ones(2)
    @test fix(fixed_matrix(); x=ones(2, 2))(Xoshiro(1)) == ones(2, 2)
    cholesky_value = rand(Xoshiro(1), LKJCholesky(2, 1.0))
    @test fix(fixed_cholesky(); x=cholesky_value)(Xoshiro(1)) isa Cholesky
end

struct CopyBox{T}
    x::T
end
struct CopyAbstract
    x::AbstractVector
end
mutable struct CopyMutable
    x::Union{Missing,Float64}
end
@model function copy_field(c)
    for i in eachindex(c.x)
        c.x[i] ~ Normal()
    end
end
@model copy_dict(d) = (d[:a] ~ Normal())
@model function copy_tuple(t)
    for i in eachindex(t[1])
        t[1][i] ~ Normal()
    end
end
@model function copy_keyword(; y=Union{Missing,Float64}[1.0, missing])
    for i in eachindex(y)
        y[i] ~ Normal()
    end
end
@model copy_mutable(s) = (s.x ~ Normal(); a ~ Normal())
@model copy_covariate(c, y) = (y ~ Normal(); c)
@testset "draws go into a copy of each argument that can hold `missing`" begin
    data() = Union{Missing,Float64}[1.0, missing]
    # Below the top level, only an entry holding nothing but `missing` can be drawn.
    inner() = Union{Missing,Float64}[missing]
    for (model, argument) in [
        (copy_field((x=inner(),)), m -> m.args.c),
        (copy_tuple((inner(), 2.0)), m -> m.args.t),
        (copy_field(CopyBox(inner())), m -> m.args.c.x),
        (copy_field(CopyAbstract(inner())), m -> m.args.c.x),
        (copy_keyword(), m -> m.defaults.y),
        (copy_keyword(; y=data()), m -> m.defaults.y),
        (copy_tuple(AbstractVector[inner()]), m -> m.args.t),
    ]
        before = deepcopy(argument(model))
        model()
        @test isequal(argument(model), before)
        @test length(keys(rand(model))) == length(keys(rand(model))) == 1
    end
    # An entry holding both data and `missing` is rejected when the model is built.
    @test_throws "holds `missing` inside its entry `c.x`" copy_field((x=data(),))
    @test_throws "holds `missing` inside its entry `t[1]`" copy_tuple((data(), 2.0))
    @test_throws "is a dictionary holding `missing`" copy_dict(Dict(:a => missing))
    @test copy_dict(Dict{Symbol,Any}(:a => 1.0))() == 1.0
    # A `missing` field of a mutable struct stays latent across evaluations.
    mutable_model = copy_mutable(CopyMutable(missing))
    @test Set(keys(rand(mutable_model))) == Set([@varname(s.x), @varname(a)])
    @test Set(keys(rand(mutable_model))) == Set([@varname(s.x), @varname(a)])
    # Bound values are written into a copy too.
    for y in ([1.0, 2.0], data())
        before = copy(y)
        bound = condition(copy_keyword(; y), @varname(y[2]) => 5.0)
        @test loglikelihood(bound, (;)) ≈ logpdf(Normal(), 1.0) + logpdf(Normal(), 5.0)
        @test isequal(y, before)
    end
    # Numbers never hold `missing`, so an abstract number element type needs no scan.
    @test DynamicPPL._missing_in_type(Vector{Real}) === false
    # A covariate is only read, so it is passed as given.
    covariate = data()
    @test copy_covariate(covariate, 1.0)() === covariate
end

@model function tilde_rebound(x)
    x = collect(skipmissing(x))
    m ~ Normal()
    for i in eachindex(x)
        x[i] ~ Normal(m)
    end
    return x
end
@model function tilde_reversed(x)
    x = reverse(x)
    for i in eachindex(x)
        x[i] ~ Normal()
    end
end
@model tilde_appended(x) = (x = vcat(x, 9.0); x[end] ~ Normal())
@model tilde_bound_reshaped(x) = (x = reshape(x, 2, 2); x[1, 2] ~ Normal())
@model tilde_nested_extended(x) = a ~ to_submodel(tilde_extended(x))
@model function tilde_extended(x)
    x = vcat(x, missing)
    for i in eachindex(x)
        x[i] ~ Normal()
    end
end
@model function tilde_overwritten(x)
    m ~ Normal()
    x[2] = missing
    return x[2] ~ Normal(m)
end
@model tilde_reshaped(x) = (x = reshape(x, 2, 2); x[CartesianIndex(1, 2)] ~ Normal())
@model tilde_mixed(x) = x[CartesianIndex(1, 2), 1] ~ Normal()
@model tilde_spanned(x) = (x = vcat(x, missing); x[1:3] ~ MvNormal(zeros(3), I))
@model tilde_column(x) = (x = reshape(x, 2, 2); x[:, 1] ~ MvNormal(zeros(2), I))
@model tilde_filled(x) = (x[2] = 0.5; x[1] ~ Normal(); x[2] ~ Normal())
@model tilde_built(y...) = (y = (0.0, 0.0); y[1] ~ Normal(); y[2] ~ Normal())
@testset "argument roles follow the value passed to the model" begin
    @test_throws "holds `missing`" rand(tilde_reversed([missing, 1.0]))
    # A fully observed argument's data is observed after a reshape.
    @test loglikelihood(tilde_reshaped([1.0, 2.0, 3.0, 4.0]), (;)) ≈ logpdf(Normal(), 3.0)
    @test loglikelihood(tilde_mixed(reshape(1.0:8.0, 2, 2, 2)), (;)) ≈ logpdf(Normal(), 3.0)
    # An address beyond a fully observed argument throws.
    @test_throws "`x[3]` lies beyond the argument `x`" rand(tilde_extended([1.0, 2.0]))
    @test_throws "lies beyond" rand(tilde_spanned([1.0, 2.0]))
    # An argument passed with `missing` entries must keep its shape.
    for (f, x) in (
        (tilde_extended, [1.0, missing]),
        (tilde_rebound, [missing, 1.0, 2.0]),
        (tilde_reshaped, [1.0, missing, 3.0, 4.0]),
        (tilde_column, [1.0, missing, 3.0, 4.0]),
    )
        @test_throws "must keep its shape" rand(f(x))
    end
    # Every evaluation path checks it.
    partly = Union{Missing,Float64}[1.0, missing]
    for evaluate in (
        rand,
        m -> LogDensityFunction(m),
        m -> DynamicPPL.init!!(m, VarInfo(), InitFromPrior(), UnlinkAll()),
    )
        @test_throws "must keep its shape" evaluate(tilde_extended(partly))
        @test_throws "must keep its shape" evaluate(tilde_nested_extended(partly))
    end
    # A whole binding gives the argument its shape, and the error says so.
    rebound = condition(
        tilde_bound_reshaped([missing, 2.0]), @varname(x) => [1.0, 2.0, 3.0, 4.0]
    )
    @test_throws "size (4,) as bound by `condition` or `fix`" rand(rebound)
    # A fixed entry is written into the body's value, which must keep its shape too.
    fixed_end = fix(tilde_appended(fill(missing, 2)), @varname(x[2]) => 5.0)
    @test_throws "must keep its shape" fixed_end()
    # So must one whose observations are all removed one by one.
    emptied = decondition(tilde_extended([1.0, missing]), @varname(x[1]))
    @test_throws "must keep its shape" rand(emptied)
    for removed in (
        decondition(
            condition(tilde_appended(partly), @varname(x[2]) => 5.0),
            @varname(x[1]),
            @varname(x[2]),
        ),
        decondition(tilde_appended([1.0, 2.0]), @varname(x)),
    )
        @test_throws "must keep its shape" rand(removed)
    end
    for remove in (decondition, unfix)
        empty = tilde_appended(fill(missing, 2))
        @test keys(rand(remove(empty))) == [@varname(x[3])]
        @test keys(rand(remove(tilde_nested_extended(fill(missing, 2))))) ==
            [@varname(a.x[1]), @varname(a.x[2]), @varname(a.x[3])]
        @test hash(remove(empty)) == hash(remove(empty))
        @test remove(remove(empty)) == remove(empty)
    end
    @model enclosing(child) = a ~ to_submodel(child)
    @model function enclosing_indexed(child)
        a = Vector{Any}(undef, 1)
        return a[1] ~ to_submodel(child)
    end
    @model function enclosing_unprefixed(x)
        x[2] ~ Normal()
        return a ~ to_submodel(tilde_appended(fill(missing, 2)), false)
    end
    # Removing the bindings of an argument passed wholly as `missing` leaves it free.
    for (bind, remove) in ((condition, decondition), (fix, unfix))
        child = tilde_appended(fill(missing, 2))
        bound = bind(child, @varname(x[2]) => 5.0)
        @test keys(rand(remove(bound))) == [@varname(x[3])]
        @test keys(rand(remove(bound, @varname(x[2])))) == [@varname(x[3])]
        parent = bind(enclosing(child), @varname(a.x[2]) => 5.0)
        @test keys(rand(remove(parent))) == [@varname(a.x[3])]
        @test keys(rand(remove(enclosing(parent)))) == [@varname(a.a.x[3])]
        indexed = bind(enclosing_indexed(child), @varname(a) => [(x=[1.0, 2.0],)])
        @test keys(rand(remove(indexed))) == [@varname(a[1].x[3])]
        unprefixed = enclosing_unprefixed(fill(missing, 2))
        shared = bind(unprefixed, @varname(x[1]) => 5.0)
        @test keys(rand(remove(shared))) == keys(rand(unprefixed))
    end
    @model reindexed(x) = (x = OffsetArray(x, 0:1); x[0] ~ Normal())
    @test_throws r"has axes .* but axes .* as passed" rand(
        decondition(reindexed([1.0, 2.0]))
    )
    @model wrapped(x) = (x[1] ~ Normal(); x[2] ~ Normal())
    for wrap in (adjoint, transpose)
        model = wrapped(wrap(Union{Missing,Float64}[missing, 1.0]))
        @test keys(rand(model)) == [@varname(x[1, 1])]
    end
    observed = tilde_reversed([1.0, 2.0])
    @test DynamicPPL.conditioned(decondition(observed)) == VarNamedTuple()
    @test DynamicPPL.fixed(unfix(fixed_end)) == VarNamedTuple()
    @test decondition(observed) == decondition(observed)
    @test hash(decondition(observed)) == hash(decondition(observed))
    # An absent argument is free, so the body may build it.
    @test keys(rand(tilde_built())) == [@varname(y[1]), @varname(y[2])]
    overwritten = tilde_overwritten(Union{Missing,Float64}[1.0, 2.0])
    @test_throws "holds `missing`" rand(overwritten)
    # An entry passed as `missing` is drawn over a value the body assigns.
    @test keys(rand(tilde_filled(Union{Missing,Float64}[1.0, missing]))) == [@varname(x[2])]
end

@model doubled(y) = (y = 2 .* y; y ~ MvNormal(zeros(2), I))
@model doubled_entries(y) = (y = 2 .* y; y[1] ~ Normal(); y[2] ~ Normal())
@testset "argument bindings reach the body like passed data" begin
    @test_throws "`y.parent` names no entry of the argument `y`" condition(
        doubled_entries(view([1.0, missing], 1:2)), @varname(y.parent) => [9.0, 9.0]
    )
    for y in ([1.0, 2.0], missing)
        whole = condition(doubled(y), @varname(y) => [3.0, 4.0])
        @test loglikelihood(whole, (;)) ≈ logpdf(MvNormal(zeros(2), I), [6.0, 8.0])
    end
    of2 = AbstractPPL.@of(y = AbstractPPL.of(Array, 2))
    partly = condition(doubled_entries(missing), @varname(y[1]) => 3.0, of2)
    @test loglikelihood(partly, rand(partly)) ≈ logpdf(Normal(), 6.0)
    # Its addresses are decided against the bound value, as against a passed one.
    for bind in (condition, fix)
        @test_throws "a bound argument must keep its shape" rand(
            bind(tilde_extended(missing), @varname(x) => [1.0])
        )
        # A binding outside the argument throws as such an address does.
        for y in ([missing, 2.0], (missing, 2.0))
            @test_throws "`y[3]` lies beyond the argument `y`" bind(
                doubled_entries(y), @varname(y[3]) => 1.0
            )
        end
    end
    # A template-backed observation that the body clears throws, as a passed one does.
    ofx = AbstractPPL.@of(x = AbstractPPL.of(Array, 2))
    cleared = condition(tilde_overwritten(missing), @varname(x[2]) => 5.0, ofx)
    @test_throws "holds `missing`" rand(cleared)
    filled = condition(doubled_entries([missing, 2.0]), @varname(y[1]) => 3.0)
    @test loglikelihood(filled, (;)) ≈ logpdf(Normal(), 6.0) + logpdf(Normal(), 4.0)
end

@model binding_leaf(x=missing) = (x ~ Normal(); x)
@model binding_mv(x) = x ~ MvNormal(zeros(2), I)
@model function binding_alloc(x=missing, n=2)
    x === missing && (x = Vector{Float64}(undef, n))
    for i in 1:n
        x[i] ~ Normal()
    end
    return x
end
@model binding_indexed(x) = x[1] ~ Normal()
@model binding_seen(x) = (seen = copy(x); x[1] ~ Normal(); x[2] ~ Normal(); seen)
@model binding_whole(x, dist) = x ~ dist
@model binding_kwsplat(; kw...) = kw ~ product_distribution((a=Normal(), b=Normal()))
@model binding_slice(x) = (x[1:2] ~ MvNormal(zeros(2), I); x)
@model binding_rows(x) = (x[1] ~ MvNormal(zeros(1), I); x[2] ~ MvNormal(zeros(1), I))
struct BindingFields
    a::Any
    b::Float64
end
@model binding_fields(x) = (x.a ~ Normal(); x.b ~ Normal())
@model binding_blanked(x) = (x = [missing, x[2]]; x ~ MvNormal(zeros(2), I))
@testset "binding validation" begin
    template = AbstractPPL.@of(x = AbstractPPL.of(Array, 2))
    # A partly bound `missing` argument stays `missing`; its tildes read the bindings.
    @test fix(binding_alloc(), @varname(x[1]) => 5.0)()[1] == 5.0
    allocated = condition(binding_alloc(), @varname(x[1]) => 5.0)
    @test allocated()[1] == 5.0
    @test keys(rand(allocated)) == [@varname(x[2])]
    @test loglikelihood(allocated, rand(allocated)) ≈ logpdf(Normal(), 5.0)
    # With a template, the body sees the bound values and `missing` elsewhere.
    for bind in (condition, fix)
        seen = bind(binding_seen(missing), @varname(x[2]) => 2.0, template)
        @test isequal(seen(), [missing, 2.0])
    end
    @test_throws "partly bound" condition(binding_kwsplat(), @varname(kw.a) => 5.0)()
    # A whole bound value that lacks the tilde's field does not bind it.
    for bind in (condition, fix)
        @test_throws "partly bound" bind(binding_fields(missing); x=(a=1.0,))()
    end
    @test_throws "partly bound" condition(binding_mv(missing), @varname(x[1]) => 5.0)()
    @test_throws "partly bound" fix(binding_mv(missing), @varname(x[1]) => 5.0)()
    @test_throws "has no storage" binding_indexed(missing)()
    @test_throws "has no storage" DynamicPPL.setthreadsafe(binding_indexed(missing), true)()
    prefixed = DynamicPPL.prefix(binding_leaf(), @varname(p))
    @test_throws "not below model prefix p" condition(prefixed; x=1.0)
    @test_throws "not below model prefix p" condition(prefixed, @varname(p) => 1.0)
    observed = DynamicPPL.prefix(binding_leaf(1.0), @varname(p))
    @test_throws "not below model prefix p" decondition(observed, @varname(x))
    @test_throws "not below model prefix p" unfix(prefixed, @varname(x))
    @test keys(rand(decondition(observed))) == [@varname(p.x)]
    @test_throws "partly bound" binding_mv([1.0, missing])()
    @test_throws "partly bound" binding_mv((1.0, missing))()
    @test_throws "partly bound" binding_whole([missing, 1.0], Normal())()
    # The value passed decides what is observed, not the body's value at the tilde.
    @test_throws "holds `missing`" binding_blanked([1.0, 2.0])()
    # An argument whose element type admits `missing` is observed once no entry is.
    @test logjoint(binding_mv(Union{Missing,Float64}[1.0, 2.0]), (;)) ≈
        logpdf(MvNormal(zeros(2), I), [1.0, 2.0])
    filled = condition(binding_mv([1.0, missing]), @varname(x[2]) => 5.0)
    @test loglikelihood(filled, (;)) ≈ logpdf(MvNormal(zeros(2), I), [1.0, 5.0])
    @test_throws "partly bound" deconditioned_record((a=missing, b=1.0))()
    @test_throws "partly bound" binding_kwsplat(; a=missing, b=1.0)()
    # A non-empty value whose entries are all `missing` is latent, like `missing` itself.
    allmissing = binding_mv([missing, missing])
    @test keys(VarInfo(allmissing)) == [@varname(x)]
    params = rand(allmissing)
    @test logprior(allmissing, params) ≈ logpdf(MvNormal(zeros(2), I), params[@varname(x)])
    @test loglikelihood(allmissing, params) == 0
    @test_throws "partly bound" condition(allmissing, @varname(x[2]) => 5.0)()
    data = [missing, missing, 1.0]
    @test !any(ismissing, binding_slice(data)())
    @test isequal(data, [missing, missing, 1.0])
    record_dist = product_distribution((a=Normal(), b=MvNormal(zeros(1), I)))
    allmissing_record = binding_whole((a=missing, b=[missing]), record_dist)
    @test keys(rand(allmissing_record)) == [@varname(x)]
    @test isempty(conditioned(allmissing_record))
    @test keys(rand(binding_kwsplat(; a=missing, b=missing))) == [@varname(kw)]
    @test isempty(rand(binding_whole(Union{Missing,Float64}[], MvNormal(zeros(0), I))))
    # `conditioned` and `fix` agree with evaluation on which argument entries are data.
    rows = binding_rows([Union{Missing,Float64}[missing], [1.0]])
    @test keys(conditioned(rows)) == [@varname(x[2])]
    @test isempty(rand(fix(rows, @varname(x[1]) => [2.0])))
    @test keys(rand(binding_rows([[missing], [1.0]]))) == [@varname(x[1])]
    @test keys(rand(binding_rows(([missing], [1.0])))) == [@varname(x[1])]
    fields = binding_fields(BindingFields(missing, 1.0))
    @test keys(conditioned(fields)) == [@varname(x.b)]
    @test isempty(rand(fix(fields, @varname(x.a) => 0.5)))
    @test keys(conditioned(binding_seen((missing, 1.0)))) == [@varname(x[2])]
    @test keys(conditioned(binding_leaf(nothing))) == [@varname(x)]
    @test_throws "argument observation" fix(binding_leaf(nothing); x=1.0)
    empty_data = binding_whole(Union{Missing,Float64}[], MvNormal(zeros(0), I))
    @test keys(conditioned(empty_data)) == [@varname(x)]
    @test conditioned(binding_indexed(Vector{Vector{Float64}}(undef, 1))) isa VarNamedTuple
    @test_throws "not a `VarInfo`" condition(binding_leaf(), VarInfo(binding_leaf()))
    transformed = DynamicPPL.TransformedValue([0.5], DynamicPPL.Unlink())
    @test_throws "not a `TransformedValue`" fix(binding_leaf(), transformed)
    @test_throws "use `decondition`" condition(binding_leaf(); x=missing)
    @test_throws "use `unfix`" fix(binding_leaf(), @varname(x) => [1.0, nothing])
    # Typed argument storage must hold an element binding exactly.
    @test_throws "not exactly representable" condition(
        binding_seen(Float32[1, 2]), @varname(x[1]) => 0.1
    )
    # A present argument supplies the storage, so a template must have its size.
    @test_throws "must have its size (3,)" condition(
        binding_alloc([1.0, 2.0, 3.0]), @varname(x[1]) => 5.0, template
    )
    # Storage with an abstract integer element type holds any integer.
    for T in (Integer, Signed)
        bound = condition(decondition(binding_indexed(T[0, 0])), @varname(x[1]) => 2)
        @test conditioned(bound)[@varname(x[1])] === 2
    end
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
