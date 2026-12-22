module DPPLSubmodelTests

using AbstractPPL: AbstractPPL, @of, of
using DynamicPPL
using Distributions
using Test

# Dummy object that we can use to test VarNames with property lenses.
mutable struct P
    a::Float64
    b::Float64
end

struct TestParentContext{C<:DynamicPPL.AbstractContext} <: DynamicPPL.AbstractParentContext
    child::C
end
DynamicPPL.childcontext(context::TestParentContext) = context.child
DynamicPPL.setchildcontext(::TestParentContext, child) = TestParentContext(child)

function get_logp_and_rawval_accs(model::Model)
    accs = VarInfo()
    accs = setacc!!(accs, RawValueAccumulator(false))
    _, accs = init!!(model, accs, InitFromPrior(), UnlinkAll())
    return accs
end

# Models for the nested-submodel type-stability tests; see
# https://github.com/TuringLang/DynamicPPL.jl/pull/1427. Each level wraps the previous one in
# a `to_submodel`. They must be defined at module scope: a model defined in local (testset)
# scope is not type-inferrable, which would mask the property under test.
@model t2844_inner() = (x ~ Normal(); return (; x))
@model t2844_middle() = (a ~ to_submodel(t2844_inner()); return (; x=a.x))
@model t2844_outer() = (b ~ to_submodel(t2844_middle()); return (; x=b.x))
@model t2844_deeper() = (c ~ to_submodel(t2844_outer()); return (; x=c.x))

@model many_inner() = (a ~ Normal(); b ~ Normal(a))
@model function many_outer(n)
    x = zeros(n)
    for i in 1:n
        x[i] ~ to_submodel(condition(many_inner(); b=1.0))
    end
end

@model function school(y, μ)
    α ~ Normal(μ, 1)
    for j in eachindex(y)
        y[j] ~ Normal(α, 1)
    end
    return α
end
@model function schools(data)
    μ ~ Normal()
    a = Vector{Float64}(undef, length(data))
    for i in eachindex(data)
        a[i] ~ to_submodel(school(data[i], μ))
    end
end
@model function grid(data)
    a = Matrix{Any}(undef, size(data))
    for i in axes(data, 1), j in axes(data, 2)
        a[i, j] ~ to_submodel(school(data[i, j], 0.0))
    end
end
@model function districts(data)
    d = Vector{Any}(undef, 1)
    return d[1] ~ to_submodel(schools(data))
end

@testset "submodels.jl" begin
    @testset "evaluation: $(model.f)" for model in DynamicPPL.TestUtils.ALL_MODELS
        prefix_vn = @varname(my_prefix)
        context = DynamicPPL.PrefixContext(prefix_vn, DefaultContext())
        new_model = contextualize(model, context)
        # Initialize a new varinfo with the prefixed model
        _, varinfo = DynamicPPL.init!!(
            new_model, DynamicPPL.VarInfo(VectorValueAccumulator())
        )
        # Extract the resulting varnames
        vns_actual = Set(keys(varinfo))

        # Extract the ground truth varnames
        vns_expected = Set([
            AbstractPPL.prefix(vn, prefix_vn) for vn in DynamicPPL.TestUtils.varnames(model)
        ])

        # Check that all variables are prefixed correctly.
        @test vns_actual == vns_expected
    end

    @testset "parent context between prefixes" begin
        @model parent_context_model() = (a ~ Normal(); b ~ Normal(a); 0.0 ~ Normal(b))
        ctx = DynamicPPL.PrefixContext(
            @varname(p), TestParentContext(DynamicPPL.PrefixContext(@varname(q)))
        )
        model = contextualize(parent_context_model(), ctx)
        _, vi = init!!(model, VarInfo(VectorValueAccumulator()))
        @test Set(keys(vi)) == Set([@varname(p.q.a), @varname(p.q.b)])
        @test DynamicPPL.prefix(ctx, @varname(x)) == @varname(p.q.x)
    end

    @testset "$op with AbstractPPL API" for op in [condition, fix]
        x_val = 1.0
        x_logp = op == condition ? logpdf(Normal(), x_val) : 0.0

        @testset "Auto prefix" begin
            @model function inner()
                x ~ Normal()
                y ~ Normal()
                return (x, y)
            end
            @model function outer()
                return a ~ to_submodel(inner())
            end
            inner_op = op(inner(), (@varname(x) => x_val))
            @model function outer2()
                return a ~ to_submodel(inner_op)
            end
            with_inner_op = outer2()
            with_outer_op = op(outer(), (@varname(a.x) => x_val))

            # No conditioning/fixing
            @test Set(keys(VarInfo(outer()))) == Set([@varname(a.x), @varname(a.y)])

            # With conditioning/fixing
            models = [("inner", with_inner_op), ("outer", with_outer_op)]
            @testset "$name" for (name, model) in models
                # Test that the value was correctly set
                @test model()[1] == x_val
                # Test that the logp was correctly set
                accs = get_logp_and_rawval_accs(model)
                raw_vals = get_raw_values(accs)
                @test getlogjoint(accs) ==
                    x_logp + logpdf(Normal(), raw_vals[@varname(a.y)])
                # Check the keys
                @test Set(keys(raw_vals)) == Set([@varname(a.y)])
            end
        end

        @testset "No prefix" begin
            @model function inner()
                x ~ Normal()
                y ~ Normal()
                return (x, y)
            end
            @model function outer()
                return a ~ to_submodel(inner(), false)
            end
            @model function outer2()
                return a ~ to_submodel(inner_op, false)
            end
            with_inner_op = outer2()
            inner_op = op(inner(), (@varname(x) => x_val))
            with_outer_op = op(outer(), (@varname(x) => x_val))

            # No conditioning/fixing
            @test Set(keys(VarInfo(outer()))) == Set([@varname(x), @varname(y)])

            # With conditioning/fixing
            models = [("inner", with_inner_op), ("outer", with_outer_op)]
            @testset "$name" for (name, model) in models
                # Test that the value was correctly set
                @test model()[1] == x_val
                # Test that the logp was correctly set
                accs = get_logp_and_rawval_accs(model)
                raw_vals = get_raw_values(accs)
                @test getlogjoint(accs) == x_logp + logpdf(Normal(), raw_vals[@varname(y)])
                # Check the keys
                @test Set(keys(raw_vals)) == Set([@varname(y)])
            end
        end

        @testset "Manual prefix" begin
            @model function inner()
                x ~ Normal()
                y ~ Normal()
                return (x, y)
            end
            @model function outer()
                return a ~ to_submodel(prefix(inner(), :b), false)
            end
            inner_op = op(inner(), (@varname(x) => x_val))
            @model function outer2()
                return a ~ to_submodel(prefix(inner_op, :b), false)
            end
            with_inner_op = outer2()
            with_outer_op = op(outer(), (@varname(b.x) => x_val))

            # No conditioning/fixing
            @test Set(keys(VarInfo(outer()))) == Set([@varname(b.x), @varname(b.y)])

            # With conditioning/fixing
            models = [("inner", with_inner_op), ("outer", with_outer_op)]
            @testset "$name" for (name, model) in models
                # Test that the value was correctly set
                @test model()[1] == x_val
                # Test that the logp was correctly set
                accs = get_logp_and_rawval_accs(model)
                raw_vals = get_raw_values(accs)
                @test getlogjoint(accs) ==
                    x_logp + logpdf(Normal(), raw_vals[@varname(b.y)])
                # Check the keys
                @test Set(keys(raw_vals)) == Set([@varname(b.y)])
            end
        end

        @testset "Complex prefixes" begin
            @model function f()
                x = Vector{Float64}(undef, 1)
                x[1] ~ Normal()
                y ~ Normal()
                return x[1]
            end
            @model function g()
                p = P(1.0, 2.0)
                p.a ~ to_submodel(f())
                p.b ~ Normal()
                return (p.a, p.b)
            end
            expected_vns = Set([@varname(p.a.x[1]), @varname(p.a.y), @varname(p.b)])
            @test Set(keys(rand(g()))) == expected_vns

            # Check that we can condition/fix on any of them from the outside
            for vn in expected_vns
                op_g = op(g(), (vn => 1.0))
                vnt = rand(op_g)
                @test Set(keys(vnt)) == symdiff(expected_vns, Set([vn]))
            end
        end

        @testset "Nested submodels" begin
            @model function f()
                x ~ Normal()
                return y ~ Normal()
            end
            @model function g()
                return _unused ~ to_submodel(prefix(f(), :b), false)
            end
            @model function h()
                return a ~ to_submodel(g())
            end

            # No conditioning
            accs = get_logp_and_rawval_accs(h())
            raw_vals = get_raw_values(accs)
            @test Set(keys(raw_vals)) == Set([@varname(a.b.x), @varname(a.b.y)])
            @test getlogjoint(accs) ==
                logpdf(Normal(), raw_vals[@varname(a.b.x)]) +
                  logpdf(Normal(), raw_vals[@varname(a.b.y)])

            # Conditioning/fixing at the top level
            op_h = op(h(), (@varname(a.b.x) => x_val))

            # Conditioning/fixing at the second level
            op_g = op(g(), (@varname(b.x) => x_val))
            @model function h2()
                return a ~ to_submodel(op_g)
            end

            # Conditioning/fixing at the very bottom
            op_f = op(f(), (@varname(x) => x_val))
            @model function g2()
                return _unused ~ to_submodel(prefix(op_f, :b), false)
            end
            @model function h3()
                return a ~ to_submodel(g2())
            end

            models = [("top", op_h), ("middle", h2()), ("bottom", h3())]
            @testset "$name" for (name, model) in models
                accs = get_logp_and_rawval_accs(model)
                raw_vals = get_raw_values(accs)
                @test Set(keys(raw_vals)) == Set([@varname(a.b.y)])
                @test getlogjoint(accs) ==
                    x_logp + logpdf(Normal(), raw_vals[@varname(a.b.y)])
            end
        end
    end

    @testset "conditioning via model arguments" begin
        @model function f(x)
            x ~ Normal()
            return y ~ Normal()
        end
        @model function g(inner_x)
            return a ~ to_submodel(f(inner_x))
        end

        vnt = rand(g(1.0))
        @test Set(keys(vnt)) == Set([@varname(a.y)])

        vnt = rand(g(missing))
        @test Set(keys(vnt)) == Set([@varname(a.x), @varname(a.y)])
        # Without a prefix the child shares the parent's names, removals included.
        @model child_x2(x) = x[2] ~ Normal()
        @model parent_x1(x) = (
            x[1] ~ Normal(); s ~ to_submodel(child_x2([missing, x[2]]), false)
        )
        @test keys(rand(decondition(parent_x1([1.0, 2.0]), @varname(x[2])))) ==
            [@varname(x[2])]
        # A parent's argument observations stay with the parent.
        @model local_second() = (x = zeros(2); x[2] ~ Normal())
        @model local_first(x) = (x[1] ~ Normal(); s ~ to_submodel(local_second(), false))
        @test keys(rand(local_first([1.0, 2.0]))) == [@varname(x[2])]
        # Even a record or tuple argument partly observed binds nothing in such a child.
        @model covariate_r(r) = x ~ Normal(r)
        @model record_first(r) = (
            r.a ~ Normal(); r.b ~ Normal(); s ~ to_submodel(covariate_r(1.0), false)
        )
        @model tuple_first(r) = (
            r[1] ~ Normal(); r[2] ~ Normal(); s ~ to_submodel(covariate_r(1.0), false)
        )
        @test keys(rand(record_first((a=1.0, b=missing)))) == [@varname(r.b), @varname(x)]
        @test keys(rand(tuple_first((1.0, missing)))) == [@varname(r[2]), @varname(x)]
    end

    @testset "a parent binds a child's argument by whole entries" begin
        @model function child(x)
            for i in eachindex(x)
                x[i] ~ Normal()
            end
            return x
        end
        @model parent(c) = a ~ to_submodel(c)
        # A linear index into a matrix argument needs no size from the parent.
        matrix = condition(parent(child(fill(missing, 2, 2))), @varname(a.x[3]) => 9.0)
        @test matrix()[3] == 9.0
        @model function nested_child(x)
            for j in eachindex(x[1])
                x[1][j] ~ Normal()
            end
        end
        nested = parent(nested_child([[1.0 2.0; 3.0 4.0]]))
        @test_throws "inside the entry `a.x[1]`" rand(
            decondition(nested, @varname(a.x[1][3]))
        )
        @test_throws "inside the entry `a.x[1]`" rand(
            condition(nested, @varname(a.x[1][2]) => 1.0)
        )
        # Nor can it bind a child's covariate, with or without a prefix.
        @model covariate_child(y, c) = y ~ Normal(c)
        @model bare(m) = s ~ to_submodel(m, false)
        covariates = ((parent, @varname(a.c)), (bare, @varname(c)))
        for op in (condition, fix), (outer, vn) in covariates
            model = outer(covariate_child(missing, 0.0))
            @test_throws "is a covariate" rand(op(model, vn => 1.0))
        end
        # A binding beside the child's argument data keeps evaluation inferred.
        beside = condition(parent(child([missing, missing, 2.0])), @varname(a.x[1]) => 1.0)
        @test @inferred(logjoint(beside, rand(beside))) isa Float64
        # A parent's template must give the child's argument its size.
        sized = @of(a = (x=of(Array, 3),))
        two = parent(child([missing, 2.0]))
        @test_throws "must have its size (2,)" rand(
            condition(two, @varname(a.x[1]) => 1.0, sized)
        )
        # On a prefixed model, names are absolute.
        prefixed = DynamicPPL.prefix(child([missing]), @varname(p))
        @test_throws "not below model prefix p" condition(prefixed, @varname(x[1]) => 1.0)
        # An unprefixed child that receives its parent's argument leaves it a covariate.
        @model sharer(x) = s ~ to_submodel(child(x), false)
        @test_throws "is a covariate" condition(
            sharer([1.0, missing]), @varname(x[2]) => 1.0
        )
        @model function children()
            z = Vector{Any}(undef, 2)
            for i in 1:2
                z[i] ~ to_submodel(child([missing]))
            end
        end
        @test_throws "`z[end].x[1]`" condition(children(), @varname(z[end].x[1]) => 1.0)
    end

    @testset "a `NamedTuple` binds the fields of a submodel or record" begin
        @model nt_inner(y) = (a ~ Normal(); y ~ Normal(a, 1))
        @model nt_outer(y) = s ~ to_submodel(nt_inner(y))
        @model nt_whole(r) = r ~ product_distribution((a=Normal(), b=Normal()))
        @model nt_local() = r ~ product_distribution((a=Normal(), b=Normal()))
        @model nt_parent(child) = s ~ to_submodel(child)
        @model nt_unprefixed(child) = s ~ to_submodel(child, false)
        @model function nt_nested()
            x = (a=(b=0.0, c=0.0),)
            x.a.b ~ Normal()
            return x.a.c ~ Normal()
        end
        for op in (condition, fix)
            @test keys(rand(op(nt_outer(missing), (s=(a=0.3,),)))) == [@varname(s.y)]
            @test keys(rand(op(nt_nested(), (x=(a=(b=0.3,),),)))) == [@varname(x.a.c)]
            mixed = op(nt_nested(), (x=(a=(b=0.3,),),), @varname(x.a.c) => 0.5)
            @test isempty(keys(rand(mixed)))
            # A pair binds its value whole, so a child's argument can take a record.
            nt = (a=1.0, b=2.0)
            @test op(nt_parent(nt_whole(missing)), @varname(s.r) => nt)() == nt
            @test op(nt_unprefixed(nt_whole(missing)), @varname(r) => nt)() == nt
            partial = op(nt_parent(nt_local()), @varname(s.r) => (a=1.0,))
            @test_throws "partly bound" rand(partial)
        end
    end

    @testset "submodel LHS cannot be an argument" begin
        @model leaf() = x ~ Normal()
        @model argument_child(a) = a[1] ~ to_submodel(leaf())
        @test_throws "submodel LHS cannot be an argument" argument_child(zeros(2))()
    end

    @testset ":= in submodels" begin
        @testset "basic" begin
            @model function inner1()
                a ~ Normal()
                b := a + 1.0
                return a
            end
            @model function outer1()
                x ~ to_submodel(inner1())
                return x
            end

            model = outer1()
            vnt = rand(model)
            @test only(keys(vnt)) == @varname(x.a)

            accs = VarInfo((RawValueAccumulator(true),))
            a, accs = init!!(model, accs, InitFromPrior(), UnlinkAll())
            vnt = get_raw_values(accs)
            @test vnt[@varname(x.a)] == a
            @test vnt[@varname(x.b)] == vnt[@varname(x.a)] + 1.0
        end

        @testset "with sub-VarNames" begin
            # This test set also checks that templating is happening correctly for := calls
            # inside submodels. See https://github.com/TuringLang/DynamicPPL.jl/issues/1215.
            @model function inner2()
                a ~ Normal()
                b = zeros(1)
                b[1] := a + 1.0
                return a
            end
            @model function outer2()
                x ~ to_submodel(inner2())
                return x
            end

            model = outer2()
            vnt = rand(model)
            @test only(keys(vnt)) == @varname(x.a)

            accs = VarInfo((RawValueAccumulator(true),))
            a, accs = init!!(model, accs, InitFromPrior(), UnlinkAll())
            vnt = get_raw_values(accs)
            @test vnt[@varname(x.a)] == a
            @test vnt[@varname(x.b[1])] == vnt[@varname(x.a)] + 1.0
            # If the templating fails, then x.b will be stored as a GrowableArray, and
            # trying to access the entire array will fail.
            @test vnt[@varname(x.b)] isa Vector{Float64}
            @test vnt[@varname(x.b)] == [a + 1.0]
            # For good measure.
            @test vnt[@varname(x.b[:])] == [a + 1.0]
        end
    end

    @testset "deconditioning a submodel from outside" begin
        @testset "$op" for (op, deop) in [(condition, decondition), (fix, unfix)]
            @model inner() = x ~ Normal()
            @model function outer()
                return a ~ to_submodel(inner())
            end

            model = outer()
            @test only(keys(VarInfo(model))) == @varname(a.x)
            op_model = op(model, (@varname(a.x) => 1.0))
            @test isempty(keys(VarInfo(op_model)))

            deop_model = deop(op_model)
            @test only(keys(VarInfo(deop_model))) == @varname(a.x)
            deop_model2 = deop(op_model, @varname(a))
            @test only(keys(VarInfo(deop_model2))) == @varname(a.x)
            deop_model3 = deop(op_model, @varname(a.x))
            @test only(keys(VarInfo(deop_model3))) == @varname(a.x)
        end
    end

    @testset "a removal at or above a submodel's address reaches all of it" begin
        @model leaf(y) = (s ~ Exponential(); y ~ Normal(0, s))
        @model function row(ds)
            r = Vector{Float64}(undef, 2)
            for i in 1:2
                r[i] ~ to_submodel(leaf(ds[i]))
            end
        end
        m = row([1.0, 2.0])
        @test Set(keys(rand(decondition(m, @varname(r))))) ==
            Set(keys(rand(decondition(m))))
        θ = rand(m)
        @test Set(keys(rand(unfix(fix(m, θ), @varname(r))))) == Set(keys(θ))
        @model plain(d) = a ~ to_submodel(leaf(d))
        @test_throws "is a submodel's address" rand(
            decondition(plain(1.0), @varname(a[1].y))
        )
        @test_throws "indexes an argument value of type Float64" rand(
            decondition(plain(1.0), @varname(a.y[1]))
        )
    end

    @testset "submodels with indexed prefixes" begin
        # These submodels briefly failed when VNT was implemented, due to GrowableArray
        # issues (see example in https://github.com/TuringLang/DynamicPPL.jl/issues/1221).
        # They're included here to prevent regressions.
        #
        @model function inner()
            return a ~ Normal()
        end
        @model function outer()
            x = zeros(4)
            for i in eachindex(x)
                x[i] ~ to_submodel(inner())
            end
        end
        model = outer()
        vnt = rand(model)
        @test Set(keys(vnt)) == Set([@varname(x[i].a) for i in 1:4])
        for i in 1:4
            @test vnt[@varname(x[i])] isa VarNamedTuple
            @test vnt[@varname(x[i].a)] isa Float64
        end
    end

    @testset "parent and child bindings in many children" begin
        function bound(n)
            bindings = [@varname(x[i].a) => 0.5 for i in 1:n]
            return condition(many_outer(n), bindings..., @of(x = of(Array, n)))
        end
        model = bound(4)
        expected = 4 * (logpdf(Normal(), 0.5) + logpdf(Normal(0.5), 1.0))
        @test @inferred(logjoint(model, (;))) ≈ expected
        # Entering a child must cost the same whatever the size of the parent's bindings.
        function allocations(n)
            model = bound(n)
            logjoint(model, (;))
            return @allocations logjoint(model, (;))
        end
        @test allocations(40) <= 2.5 * allocations(20)
        # A removal reaches every child it names; `:` needs the template that `condition`
        # would need.
        of3 = @of(x = of(Array, 3))
        for (vn, latent, template...) in
            ((@varname(x[2].b), 2:2), (@varname(x[2:3]), 2:3), (@varname(x[:]), 1:3, of3))
            released = decondition(many_outer(3), vn, template...)
            @test Set(keys(rand(released))) ==
                Set([[@varname(x[i].a) for i in 1:3]; [@varname(x[i].b) for i in latent]])
        end
        @test_throws "need the shape" decondition(many_outer(3), @varname(x[:]))
    end

    @testset "a child keeps its own bindings under its own names" begin
        data = [[1.0, 2.0], [3.0, 4.0]]
        outer = schools(data)
        # Children that inherit nothing from the parent keep evaluation inferred.
        @inferred init!!(outer, VarInfo(), InitFromPrior(), UnlinkAll())
        # A removal that reaches only `a[2]` gives the children two types, without boxing.
        θ = rand(outer)
        evaluation(m) = (logjoint(m, θ); @allocations logjoint(m, θ))
        @test evaluation(decondition(outer, @varname(a[2].α))) == evaluation(outer)
        # Names below field and index prefixes, three levels down.
        @model outer_field(data) = s ~ to_submodel(districts(data))
        vn = @varname(s.d[1].a[2].y[1])
        @test_throws "replace the submodel's binding of `$vn`" rand(
            condition(outer_field(data), vn => 5.0)
        )
        @test vn in keys(rand(decondition(outer_field(data), vn)))
    end

    @testset "a removal through a range of submodels reaches their arguments" begin
        data = [[1.0, 2.0], [3.0, 4.0]]
        for (vn, parts) in (
            (@varname(a[1:2].y[2]), (@varname(a[1].y[2]), @varname(a[2].y[2]))),
            (@varname(a[[1, 2]].y), (@varname(a[1].y), @varname(a[2].y))),
        )
            caller = deepcopy(data)
            model = decondition(schools(caller), vn)
            θ = rand(model)
            separate = decondition(schools(data), parts...)
            @test Set(keys(θ)) == Set(keys(rand(separate)))
            @test logjoint(model, θ) ≈ logjoint(separate, θ)
            # Evaluation copies an argument before writing draws into it.
            @test caller == data
        end
        # A removal around an earlier one replaces it.
        twice = decondition(
            decondition(schools(data), @varname(a[2].y[1])), @varname(a[2].y)
        )
        @test Set(keys(rand(twice))) ⊇ Set([@varname(a[2].y[1]), @varname(a[2].y[2])])
    end

    @testset "index forms that a submodel address cannot resolve" begin
        data = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        # As for `condition`, `begin`, `end`, `:` and `CartesianIndex` need the shape that
        # only a template gives, including within a child's argument.
        unresolved = (
            @varname(a[end].y[1]),
            @varname(a[:].y),
            @varname(a[CartesianIndex(2)].y[1]),
            @varname(a[[CartesianIndex(2)]].y[1]),
            @varname(a[[1, 3]].y[end]),
        )
        for vn in unresolved
            @test_throws ArgumentError decondition(schools(data), vn)
        end
        @test_throws "need the shape" condition(schools(data), @varname(a[end].α) => 0.5)
        # A mask selects positions as it does for `condition`.
        latent_ys(model) = Set(filter(k -> occursin(".y", string(k)), keys(rand(model))))
        @test latent_ys(
            decondition(schools(data), @varname(a[[true, false, true]].y[2]))
        ) == Set([@varname(a[1].y[2]), @varname(a[3].y[2])])
        cells = [[1.0, 2.0] for i in 1:2, j in 1:2]
        # A linear index into a matrix of submodels names none of them.
        @test_throws "1-dimensional indices" rand(
            decondition(grid(cells), @varname(a[3].y[1]))
        )
        @model observed() = y ~ Normal()
        @model function bound_row(c)
            a = zeros(2)
            for i in 1:2
                a[i] ~ to_submodel(c)
            end
        end
        # A range over submodels removes each child's own binding.
        released = decondition(bound_row(condition(observed(); y=3.0)), @varname(a[1:2].y))
        @test keys(rand(released)) == [@varname(a[1].y), @varname(a[2].y)]
        # An integer index of any type addresses a submodel.
        vn = @varname(a[Int32(1)].y)
        @test keys(rand(decondition(bound_row(condition(observed(); y=3.0)), vn))) ==
            [@varname(a[1].y)]
        @test keys(rand(condition(bound_row(observed()), vn => 3.0))) == [@varname(a[2].y)]
    end

    @testset "(nested) submodels with arrays inside" begin
        # This mostly tests that templates work correctly and are propagated upwards
        # correctly.
        @model function inner()
            x = zeros(2, 2)
            x[1] ~ Normal()
            return x
        end
        @model function middle()
            return b ~ to_submodel(inner())
        end
        @model function outer()
            return a ~ to_submodel(middle())
        end

        model = middle()
        vnt = rand(model)
        @test Set(keys(vnt)) == Set([@varname(b.x[1, 1])])
        @test vnt.data.b.data.x.data isa Matrix{Float64}
        @test size(vnt.data.b.data.x.data) == (2, 2)

        model = outer()
        vnt = rand(model)
        @test Set(keys(vnt)) == Set([@varname(a.b.x[1, 1])])
        @test vnt.data.a.data.b.data.x.data isa Matrix{Float64}
        @test size(vnt.data.a.data.b.data.x.data) == (2, 2)
    end

    @testset "type stability of nested submodels (issue #2844)" begin
        # See https://github.com/TuringLang/DynamicPPL.jl/pull/1427.
        @testset "$(nameof(model.f))" for model in (
            t2844_inner(), t2844_middle(), t2844_outer(), t2844_deeper()
        )
            # The fast evaluation path: `init!!` into an `VarInfo`, under both
            # transform strategies.
            @testset "$tfm" for tfm in (UnlinkAll(), LinkAll())
                accs = setacc!!(VarInfo(), LogPriorAccumulator())
                @test @inferred(init!!(model, accs, InitFromPrior(), tfm)) isa Tuple
            end
            # Evaluating a pre-populated `VarInfo` must also stay type stable.
            vi = VarInfo(model)
            @test @inferred(
                evaluate!!(
                    model,
                    InitContext(InitFromParams(get_values(vi), nothing), UnlinkAll()),
                    vi,
                )
            ) isa Tuple
        end
    end
end

end
