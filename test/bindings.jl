module DynamicPPLBindingsTests

using Dates: now
@info "Testing $(@__FILE__)..."
__now__ = now()

using AbstractPPL: AbstractPPL
using DynamicPPL
using Distributions
using ForwardDiff: ForwardDiff
using LinearAlgebra: I, Cholesky, Symmetric
using OffsetArrays: OffsetArray
using Random: Xoshiro
using SparseArrays: sparse
using Test

@testset "bindings.jl" begin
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

    @testset "model bindings reject overlapping values" begin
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

    @testset "a binding that ends inside a range tilde" begin
        @model range_argument(x) = x[2:3] ~ MvNormal(zeros(2), I)
        partial = condition(range_argument(fill(missing, 3)), @varname(x[2]) => 1.0)
        @test_throws "partly bound" VarInfo(partial)
    end
end

@model function laws_vector(y)
    a ~ Normal()
    b ~ Normal(a)
    for i in eachindex(y)
        y[i] ~ Normal(b)
    end
end
@model function laws_allocated(y)
    y === missing && (y = zeros(2))
    for i in 1:2
        y[i] ~ Normal()
    end
end
@model function by_entry(y)
    for i in eachindex(y)
        y[i] ~ Normal()
    end
    return y
end
@model function local_three()
    y = zeros(3)
    for i in 1:3
        y[i] ~ Normal()
    end
    return y
end
@model joint(y) = y ~ MvNormal(zeros(2), I)
@model holder(c) = a ~ to_submodel(c)
@model covariate_child(c, y) = y ~ Normal(c)
@model nested_entries(y) = (y[1] ~ MvNormal(zeros(2), I); y[2] ~ MvNormal(zeros(1), I))
@model record_entries(r) = (r.a ~ Normal(); r.b ~ Normal())
struct MissingField
    a::Union{Missing,Float64}
    b::Union{Missing,Float64}
end
@testset "roles, entries and bound values" begin
    three = local_three()
    for (op, value) in (
        (condition, [1.0, missing]),
        (fix, nothing),
        (fix, MissingField(missing, 1.0)),
        (condition, Dict(:a => nothing)),
        (condition, Dict(missing => 1.0)),
        (condition, Set([missing])),
    )
        @test_throws "cannot hold `missing`" op(three, @varname(y) => value)
    end
    @test conditioned(condition(three, @varname(y) => Set([1.0])))[@varname(y)] ==
        Set([1.0])
    wrapped = DynamicPPL.TransformedValue(1.0, DynamicPPL.NoTransform())
    @test_throws "not a `TransformedValue`" condition(three, @varname(y) => wrapped)
    @test_throws "not a `TransformedValue`" fix(three; y=wrapped)
    @test_throws "is a covariate" fix(covariate_child(0.0, 1.0), @varname(c) => 1.0)
    @test_throws "argument observation" fix(by_entry([1.0, 2.0]), @varname(y[1]) => 3.0)
    nested = nested_entries([[1.0, 2.0], [3.0]])
    @test_throws "inside the entry" condition(nested, @varname(y[1][2]) => 1.0)
    @test_throws "inside the entry" decondition(nested, @varname(y[1][2]))
    @test_throws "indexes an argument value of type Float64" condition(
        by_entry(1.0), @varname(y[1]) => 2.0
    )
    @test_throws "indexes an argument value of type Dict" condition(
        by_entry(Dict(:a => 1.0)), @varname(y[:a]) => 2.0
    )
    @test_throws ArgumentError condition(by_entry([1.0, 2.0]), @varname(y[3]) => 1.0)
    # A field address must name a field of the argument; those of a `Dict` or a `Set` are
    # its storage.
    @test_throws "names no entry" condition(
        by_entry(Dict(:a => 1.0)), @varname(y.count) => 1
    )
    @test_throws "names no entry" decondition(by_entry(Set([1.0])), @varname(y.dict))
    @test_throws "names no entry" condition(by_entry([1.0, 2.0]), @varname(y.a) => 1.0)
    @test_throws "names no entry" decondition(
        record_entries((a=1.0, b=missing)), @varname(r.zzz)
    )
    # A value that replaces passed data converts exactly to the data's type (`==` admits
    # -0.0 into `Int`); elsewhere it widens the argument, as a draw does.
    @test condition(by_entry([1, 2]), @varname(y[1]) => -0.0)() == [0, 2]
    @test_throws InexactError condition(by_entry([1, 2]), @varname(y[1]) => 0.5)
    @test_throws InexactError condition(by_entry(Float32[1, 2]), @varname(y[1]) => 0.1)
    dual = ForwardDiff.Dual(0.5, 1.0)
    @test_throws MethodError condition(by_entry([1.0, 2.0]), @varname(y[1]) => dual)
    @test fix(by_entry([missing, 1.0]), @varname(y[1]) => dual)()[1] === dual
    # A `NamedTuple` binds as the same pairs do.
    partial = by_entry([1.0, missing])
    @test conditioned(condition(partial, (; y=[3.0, 4.0]))) ==
        conditioned(condition(partial, @varname(y) => [3.0, 4.0]))
    # A later binding converts as the first did; once `decondition` removes data, a binding
    # there widens the argument instead, directly or through a parent.
    rebound = condition(by_entry([1, 2]), @varname(y[1]) => 2)
    @test_throws InexactError condition(rebound, @varname(y[1]) => 0.5)
    removed = decondition(by_entry([1, 2]), @varname(y[1]))
    twice = condition(condition(removed, @varname(y[1]) => 0.5), @varname(y[1]) => 0.7)
    @test twice() == [0.7, 2.0]
    @test condition(holder(removed), @varname(a.y[1]) => 0.5)()[1] == 0.5
    # Only an array, a tuple, a named tuple or a struct that is not an array holds `missing`.
    @test keys(rand(by_entry((MissingField(missing, missing), 1.0)))) == [@varname(y[1])]
    @test keys(rand(record_entries(MissingField(missing, 1.0)))) == [@varname(r.a)]
    @test keys(rand(nested_entries([fill(missing, 2), [3.0]]))) == [@varname(y[1])]
    for y in (view([1.0, missing], :), OffsetArray([1.0, missing], 0:1), Set([missing]))
        @test_throws "collect(y)" by_entry(y)
    end
    @test_throws "inside its entry" by_entry([[1.0, missing]])
    @test_throws "a `Dict`, holds `missing`" by_entry([Dict(:a => missing), 1.0])
    @test_throws "a `SubArray`, holds `missing`" by_entry([view([missing, missing], :)])
    @test isempty(keys(rand(by_entry(view([1.0, 2.0], :)))))
    # An array without `setindex!` takes entry bindings in a copy, as a draw does.
    @test conditioned(condition(by_entry(1:2), @varname(y[1]) => 5))[@varname(y)] == [5, 2]
    ranged = decondition(by_entry(1.0:2.0), @varname(y[1]))
    @test fix(ranged, @varname(y[1]) => 5.0)() == [5.0, 2.0]
    # Storage constrains a structured array's entries, so it is bound or removed only whole.
    for y in (Symmetric([1.0 2.0; 2.0 1.0]), sparse([1.0 2.0; 2.0 1.0]))
        @test_throws "only whole" condition(by_entry(y), @varname(y[1, 2]) => 5.0)
        @test_throws "only whole" decondition(by_entry(y), @varname(y[1, 2]))
        @test_throws "only whole" rand(
            decondition(holder(by_entry(y)), @varname(a.y[1, 2]))
        )
    end
    # Changing the caller's value after construction leaves the model unchanged.
    buffer = Vector{Union{Missing,Int}}(missing, 2)
    data = Union{Missing,Float64}[1.0, 2.0]
    from_buffer, from_data = by_entry(buffer), by_entry(data)
    buffer .= 1
    data[1] = missing
    @test condition(from_buffer, @varname(y[1]) => 0.5)()[1] == 0.5
    @test from_data() == [1.0, 2.0]
end

@testset "begin, end, : and CartesianIndex need the argument or a template" begin
    of3 = AbstractPPL.@of(y = AbstractPPL.of(Array, 3))
    in_holder = AbstractPPL.@of(a = (y=AbstractPPL.of(Array, 3),))
    under(vn) = AbstractPPL.prefix(vn, @varname(a))
    through = holder(by_entry(fill(missing, 3)))
    # Integers, ranges, integer vectors and masks need no size, directly or through a parent.
    for (vn, v, at) in (
        (@varname(y[2]), 5.0, 2),
        (@varname(y[2:3]), [5.0, 6.0], 2:3),
        (@varname(y[[1, 3]]), [5.0, 6.0], [1, 3]),
        (@varname(y[[true, false, true]]), [5.0, 6.0], [1, 3]),
    )
        @test condition(local_three(), vn => v)()[at] == v
        @test condition(through, under(vn) => v)()[at] == v
    end
    after = condition(local_three(), @varname(y[2]) => 1.0)
    @test condition(after, @varname(y[[true, false, true]]) => [5.0, 6.0])() ==
        [5.0, 1.0, 6.0]
    for (vn, v, at) in (
        (@varname(y[end]), 5.0, 3),
        (@varname(y[begin]), 5.0, 1),
        (@varname(y[:]), [4.0, 5.0, 6.0], 1:3),
        (@varname(y[CartesianIndex(3)]), 5.0, 3),
    )
        @test_throws ArgumentError rand(condition(local_three(), vn => v))
        @test condition(local_three(), vn => v, of3)()[at] == v
        @test condition(by_entry(fill(missing, 3)), vn => v)()[at] == v
        @test_throws ArgumentError rand(condition(through, under(vn) => v))
        @test condition(through, under(vn) => v, in_holder)()[at] == v
        removed = decondition(by_entry([1.0, 2.0, 3.0]), vn)
        @test Set(keys(rand(removed))) == Set(@varname(y[i]) for i in at)
    end
    # An existing binding gives no size.
    bound = condition(local_three(), @varname(y[1]) => 1.0, of3)
    @test_throws "need the shape" rand(condition(bound, @varname(y[end]) => 3.0))
    # A value bound at a range of an argument is an array that `setindex!` accepts there,
    # directly or through a parent.
    direct = by_entry(fill(missing, 3))
    for (model, vn) in ((direct, @varname(y[1:2])), (through, @varname(a.y[1:2])))
        @test condition(model, vn => [5.0 6.0])()[1:2] == [5.0, 6.0]
        @test_throws DimensionMismatch rand(condition(model, vn => [1.0, 2.0, 3.0]))
        @test_throws "selects (2,) positions" rand(condition(model, vn => 1.0))
    end
    @test_throws "selects (2,) positions" condition(
        by_entry(missing), @varname(y[1:2]) => 1.0
    )
    # A template for a prefixed model starts at the prefix.
    allocated = DynamicPPL.prefix(laws_allocated(missing), @varname(p))
    sized = AbstractPPL.@of(p = (y=AbstractPPL.of(Array, 2),))
    @test keys(rand(fix(allocated, @varname(p.y[end]) => 1.0, sized))) == [@varname(p.y[1])]
    @test_throws "selects (2,) positions" condition(
        allocated, @varname(p.y[1:2]) => 1.0, sized
    )
    # A range over a tuple argument binds its elements from an array.
    tuple_arg = by_entry((missing, missing))
    @test condition(tuple_arg, @varname(y[1:2]) => [5.0, 6.0])() == (5.0, 6.0)
    @test condition(holder(tuple_arg), @varname(a.y[1:2]) => [5.0, 6.0])() == (5.0, 6.0)
    @test_throws DimensionMismatch condition(tuple_arg, @varname(y[1:2]) => [5.0])
    @test_throws "selects (2,) positions" rand(
        condition(tuple_arg, @varname(y[1:2]) => (5.0, 6.0))
    )
    @test_throws "selects (2,) positions" rand(
        condition(holder(tuple_arg), @varname(a.y[1:2]) => (5.0, 6.0))
    )
end

@testset "one binding per address" begin
    three = local_three()
    @test_throws "repeats or overlaps" condition(
        three, @varname(y[1]) => 1.0, @varname(y[1]) => 2.0
    )
    @test_throws "repeats or overlaps" fix(
        three, @varname(y[1:2]) => [1.0, 2.0], @varname(y[2]) => 3.0
    )
    @test_throws "repeats or overlaps" decondition(
        by_entry([1.0, 2.0]), @varname(y[1]), @varname(y[1:2])
    )
    @test_throws "repeats or overlaps" condition(
        by_entry([1.0, 2.0]), @varname(y[[1, 1]]) => [5.0, 6.0]
    )
    @test_throws "repeats or overlaps" condition(
        by_entry([1.0, 2.0]), @varname(y[[1 1]]) => [5.0 6.0]
    )
    mask = [true false; false true]
    @test condition(by_entry([1.0 2.0; 3.0 4.0]), @varname(y[mask]) => [5.0, 6.0])() ==
        [5.0 2.0; 3.0 6.0]
    whole = condition(three, @varname(y) => [1.0, 2.0, 3.0])
    @test_throws "values set inside it" condition(whole, @varname(y[1]) => 1.0)
    span = condition(three, @varname(y[1:2]) => [1.0, 2.0])
    @test_throws ArgumentError condition(span, @varname(y[1]) => 1.0)
    full = condition(by_entry(fill(missing, 2)), @varname(y[1:2]) => [1.0, 2.0])
    @test_throws "already bound" condition(full, @varname(y) => [3.0, 4.0])
    by_element = condition(three, @varname(y[1]) => 1.0, @varname(y[2]) => 2.0)
    @test_throws "already bound" condition(by_element, @varname(y[1:2]) => [3.0, 4.0])
    @test_throws ArgumentError condition(
        condition(three, @varname(y[1]) => 1.0), @varname(y.a) => 1.0
    )
    # A bound value is removed only whole.
    @test_throws "without naming" decondition(whole, @varname(y[2]))
    @test_throws "without naming" decondition(span, @varname(y[1]))
end

@model function extended(x)
    x = vcat(x, missing)
    for i in eachindex(x)
        x[i] ~ Normal()
    end
end
@model reshaped(x) = (x = reshape(x, 2, 2); x[1, 2] ~ Normal())
@model shortened(y) = (y = y[1:1]; y[1] ~ Normal())
@model widened(r) = (r = (a=r.a, b=r.b, c=3.0); r.a ~ Normal(); r.c ~ Normal())
@model merged(r) = (r = merge(r, (c=3.0,)); r.a ~ Normal(); r.c ~ Normal())
@model doubled(y) = (y = 2 .* y; y ~ MvNormal(zeros(2), I))
@model grown(y) = (y = vcat(y, 0.0); y ~ MvNormal(zeros(3), I))
@model shrunk(y) = (y = y[1:1]; y ~ MvNormal(zeros(1), I))
@model function keyed(; kw...)
    kw = pairs(merge(values(kw), (v=2.0,)))
    return kw ~ product_distribution((u=Normal(), v=Normal()))
end
@model overwritten(x) = (x[2] = missing; x[2] ~ Normal())
@model unobserved(y) = (y = missing; y ~ Normal())
@model second(y) = (y === missing && (y = zeros(2)); y[2] ~ Normal())
@model filled(x) = (x[2] = 0.5; x[1] ~ Normal(); x[2] ~ Normal())
@model function allocated_joint(y)
    absent = y === missing
    absent && (y = zeros(2))
    y ~ MvNormal(zeros(2), I)
    return absent
end
@model fixed_cholesky() = x ~ LKJCholesky(2, 1.0)
struct CopyBox{T}
    x::T
end
@model function copy_field(c)
    for i in eachindex(c.x)
        c.x[i] ~ Normal()
    end
end
@model function copy_keyword(; y=Union{Missing,Float64}[1.0, missing])
    for i in eachindex(y)
        y[i] ~ Normal()
    end
end
@model function imputed(x, y)
    z ~ Normal()
    for i in eachindex(x)
        ismissing(x[i]) && (x[i] = z)
    end
    return y ~ Normal(sum(x))
end
@testset "the body reads bindings as passed data" begin
    # An argument with entries to draw keeps its passed shape.
    @test_throws "must keep its shape" rand(extended([1.0, missing]))
    @test_throws "must keep its shape" rand(holder(extended([1.0, missing])))
    @test_throws "must keep its shape" rand(merged((a=missing, b=2.0)))
    @test_throws "entries that the body adds" rand(extended([1.0, 2.0]))
    @test loglikelihood(reshaped([1.0, 2.0, 3.0, 4.0]), (;)) ≈ logpdf(Normal(), 3.0)
    # Only data or only `missing`, with nothing bound or removed, may change shape.
    @test_throws "must keep its shape" condition(
        shortened([1.0, 2.0]), @varname(y[2]) => 5.0
    )()
    @test_throws "must keep its shape" condition(
        shortened(missing), @varname(y) => [1.0, 2.0]
    )()
    @test_throws "must keep its shape" rand(
        condition(merged((a=missing, b=missing)), @varname(r.a) => 1.0)
    )
    @test_throws "must keep its shape" rand(widened(MissingField(missing, 2.0)))
    # Tilde-statements on the whole argument are checked too, as are structs bound whole.
    @test_throws "must keep its shape" condition(
        grown([0.0, 0.0]), @varname(y) => [1.0, 2.0]
    )()
    @test_throws "must keep its shape" fix(grown(missing), @varname(y) => [1.0, 2.0])()
    @test_throws "beyond the value bound" condition(second(missing), @varname(y) => [1.0])()
    @test_throws "must keep its shape" decondition(grown([0.0, 0.0]), @varname(y))()
    # Removing each observed entry leaves the argument as removing it whole does.
    emptied = decondition(by_entry([1.0, 2.0]), @varname(y[1]), @varname(y[2]))
    @test fix(emptied, @varname(y) => [1.0, 2.0, 3.0])() == [1.0, 2.0, 3.0]
    nested = decondition(holder(by_entry([1.0, 2.0])), @varname(a.y[1]), @varname(a.y[2]))
    @test fix(nested, @varname(a.y) => [1.0, 2.0, 3.0])() == [1.0, 2.0, 3.0]
    @test_throws "must keep its shape" condition(shrunk([0.0, 0.0]), @varname(y[2]) => 1.0)()
    @test_throws "must keep its shape" condition(
        widened(MissingField(0.0, 0.0)), @varname(r) => MissingField(1.0, 2.0)
    )()
    @test_throws "must keep its shape" condition(keyed(; u=1.0), @varname(kw) => (u=3.0,))()
    # Roles are fixed when the model is built, whatever the body assigns.
    @test_throws "holds `missing`" rand(overwritten(Union{Missing,Float64}[1.0, 2.0]))
    @test_throws "holds `missing`" unobserved(1.0)()
    @test fix(unobserved(missing); y=2.0)() == 2.0
    @test keys(rand(filled(Union{Missing,Float64}[1.0, missing]))) == [@varname(x[2])]
    # Bindings are written into a copy of the argument before the body runs.
    for y in ([1.0, 2.0], missing)
        whole = condition(doubled(y), @varname(y) => [3.0, 4.0])
        @test loglikelihood(whole, (;)) ≈ logpdf(MvNormal(zeros(2), I), [6.0, 8.0])
    end
    inner() = Union{Missing,Float64}[missing]
    for (model, argument) in (
        (copy_field((x=inner(),)), m -> m.args.c),
        (copy_field(CopyBox(inner())), m -> m.args.c.x),
        (copy_keyword(), m -> m.defaults.y),
    )
        before = deepcopy(argument(model))
        model()
        @test isequal(argument(model), before)
    end
    # A covariate that can hold `missing` is copied too, at each evaluation.
    x = [1.0, missing]
    covariate = imputed(x, 0.5)
    @test logjoint(covariate, (; z=2.0)) ≈ logpdf(Normal(), 2.0) + logpdf(Normal(3.0), 0.5)
    @test logjoint(covariate, (; z=-1.0)) ≈ logpdf(Normal(), -1.0) + logpdf(Normal(), 0.5)
    @test isequal(x, [1.0, missing])
    # Entry bindings of an argument passed as `missing` take the body's storage.
    both = condition(allocated_joint(missing), @varname(y[1]) => 1.0, @varname(y[2]) => 2.0)
    @test logjoint(both, (;)) ≈ logpdf(MvNormal(zeros(2), I), [1.0, 2.0])
    # A template only sizes the bindings: the body still sees `missing`.
    of2 = AbstractPPL.@of(y = AbstractPPL.of(Array, 2))
    @test condition(
        allocated_joint(missing), @varname(y[1]) => 1.0, @varname(y[2]) => 2.0, of2
    )()
    @test_throws "has no storage" condition(
        joint(missing), @varname(y[1]) => 1.0, @varname(y[2]) => 2.0
    )()
    @test_throws "partly bound" condition(joint([missing, missing]), @varname(y[1]) => 1.0)()
    @test_throws "`a.r.a`: `a.r` is `missing`" rand(
        condition(holder(record_entries(missing)), (a=(r=(a=1.0, b=2.0),),))
    )
    # A fixed value is one draw of its tilde-statement.
    @test_throws "but the distribution has sample size" fix(joint(missing); y=ones(3))()
    @test_throws "has sample size" fix(local_three(), @varname(y[1]) => ones(2))()
    value = rand(Xoshiro(1), LKJCholesky(2, 1.0))
    @test fix(fixed_cholesky(); x=value)() isa Cholesky
end

@testset "binding and removal keep the model type" begin
    model = laws_vector([1.0, 2.0])
    cycle(m) = decondition(condition(m, @varname(y) => [3.0, 4.0]), @varname(y))
    once = decondition(model, @varname(y))
    @test typeof(cycle(cycle(once))) == typeof(once)
    y1_removed = decondition(model, @varname(y[1]))
    @test typeof(decondition(y1_removed, @varname(y[2]))) == typeof(y1_removed)
    @test @inferred(logjoint(y1_removed, rand(y1_removed))) isa Float64
    # Mooncake on Julia 1.12 can miscompile a later gradient if this type is a `Union`.
    partial_tuple = by_entry((0.5, missing))
    @test @inferred(
        DynamicPPL.prepare_model_argument(partial_tuple, @varname(y), partial_tuple.args.y)
    ) === (0.5, missing)
    # A removal outside a child leaves the child's bindings and their types alone.
    outer = holder(y1_removed)
    θ = rand(outer)
    allocations(m) = (logjoint(m, θ); @allocations logjoint(m, θ))
    @test allocations(decondition(outer, @varname(b))) == allocations(outer)
end

@info "Completed $(@__FILE__) in $(now() - __now__)."

end # module
