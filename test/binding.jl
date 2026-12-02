module BindingStorageTests

using DynamicPPL, Test
using AbstractPPL: AbstractPPL
using Accessors: @set
using BangBang: BangBang
using DynamicPPL:
    BindingConstraint,
    BindingRoot,
    BindingTable,
    BoundValue,
    ConditionRole,
    ArgumentRole,
    FixRole,
    NoBinding,
    _binding_node_at,
    _binding_role,
    _bound_data,
    _check_nested_selection,
    _check_partial_path,
    _check_role_overlap,
    _collapse_fields,
    _convert_partial,
    _delete_role_at,
    _effective_constraints,
    _expand_selection,
    _find_placeholder,
    _matches_local_shape,
    _role_values,
    _root,
    _same_shape
using DynamicPPL.VarNamedTuples:
    VarNamedTuples, NoTemplate, PartialArray, templated_setindex!!

optic(vn) = AbstractPPL.getoptic(vn)
obs(v) = BoundValue{ConditionRole}(v)
fixd(v) = BoundValue{FixRole}(v)
arg(v) = BoundValue{ArgumentRole}(v)
# Binding node for `x` holding `entries` over root `storage`, written as the binding code
# writes it; `wrap` gives it back the `VarNamedTuple` interface for inspection.
node(storage, entries...) = binds(storage, entries...).data.x
function binds(storage, entries...; init=VarNamedTuple())
    return foldl((acc, (vn, v)) -> templated_setindex!!(acc, v, vn, storage), entries; init)
end
wrap(n) = VarNamedTuple((; x=n))
table(; roots...) = BindingTable(VarNamedTuple(values(roots)))
root(v; storage=NoTemplate(), constraints=()) = BindingRoot(v, storage, constraints)

@testset "binding storage: bound values" begin
    @test_throws ArgumentError BoundValue{Int}(1.0)
    b = fixd((a=1.0,))
    b = @set b.value = 2
    @test b isa BoundValue{FixRole,Int} && b.value == 2
    # An argument observation is an observation; a fixed value stays fixed.
    @test _binding_role(arg(1.0), @varname(x), NoTemplate()) === ConditionRole
    @test _binding_role(fixd(1.0), @varname(x), NoTemplate()) === FixRole
    @test _binding_role(nothing, @varname(x), NoTemplate()) === nothing

    # Writing below a whole value splits it and keeps each part's role.
    for (whole, vn, storage) in (
        ([1.0, 2.0], @varname(x[2]), zeros(2)),
        ((a=1.0, b=2.0), @varname(x.b), (a=0.0, b=0.0)),
        ((1.0, "s"), @varname(x[2]), (0.0, "")),
    )
        vnt = binds(storage, vn => fixd(5.0); init=wrap(obs(whole)))
        @test vnt[vn] === fixd(5.0)
        other = vn == @varname(x.b) ? @varname(x.a) : @varname(x[1])
        @test vnt[other] === obs(1.0)
    end
    # An unassigned storage slot has no template, so the write below it creates one.
    vnt = binds(Vector{Any}(undef, 2), @varname(x[2].a) => obs(1.0))
    @test vnt[@varname(x[2].a)] === obs(1.0)
    @test !haskey(vnt, @varname(x[1]))
end

@testset "binding storage: node lookup" begin
    n = node(zeros(3), @varname(x[1]) => obs(1.0), @varname(x[2]) => fixd(2.0))
    @test _binding_node_at(n, optic(@varname(_[2]))) === fixd(2.0)
    @test _binding_node_at(n, optic(@varname(_[3]))) === nothing
    @test _binding_node_at(n, optic(@varname(_[4]))) === nothing
    slice = _binding_node_at(n, optic(@varname(_[1:2])))
    @test wrap(slice)[@varname(x[1])] === obs(1.0)

    @test _binding_node_at(obs([[1.0, 2.0]]), optic(@varname(_[1][2]))) === obs(2.0)
    @test _binding_node_at(obs((a=1.0,)), optic(@varname(_.a))) === obs(1.0)
    @test _binding_node_at(obs((a=1.0,)), optic(@varname(_.b))) === nothing
    @test _binding_node_at(nothing, optic(@varname(_.a))) === nothing

    # A slice of a partly assigned argument holds only its assigned positions.
    partial = Vector{Any}(undef, 2)
    partial[1] = 1.0
    split = _binding_node_at(arg(partial), optic(@varname(_[1:2])))
    @test wrap(split)[@varname(x[1])] === arg(1.0)
    @test !haskey(wrap(split), @varname(x[2]))

    fields = node((a=0.0, b=[0.0]), @varname(x.b) => obs([2.0]))
    @test _binding_node_at(fields, optic(@varname(_.b[1]))) === obs(2.0)
    @test _binding_node_at(fields, optic(@varname(_.a))) === nothing
    tuple = BangBang.delete!!(node((0.0, ""), @varname(x[1]) => obs(1.0)), 1)
    @test _binding_node_at(tuple, optic(@varname(_[1]))) === nothing
end

@testset "binding storage: tilde roles" begin
    vn = @varname(x)
    observed = node(zeros(2), @varname(x[1]) => obs(1.0), @varname(x[2]) => obs(2.0))
    @test _binding_role(observed, vn, zeros(2)) === ConditionRole

    mixed = node(zeros(2), @varname(x[1]) => obs(1.0), @varname(x[2]) => fixd(2.0))
    @test_throws "cannot mix binding roles" _binding_role(mixed, vn, zeros(2))
    partial = node(zeros(2), @varname(x[1]) => obs(1.0))
    @test_throws "bound and latent positions" _binding_role(partial, vn, zeros(2))
    # Field bindings report the remedy, also below an array position.
    record = node((a=0.0, b=0.0), @varname(x.a) => obs(1.0))
    @test_throws "record fields need stored shape" _binding_role(record, vn, (a=0.0, b=0.0))
    records = node([(a=0.0,), (a=0.0,)], @varname(x[1].a) => obs(1.0))
    @test_throws "record fields need stored shape" _binding_role(
        records, vn, [(a=0.0,), (a=0.0,)]
    )
    complete = node((a=0.0, b=0.0), @varname(x.a) => obs(1.0), @varname(x.b) => obs(2.0))
    @test _binding_role(complete, vn, (a=0.0, b=0.0)) === ConditionRole
    nested = node(
        [zeros(2)], @varname(x[1][1]) => fixd(1.0), @varname(x[1][2]) => fixd(2.0)
    )
    @test _binding_role(nested, vn, [zeros(2)]) === FixRole
end

@testset "binding storage: bound data" begin
    @test _bound_data(obs([1.0])) == [1.0]
    array = node(zeros(2), @varname(x[1]) => obs(1.0), @varname(x[2]) => obs(2.0))
    @test _bound_data(array) == [1.0, 2.0]
    tuple = node((0, ""), @varname(x[1]) => obs(1), @varname(x[2]) => obs("s"))
    @test _bound_data(tuple) === (1, "s")
    fields = node((a=0.0, b=[0.0]), @varname(x.b) => obs([2.0]), @varname(x.a) => obs(1.0))
    @test _bound_data(fields) == (b=[2.0], a=1.0)
    # Retained field storage fixes the field order.
    @test _bound_data(fields, (a=0, b=[0.0])) == (a=1.0, b=[2.0])
    # Retained positional storage fixes the container, widening `Missing` storage.
    @test _bound_data(array, zeros(2)) == [1.0, 2.0]
    @test _bound_data(array, Vector{Missing}(missing, 2)) isa Vector{Union{Missing,Float64}}
    @test _bound_data(tuple, (0, "")) === (1, "s")
    records = node(
        [(a=0.0,), (a=0.0,)], @varname(x[1].a) => obs(1.0), @varname(x[2].a) => obs(2.0)
    )
    @test _bound_data(records, [(a=0.0,), (a=0.0,)]) == [(a=1.0,), (a=2.0,)]
    partial = node(zeros(2), @varname(x[1]) => obs(1.0))
    @test_throws "Incomplete binding" _bound_data(partial)
    @test_throws "Incomplete binding" _bound_data(partial, zeros(2))
end

@testset "binding storage: role values and removal" begin
    vn = @varname(x)
    mixed = node(zeros(3), @varname(x[1]) => obs(1.0), @varname(x[2]) => fixd(2.0))
    fixed = wrap(_role_values(mixed, FixRole))
    @test fixed[@varname(x[2])] === 2.0
    @test !haskey(fixed, @varname(x[1]))
    @test _role_values(obs(1.0), FixRole) === NoBinding()
    @test _role_values(arg(1.0), ConditionRole) === 1.0
    fields = node((a=0.0, b=0.0), @varname(x.a) => obs(1.0), @varname(x.b) => fixd(2.0))
    @test _role_values(fields, FixRole) == VarNamedTuple(; b=2.0)
    tuple = node((0.0, 0.0), @varname(x[1]) => obs(1.0), @varname(x[2]) => fixd(2.0))
    @test wrap(_role_values(tuple, FixRole))[@varname(x[2])] === 2.0
    @test !haskey(wrap(_role_values(tuple, FixRole)), @varname(x[1]))
    @test _role_values(node(zeros(1), @varname(x[1]) => obs(1.0)), FixRole) === NoBinding()
    @test _role_values(node((0.0,), @varname(x[1]) => obs(1.0)), FixRole) === NoBinding()

    kept = wrap(_delete_role_at(mixed, AbstractPPL.Iden(), FixRole, vn))
    @test kept[@varname(x[1])] === obs(1.0) && !haskey(kept, @varname(x[2]))
    kept = wrap(_delete_role_at(mixed, optic(@varname(_[1])), ConditionRole, vn))
    @test kept[@varname(x[2])] === fixd(2.0) && !haskey(kept, @varname(x[1]))
    # A position bound in the other role is kept.
    @test wrap(_delete_role_at(mixed, optic(@varname(_[2])), ConditionRole, vn)) ==
        wrap(mixed)
    @test _delete_role_at(fields, AbstractPPL.Iden(), Any, vn) === NoBinding()
    @test _delete_role_at(fields, optic(@varname(_.b)), FixRole, vn) ==
        VarNamedTuple(; a=obs(1.0))
    @test _delete_role_at(nothing, optic(@varname(_[1])), FixRole, vn) === NoBinding()
    tuple_kept = wrap(_delete_role_at(tuple, AbstractPPL.Iden(), FixRole, vn))
    @test tuple_kept[@varname(x[1])] === obs(1.0) && !haskey(tuple_kept, @varname(x[2]))

    # Removing part of a whole value keeps the rest.
    rest = wrap(_delete_role_at(obs([1.0, 2.0]), optic(@varname(_[1])), ConditionRole, vn))
    @test rest[@varname(x[2])] === obs(2.0) && !haskey(rest, @varname(x[1]))
    single = node(zeros(1), @varname(x[1]) => obs(1.0))
    @test _delete_role_at(single, optic(@varname(_[1])), ConditionRole, vn) === NoBinding()
    unpruned = _delete_role_at(
        single, optic(@varname(_[1])), ConditionRole, vn; prune=false
    )
    @test unpruned isa PartialArray && isempty(unpruned)
end

@testset "binding storage: unsupported storage" begin
    vn = @varname(x)
    @test_throws "`x`: unsupported binding storage Float64" _delete_role_at(
        obs(1.0), optic(@varname(_.a)), ConditionRole, vn
    )
    @test_throws "`x`: unsupported binding storage Vector{Float64}" _expand_selection(
        zeros(2), optic(@varname(_.a)), vn, 1.0, nothing
    )
    @test_throws "unsupported binding storage UnitRange" _expand_selection(
        1:3, optic(@varname(_[1])), vn, 1.0, nothing
    )
    @test_throws "`x[1]`: indexed binding lacks storage" _expand_selection(
        NoTemplate(), optic(@varname(_[1])), vn, 1.0, nothing
    )
    @test_throws "`x[1]`: unsupported binding storage Float64" _check_partial_path(
        1.0, optic(@varname(_[1])), @varname(x[1])
    )
end

@testset "binding storage: overlapping roles" begin
    vn = @varname(x)
    array = node(zeros(2), @varname(x[1]) => obs(1.0), @varname(x[2]) => obs(2.0))
    @test _check_role_overlap(nothing, fixd(1.0), vn) === nothing
    @test _check_role_overlap(array, obs([0.0, 0.0]), vn) === nothing
    @test _check_role_overlap(arg(1.0), obs(2.0), vn) === nothing
    @test_throws "`x[2]`: observed and fixed" _check_role_overlap(
        node(zeros(2), @varname(x[2]) => fixd(2.0)), obs([0.0, 0.0]), vn
    )
    @test_throws "observed and fixed" _check_role_overlap(arg(1.0), fixd(1.0), vn)
    # A placeholder argument entry observes nothing.
    @test _check_role_overlap(arg(missing), fixd(1.0), vn) === nothing
    @test_throws "`x[1]`: parent and child bindings overlap" _check_role_overlap(
        array, node(zeros(2), @varname(x[1]) => obs(1.0)), vn; disjoint=true
    )
    fields = node((a=0.0, b=0.0), @varname(x.a) => obs(1.0))
    @test _check_role_overlap(fields, VarNamedTuple(; b=fixd(1.0)), vn) === nothing
    @test_throws "`x.a`: observed and fixed" _check_role_overlap(
        fields, VarNamedTuple(; a=fixd(1.0)), vn
    )
end

@testset "binding storage: selections" begin
    vn = @varname(x)
    @test _expand_selection(
        zeros(2, 2), optic(@varname(_[1, :])), vn, [1.0, 2.0], nothing
    ) == [(@varname(x[1, 1]), 1.0), (@varname(x[1, 2]), 2.0)]
    # Positions pair in linear order, as `setindex!` pairs them.
    @test vec(
        _expand_selection(
            zeros(2, 2), optic(@varname(_[1:1, 1:2])), vn, [1.0, 2.0], nothing
        ),
    ) == [(@varname(x[1, 1]), 1.0), (@varname(x[1, 2]), 2.0)]
    @test _expand_selection((a=zeros(2),), optic(@varname(_.a[2])), vn, 1.0, nothing) ==
        ((@varname(x.a[2]), 1.0),)
    @test _expand_selection((1.0, 2.0), optic(@varname(_[1:2])), vn, (3.0, 4.0), nothing) ==
        [(@varname(x[1]), 3.0), (@varname(x[2]), 4.0)]
    # A removal below storage that holds nothing selects nothing.
    @test _expand_selection(
        NoTemplate(), optic(@varname(_[1])), vn, NoBinding(), nothing
    ) == ()
    @test_throws "shapes must match" _expand_selection(
        zeros(2, 2), optic(@varname(_[1, :])), vn, [1.0], nothing
    )
    @test_throws "outside retained storage" _expand_selection(
        zeros(2, 2), optic(@varname(_[3, :])), vn, [1.0, 2.0], nothing
    )
    @test_throws "requires an array value" _expand_selection(
        zeros(2), optic(@varname(_[1:2])), vn, 1.0, nothing
    )
    @test_throws "lengths must match" _expand_selection(
        (1.0, 2.0), optic(@varname(_[1:2])), vn, (3.0,), nothing
    )
    @test_throws "field is outside retained storage" _expand_selection(
        (a=zeros(2),), optic(@varname(_.b)), vn, 1.0, nothing
    )
    # An index after a slice selects within that slice.
    @test _expand_selection(zeros(3), optic(@varname(_[2:3][2])), vn, 1.0, nothing) ==
        ((@varname(x[3]), 1.0),)
end

@testset "binding storage: conversion and shape" begin
    vn = @varname(x[1])
    element = optic(@varname(_[1]))
    @test _convert_partial(1, zeros(2), element, vn) === 1.0
    @test _convert_partial(1.0, Vector{Missing}(missing, 2), element, vn) === 1.0
    @test _convert_partial(1.5, NoTemplate(), element, vn) === 1.5
    @test_throws "inexact" _convert_partial(1.5, zeros(Int, 2), element, vn)
    @test_throws "storage type Float64 cannot hold \"a\"" _convert_partial(
        "a", zeros(2), element, vn
    )
    @test_throws "element type Nothing cannot hold" _convert_partial(
        1.0, fill(nothing, 2), element, vn
    )
    @test _convert_partial(1, (0.0, ""), element, vn) === 1.0
    @test _convert_partial(1, [zeros(2)], optic(@varname(_[1][2])), vn) === 1.0
    whole = AbstractPPL.Iden()
    @test _convert_partial([1, 2], zeros(2), whole, vn) isa Vector{Float64}
    @test _convert_partial((a=1, b=[1]), (a=0.0, b=[0.0]), whole, vn) isa
        @NamedTuple{a::Float64, b::Vector{Float64}}
    @test_throws "disagrees with retained shape" _convert_partial(
        [1.0, 2.0, 3.0], zeros(2), whole, vn
    )

    @test _same_shape(zeros(2), 1:2)
    # A range cannot hold latent values, so claimed storage differs from it.
    @test !_same_shape(zeros(2), 1:2, true)
    @test !_same_shape(zeros(2), zeros(3))
    @test !_same_shape((a=1,), (b=1,))
    @test !_same_shape([[1.0], [2.0]], [[1.0], [2.0, 3.0]])
    @test _same_shape(NoTemplate(), zeros(3))
    # A binding namespace constrains only the fields it holds.
    @test _same_shape(VarNamedTuple(; a=1.0), (a=0.0, b=0.0))
    @test !_same_shape(VarNamedTuple(; a=[1.0]), (a=[0.0, 0.0], b=0.0))
end

@testset "binding storage: placeholders and local checks" begin
    @test _find_placeholder([1.0, 2.0]) === :none
    @test _find_placeholder((nothing, (a=[missing],))) === :missing
    @test _find_placeholder((nothing, 1)) === :nothing
    cyclic = Any[1.0]
    push!(cyclic, cyclic)
    @test _find_placeholder(cyclic) === :none

    # An argument observation constrains later bindings to its shape.
    c = only(_effective_constraints(root(arg([1.0]); storage=[1.0]), @varname(x)))
    @test c.role === ConditionRole && c.template == [1.0] && c.mode === Val(:shape)

    @test _matches_local_shape((a=1, b=2), (a=0, b=0, c=0))
    @test !_matches_local_shape((a=1, b=2), (a=0,))
    @test _matches_local_shape(zeros(2), (0.0, 0.0))
    @test !_matches_local_shape((0.0, 0.0), zeros(2))
    @test !_matches_local_shape(1.0, zeros(3))

    @test_throws "outside the preceding selection" _check_nested_selection(
        optic(@varname(_[1:2][3])), @varname(x)
    )
    @test _check_nested_selection(
        optic(@varname(_[[true, false, true]][2])), @varname(x)
    ) === nothing
    @test _check_partial_path([missing, 1.0], optic(@varname(_[1])), @varname(x[1])) ===
        nothing
    @test_throws "lacks storage" _check_partial_path(
        [missing, [1.0]], optic(@varname(_[1][1])), @varname(x[1][1])
    )

    # Complete field bindings under a `:shape` record template become one whole value.
    shape = BindingConstraint(@varname(x), ConditionRole, (a=0.0, b=0.0), Val(:shape))
    complete = node((a=0.0, b=0.0), @varname(x.a) => obs(1.0), @varname(x.b) => obs(2.0))
    @test _collapse_fields(complete, (shape,)) === obs((a=1.0, b=2.0))
    for kept in (
        node((a=0.0, b=0.0), @varname(x.a) => obs(1.0)),
        node((a=0.0, b=0.0), @varname(x.a) => obs(1.0), @varname(x.b) => fixd(2.0)),
    )
        @test _collapse_fields(kept, (shape,)) == kept
    end
end

@testset "binding storage: table equality" begin
    t = table(; x=root(obs(1.0)))
    @test _root(t, @varname(x[1])) === root(obs(1.0))
    @test _root(t, @varname(y)) === nothing
    @test t == table(; x=root(obs(1.0))) && hash(t) == hash(table(; x=root(obs(1.0))))
    @test t != table(; x=root(obs(2.0)))
    # Argument observations differ from conditions.
    @test t != table(; x=root(arg(1.0)))
    @test table(; x=root(NoBinding())) == table()
    # Storage and `:shape` constraints contribute their shape, `:type` ones also the type.
    @test table(; x=root(NoBinding(); storage=zeros(2))) ==
        table(; x=root(NoBinding(); storage=ones(2)))
    @test table(; x=root(NoBinding(); storage=zeros(2))) != table()
    for (short, long) in
        ((zeros(2), zeros(3)), ([zeros(2)], [zeros(3)]), ((a=[0],), (a=[0, 0],)))
        @test table(; x=root(NoBinding(); storage=short)) !=
            table(; x=root(NoBinding(); storage=long))
    end
    constrained(T, mode) = table(;
        x=root(
            NoBinding();
            constraints=(BindingConstraint(@varname(x), ConditionRole, zeros(T, 2), mode),),
        ),
    )
    @test constrained(Float64, Val(:shape)) == constrained(Int, Val(:shape))
    @test hash(constrained(Float64, Val(:shape))) == hash(constrained(Int, Val(:shape)))
    @test constrained(Float64, Val(:type)) != constrained(Int, Val(:type))
    # Unset positions do not count, whatever data they hold.
    a = node(zeros(2), @varname(x[1]) => obs(1.0))
    b = node(ones(2), @varname(x[1]) => obs(1.0))
    @test table(; x=root(a)) == table(; x=root(b))
    @test hash(table(; x=root(a))) == hash(table(; x=root(b)))
end

@testset "VarNamedTuple hooks for binding storage" begin
    partial = Vector{Any}(undef, 2)
    partial[1] = [1.0]
    index(i) = AbstractPPL.Index((i,), (;))
    @test VarNamedTuples.assigned_index_template(partial, index(2)) === NoTemplate()
    @test VarNamedTuples.assigned_index_template(partial, index(1)) == [1.0]

    empty = PartialArray(Array{Union{}}(undef, 2), falses(2))
    @test eltype(empty) === Any && isempty(empty)
    @test_throws "cannot contain assigned values" PartialArray(
        Array{Union{}}(undef, 2), trues(2)
    )
    # Concretising empty storage must not reach the bottom-typed constructor above.
    unset = PartialArray(Vector{Real}(undef, 2), falses(2))
    @test eltype(VarNamedTuples._concretise_eltype!!(unset)) === Real

    tuple = node((0.0, ""), @varname(x[1]) => obs(1.0), @varname(x[2]) => obs("s"))
    @test VarNamedTuples._all_set(tuple)
    deleted = BangBang.delete!!(tuple, 1)
    @test !VarNamedTuples._all_set(deleted)
    @test wrap(deleted)[@varname(x[2])] === obs("s") &&
        !haskey(wrap(deleted), @varname(x[1]))
    @test_throws "single integer" BangBang.delete!!(tuple, 1:2)
    @test !VarNamedTuples._all_set(node(zeros(2), @varname(x[1]) => obs(1.0)))
end

end
