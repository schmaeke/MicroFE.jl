# Gridap reference benchmarks, on one thread (Gridap assembles serially; its parallel path is MPI through
# GridapDistributed); normally started by bench/run.jl (see bench/README.md).
#
#   julia --project=bench/gridap bench/gridap/gridap.jl [n] [case ...]   # cases: setup Poisson elasticity rhs boundary
#                                                                         # dg nonlinear solve (default: all)
#   julia --project=bench/gridap bench/gridap/gridap.jl ttfx <case>      # first call: poisson elasticity
#
# Idiomatic fast path of the Gridap tutorials: weak forms on Measures, a SparseMatrixAssembler, and repeated assembly
# into a preallocated matrix with assemble_matrix!/assemble_vector!. The mesh is simplexify(CartesianDiscreteModel),
# 6 tetrahedra per box. Nonlinear: residual_and_jacobian! of an FEOperator with the Jacobian by hand and by AD.
const tload = @elapsed using Gridap
using Gridap.FESpaces, Gridap.Geometry, Gridap.CellData, Gridap.Arrays, Gridap.Algebra
using SparseArrays, LinearAlgebra, AlgebraicMultigrid, Krylov
include(joinpath(@__DIR__, "..", "common.jl"))
using .Bench
import .Bench: a, B, μ, λ, T0, σ, source, rhs

const version = string(pkgversion(Gridap))

cube(n) = simplexify(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (n, n, n)))
const P1s = ReferenceFE(lagrangian, Float64, 1)
const P1v = ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)
linear(x) = a[1] * x[1] + a[2] * x[2] + a[3] * x[3]
displacement(x) = VectorValue(ntuple(i -> B[i][1] * x[1] + B[i][2] * x[2] + B[i][3] * x[3], 3))
energy(A, x) = x ⋅ (A * x)
lin(U, f) = get_free_dof_values(interpolate(f, U))
ncells(model) = num_cells(model)

poissonform(dΩ) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ
elasticityform(dΩ) = (u, v) -> ∫(2μ * (ε(u) ⊙ ε(v)) + λ * ((∇ ⋅ u) * (∇ ⋅ v)))dΩ

function spaces(model, reffe; k...)
    V = TestFESpace(model, reffe; k...)
    V, TrialFESpace(V)
end

function ttfx(case, csv)
    t = @elapsed begin
        model = cube(4)
        V, U = spaces(model, case == "poisson" ? P1s : P1v; conformity = :H1)
        dΩ = Measure(Triangulation(model), 2)
        assemble_matrix((case == "poisson" ? poissonform : elasticityform)(dΩ), U, V)
    end
    record("Gridap", version, "ttfx load", tload; n = 4, cells = 1, csv)
    record("Gridap", version, "ttfx first $case", t; n = 4, cells = 1, csv)
end

function setup(row, n)
    model = cube(n)
    k = (; cells = ncells(model))
    row("setup mesh", best(() -> cube(n), 2); k..., dofs = num_vertices(model))
    dΩ = Measure(Triangulation(model), 2)
    for (name, reffe, form) in (("P1", P1s, poissonform), ("P1^3", P1v, elasticityform))
        V, U = spaces(model, reffe; conformity = :H1)
        row("setup dofs $name", best(() -> spaces(model, reffe; conformity = :H1)); k..., dofs = num_free_dofs(V))
        assem = SparseMatrixAssembler(U, V)
        data = collect_cell_matrix(U, V, form(dΩ)(get_trial_fe_basis(U), get_fe_basis(V)))
        row("setup pattern $name", best(() -> allocate_matrix(assem, data), 2); k..., dofs = num_free_dofs(V),
            note = "nnz $(nnz(allocate_matrix(assem, data)))")
        GC.gc()
    end
end

function cells(row, model, name, reffe, form, f)
    V, U = spaces(model, reffe; conformity = :H1)
    Ω = Triangulation(model)
    for q in (1, 2)
        bil = form(Measure(Ω, q))
        assem = SparseMatrixAssembler(U, V)
        A = assemble_matrix(bil, assem, U, V)
        row("$name q$q", best(() -> assemble_matrix!(bil, A, assem, U, V)); cells = ncells(model), dofs = num_free_dofs(V),
            check = energy(A, lin(U, f)))
        GC.gc()
    end
end

function rhsvector(row, model)
    V, U = spaces(model, P1s; conformity = :H1)
    dΩ = Measure(Triangulation(model), 2)
    l(v) = ∫(source * v)dΩ
    assem = SparseMatrixAssembler(U, V)
    b = assemble_vector(l, assem, V)
    row("rhs q2", best(() -> assemble_vector!(l, b, assem, V)); cells = ncells(model), dofs = num_free_dofs(V), check = b ⋅ lin(U, linear))
end

function boundary(row, model)
    V, U = spaces(model, P1s; conformity = :H1)
    dΓ = Measure(BoundaryTriangulation(model), 2)
    m(u, v) = ∫(u * v)dΓ
    assem = SparseMatrixAssembler(U, V)
    A = assemble_matrix(m, assem, U, V)
    row("boundary mass q2", best(() -> assemble_matrix!(m, A, assem, U, V)); cells = ncells(model), dofs = num_free_dofs(V),
        check = energy(A, lin(U, x -> 1 + x[1])))
end

function dg(row, model, n)
    V, U = spaces(model, P1s; conformity = :L2)
    Λ = SkeletonTriangulation(model)
    dΛ, nΛ, s = Measure(Λ, 2), get_normal_vector(Λ), σ * n
    sipg(u, v) = ∫(-(jump(v * nΛ) ⋅ mean(∇(u))) - mean(∇(v)) ⋅ jump(u * nΛ) + s * (jump(u * nΛ) ⋅ jump(v * nΛ)))dΛ
    assem = SparseMatrixAssembler(U, V)
    A = assemble_matrix(sipg, assem, U, V)
    # the check vector: a ⋅ x plus the cellwise constant floor(n x₁) at the cell centroid (see bench/README.md)
    z = lin(U, linear)
    ids, xs = get_cell_dof_ids(V), get_cell_coordinates(Triangulation(model))
    ci, cx = array_cache(ids), array_cache(xs)
    for c in 1:ncells(model)
        z[getindex!(ci, ids, c)] .+= floor(n * sum(getindex!(cx, xs, c))[1] / 4)
    end
    row("DG interior facets q2", best(() -> assemble_matrix!(sipg, A, assem, U, V)); cells = ncells(model), dofs = num_free_dofs(V),
        check = energy(A, z), note = "nnz $(nnz(A))")
end

function nonlinear(row, model)
    V, U = spaces(model, P1s; conformity = :H1)
    dΩ = Measure(Triangulation(model), 2)
    res(u, v) = ∫((1 + u * u) * (∇(u) ⋅ ∇(v)) + (exp ∘ u) * v)dΩ
    jac(u, du, v) = ∫((1 + u * u) * (∇(du) ⋅ ∇(v)) + 2 * u * du * (∇(u) ⋅ ∇(v)) + (exp ∘ u) * du * v)dΩ
    assem = SparseMatrixAssembler(U, V)
    x = lin(U, x -> T0[1] * x[1] + T0[2] * x[2] + T0[3] * x[3])
    k = (; cells = ncells(model), dofs = num_free_dofs(V))
    l = ones(num_free_dofs(V))
    # the algebraic operator, as Gridap's nonlinear solvers call it
    for (name, op, note) in (("nonlinear q2", FEOperator(res, jac, U, V, assem), "Jacobian by hand"),
                             ("nonlinear q2 AD", FEOperator(res, U, V, assem), "Jacobian by AD"))
        alg = get_algebraic_operator(op)
        b, A = residual_and_jacobian(alg, x)
        row(name, best(() -> residual_and_jacobian!(b, A, alg, x)); k..., check = sum(b) + sum(A * l), note)
        name == "nonlinear q2" && row("residual q2", best(() -> residual!(b, alg, x)); k..., check = sum(b))
        GC.gc()
    end
end

function e2e(n, times)
    Bench.pipeline!(times,
        "solve setup" => function (_)
            model = cube(n)
            V = TestFESpace(model, P1s; conformity = :H1, dirichlet_tags = "boundary")
            U = TrialFESpace(V, 0.0)
            dΩ = Measure(Triangulation(model), 2)
            assem = SparseMatrixAssembler(U, V)
            u, v = get_trial_fe_basis(U), get_fe_basis(V)
            md, vd = collect_cell_matrix(U, V, poissonform(dΩ)(u, v)), collect_cell_vector(V, ∫(rhs * v)dΩ)
            (assem, md, vd, allocate_matrix(assem, md), allocate_vector(assem, vd))
        end,
        "solve assemble" => ((assem, md, vd, A, b),) -> (assemble_matrix!(A, assem, md); assemble_vector!(b, assem, vd); (A, b)),
        "solve bc" => identity,
        "solve amg setup" => ((A, b),) -> (A, b, aspreconditioner(smoothed_aggregation(A))),
        "solve cg" => ((A, b, M),) -> (b, cg(A, b; M, ldiv = true, rtol = 1e-8)))
end

function solve(row, n)
    e2e(4, Dict{String,Float64}())
    times = Dict{String,Float64}()
    b, (x, stats) = e2e(n, times)
    GC.gc()
    e2e(n, times)
    k = (; cells = 6n^3, dofs = length(b))
    for s in ("solve setup", "solve assemble", "solve bc", "solve amg setup", "solve cg")
        row(s, times[s]; k..., note = s == "solve cg" ? "$(stats.niter) iterations" : s == "solve bc" ? "free dofs only, in assembly" : "")
    end
    row("solve total", sum(values(times)); k..., check = b ⋅ x, note = "AMG (smoothed aggregation) + CG, rtol 1e-8")
end

function main()
    get(ARGS, 1, "") == "ttfx" && return ttfx(ARGS[2], get(ENV, "BENCH_CSV", ""))
    (; n, cases, csv) = Bench.args()
    row(case, t; k...) = record("Gridap", version, case, t; n, csv, k...)
    "setup" in cases && setup(row, n)
    model = cube(n)
    "Poisson" in cases && cells(row, model, "Poisson", P1s, poissonform, linear)
    "elasticity" in cases && cells(row, model, "elasticity", P1v, elasticityform, displacement)
    "rhs" in cases && (GC.gc(); rhsvector(row, model))
    "boundary" in cases && (GC.gc(); boundary(row, model))
    "nonlinear" in cases && (GC.gc(); nonlinear(row, model))
    "dg" in cases && (GC.gc(); dg(row, model, n))
    "solve" in cases && (model = nothing; GC.gc(); solve(row, n))
    record("Gridap", version, "peak RSS", 0.0; n, cells = 1, bytes = Sys.maxrss(), csv)
end

main()
