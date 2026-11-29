# Gridap on N MPI ranks through GridapDistributed, for the scaling rows of Gridap; normally started by bench/run.jl
# (see bench/README.md). Started without MPI, the script launches itself on `ranks` ranks (MPI.jl's mpiexec, ranks bound
# to cores):
#
#   julia --project=bench/gridap bench/gridap/gridap_mpi.jl ranks=N [n] [case ...]
#       cases: Poisson elasticity rhs boundary dg nonlinear (default: all)
#
# The same forms, mesh (simplexify of a CartesianDiscreteModel, here partitioned into N boxes of the cube) and checks as
# bench/gridap/gridap.jl. Each time is that of the slowest rank (as for DOLFINx), the least of 3 after a warm-up, and
# includes the exchange of ghost entries. Check vectors are taken into the column layout of the matrix (or the layout of
# the vector) before the products.
using MPI

if !haskey(ENV, "PMI_RANK")   # the launcher: MPI.jl's mpiexec on the ranks given
    i = findfirst(startswith("ranks="), ARGS)
    np = i === nothing ? 2 : parse(Int, ARGS[i][7:end])
    rest = [a for a in ARGS if !startswith(a, "ranks=")]
    run(`$(mpiexec()) -bind-to core -n $np $(Base.julia_cmd()) --project=$(Base.active_project()) $(@__FILE__) $rest`)
    exit()
end

using Gridap, GridapDistributed, PartitionedArrays, LinearAlgebra, Printf
using Gridap.FESpaces, Gridap.Algebra
include(joinpath(@__DIR__, "..", "common.jl"))
using .Bench
import .Bench: a, B, μ, λ, T0, σ, source

const version = string(pkgversion(Gridap))
const NOTE = "GridapDistributed $(pkgversion(GridapDistributed)), ranks bound to cores"
const P1s = ReferenceFE(lagrangian, Float64, 1)
const P1v = ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)
linear(x) = a[1] * x[1] + a[2] * x[2] + a[3] * x[3]
displacement(x) = VectorValue(ntuple(i -> B[i][1] * x[1] + B[i][2] * x[2] + B[i][3] * x[3], 3))
poissonform(dΩ) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ
elasticityform(dΩ) = (u, v) -> ∫(2μ * (ε(u) ⊙ ε(v)) + λ * ((∇ ⋅ u) * (∇ ⋅ v)))dΩ
spaces(model, reffe; k...) = (V = TestFESpace(model, reffe; k...); (V, TrialFESpace(V)))

# the least over k runs of the time of the slowest rank, after a warm-up
function pbest(f, k = 3)
    f()
    minimum(1:k) do _
        MPI.Barrier(MPI.COMM_WORLD)
        MPI.Allreduce(@elapsed(f()), max, MPI.COMM_WORLD)
    end
end

# x in the index layout r (the columns of a matrix, or a vector's rows), ghosts updated
function into(x, r)
    y = similar(x, r)
    copy!(y, x)
    wait(consistent!(y))
    y
end
energy(A, x) = (y = into(x, axes(A, 2)); dot(y, A * y))

function cells(row, model, name, reffe, form, f)
    V, U = spaces(model, reffe; conformity = :H1)
    Ω = Triangulation(model)
    x = get_free_dof_values(interpolate(f, U))
    for q in (1, 2)
        bil = form(Measure(Ω, q))
        assem = SparseMatrixAssembler(U, V)
        A = assemble_matrix(bil, assem, U, V)
        row("$name q$q", pbest(() -> assemble_matrix!(bil, A, assem, U, V)); dofs = num_free_dofs(V), check = energy(A, x))
    end
end

function rhsvector(row, model)
    V, U = spaces(model, P1s; conformity = :H1)
    dΩ = Measure(Triangulation(model), 2)
    l(v) = ∫(source * v)dΩ
    assem = SparseMatrixAssembler(U, V)
    b = assemble_vector(l, assem, V)
    row("rhs q2", pbest(() -> assemble_vector!(l, b, assem, V)); dofs = num_free_dofs(V),
        check = dot(b, into(get_free_dof_values(interpolate(linear, U)), axes(b, 1))))
end

function boundary(row, model)
    V, U = spaces(model, P1s; conformity = :H1)
    dΓ = Measure(BoundaryTriangulation(model), 2)
    m(u, v) = ∫(u * v)dΓ
    assem = SparseMatrixAssembler(U, V)
    A = assemble_matrix(m, assem, U, V)
    row("boundary mass q2", pbest(() -> assemble_matrix!(m, A, assem, U, V)); dofs = num_free_dofs(V),
        check = energy(A, get_free_dof_values(interpolate(x -> 1 + x[1], U))))
end

function dg(row, model, n)
    V, U = spaces(model, P1s; conformity = :L2)
    Λ = SkeletonTriangulation(model)
    dΛ, nΛ, s = Measure(Λ, 2), get_normal_vector(Λ), σ * n
    sipg(u, v) = ∫(-(jump(v * nΛ) ⋅ mean(∇(u))) - mean(∇(v)) ⋅ jump(u * nΛ) + s * (jump(u * nΛ) ⋅ jump(v * nΛ)))dΛ
    assem = SparseMatrixAssembler(U, V)
    A = assemble_matrix(sipg, assem, U, V)
    # the check vector: a ⋅ x plus the cellwise constant floor(n x₁) at the cell centroid (see bench/README.md), on the
    # local cells of each part (owned and ghost, whose dofs are owned and ghost dofs)
    z = get_free_dof_values(interpolate(linear, U))
    map(local_views(z), local_views(V), local_views(model)) do zl, Vl, ml
        ids, xs = get_cell_dof_ids(Vl), get_cell_coordinates(Triangulation(ml))
        for c in 1:num_cells(ml)
            zl[ids[c]] .+= floor(n * sum(xs[c])[1] / 4)
        end
    end
    row("DG interior facets q2", pbest(() -> assemble_matrix!(sipg, A, assem, U, V)); dofs = num_free_dofs(V),
        check = energy(A, z))
end

function nonlinear(row, model)
    V, U = spaces(model, P1s; conformity = :H1)
    dΩ = Measure(Triangulation(model), 2)
    res(u, v) = ∫((1 + u * u) * (∇(u) ⋅ ∇(v)) + (exp ∘ u) * v)dΩ
    jac(u, du, v) = ∫((1 + u * u) * (∇(du) ⋅ ∇(v)) + 2 * u * du * (∇(u) ⋅ ∇(v)) + (exp ∘ u) * du * v)dΩ
    alg = get_algebraic_operator(FEOperator(res, jac, U, V, SparseMatrixAssembler(U, V)))
    x = get_free_dof_values(interpolate(x -> T0[1] * x[1] + T0[2] * x[2] + T0[3] * x[3], U))
    b, A = residual_and_jacobian(alg, x)
    l = pfill(1.0, partition(axes(A, 2)))
    row("nonlinear q2", pbest(() -> residual_and_jacobian!(b, A, alg, x)); dofs = num_free_dofs(V),
        check = sum(b) + sum(A * l), note = "Jacobian by hand; " * NOTE)
    row("residual q2", pbest(() -> residual!(b, alg, x)); dofs = num_free_dofs(V), check = sum(b))
end

function main(distribute)
    (; n, cases, csv) = Bench.args()
    cases = filter(in(("Poisson", "elasticity", "rhs", "boundary", "dg", "nonlinear")), cases)
    np = MPI.Comm_size(MPI.COMM_WORLD)
    ranks = distribute(LinearIndices((np,)))
    parts = Tuple(Int.(MPI.Dims_create(np, [0, 0, 0])))
    model = simplexify(CartesianDiscreteModel(ranks, parts, (0, 1, 0, 1, 0, 1), (n, n, n)))
    # rows on the first rank; the checks reduce over all ranks, so they are computed on all of them
    row(case, t; k...) = MPI.Comm_rank(MPI.COMM_WORLD) == 0 &&
        record("Gridap", version, case, t; merge((; n, csv, cells = 6n^3, threads = np, note = NOTE), k)...)
    "Poisson" in cases && cells(row, model, "Poisson", P1s, poissonform, linear)
    "elasticity" in cases && cells(row, model, "elasticity", P1v, elasticityform, displacement)
    "rhs" in cases && rhsvector(row, model)
    "boundary" in cases && boundary(row, model)
    "nonlinear" in cases && nonlinear(row, model)
    "dg" in cases && dg(row, model, n)
    rss = MPI.Allreduce(Sys.maxrss(), +, MPI.COMM_WORLD)
    row("peak RSS", 0.0; cells = 1, bytes = rss, note = "sum over the ranks")
end

with_mpi(main)
