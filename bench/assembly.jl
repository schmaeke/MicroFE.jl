# Assembly benchmarks: MicroFE vs Ferrite, 3D P1 Poisson and linear elasticity on Kuhn meshes, plus linearize!.
#
#   julia --project=bench bench/assembly.jl [n]          # all thread counts (1, 2, 4, 6), one process each
#   julia --project=bench -t N bench/assembly.jl run [n] # one thread count
#
# n^3 boxes split into 6 tetrahedra each (default n = 45: 546 750 cells) for both libraries. Times are minima over a few
# repetitions; the pattern is built once and excluded. Quadrature: q1 = 1 point (exact for the constant integrands),
# q2 = 4 points (MicroFE's default degree 2 = sum of the argument degrees; Ferrite QuadratureRule order 2).
# MicroFE rows assemble into the Pattern from `sparsity` (precomputed scatter positions); rows marked "search" assemble
# into its plain SparseMatrixCSC (`A.matrix`, same storage), which searches each entry in its column.
using LinearAlgebra, Printf

if get(ARGS, 1, "") != "run"
    n = get(ARGS, 1, "45")
    for t in (1, 2, 4, 6)
        run(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $t $(@__FILE__) run $n`)
    end
    exit()
end

using MicroFE
include(joinpath(@__DIR__, "ferrite.jl"))
using .FerriteRef

const n = parse(Int, get(ARGS, 2, "45"))
const nt = Threads.nthreads()
best(f, k = 3) = (f(); minimum(@elapsed(f()) for _ in 1:k))
row(name, t, nc) = @printf("%-40s %2d threads  %9.1f ms  %8.1f ns/cell\n", name, nt, 1e3t, 1e9t / nc)

r = range(0, 1, length = n + 1)
tm = @elapsed m = cubemesh(r, r, r)
nc = length(m.cells)
nt == 1 && @printf("cubemesh: %d cells, %d vertices (%.1f s)\n", nc, length(m.x), tm)
const μ, λ = 1.0, 2.0
lap(u, v, _) = ∇(u) ⋅ ∇(v)
el(u, v, _) = 2μ * ε(u) ⋅ ε(v) + λ * div(u) * div(v)
nl(T, S, _) = (1 + T^2) * ∇(T) ⋅ ∇(S) + exp(T) * S

u, w = Field(m, P1), Field(m, P1, 3)
for (name, X, f) in (("Poisson", u, lap), ("elasticity", w, el))
    sparsity(X, X; on = (Cells(),))
    tp = @elapsed MicroFE.pat(X, X, (Cells(),))           # the plain matrix alone, to time the map
    ts = @elapsed A = sparsity(X, X; on = (Cells(),))
    nt == 1 && @printf("MicroFE sparsity %-17s %d dofs, nnz %d: %.2f s, of which map %.2f s, %.1f MiB (matrix %.1f MiB)\n", name, X.n,
                       length(A.matrix.nzval), ts, ts - tp, sum(sizeof, A.maps[1][1:2]) / 2^20, (sizeof(A.matrix.nzval) + sizeof(A.matrix.rowval)) / 2^20)
    for q in (1, 2)
        row("MicroFE $name q$q", best(() -> assemble!(A, f, X, X; degree = q)), nc)
        row("MicroFE $name q$q search", best(() -> assemble!(A.matrix, f, X, X; degree = q)), nc)
    end
    A = nothing
    GC.gc()
end
uh = FEFunction(u, 0.1 * sin.(1:u.n))
J, res = sparsity(u, u; on = (Cells(),)), zeros(u.n)
row("MicroFE linearize! nonlinear q2", best(() -> linearize!(J, res, nl, uh, u)), nc)
row("MicroFE linearize! nonlinear q2 search", best(() -> linearize!(J.matrix, res, nl, uh, u)), nc)
J = res = nothing
GC.gc()

for (name, vec, k!) in (("Poisson", false, FerriteRef.poisson_cell!), ("elasticity", true, FerriteRef.elasticity_cell!))
    for q in (1, 2)
        P = FerriteRef.problem(n, vec; order = q)
        s = [FerriteRef.scratch(P) for _ in 1:nt]
        row("Ferrite $name q$q", best(() -> FerriteRef.assemble_global!(P, k!, s)), length(P.dh.grid.cells))
        P = s = nothing
        GC.gc()
    end
end
