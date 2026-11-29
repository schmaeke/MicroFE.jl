# MicroFE benchmarks, one thread count per process; normally started by bench/run.jl (see bench/README.md).
#
#   julia --project=bench -t N bench/microfe.jl [n] [case ...]   # cases: setup Poisson elasticity rhs boundary dg
#                                                                 # nonlinear solve extra (default: all but extra)
#   julia --project=bench bench/microfe.jl ttfx <case>           # first call in a fresh process: poisson elasticity
#                                                                 # stokesR navierstokes
#
# n^3 boxes of 6 tetrahedra (default n = 45: 546 750 cells). Times are minima over 3 runs after a warm-up; matrices go
# into a Pattern from `sparsity` built once (rows marked "search" into its plain SparseMatrixCSC, which searches each
# entry in its column). Rows go to stdout and to the CSV file $BENCH_CSV.
const tload = @elapsed using MicroFE
using LinearAlgebra, SparseArrays, AlgebraicMultigrid, Krylov
using MicroFE.StaticArrays: SVector, SMatrix   # MicroFE's dependency, not in the bench environment
include(joinpath(@__DIR__, "common.jl"))
using .Bench
import .Bench: a, B, μ, λ, T0, σ, source, rhs

const version = string(pkgversion(MicroFE))
lap(u, v, _) = ∇(u) ⋅ ∇(v)
el(u, v, _) = 2μ * ε(u) ⋅ ε(v) + λ * div(u) * div(v)
nl(T, S, _) = (1 + T^2) * ∇(T) ⋅ ∇(S) + exp(T) * S
stokes((u, p), (v, q), (; h)) = ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u) - 0.1 * h^2 * ∇(p) ⋅ ∇(q)
stokesR((u, p, l), (v, q, k), r) = stokes((u, p), (v, q), r) + l * q + k * p
# Navier–Stokes in two integrands (two linearize! calls): in one, inference gives up and assembly allocates; viscous and
# pressure-coupling terms in one integrand fail too, so the split is viscous + stabilization, convection + coupling
nsa((u, p), (v, q), (; h)) = 0.01 * ∇(u) ⋅ ∇(v) - 0.1 * h^2 * ∇(p) ⋅ ∇(q)
nsb((u, p), (v, q), _) = (∇(u) * u) ⋅ v - p * div(v) - q * div(u)
ns!(J, r, uh, X) = (linearize!(J, r, nsa, uh, X); linearize!(J, r, nsb, uh, X))

function ttfx(case, csv)
    t = @elapsed begin
        m = cubemesh(4, 4, 4)
        u, p, l = Field(m, P1, 3), Field(m, P1), Field(m, R)
        if case == "poisson"
            assemble!(sparsity(p, p), lap, p, p)
        elseif case == "elasticity"
            assemble!(sparsity(u, u), el, u, u)
        elseif case == "stokesR"
            X = (u, p, l)
            assemble!(sparsity(X, X), stokesR, X, X)
        else
            X = (u, p)
            ns!(sparsity(X, X), zeros(MicroFE.ndofs(X)), FEFunction(X, 0.1 * sin.(1:MicroFE.ndofs(X))), X)
        end
    end
    record("MicroFE", version, "ttfx load", tload; n = 4, cells = 1, csv)
    record("MicroFE", version, "ttfx first $case", t; n = 4, cells = 1, csv)
end

lin(X, f) = interpolate!(FEFunction(X), f).u
energy(A, x) = x ⋅ (A * x)
fresh!(A) = fill!(nonzeros(A), 0)

function setup(row, n)
    m = cubemesh(n, n, n)
    row("setup mesh", best(() -> cubemesh(n, n, n), 2); cells = length(m.cells), dofs = length(m.x))
    for (name, C) in (("P1", 1), ("P1^3", 3))
        X = Field(m, P1, C)
        row("setup dofs $name", best(() -> Field(m, P1, C)); cells = length(m.cells), dofs = X.n)
        t = best(() -> sparsity(X, X; on = (Cells(),)), 2)
        row("setup pattern $name", t; cells = length(m.cells), dofs = X.n, note = "nnz $(nnz(sparsity(X, X; on = (Cells(),))))")
        GC.gc()
    end
end

function cells(row, m, name, X, f, x)
    A = sparsity(X, X; on = (Cells(),))
    for q in (1, 2)
        row("$name q$q", best(() -> (fresh!(A); assemble!(A, f, X, X; degree = q))); cells = length(m.cells),
            dofs = X.n, check = energy(A, x))
        row("$name q$q search", best(() -> (fresh!(A); assemble!(A.matrix, f, X, X; degree = q))); cells = length(m.cells),
            dofs = X.n, check = energy(A, x))
    end
end

function vector(row, m, u)
    b = zeros(u.n)
    row("rhs q2", best(() -> (fill!(b, 0); assemble!(b, (v, (; x)) -> source(x) * v, u; degree = 2))); cells = length(m.cells),
        dofs = u.n, check = b ⋅ lin(u, x -> a ⋅ x))
end

function boundary(row, m, u)
    A = sparsity(u, u; on = (Boundary(),))
    row("boundary mass q2", best(() -> (fresh!(A); assemble!(A, (u, v, _) -> u * v, u, u; on = Boundary(), degree = 2)));
        cells = length(m.cells), dofs = u.n, check = energy(A, lin(u, x -> 1 + x[1])))
end

function dg(row, m, n)
    D = Field(m, P1; dg = true)
    s = σ * n
    sipg(u, v, p) = -(avg(∇(u)) ⋅ p.n) * jump(v) - (avg(∇(v)) ⋅ p.n) * jump(u) + s * jump(u) * jump(v)
    A = sparsity(D, D; on = (Interior(),))
    # the check vector: a ⋅ x plus the cellwise constant floor(n x₁) at the cell centroid (see bench/README.md)
    z = lin(D, x -> a ⋅ x)
    for (c, vs) in enumerate(m.cells)
        z[D.dofs[c]] .+= floor(n * sum(m.x[vs])[1] / 4)
    end
    row("DG interior facets q2", best(() -> (fresh!(A); assemble!(A, sipg, D, D; on = Interior(), degree = 2)));
        cells = length(m.cells), dofs = D.n, check = energy(A, z), note = "nnz $(nnz(A))")
end

function nonlinear(row, m, u)
    Th = FEFunction(u, lin(u, x -> T0 ⋅ x))
    J, r, l = sparsity(u, u; on = (Cells(),)), zeros(u.n), ones(u.n)
    k = (; cells = length(m.cells), dofs = u.n)
    row("nonlinear q2", best(() -> (fresh!(J); fill!(r, 0); linearize!(J, r, nl, Th, u; degree = 2))); k...,
        check = sum(r) + sum(J * l), note = "Jacobian by AD")
    row("nonlinear q2 search", best(() -> (fresh!(J); fill!(r, 0); linearize!(J.matrix, r, nl, Th, u; degree = 2))); k...,
        check = sum(r) + sum(J * l), note = "Jacobian by AD")
    row("residual q2", best(() -> (fill!(r, 0); assemble!(r, nl, Th, u; degree = 2))); k..., check = sum(r))
end

# end-to-end Poisson solve with homogeneous Dirichlet conditions: the same AMG + CG for every Julia library
function e2e(n, times)
    Bench.pipeline!(times,
        "solve setup" => _ -> (m = cubemesh(n, n, n); X = Field(m, P1; dirichlet = Boundary()); (X, sparsity(X, X; on = (Cells(),)))),
        "solve assemble" => ((X, A),) -> (X, assemble!(A, lap, X, X; degree = 2), assemble((v, (; x)) -> rhs(x) * v, X; degree = 2)),
        "solve bc" => ((X, A, b),) -> (X, b, freedofs(X), A[freedofs(X), freedofs(X)]),
        "solve amg setup" => ((X, b, f, K),) -> (X, b, f, K, aspreconditioner(smoothed_aggregation(K))),
        "solve cg" => ((X, b, f, K, P),) -> (X, b, f, cg(K, b[f]; M = P, ldiv = true, rtol = 1e-8)))
end

function solve(row, n)
    e2e(4, Dict{String,Float64}())
    times = Dict{String,Float64}()
    X, b, f, (x, stats) = e2e(n, times)
    GC.gc()
    e2e(n, times)
    k = (; cells = 6n^3, dofs = X.n)
    for s in ("solve setup", "solve assemble", "solve bc", "solve amg setup", "solve cg")
        row(s, times[s]; k..., note = s == "solve cg" ? "$(stats.niter) iterations" : "")
    end
    row("solve total", sum(values(times)); k..., check = b[f] ⋅ x, note = "AMG (smoothed aggregation) + CG, rtol 1e-8")
end

# MicroFE only: adaptivity, point evaluation, other dimensions and mixed problems
function extra(row, m, u)
    nc = length(m.cells)
    mr, r = refine(m, 1:nc)
    row("refine all", best(() -> refine(m, 1:nc), 2); cells = nc, note = "$(length(mr.cells)) cells")
    uh = interpolate!(FEFunction(u), x -> a ⋅ x)
    row("transfer P1 refined", best(() -> transfer(uh, r)); cells = nc)
    row("coarsen all", best(() -> coarsen(mr, 1:length(mr.cells)), 2); cells = length(mr.cells))
    pts = [SVector(mod(0.7548776662 * i, 1), mod(0.5698402910 * i, 1), mod(0.3466 * i + 0.1, 1)) for i in 1:10^6]
    row("evaluate 10^6 points", best(() -> evaluate(uh, pts)); cells = nc)
    row("interpolate! P1", best(() -> interpolate!(uh, x -> a ⋅ x)); cells = nc)
    mr = r = nothing
    GC.gc()
    for (name, md) in (("Poisson 2D q2", cubemesh(1000, 1000)), ("Poisson 4D q2", cubemesh(12, 12, 12, 12)))
        X = Field(md, P1)
        A = sparsity(X, X; on = (Cells(),))
        row(name, best(() -> (fresh!(A); assemble!(A, lap, X, X; degree = 2))); cells = length(md.cells), dofs = X.n)
        GC.gc()
    end
    ms = cubemesh(30, 30, 30)
    X, XR = (Field(ms, P1, 3), Field(ms, P1)), (Field(ms, P1, 3), Field(ms, P1), Field(ms, R))
    for (name, Y, f) in (("Stokes q2", X, stokes), ("Stokes + R q2", XR, stokesR))
        A = sparsity(Y, Y; on = (Cells(),))
        row(name, best(() -> (fresh!(A); assemble!(A, f, Y, Y))); cells = length(ms.cells), dofs = MicroFE.ndofs(Y))
        GC.gc()
    end
    A, res, uh = sparsity(X, X; on = (Cells(),)), zeros(MicroFE.ndofs(X)), FEFunction(X, 0.1 * sin.(1:MicroFE.ndofs(X)))
    row("Navier-Stokes linearize! q2", best(() -> (fresh!(A); fill!(res, 0); ns!(A, res, uh, X)));
        cells = length(ms.cells), dofs = MicroFE.ndofs(X))
end

function main()
    get(ARGS, 1, "") == "ttfx" && return ttfx(ARGS[2], get(ENV, "BENCH_CSV", ""))
    (; n, cases, csv) = Bench.args()
    row(case, t; k...) = record("MicroFE", version, case, t; n, csv, k...)
    "setup" in cases && setup(row, n)
    m = cubemesh(n, n, n)
    u, w = Field(m, P1), Field(m, P1, 3)
    "Poisson" in cases && cells(row, m, "Poisson", u, lap, lin(u, x -> a ⋅ x))
    "elasticity" in cases && cells(row, m, "elasticity", w, el, lin(w, x -> SMatrix{3,3}(Iterators.flatten(B)...)' * x))
    for (c, f) in (("rhs", vector), ("boundary", boundary), ("nonlinear", nonlinear), ("extra", extra))
        c in cases && (GC.gc(); f(row, m, u))
    end
    "dg" in cases && (GC.gc(); dg(row, m, n))
    "solve" in cases && (m = u = w = nothing; GC.gc(); solve(row, n))
    record("MicroFE", version, "peak RSS", 0.0; n, cells = 1, bytes = Sys.maxrss(), csv)
end

main()
