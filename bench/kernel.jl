# Kernel benchmarks: runtime per cell and thread scaling of the assembly kernels, and their compile time.
#
#   julia --project=bench bench/kernel.jl [n] [threads...]        # one process per thread count (default 1 2 4 8 16)
#   julia --project=bench -t N bench/kernel.jl run [n]            # one thread count
#   julia --project=bench bench/kernel.jl compile                 # first-call times, each case in a fresh process
#
# n^3 boxes split into 6 tetrahedra (default n = 45: 546 750 cells). Times are minima over a few repetitions into a
# Pattern built once. Cases: Poisson and elasticity at quadrature degree 1 and 2, a nonlinear scalar linearize! (q2), and
# P1–P1 Stokes (PSPG) with and without a mean-pressure multiplier in R (3D, q2), plus the Ferrite reference.
using LinearAlgebra, Printf

const mode = get(ARGS, 1, "")
if mode == "compile"
    for case in ("elasticity", "stokesR", "navierstokes")
        run(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(@__FILE__) compile1 $case`)
    end
    exit()
elseif mode != "run" && mode != "compile1"
    n = get(ARGS, 1, "45")
    for t in (length(ARGS) > 1 ? ARGS[2:end] : ["1", "2", "4", "8", "16"])
        run(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $t $(@__FILE__) run $n`)
    end
    exit()
end

using MicroFE
haskey(ENV, "MICROFE_BLOCK") && (MicroFE.BLOCK[] = parse(Int, ENV["MICROFE_BLOCK"]))   # block size experiments
const μ, λ = 1.0, 2.0
lap(u, v, _) = ∇(u) ⋅ ∇(v)
el(u, v, _) = 2μ * ε(u) ⋅ ε(v) + λ * div(u) * div(v)
nl(T, S, _) = (1 + T^2) * ∇(T) ⋅ ∇(S) + exp(T) * S
stokes((u, p), (v, q), (; h)) = ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u) - 0.1 * h^2 * ∇(p) ⋅ ∇(q)
stokesR((u, p, l), (v, q, k), r) = stokes((u, p), (v, q), r) + l * q + k * p
ns((u, p), (v, q), (; h)) = 0.01 * ∇(u) ⋅ ∇(v) + (∇(u) * u) ⋅ v - p * div(v) - q * div(u) - 0.1 * h^2 * ∇(p) ⋅ ∇(q)

if mode == "compile1"
    case = ARGS[2]
    m = cubemesh(3, 3, 3)
    u, p, l = Field(m, P1, 3), Field(m, P1), Field(m, R)
    t = if case == "elasticity"
        A = sparsity(u, u)
        @elapsed assemble!(A, el, u, u)
    elseif case == "stokesR"
        X = (u, p, l)
        A = sparsity(X, X)
        @elapsed assemble!(A, stokesR, X, X)
    else
        X = (u, p)
        A, r, uh = sparsity(X, X), zeros(MicroFE.ndofs(X)), FEFunction(X, 0.1 * sin.(1:MicroFE.ndofs(X)))
        @elapsed linearize!(A, r, ns, uh, X)
    end
    @printf("compile %-14s first call %6.2f s\n", case, t)
    exit()
end

include(joinpath(@__DIR__, "ferrite.jl"))
using .FerriteRef

const n = parse(Int, get(ARGS, 2, "45"))
const nt = Threads.nthreads()
best(f, k = 3) = (f(); minimum(@elapsed(f()) for _ in 1:k))
row(name, t, nc) = @printf("%-34s %2d threads  %9.1f ms  %8.1f ns/cell\n", name, nt, 1e3t, 1e9t / nc)

m = cubemesh(n, n, n)
nc = length(m.cells)
nt == 1 && @printf("cubemesh: %d cells, %d vertices\n", nc, length(m.x))

u, w = Field(m, P1), Field(m, P1, 3)
for (name, X, f) in (("Poisson", u, lap), ("elasticity", w, el))
    A = sparsity(X, X; on = (Cells(),))
    for q in (1, 2)
        row("MicroFE $name q$q", best(() -> assemble!(A, f, X, X; degree = q)), nc)
    end
    A = nothing
    GC.gc()
end
uh = FEFunction(u, 0.1 * sin.(1:u.n))
J, res = sparsity(u, u; on = (Cells(),)), zeros(u.n)
row("MicroFE linearize! nonlinear q2", best(() -> linearize!(J, res, nl, uh, u)), nc)
J = res = nothing
GC.gc()
XP = (u, Field(m, R))
A = sparsity(XP, XP; on = (Cells(),))
row("MicroFE Poisson + R q1", best(() -> assemble!(A, ((u, l), (v, k), _) -> ∇(u) ⋅ ∇(v) + l * v + k * u, XP, XP; degree = 1)), nc)
A = nothing
GC.gc()
# Stokes on a smaller mesh (the R pattern has dense rows)
ms = cubemesh(30, 30, 30)
X, XR = (Field(ms, P1, 3), Field(ms, P1)), (Field(ms, P1, 3), Field(ms, P1), Field(ms, R))
for (name, Y, f) in (("Stokes", X, stokes), ("Stokes + R", XR, stokesR))
    A = sparsity(Y, Y; on = (Cells(),))
    row("MicroFE $name q2", best(() -> assemble!(A, f, Y, Y)), length(ms.cells))
    A = nothing
    GC.gc()
end

for (name, vec, k!) in (("Poisson", false, FerriteRef.poisson_cell!), ("elasticity", true, FerriteRef.elasticity_cell!))
    for q in (1, 2)
        P = FerriteRef.problem(n, vec; order = q)
        s = [FerriteRef.scratch(P) for _ in 1:nt]
        row("Ferrite $name q$q", best(() -> FerriteRef.assemble_global!(P, k!, s)), length(P.dh.grid.cells))
        P = s = nothing
        GC.gc()
    end
end
