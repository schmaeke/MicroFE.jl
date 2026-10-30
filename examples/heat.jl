# Heat equation ∂u/∂t - Δu = f on the unit square, backward Euler in time, P1 in space.
#
#     julia --project examples/heat.jl
#
# The previous time step enters the right-hand side as an FEFunction coefficient. The manufactured solution
# u = e^{-t} sin(πx) sin(πy) checks the convergence: with τ ∼ h² the error at the final time should drop by a factor
# of about 4 per mesh halving (O(τ + h²)).
using MicroFE, StaticArrays, LinearAlgebra, SparseArrays

u(x, t) = exp(-t) * sin(π * x[1]) * sin(π * x[2])
f(x, t) = (2π^2 - 1) * u(x, t)                                  # ∂u/∂t - Δu

function heat(n; T = 0.1)
    mesh = cubemesh(range(0, 1, length = n + 1), range(0, 1, length = n + 1))
    X = Field(mesh, P1; dirichlet = ["x1-", "x1+", "x2-", "x2+"])
    steps = ceil(Int, T * n^2 / 2)                              # τ ≈ 2h²
    τ = T / steps

    # the system matrix M/τ + K does not change: factorise its free block once and hand solve! a solver that reuses it
    A = assemble((u, v, _) -> u * v / τ + ∇(u) ⋅ ∇(v), X, X)
    free = freedofs(X)
    F = lu(A[free, free])
    solver(_, r) = F \ r

    uh = interpolate!(FEFunction(X), x -> u(x, 0.0))           # initial condition
    old = FEFunction(X, copy(uh.u))                             # the previous step, a coefficient in the right-hand side
    for k in 1:steps
        t = k * τ
        # old values and the source term at the new time (the default degree would ignore that f is not linear)
        b = assemble((uold, v, (; x)) -> (uold / τ + f(x, t)) * v, old, X; degree = 3)
        solve!(uh, A, b; solver)                                # homogeneous Dirichlet values are kept from uh
        old.u .= uh.u
    end
    return sqrt(assemble((uh, (; x)) -> (uh - u(x, T))^2, uh; degree = 4)), steps
end

println("    n   steps   L2 error at T   ratio")
let prev = nothing
    for n in (8, 16, 32)
        e, steps = heat(n)
        println(lpad(n, 5), lpad(steps, 8), lpad(round(e; sigdigits = 3), 16), prev === nothing ? "" : lpad(round(prev / e; digits = 2), 8))
        prev = e
    end
end
