# Heat equation ∂u/∂t - Δu = f on the unit square: backward Euler in time, P1 in space.
#
#     julia --project=examples examples/heat.jl
#
# The manufactured solution u = e^{-t} sin(πx) sin(πy) checks the result at the final time. The previous time step enters
# the right-hand side as an FEFunction coefficient. Output: examples/output/heat_000.vtu, heat_001.vtu, … (one per time
# step; ParaView opens them as a time series).
using MicroFE, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

# exact solution and the source f = ∂u/∂t - Δu
exact(x, t) = exp(-t) * sin(π * x[1]) * sin(π * x[2])
f(x, t) = (2π^2 - 1) * exact(x, t)

mesh = cubemesh(32, 32)
X = Field(mesh, P1; dirichlet = Boundary())

# time step τ ≈ 2h², so that the errors in time and space are balanced
const T, steps = 0.1, 50
const τ = T / steps

# the system matrix M/τ + K does not change: factorize its free block once and hand solve! a solver that reuses it
A = assemble((u, v, _) -> u * v / τ + ∇(u) ⋅ ∇(v), X, X)
F = lu(A[freedofs(X), freedofs(X)])

uh = interpolate!(FEFunction(X), x -> exact(x, 0.0))
writevtk(joinpath(out, "heat_000"), mesh; u = uh)
for k in 1:steps
    # uh still holds the previous step here; f is not linear, so the quadrature degree is raised
    b = assemble((w, v, (; x)) -> (w / τ + f(x, k * τ)) * v, uh, X; degree = 3)
    solve!(uh, A, b; solver = (_, r) -> F \ r)                 # the (zero) Dirichlet values are kept from uh
    writevtk(joinpath(out, "heat_" * lpad(k, 3, '0')), mesh; u = uh)
end

l2 = sqrt(assemble((w, (; x)) -> (w - exact(x, T))^2, uh; degree = 4))
println("L2 error at t = $T: ", round(l2; sigdigits = 3))
