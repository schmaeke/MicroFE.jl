# Steady incompressible Navier–Stokes: the lid-driven cavity at Re = 100, equal-order P1–P1 elements with
# SUPG/PSPG stabilisation, solved by Newton's method with exact Jacobians from `linearize`.
#
#     julia --project=examples examples/navier_stokes.jl
#
# VTK output (open in ParaView) goes to examples/output/.
#
# The velocity on the vertical centre line is compared with the reference values of Ghia, Ghia & Shin (1982).
# The velocity and pressure are written to cavity.vtu (in ParaView: "Glyph" or "Stream Tracer" with u).
using MicroFE, StaticArrays, LinearAlgebra, SparseArrays, WriteVTK

const out = mkpath(joinpath(@__DIR__, "output"))

const Re = 100
const ν = 1 / Re
const n = 32

mesh = cubemesh(n, n)

# velocity (2 components) and pressure. The velocity is prescribed on the whole boundary, the lid "x2+" moves. The
# pressure is then only determined up to a constant; a Lagrange multiplier λ from the global constants R makes its mean
# zero. (Fixing it at a point instead also works: `Field(mesh, P1; dirichlet = x -> x == SA[0, 0])`, without λ.)
U = Field(mesh, P1, 2; dirichlet = Boundary())
P = Field(mesh, P1)
Λ = Field(mesh, R)
X = (U, P, Λ)

# Stabilisation parameter from the local velocity u, the cell size h and the viscosity (smooth in u, so Newton
# differentiates it as well)
τ(u, h) = 1 / sqrt(4 * (u ⋅ u) / h^2 + (4ν / h^2)^2)

# Residual of the stabilised weak form, tested with (v, q, μ). Newton needs nothing else: `linearize` differentiates it.
#   Galerkin:   ν ∇u : ∇v + (∇u u) ⋅ v - p div v - q div u
#   SUPG/PSPG:  the strong momentum residual (∇u u + ∇p, as Δu = 0 for P1) times τ (∇v u - ∇q)
#   zero mean:  λ q + μ p
function navier_stokes((u, p, λ), (v, q, μ), (; h))
    momentum = ∇(u) * u + ∇(p)
    ν * ∇(u) ⋅ ∇(v) + (∇(u) * u) ⋅ v - p * div(v) - q * div(u) + τ(u, h) * momentum ⋅ (∇(v) * u - ∇(q)) + λ * q + μ * p
end

# initial guess: zero, with the lid velocity on the top boundary. The two top corners belong to the walls (a
# "watertight" cavity); a moving corner would make the lid effectively one cell wider.
lid(x) = x[2] == 1 && 0 < x[1] < 1
uh = FEFunction(X)
interpolate!(uh[1], x -> lid(x) ? SA[1.0, 0.0] : SA[0.0, 0.0])  # uh[1]: the velocity part of uh (a view)

# Newton's method on the free dofs: increments with zero Dirichlet values (see the docstring of `solve!`)
du = FEFunction(X)
for iteration in 1:20
    J, r = linearize(navier_stokes, uh, X)
    res = norm(r[freedofs(X)])
    println("Newton iteration $iteration: |residual| = ", round(res; sigdigits = 3))
    res < 1e-10 && break
    uh.u .-= solve!(du, J, r).u
end

# Velocity on the centre line x = 1/2. CG P1 dofs are numbered by vertex, components fastest, so the velocity
# coefficients reshape to a 2 × (number of vertices) matrix whose columns belong to the vertices `mesh.x`.
velocity = reshape(uh.u[dofrange(X, 1)], 2, :)
line = sort([(x[2], velocity[1, i]) for (i, x) in enumerate(mesh.x) if x[1] == 0.5])
ghia = [(0.0547, -0.03717), (0.1016, -0.06434), (0.1719, -0.10150), (0.2813, -0.15662), (0.4531, -0.21090), (0.5, -0.20581),
        (0.6172, -0.13641), (0.7344, 0.00332), (0.8516, 0.23151), (0.9531, 0.68717)]
println("\n     y   u₁ (P1, linear interpolation)   Ghia et al.")
for (y, ref) in ghia
    k = findfirst(p -> p[1] ≥ y, line)                          # interpolate between the vertices on the line
    (y0, u0), (y1, u1) = line[k-1], line[k]
    println(rpad(y, 8), lpad(round(u0 + (y - y0) / (y1 - y0) * (u1 - u0); digits = 4), 14), lpad(ref, 24))
end

writevtk(joinpath(out, "cavity"), mesh; u = uh[1], p = uh[2])
println("\nwrote ", joinpath(out, "cavity.vtu"))
