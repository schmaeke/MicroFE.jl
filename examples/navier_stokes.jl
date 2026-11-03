# Steady incompressible Navier–Stokes: the lid-driven cavity at Re = 100, equal-order P1–P1 elements with SUPG/PSPG
# stabilization, solved by Newton's method with exact Jacobians from `linearize`.
#
#     julia --project=examples examples/navier_stokes.jl
#
# The velocity on the vertical center line is compared with the reference values of Ghia, Ghia & Shin (1982). Output:
# examples/output/cavity.vtu with the velocity and the pressure (in ParaView: "Glyph" or "Stream Tracer" with u).
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

const ν = 1 / 100                                               # viscosity: Re = 100 for unit lid velocity and cavity

mesh = cubemesh(32, 32)
# velocity (2 components) and pressure. The velocity is prescribed on the whole boundary, the lid "x2+" moves. The
# pressure is then only determined up to a constant; a Lagrange multiplier λ from the global constants R makes its mean
# zero. (Fixing it at a point instead also works: `Field(mesh, P1; dirichlet = x -> x == SA[0, 0])`, without λ.)
X = (Field(mesh, P1, 2; dirichlet = Boundary()), Field(mesh, P1), Field(mesh, R))

# stabilization parameter from the local velocity u and the cell size h (smooth in u, so Newton differentiates it too)
τ(u, h) = 1 / sqrt(4 * (u ⋅ u) / h^2 + (4ν / h^2)^2)

# Residual of the stabilized weak form, tested with (v, q, μ). Newton needs nothing else: `linearize` differentiates it.
#   Galerkin:   ν ∇u : ∇v + (∇u u) ⋅ v - p div v - q div u
#   SUPG/PSPG:  the strong momentum residual (∇u u + ∇p, as Δu = 0 for P1) times τ (∇v u - ∇q)
#   zero mean:  λ q + μ p
function residual((u, p, λ), (v, q, μ), (; h))
    momentum = ∇(u) * u + ∇(p)
    ν * ∇(u) ⋅ ∇(v) + (∇(u) * u) ⋅ v - p * div(v) - q * div(u) + τ(u, h) * momentum ⋅ (∇(v) * u - ∇(q)) + λ * q + μ * p
end

# initial guess: zero, with the lid velocity on the top boundary. The two top corners belong to the walls (a
# "watertight" cavity); a moving corner would make the lid effectively one cell wider. uh[1] is the velocity part of uh
# (a view).
uh = FEFunction(X)
interpolate!(uh[1], x -> x[2] == 1 && 0 < x[1] < 1 ? SA[1.0, 0.0] : SA[0.0, 0.0])

# Newton's method on the free dofs: the increments du have zero Dirichlet values (see the docstring of `solve!`)
du = FEFunction(X)
for iteration in 1:20
    J, r = linearize(residual, uh, X)
    println("Newton iteration $iteration: |residual| = ", round(norm(r[freedofs(X)]); sigdigits = 3))
    norm(r[freedofs(X)]) < 1e-10 && break
    uh.u .-= solve!(du, J, r).u
end

# horizontal velocity on the center line x = 1/2
y = [0.0547, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172, 0.7344, 0.8516, 0.9531]
ghia = [-0.03717, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717]
u₁ = first.(evaluate(uh[1], [SA[0.5, yᵢ] for yᵢ in y]))
println("\n     y        u₁   Ghia et al.")
foreach((yᵢ, a, b) -> println(rpad(yᵢ, 8), lpad(round(a; digits = 4), 8), lpad(b, 12)), y, u₁, ghia)

writevtk(joinpath(out, "cavity"), mesh; u = uh[1], p = uh[2])
