# Linear elasticity in 3D: a cantilever beam [0, 10] × [0, 1] × [0, 1], clamped at x = 0 and loaded by a downward
# traction on its free end, with vector P1 elements.
#
#     julia --project=examples examples/elasticity.jl
#
# The tip deflection is compared with Euler–Bernoulli beam theory, which P1 tetrahedra approach slowly from below (they
# are too stiff in bending: "locking"). Output: examples/output/beam.vtu with the displacement and the cellwise von Mises
# stress (in ParaView: "Warp By Vector" with u).
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

# material: Lamé parameters from Young's modulus and Poisson's ratio, Hooke's law and the von Mises stress
const E, ν = 1000.0, 0.3
const μ, λ = E / 2(1 + ν), E * ν / ((1 + ν) * (1 - 2ν))
σ(ε) = 2μ * ε + λ * tr(ε) * I
vonmises(s) = sqrt(3 / 2 * sum(abs2, s - tr(s) / 3 * I))

const L, t = 10.0, SA[0.0, 0.0, -1.0]                           # length, traction on the free end (force per area)

mesh = cubemesh(range(0, L, 81), range(0, 1, 9), range(0, 1, 9))
# three displacement components, all fixed on the face x = 0 (tag "x1-"); `"x1-" => 1` would fix u₁ only
X = Field(mesh, P1, 3; dirichlet = "x1-")
A = assemble((u, v, _) -> σ(ε(u)) ⋅ ε(v), X, X)
b = assemble((v, _) -> t ⋅ v, X; on = Boundary("x1+"))
uh = solve!(FEFunction(X), A, b)

# mean vertical displacement of the (unit area) end face, against Euler–Bernoulli: w = F L³ / (3 E I) with the end force
# F = |t| and I = 1/12
tip = assemble((w, _) -> w[3], uh; on = Boundary("x1+"))
println("tip deflection: ", round(tip; digits = 4), " (beam theory: ", -L^3 / (3E / 12), ")")

# cellwise von Mises stress: the strain is constant on each P1 cell, so its P0 projection (cell integral divided by the
# cell volume) is just its value
Q = Field(mesh, P0)
s = assemble((w, v, _) -> vonmises(σ(ε(w))) * v, uh, Q) ./ assemble((v, _) -> v, Q)
writevtk(joinpath(out, "beam"), mesh; u = uh, vonmises = FEFunction(Q, s))
