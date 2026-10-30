# Linear elasticity in 3D: a cantilever beam [0, 10] × [0, 1] × [0, 1], clamped at x = 0 and loaded by a downward
# traction on its free end, with vector P1 elements. The tip deflection is compared with Euler–Bernoulli beam
# theory, which P1 tetrahedra approach slowly from below (they are too stiff in bending: "locking").
#
#     julia --project=examples examples/elasticity.jl
#
# VTK output (open in ParaView) goes to examples/output/.
#
# The displacement and the von Mises stress are written for every mesh (in ParaView: "Warp By Vector" with u).
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

const out = mkpath(joinpath(@__DIR__, "output"))

const E, ν = 1000.0, 0.3
const μ, λ = E / 2(1 + ν), E * ν / ((1 + ν) * (1 - 2ν))
const L, t = 10.0, SA[0.0, 0.0, -1.0]                           # length, end traction (force per area)

σ(ε) = 2μ * ε + λ * tr(ε) * I                                   # Hooke's law
vonmises(s) = sqrt(3 / 2 * sum(abs2, s - tr(s) / 3 * I))

# cellwise von Mises stress: the strain is constant on each P1 cell, so the P0 L2 projection (integral over the
# cell divided by its volume) is just its value
function stress(uh)
    Q = Field(uh.fields.mesh, P0)
    FEFunction(Q, assemble((w, v, _) -> vonmises(σ(ε(w))) * v, uh, Q) ./ assemble((v, _) -> v, Q))
end

function cantilever(n)
    mesh = cubemesh(range(0, L, length = 10n + 1), range(0, 1, length = n + 1), range(0, 1, length = n + 1))
    # three displacement components, all fixed on the face x = 0 (tag "x1-"); `"x1-" => 1` would fix u₁ only
    X = Field(mesh, P1, 3; dirichlet = "x1-")
    A = assemble((u, v, _) -> σ(ε(u)) ⋅ ε(v), X, X)
    b = assemble((v, _) -> t ⋅ v, X; on = Boundary("x1+"))    # traction on the free end
    uh = solve!(FEFunction(X), A, b)
    # mean vertical displacement of the end face: a boundary integral of the third component
    tip = assemble((u, _) -> u[3], uh; on = Boundary("x1+"))
    mesh, uh, tip
end

# Euler–Bernoulli: w = F L³ / (3 E I) with the end force F = |t| (unit cross-section) and I = 1/12
println("beam theory: tip deflection ", round(-1 * L^3 / (3E / 12); digits = 4))
for n in (1, 2, 4, 8)
    mesh, uh, tip = cantilever(n)
    println("$(length(mesh.cells)) cells: tip deflection ", round(tip; digits = 4))
    writevtk(joinpath(out, "beam_n$n"), mesh; u = uh, vonmises = stress(uh))
end
println("wrote ", joinpath(out, "beam_n*.vtu"))
