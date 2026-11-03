# Elastoplasticity with J2 flow theory (Prandtl–Reuss) and linear isotropic hardening: a plate with a circular hole under
# plane stress, stretched by a prescribed displacement of its top edge, with P1 elements and Newton's method with exact
# Jacobians from `linearize`.
#
#     julia --project=examples examples/plasticity.jl
#
# The perforated plate of Simo & Taylor (1986), with the geometry and material data of de Souza Neto, Perić & Owen,
# Computational Methods for Plasticity (2008), Section 9.5.3, as set up in Schmäke, Wege & Ruess (2026): an aluminum
# plate 20 × 36 mm, 1 mm thick, with a hole of radius 5 mm. One quarter is modeled, with symmetry conditions on the cut
# edges; its top edge is pulled up to ū = 0.6 mm, the range of the rate-independent curve in de Souza Neto et al.,
# Section 11.7.2, Fig. 11.8 (Section 9.5.3 stops at 0.14 mm). The edge reaction (of the whole plate) is compared with the
# plane stress reference curve of Schmäke, Wege & Ruess (2026).
# Needs the `gmsh` executable on the PATH. Output: examples/output/plasticity.vtu with the displacement, the plastic
# strain and the accumulated plastic strain (as the 4 components of `plastic`).
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

Sys.which("gmsh") === nothing && error("this example needs the `gmsh` executable on the PATH")

# material: shear and bulk modulus from Young's modulus and Poisson's ratio; yield stress σ₀ + H ε̄ᵖ (N/mm²)
const E, ν, σ₀, H = 70_000.0, 0.2, 243.0, 200.0
const μ, κ = E / 2(1 + ν), E / 3(1 - 2ν)

# the 3 × 3 strain tensor from the in-plane strain e and the out-of-plane strain e₃₃
strain(e, e₃₃) = SA[e[1, 1] e[1, 2] 0; e[2, 1] e[2, 2] 0; 0 0 e₃₃]

# Radial return: the stress and the new plastic state from the strain ε and the plastic state of the last load step:
# the plastic strain, stored by its components (xx, yy, xy) (it is deviatoric, so its zz component is -xx - yy), and the
# accumulated plastic strain ε̄ᵖ. If the deviator s of the elastic trial stress lies outside the yield surface
# |s| ≤ √(2/3) (σ₀ + H ε̄ᵖ), it returns to it along s, by the plastic strain increment Δ = γ s. ForwardDiff differentiates
# this, so Newton's method gets the consistent tangent. (The yield test squares both sides: norm(s) is NaN for s = 0
# under ForwardDiff.)
function radialreturn(ε, (xx, yy, xy, ε̄ᵖ))
    εe = ε - SA[xx xy 0; xy yy 0; 0 0 -xx-yy]
    s = 2μ * (εe - tr(εe) / 3 * I)
    r = √(2 / 3) * (σ₀ + H * ε̄ᵖ)
    γ = s ⋅ s ≤ r^2 ? zero(eltype(s)) : (1 - r / norm(s)) / (2μ + 2H / 3)
    Δ = γ * s
    κ * tr(εe) * I + s - 2μ * Δ, SA[xx + Δ[1, 1], yy + Δ[2, 2], xy + Δ[1, 2], ε̄ᵖ + √(2 / 3 * (Δ ⋅ Δ))]
end

# quarter plate [0, 10] × [0, 18] without the hole of radius 5 around the origin, finer toward the hole (lengths in mm)
geo, msh = joinpath.(mktempdir(), ("plate.geo", "plate.msh"))
write(geo, """
Point(1) = {0, 0, 0}; Point(2) = {5, 0, 0, 0.25}; Point(3) = {10, 0, 0, 0.5}; Point(4) = {10, 18, 0, 0.5};
Point(5) = {0, 18, 0, 0.5}; Point(6) = {0, 5, 0, 0.25};
Line(1) = {2, 3}; Line(2) = {3, 4}; Line(3) = {4, 5}; Line(4) = {5, 6}; Circle(5) = {6, 1, 2};
Curve Loop(1) = {1, 2, 3, 4, 5}; Plane Surface(1) = {1};
Physical Curve("bottom") = {1}; Physical Curve("right") = {2}; Physical Curve("top") = {3}; Physical Curve("left") = {4};
Physical Curve("hole") = {5}; Physical Surface("plate") = {1};
""")
run(`gmsh $geo -2 -format msh41 -o $msh -v 0`)
mesh = readmesh(msh)
println(mesh)

# Displacement with symmetry conditions (u₁ = 0 on the left edge x = 0, u₂ = 0 on the bottom edge y = 0) and u₂ = ū on
# the top edge. Plane stress: the out-of-plane strain ε₃₃ is an unknown, constant on each cell like the in-plane strain
# of P1; its test function w makes σ₃₃ = 0 on every cell. (Test functions enter as separate terms: in multi-field forms
# the inactive one is `Zero()`, which cannot be put into a matrix.)
U = Field(mesh, P1, 2; dirichlet = ["left" => 1, "bottom" => 2, "top" => 2])
X = (U, Field(mesh, P0))
function residual((u, ε₃₃), state, (v, w), _)
    σ = first(radialreturn(strain(ε(u), ε₃₃), state))
    σ[SA[1, 2], SA[1, 2]] ⋅ ε(v) + σ[3, 3] * w
end

# plastic state, constant on each cell; the cell volumes for its P0 projection below
Q = Field(mesh, P0, 4)
state = FEFunction(Q)
volume = assemble((v, _) -> sum(v), Q)

# reference curve: edge displacement ū (mm) and reaction (kN) of the plane stress computation in Schmäke, Wege & Ruess
# (2026). Their displacements are where the reaction is reported.
ū = [0.02254, 0.03425, 0.03894, 0.04323, 0.04987, 0.05631, 0.06021, 0.07114, 0.08772, 0.1191, 0.1624, 0.2610, 0.3640,
     0.4387, 0.5415, 0.6002]
F = [1.1979, 1.7717, 2.0122, 2.1106, 2.2419, 2.3732, 2.4443, 2.4720, 2.4944, 2.5227, 2.5569, 2.6202, 2.6782,
     2.7189, 2.7714, 2.7952]

# The displacement φ = (0, y / 18) is 1 on the top edge and 0 on the bottom edge. A load step adds Δū φ: this sets the
# new Dirichlet values and spreads the stretch over the plate, a predictor from which Newton's method converges (moving
# the top edge alone would strain its cells far into the plastic range). The reaction of the top edge is the virtual
# work of the stress on φ: the residual with φ as test function.
φ = interpolate!(FEFunction(X), x -> (SA[0.0, x[2] / 18], 0.0))

uh, du = FEFunction(X), FEFunction(X)
println("     ū   reaction   reference")
for (ūₖ, Δū, Fₖ) in zip(ū, diff([0; ū]), F)
    # load steps of at most 0.005 mm: once the ligament yields, Newton's method does not converge from larger ones
    n = ceil(Int, Δū / 0.005)
    for _ in 1:n
        uh.u .+= Δū / n .* φ.u
        # Newton's method on the free dofs, until their residual is small against the whole residual (dominated by the
        # reactions at the fixed dofs)
        for iteration in 1:20
            J, r = linearize(residual, uh, state, X)
            norm(r[freedofs(X)]) ≤ 1e-9 * norm(r) && break
            iteration == 20 && error("Newton's method did not converge at ū = $ūₖ")
            uh.u .-= solve!(du, J, r).u
        end
        # store the plastic state of the converged step: its P0 projection (cell integral / cell volume) is its value
        state.u .= assemble(((u, ε₃₃), old, v, _) -> last(radialreturn(strain(ε(u), ε₃₃), old)) ⋅ v, uh, state, Q) ./ volume
    end
    # the reaction of the whole plate (twice that of the quarter) in kN; with the updated state, the radial return gives
    # the same stress
    reaction = 2 / 1000 * assemble(residual, uh, state, φ)
    println(rpad(ūₖ, 8), lpad(round(reaction; digits = 4), 9), lpad(Fₖ, 12))
end

writevtk(joinpath(out, "plasticity"), mesh; u = uh[1], plastic = state)
