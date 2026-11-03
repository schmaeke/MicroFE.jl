# Unsteady incompressible Navier–Stokes: the DFG benchmark "flow around a cylinder", test case 2D-3, with adaptive
# refinement and coarsening of the mesh while the vortex street develops. Equal-order P1–P1 elements with SUPG/PSPG
# stabilisation, BDF2 in time, and Newton's method with exact Jacobians from `linearize` in every time step.
#
#     julia --project=examples examples/cylinder.jl
#
# Schäfer & Turek (1996), with the reference values of John, Int. J. Numer. Meth. Fluids 44 (2004), eqs. (8)–(10): a
# channel 2.2 × 0.41 with a cylinder of diameter 0.1 at (0.2, 0.2). The parabolic profile on the inflow and outflow
# rises and falls with sin(πt/8) over 0 ≤ t ≤ 8, so the Reynolds number goes up to 100: two vortices grow behind the
# cylinder and, from about t = 4.5, separate into a vortex street. The maximal drag and lift coefficients (with their
# times) and the pressure difference between the front and the back of the cylinder at t = 8 are compared with the
# references: the coefficients agree to about 1%, while the point value Δp(8) comes out about 10% too small on these
# meshes. Every few steps the mesh is refined where the velocity gradient jumps between cells and coarsened where it
# is smooth, and the last two time steps are transferred to the new mesh. Runs about 5 minutes on one thread (with
# `julia -t auto`, assembly runs in parallel). Needs the `gmsh` executable on the PATH.
# Output: examples/output/cylinder_01.vtu, …, cylinder_80.vtu (every 0.1 s) with the velocity, the pressure, the
# vorticity and the refinement level (number of bisections) per cell.
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

Sys.which("gmsh") === nothing && error("this example needs the `gmsh` executable on the PATH")

# viscosity, time step, final time; the inflow (and outflow) profile, 1.5 at its maximum
const ν, Δt, T = 1e-3, 0.01, 8.0
profile(x, t) = SA[6 * x[2] * (0.41 - x[2]) / 0.41^2 * sin(π * t / 8), 0.0]

# Stabilisation parameter from the local velocity u, the cell size h, the time step and the viscosity
τ(u, h) = 1 / sqrt((2 / Δt)^2 + 4 * (u ⋅ u) / h^2 + (4ν / h^2)^2)

# Residual of the stabilised weak form at the new time step, with the velocities u₁ and u₂ of the last two steps
# (BDF2: ∂u/∂t ≈ (3u - 4u₁ + u₂) / 2Δt), tested with (v, q, μ), with the stabilisation of examples/navier_stokes.jl. It is
# integrated with `degree = 2`, exact for the Galerkin terms (the default, the sum of the argument degrees, would be 4):
#   Galerkin:   ∂u/∂t ⋅ v + ν ∇u : ∇v + (∇u u) ⋅ v - p div v - q div u
#   SUPG/PSPG:  the strong momentum residual (∂u/∂t + ∇u u + ∇p, as Δu = 0 for P1) times τ (∇v u - ∇q)
#   zero mean:  λ q + μ p (the velocity is prescribed on the whole boundary)
function residual((u, p, λ), u₁, u₂, (v, q, μ), (; h))
    ∂ₜu = (3u - 4u₁ + u₂) / 2Δt
    momentum = ∂ₜu + ∇(u) * u + ∇(p)
    ∂ₜu ⋅ v + ν * ∇(u) ⋅ ∇(v) + (∇(u) * u) ⋅ v - p * div(v) - q * div(u) + τ(u, h) * momentum ⋅ (∇(v) * u - ∇(q)) +
    λ * q + μ * p
end

# Channel and cylinder. The cylinder is made of four arcs, so that the points (0.15, 0.2) and (0.25, 0.2) of the
# pressure difference are vertices, and finely divided (64 segments): refinement places new vertices on the edges, so
# the cylinder stays the polygon of the initial mesh.
geo, msh = joinpath.(mktempdir(), ("channel.geo", "channel.msh"))
write(geo, """
h = 0.03; hc = 0.1 * Pi / 64;
Point(1) = {0, 0, 0, h}; Point(2) = {2.2, 0, 0, h}; Point(3) = {2.2, 0.41, 0, h}; Point(4) = {0, 0.41, 0, h};
Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
Point(5) = {0.2, 0.2, 0, hc}; Point(6) = {0.25, 0.2, 0, hc}; Point(7) = {0.2, 0.25, 0, hc}; Point(8) = {0.15, 0.2, 0, hc};
Point(9) = {0.2, 0.15, 0, hc};
Circle(5) = {6, 5, 7}; Circle(6) = {7, 5, 8}; Circle(7) = {8, 5, 9}; Circle(8) = {9, 5, 6};
Curve Loop(1) = {1, 2, 3, 4}; Curve Loop(2) = {5, 6, 7, 8}; Plane Surface(1) = {1, 2};
Physical Curve("inflow") = {4}; Physical Curve("outflow") = {2}; Physical Curve("walls") = {1, 3};
Physical Curve("cylinder") = {5, 6, 7, 8}; Physical Surface("fluid") = {1};
""")
run(`gmsh $geo -2 -format msh41 -o $msh -v 0`)
mesh = readmesh(msh)
println(mesh)

# velocity (prescribed on the whole boundary), pressure, and a Lagrange multiplier λ for its zero mean
X = (Field(mesh, P1, 2; dirichlet = Boundary()), Field(mesh, P1), Field(mesh, R))
# the last two time steps, at rest at t = 0
u₁, u₂ = FEFunction(X), FEFunction(X)

# indicator threshold for refinement (cells are coarsened below 1/8 of it) and the most bisections of a cell
tol, levels = 4e-3, 6

cd, cl = Float64[], Float64[]
println("     t   cells    dofs      c_d      c_l")
for k in 1:round(Int, T / Δt)
    global mesh, X, u₁, u₂
    t = k * Δt
    # Newton's method from the extrapolation 2u₁ - u₂ of the last two steps (two iterations usually suffice), with the
    # Dirichlet values of time t: the profile on the inflow and outflow, zero on the walls and the cylinder
    uh = FEFunction(X, 2u₁.u - u₂.u)
    interpolate!(uh[1], x -> x[1] == 0 || x[1] == 2.2 ? profile(x, t) : SA[0.0, 0.0]; dofs = fixeddofs(X[1]))
    for iteration in 1:10
        J, r = linearize(residual, uh, u₁[1], u₂[1], X; degree = 2)
        δ = solve!(FEFunction(X), J, r).u
        uh.u .-= δ
        norm(δ) ≤ 1e-6 * norm(uh.u) && break
        iteration == 10 && error("Newton's method did not converge at t = $t")
    end
    # Drag and lift coefficients 2F/(Ū² D) = 20F (mean inflow velocity Ū = 1 at its maximum) by the volume integrals of
    # John (2004): the residual tested with a velocity that is (1, 0) (drag) or (0, 1) (lift) at the cylinder's vertices
    # and zero at all others
    cylinder = fixeddofs(Field(mesh, P1, 2; dirichlet = "cylinder"))
    for (e, c) in ((SA[1.0, 0.0], cd), (SA[0.0, 1.0], cl))
        φ = interpolate!(FEFunction(X), _ -> (e, 0.0, 0.0); dofs = cylinder)
        push!(c, -20 * assemble(residual, uh, u₁[1], u₂[1], φ; degree = 2))
    end
    u₁, u₂ = uh, u₁

    # every 0.1 s: velocity, pressure, vorticity and refinement level. The vorticity curl(u) = ∂u₂/∂x - ∂u₁/∂y is
    # constant on each cell, so its P0 projection (cell integral / cell area) is its value.
    if k % 10 == 0
        Q = Field(mesh, P0)
        ω = assemble((w, v, _) -> curl(w) * v, u₁[1], Q) ./ assemble((v, _) -> v, Q)
        writevtk(joinpath(out, "cylinder_" * lpad(k ÷ 10, 2, '0')), mesh; u = u₁[1], p = u₁[2], vorticity = FEFunction(Q, ω),
                 level = FEFunction(Q, Float64.(mesh.gen)))
    end
    k % 50 == 0 && println(rpad(t, 6), lpad(length(mesh.cells), 7), lpad(length(u₁.u), 8), lpad(round(cd[end]; digits = 4), 9),
                           lpad(round(cl[end]; digits = 4), 9))

    # Every 5 steps, adapt the mesh to the velocity: the indicator is the jump of its gradient across the facets,
    # η_K² = ½ Σ h_F ‖[∇u] n‖²_F as in examples/adaptive.jl. Refine where η_K² > tol (up to `levels` bisections), then
    # coarsen where the indicator of the cell (or of its parent, if it was refined) is below tol/8: a merged cell has
    # about 4 times the indicator of its children. The last two time steps are transferred to each new mesh.
    if k % 5 == 0
        Q = Field(mesh, P0)
        η² = assemble((w, v, (; n, h)) -> h * sum(abs2, jump(∇(w)) * n) * avg(v), u₁[1], Q; on = Interior())
        mesh, change = refine(mesh, findall((η² .> tol) .& (mesh.gen .< levels)))
        u₁, u₂ = transfer(u₁, change), transfer(u₂, change)
        mesh, change = coarsen(mesh, η²[change.parent] .< tol / 8)
        u₁, u₂ = transfer(u₁, change), transfer(u₂, change)
        X = u₁.fields
    end
end

# maxima of the drag and lift coefficients with their times, and the pressure difference at t = 8
(cdmax, i), (clmax, j) = findmax(cd), findmax(cl)
pfront, pback = evaluate(u₁[2], [SA[0.15, 0.2], SA[0.25, 0.2]])
println("\n            computed  at t   reference  at t")
println("c_d,max", lpad(round(cdmax; digits = 4), 12), lpad(round(i * Δt; digits = 2), 6), lpad(2.950921575, 12), lpad(3.93625, 9))
println("c_l,max", lpad(round(clmax; digits = 4), 12), lpad(round(j * Δt; digits = 2), 6), lpad(0.47795, 12), lpad(5.693125, 9))
println("Δp(8)  ", lpad(round(pfront - pback; digits = 4), 12), lpad(-0.1116, 18))
