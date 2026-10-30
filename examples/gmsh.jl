# A Gmsh geometry with named boundaries: a channel with a circular obstacle. Potential flow -Δu = 0 with u = 0 on the
# "wall" (top, bottom and the obstacle), an inflow flux ∂u/∂n = g on the "inlet" and a free "outlet" (∂u/∂n = 0).
#
#     julia --project=examples examples/gmsh.jl
#
# VTK output (open in ParaView) goes to examples/output/.
#
# Needs the `gmsh` executable on the PATH (the mesh is generated from the .geo below); skips otherwise. Physical
# names become tag names: `dirichlet = "wall"` and `Boundary("inlet")` select by them.
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

const out = mkpath(joinpath(@__DIR__, "output"))

const geo = """
h = 0.04;
// channel [0, 2] × [0, 1]
Point(1) = {0, 0, 0, h}; Point(2) = {2, 0, 0, h}; Point(3) = {2, 1, 0, h}; Point(4) = {0, 1, 0, h};
Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
// obstacle: circle of radius 0.2 around (0.6, 0.5)
Point(5) = {0.6, 0.5, 0, h}; Point(6) = {0.8, 0.5, 0, h}; Point(7) = {0.6, 0.7, 0, h}; Point(8) = {0.4, 0.5, 0, h}; Point(9) = {0.6, 0.3, 0, h};
Circle(5) = {6, 5, 7}; Circle(6) = {7, 5, 8}; Circle(7) = {8, 5, 9}; Circle(8) = {9, 5, 6};
Curve Loop(1) = {1, 2, 3, 4}; Curve Loop(2) = {5, 6, 7, 8};
Plane Surface(1) = {1, 2};
// physical groups: their names are the tag names in MicroFE
Physical Curve("inlet") = {4};
Physical Curve("outlet") = {2};
Physical Curve("wall") = {1, 3, 5, 6, 7, 8};
Physical Surface("fluid") = {1};
"""

if Sys.which("gmsh") === nothing
    println("gmsh not found on the PATH; skipping this example")
else
    dir = mktempdir()
    write(joinpath(dir, "channel.geo"), geo)
    run(pipeline(`gmsh $(joinpath(dir, "channel.geo")) -2 -format msh41 -o $(joinpath(dir, "channel.msh"))`; stdout = devnull))
    mesh = readmesh(joinpath(dir, "channel.msh"))
    println(mesh)

    g(x) = 4x[2] * (1 - x[2])                                    # parabolic inflow profile
    X = Field(mesh, P1; dirichlet = "wall")
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    b = assemble((v, (; x)) -> g(x) * v, X; on = Boundary("inlet"), degree = 3)
    uh = solve!(FEFunction(X), A, b)

    # checks: the energy ∫ |∇u|² equals the work ∫_inlet g u of the boundary data (exactly, for the discrete solution),
    # and the inflow ∫ g = 2/3 leaves through the walls (u = 0 there, the outlet is insulated)
    inflow = assemble((u, (; x)) -> g(x), uh; on = Boundary("inlet"), degree = 2)
    energy = assemble((u, _) -> ∇(u) ⋅ ∇(u), uh)
    work = assemble((u, (; x)) -> g(x) * u, uh; on = Boundary("inlet"), degree = 3)
    println("inflow ∫ g = ", inflow, " (exact 2/3)")
    println("energy ∫|∇u|² = ", energy, ", work ∫ g u = ", work)
    # the flux through the walls, from the (cellwise constant) gradient: -2/3 up to the discretisation error
    println("wall flux ∫ ∂u/∂n = ", assemble((u, (; n)) -> ∇(u) ⋅ n, uh; on = Boundary("wall")))

    # the potential u and the flow velocity ∇u, cellwise constant: P0 projection = cell integral / cell volume (each
    # component of a P0 test function v has one dof per cell, so ∫ sum(v) is the cell volume for every component)
    V = Field(mesh, P0, 2)
    velocity = FEFunction(V, assemble((w, v, _) -> ∇(w) ⋅ v, uh, V) ./ assemble((v, _) -> sum(v), V))
    writevtk(joinpath(out, "channel"), mesh; u = uh, velocity)
    println("wrote ", joinpath(out, "channel.vtu"), " (cell tags included: ctag)")
end
