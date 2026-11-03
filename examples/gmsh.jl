# Potential flow in a channel with a circular obstacle, meshed by Gmsh from a geometry with named boundaries: -Δu = 0
# with u = 0 on the "wall" (top, bottom and the obstacle), an inflow flux ∂u/∂n = g on the "inlet" and a free "outlet"
# (∂u/∂n = 0).
#
#     julia --project=examples examples/gmsh.jl
#
# Needs the `gmsh` executable on the PATH. Physical names become tag names: `dirichlet = "wall"` and `Boundary("inlet")`
# select by them. Output: examples/output/channel.vtu with the potential u and the flow velocity ∇u.
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

Sys.which("gmsh") === nothing && error("this example needs the `gmsh` executable on the PATH")

geo, msh = joinpath.(mktempdir(), ("channel.geo", "channel.msh"))
write(geo, """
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
""")
run(`gmsh $geo -2 -format msh41 -o $msh -v 0`)                   # 2D mesh in the msh 4.1 format, quietly
mesh = readmesh(msh)
println(mesh)

g(x) = 4x[2] * (1 - x[2])                                       # parabolic inflow profile
X = Field(mesh, P1; dirichlet = "wall")
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
b = assemble((v, (; x)) -> g(x) * v, X; on = Boundary("inlet"), degree = 3)
uh = solve!(FEFunction(X), A, b)

# the inflow ∫ g = 2/3 leaves through the walls (the outlet is insulated): their flux, from the cellwise constant
# gradient, is -2/3 up to the discretization error
println("wall flux ∫ ∂u/∂n: ", round(assemble((w, (; n)) -> ∇(w) ⋅ n, uh; on = Boundary("wall")); digits = 4), " (exact: -2/3)")

# velocity ∇u, cellwise constant: P0 projection = cell integral / cell volume (each component of a P0 test function v
# has one dof per cell, so ∫ sum(v) is the cell volume for every component)
V = Field(mesh, P0, 2)
velocity = assemble((w, v, _) -> ∇(w) ⋅ v, uh, V) ./ assemble((v, _) -> sum(v), V)
writevtk(joinpath(out, "channel"), mesh; u = uh, velocity = FEFunction(V, velocity))
