"""
    MicroFE

Compact finite elements on simplices of any dimension: `P0`/`P1` fields, CG or DG per field, multi-component and
multi-field forms, nonlinear residuals with exact Jacobians, conforming local refinement and threaded assembly.
See `CONTRIBUTING.md` for the architecture.
"""
module MicroFE

using LinearAlgebra, SparseArrays, StaticArrays
import FastGaussQuadrature, ForwardDiff, NearestNeighbors, OhMyThreads

export Mesh, cubemesh, periodic, submesh, boundarymesh, slice, readmesh, refine, coarsen, transfer, writevtk
export P0, P1, R, Field, FEFunction, interpolate!, evaluate, freedofs, fixeddofs, dofrange
export Cells, Interior, Boundary, assemble, assemble!, sparsity, linearize, linearize!, solve!
export ∇, ε, curl, inside, outside, jump, avg, upwind

include.(["mesh.jl", "geometry.jl", "quadrature.jl", "shapes.jl", "spaces.jl", "refine.jl", "assembly.jl", "solve.jl", "io.jl"])

end
