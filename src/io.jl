# T9 — Gmsh import (thin msh 4.1 ASCII reader) and the VTK entry point implemented by the WriteVTK extension.

"""
    readmesh(file; D)

Read a linear simplex mesh from a Gmsh msh 4.1 ASCII file. Physical groups of the mesh dimension `d` become cell tags,
groups of dimension `d-1` become facet tags (boundary regions or internal interfaces); physical names become tag
names usable in `dirichlet`, `Cells`, `Boundary` and `Interior`.
"""
function readmesh end

"""
    writevtk(file, uh...)

Write mesh and fields to VTK (`d ≤ 3`). Requires `using WriteVTK`.
"""
function writevtk end
