# T9 — entry points implemented by package extensions.

"""
    readmesh(file_or_model; D)

Read a linear simplex mesh from Gmsh, with physical groups as cell and facet tags. Requires `using Gmsh`.
"""
function readmesh end

"""
    writevtk(file, uh...)

Write mesh and fields to VTK (`d ≤ 3`). Requires `using WriteVTK`.
"""
function writevtk end
