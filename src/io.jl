# Gmsh import (thin msh 4.1 ASCII reader) and the VTK entry point implemented by the WriteVTK extension.

"""
    readmesh(file; D = automatic)

Read a linear simplex mesh from a Gmsh msh 4.1 ASCII file (`gmsh -format msh41`, with `Mesh.Binary = 0`, the default).

The mesh dimension `d` is the highest dimension of the elements in the file; these must be linear simplices (lines,
triangles or tetrahedra), so recombined (quadrilateral, hexahedral, prism) and second-order meshes are rejected.
Physical groups of dimension `d` become cell tags (0 = in no group), groups of dimension `d-1` become facet tags
(boundary regions or internal interfaces) and physical names become tag names usable in `dirichlet`, `Cells`,
`Boundary` and `Interior`. Groups of lower dimension are ignored. An entity in several groups of one dimension gets the first.
Without physical groups, all elements of dimension `d` are read, untagged. Note that, once physical groups exist, gmsh
saves only the elements that belong to one (unless `Mesh.SaveAll = 1`), so every part of the domain needs a group.

`D` is the embedding dimension; by default the number of leading coordinate axes that are not identically zero (at
least `d`), so a planar mesh in the `xy`-plane gets `D = 2` and a curved surface `D = 3`.
"""
function readmesh(file; D = nothing)
    L = readlines(file)
    F(l) = parse.(Float64, split(l))
    I(l) = Int.(F(l))
    # lines of section `s` (empty if absent); other sections are never looked at
    S(s) = L[something(findfirst(==("\$$s"), L), 0)+1:something(findfirst(==("\$End$s"), L), 1)-1]
    occursin(r"^4\.1\s+0\s", join(S("MeshFormat"))) ||
        error("$file is not a Gmsh msh 4.1 ASCII file; write it with `gmsh -format msh41` (or `Mesh.MshFileVersion = 4.1`) and `Mesh.Binary = 0`")
    # physical tag of each entity [dim, tag]: points have lines `tag x y z n tags…`, higher entities `tag box(6) n tags…`
    E = S("Entities")
    pt = Dict([d, w[1]] => w[(k = d < 1 ? 5 : 8) + (w[k] > 0)] for (d, w) in zip(vcat(fill.(0:3, I(get(E, 1, "")))...), F.(E[2:end])))
    # node blocks: header `dim tag parametric n`, n tag lines, n coordinate lines `x y z [u v w]`
    N = S("Nodes")
    x, i = zeros(3, I(N[1])[4]), 2
    while i < length(N)
        k = I(N[i])[4]
        for j in 1:k
            x[:, I(N[i+j])] = F(N[i+k+j])[1:3]
        end
        i += 2k + 1
    end
    # element blocks: header `dim tag type n`, then n lines `tag nodes…`; e holds (dim, physical tag, nodes) per element
    El, e, i = S("Elements"), [], 2
    while i < length(El)
        a, t, _, k = I(El[i])
        append!(e, [(a, get(pt, [a, t], 0), I(l)[2:end]) for l in El[i+1:i+k]])
        i += k + 1
    end
    # top-dimensional elements must be linear simplices: no other element type of dimension d has d+1 nodes
    d = maximum(first, e)
    C = filter(b -> b[1] == d, e)
    all(b -> length(b[3]) == d + 1, C) ||
        error("$file contains elements of dimension $d that are not linear simplices; only lines, triangles and tetrahedra are supported (don't recombine, and use `Mesh.ElementOrder = 1`)")
    # physical names `dim tag "name"`: dimension d names cell tags, d-1 facet tags (numbered independently, as in Gmsh)
    P = [(parse(Int, a), parse(Int, b), strip(n, '"')) for (a, b, n) in split.(S("PhysicalNames")[2:end]; limit = 3)]
    names(k) = Dict(n => b for (a, b, n) in P if a == k)
    # D: highest coordinate axis with a nonzero entry
    Mesh(x[1:something(D, max(d, findlast(!iszero, x')[2])), :], reduce(hcat, last.(C)); ctag = getindex.(C, 2),
         facettags = [b[3] => b[2] for b in e if b[1] == d - 1 && b[2] > 0], cnames = names(d), fnames = names(d - 1))
end

"""
    writevtk(file, mesh; fields...)

Write `mesh` and the `FEFunction`s given as keyword arguments to the VTK file `file.vtu`, e.g.
`writevtk("out", mesh; u = uh, T = Th)` (`d ≤ 3`, `D ≤ 3`). Requires `using WriteVTK`. Meshes of dimension 4 (e.g.
space-time meshes in 3d+t) are written as sections, see [`slice`](@ref).

- Continuous `P1` fields become point data, `P0` fields cell data, and the cell tags are written as `ctag`. Global
  constant fields ([`R`](@ref)) become field data: an array of their `C` values.
- If any field is a discontinuous `P1` field, or the mesh is [`periodic`](@ref), the mesh is written with separate points
  for every cell (the cells of a periodic mesh unwrapped), and all `P1` fields become point data on it.
- Fields with several components are written as vectors (2D vectors in a 2D mesh are padded to 3 components so that
  ParaView shows them as arrows). A multi-field `FEFunction` passed as `u` is written as `u1`, `u2`, …; to name the
  fields, pass them one by one, e.g. `writevtk("out", mesh; u = uh[1], p = uh[2])`.

Returns the names of the files written.
"""
function writevtk end
