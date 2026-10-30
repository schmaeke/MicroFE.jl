# T1 — mesh data, topology, colouring, ordering, Kuhn triangulation. Contract: DESIGN.md.

"""
    Mesh(x, cells; ctag, facettags, names)

Conforming mesh of `N`-vertex simplices (topological dimension `N-1`) embedded in `ℝ^D`. All data lives in flat
arrays (see `DESIGN.md`); construction computes facets, boundary tags and colourings, and may renumber vertices and
cells for locality.
"""
struct Mesh{D,N,T}
    x::Vector{SVector{D,T}}
    cells::Vector{SVector{N,Int32}}
    ctag::Vector{Int32}
    fcell::Vector{SVector{2,Int32}}
    floc::Vector{SVector{2,Int8}}
    ftag::Vector{Int32}
    names::Dict{String,Int32}
    ccolors::Vector{Vector{Int32}}
    fcolors::Vector{Vector{Int32}}
    gen::Vector{UInt8}
end

"""
    cubemesh(ranges...)

Kuhn (Freudenthal) triangulation of the tensor grid `ranges[1] × ranges[2] × …` into `d!` simplices per box, for any
number of ranges `d`. Boundary facets are tagged `"x1-"`, `"x1+"`, `"x2-"`, ….
"""
function cubemesh end
