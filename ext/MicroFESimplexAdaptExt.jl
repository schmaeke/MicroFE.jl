# `SimplexAdapt.adapt` for MicroFE meshes: metric-based remeshing with SimplexAdapt.jl. Design: CONTRIBUTING.md.
module MicroFESimplexAdaptExt
using MicroFE, SimplexAdapt
using MicroFE: facetverts

"""
    adapt(mesh::Mesh, metric; frozen, threads, kwargs...) -> (mesh, map)

Remesh `mesh` with SimplexAdapt.jl so that its edges have about unit length in the Riemannian `metric`, one symmetric
positive definite `d × d` matrix (`SMatrix` or `Matrix`) per vertex of `mesh.x` (see `SimplexAdapt.adapt` for the
method, `frozen` vertices, `threads` and the options of the schedule). The new mesh has the cell tags, boundary facet
tags and tag names of `mesh`. Pass `map` to [`transfer`](@ref) to move finite element functions to it (by
interpolation and local projection, since the meshes are not nested).

For meshes of `d`-simplices in `ℝ^d`, `d ≥ 2`, that are not periodic. Boundaries and interfaces between cell tags keep
their geometry exactly: planar parts stay planar, also across ridges inside one tag, and curved ones keep the polygon of
the input mesh (new vertices on them lie on its facets, input vertices not on a planar part are not removed). Tags on
interior facets are kept if they mark whole interfaces between two cell tags (as Gmsh physical groups of interfaces
do); SimplexAdapt cannot keep other interior surfaces, so they are an error.

The new mesh is a new initial mesh for [`refine`](@ref) (`gen = 0`, a greedy vertex coloring): [`coarsen`](@ref) does
not undo the adaptation. `map` is `(; mesh, stats)`, with the statistics of every pass of SimplexAdapt.

Adapt in steps of at most about a factor 2 in the mesh size: toward a target metric `M`, pass
`limit_metric(M, implied_metric(mesh.x, mesh.cells))`, and repeat.

# Example
```julia
using MicroFE, SimplexAdapt, StaticArrays
mesh = cubemesh(range(0, 1, 9), range(0, 1, 9))
target(x) = SMatrix{2,2}(1.0, 0.0, 0.0, 1.0) / (0.01 + 0.2abs(x[1] - 0.5))^2   # fine at x₁ = 0.5
for _ in 1:6
    global mesh, _ = adapt(mesh, limit_metric(target.(mesh.x), implied_metric(mesh.x, mesh.cells)))
end
```
"""
function SimplexAdapt.adapt(m::Mesh{D,N}, metric; k...) where {D,N}
    N == D + 1 > 2 && m.period === nothing || throw(ArgumentError("adapt: SimplexAdapt remeshes meshes of d-simplices in ℝ^d, d ≥ 2, that are not periodic; got a" *
                                                                  "$(m.period === nothing ? "" : " periodic") mesh of $(N - 1)-simplices in ℝ^$D"))
    # b: boundary facets; s[(a, b)]: the tag of the interface between the cell tags a < b, which interior tags must match
    b, t = getindex.(m.fcell, 2) .< 1, f -> minmax(m.ctag[m.fcell[f]]...)
    s = Dict(t(f) => g for (f, g) in pairs(m.ftag) if !b[f] && g > 0)
    all(f -> b[f] || m.ftag[f] == get(s, t(f), 0) * !=(t(f)...), eachindex(b)) ||
        throw(ArgumentError("adapt: tags on interior facets must mark whole interfaces between two cell tags, which SimplexAdapt keeps; it cannot keep other interior surfaces"))
    r = adapt(m.x, m.cells, metric; cell_tags = m.ctag, facets = facetverts.((m,), findall(b)), facet_tags = m.ftag[b], k...)
    n = Mesh(r.x, r.cells; ctag = r.cell_tags, facettags = [f => g for (f, g) in zip(r.facets, r.facet_tags) if g > 0], cnames = copy(m.cnames), fnames = copy(m.fnames))
    for (f, (e, o)) in pairs(n.fcell)
        o > 0 && (n.ftag[f] = get(s, minmax(n.ctag[e], n.ctag[o]), 0))
    end
    n, (; mesh = n, r.stats)
end

end
