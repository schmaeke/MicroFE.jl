# T7 — conforming local refinement by bisection and field transfer. Contract: DESIGN.md (Maubach bisection, DGS initialisation).

"""
    refine(mesh, marked) -> (mesh, map)

Refine all `marked` cells (indices, `Bool` vector, or predicate on cell centroids) by bisection and close the mesh
conformingly, without hanging nodes. Works for any conforming simplicial mesh in any dimension. Cell and boundary
tags are inherited. `map` records the parent relations used by [`transfer`](@ref).
"""
function refine end

"""
    transfer(uh, map) -> FEFunction

Transfer `uh` to the refined mesh: `P1` by midpoint averaging (exact, nested spaces), `P0` by copying to children.
"""
function transfer end
