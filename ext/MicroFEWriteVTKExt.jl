# T9 — VTK output (`writevtk`, documented in src/io.jl).
module MicroFEWriteVTKExt
using MicroFE, WriteVTK
using MicroFE: fields, comps

function MicroFE.writevtk(file, m::Mesh{D,N}; f...) where {D,N}
    D < 4 && N < 5 || error("VTK output supports meshes with d ≤ 3 and D ≤ 3 only; write sections of larger meshes, made with `slice` (e.g. space-time meshes at an instant)")
    # (name, field, field coefficients) of every field; multi-field functions get numbered names
    F = [(string(k, h.fields isa Field ? "" : j), Y, h.u[dofrange(h.fields, j)]) for (k, h) in f for (j, Y) in pairs(fields(h.fields))]
    # output points: the mesh vertices, or separate points for every cell (q: their vertices) if some field is DG-P1 or the
    # mesh is periodic (its cells unwrapped)
    g = m.period !== nothing || any(F -> F[2] isa Field{1,<:Any,true}, F)
    c = stack(m.cells)
    q = g ? vec(c) : (:)
    vtk_grid(file, stack(g ? [y for e in eachindex(m.cells) for y in MicroFE.coords(m, e)] : m.x),
             MeshCell.(Ref((VTKCellTypes.VTK_LINE, VTKCellTypes.VTK_TRIANGLE, VTKCellTypes.VTK_TETRA)[N-1]), eachcol(g ? LinearIndices(c) : c))) do v
        v["ctag", VTKCellData()] = m.ctag
        for (n, Y, u) in F
            Y.mesh === m || error("writevtk: field $n does not live on the mesh that is written")
            # by the dof numbering (component fastest), the columns of A are the values at the vertices (CG-P1), at the
            # cell vertices in cell order (DG-P1) or in the cells (P0)
            # (2D vectors in 2D get a zero third component); R fields are field data, their C values
            A = reshape(u, comps(Y), :)[:, Y isa Field{1,<:Any,false} ? q : (:)]
            v[n, Y isa Field{-1} ? VTKFieldData() : Y isa Field{0} ? VTKCellData() : VTKPointData()] = Y isa Field{-1} ? u : [A; zeros(size(A, 1) == D == 2, size(A, 2))]
        end
    end
end

end
