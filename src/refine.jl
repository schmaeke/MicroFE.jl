# T7 — conforming local refinement by bisection and field transfer. Contract: DESIGN.md (Maubach bisection, DGS initialisation).

"""
    refine(mesh, marked) -> (mesh, map)

Refine all `marked` cells (indices, `Bool` vector, or predicate on cell centroids) by bisection and close the mesh
conformingly, without hanging nodes. Works for any conforming simplicial mesh in any dimension, also embedded ones.
Cell tags, facet tags (boundary and interior) and tag names are inherited. Marking all cells bisects every cell once
on meshes initialised with `d+1` vertex colours, such as [`cubemesh`](@ref); there, `d` such steps halve all edges
(`2^d` children per cell). On other meshes (greedy colouring with more colours, e.g. most Gmsh meshes) the closure
bisects further cells, and repeated refinement of all cells overshoots (e.g. about 20 instead of 8 children per cell
after 3 steps on a 3D Gmsh mesh). For uniform refinement of such meshes, mark only the cells with fewer bisections than
the target `s` (`mesh.gen` counts the bisections of each cell):
`while any(<(s), mesh.gen); mesh, _ = refine(mesh, findall(<(s), mesh.gen)); end` gives `2^s` children per initial cell
when `s` is a multiple of `d`.

`map` records the refined mesh and the parent cell of each new cell, for [`transfer`](@ref).

Algorithm: Maubach's bisection rule on the colour-sorted vertex order set up by [`Mesh`](@ref) (Diening, Gehring,
Storn 2025): a cell `(v₀, …, v_d)` with `g` previous bisections is split at the midpoint of `(v₀, v_γ)`,
`γ = d - g mod d`. The closure bisects every cell containing an edge split in this call until none is left.
"""
function refine(m::Mesh{D,N}, marked) where {D,N}
    x, c, g, a, k, M = copy(m.x), copy(m.cells), copy(m.gen), Int32.(eachindex(m.cells)), falses(length(m.cells)), Dict{NTuple{2,Int32},Int32}()
    k[marked isa Function ? selectcells(m, marked) : marked] .= true
    # ft[e][i]: tag of the facet of cell e opposite its local vertex i
    ft = zero.(c)
    # (one side suffices: its descendants carry all pieces of an interior facet)
    for (t, e, i) in zip(m.ftag, m.fcell, m.floc)
        ft[e[1]] = setindex(ft[e[1]], t, i[1])
    end
    # s[v]: the number of cells before the last iteration that split an edge at vertex v
    s = zeros(Int, length(x))
    while any(k)
        l = length(c)
        for e in findall(k)
            γ, v, f = N - 1 - g[e] % (N - 1), c[e], ft[e]
            b = v[SA[1, γ + 1]]
            j = get!(() -> (push!(s, 0); length(push!(x, mid(x[b])))), M, minmax(b...))
            s[b] .= l
            # children (v₀…v_{γ-1}, v′, v_{γ+1}…) and (v₁…v_γ, v′, v_{γ+1}…); the facet between them is untagged
            c[e], ft[e], g[e] = setindex(v, j, γ + 1), setindex(f, 0, 1), g[e] + 1
            push!.((c, ft, g, a), (deleteat(insert(v, γ + 2, j), 1), setindex(deleteat(insert(f, γ + 2, f[1]), 1), 0, γ), g[e], a[e]))
        end
        # the cells with a split edge: only cells bisected in this iteration (or new) and cells with two vertices at which it
        # split edges can have one (the others had none before, and their edges are unchanged); threaded
        o = k
        k = OhMyThreads.tmap(Bool, eachindex(c)) do e
            v = c[e]
            (e > l || o[e] || count(u -> s[u] == l, v) > 1) && any(haskey(M, minmax(v[i], v[j])) for i in 1:N for j in i+1:N)
        end
    end
    # parents passed as cell tags follow the renumbering
    r = mesh(x, c; colors = false, gen = g, ctag = a, facettags = [deleteat(v, i) => t[i] for (v, t) in zip(c, ft) for i in 1:N if t[i] > 0],
             cnames = copy(m.cnames), fnames = copy(m.fnames))
    p = copy(r.ctag)
    r.ctag .= m.ctag[p]
    r, (mesh = r, parent = p)
end

"""
    transfer(uh, map[, X]) -> FEFunction

Transfer `uh` to the mesh refined by [`refine`](@ref), which returned `map`. `P1` values (continuous or not) are the
parent's linear function evaluated at the new vertices, which is exact (nested spaces); `P0` and `R` values are copied to the
children. Multi-field functions transfer field by field.

`X` are the fields on the refined mesh (a field or tuple matching `uh`). By default they are rebuilt with the same
element, components, continuity and Dirichlet specification (re-evaluated on the refined mesh); pass `X` to change
them.
"""
function transfer(uh, r, X = rebuild(uh.fields, r.mesh))
    vh = FEFunction(X)
    map(fields(uh.fields), fields(X), offsets(uh.fields), offsets(X)) do Y, Z, o, q
        for (e, p) in enumerate(r.parent)
            vh.u[q .+ Z.dofs[e]] = lift(Y, uh.u[o .+ Y.dofs[p]], coords(Y.mesh, p), coords(Z.mesh, e))
        end
    end
    vh
end

rebuild(X::Tuple, m) = rebuild.(X, (m,))
rebuild(X::Field{K,C,G}, m) where {K,C,G} = Field(m, P{K}(), C; dg = G, dirichlet = X.dirichlet)

# local dof values `U` of a parent cell with vertices `xs`, evaluated on the child with vertices `ys`
# (barycentric coordinates of the parent at y: λ = G (y - centroid) + 1/N)
lift(::Field, U, xs, ys) = U
lift(::Field{1,C}, U, xs, ys::SVector{N}) where {C,N} = vec(reshape(U, Size(C, N)) * (geometry(xs).G * (reduce(hcat, ys) .- mid(xs)) .+ 1 / N))
