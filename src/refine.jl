# Conforming local refinement by bisection, coarsening (merging bisection siblings) and field transfer. Design:
# CONTRIBUTING.md (Maubach bisection, DGS initialization). The bookkeeping shared with submesh (marks, nbft, state, derived) is in
# mesh.jl.

"""
    refine(mesh, marked) -> (mesh, map)

Refine all `marked` cells (a vector of cell indices, a `Bool` vector, or a selector as for [`Cells`](@ref): a tag number
or name, a predicate on cell centroids, or a vector of names and predicates; a vector of integers always means cell
indices) by bisection and close the mesh conformingly, without hanging nodes. Works for any conforming simplicial mesh
in any dimension, also embedded ones. Cell tags, facet tags (boundary and interior) and tag names are inherited. Marking
all cells bisects every cell once on meshes initialized with `d+1` vertex colors, such as [`cubemesh`](@ref); there,
`d` such steps halve all edges (`2^d` children per cell). On other meshes (greedy coloring with more colors, e.g. most
Gmsh meshes) the closure bisects further cells, and repeated refinement of all cells overshoots (e.g. about 20 instead of
8 children per cell after 3 steps on a 3D Gmsh mesh). For uniform refinement of such meshes, mark only the cells with
fewer bisections than the target `s` (`mesh.gen` counts the bisections of each cell):
`while any(<(s), mesh.gen); mesh, _ = refine(mesh, findall(<(s), mesh.gen)); end` gives `2^s` children per initial cell
when `s` is a multiple of `d`.

`map` records the refined mesh and the parent cell of each new cell, for [`transfer`](@ref). [`coarsen`](@ref) undoes
refinement.

Algorithm: Maubach's bisection rule on the color-sorted vertex order set up by [`Mesh`](@ref) (Diening, Gehring,
Storn 2026): a cell `(v₀, …, v_d)` with `g` previous bisections is split at the midpoint of `(v₀, v_γ)`,
`γ = d - g mod d`. The closure bisects every cell containing an edge split in this call until none is left. Cells can
be bisected up to `min(32 max(d, 2), 255)` times (the capacity of the bisection path that [`coarsen`](@ref) needs, and
of the 8-bit `gen`).
"""
function refine(m::Mesh{D,N}, marked) where {D,N}
    # t: per cell its vertices, gen, path, tags of the facets opposite each vertex, parent; s[v]: the number of cells before
    # the last iteration that split an edge at vertex v
    x, k, M, t, z = copy(m.x), marks(m, marked), Dict{NTuple{2,Int32},Int32}(), state(m), min(32max(N - 1, 2), 255)
    s = zeros(Int, length(x))
    while any(k)
        l = length(t)
        for e in findall(k)
            v, g, h, f, a = t[e]
            γ = N - 1 - g % (N - 1)
            g < z || error("refine: cells cannot be bisected more than $z times")
            b = v[SA[1, γ + 1]]
            j = get!(() -> (push!(s, 0); length(push!(x, centroid(m.period, x[b])))), M, minmax(b...))
            s[b] .= l
            # children (v₀…v_{γ-1}, v′, v_{γ+1}…) and (v₁…v_γ, v′, v_{γ+1}…); the facet between them is untagged. Bisections
            # with γ ≤ 2 append the child's index (0 first, 1 second) to the path, which coarsening cannot infer
            h <<= γ < 3
            t[e] = (setindex(v, j, γ + 1), g + 1, h, setindex(f, 0, 1), a)
            push!(t, (deleteat(insert(v, γ + 2, j), 1), g + 1, h | (γ < 3), setindex(deleteat(insert(f, γ + 2, f[1]), 1), 0, γ), a))
        end
        # the cells with a split edge: only cells bisected in this iteration (or new) and cells with two vertices at which it
        # split edges can have one (the others had none before, and their edges are unchanged); threaded
        o = k
        k = OhMyThreads.tmap(Bool, eachindex(t)) do e
            v = t[e][1]
            (e > l || o[e] || count(u -> s[u] == l, v) > 1) && any(haskey(M, minmax(v[i], v[j])) for i in 1:N for j in i+1:N)
        end
    end
    r, p = derived(m, x, t)
    r, (mesh = r, parent = p)
end

"""
    coarsen(mesh, marked) -> (mesh, map)

Undo one level of bisection where the `marked` cells (a vector of cell indices, a `Bool` vector, or a selector as for
[`Cells`](@ref)) allow it, keeping the mesh conforming and inside the family of meshes [`refine`](@ref) can produce from
the initial mesh. It is the counterpart of `refine`: a mesh refined from a [`Mesh`](@ref) returns to it, up to the
numbering, when coarsened repeatedly.

Every vertex `v′` created by bisection is removed, and the two children of every cell bisected at `v′` merge back into
it, when
- all cells containing `v′` are marked,
- they are exactly the children of these bisections (none of them is refined further, so `v′` is their newest
  vertex),
- the two children of each bisection have the same cell tag, the two halves of each split facet the same facet tag,
  and the facet between them is untagged.

Otherwise the cells around `v′` stay unchanged: a cell is only coarsened if it and all cells sharing the vertex to remove
are marked. The vertices removed in one call are never neighbors, so one call undoes at most one bisection per cell;
call `coarsen` repeatedly to coarsen further. Cells of the initial mesh are never coarsened. The merged cells get the
cell tag of their children, their facets the tags of the merged facets, and the tag names are kept.

`map` holds the coarse mesh and, per coarse cell, the cells of `mesh` it consists of (`map.children[e]`: two cells for
a merged cell, one cell and `0` for an unchanged one), for [`transfer`](@ref).

Algorithm: the sibling of a cell `c` created by a bisection with `γ ≥ 3` is the neighbor `n` across the facet opposite
`c[1]` with `n = (c[2], …, c[γ], w, c[γ+1], …)` and the same `gen`; the vertex order produced by bisection makes this
test unique. For `γ ≤ 2` the order of the parent's first vertices is lost in its children (different initial meshes
refine to identical meshes), so bisections with `γ ≤ 2` record the child index in the bit path `mesh.path`.
"""
function coarsen(m::Mesh, marked)
    # nb[e][i], ft[e][i]: neighbor of cell e across, and tag of, the facet opposite its local vertex i
    k, (nb, ft), c, G, H = marks(m, marked), nbft(m), m.cells, m.gen, m.path
    # s[e]: the sibling n of e if e is the first child (its parent's first vertex at e[1], the facet to the sibling opposite
    # it), with matching tags; 0 otherwise. Siblings (v₀ … v_{γ-1}, v′, …) and (v₁ … v_γ, v′, …) agree without v₀ and v_γ,
    # and so do their facet tags with the facet opposite v′ of the first replaced by the facet between them (untagged) in
    # the second. For γ ≥ 3 this identifies the first child; for γ ≤ 2 the path does. q: the sibling of either child
    s = [(n = nb[e][1]; g = γ(m, e); n * (n > 0 < G[e] == G[n] && m.ctag[n] == m.ctag[e] && (g > 2 || iseven(H[e])) && deleteat(c[n], g) == deleteat(v, 1) &&
          setindex(deleteat(ft[e], 1), 0, g) == deleteat(ft[n], g + 1))) for (e, v) in pairs(c)]
    q = copy(s)
    q[s[s .> 0]] = findall(s .> 0)
    # removable vertices: every cell containing them is marked and paired, and they are its newest vertex
    ok = trues(length(m.x))
    for (e, v) in pairs(c), u in v
        k[e] && q[e] > 0 && v[γ(m, e) + 1] == u || (ok[u] = false)
    end
    # first children become their parent (v₀, v₁ … v_γ, v_{γ+1} …) from (v₀ … v_{γ-1}, v′, …) and (v₁ … v_γ, v′, …): v_γ
    # replaces v′, and the facet opposite v₀ is that of the second child opposite v′ (the facet opposite v_γ is that of the
    # first child opposite v′, and the others are the halves of the first child); second children are dropped (y: merge e
    # and its sibling n)
    r, p = derived(m, m.x, [(g = γ(m, e); n = s[e]; y = n > 0 && ok[v[g+1]];
                             (y ? setindex(v, c[n][g], g + 1) : v, G[e] - y, H[e] >> (y & (g < 3)), y ? setindex(ft[e], ft[n][g+1], 1) : ft[e], SA[e, y * n]))
                            for (e, v) in pairs(c) if s[e] > 0 || q[e] < 1 || !ok[v[γ(m, e)+1]]])
    r, (mesh = r, children = p)
end

# γ of the bisection that created cell e (its newest vertex is at local position γ + 1)
γ(m::Mesh{D,N}, e) where {D,N} = N - 1 - (m.gen[e] - 1) % (N - 1)

"""
    transfer(uh, map[, X]; degree = 2) -> FEFunction

Transfer `uh` to the mesh returned with `map` by [`refine`](@ref), [`coarsen`](@ref), [`slice`](@ref) or
`SimplexAdapt.adapt` (see below), or to any mesh inside the mesh of `uh`. Multi-field functions transfer field by field.

After refinement, `P1` values (continuous or not) are the parent's linear function evaluated at the new vertices, which
is exact (nested spaces); `P0` and `R` values are copied to the children.

After coarsening, unchanged cells keep their values, and every merged cell gets
- continuous `P1`: the values at its vertices (interpolation; exact for functions linear on the merged cell);
- discontinuous `P1` and `P0`: the local L2 projection of the function on its two children onto its polynomials, which
  keeps the integral over the merged cell (hence over the mesh) and reproduces functions linear (`P0`: constant) on it;
  `P0` values become the mean of the two children (they have the same volume);
- `R`: the same constant.

On a section, `P1` values (continuous or not) are the linear function of the cell cut, evaluated at the section's
vertices, which is exact; `P0` and `R` values are copied. Discontinuous fields take the values of the cell on the side
`φ < 0` on facets in the level set (see [`slice`](@ref)).

Between meshes that are not nested, such as a mesh and its remeshing by `SimplexAdapt.adapt` (the extension for
SimplexAdapt.jl), `map` is the one returned with the new mesh, or `(; mesh)` for any other mesh whose cells lie in the
mesh of `uh` (up to a relative tolerance of `1e-10`, see [`evaluate`](@ref)). Values are then taken from
[`evaluate`](@ref) on the old mesh:
- continuous `P1`: the values at the new vertices (interpolation; exact for functions linear on the old mesh);
- discontinuous `P1` and `P0`: the local L2 projection onto the polynomials of each new cell, with the integrals
  computed by the quadrature rule of the keyword `degree` (default 2: the `N` points of the positive degree-2 rule; P1
  then interpolates at them; `degree` is used only between meshes that are not nested). It reproduces functions
  linear (`P0`: constant) on each new cell, and keeps integrals up to the quadrature error over the old cells that the
  new cell cuts (exact conservation would need the intersections of the cells);
- `R`: the same constant.

`X` are the fields on the new mesh (a field or tuple matching `uh`). By default they are rebuilt with the same
element, components, continuity and Dirichlet specification (re-evaluated on the new mesh; on a section without
Dirichlet conditions); pass `X` to change them.
"""
function transfer(uh, r, X = rebuild(uh.fields, r); degree = 2)
    vh = FEFunction(X)
    map(fields(uh.fields), fields(X), offsets(uh.fields), offsets(X)) do Y, Z, o, q
        m, U = Y.mesh, c -> uh.u[o .+ Y.dofs[c]]
        haskey(r, :parent) || haskey(r, :children) || return remap!(vh.u, q, Z, FEFunction(Y, view(uh.u, o .+ (1:Y.n))), Val(degree))
        for (e, p) in enumerate(haskey(r, :parent) ? r.parent : r.children)
            # (the old cells unwrapped near the new one, on periodic meshes; section vertices lifted back to ℝ^D)
            xs = get(r, :lift, identity).(coords(Z.mesh, e))
            vh.u[q .+ Z.dofs[e]] = p isa Integer ? lift(Y, U(p), coords(m, p, xs[1]), xs) : p[2] < 1 ? U(p[1]) :
                                   fold(Y, U(p[1]), U(p[2]), γ(m, p[1]), xs, coords(m, p[1], xs[1]), coords(m, p[2], xs[1]))
        end
    end
    vh
end

# transfer between meshes that are not nested: writes the dofs of field Z (offset q) into u from the values F of yh (on the
# old mesh) at points of each new cell. Continuous P1: the cell's vertices, whose values are its dofs. Otherwise the Q points
# λs of the degree-p rule and the discrete local L2 projection U = F W Bᵀ (B W Bᵀ)⁻¹ = F T per component, with W the
# weights and B the basis at the points (rows; P0 and R: B = 1); T is the same for all cells.
function remap!(u, q, Z::Field{K,C,G}, yh, ::Val{p}) where {K,C,G,p}
    K < 0 && return u[q .+ (1:C)] .= yh.u
    m = Z.mesh
    λs, ws = rule(Val(length(eltype(m.cells))), Val(p))
    B, Q = K > 0 ? reduce(hcat, λs) : ones(SMatrix{1,length(ws)}), length(ws)
    T, v = (ws .* B') / (B * (ws .* B')), K > 0 && !G
    F = evaluate(yh, v ? m.x : [reduce(hcat, coords(m, e)) * λ for e in eachindex(m.cells) for λ in λs])
    for (e, d) in enumerate(Z.dofs)
        u[q .+ d] = vec(reduce(hcat, map(SVector{C}, F[v ? m.cells[e] : Q * (e - 1) .+ SOneTo(Q)])) * (v ? I : T))
    end
end

# the fields of `transfer` on the mesh of r (sections: without Dirichlet conditions, whose selectors refer to the cut mesh)
rebuild(X::Tuple, r) = map(Y -> rebuild(Y, r), X)
rebuild(X::Field{K,C,G}, r) where {K,C,G} = Field(r.mesh, P{K}(), C; dg = G, dirichlet = haskey(r, :lift) ? nothing : X.dirichlet)

# local dof values `U` (component fastest) of a parent cell with vertices `xs`, evaluated on the child with vertices `ys`
# (fewer for a section): per component, the values times the barycentrics B of the parent at the child's vertices
# (columns), λ = G (y - centroid) + 1/N with the parent's N; P0 and R have a single basis function, B = 1
lift(Y::Field{K,C,G,L}, U, xs, ys) where {K,C,G,L} = vec(reshape(U, Size(C, L ÷ C)) * bc(Y, xs, ys))
bc(::Field, xs, ys) = ones(SMatrix{1,1})
@inline bc(::Field{1}, xs, ys) = geometry(xs).G * (reduce(hcat, ys) .- mid(xs)) .+ 1 / length(xs)

# local dof values of a merged cell (vertices xs) from those (U, V) of its two children (vertices ys, zs), the first of
# which was created by a bisection with γ. Continuous P1: the vertex values (v_γ from the second child, the others from
# the first). Otherwise the local L2 projection: with the mass matrices (I + J) |T| / (n(n + 1)) of a cell (J = 11ᵀ, n
# basis functions) and the barycentrics B of the merged cell at the vertices of a child (half its volume), per component
# U ↦ U (I + J) Bᵀ (I - J / (n + 1)) / 2, summed over both children (P0 and R: n = 1, B = 1, the mean).
fold(::Field{1,C,false}, U, V, γ, _...) where {C} = map(i -> (i - 1) ÷ C == γ ? V[i-C] : U[i], SVector{length(U)}(1:length(U)))
function fold(Y::Field{K,C,G,L}, U, V, γ, xs, ys, zs) where {K,C,G,L}
    J = ones(SMatrix{L ÷ C,L ÷ C})
    sum(((W, w),) -> vec(reshape(W, Size(C, L ÷ C)) * (I + J) * bc(Y, xs, w)' * (I - J / (L ÷ C + 1))) / 2, ((U, ys), (V, zs)))
end
