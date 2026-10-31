# T1 — mesh data, topology, colouring, ordering, Kuhn triangulation. Contract: DESIGN.md.

"""
    Mesh(x, cells; ctag = zeros, facettags = [], cnames = Dict(), fnames = Dict(), colors = greedy)

Conforming mesh of `N`-vertex simplices (topological dimension `N-1`) embedded in `ℝ^D`. All data lives in flat
arrays (see `DESIGN.md`); construction computes facets, boundary tags and colourings, and renumbers vertices and
cells for locality.

- `x`: vertex coordinates, a vector of `SVector{D}` or a `D × nv` matrix.
- `cells`: cell vertices, a vector of `SVector{N}` or an `N × nc` matrix.
- `ctag`: one integer tag per cell (0 = untagged).
- `facettags`: `vertices => tag` pairs tagging boundary or interior facets (vertex order does not matter).
- `cnames`, `fnames`: physical group name → cell tag / facet tag, for selecting by name. They are separate because
  cell and facet tags are numbered independently (as in Gmsh).
- `colors`: a proper vertex colouring (one integer per vertex, distinct within every cell). The vertices of each cell
  are sorted by ascending colour, which initialises bisection refinement (Diening, Gehring, Storn 2025). Defaults to a
  greedy colouring.

Cells are renumbered along a Morton (Z-order) curve through their centroids and vertices in order of first use by the
renumbered cells; vertices used by no cell are dropped. Errors are raised for non-conforming input (a facet shared by
more than two cells), for tagged facets that are not facets of the mesh and for improper colourings.
"""
struct Mesh{D,N,T}
    x::Vector{SVector{D,T}}
    cells::Vector{SVector{N,Int32}}
    ctag::Vector{Int32}
    fcell::Vector{SVector{2,Int32}}
    floc::Vector{SVector{2,Int8}}
    ftag::Vector{Int32}
    cnames::Dict{String,Int32}
    fnames::Dict{String,Int32}
    ccolors::Vector{Vector{Vector{Int32}}}
    fcolors::Vector{Vector{Vector{Int32}}}
    gen::Vector{UInt8}
end

# matrix input → vectors of static vectors; the function barrier keeps `mesh` type-stable
vecs(a) = a isa AbstractMatrix ? SVector{size(a, 1)}.(eachcol(a)) : a

Mesh(x, cells; k...) = mesh(vecs(x), vecs(cells); k...)

# sort the vertices of each (renumbered) cell by the colours `k[u]`; `false` keeps the order, `nothing` colours greedily
sorted(c, ::Bool, u) = c
sorted(c, ::Nothing, u) = sorted(c, greedy(c), :)
function sorted(c, k, u)
    q = k[u]
    all(e -> allunique(q[e]), c) || error("`colors` is not a proper vertex colouring: some cell has two vertices of equal colour")
    [e[sortperm(q[e])] for e in c]
end

# greedy vertex colouring: smallest colour not used by a vertex sharing a cell
function greedy(c)
    n = maximum(maximum, c)
    vc, k = [Int[] for _ in 1:n], zeros(Int, n)
    for (i, e) in enumerate(c), v in e
        push!(vc[v], i)
    end
    for v in 1:n
        k[v] = findfirst(∉(k[[w for i in vc[v] for w in c[i]]]), 1:n)
    end
    k
end

"""
    mesh(x, cells; ctag, facettags, cnames, fnames, colors = nothing, gen)

Constructor behind [`Mesh`](@ref), which also takes the bisection generation `gen` per cell. With `colors = false`
the vertex order within each cell is kept (no colour sort); refinement builds its meshes that way. Otherwise the
cells are sorted by the given colouring (indexed by input vertex) or, for `colors = nothing`, by a greedy colouring
computed after the renumbering.
"""
function mesh(x::AbstractVector{SVector{D,T}}, c::AbstractVector{<:SVector{N}}; ctag = zeros(length(c)), facettags = (), cnames = Dict(), fnames = Dict(),
              colors = nothing, gen = zeros(length(c))) where {D,T,N}
    # Morton key of a point in the bounding box of the used vertices, 60 bits in total
    lo, hi = (reduce((a, b) -> f.(a, b), (x[v] for e in c for v in e)) for f in (min, max))
    key(p) = (q = floor.(Int, (p - lo) ./ (hi - lo .+ 1e-300) * 2^(60 ÷ D)); sum(ntuple(b -> (q[(b - 1) % D + 1] >> ((b - 1) ÷ D) & 1) << (b - 1), Val(60))))
    p = sortperm([key(sum(x[e]) / N) for e in c])
    # vertices numbered by first use
    u, nv = Int[], zeros(Int32, length(x))
    for e in c[p], v in e
        nv[v] < 1 && (push!(u, v); nv[v] = length(u))
    end
    cs = sorted([SVector{N,Int32}(nv[e]) for e in c[p]], colors, u)
    # facets by sorted vertex keys
    F, fc, fl = sizehint!(Dict{SVector{N - 1,Int32},Int32}(), N * length(c)), SVector{2,Int32}[], SVector{2,Int8}[]
    for e in eachindex(cs), k in 1:N
        f = get!(F, sort(deleteat(cs[e], k)), length(F) + 1)
        f > length(fc) ? (push!(fc, SA[e, 0]); push!(fl, SA[k, 0])) :
        fc[f][2] > 0 ? error("non-conforming mesh: the facet with vertices $(deleteat(c[p[e]], k)) belongs to more than two cells") :
        (fc[f] += SA[0, e]; fl[f] += SA[0, k])
    end
    ft = zeros(Int32, length(fc))
    for (v, t) in facettags
        ft[get(() -> error("tagged facet $v is not a facet of the mesh"), F, sort(SVector{N - 1,Int32}(nv[collect(v)])))] = t
    end
    Mesh{D,N,float(T)}(x[u], cs, ctag[p], fc, fl, ft, cnames, fnames, colour(eachindex(cs), e -> cs[e], length(u)),
                       vcat((colour(findall(f -> (f[2] > 0) == b, fc), f -> [v for e in fc[f] if e > 0 for v in cs[e]], length(u)) for b in 0:1)...), gen[p])
end

# Greedy block colouring of the items `is`: a colour is a list of blocks of `B` consecutive items (consecutive in the
# Morton order, so spatially compact), and blocks of one colour share no vertex (item `i` touches the vertices `r(i)`).
# Threads process whole blocks, which keeps the gather and scatter of neighbouring items in cache. Each block goes into
# the least-used admissible colour, which balances the colour sizes; a new colour opens only if none is admissible.
# Per vertex the colours of its blocks so far (`u`), and per block the admissible colours (`k`). B = 64 was the best
# block size on 3D meshes of 162k–547k cells at 2–16 threads (larger blocks balance the load worse on smaller meshes).
function colour(is, r, n, B = 64)
    C, u, k = Vector{Vector{Int32}}[], [Int32[] for _ in 1:n], Bool[]
    for b in Iterators.partition(is, B)
        w = unique(v for i in b for v in r(i))
        fill!(k, true)
        foreach(v -> k[u[v]] .= false, w)
        c = 0
        for j in eachindex(C)
            k[j] && (c < 1 || length(C[j]) < length(C[c])) && (c = j)
        end
        c > 0 || (push!(C, []); push!(k, true); c = length(C))
        push!(C[c], b), foreach(v -> push!(u[v], c), w)
    end
    C
end

Base.show(io::IO, m::Mesh) = print(io, "$(typeof(m)) with $(length(m.cells)) cells and $(length(m.x)) vertices, cell tags ", m.cnames, ", facet tags ", m.fnames)

"""
    coords(m, c)

Vertex coordinates of cell `c` as an `SVector{N}` of `SVector{D}`.
"""
coords(m, c) = m.x[m.cells[c]]

"""
    facetverts(m, f)

Vertices of facet `f`: those of its first adjacent cell without the opposite vertex, in that cell's order.
"""
facetverts(m, f) = deleteat(m.cells[m.fcell[f][1]], m.floc[f][1])

mid(p) = sum(p) / length(p)

"""
    selectcells(m, sel)

Ids of the cells selected by `sel`: `nothing` (all), a cell tag number, a tag name, a predicate `x -> Bool` on the
cell centroid, or a vector of these (their union).
"""
selectcells(m, s) = select(m.cnames, s, eachindex(m.cells), m.ctag, c -> mid(coords(m, c)))

"""
    selectfacets(m, sel; boundary::Bool)

Ids of the boundary (`boundary = true`) or interior facets selected by `sel`: `nothing` (all), a facet tag number, a
tag name, a predicate `x -> Bool` on the facet midpoint, or a vector of these (their union).
"""
selectfacets(m, s; boundary::Bool) = select(m.fnames, s, findall(f -> (f[2] < 1) == boundary, m.fcell), m.ftag, f -> mid(m.x[facetverts(m, f)]))

function select(n, s, is, tags, p)
    s isa AbstractVector && return unique!(sort!(Int32[i for r in s for i in select(n, r, is, tags, p)]))
    t = get(n, s, s)
    t isa AbstractString && error("unknown tag name \"$s\"; known names: $(join(keys(n), ", "))")
    t isa Union{Nothing,Integer,Function} || error("unknown selector $(repr(s)): use nothing (all), a tag number, a tag name, a predicate x -> Bool, or a vector of these")
    Int32[i for i in is if t === nothing || (t isa Integer ? tags[i] == t : t(p(i)))]
end

"""
    cubemesh(ranges...)
    cubemesh(n...)

Reflected Kuhn triangulation of the tensor grid `ranges[1] × ranges[2] × …` into `d!` Kuhn simplices per box, for any
number of ranges `d`: each box is the Kuhn (Freudenthal) triangulation mirrored in every direction in which its
(0-based) box index is odd, the "Union Jack" pattern in 2D. With integers, the unit box `[0, 1]^d` with `n[k]`
intervals in direction `k`, e.g. `cubemesh(8, 8)`. Boundary facets are tagged `"x1-"`, `"x1+"`, `"x2-"`, … (tags 1, 2,
3, …), where `-` is the face of smallest coordinate.

Refinement is initialised with the parity colouring: the colour of a vertex is the number of its odd (0-based) grid
indices, `d+1` colours that increase by one along the Kuhn path of every cell. Bisection therefore cuts the longest edge
first, and uniform refinement reproduces Kuhn simplices only (one similarity class): `d` steps of marking all cells
halve every edge.
"""
function cubemesh(r::Vararg{AbstractVector,d}) where {d}
    n = length.(r)
    I = CartesianIndices(n)
    # simplex of the permutation q in box i, mirrored in direction j when i[j] is even (1-based, i.e. odd 0-based box
    # index): vertex k is i plus the unit vectors e_j with q[j] < k, flipped in the mirrored directions. The path then
    # starts at the box corner with all 0-based indices even, and every step makes one index odd.
    c = [SVector{d + 1,Int32}(ntuple(k -> LinearIndices(n)[i + CartesianIndex((q .< k) .⊻ iseven.(Tuple(i)))], Val(d + 1)))
         for i in CartesianIndices(n .- 1) for q in Iterators.product(ntuple(_ -> 1:d, Val(d))...) if allunique(q)]
    m = Mesh(vec([SVector(getindex.(r, Tuple(i))) for i in I]), c; colors = vec(count.(iseven, Tuple.(I))))   # number of odd 0-based indices
    for k in 1:d, s in 1:2
        m.ftag[selectfacets(m, x -> x[k] ≈ extrema(r[k])[s]; boundary = true)] .= m.fnames["x$k$("-+"[s])"] = 2k - 2 + s
    end
    m
end

cubemesh(n::Integer, r::Integer...) = cubemesh(map(k -> range(0, 1, k + 1), (n, r...))...)

"""
    submesh(mesh, cells; newboundary = 0)

Mesh of the selected `cells` of `mesh`: cell indices, a `Bool` vector, or a selector as for [`Cells`](@ref) (a cell
tag number or name, a predicate on cell centroids, or a vector of these; as in [`refine`](@ref), a vector of integers
means cell indices, not tag numbers, so select several tags by their names). Cell tags, the tags of the facets that remain
(boundary and interior) and the tag names are kept, and so is the refinement state, so refining the submesh gives the
same cells as refining `mesh` there.

Facets that were interior and become boundary facets get the facet tag `newboundary`: a tag number (default 0,
untagged) or a name, which is added to the facet names with a new tag number if it is not one already. For example,
`submesh(square, x -> !(x[1] > 0 && x[2] < 0); newboundary = "cut")` cuts an L-shape out of a square mesh.
"""
function submesh(m::Mesh, s; newboundary = 0)
    k, fn = falses(length(m.cells)), copy(m.fnames)
    k[s isa AbstractVector{<:Integer} ? s : selectcells(m, s)] .= true
    t = newboundary isa AbstractString ? get!(fn, newboundary, max(maximum(m.ftag), values(fn)...) + 1) : newboundary
    q(e) = e > 0 && k[e]
    mesh(m.x, m.cells[k]; colors = false, gen = m.gen[k], ctag = m.ctag[k], cnames = copy(m.cnames), fnames = fn,
         facettags = [facetverts(m, f) => (m.ftag[f] > 0 ? m.ftag[f] : b > 0 && q(a) != q(b) ? t : 0) for (f, (a, b)) in pairs(m.fcell) if q(a) | q(b)])
end

"""
    boundarymesh(mesh, sel = nothing)

Mesh of the boundary facets of `mesh` selected by `sel` (as for [`Boundary`](@ref): a facet tag number or name, a
predicate on facet midpoints, or a vector of these; `nothing` for the whole boundary): a mesh of topological dimension
`d - 1` in the same space `ℝ^D`. The facet tags become its cell tags, and the facet tag names its cell tag names. It has
no facet tags. It is a new mesh for refinement purposes (initialised by the [`Mesh`](@ref) constructor), not a piece of
a refinement of `mesh`.

The vertex coordinates `x` of a mesh may be changed in place, e.g. `s = boundarymesh(cubemesh(…)); s.x .= normalize.(s.x)`
projects the boundary of a cube centred at the origin onto the unit sphere.
"""
function boundarymesh(m::Mesh, s = nothing)
    f = selectfacets(m, s; boundary = true)
    Mesh(m.x, facetverts.((m,), f); ctag = m.ftag[f], cnames = copy(m.fnames))
end
