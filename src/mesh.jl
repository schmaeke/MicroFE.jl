# Mesh data, topology, coloring, ordering, Kuhn triangulation. Design: CONTRIBUTING.md.

"""
    Mesh(x, cells; ctag = zeros, facettags = [], cnames = Dict(), fnames = Dict(), colors = greedy)

Conforming mesh of `N`-vertex simplices (topological dimension `N-1`) embedded in `ℝ^D`. All data lives in flat
arrays (see `CONTRIBUTING.md`); construction computes facets, boundary tags and colorings, and renumbers vertices and
cells for locality.

- `x`: vertex coordinates, a vector of `SVector{D}` or a `D × nv` matrix.
- `cells`: cell vertices, a vector of `SVector{N}` or an `N × nc` matrix.
- `ctag`: one integer tag per cell (0 = untagged).
- `facettags`: `vertices => tag` pairs tagging boundary or interior facets (vertex order does not matter).
- `cnames`, `fnames`: physical group name → cell tag / facet tag, for selecting by name. They are separate because
  cell and facet tags are numbered independently (as in Gmsh).
- `colors`: a proper vertex coloring (one integer per vertex, distinct within every cell). The vertices of each cell
  are sorted by ascending color, which initializes bisection refinement (Diening, Gehring, Storn 2026). Defaults to a
  greedy coloring.

Cells are renumbered along a Morton (Z-order) curve through their centroids and vertices in order of first use by the
renumbered cells; vertices used by no cell are dropped. Errors are raised for non-conforming input (a facet shared by
more than two cells), for tagged facets that are not facets of the mesh and for improper colorings.

The refinement state of each cell is its vertex order, its number of bisections `gen` (0 for constructed meshes) and its
bisection path bits `path`, which [`coarsen`](@ref) needs to undo bisections.

Periodic meshes (see [`periodic`](@ref)) are tori: cells refer to the identified vertex directly, so the topology
(facets, colorings, continuous dofs, refinement and coarsening) needs no special case, and `period` holds the period
lattice: `nothing` for meshes that are not periodic, else `(; A, B, o)` with the period vectors as the columns of `A`,
the lattice coordinates `B = A⁺` (so `B * x` are the coordinates of `x` in periods) and the center `o` of the fundamental
domain. The coordinates of a cell are its vertices unwrapped to the images nearest to its
first vertex (see `coords`).
"""
struct Mesh{D,N,T,P}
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
    path::Vector{UInt64}
    period::P
end

# matrix input → vectors of static vectors; the function barrier keeps `mesh` type-stable
vecs(a) = a isa AbstractMatrix ? SVector{size(a, 1)}.(eachcol(a)) : a

Mesh(x, cells; k...) = mesh(vecs(x), vecs(cells); k...)

# sort the vertices of each (renumbered) cell by the colors `k[u]`; `false` keeps the order, `nothing` colors greedily
sorted(c, ::Bool, u) = c
sorted(c, ::Nothing, u) = sorted(c, greedy(c), :)
function sorted(c, k, u)
    q = k[u]
    all(e -> allunique(q[e]), c) || error("`colors` is not a proper vertex coloring: some cell has two vertices of equal color")
    [e[sortperm(q[e])] for e in c]
end

# Greedy vertex coloring: the smallest color not used by a vertex sharing a cell. Q[v]: the slots i = N(e - 1) + l (cell
# e, local vertex l) of vertex v, from the stable sort O of the slots by vertex (2–3× faster than collecting the
# neighbors of every vertex in a vector of its own).
function greedy(c)
    S, N = reduce(vcat, c), length(c[1])
    O = sortperm(S)
    Q = searchsorted.((S[O],), 1:maximum(S))
    k = zeros(Int, length(Q))
    for v in eachindex(Q)
        k[v] = findfirst(h -> all(i -> h ∉ k[c[fld1(O[i], N)]], Q[v]), eachindex(Q))
    end
    k
end

"""
    mesh(x, cells; ctag, facettags, cnames, fnames, colors = nothing, gen, path, period = nothing)

Constructor behind [`Mesh`](@ref), which also takes the refinement state per cell: the bisection generation `gen` and
the bisection path bits `path` (see [`coarsen`](@ref)), and the period lattice `period` of a periodic mesh. With `colors = false`
the vertex order within each cell is kept (no color sort); refinement builds its meshes that way. Otherwise the
cells are sorted by the given coloring (indexed by input vertex) or, for `colors = nothing`, by a greedy coloring
computed after the renumbering.
"""
function mesh(x::AbstractVector{SVector{D,T}}, c::AbstractVector{<:SVector{N}}; ctag = zeros(length(c)), facettags = (), cnames = Dict(), fnames = Dict(),
              colors = nothing, gen = zeros(length(c)), path = gen, period = nothing) where {D,T,N}
    # Morton key of a point in the bounding box of the used vertices, 60 bits in total (threaded over the cells)
    lo, hi = (reduce((a, b) -> f.(a, b), (x[v] for e in c for v in e)) for f in (min, max))
    key(p) = (q = floor.(Int, (p - lo) ./ (hi - lo .+ 1e-300) * 2^(60 ÷ D)); sum(ntuple(b -> (q[(b - 1) % D + 1] >> ((b - 1) ÷ D) & 1) << (b - 1), Val(60))))
    p = sortperm(OhMyThreads.tmap(e -> key(centroid(period, x[e])), Int, c))
    # vertices numbered by first use
    u, nv = Int[], zeros(Int32, length(x))
    for e in c[p], v in e
        nv[v] < 1 && (push!(u, v); nv[v] = length(u))
    end
    cs = sorted([SVector{N,Int32}(nv[e]) for e in c[p]], colors, u)
    # Facets: adjacent cells and local indices (fc, fl), numbered in the order of their first slot o = N(e - 1) + k (cell e,
    # local vertex k opposite). Slots are keyed by the sorted vertices of their facet (K), bucketed by the least vertex with a
    # counting sort (bucket a: S[b[a+1]+1:b[a+2]], slots ascending) and matched within the buckets (threaded): z[o] is the
    # first slot with the key of o (0: o itself; -1 if there are two earlier ones, a third cell at a facet, which is an
    # error); F: slot → facet. No hashing: 3–4× faster than a `Dict` of the keys.
    K = [sort(deleteat(e, k)) for k in 1:N, e in cs]
    b, S = zeros(Int, length(u) + 3), zeros(Int32, length(K))
    z = zero(S)
    foreach(k -> b[k[1]+3] += 1, K)
    cumsum!(b, b)
    foreach(o -> S[b[K[o][1]+2] += 1] = o, eachindex(K))
    OhMyThreads.tforeach(eachindex(u)) do a
        r = b[a+1]+1:b[a+2]
        for i in r, j in first(r):i-1
            K[S[j]] == K[S[i]] && (z[S[i]] = z[S[i]] == 0 ? S[j] : -1)
        end
    end
    (o = findfirst(<(0), z)) === nothing || error("non-conforming mesh: the facet with vertices $(u[K[o]]) belongs to more than two cells")
    F, fc, fl = zero(z), SVector{2,Int32}[], SVector{2,Int8}[]
    for (o, y) in pairs(z)
        e, k = fldmod1(o, N)
        y < 1 ? (push!(fc, SA[e, 0]); push!(fl, SA[k, 0]); F[o] = length(fc)) : (f = F[o] = F[y]; fc[f] += SA[0, e]; fl[f] += SA[0, k])
    end
    # tagged facets, found by their keys in the bucket of their least vertex
    ft = zeros(Int32, length(fc))
    for (v, t) in facettags
        k, g = sort(SVector{N - 1,Int32}(nv[collect(v)])), 0
        for o in view(S, b[k[1]+1]+1:b[k[1]+2])
            K[o] == k && (g = F[o])
        end
        ft[g > 0 ? g : error("tagged facet $v is not a facet of the mesh")] = t
    end
    Mesh{D,N,float(T),typeof(period)}(x[u], cs, ctag[p], fc, fl, ft, cnames, fnames, color(cs, eachindex(cs)),
                                      vcat((color(cs, findall(f -> (f[2] > 0) == b, fc), fc) for b in 0:1)...), gen[p], path[p], period)
end

# Greedy block coloring of the items `is`: a color is a list of blocks of 64 consecutive items (consecutive in the Morton
# order, so spatially compact), and blocks of one color share no vertex of the cells `cs[L[i]]` of their items `i`
# (cells: L = is, an integer iterates as itself; facets: L = fc, 0 on the boundary). Threads process whole blocks, which
# keeps the gather and scatter of neighboring items in cache. Each block goes into the least-used admissible color (the
# first on ties), which balances the color sizes; a new color opens only if none is admissible. The vertices of each
# block (W) are found first (threaded, with one marker array s per chunk of blocks); then, per vertex, the colors of its
# blocks so far are kept as linked lists (head H, entries Y with next Z), and the colors that the vertices of block t
# exclude are marked with t in f. 64 was the best block size on 3D meshes of 162k–547k cells at 2–16 threads (larger
# blocks balance the load worse on smaller meshes).
function color(cs, is, L = is)
    n = maximum(maximum, cs)
    C, H, f, Y, Z, P = Vector{Vector{Int32}}[], zeros(Int32, n), Int[], Int32[], Int32[], collect(Iterators.partition(is, 64))
    W = reduce(vcat, OhMyThreads.tmap(Vector{Vector{Int32}}, collect(OhMyThreads.chunks(eachindex(P); n = Threads.nthreads()))) do B
        s = zeros(Int, n)
        map(B) do t
            w = Int32[]
            for i in P[t], e in L[i]
                e > 0 && for v in cs[e]
                    s[v] == t || (s[v] = t; push!(w, v))
                end
            end
            w
        end
    end; init = Vector{Int32}[])
    for (t, w) in pairs(W)
        for v in w
            y = H[v]
            while y > 0
                f[Y[y]], y = t, Z[y]
            end
        end
        k = filter(i -> f[i] < t, eachindex(C))
        j = isempty(k) ? (push!(C, []); push!(f, 0); length(C)) : argmin(i -> length(C[i]), k)
        push!(C[j], P[t])
        for v in w
            push!(Y, j), push!(Z, H[v])
            H[v] = length(Y)
        end
    end
    C
end

Base.show(io::IO, m::Mesh) = print(io, "$(typeof(m)) with $(length(m.cells)) cells and $(length(m.x)) vertices, cell tags ", m.cnames, ", facet tags ", m.fnames)

"""
    coords(m, c[, z])

Vertex coordinates of cell `c` as an `SVector{N}` of `SVector{D}`. On periodic meshes these are the images of the
vertices nearest to `z`, by default to the cell's first vertex (the cell as it lies in space, also across the periodic
boundary); this is the only place where cell coordinates are gathered.
"""
coords(m, c, z...) = unwrap(m.period, m.x[m.cells[c]], z...)

# Periodic geometry, with the period lattice P = (; A, B, o) of a periodic mesh (see `Mesh`), or `nothing` (then every
# point is its own only image):
# - image(P, y, z): the image y - A k of the point y nearest to z, k = round(B (y - z)) the integer vector nearest to the
#   lattice coordinates of y - z. By default z is the center o of the fundamental domain: image(P, y) wraps y into it.
# - unwrap(P, xs, z): the points xs (the vertices of a cell or facet) as their images nearest to z, by default to xs[1].
# - centroid(P, xs): the centroid of the points xs unwrapped, wrapped into the fundamental domain.
# - images(P, y): the 3ᵏ points y + A s, s ∈ {-1, 0, 1}ᵏ (k periods), which `evaluate` searches for a wrapped point.
image(::Nothing, y, z = nothing) = y
image(P, y, z = P.o) = y - P.A * round.(P.B * (y - z))
unwrap(P, xs, z = xs[1]) = map(y -> image(P, y, z), xs)
centroid(P, xs) = image(P, mid(unwrap(P, xs)))
images(::Nothing, y) = (y,)
images(P, y) = (y + P.A * SVector(s) for s in Iterators.product(ntuple(_ -> -1:1, Val(size(P.A, 2)))...))

"""
    facetverts(m, f)

Vertices of facet `f`: those of its first adjacent cell without the opposite vertex, in that cell's order.
"""
facetverts(m, f) = deleteat(m.cells[m.fcell[f][1]], m.floc[f][1])

# the vertices of the boundary facets selected by `sel` (see `selectfacets`)
boundaryverts(m, s) = unique(v for f in selectfacets(m, s; boundary = true) for v in facetverts(m, f))

mid(p) = sum(p) / length(p)

"""
    selectcells(m, sel)

Ids of the cells selected by `sel`: `nothing` (all), a cell tag number, a tag name, a predicate `x -> Bool` on the
cell centroid, or a vector of these (their union). On periodic meshes centroids and facet midpoints are wrapped into the
fundamental domain.
"""
selectcells(m, s) = select(m.cnames, s, eachindex(m.cells), m.ctag, c -> centroid(m.period, coords(m, c)))

"""
    selectfacets(m, sel; boundary::Bool)

Ids of the boundary (`boundary = true`) or interior facets selected by `sel`: `nothing` (all), a facet tag number, a
tag name, a predicate `x -> Bool` on the facet midpoint, or a vector of these (their union).
"""
selectfacets(m, s; boundary::Bool) = select(m.fnames, s, findall(f -> (f[2] < 1) == boundary, m.fcell), m.ftag, f -> centroid(m.period, m.x[facetverts(m, f)]))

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

Refinement is initialized with the parity coloring: the color of a vertex is the number of its odd (0-based) grid
indices, `d+1` colors that increase by one along the Kuhn path of every cell. Bisection therefore always cuts a
longest edge, and uniform refinement gives one similarity class per step, `d` classes in all: `d` steps of marking all
cells halve every edge and give Kuhn simplices again.

`periodic` lists the directions `k` in which the mesh is periodic, e.g. `cubemesh(16, 16; periodic = (1, 2))` for a
torus: [`periodic`](@ref) identifies the faces `"xk-"` and `"xk+"`, which become interior facets tagged `"xk-"`. Every
periodic direction needs at least 3 intervals (cells must span less than half a period). The parity coloring is kept if
every periodic direction has an even number of intervals; otherwise the mesh is colored greedily (with worse shapes
under refinement).
"""
function cubemesh(r::Vararg{AbstractVector,d}; periodic = ()) where {d}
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
    # identify the faces "xk-" and "xk+" (tags 2k - 1 and 2k); the parity coloring is periodic for an even number of
    # intervals, and then the vertex order of the cells is kept
    isempty(periodic) ? m : MicroFE.periodic(m, (2k - 1 => 2k for k in periodic)...; colors = all(k -> isodd(n[k]), periodic) ? false : nothing)
end

cubemesh(n::Integer, r::Integer...; k...) = cubemesh(map(k -> range(0, 1, k + 1), (n, r...))...; k...)

"""
    periodic(mesh, pairs...; colors = nothing)

The periodic mesh (a torus in the paired directions) made from `mesh` by identifying, for each pair `a => b`, the
vertices of the boundary facets selected by `b` with those of `a`. The translation between the two sides is found
automatically (the difference of their vertex centroids), and their vertices must match one to one under it, as in
meshes made periodic in Gmsh with `Periodic Curve` or `Periodic Surface`: every vertex of side `b` must have a partner on
side `a` within `1e-6` of the period length (so coordinate noise from the CAD kernel does not matter). The partner is
the nearest vertex of side `a`, found in a k-d tree, so the vertices of a side may be arbitrarily close to each other,
and matching takes `O(n log n)` time for `n` vertices per side. `a` and `b` are facet selectors as in
[`Boundary`](@ref): tag names or numbers, predicates on facet midpoints, or vectors of these. For example
```julia
mesh = periodic(readmesh("channel.msh"), "inlet" => "outlet")
mesh = periodic(cubemesh(16, 16), "x1-" => "x1+", "x2-" => "x2+")   # as cubemesh(16, 16; periodic = (1, 2))
```
Cells refer to the identified vertex (the one of side `a`) directly, so all topology is that of the torus: the facets of
the two sides become ordinary **interior** facets, tagged with the tag of side `a` (those of side `b` lose theirs), and
`Interior()`, `jump`, `avg` and `upwind` work across them, e.g. for DG fluxes; continuous fields share their dofs there;
refinement and coarsening stay conforming across them. Geometry unwraps every cell to the images of its vertices
nearest to its first vertex (see [`Mesh`](@ref)), so integrands see each cell as it lies in space; the point `x` they get
may lie outside the fundamental domain by less than a cell, so data must be periodic. Selectors test centroids and facet
midpoints wrapped into the fundamental domain, new vertices of refinement are wrapped into it, and `writevtk` writes the
unwrapped cells. `Boundary` selects the remaining boundary only.

`mesh` must be fine enough: every cell must span less than half a period along each period vector, so at least 3 cells
are needed across every period; otherwise an error is raised. The result is a new mesh for refinement purposes (as from
[`Mesh`](@ref); make a mesh periodic before refining it): the bisection order is initialized by `colors` as in `Mesh`
(default greedy; `false` keeps the vertex order of the cells, which must then be consistent on identified vertices).
Vertices and cells are renumbered.
"""
function periodic(m::Mesh, ps::Pair...; colors = nothing)
    x = m.x
    ft = copy(m.ftag)
    # union-find over the vertices: r[i] links vertex i toward the representative g(i) of its class
    r = Int32.(eachindex(x))
    function g(i)
        while r[i] != i
            i = r[i]
        end
        i
    end
    tc = map(ps) do (a, b)
        # 1. The two sides: the vertices U and V of the boundary facets selected by a and b, and the translation t from side a
        #    to side b, the difference of their centroids. The facets of side b will coincide with those of side a, and lose
        #    their tags.
        U, V = boundaryverts(m, a), boundaryverts(m, b)
        ft[selectfacets(m, b; boundary = true)] .= 0
        length(U) == length(V) > 0 || error("periodic: the paired boundary parts must have the same (nonzero) number of vertices")
        t = mid(x[V]) - mid(x[U])
        δ = 1e-6norm(t)
        # 2. Matching: the partner of a vertex v ∈ V is the vertex u ∈ U nearest to x[v] - t, found in a k-d tree of side a
        #    (O(n log n) in all), and must lie within δ of it (so coordinate noise well below δ does not matter, while the
        #    vertices of a side may be arbitrarily close). The classes of v and u merge.
        T = NearestNeighbors.KDTree(x[U])
        for v in V
            i, d = NearestNeighbors.nn(T, x[v] - t)
            d ≤ δ || error("periodic: the vertex $(x[v]) has no partner on the other side; the paired boundary parts must match by a translation")
            r[g(v)] = g(U[i])
        end
        t, mid(x[U]) + t / 2
    end
    # 3. The period lattice: the translations t as the columns of A, the lattice coordinates B = A⁺ (B * x: x in periods),
    #    and the center o of the fundamental domain, whose k-th lattice coordinate is that of the midpoint of pair k (the
    #    centroid of both sides).
    A = reduce(hcat, first.(tc))
    B = pinv(A)
    o = A * diag(B * reduce(hcat, last.(tc)))
    # 4. Every cell must span less than half a period in each lattice coordinate, so that `coords` can unwrap it.
    maximum(norm(B * (y - z), Inf) for e in m.cells for y in x[e] for z in x[e]) < 0.5 ||
        error("periodic: the mesh is too coarse for this periodicity: some cell spans half a period or more (at least 3 cells are needed across every period)")
    # 5. The torus: the cells and the tagged facets on the representatives of their vertices.
    Mesh(x, [g.(e) for e in m.cells]; colors, period = (; A, B, o), m.ctag, m.cnames, m.fnames, facettags = [g.(facetverts(m, f)) => t for (f, t) in pairs(ft) if t > 0])
end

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
    k, fn, (nb, ft) = marks(m, s), copy(m.fnames), nbft(m)
    t = newboundary isa AbstractString ? get!(fn, newboundary, max(maximum(m.ftag), values(fn)...) + 1) : newboundary
    # facets to a removed cell get the tag t unless tagged
    derived(m, m.x, state(m, map.((a, b) -> a + (a < 1 && b > 0 && !k[b]) * t, ft, nb))[k], fn)[1]
end

# the cells of m marked by indices, a `Bool` vector or a selector (see `selectcells`), as a `BitVector`
function marks(m, s)
    k = falses(length(m.cells))
    k[s isa AbstractVector{<:Integer} ? s : selectcells(m, s)] .= true
    k
end

# per cell e and local vertex i: the neighbor across, and the tag of, the facet opposite i
function nbft(m)
    nb = zero.(m.cells)
    ft = copy(nb)
    for (f, l, t) in zip(m.fcell, m.floc, m.ftag), (e, n, i) in zip(f, reverse(f), l)
        e > 0 && (nb[e] = setindex(nb[e], n, i); ft[e] = setindex(ft[e], t, i))
    end
    nb, ft
end

# the cells of m as state tuples for `derived`, with the facet tags ft[e][i] of each cell
state(m, ft = nbft(m)[2]) = collect(zip(m.cells, m.gen, m.path, ft, Int32.(eachindex(m.cells))))

# The mesh made by refine, coarsen or submesh from m: one cell per t[e] = (vertices, gen, path, tags of the facets opposite
# each vertex, origin), on the vertices x, keeping the vertex order. Returns it and the origins renumbered with it; each
# cell gets the cell tag of (the first entry of) its origin.
function derived(m, x, t, fn = m.fnames)
    n = mesh(x, first.(t); colors = false, gen = getindex.(t, 2), path = getindex.(t, 3), ctag = eachindex(t), cnames = copy(m.cnames), fnames = copy(fn), m.period,
             facettags = [deleteat(v, i) => s[i] for (v, _, _, s) in t for i in eachindex(s) if s[i] > 0])
    o = last.(t)[n.ctag]
    n.ctag .= m.ctag[first.(o)]
    n, o
end

"""
    boundarymesh(mesh, sel = nothing)

Mesh of the boundary facets of `mesh` selected by `sel` (as for [`Boundary`](@ref): a facet tag number or name, a
predicate on facet midpoints, or a vector of these; `nothing` for the whole boundary): a mesh of topological dimension
`d - 1` in the same space `ℝ^D`. The facet tags become its cell tags, and the facet tag names its cell tag names. It has
no facet tags. It is a new mesh for refinement purposes (initialized by the [`Mesh`](@ref) constructor), not a piece of
a refinement of `mesh`.

The vertex coordinates `x` of a mesh may be changed in place, e.g. `s = boundarymesh(cubemesh(…)); s.x .= normalize.(s.x)`
projects the boundary of a cube centerd at the origin onto the unit sphere. The boundary of a [`periodic`](@ref) mesh is
periodic where the mesh is (e.g. the walls of a channel periodic along it).
"""
function boundarymesh(m::Mesh, s = nothing)
    f = selectfacets(m, s; boundary = true)
    Mesh(m.x, facetverts.((m,), f); ctag = m.ftag[f], cnames = copy(m.fnames), m.period)
end

"""
    slice(mesh, k => c) -> (section, map)
    slice(mesh, φ) -> (section, map)

The section of `mesh` by the hyperplane `x[k] = c`, or by the zero level set of a function `φ(x)`: a mesh of dimension
`d - 1`, e.g. the solution of a space-time problem at one instant. [`transfer`](@ref) restricts finite element functions
to it exactly, so it serves for output (also of meshes of dimension 4, which [`writevtk`](@ref) cannot write),
evaluation and integrals over the section. For a 3d+t space-time mesh with time `x[4]`:
```julia
for (i, t) in enumerate(range(0, 1, 51))
    s, r = slice(mesh, 4 => t)
    writevtk("u_" * lpad(i, 2, '0'), s; u = transfer(uh, r), TimeValue = FEFunction(Field(s, R), [t]))
end
```
ParaView reads `u_01.vtu`, `u_02.vtu`, … as a time series, with the times from the global constant field `TimeValue`
(without it, the times are the file numbers).

- `k => c`: the section lies in the other coordinates (coordinate `k` dropped, as when indexing an array with a
  number): a 3D mesh in `ℝ³` for the 3d+t example, a 2D mesh in `ℝ²` for `slice(mesh, 3 => t)` in 2d+t. For several
  hyperplanes, slice the section again (its coordinates are numbered without `k`) and transfer again.
- `φ`: the zero level set of the linear interpolant of `φ` on each cell, which is exactly `φ = 0` for affine `φ`, e.g.
  an oblique plane `x -> n ⋅ x - c`. The section stays in `ℝ^D` (a surface in 3D, like [`boundarymesh`](@ref)).

Each cell is cut exactly: the section of a cell is a product of two simplices (its vertices on either side). Sections
that are not simplices (quadrilaterals in 3D, triangular prisms in 4D) are split into simplices without new vertices,
consistently between neighbors, so the section is a conforming mesh (a wireframe view shows these extra edges); vertices
within rounding (`1e-12` of the largest `|φ|`) of the level set lie on it. Facets in the level set are taken from the
cell on the side `φ < 0` (boundary facets from their cell), cells that touch it in less than a facet contribute nothing,
and an empty section is an error. Cell tags and their names are kept, facet tags are not. Sections of a
[`periodic`](@ref) mesh are periodic: for `k => c` the period vectors must lie in the hyperplane (`A[k, :] = 0`, checked),
and `φ` must be periodic.

With `map`, [`transfer`](@ref) restricts `P1` fields (continuous or not) as the linear function of the cell cut, and
copies `P0` and `R` fields. Discontinuous fields take the values of the cell on the side `φ < 0` on facets in the level
set, e.g. the left limit `u(t⁻)` of a discontinuous-in-time solution at a time level. The restricted fields have no
Dirichlet conditions. `map.parent` is the cell cut for each cell of the section.
"""
# The section by the zero level set of the vertex values f (snapped to 0 within rounding); for k => c the points drop
# coordinate k (π), `transfer` inserts it again (`lift`), and the period lattice drops it. Per cell (vertices v, values z):
# u holds the h vertices A (z ≥ 0), then the vertices B (z < 0), each sorted by number. The section is Δ_A × Δ_B, split by
# the staircase triangulation (monotone lattice paths through A × B; the bits of b are the steps in A, i the position in
# A), on which neighbors agree. Points are keyed by edge; a vertex on the level set keys as itself, and degenerate
# simplices are dropped. Facets on the level set are found in the cell on the side z < 0 (A the facet, B the opposite
# vertex); a cell above a boundary facet on it takes that role (z flipped), as it has no neighbor below. Everything per
# cell is static (no heap allocation for cells that are not cut, and only the Dict and the outputs otherwise).
function slice(m::Mesh{D,N}, φ::F) where {D,N,F}
    N > 2 || error("slice: the mesh must have dimension d ≥ 2")
    (k, c), P, a = φ isa Pair ? φ : (0, 0), m.period, φ isa Pair
    a && P !== nothing && !iszero(P.A[k, :]) && error("slice: the period vectors of a periodic mesh must lie in the hyperplane x[$k] = $c")
    j = 1:D .!= k
    π(x) = φ isa Pair ? deleteat(x, k) : x
    g = a ? getindex.(m.x, k) .- c : φ.(m.x)
    f = g .* (abs.(g) .> 1e-12maximum(abs, g))
    K, y, t, nb = Dict{NTuple{2,Int32},Int32}(), π.(m.x[1:0]), Tuple{SVector{N - 1,Int32},Int32}[], nbft(m)[1]
    Q(a, b) = get!(K, (a, f[a] == 0 ? a : b)) do
        push!(y, π(image(P, (f[b] * m.x[a] - f[a] * image(P, m.x[b], m.x[a])) / (f[b] - f[a]))))
        length(y)
    end
    for (e, v) in pairs(m.cells)
        z = count(iszero, f[v]) == N - 1 && nb[e][argmax(abs.(f[v]))] < 1 ? -abs.(f[v]) : f[v]
        h, u = count(≥(0), z), v[sortperm(SVector{N}(1:N); by = l -> (z[l] < 0, v[l]))]
        0 < h < N && for b in 0:2^(N - 2)-1
            count_ones(b) == h - 1 && (w = SVector(ntuple(l -> (i = 1 + count_ones(b & (1 << (l - 1) - 1)); Q(u[i], u[h+l+1-i])), Val(N - 1))); allunique(w) && push!(t, (w, e)))
        end
    end
    isempty(t) && error("slice: the section is empty")
    n = Mesh(y, first.(t); ctag = last.(t), cnames = copy(m.cnames), period = a && P !== nothing ? (; A = P.A[j, :], B = P.B[:, j], o = P.o[j]) : P)
    p = copy(n.ctag)
    n.ctag .= m.ctag[p]
    n, (; mesh = n, parent = p, lift = y -> φ isa Pair ? insert(y, k, c) : y)
end
