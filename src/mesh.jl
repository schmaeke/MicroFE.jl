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
    ccolors::Vector{Vector{Int32}}
    fcolors::Vector{Vector{Int32}}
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
    # Morton key of a point in the bounding box, 60 bits in total
    lo, hi = (reduce((a, b) -> f.(a, b), x) for f in (min, max))
    key(p) = (q = floor.(Int, (p - lo) ./ (hi - lo .+ 1e-300) * 2^(60 ÷ D)); sum(q[b % D + 1] >> (b ÷ D) % 2 * 2^b for b in 0:59))
    p = sortperm([key(sum(x[e]) / N) for e in c])
    # vertices numbered by first use
    u, nv = unique(v for e in c[p] for v in e), zeros(Int32, length(x))
    nv[u] = eachindex(u)
    cs = sorted([SVector{N,Int32}(nv[e]) for e in c[p]], colors, u)
    # facets by sorted vertex keys
    F, fc, fl = Dict{SVector{N - 1,Int32},Int32}(), SVector{2,Int32}[], SVector{2,Int8}[]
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

# Greedy colouring of items `is`; item `i` touches the vertices `r(i)`, and items of one colour share no vertex. Each
# item goes into the least-used admissible colour, which balances the colour sizes; a new colour opens only if none is
# admissible. In tests this needs as few colours as first-fit greedy.
function colour(is, r, n)
    C, u = Vector{Int32}[], [BitSet() for _ in 1:n]
    for i in is
        w = r(i)
        f = filter(c -> all(v -> c ∉ u[v], w), eachindex(C))
        c = isempty(f) ? (push!(C, Int32[]); length(C)) : f[argmin(length.(C[f]))]
        push!(C[c], i), foreach(v -> push!(u[v], c), w)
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

Ids of the cells selected by `sel`: `nothing` (all), a tag number, a tag name, or a predicate on the cell centroid.
"""
selectcells(m, s) = select(m.cnames, s, eachindex(m.cells), m.ctag, c -> mid(coords(m, c)))

"""
    selectfacets(m, sel; boundary::Bool)

Ids of the boundary (`boundary = true`) or interior facets selected by `sel`: `nothing` (all), a tag number, a tag
name, or a predicate on the facet midpoint.
"""
selectfacets(m, s; boundary::Bool) = select(m.fnames, s, findall(f -> (f[2] < 1) == boundary, m.fcell), m.ftag, f -> mid(m.x[facetverts(m, f)]))

function select(n, s, is, tags, p)
    t = get(n, s, s)
    t isa AbstractString && error("unknown tag name \"$s\"; known names: $(join(keys(n), ", "))")
    Int32[i for i in is if t === nothing || (t isa Integer ? tags[i] == t : t(p(i)))]
end

"""
    cubemesh(ranges...)

Kuhn (Freudenthal) triangulation of the tensor grid `ranges[1] × ranges[2] × …` into `d!` simplices per box, for any
number of ranges `d`. Boundary facets are tagged `"x1-"`, `"x1+"`, `"x2-"`, … (tags 1, 2, 3, …), where `-` is the
face of smallest coordinate. Refinement is initialised with the Kuhn vertex colouring (grid index sum mod `d+1`).
"""
function cubemesh(r::Vararg{AbstractVector,d}) where {d}
    n = length.(r)
    I = CartesianIndices(n)
    # simplex of the permutation q in box i: vertex k is i plus the unit vectors e_j with q[j] < k
    c = [SVector{d + 1,Int32}(ntuple(k -> LinearIndices(n)[i + CartesianIndex(ntuple(j -> q[j] < k, Val(d)))], Val(d + 1)))
         for i in CartesianIndices(n .- 1) for q in Iterators.product(ntuple(_ -> 1:d, Val(d))...) if allunique(q)]
    m = Mesh(vec([SVector(getindex.(r, Tuple(i))) for i in I]), c; colors = vec(sum.(Tuple.(I)) .% (d + 1)))
    for k in 1:d, s in 1:2
        m.ftag[selectfacets(m, x -> x[k] ≈ extrema(r[k])[s]; boundary = true)] .= m.fnames["x$k$("-+"[s])"] = 2k - 2 + s
    end
    m
end
