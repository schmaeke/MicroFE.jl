# Element types, fields, dof numbering (CG/DG), Dirichlet sets, FE functions. Design: CONTRIBUTING.md.

# element types: P{K} with the polynomial degree K, and K = -1 for the global constants R
struct P{K} end

"""
    P0

Cellwise constant element: one dof per cell and component, located at the centroid, always discontinuous
(`Field(mesh, P0, C)`). Typical uses: cell data, error indicators, finite volumes, and P0 projections
(`assemble((w, v, _) -> q(w) * v, uh, Q) ./ assemble((v, _) -> v, Q)`). See [`Field`](@ref), [`P1`](@ref), [`R`](@ref).
"""
const P0 = P{0}()

"""
    P1

Linear Lagrange element on simplices: one dof per vertex and component, continuous (`Field(mesh, P1, C)`, the default,
with strong Dirichlet conditions through `dirichlet`) or discontinuous with one dof per cell vertex
(`Field(mesh, P1, C; dg = true)`). See [`Field`](@ref), [`P0`](@ref), [`R`](@ref).
"""
const P1 = P{1}()

"""
    R

The global constants: a field `Field(mesh, R, C)` has `C` dofs in total, the components of one constant vector on the
whole mesh. Its typical use is a Lagrange multiplier for a global constraint, e.g. a zero mean pressure in Stokes flow:
```julia
X = (u, p, λ) = (Field(m, P1, 2; dirichlet = Boundary()), Field(m, P1), Field(m, R))
A = assemble(X, X) do (u, p, λ), (v, q, μ), _
    ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u) + λ * q + μ * p
end
```
As a test function it integrates vector quantities in one sweep: `assemble((w, v, _) -> w ⋅ v, uh, Field(mesh, R, C))`
is the vector of the integrals of the `C` components of `uh`.

In forms an `R` field behaves like a `P0` field with the same value on every cell (zero gradient, `jump(λ) = 0`). Its
rows and columns in a matrix are dense, so use a few at most. It takes neither `dirichlet` nor `dg = true`, and
`interpolate!` leaves it unchanged. See [`Field`](@ref).
"""
const R = P{-1}()

"""
    Field(mesh, P1, C = 1; dg = false, dirichlet = nothing)
    Field(mesh, P0, C = 1)
    Field(mesh, R, C = 1)

A finite element field with `C` components. `P1` fields are continuous unless `dg = true`; `P0` fields are always
discontinuous (`dg` defaults to `true` for them, and `dg = false` is an error). Multi-field spaces are tuples of
fields.

`R` fields are global constants with `C` dofs (see [`R`](@ref)). Every cell has the same local dofs, so in forms
they behave like `P0` fields whose value is the same on every cell: the value is `e_c` for basis component `c`, the
gradient is zero, and on interior facets `jump(λ) = 0` and `avg(λ) = λ`. They take neither `dirichlet` nor
`dg = true`. Their row and column in a matrix are dense. They have no dof points, so [`interpolate!`](@ref) leaves them
unchanged, and [`writevtk`](@ref) writes them as field data (the `C` values).

`dirichlet` selects strong Dirichlet (fixed) dofs of continuous fields:
- `Boundary()`: all dofs on the boundary,
- `Boundary(sel)`: the dofs at the vertices of the boundary facets selected by `sel`, as in the integration domain
  [`Boundary`](@ref): a tag number or name, a predicate `x -> Bool` on the facet midpoints, or a vector of these,
- a facet tag number or name, the same as `Boundary(tag)`,
- a predicate function `x -> Bool` on the dof points (the vertices), anywhere in the mesh; note the difference to
  `Boundary(x -> …)`, which tests facet midpoints and fixes boundary dofs only,
- `selector => components` with a component index or a collection of them, e.g. `"wall" => 2` or `"wall" => (1, 3)`,
- a vector of the above (their union), e.g. `["wall", "sym" => 2, x -> x[1] ≈ 0]`.

Dof numbering: CG `P1` dof `C(v-1)+c` at vertex `v`; DG `P1` dof `C(N(e-1)+k-1)+c` for local vertex `k` of cell `e`;
`P0` dof `C(e-1)+c`; `R` dof `c`. Components are fastest, also in the local order of `X.dofs[e]`.

The concrete type `Field{K,C,DG}` depends on the values of `C` and `dg` (`K = -1` for `R`); called with constants (as is
usual), the constructor is inferred inside the calling function.
"""
struct Field{K,C,DG,L,M<:Mesh,S}
    mesh::M
    dofs::Vector{SVector{L,Int32}}
    n::Int
    fixed::Vector{Int32}
    dirichlet::S
end

@inline Field(m::Mesh, k::P, C = 1; dg = k == P0, dirichlet = nothing) = field(m, k, Val(C), Val(dg), dirichlet)

function field(m::Mesh{D,N}, ::P{K}, ::Val{C}, ::Val{G}, s) where {D,N,K,C,G}
    K == 0 && !G && throw(ArgumentError("P0 fields are always discontinuous; remove `dg = false`"))
    K < 0 && (G || s !== nothing) && throw(ArgumentError("a global constant field (R) takes neither `dirichlet` nor `dg = true`"))
    G && s !== nothing && throw(ArgumentError("strong Dirichlet conditions need a continuous field; impose them weakly (as a boundary form) on DG fields"))
    L = K < 1 ? C : N * C
    # DG: a block per cell; R: the same block on every cell; CG P1: a block per vertex (l outside the comprehension: its
    # closure captures L as a plain Int, so SVector{L} in it was type-unstable and allocated per cell)
    l = SVector{L}(1:L)
    ds = [G || K < 0 ? L * G * (e - 1) .+ l : vec(SVector{C}(1:C) .+ C * c' .- C) for (e, c) in enumerate(m.cells)]
    X = Field{K,C,G,L,typeof(m),typeof(s)}(m, ds, maximum(maximum, ds), Int32[], s)
    append!(X.fixed, unique!(sort!(fix(X, s))))
    X
end

comps(::Field{K,C}) where {K,C} = C

# field-local fixed dofs of a Dirichlet selector
fix(X, ::Nothing) = []
fix(X, s::AbstractVector) = vcat(Int32[], fix.(Ref(X), s)...)
fix(X, (s, c)::Pair) = filter(d -> (d - 1) % comps(X) + 1 in c, fix(X, s))
fix(X, s::Function) = findall(s, dofpoints(X))
# a facet selector or `Boundary(sel)` (defined in assembly.jl, after this file): dofs at the vertices of the facets
fix(X, s) = (m = X.mesh; fix(X, in(Set(m.x[boundaryverts(m, s isa Boundary ? s.sel : s)]))))

# coordinates of each dof: its vertex (P1) or the cell centroid (P0); none for R. On periodic meshes these are the vertices
# as stored and the centroids wrapped into the fundamental domain (not the unwrapped `coords`), so that a vertex has one
# point
function dofpoints(X::Field{K}) where {K}
    m = X.mesh
    p = similar(m.x, X.n)
    for (e, ds) in enumerate(X.dofs), (i, d) in pairs(ds)
        v = m.cells[e]
        p[d] = K < 1 ? centroid(m.period, m.x[v]) : m.x[v[(i - 1) ÷ comps(X) + 1]]
    end
    p
end
dofpoints(X::Field{-1}) = empty(X.mesh.x)

fields(X::Field) = (X,)
fields(X) = X
ns(X) = map(Y -> Y.n, fields(X))
ndofs(X) = (all(Y -> Y.mesh === fields(X)[1].mesh, fields(X)) || error("the fields of a tuple must live on the same mesh"); sum(ns(X)))
offsets(X) = cumsum(ns(X)) .- ns(X)

"""
    FEFunction(X[, u])

A finite element function on the field or field tuple `X` with coefficient vector `u` (zeros by default), indexed by
the global dof numbering of `X`. Passed to [`assemble`](@ref) it is evaluated at quadrature points like any other
argument.

For a field tuple, `uh[i]` is the function of field `i` alone. Its coefficients are a view into `uh.u`, so writing to
it (e.g. with [`interpolate!`](@ref)) changes `uh`.
"""
struct FEFunction{F,V}
    fields::F
    u::V
end

FEFunction(X) = FEFunction(X, zeros(ndofs(X)))

getindex(uh::FEFunction{<:Tuple}, i::Integer) = FEFunction(uh.fields[i], view(uh.u, dofrange(uh.fields, i)))

"""
    interpolate!(uh, f; dofs = all)

Nodal interpolation of `f(x)` into `uh` (`P0`: at centroids). `f` returns a scalar or `SVector` (one entry per
component); for field tuples it returns a tuple with one such value per field. Returns `uh`.

Global constant fields ([`R`](@ref)) have no dof points: their coefficients are left unchanged (in a tuple, give any
value for them, e.g. `0.0`; it is ignored). Set them directly, e.g. `uh[3].u .= 1`.

`dofs` restricts the interpolation to a collection of dofs (indices into `uh.u`); the other coefficients are left
unchanged, and `f` is evaluated only at the points of these dofs. For example,
`interpolate!(uh, g; dofs = fixeddofs(X))` sets only the Dirichlet values, as needed by [`solve!`](@ref). To
interpolate one field of a field tuple, use `interpolate!(uh[i], f)`.
"""
function interpolate!(uh::FEFunction, f; dofs = eachindex(uh.u))
    F, S = uh.fields, BitSet(dofs)
    map(fields(F), offsets(F), ntuple(identity, length(fields(F)))) do Y, o, j
        for (d, x) in enumerate(dofpoints(Y))
            o + d in S || continue
            v = f(x)
            F isa Field || v isa Tuple && length(v) == length(F) || error("interpolate!: f(x) must return a tuple of $(length(F)) values (one per field), got $(repr(v))")
            w = F isa Field ? v : v[j]
            length(w) == comps(Y) || error("interpolate!: the value of field $j must have $(comps(Y)) component(s), got $(repr(w))")
            uh.u[o + d] = w[(d - 1) % comps(Y) + 1]
        end
    end
    uh
end

"""
    evaluate(uh, points; outside = :error)
    uh(x)

Values of the finite element function `uh` at the physical `points` (a vector of points, each an `SVector` or a vector
of `D` coordinates; e.g. `eachcol(X)` for a `D × n` matrix), as a vector with one value per point: a number for a
scalar field, an `SVector` of its components for a vector field, and for a multi-field function a tuple with one such
value per field (`R` fields: their constant). `uh(x)` evaluates a single point.

Each point is located in the mesh: candidate cells are those whose bounding boxes touch the point's bucket in a uniform
grid of about one bucket per cell, and the point goes to the cell in which its least barycentric coordinate is largest,
so points on facets, edges and vertices are found (a discontinuous field takes the value of one of the cells there). The
points are processed in parallel, without heap allocations per point; each call builds the search structure, which costs
about as much as a sweep over the cells, so evaluate many points in one call rather than calling `uh(x)` in a loop. A
point outside the mesh (beyond a relative tolerance of `1e-10`) is an error, unless `outside` gives the value to return
for it (any value but a `Symbol`), e.g. `outside = NaN` or `outside = nothing`; the result is then a vector of the union
of both types. On meshes of dimension `d < D` (surfaces) the points must lie on the mesh. On periodic meshes points are
wrapped into the fundamental domain first.
"""
function evaluate(uh::FEFunction, ys; outside = :error)
    m = msh(uh)
    # cell boxes (lower and upper corner), widened by 1e-10 of the cell's diameter
    B = [(xs = coords(m, e); r = 1e-10diam(xs); (min.(xs...) .- r, max.(xs...) .+ r)) for e in eachindex(m.cells)]
    # A uniform grid of buckets over the vertices' box [a, b], about one per cell (spacing h; the extents are padded by 1 %
    # of the largest, so flat directions get few buckets), the bucket c(x) of a point (clamped to the grid, so a box that
    # contains a point touches its bucket; c(b) is the last bucket); keys G[bucket] << 32 + cell of each cell in each
    # bucket its box touches, sorted
    a, b = (reduce((p, q) -> f.(p, q), m.x) for f in (min, max))
    h = (prod(b - a .+ maximum(b - a) / 100) / length(B))^(1 / length(a))
    c(x) = CartesianIndex(Tuple(floor.(Int, clamp.((x - a) / h, 0, (b - a) / h)) .+ 1))
    G = LinearIndices(Tuple(c(b)))
    K = sort!([G[j] << 32 + e for (e, (p, q)) in pairs(B) for j in c(p):c(q)])
    OhMyThreads.tmap(ys) do z
        # among the cells of the bucket of y whose box contains y, the one where the least barycentric λ of y is largest. On
        # periodic meshes y is wrapped into the fundamental domain, the buckets and boxes of its images w are searched too (a
        # box lies around the cell's first vertex), and λ is taken in the cell unwrapped near y.
        y = image(m.period, eltype(m.x)(z))
        λ(e) = (xs = coords(m, e, y); geometry(xs).G * (y - mid(xs)) .+ 1 / length(xs))
        # a loop, not nested reductions (a maximum in a maximum), which Julia 1.13.0 does not infer here
        t = (-Inf, 1)
        for w in images(m.period, y), k in view(K, searchsorted(K, G[c(w)] << 32; by = k -> k >> 32))
            i = k % 2^32
            p, q = B[i]
            all(p .≤ w .≤ q) && (t = max(t, (minimum(λ(i)), i)))
        end
        s, e = t
        v = map((Y, o) -> at(Y, uh.u[o .+ Y.dofs[e]], λ(e)), fields(uh.fields), offsets(uh.fields))
        s < -1e-10 ? (outside isa Symbol ? error("evaluate: the point $y lies outside the mesh (pass `outside = NaN`, or another value, to return that value for such points)") : outside) :
        uh.fields isa Field ? v[1] : v
    end
end
(uh::FEFunction)(x) = only(evaluate(uh, [x]))

# value of field Y with local coefficients U at barycentrics λ (P0, R: their constant)
at(::Field{K,C,G,L}, U, λ) where {K,C,G,L} = (w = reshape(U, Size(C, L ÷ C)) * (K > 0 ? λ : SA[1.0]); C < 2 ? w[1] : w)

"""
    fixeddofs(X)

Sorted global indices of the Dirichlet-constrained dofs of the field or field tuple `X`. See also [`freedofs`](@ref).
"""
fixeddofs(X) = vcat(Int[], map((Y, o) -> Y.fixed .+ o, fields(X), offsets(X))...)

"""
    freedofs(X)

Sorted global indices of the free (not Dirichlet-constrained) dofs of the field or field tuple `X`. See also
[`fixeddofs`](@ref).
"""
freedofs(X) = setdiff(1:ndofs(X), fixeddofs(X))

"""
    dofrange(X, i)

Global dof range of field `i` of the field tuple `X`, e.g. for block preconditioners.
"""
dofrange(X, i) = offsets(X)[i] .+ (1:ns(X)[i])

Base.show(io::IO, X::Field{K,C,G}) where {K,C,G} = print(io, K < 0 ? "R" : "P$K", " field, C = $C, dg = $G, $(X.n) dofs")
