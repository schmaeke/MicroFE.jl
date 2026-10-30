# T4 — element types, fields, dof numbering (CG/DG), Dirichlet sets, FE functions. Contract: DESIGN.md.

"""
    P0, P1

Constant and linear Lagrange elements. `P0` is always discontinuous.
"""
struct P{K} end
const P0, P1 = P{0}(), P{1}()

"""
    Field(mesh, P1, C = 1; dg = false, dirichlet = nothing)
    Field(mesh, P0, C = 1)

A finite element field with `C` components. `P1` fields are continuous unless `dg = true`; `P0` fields are always
discontinuous (`dg` defaults to `true` for them, and `dg = false` is an error). Multi-field spaces are tuples of
fields.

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
`P0` dof `C(e-1)+c`. Components are fastest, also in the local order of `X.dofs[e]`.

The concrete type `Field{K,C,DG}` depends on the values of `C` and `dg`; called with constants (as is usual), the
constructor is inferred inside the calling function.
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
    K < 1 && !G && throw(ArgumentError("P0 fields are always discontinuous; remove `dg = false`"))
    G && s !== nothing && throw(ArgumentError("strong Dirichlet conditions need a continuous field; impose them weakly (as a boundary form) on DG fields"))
    L = K < 1 ? C : N * C
    ds = [G ? L * (e - 1) .+ SVector{L}(1:L) : vec(SVector{C}(1:C) .+ C * c' .- C) for (e, c) in enumerate(m.cells)]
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
fix(X, s) = (m = X.mesh; fix(X, in(Set(m.x[v] for f in selectfacets(m, s isa Boundary ? s.sel : s; boundary = true) for v in facetverts(m, f)))))

# coordinates of each dof: its vertex (P1) or the cell centroid (P0)
function dofpoints(X::Field{K}) where {K}
    p = similar(X.mesh.x, X.n)
    for (e, ds) in enumerate(X.dofs), (i, d) in pairs(ds)
        xs = coords(X.mesh, e)
        p[d] = K < 1 ? mid(xs) : xs[(i - 1) ÷ comps(X) + 1]
    end
    p
end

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

Base.show(io::IO, X::Field{K,C,G}) where {K,C,G} = print(io, "P$K field, C = $C, dg = $G, $(X.n) dofs")
