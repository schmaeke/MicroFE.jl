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
- a facet tag number or name: all dofs at the vertices of the boundary facets with that tag,
- a predicate function `x -> Bool` on the dof points (the vertices),
- `selector => components` with a component index or a collection of them, e.g. `"wall" => 2` or `"wall" => (1, 3)`,
- a vector of the above, e.g. `["wall", "sym" => 2, x -> x[1] ≈ 0]`.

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
fix(X, s) = fix(X, in(Set(X.mesh.x[v] for f in selectfacets(X.mesh, s; boundary = true) for v in facetverts(X.mesh, f))))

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
ndofs(X) = sum(ns(X))
offsets(X) = cumsum(ns(X)) .- ns(X)

"""
    FEFunction(X[, u])

A finite element function on the field or field tuple `X` with coefficient vector `u` (zeros by default), indexed by
the global dof numbering of `X`. Passed to [`assemble`](@ref) it is evaluated at quadrature points like any other
argument.
"""
struct FEFunction{F,V}
    fields::F
    u::V
end

FEFunction(X) = FEFunction(X, zeros(ndofs(X)))

"""
    interpolate!(uh, f)

Nodal interpolation of `f(x)` into `uh` (`P0`: at centroids). `f` returns a scalar or `SVector` (one entry per
component); for field tuples it returns a tuple with one such value per field. Returns `uh`.
"""
function interpolate!(uh::FEFunction, f)
    F = uh.fields
    map(fields(F), offsets(F), ntuple(identity, length(fields(F)))) do Y, o, j
        for (d, x) in enumerate(dofpoints(Y))
            uh.u[o + d] = (F isa Field ? f(x) : f(x)[j])[(d - 1) % comps(Y) + 1]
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
