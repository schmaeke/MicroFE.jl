# T2 — barycentric quadrature rules on simplices of any dimension (GrundmannMoeller). Contract: DESIGN.md.

"""
    rule(Val(N), degree) -> (λs::SVector{Q,SVector{N,Float64}}, ws::SVector{Q,Float64})

Quadrature rule on the simplex with `N` vertices (dimension `d = N-1`), exact for polynomials of total degree `degree`.
Points `λs` are barycentric coordinates, and the weights `ws` sum to 1 (multiply by the cell volume).

The rule is a compile-time constant: `degree` may be an `Int` (type-stable when it is a compile-time constant) or a
`Val`. Degrees 0 and 1 use the centroid. Degree 2 uses the positive `N`-point rule with points `a + c e_k`,
`a = (1 - c) / N`, `c = 1/√(N+1)`, i.e. `(d+2-√(d+2)) / ((d+1)(d+2))` (Gauss points for `d = 1`). Higher degrees use Grundmann–Möller rules of the next
odd degree, which have negative weights.
"""
@generated function rule(::Val{N}, ::Val{p}) where {N,p}
    c = 1 / √(N + 1)
    s = p == 2 ? (points = eachcol((1 - c) / N .+ c * I(N)), weights = fill(1 / N, N)) :
        GrundmannMoeller.grundmann_moeller(Float64, Val(N - 1), p | 1)
    SVector(Tuple(SVector{N}.(s.points))), SVector(s.weights...)
end
rule(n, p) = rule(n, Val(p))

"""
    facetrule(Val(N), degree, k) -> (λs, ws)

`rule(Val(N-1), degree)` on the facet opposite local vertex `k` of an `N`-vertex cell, lifted to the cell's barycentric
coordinates by inserting a zero at index `k` (runtime `k`, allocation-free). Weights sum to 1; multiply by the facet
measure from [`facetgeometry`](@ref).

Points are ordered by the facet's vertex order in this cell. On interior facets the other cell sees the facet vertices
in a different order, so its barycentrics must be permuted accordingly (or recomputed from the physical point).
"""
@inline function facetrule(::Val{N}, p, k) where N
    λs, ws = rule(Val(N - 1), p)
    map(λ -> insert(λ, k, 0.0), λs), ws
end
