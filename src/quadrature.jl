# T2 — barycentric quadrature rules on simplices of any dimension, all with positive weights: the centroid, an N-point rule
# for degree 2 and conical Gauss–Jacobi products (FastGaussQuadrature) otherwise. Contract: DESIGN.md.

# Conical (Stroud/Duffy) product rule with n points per direction on the simplex with N vertices, exact for degree 2n-1:
# the N-vertex rule from the (N-1)-vertex one by λ = ((1-t)μ, t), t = (1+x)/2 for the Gauss–Jacobi(N-2, 0) points x.
function cone(N, n)
    N < 2 && return [[1.0]], [1.0]
    x, w = FastGaussQuadrature.gaussjacobi(n, N - 2.0, 0.0)
    μs, v = cone(N - 1, n)
    [[μ - t * μ; t] for t in x / 2 .+ 0.5 for μ in μs], kron(w, v) / sum(w)
end

"""
    rule(Val(N), degree) -> (λs::SVector{Q,SVector{N,Float64}}, ws::SVector{Q,Float64})

Quadrature rule on the simplex with `N` vertices (dimension `d = N-1`), exact for polynomials of total degree `degree`.
Points `λs` are barycentric coordinates, and the weights `ws` sum to 1 (multiply by the cell volume).

The rule is a compile-time constant: `degree` may be an `Int` (type-stable when it is a compile-time constant) or a
`Val`. All weights are positive and all points interior. Degrees 0 and 1 use the centroid. Degree 2 uses the positive
`N`-point rule with points `a + c e_k`, `a = (1 - c) / N`, `c = 1/√(N+1)`, i.e. `(d+2-√(d+2)) / ((d+1)(d+2))` (Gauss
points for `d = 1`). Higher degrees use the conical (Stroud/Duffy) product of `n = degree ÷ 2 + 1` Gauss–Jacobi points per
direction, `n^d` points (Gauss–Legendre for `d = 1`). Conical rules are not symmetric (the last vertex is the collapsed
one); on interior facets assembly maps the points of the inside cell to the outside one, so this does not matter.
"""
@generated function rule(::Val{N}, ::Val{p}) where {N,p}
    c = 1 / √(N + 1)
    s = p < 2 ? ([fill(1 / N, N)], [1.0]) : p == 2 ? (eachcol((1 - c) / N .+ c * I(N)), fill(1 / N, N)) : cone(N, p ÷ 2 + 1)
    SVector(Tuple(SVector{N}.(s[1]))), SVector(s[2]...)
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
