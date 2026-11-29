# Affine simplex geometry for any d ≤ D. Design: CONTRIBUTING.md.

"""
    geometry(xs::SVector{N,SVector{D,T}}) -> (; G, vol, h)

Geometry of the affine simplex with vertices `xs` (topological dimension `d = N-1 ≤ D`).

- `G::SMatrix{N,D}`: row `k` is the (tangential) gradient `∇λ_k` of the `k`-th barycentric coordinate, from
  `J = [x₂-x₁ … x_N-x₁]`, `J⁺ = (JᵀJ)⁻¹Jᵀ` (rows `∇λ_2 … ∇λ_N`) and `∇λ₁ = -Σ_{k≥2} ∇λ_k`. For `d < D` the rows lie in the
  tangent space of the cell, so `G' * u` (vertex values `u`) is the tangential (surface) gradient of a P1 function.
- `vol = √det(JᵀJ) / d!`: the `d`-dimensional measure of the cell.
- `h`: the cell diameter (longest edge).

Pure StaticArrays, allocation-free; no BLAS/LAPACK.
"""
@inline function geometry(xs)
    J = reduce(hcat, popfirst(xs)) .- xs[1]
    P = inv(J'J) * J'
    (G = [-sum(P; dims = 1); P], vol = √det(J'J) / factorial(size(J, 2)), h = diam(xs))
end

"""
    diam(xs)

Diameter of the vertex set `xs` (longest distance between two vertices), unrolled over the vertex pairs.
"""
@inline diam(xs::SVector{N}) where {N} = √maximum(ntuple(k -> ((i, j) = divrem(k - 1, N); i < j ? sum(abs2, xs[i+1] - xs[j+1]) : zero(eltype(xs[1]))), Val(N^2)))

"""
    facetgeometry(g, xs, k) -> (; n, vol, h)

Geometry of the facet of the cell with vertices `xs` and `g = geometry(xs)` that lies opposite local vertex `k`
(runtime `k` of any integer type, allocation-free):

- `n = -∇λ_k / ‖∇λ_k‖`: the outward unit normal. For `d < D` it is the co-normal, tangent to the cell.
- `vol = d · vol(cell) · ‖∇λ_k‖`: the `(d-1)`-dimensional measure of the facet (`1` for the point facets of `d = 1`).
- `h`: the facet diameter (longest facet edge; `0` for `d = 1`).

Points on the facet are `facetrule(Val(N), degree, k)`.
"""
@inline function facetgeometry(g, xs, k)
    k = Int(k)
    a = g.G[k, :]
    (n = -normalize(a), vol = (length(xs) - 1) * g.vol * norm(a), h = diam(deleteat(xs, k)))
end
