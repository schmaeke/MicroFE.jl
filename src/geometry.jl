# T2 — affine simplex geometry for any d ≤ D. Contract: DESIGN.md.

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
function geometry(xs)
    J = reduce(hcat, popfirst(xs)) .- xs[1]
    P = inv(J'J) * J'
    (G = [-sum(P; dims = 1); P], vol = √det(J'J) / factorial(size(J, 2)), h = diam(xs))
end

"""
    diam(xs)

Diameter of the vertex set `xs` (longest distance between two vertices).
"""
diam(xs) = √maximum(sum(abs2, a - b) for a in xs, b in xs)

"""
    facetgeometry(g, xs, k) -> (; n, vol, h)

Geometry of the facet of the cell with vertices `xs` and `g = geometry(xs)` that lies opposite local vertex `k`
(runtime `k`, allocation-free):

- `n = -∇λ_k / ‖∇λ_k‖`: the outward unit normal. For `d < D` it is the co-normal, tangent to the cell.
- `vol = d · vol(cell) · ‖∇λ_k‖`: the `(d-1)`-dimensional measure of the facet (`1` for the point facets of `d = 1`).
- `h`: the facet diameter (longest facet edge; `0` for `d = 1`).

Points on the facet are `facetrule(Val(N), degree, k)`.
"""
function facetgeometry(g, xs, k)
    a = g.G[k, :]
    (n = -normalize(a), vol = (length(xs) - 1) * g.vol * norm(a), h = diam(deleteat(xs, k)))
end
