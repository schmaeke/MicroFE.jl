# Evaluated shape functions and coefficients, Zero algebra, differential and facet operators. Design: CONTRIBUTING.md.
#
# Representation: an evaluated argument is a ForwardDiff dual number with the private tag `ShapeTag` (value = function
# value, partials = gradient); vector fields are `SVector`s of such duals. Arithmetic and arbitrary Julia functions act
# on the value for free (the unused partials are dead code and get eliminated), and `∇` reads the partials, so ∇ of any
# expression of arguments (u[2], 2u + v, u * v, …) is the chain-rule gradient. `ShapeTag` is ordered outside every other
# tag, so coefficient values that are themselves duals (Jacobians w.r.t. element dofs) nest inside.

import Base: +, -, *, /, ^, adjoint, transpose, getindex, div
import LinearAlgebra: dot, cross, tr
import ForwardDiff: Dual, Partials, ≺

struct ShapeTag end
≺(::Type{ShapeTag}, ::Type) = false
≺(::Type, ::Type{ShapeTag}) = true
≺(::Type{ShapeTag}, ::Type{ShapeTag}) = false

"""
    shape(val, grad)

Evaluated argument with value `val` and gradient `grad`: a scalar with an `SVector{D}` gradient, or an `SVector{C}`
with a `C × D` gradient matrix. Entries may be `ForwardDiff.Dual`s. Behaves like its value in arithmetic; `∇`, `div`,
`ε`, `curl` give derivatives.
"""
shape(v, g::SVector) = Dual{ShapeTag}(v, Tuple(g))
shape(v::SVector, g::SMatrix) = SVector(ntuple(i -> shape(v[i], g[i, :]), length(v)))

"""
    value(r)

Plain value of an integrand result (drops the gradients carried by evaluated arguments); `Zero()` stays `Zero()`.
"""
value(r) = ForwardDiff.value(ShapeTag, r)

"""
    Zero()

Inactive field of a multi-field form. Linear operations on it give `Zero()` and sums drop it, so the compiler removes
those terms; an integrand result of `Zero()` is skipped.
"""
struct Zero end

const PlainValue = Union{Number,AbstractArray}
for f in (:*, :/, :dot, :cross)
    @eval $f(::Zero, ::Any) = Zero()
    @eval $f(::PlainValue, ::Zero) = Zero()
end
+(a::PlainValue, ::Zero) = a
+(::Zero, b) = b
-(a::PlainValue, ::Zero) = a
-(::Zero, b) = -b
for f in (:+, :-, :adjoint, :transpose, :tr, :∇, :curl, :inside, :outside)
    @eval $f(z::Zero) = z
end
getindex(z::Zero, _...) = z
# Arithmetic of evaluated arguments with each other and with plain or lower-tag duals. Products inline, so that the
# unused gradient parts are eliminated. Mixed-tag operations (a gradient term minus or plus a value term) would go
# through ForwardDiff's `-(::Partials)` and `convert(::Type{Partials}, …)`, which recurse through the same call one
# nesting level down with longer tuples: inference widens them ("bounded recursion"), and the integrand runs by
# dynamic dispatch. Promoting entry by entry and subtracting as adding the negation keep each call at one level.
for (A, B) in ((Dual{ShapeTag}, Number), (Number, Dual{ShapeTag}), (Dual{ShapeTag}, Dual{ShapeTag}))
    @eval @inline dot(a::$A, b::$B) = conj(a) * b
end
@inline Dual{ShapeTag}(v, p::Partials) = Dual{ShapeTag}(promote(v, p.values...)...)
@inline Dual{ShapeTag}(v::V, p::Partials{N,V}) where {N,V} = Dual{ShapeTag,V,N}(v, p)
@inline -(x::Dual, y::Dual{ShapeTag}) = x + -y
@inline -(x::Dual{ShapeTag}, y::Dual{ShapeTag}) = x + -y

"""
    sides(a, b)

Two-sided argument on an interior facet (`a` inside, `b` outside; either may be `Zero()`). Arithmetic on it is an
error: use [`inside`](@ref), [`outside`](@ref), [`jump`](@ref) or [`avg`](@ref). Derivatives act on both sides.
"""
struct Sides{A,B}
    a::A
    b::B
end
const sides = Sides

"""
    inside(u), outside(u)

Trace of `u` from the cell the normal points out of (`inside`) or into (`outside`) on an interior facet.
"""
inside(s::Sides) = s.a

"""
    outside(u)

See [`inside`](@ref).
"""
outside(s::Sides) = s.b

"""
    jump(u) = inside(u) - outside(u)
"""
jump(u) = inside(u) - outside(u)

"""
    avg(u) = (inside(u) + outside(u)) / 2
"""
avg(u) = (inside(u) + outside(u)) / 2

"""
    upwind(u, βn)

Upwind trace of `u` for a flux in the direction of `βn`, the normal velocity `β ⋅ n`: on interior facets `inside(u)`
where `βn > 0` (the flow leaves the inside cell) and `outside(u)` where `βn < 0` (for `βn = 0`, `avg(u)`, which a flux
`βn * upwind(u, βn)` multiplies by zero anyway). For example, the DG upwind flux for advection `β ⋅ ∇u`:
```julia
assemble((u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * jump(v), X, X; on = Interior())
```
On boundary facets the exterior trace is taken as zero, so `upwind(u, βn)` is `u` on outflow (`βn > 0`) and `0` on
inflow facets; the inflow data then goes into the right-hand side.

Write the upwind trace with `upwind` rather than a branch such as `βn > 0 ? inside(u) : outside(u)`. For a basis
argument one side is `Zero()`, so the branch returns either a number or `Zero()`; this type instability makes
assembly allocate and run many times slower. `upwind` blends both sides with the weights `(1 ± sign(βn)) / 2`, so it
is type-stable, and exact (the weights are 0 and 1).
"""
upwind(u::Sides, βn) = (s = sign(βn); (1 + s) / 2 * inside(u) + (1 - s) / 2 * outside(u))
upwind(u, βn) = upwind(Sides(u, Zero()), βn)

for f in (:∇, :div, :ε, :curl)
    @eval $f(s::Sides) = Sides($f(s.a), $f(s.b))
end
for f in (:+, :-, :*, :/, :^, :dot, :cross)
    @eval $f(::Sides, ::Any) = sidesError()
    @eval $f(::PlainValue, ::Sides) = sidesError()
end
-(::Sides) = sidesError()
sidesError() = error("A two-sided argument on an interior facet needs inside(u), outside(u), jump(u) or avg(u) before arithmetic.")

"""
    ∇(u)

Gradient of a shape function or coefficient: a vector for scalar fields, a `C × D` matrix for vector fields. Also works
for expressions of arguments, e.g. `∇(u[1])` or `∇(u * v)`.
"""
∇(u::Dual{ShapeTag}) = SVector(u.partials.values)
∇(u::SVector) = hcat(∇.(u)...)'

"""
    ε(u)

Symmetric gradient `(∇u + ∇uᵀ)/2` of a vector field.
"""
ε(u) = (g = ∇(u); (g + g') / 2)

"""
    div(u)

Divergence `tr(∇u)` of a vector field with as many components as space dimensions.
"""
div(u) = tr(∇(u))

"""
    curl(u)

Curl of a vector field (`D = 3`), or the scalar rotation (`D = 2`).
"""
curl(u) = (g = ∇(u); size(g, 1) < 3 ? g[2, 1] - g[1, 2] : SA[g[3, 2] - g[2, 3], g[1, 3] - g[3, 1], g[2, 1] - g[1, 2]])
