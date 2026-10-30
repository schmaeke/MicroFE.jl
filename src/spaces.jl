# T4 — element types, fields, dof numbering (CG/DG), Dirichlet sets, FE functions. Contract: DESIGN.md.

"""
    P0, P1

Constant and linear Lagrange elements. `P0` is always discontinuous.
"""
struct P{K} end
const P0, P1 = P{0}(), P{1}()

"""
    Field(mesh, P1, C = 1; dg = false, dirichlet = nothing)

A finite element field with `C` components. `dirichlet` selects fixed dofs: a boundary tag name or number, a predicate
on dof points, `selector => components`, or a vector of these. Multi-field spaces are tuples of fields.
"""
struct Field{K,C,DG,L,M<:Mesh}
    mesh::M
    dofs::Vector{SVector{L,Int32}}
    n::Int
    fixed::Vector{Int32}
end

"""
    FEFunction(X[, u])

A finite element function on the field or field tuple `X` with coefficient vector `u` (zeros by default). Passed to
[`assemble`](@ref) it is evaluated at quadrature points like any other argument.
"""
struct FEFunction{F,V}
    fields::F
    u::V
end

"""
    interpolate!(uh, f)

Nodal interpolation of `f(x)` into `uh` (`P0`: at centroids). For field tuples `f` returns a tuple of values.
"""
function interpolate! end

"""
    freedofs(X), fixeddofs(X)

Global indices of the free and the Dirichlet-constrained dofs of the field or field tuple `X`.
"""
function freedofs end

"""
    fixeddofs(X)

See [`freedofs`](@ref).
"""
function fixeddofs end

"""
    dofrange(X, i)

Global dof range of field `i` of the field tuple `X`, e.g. for block preconditioners.
"""
function dofrange end
