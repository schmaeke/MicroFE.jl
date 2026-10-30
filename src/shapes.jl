# T3 — evaluated shape functions and coefficients, Zero algebra, differential and facet operators. Contract: DESIGN.md.

"""
    ∇(u)

Gradient of a shape function or coefficient: a vector for scalar fields, a `C × D` matrix for vector fields.
"""
function ∇ end

"""
    ε(u)

Symmetric gradient `(∇u + ∇uᵀ)/2` of a vector field.
"""
function ε end

"""
    curl(u)

Curl of a vector field (`D = 3`), or the scalar rotation (`D = 2`).
"""
function curl end

"""
    inside(u), outside(u)

Trace of `u` from the cell the normal points out of (`inside`) or into (`outside`) on an interior facet.
"""
function inside end

"""
    outside(u)

See [`inside`](@ref).
"""
function outside end

"""
    jump(u) = inside(u) - outside(u)
"""
function jump end

"""
    avg(u) = (inside(u) + outside(u)) / 2
"""
function avg end
