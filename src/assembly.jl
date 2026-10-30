# T5/T6 — sparsity, threaded assembly of 0/1/2-forms on cells and facets, linearization. Contract: DESIGN.md.

"""
    Cells(sel = nothing), Interior(), Boundary(sel = nothing)

Integration domains. `sel` restricts to a tag number, a tag name, or a predicate on cell centroids / facet midpoints.
"""
struct Cells{S}
    sel::S
end
struct Interior{S}
    sel::S
end
struct Boundary{S}
    sel::S
end
Cells() = Cells(nothing)
Interior() = Interior(nothing)
Boundary() = Boundary(nothing)

"""
    assemble(f, args...; on = Cells(), degree)

Integrate `f(args..., p)` over the domain `on`. `Field` arguments (or tuples) are basis arguments, `FEFunction`
arguments are evaluated coefficients; zero, one or two basis arguments give a scalar, a vector or a sparse matrix
(trial first, rows are test dofs). `p` is `(; x, h, cell, tag)` on cells and `(; x, h, n, facet, tag)` on facets.

`f` runs inside threaded loops and must not call BLAS or other multithreaded code.
"""
function assemble end

"""
    assemble!(A, f, args...; on, degree)

Accumulate into the existing vector or sparsity pattern `A` (see [`sparsity`](@ref)); allocation-free.
"""
function assemble! end

"""
    sparsity(trial, test; on = (Cells(), Interior()))

Sparse matrix with the union pattern of all couplings on the given domains and zero values.
"""
function sparsity end

"""
    linearize(f, uh, args...; on, degree) -> (J, r)

Residual `r_i = ∫ f(uh, …, ψ_i)` and its exact Jacobian `J = ∂r/∂u` with respect to the coefficients of `uh`.
"""
function linearize end

"""
    linearize!(J, r, f, uh, args...; on, degree)

In-place [`linearize`](@ref), accumulating into existing patterns.
"""
function linearize! end
