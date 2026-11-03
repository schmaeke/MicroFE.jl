# Adaptive refinement for the Laplace equation on an L-shaped domain: solve, estimate, mark, refine.
#
#     julia --project=examples examples/adaptive.jl
#
# The exact solution u = r^{2/3} sin(2θ/3) has a gradient singularity at the re-entrant corner, so uniform refinement
# converges in the energy norm like N^{-1/3} only (N dofs). A residual error estimator with Dörfler marking restores the
# optimal rate N^{-1/2} of P1 elements. Output: examples/output/adaptive_00.vtu, adaptive_01.vtu, … (one per step) with
# the solution, the error indicator and the refinement level (number of bisections) per cell.
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

# exact solution and its gradient, with the polar angle θ ∈ [0, 2π)
const α = 2 / 3
θ(x) = mod(atan(x[2], x[1]), 2π)
exact(x) = norm(x)^α * sin(α * θ(x))
∇exact(x) = α * norm(x)^(α - 1) * SA[sin((α - 1) * θ(x)), cos((α - 1) * θ(x))]

# L-shape (-1, 1)² \ [0, 1) × (-1, 0]: the cells of a square mesh outside the fourth quadrant (selected by their
# centroids). The submesh keeps the boundary tags of the square; the new boundary facets would be untagged.
mesh = submesh(cubemesh(range(-1, 1, 5), range(-1, 1, 5)), x -> !(x[1] > 0 && x[2] < 0))

dofs, errors = Int[], Float64[]
println("    dofs    H1 error    estimate")
for step in 0:25
    # Galerkin solution with the Dirichlet data u on the whole boundary, and its error
    X = Field(mesh, P1; dirichlet = Boundary())
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    uh = interpolate!(FEFunction(X), exact; dofs = fixeddofs(X))
    solve!(uh, A, zeros(size(A, 1)))
    push!(dofs, length(mesh.x))
    push!(errors, sqrt(assemble((w, (; x)) -> sum(abs2, ∇(w) - ∇exact(x)), uh; degree = 4)))

    # residual estimator for P1 with f = 0: η_K² = ½ Σ_{F ⊂ ∂K interior} h_F ‖[∂uh/∂n]‖²_F. A P0 test function gives one
    # value per cell (P0 dofs are numbered like the cells); avg(v) splits each facet term evenly between its two cells.
    Q = Field(mesh, P0)
    η² = assemble((w, v, (; n, h)) -> h * (jump(∇(w)) ⋅ n)^2 * avg(v), uh, Q; on = Interior())
    println(lpad(dofs[end], 8), lpad(round(errors[end]; sigdigits = 3), 12), lpad(round(sqrt(sum(η²)); sigdigits = 3), 12))
    writevtk(joinpath(out, "adaptive_" * lpad(step, 2, '0')), mesh; u = uh, indicator = FEFunction(Q, η²),
             level = FEFunction(Q, Float64.(mesh.gen)))

    # Dörfler marking: the fewest cells whose indicators sum to half of the total. refine bisects them (and as many
    # neighbours as conformity needs).
    p = sortperm(η²; rev = true)
    marked = p[1:findfirst(≥(sum(η²) / 2), cumsum(η²[p]))]
    global mesh = first(refine(mesh, marked))
end

# convergence rate in N over the last steps
println("H1 error ∼ N^", round(log(errors[end] / errors[end-5]) / log(dofs[end] / dofs[end-5]); digits = 2))
