# Adaptive refinement for the Laplace equation on an L-shaped domain, compared with uniform refinement.
#
#     julia --project=examples examples/adaptive.jl
#
# VTK output (open in ParaView) goes to examples/output/.
#
# The exact solution u = r^{2/3} sin(2θ/3) has a gradient singularity at the re-entrant corner, so uniform refinement
# converges in the energy norm like N^{-1/3} only (N dofs). A residual error estimator with Dörfler marking restores
# the optimal rate N^{-1/2} of P1 elements.
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

const out = mkpath(joinpath(@__DIR__, "output"))

const α = 2 / 3
θ(x) = mod(atan(x[2], x[1]), 2π)
u(x) = norm(x)^α * sin(α * θ(x))
∇u(x) = α * norm(x)^(α - 1) * SA[sin((α - 1) * θ(x)), cos((α - 1) * θ(x))]

# L-shape (-1, 1)² \ [0, 1) × (-1, 0]: the cells of a square mesh outside the fourth quadrant (selected by their
# centroids). The submesh keeps the boundary tags of the square; the new boundary facets would be untagged.
lshape(n) = submesh(cubemesh(range(-1, 1, 2n + 1), range(-1, 1, 2n + 1)), x -> !(x[1] > 0 && x[2] < 0))

# Galerkin solution with Dirichlet data u on the whole boundary; returns the solution and its energy error
function laplace(mesh)
    X = Field(mesh, P1; dirichlet = Boundary())
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    uh = interpolate!(FEFunction(X), u; dofs = fixeddofs(X))
    solve!(uh, A, zeros(size(A, 1)))
    uh, sqrt(assemble((w, (; x)) -> sum(abs2, ∇(w) - ∇u(x)), uh; degree = 4))
end

# Residual estimator for P1 with f = 0: η_K² = ½ Σ_{F ⊂ ∂K interior} h_F ‖[∂uh/∂n]‖²_F. A P0 test function gives one
# value per cell; avg(v) splits each facet term evenly between its two cells.
function estimate(uh)
    Q = Field(uh.fields.mesh, P0)                              # P0 dofs are numbered like the cells
    assemble((w, v, (; n, h)) -> h * (jump(∇(w)) ⋅ n)^2 * avg(v), uh, Q; on = Interior())
end

# Dörfler marking: the fewest cells whose indicators sum to a fraction θ of the total
function dörfler(η², θ = 0.5)
    p = sortperm(η²; rev = true)
    p[1:findfirst(≥(θ * sum(η²)), cumsum(η²[p]))]
end

# solve – estimate – mark – refine, until the mesh has `maxdofs` vertices; `adaptive = false` marks all cells
function run(adaptive; maxdofs = 20_000)
    mesh, history = lshape(2), []
    while true
        uh, e = laplace(mesh)
        η² = estimate(uh)
        # every adaptive step: solution, the error indicator η_K² and the refinement level (bisections) per cell
        adaptive && writevtk(joinpath(out, "adaptive_" * lpad(length(history), 2, '0')), mesh; u = uh,
                             indicator = FEFunction(Field(mesh, P0), η²), level = FEFunction(Field(mesh, P0), Float64.(mesh.gen)))
        push!(history, (dofs = length(mesh.x), error = e, estimate = sqrt(sum(η²))))
        length(mesh.x) > maxdofs && return history
        # bisect the marked cells (and as many neighbours as conformity needs); marking all cells twice halves h
        mesh, _ = refine(mesh, adaptive ? dörfler(η²) : eachindex(mesh.cells))
    end
end

for (name, adaptive) in (("uniform", false), ("adaptive", true))
    h = run(adaptive)
    println(name, " refinement\n    dofs    H1 error    estimate")
    foreach(r -> println(lpad(r.dofs, 8), lpad(round(r.error; sigdigits = 3), 12), lpad(round(r.estimate; sigdigits = 3), 12)), h[1:2:end])
    # rate in N from the last few meshes (least squares in log-log)
    t = h[end-5:end]
    a, b = log.(getfield.(t, :dofs)), log.(getfield.(t, :error))
    println("error ∼ N^", round((a .- sum(a) / 6) ⋅ (b .- sum(b) / 6) / sum(abs2, a .- sum(a) / 6); digits = 2), "\n")
end
println("wrote ", joinpath(out, "adaptive_*.vtu"), " (one file per adaptive step)")
