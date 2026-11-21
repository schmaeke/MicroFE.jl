# Anisotropic metric remeshing for Poisson's equation with an interior layer: solve, recover the Hessian, remesh.
#
#     julia --project=examples examples/metric.jl
#
# Needs SimplexAdapt.jl in the examples environment (the `adapt` method for MicroFE meshes is an extension). The exact
# solution u = tanh((x₁ + x₂ - 1) / ε) has a layer of width ε along the diagonal. Bisection can only refine it with
# shape-regular cells; a metric lets SimplexAdapt stretch the cells along the layer. The metric M = |H| / tol (H the
# Hessian, eigenvalues in absolute value) asks for an interpolation error of about `tol` in every direction, with the
# cell sizes kept in [hmin, hmax]. H is recovered from uh by two lumped L2 projections: of ∇uh onto continuous P1, and
# of the derivative of that onto P1 again. Output: examples/output/metric_00.vtu, … (solution and error per cell).
using MicroFE, SimplexAdapt, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

# exact solution, its gradient and the source f = -Δu
const ε = 0.01
exact(x) = tanh((x[1] + x[2] - 1) / ε)
∇exact(x) = (1 - exact(x)^2) / ε * SA[1.0, 1.0]
f(x) = 4exact(x) * (1 - exact(x)^2) / ε^2

# Hessian at the vertices of the mesh of uh. The integrals of the P1 basis functions, `lump`, are the lumped mass
# matrix; CG P1 dofs are numbered per vertex, components fastest, so vertex v has the H entries 4v-3:4v.
function hessian(uh)
    mesh = uh.fields.mesh
    G, H = Field(mesh, P1, 2), Field(mesh, P1, 4)
    lump = assemble((v, _) -> sum(v), G)[1:2:end]
    gh = FEFunction(G, assemble((w, v, _) -> ∇(w) ⋅ v, uh, G) ./ repeat(lump; inner = 2))
    h = assemble((g, v, _) -> vec(∇(g)) ⋅ v, gh, H) ./ repeat(lump; inner = 4)
    [(A = SMatrix{2,2}(h[4v-3:4v]); (A + A') / 2) for v in eachindex(mesh.x)]
end

# the metric of the Hessian H for the interpolation error tol, sizes between hmin and hmax
function metric(H; tol, hmin = 1e-4, hmax = 0.25)
    λ, Q = eigen(Symmetric(H))
    Q * Diagonal(clamp.(abs.(λ) / tol, 1 / hmax^2, 1 / hmin^2)) * Q'
end

# solve on a mesh: the solution, the H1 error per cell (P0) and its field
function solve(mesh)
    X = Field(mesh, P1; dirichlet = Boundary())
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    b = assemble((v, (; x)) -> f(x) * v, X; degree = 4)
    uh = interpolate!(FEFunction(X), exact; dofs = fixeddofs(X))
    solve!(uh, A, b)
    Q = Field(mesh, P0)
    uh, assemble((w, v, (; x)) -> sum(abs2, ∇(w) - ∇exact(x)) * v, uh, Q; degree = 4), Q
end

# the largest ratio of longest edge² to area of a cell (2.31 for an equilateral triangle)
aspect(mesh) = maximum(mesh.cells) do c
    xs = mesh.x[c]
    maximum(sum(abs2, xs[i] - xs[j]) for i in 1:3 for j in 1:i-1) / (abs(det([xs[2] - xs[1] xs[3] - xs[1]])) / 2)
end

mesh = cubemesh(16, 16)
println("  vertices    H1 error  max aspect")
for step in 0:10
    uh, e², Q = solve(mesh)
    println(lpad(length(mesh.x), 10), lpad(round(sqrt(sum(e²)); sigdigits = 3), 12), lpad(round(aspect(mesh); sigdigits = 3), 12))
    writevtk(joinpath(out, "metric_" * lpad(step, 2, '0')), mesh; u = uh, error = FEFunction(Q, sqrt.(e²)))
    step == 10 && break

    # remesh toward the metric of the recovered Hessian, in steps of at most a factor 2 in size. Functions that must
    # be kept (e.g. in time stepping) move to the new mesh with `transfer(uh, map)` for the `map` returned by `adapt`.
    M = metric.(hessian(uh); tol = 0.002)
    global mesh, _ = adapt(mesh, limit_metric(M, implied_metric(mesh.x, mesh.cells)))
end

# for comparison: the uniform mesh with about as many vertices as the last one
n = round(Int, sqrt(length(mesh.x))) - 1
println("uniform ", lpad((n + 1)^2, 10), lpad(round(sqrt(sum(solve(cubemesh(n, n))[2])); sigdigits = 3), 12))
