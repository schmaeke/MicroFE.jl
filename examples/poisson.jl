# Poisson's equation -Δu = f on the unit square with continuous P1 elements, checked against a manufactured solution.
#
#     julia --project=examples examples/poisson.jl
#
# The same code runs in any dimension: change `d`. Output: examples/output/poisson.vtu with the solution, the
# interpolated exact solution and the cellwise error (d ≤ 3).
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

# exact solution (zero on the boundary), its gradient and the source f = -Δu
const d = 2
exact(x) = prod(sin, π * x)
∇exact(x) = SVector(ntuple(i -> π * cos(π * x[i]) * prod(sin(π * x[j]) for j in 1:d if j != i), d))
f(x) = d * π^2 * exact(x)

# Kuhn triangulation of [0, 1]^d with 32 intervals per direction. Its boundary facets are tagged "x1-", "x1+", "x2-", …
# (numbers 1, 2, 3, …); ranges work too: cubemesh(0:0.1:1, 0:0.1:1).
mesh = cubemesh(ntuple(_ -> 32, d)...)
# continuous P1 field, all boundary dofs fixed (Boundary("x1-"), tag names or numbers select parts of it)
X = Field(mesh, P1; dirichlet = Boundary())

# bilinear and linear form: the integrand gets trial u, test v and the point record (x, h, cell, tag). f is not a
# polynomial, so the quadrature degree is raised.
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
b = assemble((v, (; x)) -> f(x) * v, X; degree = 3)
# solve! takes the Dirichlet values from uh: zero here. For inhomogeneous data, set them first with
# interpolate!(uh, g; dofs = fixeddofs(X)).
uh = solve!(FEFunction(X), A, b)

# errors: forms without basis arguments integrate to a number
l2 = sqrt(assemble((w, (; x)) -> (w - exact(x))^2, uh; degree = 4))
h1 = sqrt(assemble((w, (; x)) -> sum(abs2, ∇(w) - ∇exact(x)), uh; degree = 4))
println("L2 error: ", round(l2; sigdigits = 3), ", H1 error: ", round(h1; sigdigits = 3))

# cellwise squared error: a P0 test function (one per cell) gives one value per cell
Q = Field(mesh, P0)
e² = assemble((w, v, (; x)) -> (w - exact(x))^2 * v, uh, Q; degree = 4)
writevtk(joinpath(out, "poisson"), mesh; u = uh, exact = interpolate!(FEFunction(X), exact), error = FEFunction(Q, e²))
