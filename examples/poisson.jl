# Poisson's equation -Δu = f on the unit square with continuous P1 elements, checked against a manufactured
# solution on a sequence of meshes.
#
#     julia --project examples/poisson.jl
#
# The same code runs in any dimension: change `d`.
using MicroFE, StaticArrays, LinearAlgebra

const d = 2
u(x) = prod(sin, π * x)                                         # exact solution, zero on the boundary
f(x) = d * π^2 * u(x)                                           # f = -Δu
∇u(x) = SVector(ntuple(i -> π * cos(π * x[i]) * prod(sin(π * x[j]) for j in 1:d if j != i), d))

function solve_poisson(n)
    # Kuhn triangulation of [0, 1]^d with n intervals per direction; its boundary facets are tagged "x1-", "x1+",
    # "x2-", … (numbers 1, 2, 3, …). Ranges work too: cubemesh(0:0.1:1, 0:0.1:1).
    mesh = cubemesh(ntuple(_ -> n, d)...)
    # continuous P1 field, all boundary dofs fixed (Boundary("x1-"), tag names or numbers select parts of it)
    X = Field(mesh, P1; dirichlet = Boundary())

    # bilinear form: the integrand gets trial u, test v and the point record (x, h, cell, tag)
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    # linear form: f is not a polynomial, so raise the quadrature degree
    b = assemble((v, (; x)) -> f(x) * v, X; degree = 3)

    # Dirichlet values are taken from uh; here they are zero, so a fresh FEFunction will do. For inhomogeneous data,
    # set them first with interpolate!(uh, g; dofs = fixeddofs(X)).
    uh = FEFunction(X)
    solve!(uh, A, b)

    # errors: forms without basis arguments integrate to a number
    l2 = sqrt(assemble((uh, (; x)) -> (uh - u(x))^2, uh; degree = 4))
    h1 = sqrt(assemble((uh, (; x)) -> sum(abs2, ∇(uh) - ∇u(x)), uh; degree = 4))
    return length(mesh.cells), l2, h1
end

println("   cells     L2 error  rate     H1 error  rate")
let prev = nothing
    for n in (8, 16, 32, 64)
        cells, l2, h1 = solve_poisson(n)
        r = prev === nothing ? ("", "") : (string(round(log2(prev[1] / l2); digits = 2)), string(round(log2(prev[2] / h1); digits = 2)))
        println(lpad(cells, 8), "   ", lpad(round(l2; sigdigits = 3), 10), lpad(r[1], 6), "   ", lpad(round(h1; sigdigits = 3), 10), lpad(r[2], 6))
        prev = (l2, h1)
    end
end
