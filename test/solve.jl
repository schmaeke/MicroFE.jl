using LinearAlgebra, StaticArrays

@testset "Dirichlet solve, linear exact solution" begin
    m = cubemesh(0:0.25:1, 0:0.25:1)
    X = Field(m, P1; dirichlet = ["x1-", "x1+", "x2-", "x2+"])
    ex(x) = 1 + 2x[1] - 3x[2]
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    uh = interpolate!(FEFunction(X), ex; dofs = fixeddofs(X))
    @test all(iszero, uh.u[freedofs(X)])
    solve!(uh, A, zeros(size(A, 1)))
    @test uh.u ≈ interpolate!(FEFunction(X), ex).u
    # a reused factorization
    f = freedofs(X)
    F = lu(A[f, f])
    vh = interpolate!(FEFunction(X), ex; dofs = fixeddofs(X))
    @test solve!(vh, A, zeros(size(A, 1)); solver = (_, r) -> F \ r).u ≈ uh.u
end

@testset "Newton with solve! on increments" begin
    m = cubemesh(0:0.125:1, 0:0.125:1)
    X = Field(m, P1; dirichlet = "x1-")
    f(T, S, _) = (1 + T^2) * ∇(T) ⋅ ∇(S) - S
    uh, du = FEFunction(X), FEFunction(X)
    res = Float64[]
    for it in 1:10
        J, r = linearize(f, uh, X; degree = 4)
        push!(res, norm(r[freedofs(X)]))
        res[end] < 1e-12 && break
        uh.u .-= solve!(du, J, r).u
    end
    @test res[end] < 1e-12 && length(res) <= 7
    @test res[end-1] < 1e-4 * sqrt(res[end-2])   # quadratic convergence
end

@testset "README example" begin
    # the code of the README's "Example" section, verbatim
    mesh = cubemesh(32, 32)
    X = Field(mesh, P1; dirichlet = Boundary())
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    b = assemble((v, _) -> v, X)
    uh = solve!(FEFunction(X), A, b)
    @test uh(SVector(0.5, 0.5)) ≈ 0.0737 atol = 5e-5   # the value the README states
end
