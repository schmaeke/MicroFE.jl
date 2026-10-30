using MicroFE, StaticArrays, LinearAlgebra, SparseArrays, Test
using MicroFE: item, loc!, vr, ndofs, interpolate!

nallocs(f, x...) = (f(x...); @allocated f(x...))
mass(u, v, _) = u ⋅ v
lap(u, v, _) = ∇(u) ⋅ ∇(v)

@testset "patch tests d = $d" for d in 1:4
    m = cubemesh(ntuple(k -> range(0, 1, length = (4, 3, 2, 2)[d]), d)...)
    u = Field(m, P1)
    A, M = assemble(lap, u, u), assemble(mass, u, u)
    @test A isa SparseMatrixCSC{Float64,Int} && size(A) == (u.n, u.n)
    @test maximum(abs, sum(A; dims = 2)) < 1e-12
    @test A ≈ A' && all(>(0), diag(A))
    @test sum(M) ≈ 1
    @test assemble((T, _) -> 1.0, FEFunction(u)) ≈ 1
    @test assemble((T, _) -> 1.0, FEFunction(u); on = Boundary()) ≈ 2d
    @test sum(assemble((v, _) -> v, u)) ≈ 1
    # linear functions are reproduced: the energy of x₁ is 1, ∫ x₁² = 1/3 needs degree 2
    x1 = FEFunction(u)
    interpolate!(x1, x -> x[1])
    @test x1.u' * A * x1.u ≈ 1
    @test assemble((g, p) -> ∇(g) ⋅ ∇(g) + 3 * (g - p.x[1])^2, x1; degree = 2) ≈ 1
    @test assemble((g, _) -> g^2, x1; degree = 2) ≈ 1 / 3
end

@testset "selectors and records" begin
    m = cubemesh(0:0.25:1, 0:0.25:1)
    T = FEFunction(Field(m, P0))
    @test assemble((T, _) -> 1.0, T; on = Cells(x -> x[1] < 0.5)) ≈ 0.5
    @test assemble((T, _) -> 1.0, T; on = Boundary("x1-")) ≈ 1
    @test assemble((T, _) -> 1.0, T; on = Boundary(2)) ≈ 1
    @test assemble((T, p) -> p.n ⋅ SA[1, 0], T; on = Boundary("x1+")) ≈ 1
    @test assemble((T, p) -> p.n ⋅ SA[0, 1], T; on = Boundary()) ≈ 0 atol = 1e-14
    @test assemble((T, p) -> p.x[2], T; on = Boundary("x1-")) ≈ 0.5
    @test assemble((T, p) -> p.h, T; on = Boundary("x2-")) ≈ 0.25
    @test assemble((T, p) -> 1.0, T; on = Interior()) ≈ 6 + 4√2      # 2·3 axis-parallel lines and 4 diagonals of length √2/4
    @test assemble((T, p) -> p.tag == 3, T; on = Boundary()) ≈ 1
    @test assemble((T, p) -> p.facet > 0, T; on = Interior(x -> x[1] < 0.25)) ≈ 0.75 + √2   # 3 horizontal edges, 4 diagonals
    @test_throws ErrorException assemble((T, _) -> 1.0, T; on = Boundary("nope"))
end

@testset "CG Poisson, linear exact solution" begin
    m = cubemesh(0:0.25:1, 0:0.5:1, 0:0.25:1)
    u = Field(m, P1; dirichlet = ["x1-", "x1+", "x2-", "x2+", "x3-", "x3+"])
    g(x) = 1 + 2x[1] - x[2] + 3x[3]
    uh = FEFunction(u)
    interpolate!(uh, g)
    A, b = assemble(lap, u, u), assemble((v, _) -> 0.0 * v, u)
    F, C = freedofs(u), fixeddofs(u)
    @test !isempty(F)
    x = copy(uh.u)
    x[F] = A[F, F] \ (b[F] - A[F, C] * uh.u[C])
    @test x ≈ uh.u atol = 1e-12
end

@testset "DG-P1 SIPG Poisson, linear exact solution" begin
    m = cubemesh(0:0.25:1, 0:1/3:1)
    u = Field(m, P1; dg = true)
    g(x) = 1 + 2x[1] - 3x[2]
    σ = 10.0
    A = sparsity(u, u; on = (Cells(), Interior(), Boundary()))
    assemble!(A, lap, u, u)
    ip(u, v, (; n, h)) = -(avg(∇(u)) ⋅ n) * jump(v) - (avg(∇(v)) ⋅ n) * jump(u) + σ / h * jump(u) * jump(v)
    bp(u, v, (; n, h)) = -(∇(u) ⋅ n) * v - (∇(v) ⋅ n) * u + σ / h * u * v
    assemble!(A, ip, u, u; on = Interior())
    assemble!(A, bp, u, u; on = Boundary())
    b = assemble(u; on = Boundary(), degree = 2) do v, (; x, n, h)
        (σ / h * v - ∇(v) ⋅ n) * g(x)
    end
    uh = FEFunction(u)
    interpolate!(uh, g)
    @test A \ b ≈ uh.u atol = 1e-10
    @test A ≈ A'
end

@testset "multi-field blocks" begin
    m = cubemesh(0:0.5:1, 0:0.5:1, 0:1:1)
    u, p = Field(m, P1, 3), Field(m, P0)
    X = (u, p)
    A = assemble(X, X) do (u, p), (v, q), _
        ε(u) ⋅ ε(v) - p * div(v) - q * div(u) + p * q
    end
    r1, r2 = dofrange(X, 1), dofrange(X, 2)
    @test size(A) == (ndofs(X), ndofs(X))
    @test A[r1, r1] ≈ assemble((u, v, _) -> ε(u) ⋅ ε(v), u, u)
    @test A[r1, r2] ≈ assemble((p, v, _) -> -p * div(v), p, u)
    @test A[r2, r1] ≈ assemble((u, q, _) -> -q * div(u), u, p)
    @test A[r2, r2] ≈ assemble(mass, p, p)
    @test A ≈ A'
    # multi-field coefficients and mixed arguments
    uh = FEFunction(X)
    interpolate!(uh, x -> (x, 2.0))
    @test assemble(((u, p), _) -> div(u) * p, uh) ≈ 3 * 2
    b = assemble(((w, s), v, _) -> s * div(v), uh, u)
    @test b ≈ 2 * assemble((v, _) -> div(v), u)
end

@testset "interior facets: mixed CG/DG" begin
    m = cubemesh(0:0.25:1, 0:0.5:1)
    c, w = Field(m, P1), Field(m, P1; dg = true)
    A = assemble((u, v, _) -> inside(u) * jump(v) + jump(u) * avg(v), c, w; on = Interior())
    @test size(A) == (w.n, c.n)
    @test A * ones(c.n) ≈ assemble((v, _) -> jump(v), w; on = Interior()) atol = 1e-12
    ch = FEFunction(c)
    interpolate!(ch, x -> x[1] + 3x[2])
    @test assemble((u, _) -> jump(u)^2, ch; on = Interior()) ≈ 0 atol = 1e-24
    @test assemble((u, _) -> jump(u)^2, FEFunction(w, rand(w.n)); on = Interior()) > 0
    # DG couples to neighbours only through interior facets
    @test nnz(sparsity(w, w; on = (Cells(),))) == 9 * length(m.cells)
    @test nnz(sparsity(w, w)) > nnz(sparsity(w, w; on = (Cells(),)))
    # a pattern without interior couplings is rejected
    @test_throws "not in the sparsity pattern" assemble!(sparsity(w, w; on = (Cells(),)), (u, v, _) -> jump(u) * jump(v), w, w; on = Interior())
end

@testset "embedded surface" begin
    m2 = cubemesh(0:0.25:1, 0:0.25:1)
    m = Mesh([SA[x[1], x[2], x[1] + x[2]] for x in m2.x], m2.cells)
    u = Field(m, P1)
    @test sum(assemble(mass, u, u)) ≈ √3
    @test maximum(abs, sum(assemble(lap, u, u); dims = 2)) < 1e-12
    @test assemble((T, _) -> 1.0, FEFunction(u); on = Boundary()) ≈ 4√2
end

@testset "linearize" begin
    m = cubemesh(0:0.25:1, 0:0.5:1)
    u = Field(m, P1)
    uh = FEFunction(u)
    interpolate!(uh, x -> 0.3 + x[1] * x[2])
    # a linear form gives the matrix of `assemble`
    J, r = linearize((T, S, _) -> ∇(T) ⋅ ∇(S) + T * S, uh, u)
    @test J ≈ assemble((T, S, _) -> ∇(T) ⋅ ∇(S) + T * S, u, u)
    @test r ≈ J * uh.u
    # nonlinear forms on cells and facets against finite differences of the residual
    w = Field(m, P1; dg = true)
    wh = FEFunction(w)
    interpolate!(wh, x -> 0.3 + x[1] * x[2])
    wh.u .+= 0.01 * sin.(1:w.n)
    for (on, f, X, Xh) in ((Cells(), (T, S, _) -> (1 + T^2) * ∇(T) ⋅ ∇(S) + exp(T) * S, u, uh),
                           (Boundary("x1-"), (T, S, _) -> T^3 * S, u, uh),
                           (Interior(), (T, S, (; n)) -> avg(T)^2 * jump(S) + jump(T) * avg(∇(T)) ⋅ n * avg(S), w, wh))
        J, r = linearize(f, Xh, X; on)
        @test r ≈ assemble((T, S, p) -> f(T, S, p), Xh, X; on)
        h, k = 1e-6, [3, 7]
        for j in k
            e = zeros(X.n)
            e[j] = h
            rp = assemble((T, S, p) -> f(T, S, p), FEFunction(X, Xh.u + e), X; on)
            rm = assemble((T, S, p) -> f(T, S, p), FEFunction(X, Xh.u - e), X; on)
            @test (rp - rm) / 2h ≈ J[:, j] atol = 1e-7
        end
    end
end

@testset "threads, inference, allocations" begin
    m = cubemesh(0:0.2:1, 0:0.25:1)
    u = Field(m, P1, 2)
    el(u, v, _) = 2 * ε(u) ⋅ ε(v) + div(u) * div(v)
    A = @inferred assemble(el, u, u)
    # serial reference over all cells (the threaded path runs colour by colour)
    R = sparsity(u, u; on = (Cells(),))
    foreach(i -> loc!(R, nothing, el, vr((u, u)), item(m, Cells(), i, Val(2))), eachindex(m.cells))
    @test A ≈ R rtol = 1e-14
    uh = FEFunction(u, sin.(1:u.n))
    b = @inferred assemble((w, v, _) -> ε(w) ⋅ ε(v), uh, u)
    @test b ≈ assemble((w, v, _) -> ε(w) ⋅ ε(v), u, u) * uh.u
    s0(uh) = assemble((w, _) -> w ⋅ w, uh; degree = 2)
    @test (@inferred s0(uh)) ≈ uh.u' * assemble(mass, u, u) * uh.u
    J, r = @inferred linearize((w, v, _) -> (1 + w ⋅ w) * ε(w) ⋅ ε(v), uh, u)
    @test @inferred(sparsity(u, u)) isa SparseMatrixCSC{Float64,Int}
    # allocation-free kernels; assemble! allocates only for task spawning on several threads
    it = item(m, Cells(), Int32(5), Val(2))
    @test nallocs(loc!, A, nothing, el, vr((u, u)), it) == 0
    nl(w, v, _) = (1 + w ⋅ w) * ε(w) ⋅ ε(v)
    a2(A) = assemble!(A, el, u, u)
    a1(b) = assemble!(b, (w, v, _) -> ε(w) ⋅ ε(v), uh, u)
    a0() = assemble!(0.0, (w, _) -> w ⋅ w, uh; degree = 2)
    l1(J, r) = linearize!(J, r, nl, uh, u)
    af(A) = assemble!(A, (w, v, (; n)) -> (∇(w) * n) ⋅ v, u, u; on = Boundary())
    D = sparsity(u, u)
    ai(D) = assemble!(D, (w, v, (; n, h)) -> jump(w) ⋅ jump(v) / h + (avg(∇(w)) * n) ⋅ jump(v), u, u; on = Interior())
    al = (nallocs(a2, A), nallocs(a1, b), nallocs(a0), nallocs(l1, J, r), nallocs(af, A), nallocs(ai, D))
    if Threads.nthreads() == 1
        @test all(==(0), al)
    else
        @info "allocations with $(Threads.nthreads()) threads (task spawning)" al
        @test all(<(100_000), al)
    end
end
