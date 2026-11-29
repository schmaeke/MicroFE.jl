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
    # DG couples to neighbors only through interior facets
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
    # serial reference over all cells (the threaded path runs color by color)
    R = sparsity(u, u; on = (Cells(),)).matrix
    foreach(i -> loc!(R, nothing, el, vr((u, u)), item(m, Cells(), i, Val(2))), eachindex(m.cells))
    @test A ≈ R rtol = 1e-14
    uh = FEFunction(u, sin.(1:u.n))
    b = @inferred assemble((w, v, _) -> ε(w) ⋅ ε(v), uh, u)
    @test b ≈ assemble((w, v, _) -> ε(w) ⋅ ε(v), u, u) * uh.u
    s0(uh) = assemble((w, _) -> w ⋅ w, uh; degree = 2)
    @test (@inferred s0(uh)) ≈ uh.u' * assemble(mass, u, u) * uh.u
    J, r = @inferred linearize((w, v, _) -> (1 + w ⋅ w) * ε(w) ⋅ ε(v), uh, u)
    @test @inferred(sparsity(u, u)) isa MicroFE.Pattern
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
        @test all(<(200_000), al)
    end
end

@testset "Pattern: precomputed positions equal the search path" begin
    m = cubemesh(0:0.25:1, 0:1/3:1, 0:0.5:1)
    # assemble into a Pattern P (map) and into a plain copy of its matrix (search); the values must be identical
    function same(P, f, args...; on = Cells(), k...)
        S = SparseMatrixCSC(P)
        assemble!(P, f, args...; on, k...)
        assemble!(S, f, args...; on, k...)
        P.matrix == S && norm(nonzeros(S)) > 0
    end
    u, p = Field(m, P1, 3), Field(m, P0)
    w, q, c = Field(m, P1, 2; dg = true), Field(m, P0, 2), Field(m, P1)
    el(u, v, _) = 2 * ε(u) ⋅ ε(v) + div(u) * div(v)
    @test same(sparsity(u, u; on = (Cells(),)), el, u, u)
    # multi-field CG/P0 on cells and facets: rectangular blocks with different component counts
    X = (u, p)
    st((u, p), (v, q), _) = ε(u) ⋅ ε(v) - p * div(v) - q * div(u) + p * q
    P = sparsity(X, X; on = (Cells(), Interior(), Boundary()))
    @test same(P, st, X, X)
    @test same(P, ((u, p), (v, q), (; n)) -> jump(p) * (avg(v) ⋅ n) + jump(q) * avg(p) + inside(u) ⋅ outside(v), X, X; on = Interior())
    @test same(P, ((u, p), (v, q), (; n)) -> (u ⋅ n) * q + p * (v ⋅ n), X, X; on = Boundary())
    # DG multi-field (P1 and P0 with 2 components each) on cells and interior facets in one pattern
    Y = (w, q)
    dg((u, p), (v, r), _) = ∇(u) ⋅ ∇(v) + p ⋅ r + u ⋅ r
    ip((u, p), (v, r), (; n, h)) = jump(u) ⋅ jump(v) / h - (avg(∇(u)) * n) ⋅ jump(v) + jump(p) ⋅ avg(v) + avg(u) ⋅ jump(r)
    P = sparsity(Y, Y)
    @test same(P, dg, Y, Y)
    @test same(P, ip, Y, Y; on = Interior())
    # rectangular: CG trial, DG test, interior facets only; selectors on the pattern and on the assembly
    @test same(sparsity(c, w; on = (Interior(),)), (u, v, (; n)) -> jump(u) * avg(v)[1] * n[1] + inside(u) * outside(v)[2], c, w; on = Interior())
    sel = Cells(x -> x[1] < 0.5)
    @test same(sparsity(c, c; on = (sel, Boundary("x1-"))), (u, v, _) -> u * v + ∇(u) ⋅ ∇(v), c, c; on = sel)
    @test same(sparsity(c, c; on = (sel, Boundary("x1-"))), (u, v, _) -> u * v, c, c; on = Boundary("x1-"))
    # domains without a map (here cells, whose couplings the interior facets contain) fall back to the search, and so do
    # spaces the pattern was not built for
    @test same(sparsity(c, c; on = (Interior(),)), (u, v, _) -> u * v, c, c)
    @test same(sparsity(c, c), (u, v, _) -> u * v, Field(m, P1), Field(m, P1))
    @test_throws "not in the sparsity pattern" assemble!(sparsity(w, w; on = (Cells(),)), (u, v, _) -> jump(u) ⋅ jump(v), w, w; on = Interior())
    # linearize! into a Pattern equals linearize (search)
    uh = FEFunction(Y, 0.1 * sin.(1:ndofs(Y)))
    nl((u, p), (v, r), _) = (1 + u ⋅ u) * ∇(u) ⋅ ∇(v) + exp(p[1]) * (p ⋅ r) + (u ⋅ u) * r[2]
    nf((u, p), (v, r), _) = avg(u) ⋅ avg(u) * jump(v)[1] + jump(p) ⋅ jump(r) * avg(p)[2]^2
    for (on, f) in ((Cells(), nl), (Interior(), nf))
        J, r = linearize(f, uh, Y; on)
        P, b = sparsity(Y, Y), zeros(ndofs(Y))
        linearize!(P, b, f, uh, Y; on)
        @test P.matrix == J && b == r && norm(nonzeros(J)) > 0
    end
    # a Pattern is a sparse matrix
    A = sparsity(c, c)
    assemble!(A, (u, v, _) -> u * v + ∇(u) ⋅ ∇(v), c, c)
    S, x = A.matrix, rand(c.n)
    @test A * x == S * x && A \ x ≈ S \ x && A[2:5, 1:3] == S[2:5, 1:3] && A + A == 2S && nnz(A) == nnz(S)
    @test A' ≈ S && cholesky(A) \ x ≈ S \ x && factorize(A) \ x ≈ S \ x && ldlt(A) \ x ≈ S \ x && SparseMatrixCSC(A) == S
    # one Int32 per pair of basis functions of each item, independent of the number of components
    @test length(A.maps[1][2]) == length(sparsity(u, u; on = (Cells(),)).maps[1][2]) == 16 * length(m.cells)
    @test length(A.maps[3][2]) == 64 * count(c -> c[2] > 0, m.fcell)
end

@testset "sparsity: pattern equals the plain union of item couplings" begin
    using MicroFE: selectcells, selectfacets, offsets, fields, comps
    # all (test dof, trial dof) pairs of the cells of each selected item, from the public dof tables
    dofs(X, cs) = [o + d for (Y, o) in zip(fields(X), offsets(X)) for c in cs for d in Y.dofs[c]]
    # the first components of the basis functions, fields outer, then sides, in the item order of the Pattern maps
    firsts(X, cs) = [o + d for (Y, o) in zip(fields(X), offsets(X)) for c in cs for d in Y.dofs[c][1:comps(Y):end]]
    # the map of each kind (cells, boundary facets, interior facets) holds, from the item's first index on, the position
    # in the column of trial basis function u of test basis function v at v + B (u - 1), and nothing else
    function maps(A, trial, test)
        S, m = A.matrix, fields(test)[1].mesh
        all(zip(A.maps, (i -> [i], i -> [m.fcell[i][1]], i -> collect(m.fcell[i])))) do ((I, P, B), cs)
            k = [(i, firsts(test, cs(i)), firsts(trial, cs(i))) for i in eachindex(I) if I[i] > 0]
            length(P) == sum(((_, r, c),) -> length(r) * length(c), k; init = 0) && all(k) do (i, r, c)
                B == length(r) && all(P[I[i] + v - 1 + B * (u - 1)] == searchsortedfirst(view(S.rowval, S.colptr[j]:S.colptr[j+1]-1), r[v]) - 1
                                      for (u, j) in pairs(c), v in eachindex(r))
            end
        end
    end
    function naive(trial, test, on)
        m, I, J = fields(test)[1].mesh, Int[], Int[]
        for d in on
            its = d isa Cells ? [[c] for c in selectcells(m, d.sel)] :
                  [filter(>(0), collect(m.fcell[f])) for f in selectfacets(m, d.sel; boundary = d isa Boundary)]
            for cs in its, r in dofs(test, cs), c in dofs(trial, cs)
                push!(I, r), push!(J, c)
            end
        end
        sparse(I, J, 0.0, ndofs(test), ndofs(trial))
    end
    m, m3 = cubemesh(5, 4), cubemesh(3, 2, 2)
    u, p, w, q = Field(m, P1, 2; dirichlet = Boundary()), Field(m, P1), Field(m, P1, 3; dg = true), Field(m, P0, 2)
    λ, λ2 = Field(m, R), Field(m, R, 2)
    # periodic and locally refined (cells of different sizes), 1D, a surface in 3D
    mp = first(refine(cubemesh(6, 4; periodic = (1,)), 1:7:48))
    m1, ms = cubemesh(6), boundarymesh(cubemesh(2, 2, 2))
    all3 = (Cells(), Interior(), Boundary())
    for (trial, test, on) in [(u, u, (Cells(),)), ((u, p), (u, p), (Cells(), Interior(), Boundary())), ((w, q), (w, q), (Cells(), Interior())),
                              (p, w, (Interior(),)), ((q, u), p, (Boundary("x1-"), Boundary(x -> x[2] > 0.5), Cells(x -> x[1] < 0.3))),
                              (w, (p, u), (Interior(x -> x[1] < 0.5), Interior(x -> x[2] < 0.5), Boundary())), (p, p, ()),
                              (Field(m3, P1, 3), Field(m3, P1, 3), (Cells(), Interior())),
                              # global constants: dense rows and columns, the same dofs on every cell
                              ((u, p, λ), (u, p, λ), (Cells(), Interior(), Boundary())), ((p, λ), (p, λ), (Cells(),)), ((w, λ2), (w, λ2), (Cells(), Interior())),
                              (λ2, (q, λ), (Interior(x -> x[1] < 0.5), Boundary("x2+"))),
                              (Field(mp, P1, 4; dg = true), Field(mp, P1, 4; dg = true), all3), (Field(mp, P1, 4), Field(mp, P1, 4), all3),
                              ((Field(mp, P1, 2), Field(mp, P0)), (Field(mp, P1, 2; dg = true), Field(mp, R)), (Interior(), Boundary("x2-"))),
                              ((Field(m3, P1, 3; dg = true), Field(m3, P1)), (Field(m3, P1, 3; dg = true), Field(m3, P1)), all3),
                              (Field(m1, P1, 2), (Field(m1, P1; dg = true), Field(m1, R)), all3), (Field(ms, P1, 3), Field(ms, P1, 3; dg = true), all3)]
        A, N = sparsity(trial, test; on), naive(trial, test, on)
        on == all3 && @test sparsity(trial, test) == A
        S = A.matrix
        @test size(S) == size(N) && S.colptr == N.colptr && S.rowval == N.rowval && iszero(S.nzval)
        @test maps(A, trial, test)
        @test MicroFE.pat(trial, test, on) == S
        # exact storage: no spare capacity in the matrix and map arrays
        @test all(v -> Base.summarysize(v) < sizeof(v) + 64, (S.colptr, S.rowval, S.nzval, (a for t in A.maps for a in t[1:2])...))
    end
end

@testset "Pattern: allocation-free repeated assembly" begin
    m = cubemesh(0:0.2:1, 0:0.25:1)
    u, p = Field(m, P1, 2), Field(m, P0)
    X = (u, p)
    uh = FEFunction(X, 0.1 * sin.(1:ndofs(X)))
    P, r = sparsity(X, X; on = (Cells(), Interior(), Boundary())), zeros(ndofs(X))
    st((u, p), (v, q), _) = ε(u) ⋅ ε(v) - p * div(v) - q * div(u)
    ac(P) = assemble!(P, st, X, X)
    ai(P) = assemble!(P, ((u, p), (v, q), _) -> jump(p) * jump(q) + avg(u) ⋅ jump(v), X, X; on = Interior())
    ab(P) = assemble!(P, ((u, p), (v, q), (; n)) -> (u ⋅ n) * q, X, X; on = Boundary())
    ln(P, r) = linearize!(P, r, ((u, p), (v, q), _) -> (1 + u ⋅ u) * ε(u) ⋅ ε(v) + exp(p) * q, uh, X)
    al = (nallocs(ac, P), nallocs(ai, P), nallocs(ab, P), nallocs(ln, P, r))
    # threads: task spawning allocates a few KB per color (interior facets: ~20 colors)
    @test Threads.nthreads() > 1 ? all(<(200_000), al) : all(==(0), al)
end

# a non-const global: untyped, so an integrand capturing it allocates
untypedscale = 2.0
@testset "allocation check" begin
    m = cubemesh(6, 5)
    u, Q = Field(m, P1), (Field(m, P1), Field(m, R))
    uh, qh = FEFunction(u, sin.(1:u.n)), FEFunction(Q, cos.(1:ndofs(Q)))
    bad(w, v, _) = untypedscale * ∇(w) ⋅ ∇(v)
    badf(w, v, (; n)) = untypedscale * jump(w) * jump(v)
    good(w, v, _) = 2.0 * ∇(w) ⋅ ∇(v)
    # an allocating integrand warns once per integrand and domain, on cells and facets, with selectors, and names its
    # methods (all of them) with their locations
    A, b = sparsity(u, u), zeros(u.n)
    @test_logs (:warn, r"on Cells allocates \d+ bytes per cell: .*The integrand: # 1 method.*bad.*\.jl:\d+"s) (assemble!(A, bad, u, u); assemble!(A, bad, u, u))
    @test_logs (:warn, r"on Interior allocates \d+ bytes per facet: .*badf"s) linearize!(A, b, badf, uh, u; on = Interior(x -> x[1] > 0.4))
    @test_logs (:warn, r"Assembly on Boundary allocates") assemble((w, _) -> untypedscale * w^2, uh; on = Boundary())
    @test_logs (:warn, r"allocates") assemble(((v, k), _) -> untypedscale * (v + k), Q)
    two(w, v, _) = untypedscale * w * v
    two(w, v) = w * v
    @test_logs (:warn, r"# 2 methods.*two"s) assemble!(b, two, uh, u)
    # inferred integrands that create heap arrays allocate too: an SVector broadcast with a range is a Vector (here in 1D,
    # where the compiler does not remove it), a reduction over the range is not
    m1, d = cubemesh(8), 1
    u1 = Field(m1, P1)
    u1h = FEFunction(u1, sin.(1:u1.n))
    @test_logs (:warn, r"allocates") assemble!(zeros(u1.n), (w, v, (; x)) -> prod(sinpi.(2 .* x .+ (0:d-1) ./ 4)) * w * v, u1h, u1)
    @test_logs assemble!(zeros(u1.n), (w, v, (; x)) -> prod(k -> sinpi(2x[k] + (k - 1) / 4), 1:d) * w * v, u1h, u1)
    # clean integrands don't: matrices, vectors, scalars, Jacobians, R fields, mesh integrals, selectors
    @test_logs assemble!(A, good, u, u)
    @test_logs assemble!(b, (w, v, _) -> w * v, uh, u)
    @test_logs assemble!(0.0, (w, _) -> w^2, uh)
    @test_logs linearize!(A, b, (w, v, (; n)) -> avg(w)^2 * jump(v) * n[1], uh, u; on = Interior())
    @test_logs linearize(((w, a), (v, k), _) -> (w^2 + a) * (v + k), qh, Q)
    # gradient terms minus or plus value terms (mixed dual tags in linearize!, which ForwardDiff's subtraction and
    # promotion of partials made inference widen) in the groupings that allocated; the Jacobian is the matrix
    m3 = cubemesh(3, 3, 3)
    X = (Field(m3, P1, 3), Field(m3, P1))
    Xh = FEFunction(X, 0.1 * sin.(1:ndofs(X)))
    sub((u, p), (v, q), _) = ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u)
    pro((u, p), (v, q), (; h)) = -p * div(v) - q * div(u) - h^2 * ∇(p) ⋅ ∇(q)
    for f in (sub, pro)
        J3, r3 = @test_logs linearize(f, Xh, X)
        @test SparseMatrixCSC(J3) ≈ SparseMatrixCSC(assemble(f, X, X)) rtol = 1e-14
        @test r3 ≈ J3 * Xh.u
    end
    @test_logs assemble(p -> p.h, m; on = Boundary("x1-"))
    @test_logs assemble((w, v, _) -> w * v, u, u; on = Cells(x -> x[1] < 0.5))
    # the check itself allocates nothing, also for integrands that capture data (a closure passed on unspecialized is boxed)
    β = SA[1.0, 0.5]
    cap(w, v, _) = (β ⋅ ∇(w)) * v
    capf(w, v, (; n)) = (β ⋅ n) * avg(w) * jump(v)
    capb(w, v, (; n)) = (β ⋅ n) * w * v
    Threads.nthreads() == 1 && @test (nallocs(A -> assemble!(A, cap, u, u), A), nallocs(A -> assemble!(A, capf, u, u; on = Interior()), A),
                                      nallocs((A, b) -> linearize!(A, b, capb, uh, u; on = Boundary()), A, b)) == (0, 0, 0)
    # fewer than two selected items (here one): nothing is measured
    @test_logs assemble!(b, (w, v, _) -> untypedscale * w * v, uh, u; on = Cells(x -> x[1] < 0.1 && 0.1 < x[2] < 0.2))
    @test iszero(assemble(bad, u, u; on = Cells(x -> false)))
    # Bitwise the results of the loop without the check, also when it warns. On one thread: against the plain loop over
    # all items in mesh order, with the internals of run!.
    function plain(A, b, f, args, d, p)
        S = MicroFE.msk(m, d)
        sum(i -> MicroFE.keep(m, d, S, i) ? loc!(A, b, f, args, item(m, d, i, p)) : 0.0, eachindex(d isa Cells ? m.cells : m.fcell); init = 0.0)
    end
    function runs(f, on, ref = nothing)
        P, c, C = sparsity(u, u; on = (on,)).matrix, zeros(u.n), zeros(u.n)
        if ref === nothing
            linearize!(P, c, f, uh, u; on, degree = 2)
            assemble!(C, f, uh, u; on, degree = 2)
            P, c, C, assemble(f, uh, uh; on, degree = 2)
        else
            ref(P, c, f, (FEFunction(uh.fields, Some(uh.u)), u), on, Val(2))
            ref(nothing, C, f, (uh, u), on, Val(2))
            P, c, C, ref(nothing, nothing, f, (uh, uh), on, Val(2))
        end
    end
    nl(w, v, _) = (1 + w^2) * ∇(w) ⋅ ∇(v) + exp(w) * v
    nlf(w, v, (; n)) = (1 + avg(w)^2) * jump(v) * n[1] + jump(w) * jump(v)
    nlb(w, v, (; n)) = w^2 * v * n[2] + w * v
    bits(x) = x isa Number ? reinterpret(UInt64, x) : x isa SparseMatrixCSC ? bits(nonzeros(x)) : reinterpret(UInt64, x)
    cases = ((nl, Cells()), (bad, Cells()), (nl, Cells(x -> x[2] > 0.3)), (bad, Cells(x -> x[1] > 0.7 && x[2] < 0.3)), (nlf, Interior()),
             (badf, Interior()), (nlf, Interior(x -> x[1] > 0.5)), (nlb, Boundary()), (nlb, Boundary("x2+")))
    for (f, on) in cases
        r = f === bad || f === badf ? (@test_logs (:warn, r"allocates") match_mode = :any runs(f, on)) : (@test_logs runs(f, on))
        Threads.nthreads() == 1 && @test map(bits, r) == map(bits, runs(f, on, plain))
    end
    # The split of the loop, on any number of threads: colors of tasks of blocks of items, the first two selected items
    # in the same block, in different blocks, in the first task or a later one, in a later color; none with a color
    # before that has selected items but no task with two. Every item is evaluated once, and the sums of the tasks are
    # bitwise the left folds over the block sums.
    K = ((([1, 2, 3], [4, 5]), ([6], [7, 8])), (([9, 10],), ([11], [12, 13, 14])))
    vs = [x * 10.0^k for (x, k) in zip(randn(14), rand(-8:8, 14))]
    for (sel, ju) in (([2, 3], (1, 1)), ([3, 4, 9], (1, 1)), ([5, 7, 8], (1, 2)), ([9, 10], (2, 1)), ([10, 12, 13], (2, 2)), ([11, 12], (2, 2)), ([12, 14], (2, 2)),
                      ([6, 9, 10], (0, 0)), ([4], (0, 0)), (Int[], (0, 0)), (collect(1:14), (1, 1)))
        l(i) = i in sel
        n = zeros(Int, 14)
        g(i) = l(i) ? (n[i] += 1; vs[i]) : 0.0
        j, t, z = @test_logs MicroFE.aw(_ -> g, l, K, g, Cells())
        @test (j, t) == ju
        s = [MicroFE.tk(g, H, (q, k) == (j, t) ? z : MicroFE.z0) for (q, C) in pairs(K) for (k, H) in pairs(C)]
        @test n == l.(1:14) && bits(s) == bits([sum(e -> sum(i -> l(i) ? vs[i] : 0.0, e; init = 0.0), H; init = 0.0) for C in K for H in C])
    end
end

@testset "assembly API: mesh integrals, default degrees, do-blocks, errors" begin
    m = cubemesh(0:0.25:1, 0:0.5:1)
    u = Field(m, P1)
    # integrals over a mesh alone: the integrand gets the point record only; default degree 2
    @test assemble(_ -> 1.0, m) ≈ 1
    @test assemble(_ -> 1.0, m; on = Boundary("x1-")) ≈ 1
    @test assemble(_ -> 1.0, m; on = Boundary()) ≈ 4
    @test assemble(p -> p.x[1]^2, m) ≈ 1 / 3
    @test assemble(p -> p.x[1]^4, m; degree = 4) ≈ 1 / 5
    @test assemble(p -> p.tag, m; on = Boundary("x2+")) ≈ 4
    @test @inferred(assemble(p -> p.h, m; on = Interior())) > 0
    # scalar integrals of P1 functions default to degree 2·1 + 2 = 4; vectors and matrices keep the sum of the degrees
    x1 = interpolate!(FEFunction(u), x -> x[1])
    @test assemble((g, _) -> g^2, x1) ≈ 1 / 3
    @test assemble((g, _) -> g^4, x1) ≈ 1 / 5
    @test assemble((g, v, _) -> g * v, x1, u) ≈ assemble((w, v, _) -> w * v, u, u) * x1.u
    # do-blocks with assemble! and linearize!
    A, B = sparsity(u, u), assemble((w, v, _) -> w * v + ∇(w) ⋅ ∇(v), u, u)
    assemble!(A, u, u) do w, v, _
        w * v + ∇(w) ⋅ ∇(v)
    end
    @test A ≈ B
    J, r = sparsity(u, u), zeros(u.n)
    linearize!(J, r, x1, u) do T, S, _
        T * S + ∇(T) ⋅ ∇(S)
    end
    @test J ≈ B && r ≈ B * x1.u
    @test assemble!(1.0, (g, _) -> g, x1) ≈ 1.5
    # sparsity covers the boundary by default, with the same entries
    @test length(sparsity(u, u).maps[2][2]) == 9 * count(f -> f[2] < 1, m.fcell)
    @test sparsity(u, u).matrix == sparsity(u, u; on = (Cells(), Interior())).matrix
    # a single domain is the same as a tuple of one
    S₁, S₂ = sparsity(u, u; on = Boundary()), sparsity(u, u; on = (Boundary(),))
    @test S₁.matrix == S₂.matrix && S₁.maps == S₂.maps
    # clear errors: fields on different meshes, an integrand without the point record, terms without the trial argument
    w = Field(cubemesh(0:0.25:1, 0:0.5:1), P1)
    @test_throws "same mesh" assemble((a, b, _) -> a * b, u, w)
    @test_throws "same mesh" assemble((a, b, _) -> a * b, x1, w)
    @test_throws "point record" assemble((a, b) -> a * b, u, u)
    @test_throws "point record" assemble(a -> a, x1)
    @test_throws "without the trial" assemble((a, b, _) -> a * b + b, u, u)
    @test_throws "without the trial" assemble((a, b, _) -> exp(a) * b, u, u; on = Boundary())
    @test_throws "without the trial" assemble(((a, p), (b, q), _) -> a * b + q, (u, Field(m, P0)), (u, Field(m, P0)))
    # integrands return numbers: vector results are an error in vector forms and 0-forms, which names the R idiom
    U = Field(m, P1, 2)
    @test_throws "must return a number" assemble((v, _) -> v, U)
    @test_throws "Field(mesh, R, C)" assemble((g, _) -> g, FEFunction(U))
    @test_throws "must return a number" assemble((g, v, _) -> g * v, FEFunction(U), u)
    # the R idiom itself: the integrals of the components in one sweep
    @test assemble((g, v, _) -> g ⋅ v, interpolate!(FEFunction(U), x -> SA[x[1], 2.0]), Field(m, R, 2)) ≈ [0.5, 2.0]
    # operations on the Zero() of an inactive field get a hint
    @test_throws "inactive" assemble(((a, p), (b, q), _) -> SA[a, p] ⋅ SA[b, q], (u, Field(m, P1)), (u, Field(m, P1)))
end

# a reference without threads: loc! over all selected items (r = nothing: all test leaves); args as in run!
function serial!(A, b, f, args, on, q)
    m = MicroFE.msh(args[end]); S = MicroFE.msk(m, on)
    for i in eachindex(on isa Cells ? m.cells : m.fcell)
        MicroFE.keep(m, on, S, i) && loc!(A, b, f, args, item(m, on, i, Val(q)))
    end
    A === nothing ? b : A
end

@testset "global constants R" begin
    m = cubemesh(0:0.125:1, 0:0.25:1)
    u, λ = Field(m, P1), Field(m, R)
    X = (u, λ)
    nR = ndofs(X)
    # pure Neumann Poisson with a zero-mean constraint: -Δu = f, ∂u/∂n = g; the multiplier is the mean defect
    # (∫f + ∫g) / |Ω| (zero for compatible data)
    A = assemble(X, X) do (u, λ), (v, μ), _
        ∇(u) ⋅ ∇(v) + λ * v + μ * u
    end
    @test size(A) == (nR, nR) && nnz(A[nR, :]) == nR && nnz(A[:, nR]) == nR
    neumann(f, g) = A \ (assemble(((v, μ), (; x)) -> f(x) * v, X) + assemble(((v, μ), (; x)) -> g(x) * v, X; on = Boundary()))
    y = neumann(x -> x[1] - 0.5, x -> 0.0)                        # compatible: ∫f = 0, g = 0
    yh = FEFunction(X, y)
    @test abs(y[end]) < 1e-12 && abs(assemble(((v, _), _) -> v, yh)) < 1e-12
    # the same as the solution with one pinned dof, shifted to zero mean
    p = Field(m, P1; dirichlet = x -> x == SA[0, 0])
    z = solve!(FEFunction(p), assemble((u, v, _) -> ∇(u) ⋅ ∇(v), p, p), assemble((v, (; x)) -> (x[1] - 0.5) * v, p))
    @test y[1:end-1] ≈ z.u .- assemble((v, _) -> v, z) atol = 1e-10
    y = neumann(x -> 1 + x[1], x -> x[2])                         # incompatible: (∫f + ∫g) / |Ω| = 1.5 + 2 · 0.5 + 1
    @test y[end] ≈ 3.5 && abs(assemble(((v, _), _) -> v, FEFunction(X, y))) < 1e-12
    # basis value e_c and zero gradient; R on facets is one constant: jump(λ) = 0, avg(λ) = λ
    Λ = Field(m, R, 2)
    @test Λ isa Field{-1,2,false,2} && Λ.n == 2 && all(==(SA[1, 2]), Λ.dofs)
    @test assemble((l, k, _) -> l ⋅ k, Λ, Λ) ≈ I(2)
    @test norm(assemble((l, k, _) -> ∇(l) ⋅ ∇(k) + ∇(l)[1, :] ⋅ SA[1, 1] * k[1], Λ, Λ)) == 0
    @test norm(assemble((l, k, _) -> jump(l) ⋅ jump(k), Λ, Λ; on = Interior())) < 1e-13
    L = assemble(_ -> 1.0, m; on = Interior())
    @test assemble((l, k, _) -> avg(l) ⋅ avg(k), Λ, Λ; on = Interior()) ≈ L * I(2)
    @test assemble((k, _) -> sum(jump(k)), Λ; on = Interior()) ≈ zeros(2) atol = 1e-13
    lh = FEFunction(Λ, [2.0, 3.0])
    @test assemble((l, _) -> sum(jump(l)), lh; on = Interior()) ≈ 0 atol = 1e-13
    @test assemble((l, _) -> sum(avg(l)), lh; on = Interior()) ≈ 5L
    @test assemble((l, (; n)) -> l ⋅ n, lh; on = Boundary()) ≈ 0 atol = 1e-13
    @test assemble((l, k, _) -> l ⋅ k, Λ, Λ; on = Boundary()) ≈ 4 * I(2)
end

@testset "R: Stokes with zero-mean pressure, threads, allocations" begin
    m = cubemesh(0:0.125:1, 0:0.25:1)
    uex(x) = SA[sin(π * x[1]) * cos(π * x[2]), -cos(π * x[1]) * sin(π * x[2])]
    f(x) = 2π^2 * uex(x) - π * SA[sin(π * x[1]) * cos(π * x[2]), cos(π * x[1]) * sin(π * x[2])]
    stokes((u, p), (v, q), (; h)) = ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u) - 0.1 * h^2 * ∇(p) ⋅ ∇(q)
    load((v, q), (; x, h)) = f(x) ⋅ v - 0.1 * h^2 * f(x) ⋅ ∇(q)
    # P1–P1 PSPG Stokes, the pressure fixed at a corner, or of zero mean through a multiplier λ ∈ R
    u = Field(m, P1, 2; dirichlet = Boundary())
    Y = (u, Field(m, P1; dirichlet = x -> x == SA[0, 0]))
    yh = solve!(interpolate!(FEFunction(Y), x -> (uex(x), 0.0)), assemble(stokes, Y, Y), assemble(load, Y; degree = 3))
    X = (u, Field(m, P1), Field(m, R))
    A = assemble(X, X) do (u, p, λ), (v, q, μ), r
        stokes((u, p), (v, q), r) + λ * q + μ * p
    end
    b = assemble(((v, q, μ), r) -> load((v, q), r), X; degree = 3)
    xh = solve!(interpolate!(FEFunction(X), x -> (uex(x), 0.0, 0.0)), A, b)
    P = dofrange(X, 2)
    @test xh.u[dofrange(X, 1)] ≈ yh.u[dofrange(Y, 1)] rtol = 1e-10
    @test xh.u[P] .- xh.u[P[1]] ≈ yh.u[dofrange(Y, 2)] .- yh.u[dofrange(Y, 2)[1]] atol = 1e-10
    @test abs(assemble(((v, p, l), _) -> p, xh)) < 1e-12 && abs(xh.u[end]) < 1e-10
    # threaded equals serial: matrices (R × R entries too), vectors with R tests, Jacobians and residuals, interior facets
    Q = (Field(m, P1), Field(m, R, 2))
    full((u, l), (v, k), (; x)) = ∇(u) ⋅ ∇(v) + (l ⋅ k) * x[1] + (l ⋅ SA[1, 2]) * v + u * (k ⋅ SA[x[2], 1])
    @test @inferred(assemble(full, Q, Q)) ≈ serial!(sparsity(Q, Q).matrix, nothing, full, vr((Q, Q)), Cells(), 2) rtol = 1e-13
    fct((u, l), (v, k), _) = avg(l) ⋅ avg(k) + jump(u) * jump(v) + avg(u) * (avg(k) ⋅ SA[1, 1]) + jump(l) ⋅ jump(k)
    @test assemble(fct, Q, Q; on = Interior()) ≈ serial!(sparsity(Q, Q).matrix, nothing, fct, vr((Q, Q)), Interior(), 2) rtol = 1e-13
    qh = FEFunction(Q, 0.1 * sin.(1:ndofs(Q)))
    nl((u, l), (v, k), (; x)) = (1 + u^2) * ∇(u) ⋅ ∇(v) + (l ⋅ l) * (l ⋅ k) * x[1] + exp(l[1]) * v + u * (k ⋅ SA[x[2], 1])
    J, r = @inferred linearize(nl, qh, Q)
    @test r ≈ serial!(nothing, zeros(ndofs(Q)), nl, (qh, Q), Cells(), 3) rtol = 1e-13
    @test J ≈ serial!(sparsity(Q, Q).matrix, nothing, nl, (FEFunction(Q, Some(qh.u)), Q), Cells(), 3) rtol = 1e-13
    @test r ≈ assemble(nl, qh, Q) rtol = 1e-13
    # a Pattern has the dense R rows and columns in its maps
    S, s = sparsity(Q, Q), zeros(ndofs(Q))
    assemble!(S, full, Q, Q)
    assemble!(S, fct, Q, Q; on = Interior())
    @test S ≈ assemble(full, Q, Q) + assemble(fct, Q, Q; on = Interior()) rtol = 1e-13
    # allocation-free repeated assembly on one thread
    a2(S) = assemble!(S, full, Q, Q)
    a1(s) = assemble!(s, ((v, k), (; x)) -> x[1] * v + k ⋅ SA[1, x[2]], Q)
    af(S) = assemble!(S, fct, Q, Q; on = Interior())
    l1(S, s) = linearize!(S, s, nl, qh, Q)
    al = (nallocs(a2, S), nallocs(a1, s), nallocs(af, S), nallocs(l1, S, s))
    if Threads.nthreads() == 1
        @test all(==(0), al)
    else
        @info "allocations with R fields on $(Threads.nthreads()) threads (task spawning)" al
        @test all(<(200_000), al)
    end
end
