using MicroFE, StaticArrays, Test
using MicroFE: ndofs, offsets, dofpoints, coords

@testset "dof numbering" begin
    m = cubemesh(0:0.5:1, 0:0.5:1)                      # 9 vertices, 8 triangles
    u = Field(m, P1, 2)
    @test u isa Field{1,2,false,6}
    @test u.n == 18 && ndofs(u) == 18 && isempty(u.fixed)
    @test all(e -> u.dofs[e] == vec([2 * (v - 1) + c for c in 1:2, v in m.cells[e]]), eachindex(m.cells))
    d = Field(m, P1, 2; dg = true)
    @test d isa Field{1,2,true,6} && d.n == 48
    @test all(e -> d.dofs[e] == 6 * (e - 1) .+ (1:6), eachindex(m.cells))
    p = Field(m, P0, 3)
    @test p isa Field{0,3,true,3} && p.n == 24
    @test all(e -> p.dofs[e] == 3 * (e - 1) .+ (1:3), eachindex(m.cells))
    @test Field(m, P0) isa Field{0,1,true,1}
    @test_throws ArgumentError Field(m, P0; dg = false)
    @test_throws ArgumentError Field(m, P1; dg = true, dirichlet = "x1-")
    @test_throws ArgumentError Field(m, P0; dirichlet = 1)
    # dof points: vertices for P1 (also DG), centroids for P0
    @test dofpoints(u)[2 * (m.cells[3][2] - 1) + 1] == m.x[m.cells[3][2]]
    @test dofpoints(d)[6 * 2 + 4] == m.x[m.cells[3][2]]
    @test dofpoints(p)[3 * 4 + 2] ≈ sum(coords(m, 5)) / 3
    # constructor inferred when called with constants
    f(m) = Field(m, P1, 3; dg = true)
    @test @inferred(f(m)) isa Field{1,3,true,9}
    @test occursin("18 dofs", sprint(show, u))
end

@testset "multi-field" begin
    m = cubemesh(0:0.25:1, 0:0.25:1, 0:0.5:1)
    u, p, q = Field(m, P1, 3; dirichlet = "x3-"), Field(m, P0), Field(m, P1; dg = true)
    X = (u, p, q)
    nv, nc = length(m.x), length(m.cells)
    @test ndofs(X) == 3nv + nc + 4nc
    @test offsets(X) == (0, 3nv, 3nv + nc)
    @test (@inferred dofrange(X, 2)) == 3nv+1:3nv+nc
    @test dofrange(X, 3) == 3nv+nc+1:ndofs(X)
    @test dofrange(u, 1) == 1:3nv
    @test (@inferred fixeddofs(X)) == fixeddofs(u) == u.fixed
    @test length(u.fixed) == 3 * 25
    @test (@inferred freedofs(X)) == setdiff(1:ndofs(X), u.fixed)
    @test issorted(freedofs(X)) && issorted(fixeddofs(X))
    # fixed dofs of a later field are offset
    Y = (p, u)
    @test fixeddofs(Y) == u.fixed .+ nc
    uh = @inferred FEFunction(X)
    @test uh.u == zeros(ndofs(X)) && uh.fields === X
    @test FEFunction(u, ones(3nv)).u == ones(3nv)
end

@testset "Dirichlet selectors" begin
    m = cubemesh(0:0.5:1, 0:0.5:1)
    vs(X) = unique((d - 1) ÷ 2 + 1 for d in X.fixed)   # vertices of fixed dofs (C = 2)
    left = findall(x -> x[1] == 0, m.x)
    @test Field(m, P1, 2; dirichlet = "x1-").fixed == sort([2 * (v - 1) + c for v in left for c in 1:2])
    @test Field(m, P1, 2; dirichlet = 1).fixed == Field(m, P1, 2; dirichlet = "x1-").fixed
    @test Field(m, P1, 2; dirichlet = x -> x[1] == 0).fixed == Field(m, P1, 2; dirichlet = "x1-").fixed
    @test Field(m, P1, 2; dirichlet = "x1-" => 2).fixed == sort(2 .* left)
    @test Field(m, P1, 2; dirichlet = "x1-" => (1, 2)).fixed == Field(m, P1, 2; dirichlet = "x1-").fixed
    X = Field(m, P1, 2; dirichlet = ["x1-", "x2-" => 1, x -> x == SA[1.0, 1.0]])
    expected = sort(unique([[2 * (v - 1) + c for v in left for c in 1:2]; [2v - 1 for v in findall(x -> x[2] == 0, m.x)];
                            [2 * (v - 1) + c for v in findall(==(SA[1.0, 1.0]), m.x) for c in 1:2]]))
    @test X.fixed == expected
    @test sort(vs(X)) == sort(unique([left; findall(x -> x[2] == 0, m.x); findall(==(SA[1.0, 1.0]), m.x)]))
    @test isempty(Field(m, P1; dirichlet = Int[]).fixed)
    @test_throws ErrorException Field(m, P1; dirichlet = "nowhere")
    @test_throws "unknown selector" Field(m, P1; dirichlet = :wall)
    # Boundary(): all boundary dofs; Boundary(sel) with any facet selector
    bnd = findall(x -> x[1] in (0, 1) || x[2] in (0, 1), m.x)
    @test Field(m, P1, 2; dirichlet = Boundary()).fixed == sort([2 * (v - 1) + c for v in bnd for c in 1:2])
    @test Field(m, P1; dirichlet = Boundary()).fixed == Field(m, P1; dirichlet = 1:4).fixed == sort(bnd)
    @test Field(m, P1, 2; dirichlet = Boundary("x1-")).fixed == Field(m, P1, 2; dirichlet = "x1-").fixed
    @test Field(m, P1, 2; dirichlet = Boundary(["x1-", 3]) => 2).fixed == sort(unique(2 .* [left; findall(x -> x[2] == 0, m.x)]))
    # a predicate in Boundary tests facet midpoints and fixes boundary dofs only; a bare predicate tests dof points
    @test Field(m, P1; dirichlet = Boundary(x -> x[1] < 0.3)).fixed == sort([left; findall(x -> x[1] == 0.5 && x[2] in (0, 1), m.x)])
    @test Field(m, P1; dirichlet = x -> x[1] < 0.3).fixed == left
end

@testset "interpolate!" begin
    m = cubemesh(0:0.5:1, 0:0.5:2, 0:1:1)
    g(x) = SA[1 + 2x[1] - x[2], 3x[3]]
    h(x) = x[1] - 4x[2] + x[3]
    u, d, p = Field(m, P1, 2), Field(m, P1, 2; dg = true), Field(m, P0)
    for X in (u, d)
        uh = @inferred interpolate!(FEFunction(X), g)
        @test all(e -> all(k -> uh.u[X.dofs[e][2k-1:2k]] ≈ g(coords(m, e)[k]), 1:4), eachindex(m.cells))
    end
    ph = interpolate!(FEFunction(p), h)
    @test all(e -> ph.u[e] ≈ h(sum(coords(m, e)) / 4), eachindex(m.cells))
    X = (u, p, d)
    uh = @inferred interpolate!(FEFunction(X), x -> (g(x), h(x), 2g(x)))
    @test uh.u[dofrange(X, 1)] == interpolate!(FEFunction(u), g).u
    @test uh.u[dofrange(X, 2)] == ph.u
    @test uh.u[dofrange(X, 3)] ≈ 2interpolate!(FEFunction(d), g).u
end

@testset "restricted interpolate!, uh[i], errors" begin
    m = cubemesh(0:0.5:1, 0:0.5:1)
    g(x) = SA[1 + x[1], x[2]]
    u, p = Field(m, P1, 2; dirichlet = "x1-"), Field(m, P0)
    X = (u, p)
    # only the given dofs; f is not evaluated elsewhere
    uh = interpolate!(FEFunction(u, fill(7.0, ndofs(u))), x -> (@test x[1] == 0; g(x)); dofs = fixeddofs(u))
    full = interpolate!(FEFunction(u), g).u
    @test uh.u[fixeddofs(u)] == full[fixeddofs(u)] && all(==(7.0), uh.u[freedofs(u)])
    wh = @inferred interpolate!(FEFunction(X), x -> (g(x), 2.0); dofs = dofrange(X, 2))
    @test all(iszero, wh.u[dofrange(X, 1)]) && all(==(2.0), wh.u[dofrange(X, 2)])
    # field functions of a multi-field function are views
    uh = FEFunction(X)
    u1, p1 = uh[1], uh[2]
    @test u1.fields === u && p1.fields === p && u1.u == zeros(ndofs(u)) && length(p1.u) == ndofs(p)
    interpolate!(u1, g)
    interpolate!(uh[2], x -> 3.0)
    @test uh.u[dofrange(X, 1)] == full && all(==(3.0), uh.u[dofrange(X, 2)])
    @test uh[1].u == full && interpolate!(uh[1], g; dofs = 1:2).u == full
    # clear errors
    @test_throws "tuple of 2 values" interpolate!(FEFunction(X), g)
    @test_throws "tuple of 2 values" interpolate!(FEFunction(X), x -> (g(x),))
    @test_throws "field 1 must have 2 component" interpolate!(FEFunction(X), x -> (1.0, 2.0))
    @test_throws "field 1 must have 2 component" interpolate!(FEFunction(u), x -> 1.0)
    @test_throws "field 2 must have 1 component" interpolate!(FEFunction(X), x -> (g(x), g(x)))
    @test_throws "same mesh" FEFunction((u, Field(cubemesh(0:1, 0:1), P0)))
end
@testset "element types" begin
    # every element constant has its own docstring
    @test all(s -> Base.Docs.hasdoc(MicroFE, s), (:P0, :P1, :R))
end

@testset "global constants R" begin
    m = cubemesh(0:0.5:1, 0:0.5:1)
    λ = Field(m, R, 3)
    @test λ isa Field{-1,3,false,3} && λ.n == 3 && ndofs(λ) == 3 && isempty(λ.fixed)
    @test all(==(SA[1, 2, 3]), λ.dofs) && length(λ.dofs) == length(m.cells)
    @test @inferred((m -> Field(m, R))(m)) isa Field{-1,1,false,1}
    @test_throws "neither" Field(m, R; dirichlet = Boundary())
    @test_throws "neither" Field(m, R; dg = true)
    @test isempty(dofpoints(λ))
    @test occursin("R field, C = 3", sprint(show, λ))
    # no dof points: interpolate! leaves R coefficients unchanged and ignores their entry in a tuple
    u = Field(m, P1)
    X = (u, λ)
    uh = FEFunction(X, fill(5.0, ndofs(X)))
    interpolate!(uh, x -> (x[1], nothing))
    @test uh.u[dofrange(X, 1)] == first.(dofpoints(u)) && all(==(5.0), uh.u[dofrange(X, 2)])
    uh[2].u .= 1:3
    @test uh.u[end-2:end] == 1:3
    @test offsets((λ, u)) == (0, 3) && fixeddofs((λ, Field(m, P1; dirichlet = "x1-"))) == 3 .+ Field(m, P1; dirichlet = "x1-").fixed
end

@testset "evaluate" begin
    prand(D, i) = SVector{D}([hash((i, k)) / typemax(UInt) for k in 1:D])
    # a linear function (exact in P1, continuous and DG), a vector P1 field, P0 and R; vertices, centroids, facet midpoints
    # and random points
    g(x) = 2x[1] - 3x[end] + 1
    for m in (cubemesh(5, 7), cubemesh(3, 4, 5), cubemesh(0:0.25:1))
        D = length(m.x[1])
        uh = interpolate!(FEFunction(Field(m, P1)), g)
        dh = interpolate!(FEFunction(Field(m, P1; dg = true)), g)
        vh = interpolate!(FEFunction((Field(m, P1, D), Field(m, P0), Field(m, R))), x -> (x, x[1], 0.0))
        vh[3].u .= 7
        pts = [m.x; [MicroFE.mid(m.x[c]) for c in m.cells]; [MicroFE.mid(m.x[MicroFE.facetverts(m, f)]) for f in eachindex(m.fcell)]; [prand(D, i) for i in 1:100]]
        @test evaluate(uh, pts) ≈ g.(pts) && evaluate(dh, pts) ≈ g.(pts)
        w = evaluate(vh, pts)
        @test w isa Vector{Tuple{D > 1 ? SVector{D,Float64} : Float64,Float64,Float64}} && all(i -> isapprox(SVector{D}(w[i][1]), pts[i]; atol = 1e-13) && w[i][3] == 7, eachindex(pts))
        @test getindex.(w[length(m.x)+1:length(m.x)+length(m.cells)], 2) ≈ [MicroFE.mid(m.x[c])[1] for c in m.cells]   # P0: the cell's value
        @test uh(m.x[3]) ≈ g(m.x[3]) && evaluate(uh, eachcol(stack(pts[1:3]))) ≈ g.(pts[1:3])
        @test_throws "outside the mesh" evaluate(uh, [fill(1.5, D)])
        w = evaluate(uh, [fill(1.5, D), m.x[1]]; outside = NaN)
        @test isnan(w[1]) && w[2] ≈ g(m.x[1]) && evaluate(uh, [fill(-1.0, D)]; outside = nothing) == [nothing]
    end
    # a strongly graded mesh (cells from 1/4 down to 2^-12 near a corner, a few large cells): the bucket grid finds every
    # point, also on the boundary and close outside it; no allocations per point, inferred
    m = cubemesh(4, 4, 4)
    for k in 1:30
        m = refine(m, x -> sqrt(sum(abs2, x)) < 2.0^(-k / 3) / 4)[1]
    end
    f(x) = sin(3x[1]) + x[2] * x[3]
    uh = interpolate!(FEFunction(Field(m, P1)), f)
    pts = [[prand(3, i) for i in 1:300]; [1e-3 * prand(3, i) for i in 1:300]; m.x[1:50:end]]
    # the P1 interpolant: f at the vertices, and linear on the cell containing the point (between the extremes of its vertices)
    @test evaluate(uh, m.x) ≈ f.(m.x) && @inferred(evaluate(uh, pts)) isa Vector{Float64}
    @test all(((y, v),) -> -1 - 1e-12 ≤ v ≤ 2 + 1e-12, zip(pts, evaluate(uh, pts)))
    @test isequal(evaluate(uh, [SA[1 + 1e-6, 0.5, 0.5], SA[-1e-3, 1e-4, 1e-4], SA[0.5, 0.5, 0.5]]; outside = NaN)[1:2], [NaN, NaN])
    lh = interpolate!(FEFunction(Field(m, P1, 2)), x -> SA[x[1] - 2x[2], x[3]])
    @test evaluate(lh, pts) ≈ [SA[x[1] - 2x[2], x[3]] for x in pts]
    # per call: the search structure, the result and the per-chunk results of the threads, nothing per point
    nal(p) = (evaluate(uh, p); @allocated evaluate(uh, p))
    @test nal(pts) - nal(pts[1:10]) < 64 * length(pts)
end
