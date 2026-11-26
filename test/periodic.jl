# Periodic meshes: tori with identified vertices and a period lattice.
using MicroFE, Test, StaticArrays, LinearAlgebra, SparseArrays, WriteVTK
using MicroFE: coords, facetverts, selectfacets, selectcells, ndofs

pvol(xs) = (J = reduce(hcat, xs[2:end] .- Ref(xs[1])); sqrt(abs(det(J' * J))) / factorial(length(xs) - 1))
pmid(xs) = sum(xs) / length(xs)
# distance of x to the nearest lattice point of the unit torus in the directions ks
pd(x, ks) = norm([k in ks ? x[k] - round(x[k]) : x[k] for k in eachindex(x)])

# L2 error of the periodic Poisson problem -Δu = f on the unit torus with mean zero (enforced by an R multiplier)
function torus(n, d)
    m = cubemesh(ntuple(_ -> n, d)...; periodic = 1:d)
    u(x) = prod(k -> sinpi(2x[k] + (k - 1) / 4), 1:d)   # not broadcast with a range: that is a Vector, and allocates
    f(x) = 4π^2 * d * u(x)
    X = (Field(m, P1), Field(m, R))
    A = assemble(((u, λ), (v, μ), _) -> ∇(u) ⋅ ∇(v) + λ * v + μ * u, X, X)
    b = assemble(((v, μ), (; x)) -> f(x) * v, X; degree = 4)
    uh = FEFunction(X, A \ b)
    sqrt(assemble((w, (; x)) -> (w - u(x))^2, uh[1]; degree = 4)), abs(uh.u[end]), m
end

@testset "torus topology and geometry" begin
    m = cubemesh(6, 4; periodic = (1,))
    @test m.period isa NamedTuple && cubemesh(6, 4).period === nothing && cubemesh(6, 4) isa Mesh{2,3,Float64,Nothing}
    @test length(m.x) == 6 * 5 && count(f -> f[2] == 0, m.fcell) == 12                  # boundary: the faces x2- and x2+ only
    @test length(selectfacets(m, "x1-"; boundary = false)) == 4 && isempty(selectfacets(m, "x1+"; boundary = false))
    @test assemble(_ -> 1.0, m) ≈ 1 && assemble(_ -> 1.0, m; on = Boundary()) ≈ 2 && assemble(_ -> 1.0, m; on = Interior("x1-")) ≈ 1
    @test all(e -> pvol(coords(m, e)) ≈ 1 / 48, eachindex(m.cells))                       # every cell unwrapped
    @test all(x -> 0 ≤ x[1] < 1, m.x)
    @test length(Field(m, P1; dirichlet = Boundary()).fixed) == 12 && Field(m, P1).n == 30
    # selectors see centroids and midpoints in the fundamental domain [0, 1)
    @test all(c -> 0 ≤ MicroFE.centroid(m.period, coords(m, c))[1] < 1 && abs(pmid(coords(m, c))[1] - 0.5) < 0.5 + 1 / 6, eachindex(m.cells))
    @test length(selectcells(m, x -> x[1] < 0.5)) == 24 && all(p -> 0 ≤ p[1] < 1, MicroFE.dofpoints(Field(m, P0)))
    # 1D, 3D, all directions: no boundary at all; Euler characteristic of the 2-torus
    @test all(f -> f[2] > 0, cubemesh(5; periodic = (1,)).fcell) && assemble(_ -> 1.0, cubemesh(5; periodic = (1,))) ≈ 1
    t = cubemesh(4, 3, 5; periodic = (1, 2, 3))
    @test all(f -> f[2] > 0, t.fcell) && assemble(_ -> 1.0, t) ≈ 1 && length(t.x) == 60
    T = cubemesh(5, 6; periodic = (1, 2))
    @test length(T.x) - length(unique(minmax(c[i], c[j]) for c in T.cells for i in 1:3 for j in i+1:3)) + length(T.cells) == 0
    # too coarse: a cell spanning half a period; sides that do not match by a translation; refined meshes
    @test_throws "too coarse" cubemesh(2, 4; periodic = (1,))
    @test_throws "too coarse" periodic(cubemesh(0:0.1:1, [0, 0.6, 0.8, 1]), "x2-" => "x2+")
    @test_throws "no partner" periodic(cubemesh(4, 4), "x1-" => "x2+")
    @test all(iszero, periodic(refine(cubemesh(4, 4), x -> sum(abs2, x .- 0.5) < 0.01)[1], "x1-" => "x1+").gen)                  # a new initial mesh
    # an even number of intervals keeps the parity coloring (d + 1 colors: marking all cells bisects each once, and 2d
    # steps give Kuhn cells again)
    p = cubemesh(4, 6; periodic = (1, 2))
    for _ in 1:4
        p = refine(p, trues(length(p.cells)))[1]
    end
    @test length(p.cells) == 16 * 48 && all(e -> pvol(coords(p, e)) ≈ 1 / 768, eachindex(p.cells))
end

@testset "matching: coordinate noise, mismatched sides" begin
    # Gmsh/OCC meshes match only up to noise of about 1e-8 of the period: every vertex moved by up to 1e-8 in each
    # coordinate (partners then differ by up to about 3e-8, in all directions, so any grid of rounding bins is crossed);
    # 3D, periodic in all three directions (the corners and edges go through several pairs)
    c = cubemesh(7, 6, 5)
    tags = [facetverts(c, f) => c.ftag[f] for f in eachindex(c.fcell) if c.ftag[f] > 0]
    noisy(ε) = Mesh([x + ε * SA[sin(7.1i), cos(3.3i), sin(5.7i + 1)] for (i, x) in pairs(c.x)], c.cells; facettags = tags, c.fnames)
    p = periodic(noisy(1e-8), "x1-" => "x1+", "x2-" => "x2+", "x3-" => "x3+")
    q = cubemesh(7, 6, 5; periodic = 1:3)
    @test length(p.x) == length(q.x) == 7 * 6 * 5 && all(f -> f[2] > 0, p.fcell) && length(p.fcell) == length(q.fcell)
    @test isapprox(p.period.A, I; atol = 1e-7) && isapprox(assemble(_ -> 1.0, p), 1; rtol = 1e-6)
    @test all(k -> isapprox(assemble(_ -> 1.0, p; on = Interior("x$k-")), 1; rtol = 1e-6), 1:3) && isempty(selectfacets(p, "x1+"; boundary = false))
    # vertices of a side may be much closer than the tolerance 1e-6 of the period (here 5e-7 apart): the partner is the
    # nearest vertex, so the two close vertices stay distinct and every cell keeps distinct vertices
    s = cubemesh(range(0, 1, 4), [0, 0.3, 0.3 + 5e-7, 0.6, 1]; periodic = (1,))
    @test length(s.x) == 3 * 5 && all(allunique, s.cells) && all(e -> pvol(coords(s, e)) > 0, eachindex(s.cells))
    @test assemble(_ -> 1.0, s) ≈ 1 && assemble(_ -> 1.0, s; on = Interior("x1-")) ≈ 1 && assemble(_ -> 1.0, s; on = Boundary()) ≈ 2
    # the same mesh with partners 1e-4 of the period apart does not match; neither do sides with different vertex counts
    @test_throws "no partner" periodic(noisy(1e-4), "x1-" => "x1+")
    @test_throws "same (nonzero) number" periodic(refine(refine(cubemesh(4, 4), x -> x[1] < 0.25)[1], x -> x[1] < 0.25)[1], "x1-" => "x1+")
    @test_throws "same (nonzero) number" periodic(cubemesh(4, 4), "x1-" => (x -> false))
end

@testset "Poisson on the torus, mean value by R: L2 rate 2, d = $d" for d in 1:3
    ns = d == 3 ? (8, 16) : (8, 16, 32)
    e = [torus(n, d) for n in ns]
    r = log2.(first.(e[1:end-1]) ./ first.(e[2:end])) ./ log2.(ns[2:end] ./ ns[1:end-1])
    @test all(>(1.8), r) && all(x -> x[2] < 1e-10, e)    # the multiplier vanishes: f has mean zero
    @test sum(assemble((v, _) -> v, Field(e[end][3], P1))) ≈ 1
end

@testset "DG upwind transport across the periodic boundary" begin
    β = SA[1.0, 0.5]
    u(x) = sinpi(2x[1]) * cospi(2x[2]) + 2
    f(x) = β ⋅ SA[2π * cospi(2x[1]) * cospi(2x[2]), -2π * sinpi(2x[1]) * sinpi(2x[2])] + u(x)
    err = map((8, 16, 32)) do n
        m = cubemesh(n, n; periodic = (1, 2))
        X = Field(m, P1; dg = true)
        A = assemble((u, v, _) -> -u * (β ⋅ ∇(v)) + u * v, X, X) + assemble((u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * jump(v), X, X; on = Interior())
        b = assemble((v, (; x)) -> f(x) * v, X; degree = 4)
        uh = FEFunction(X, A \ b)
        # conservation: the facet fluxes cancel, so ∫ u = ∫ f - ∫ β ⋅ ∇u = ∫ f
        @test assemble((w, _) -> w, uh) ≈ assemble(p -> f(p.x), m; degree = 4)
        sqrt(assemble((w, (; x)) -> (w - u(x))^2, uh; degree = 4))
    end
    @test err[3] < 3e-3 && all(>(1.8), log2.(err[1:2] ./ err[2:3]))
end

@testset "refinement and coarsening across the periodic boundary, d = $d" for d in 2:3
    m0 = cubemesh(ntuple(_ -> 6, d)...; periodic = 1:d - 1)
    key(m) = sort([(m.x[c], m.gen[e], m.path[e]) for (e, c) in pairs(m.cells)])
    m, uh = m0, interpolate!(FEFunction((Field(m0, P1), Field(m0, P0))), x -> (sinpi(2x[1]) + x[d], x[1]))
    I0 = assemble((u, _) -> u, uh[2])
    for l in 1:3d
        m, mp = refine(m, x -> pd(x, 1:d-1) < 0.4 / 2^(l / d))           # around the corner, through the periodic faces
        uh = transfer(uh, mp)
    end
    @test length(m.cells) > 1.5length(m0.cells) && minimum(m.gen) == 0 && maximum(m.gen) == 3d
    # conforming: volume, facets with one cell only on the remaining boundary, no vertex at an edge midpoint (wrapped)
    @test assemble(_ -> 1.0, m) ≈ 1 && assemble(_ -> 1.0, m; on = Boundary()) ≈ 2
    V = Set(m.x)
    @test all(x -> 0 ≤ x[1] < 1, m.x) && !any(MicroFE.centroid(m.period, coords(m, e)[SA[i, j]]) in V for e in eachindex(m.cells) for i in 1:d+1 for j in i+1:d+1)
    @test all(e -> pvol(coords(m, e)) ≈ pvol(coords(m0, 1)) / 2^m.gen[e], eachindex(m.cells))
    # the P1 function is the interpolant of the refined mesh's vertices on the old mesh, P0 keeps its integral
    @test assemble((u, _) -> u, uh[2]) ≈ I0
    vh = uh
    while true
        n = length(m.cells)
        m, mp = coarsen(m, trues(n))
        vh = transfer(vh, mp)
        length(m.cells) == n && break
    end
    @test key(m) == key(m0)
    @test vh[1].u ≈ interpolate!(FEFunction(Field(m, P1)), x -> sinpi(2x[1]) + x[d]).u && assemble((u, _) -> u, vh[2]) ≈ I0
end

@testset "imported meshes: periodic(mesh, a => b)" begin
    # an unstructured channel [0, 1] × [0, 1]: a cubemesh with perturbed vertices (the periodic sides perturbed alike),
    # scrambled and colored greedily; periodic in x by predicates on the facet midpoints
    h(x) = x .+ 0.03 .* SA[sinpi(4x[2]) * sinpi(x[1]), sinpi(3x[1]) * sinpi(x[2])]
    errs = map((8, 16, 32)) do n
        c = cubemesh(n, n)
        m = periodic(Mesh(h.(c.x), [e[SA[3, 1, 2]] for e in c.cells]; facettags = [facetverts(c, f) => c.ftag[f] for f in eachindex(c.fcell) if c.ftag[f] > 0],
                          fnames = c.fnames), (x -> x[1] < 1e-9) => (x -> x[1] > 1 - 1e-9))
        @test count(f -> f[2] == 0, m.fcell) == 2n && m.period.A ≈ SA[1.0; 0.0;;]
        u(x) = sinpi(2x[1]) * x[2] * (1 - x[2])
        f(x) = 4π^2 * u(x) + 2sinpi(2x[1])
        X = Field(m, P1; dirichlet = Boundary())
        uh = solve!(FEFunction(X), assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X), assemble((v, (; x)) -> f(x) * v, X; degree = 4))
        sqrt(assemble((w, (; x)) -> (w - u(x))^2, uh; degree = 4))
    end
    @test all(>(1.85), log2.(errs[1:2] ./ errs[2:3]))
    # a channel periodic in x, VTK output with unwrapped cells
    m = cubemesh(6, 3; periodic = (1,))
    uh = interpolate!(FEFunction(Field(m, P1)), x -> sinpi(2x[1]))
    file = only(writevtk(joinpath(mktempdir(), "p"), m; u = uh))
    @test occursin("NumberOfPoints=\"$(3 * length(m.cells))\"", read(file, String))
end

@testset "evaluate on periodic meshes" begin
    m = cubemesh(8, 6; periodic = (1, 2))
    g(x) = sinpi(2x[1]) * cospi(2x[2])
    uh = interpolate!(FEFunction(Field(m, P1)), g)
    @test evaluate(uh, m.x) ≈ g.(m.x) && evaluate(uh, [x + SA[1.0, -2.0] for x in m.x]) ≈ g.(m.x)      # images
    pts = [SA[0.999, 0.5], SA[1e-4, 0.999], SA[-0.01, -0.02], SA[0.3, 0.7]]
    @test maximum(abs, evaluate(uh, pts) - g.(pts)) < 0.2 && evaluate(uh, pts) ≈ evaluate(uh, [p .+ 3 for p in pts])
    nal(p) = (evaluate(uh, p); @allocated evaluate(uh, p))
    @test nal(repeat(pts, 100)) - nal(pts) < 64 * 400
end

@testset "allocation-free and inferred on periodic meshes" begin
    m = cubemesh(6, 5, 4; periodic = 1:3)
    u, d = Field(m, P1, 3), Field(m, P1; dg = true)
    A, D = sparsity(u, u), sparsity(d, d)
    el(w, v, _) = ε(w) ⋅ ε(v)
    ip(w, v, (; n, h)) = jump(w) * jump(v) / h - avg(∇(w)) ⋅ n * jump(v)
    @test @inferred(assemble!(A, el, u, u)) === A && @inferred(assemble((v, (; x)) -> sinpi(2x[1]) * v[1], u)) isa Vector
    nal(f, x) = (f(x); @allocated f(x))
    a2(A) = assemble!(A, el, u, u)
    ai(D) = assemble!(D, ip, d, d; on = Interior())
    al = (nal(a2, A), nal(ai, D))
    @test Threads.nthreads() > 1 ? all(<(200_000), al) : all(==(0), al)    # threads: task spawning allocates a little
end
